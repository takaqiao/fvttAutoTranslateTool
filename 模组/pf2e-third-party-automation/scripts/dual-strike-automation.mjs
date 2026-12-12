import {MODULE_ID} from './rules.mjs';
import {withDamageMessageTarget} from './damage-message-targets.mjs';
import {getSourceId,isActiveGM,resolveMessageTargets} from './native-context.mjs';
import {SerialActions} from './runtime.mjs';
import {preserveDamagePartForMerge,preserveMergedDamageBypass} from './native-damage-components.mjs';
import {createAttackSequence} from './activity-attack-sequence.mjs';
import {createNativeOwnerOperations,nativeTransientItems} from './native-owner-operations.mjs';
import {nativeRollEvent} from './manual-native-roll.mjs';
import {mergeDamageMessagePrivacy} from './damage-message-privacy.mjs';
import {DUAL_STRIKE_CRITICAL_MARKER,dualStrikeSwordAutomationReady} from './dual-strike-critical-compat.mjs';
import {DOUBLE_SLICE,TWIN_TAKEDOWN,heldMeleeStrike,prepareDualStrikeRoller,dualStrikeRollParameters} from './dual-strike-roll.mjs';
import {showDualStrikeSetup} from './dual-strike-setup.mjs';
import {addFlatCheckReviewButtons,assertDualStrikeFlatCheckCompatibility} from './dual-strike-flat-checks.mjs';
import {UserFacingError} from './errors.mjs';

const values=c=>Array.from(c?.values?.()??c??[]);
const own=d=>d?.flags?.[MODULE_ID]??{};
const SECOND_ATTACK=MODULE_ID+':double-slice-second';
const authorId=message=>message?.author?.id??message?.author??message?.user?.id??message?.user;
const damageRollClass=()=>globalThis.CONFIG.Dice.rolls.find(c=>c.name==='DamageRoll');
const audience=(...cards)=>mergeDamageMessagePrivacy(cards.filter(Boolean).map(card=>({blind:card.blind===true,whisper:[...card.whisper??[]]})));
const manualSettlement={status:'waiting',result:'已保存本次各项伤害，请 GM 在结算卡合算一次抗力、免疫与弱点。'};
const precisionWaiting={status:'waiting',result:'已保存本次掷骰。可在本卡继续选择精准伤害。'};
const messageClass=()=>globalThis.CONFIG?.ChatMessage?.documentClass??globalThis.ChatMessage;
const precisionTotal=roll=>roll.instances.reduce((total,instance)=>total+instance.componentTotal('precision'),0);
const escape=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

/** Remove only precision subterms, retaining native crit/splash/die-result structure. */
export function removePrecisionDamage(roll){
 if(precisionTotal(roll)<=0)return roll;
 const data=structuredClone(roll.toJSON()),pool=data.terms?.[0];
 if(pool?.class!=='InstancePool'||pool.rolls?.length!==roll.instances.length)throw Error('当前PF2e伤害格式无法安全移除重复精确伤害。');
 for(const[index,instance]of roll.instances.entries()){
  const precision=instance.componentTotal('precision');if(precision<=0)continue;
  const remaining=instance.total-precision,entry=pool.rolls[index];
  if(!Number.isFinite(remaining)||remaining<0)throw Error('精确伤害分量无效。');
  let removed=0;
  const strip=term=>{
   if(String(term?.options?.flavor??'').split(',').includes('precision')){removed++;return {class:'NumericTerm',number:0,options:{},evaluated:true};}
   if(term?.operands)term.operands=term.operands.map(strip);
   if(term?.term)term.term=strip(term.term);
   if(term?.terms)term.terms=term.terms.map(strip);
   return term;
  };
  entry.terms=entry.terms.map(strip);if(!removed)throw Error('精确伤害未找到可识别的原生分量，不能安全移除。');
  entry.total=remaining;entry.dice=[];pool.results[index].result=remaining;
 }
 data.total=pool.rolls.reduce((n,r)=>n+r.total,0);
 // Serialized formula remains the original parse seed; native fromData replaces
 // its terms with this evaluated tree, and renders from those actual terms.
 data.dice=[];
 const DamageRoll=globalThis.CONFIG.Dice.rolls.find(c=>c.name==='DamageRoll');
 return DamageRoll.fromData(data);
}

export function createDualStrikeAutomation({game,fromUuid=globalThis.fromUuid,choose,chooseSetup,onError=()=>{},nativeOperations}={}){
 const queue=new SerialActions();let socket;
 const ownerOperations=nativeOperations??createNativeOwnerOperations({game,fromUuid,scope:'dual-strike'});
 const resolveAction=item=>item?.type==='feat'?getSourceId(item)===TWIN_TAKEDOWN?'dual:twin-takedown':getSourceId(item)===DOUBLE_SLICE?'dual:double-slice':null:null;
 async function select(ctx,title,prompt,choices){
  if(choices.length===1)return choices[0].value;
  const result=await choose({...ctx,title,prompt,choices});
  if(result==null)return null;
  if(!choices.some(c=>c.value===result))throw Error('无效的双武器活动选择。');
  return result;
 }
 async function sourceToken(actor,message,target){
  const {scene,token}=message.speaker??{};
  if(scene&&token){const source=await fromUuid(`Scene.${scene}.Token.${token}`);if(source?.actor?.uuid!==actor.uuid||source.parent?.id!==target.parent?.id)throw Error('双武器活动来源token不匹配。');return source;}
  const candidates=values(actor.getActiveTokens?.(true,true)).map(t=>t.document??t).filter(t=>t.actor?.uuid===actor.uuid&&t.parent?.id===target.parent?.id);
  if(candidates.length!==1)throw new UserFacingError('无法唯一确定双武器活动的来源指示物；请从场景角色使用。');return candidates[0];
 }
 function requireSceneTarget(actor,origin,target){
  // Keep native Strike identity; reach and intervening walls belong to GM adjudication.
  const scene=origin.parent;
  if(origin.actor?.uuid!==actor.uuid||!scene||game.scenes?.get(scene.id)!==scene||scene.tokens?.get(origin.id)!==origin||target.parent!==scene||scene.tokens.get(target.id)!==target||!target.object||!target.actor)throw new UserFacingError('双武器活动的来源或场景目标已改变。');
 }
 async function maintain(actor){
  if(!isActiveGM(game))return {status:'not-authority'};
  const backup=own(actor).dualStrikeRepair;
  const feat=backup&&values(actor.items).find(i=>i.id===backup.itemId&&getSourceId(i)===DOUBLE_SLICE);
  if(!Array.isArray(backup?.rules)||!Array.isArray(feat?.system.rules))return {status:'unchanged'};
  const next=structuredClone(feat.system.rules);let changed=false;
  for(const rule of next){
   if(rule.key!=='FlatModifier'||rule.value!==-2||!Array.isArray(rule.predicate))continue;
   const original=backup.rules.find(r=>r.key===rule.key&&r.value===rule.value&&r.predicate?.includes('double-slice-second'));
   if(!original)continue;
   const patched=original.predicate.map(p=>p==='double-slice-second'?{or:[p,SECOND_ATTACK]}:p);
   if(JSON.stringify(rule.predicate)===JSON.stringify(patched)){rule.predicate=structuredClone(original.predicate);changed=true;}
  }
  if(!changed)return {status:'unchanged'};
  await feat.update({'system.rules':next});return {status:'repaired'};
 }
 async function setup({actor,user,message,twin,weapons,target}){
  const form={twin,weapons,...twin?{}:{targetUuid:target.uuid}};
  if(chooseSetup)return chooseSetup({actor,user,message,...form});
  if(user.id===game.user.id)return showDualStrikeSetup(form,{game,message});
  if(!socket?.executeAsUser)throw new UserFacingError('双武器活动需要原操作者在线选择武器和减值。');
  return socket.executeAsUser('dual-strike:setup',user.id,{actorUuid:actor.uuid,messageId:message.id,form});
 }
 async function executeUsage({actor,item,message,user,action}){
  if(!isActiveGM(game)||!actor?.testUserPermission(user,'OWNER')||item?.actor?.uuid!==actor.uuid||resolveAction(item)!==action)throw new UserFacingError('无权执行此双武器活动。');
  return queue.run(actor.uuid,async()=>{
   if(own(message).dualStrikePrecision?.status==='waiting')return precisionWaiting;
   if(own(actor).dualStrikeUses?.includes(message.id))return '本次双武器活动已经结算。';
   assertDualStrikeFlatCheckCompatibility(game);
   const twin=action==='dual:twin-takedown';
   const targets=await resolveMessageTargets(message,{game,fromUuid});
   if(targets.length!==1||!targets[0].object)throw new UserFacingError('请为此活动选定一个场景目标。');
   const target=targets[0],targetActorUuid=target.actor.uuid;
   const requirePrey=()=>{if(twin&&!target.actor.getRollOptions?.(['all']).includes(`self:prey:${actor.signature}`))throw new UserFacingError('双重攻击只能针对本角色已确认的猎杀目标。');};
   requirePrey();
   const wielded=()=>values(actor.system.actions).filter(heldMeleeStrike);
   const weapons=Array.from(new Map(wielded().map(s=>[s.item.id,{value:s.item.id,label:s.item.name}])).values());
   if(weapons.length<2)throw new UserFacingError('此活动需要两把分别单手持用的近战武器。');
   const choice=await setup({actor,user,message,twin,weapons,target});if(!choice)return {status:'cancelled',result:'已取消。'};
   const {first,second,map}=choice;
   if(![0,1,2].includes(map)||first===second||![first,second].every(id=>weapons.some(w=>w.value===id)))throw Error('无效的双武器顺序或起始多重攻击减值。');
   const selected=[first,second],origin=await sourceToken(actor,message,target);
   const requireLive=()=>{
    if(!isActiveGM(game)||!actor.testUserPermission(user,'OWNER')||user.active===false)throw Error('双武器活动的操作者或主 GM 已改变。');
    requireSceneTarget(actor,origin,target);
    if(target.actor.uuid!==targetActorUuid)throw new UserFacingError('双武器活动的目标角色已改变。');
    requirePrey();
    const current=wielded();return selected.map(id=>{
     const strike=current.find(s=>s.item.id===id);if(!strike)throw new UserFacingError('原活动的一把武器已不再单手持用。');return strike;
    });
   };
   requireLive();
   await actor.update({[`flags.${MODULE_ID}.dualStrikeUses`]:[...(own(actor).dualStrikeUses??[]).slice(-127),message.id]},{render:false});
   const attempts=[message],hits=[],sequence=createAttackSequence({actor});let cancelled=false,flatCheckFailures=0;
   for(let index=0;index<selected.length;index++){
    const strike=requireLive()[index];
    const frame=sequence.begin(strike,target);
    const options=new Set([`${MODULE_ID}:dual-strike:${message.id}`,`action:${twin?'twin-takedown':'double-slice'}`,...frame.attackOptions]);
    if(twin)options.add('hunted-prey');
    const tier=twin?Math.min(map+index,2):map;
    let attackMessage=null;
    const attackRequest={type:'attack',dualStrikeMode:twin?'twin-takedown':'double-slice',dualWeaponIds:selected,minimumPrivacy:audience(message),weaponId:strike.item.id,altUsageType:strike.item.altUsageType??'',map:tier,targetUuid:target.uuid,tokenUuid:origin.uuid,automaticFlatChecks:true,options:[...options],flags:{dualStrikeAttack:{usageMessageId:message.id,index}}};
    const nativeResult=await ownerOperations.run({actor,message,user},attackRequest,async()=>{
     const roller=prepareDualStrikeRoller(actor,attackRequest),nativeStrike=roller===actor?strike:values(roller.system.actions).find(s=>s.item.id===strike.item.id);
     const check=await nativeStrike.variants[tier].roll({...dualStrikeRollParameters(game,nativeStrike,attackRequest,actor,target),target:target.object,options,event:nativeRollEvent(game,'check'),createMessage:false,callback:async(_roll,_outcome,raw)=>{
      const data=raw.toObject();delete data._id;
      data.flags={...data.flags,'xdy-pf2e-workbench':{...data.flags?.['xdy-pf2e-workbench'],noAutoDamageRoll:true},[MODULE_ID]:{...data.flags?.[MODULE_ID],dualStrikeAttack:{usageMessageId:message.id,index}}};
      attackMessage=await messageClass().create(data);
     }});
     return !check&&!attackMessage?{status:'cancelled'}:attackMessage?{status:'rolled',messageId:attackMessage.id}:{status:'uncertain'};
    });
    const resultMessage=game.messages.get(nativeResult.messageId);
    if(nativeResult.status==='cancelled'){if(!index)return {status:'cancelled',result:'本次攻击已取消。'};cancelled=true;break;}
    if(!resultMessage)throw new UserFacingError('双武器活动已中止；已发生的攻击不会自动重试。');
    if(nativeResult.status==='flat-check-failed'){
     if(!isActiveGM(game))throw Error('主 GM 已交接；旧客户端停止双武器活动。');
     attempts.push(own(resultMessage).dualStrikeFlatCheck?.privacy??message);
     sequence.recordFlatCheckFailure(frame);
     await frame.consume();
     if(!isActiveGM(game))throw Error('主 GM 已交接；旧客户端停止双武器活动。');
     flatCheckFailures++;continue;
    }
    attackMessage=resultMessage;attempts.push(attackMessage);
    frame.capture(attackMessage);
    const outcome=attackMessage.flags.pf2e.context.outcome;
    sequence.record(frame,outcome);
    if(!isActiveGM(game))throw Error('主 GM 已交接；旧客户端停止双武器活动。');
    await frame.consume();
    if(!isActiveGM(game))throw Error('主 GM 已交接；旧客户端停止双武器活动。');
    if(!['success','criticalSuccess'].includes(outcome))continue;
    const damageOptions=new Set([`${MODULE_ID}:bear-attack:${attackMessage.id}`]);
    if(twin)damageOptions.add('hunted-prey');
    const {strike:damageStrike,options:sequenceOptions}=frame.damage(strike);
    for(const option of sequenceOptions)damageOptions.add(option);
    const nativeDamage=await ownerOperations.run({actor,message,user},{type:'damage',minimumPrivacy:audience(message,attackMessage),weaponId:damageStrike.item.id,altUsageType:damageStrike.item.altUsageType??'',map:tier,targetUuid:target.uuid,critical:outcome==='criticalSuccess',checkContext:structuredClone(attackMessage.flags.pf2e.context),options:[...damageOptions],transientItems:nativeTransientItems(damageStrike,actor)},async()=>{
     const roll=await damageStrike[outcome==='criticalSuccess'?'critical':'damage']({target:target.object,checkContext:attackMessage.flags.pf2e.context,mapIncreases:tier,options:damageOptions,event:nativeRollEvent(game,'damage'),createMessage:false});return roll?{status:'rolled',nativeRoll:roll}:{status:'cancelled'};
    });
    if(nativeDamage.status!=='rolled')throw Error('攻击已发生，但原生伤害尚未完成。');
    const roll=nativeDamage.nativeRoll??damageRollClass().fromData(nativeDamage.roll);
    hits.push({roll,weapon:{id:strike.item.id,uuid:strike.item.uuid,name:strike.item.name},index,attackMessage,outcome,privacy:audience(nativeDamage.privacy,message,attackMessage),context:nativeDamage.context});
   }
   const minimumPrivacy=audience(...attempts,...hits.map(hit=>hit.privacy));
   const restricted=minimumPrivacy.blind!==!!message.blind||minimumPrivacy.whisper.length>0&&(!message.whisper?.length||message.whisper.some(id=>!minimumPrivacy.whisper.includes(id)));
   const privateResult='本次打击已处理，结果只有能看到掷骰的人可见。';
   if(!hits.length){
    if(restricted)return cancelled?{status:'cancelled',result:privateResult}:privateResult;
    if(cancelled)return {status:'cancelled',result:`第二次攻击已取消；${flatCheckFailures?'第一次平检失败，未进行攻击掷骰':'第一次攻击未命中'}。`};
    return flatCheckFailures===2?'两次平检均失败，未进行攻击或伤害掷骰。':flatCheckFailures?'一次平检失败，另一次攻击未命中。':'两次攻击均未命中。';
   }
   if(!twin&&hits.filter(hit=>precisionTotal(hit.roll)>0).length>1){
    const whisper=values(game.users).filter(user=>user.isGM).map(user=>user.id);
    if(!whisper.length)throw new UserFacingError('缺少可私下保存精准伤害的 GM。');
    const snapshot={usageId:message.id,userId:user.id,actorUuid:actor.uuid,originUuid:origin.uuid,targetUuid:target.uuid,targetActorUuid,map,minimumPrivacy,
     hits:hits.map(({roll,attackMessage,...rest})=>({...rest,attackId:attackMessage.id,roll:roll.toJSON()}))};
    const receipt=await messageClass().create({author:game.user.id,speaker:{actor:actor.id},blind:true,whisper,rolls:[],content:'<p>双重切割的原始伤害已保存。</p>',flags:{[MODULE_ID]:{usageGenerated:true,dualStrikePrecisionSnapshot:snapshot}}},{notify:false,scroll:false});
    if(!receipt?.id||game.messages.get(receipt.id)!==receipt)throw Error('原始伤害未确认为已保存，不能重掷。');
    await message.update({[`flags.${MODULE_ID}.dualStrikePrecision`]:{status:'waiting',receiptId:receipt.id}});
    return finishPrecision({actor,message,user,receipt});
   }
   const result=await publishDamage({actor,message,target,hits,map,action,cancelled,flatCheckFailures,minimumPrivacy});
   return restricted?(result?.status?{status:result.status,result:privateResult}:privateResult):result;
  });
 }
 function requireKeptHits(message,hits){
  for(const {weapon,attackMessage,outcome} of hits){
   if(!attackMessage||game.messages.get(attackMessage.id)!==attackMessage||attackMessage.flags?.pf2e?.context?.outcome!==outcome||own(message).activityResultChecks?.[attackMessage.id])throw new UserFacingError('此活动的检定已改变，伤害待 GM 按保留的结果确认。');
   const reroll=values(game.messages).some(card=>card.id!==attackMessage.id&&card.flags?.pf2e?.origin?.uuid===weapon.uuid&&
    (card.flags?.pf2e?.context?.isReroll||card.rolls?.some(r=>r.options?.isReroll))&&card.flags.pf2e.context?.options?.includes(`${MODULE_ID}:dual-strike:${message.id}`));
   if(reroll)throw new UserFacingError('此活动的检定已重骰，伤害待 GM 按保留的结果确认。');
  }
 }
 async function publishDamage({actor,message,target,hits,map,action,cancelled=false,flatCheckFailures=0,beforePublish,minimumPrivacy}){
   const twin=action==='dual:twin-takedown',title=twin?'双重攻击':'双重切割';
   const merger=game.modules.get('pf2e-toolbelt')?.active&&game.toolbelt?.api?.betterChat?.mergeDamageMessages;
   const privacy=audience(message,minimumPrivacy,...hits.map(hit=>hit.privacy));
   const proof={usageMessageId:message.id,kind:action,map,targetUuid:target.uuid,attacks:hits.map(h=>({messageId:h.attackMessage.id,weaponUuid:h.weapon.uuid,actorUuid:actor.uuid}))};
   const create=async data=>{
    requireKeptHits(message,hits);await beforePublish?.();
    requireKeptHits(message,hits);
    if(!isActiveGM(game))throw Error('主 GM 已改变，合并伤害尚未确认。');
    const created=await messageClass().create(data);if(!created?.id)throw new UserFacingError('没能确认伤害卡已经发出，待 GM 确认。');
   };
   const manualCard=async()=>{
    const rows=hits.map(({index,weapon,roll,outcome,context})=>{
     const parts=roll.instances.map(i=>`${i.formula??''} ${i.type??''}（${i.persistent?'持续':i.total}）`).join(' + ');
     const sword=outcome==='criticalSuccess'&&context?.options?.includes('critical-specialization')&&context.options.includes('item:group:sword');
     return `<li>第${index+1}击 · ${escape(weapon.name)} · ${outcome==='criticalSuccess'?'大成功':'成功'}${sword?'（剑组重击专精）':''} · ${escape(parts||roll.total)}</li>`;
    }).join('');
    const manualParts=hits.map(h=>({weaponUuid:h.weapon.uuid,attackId:h.attackMessage.id,outcome:h.outcome,roll:h.roll.toJSON(),options:h.context?.options??[]}));
    const whisper=privacy.whisper.length?privacy.whisper:values(game.users).filter(user=>user.isGM).map(user=>user.id);
    await create({speaker:message.speaker,...privacy,whisper,rolls:[],content:`<h4>${title} · 合算伤害</h4><p>请 GM 按已掷结果合算一次抗力、免疫与弱点，在目标角色卡调整生命并处理持续伤害。</p><ul>${rows}</ul>`,flags:{[MODULE_ID]:{usageGenerated:true,dualStrike:{...proof,manualParts}}}});
    return manualSettlement;
   };
   if(hits.length>1&&typeof merger!=='function')return manualCard();
   const docs=[];
   for(const hit of hits){
    if(hits.length>1)preserveDamagePartForMerge(hit.roll);
    const context=hits.length===1?hit.context??{}:{};
    const flags={pf2e:{origin:{uuid:hit.weapon.uuid,type:'weapon',actor:actor.uuid},context:{...context,type:'damage-roll',sourceType:'attack',outcome:hit.outcome,domains:context.domains??['damage','strike-damage'],options:[...context.options??[],`${MODULE_ID}:bear-attack:${hit.attackMessage.id}`],target:{actor:target.actor.uuid,token:target.uuid}}}};
    const data=await hit.roll.toMessage({speaker:hit.attackMessage.speaker,flags,flavor:escape(hit.weapon.name)},{create:false});
    docs.push(new (messageClass())(typeof data?.toObject==='function'?data.toObject():data));
   }
   let combined=docs[0];
   if(docs.length>1){
    try{combined=await merger(docs[0],docs[1],{updateMessages:false});}catch(error){onError(error);return manualCard();}
    if(!combined)return manualCard();
   }
   if(docs.length>1)preserveMergedDamageBypass(combined.rolls[0],hits.map(hit=>hit.roll));
   // Toolbelt drops this option during merge. PF2e checks it before applying
   // critical-hit immunity; the evaluated terms still identify each crit part.
   if(hits.some(hit=>hit.outcome==='criticalSuccess')){
    combined.rolls[0].options??={};combined.rolls[0].options.degreeOfSuccess=3;
   }
   const data=combined.toObject();delete data._id;
   Object.assign(data,privacy);
   // toObject() reads _source, not the derived rolls just corrected above.
   data.rolls=combined.rolls.map(roll=>roll.toJSON());
   data.flags??={};data.flags.pf2e??={};
   data.flags.pf2e.origin={uuid:hits[0].weapon.uuid,type:'weapon',actor:actor.uuid};
   data.flags.pf2e.context={...data.flags.pf2e.context,type:'damage-roll',sourceType:'attack',domains:data.flags.pf2e.context?.domains??['damage','strike-damage'],options:[...new Set([...(data.flags.pf2e.context?.options??[]),...hits.some(h=>h.outcome==='criticalSuccess')?['check:outcome:critical-success']:[],...hits.map(h=>`${MODULE_ID}:bear-attack:${h.attackMessage.id}`)])],target:{actor:target.actor.uuid,token:target.uuid}};
   data.flags[MODULE_ID]={...data.flags[MODULE_ID],usageGenerated:true,dualStrike:proof};
   if(!twin&&dualStrikeSwordAutomationReady(game)){
    const criticalSpecializations=hits.flatMap(hit=>{
     const options=hit.context?.options??[];
     return hit.outcome==='criticalSuccess'&&options.includes('critical-specialization')&&options.includes('item:group:sword')?
      [{weaponUuid:hit.weapon.uuid,attackMessageId:hit.attackMessage.id,options:['critical-specialization',`crit-item-${hit.index+1}:group:sword`]}]:[];
    });
    if(criticalSpecializations.length){
     // Keep each eligible crit separate: a normal sword hit cannot borrow the
     // other weapon's critical specialization. Patreon already accepts these keys.
     data.flags[MODULE_ID].dualStrike.criticalSpecializations=criticalSpecializations;
     data.flags.pf2e.context.options.push(DUAL_STRIKE_CRITICAL_MARKER,...new Set(criticalSpecializations.flatMap(hit=>hit.options)));
    }
   }
   data.flavor=`<h4 class="action">${title} · ${hits.length>1?'合并伤害':'打击伤害'}</h4>${data.flavor??''}`;
   await create(withDamageMessageTarget(data,target.uuid));
   return cancelled?{status:'cancelled',result:'第二次攻击已取消；第一次攻击的伤害卡已生成，照常应用。'}:`已完成两次打击尝试，${flatCheckFailures?`${flatCheckFailures}次平检失败，`:''}${hits.length}次命中；合并伤害只需应用一次。`;
 }
 async function finishPrecision({actor,message,user,receipt}){
  const pointer=own(message).dualStrikePrecision,snapshot=receipt&&own(receipt).dualStrikePrecisionSnapshot;
  if(!isActiveGM(game)||!actor.testUserPermission(user,'OWNER')||!snapshot||!game.users.get(authorId(receipt))?.isGM||
     receipt.blind!==true||!receipt.whisper?.length||values(receipt.whisper).some(id=>!game.users.get(id)?.isGM)||
     snapshot.usageId!==message.id||snapshot.actorUuid!==actor.uuid||snapshot.userId!==authorId(message)||!user.isGM&&snapshot.userId!==user.id||pointer?.receiptId!==receipt.id)throw Error('此精准伤害凭据与原活动或操作者不符。');
  const published=values(game.messages).find(m=>own(m).dualStrike?.usageMessageId===message.id&&game.users.get(authorId(m))?.isGM);
  const done=async manual=>{await message.update({[`flags.${MODULE_ID}.dualStrikePrecision.status`]:'done'});return manual?manualSettlement:'已生成合并伤害，请从伤害卡应用一次。';};
  if(published)return done(!!own(published).dualStrike.manualParts);
  if(pointer.status!=='waiting'||own(receipt).dualStrikePublishing)throw new UserFacingError('合并伤害正在发出，待 GM 在伤害卡上确认。');
  const origin=await fromUuid(snapshot.originUuid),target=await fromUuid(snapshot.targetUuid);
  const checkResults=()=>{
   if(!isActiveGM(game)||!actor.testUserPermission(user,'OWNER')||!origin||!target||target.actor?.uuid!==snapshot.targetActorUuid)throw new UserFacingError('原活动的操作者或目标已改变。');
   requireSceneTarget(actor,origin,target);
   requireKeptHits(message,precise);
  };
  const precise=snapshot.hits.map(hit=>({...hit,attackMessage:game.messages.get(hit.attackId),roll:damageRollClass().fromData(structuredClone(hit.roll))}));
  checkResults();
  const keep=await select({actor,user},'双重切割','哪一击保留精准伤害',precise.map(hit=>({value:hit.attackId,label:`第${hit.index+1}击 · ${hit.weapon.name}`})));
  if(keep===null)return precisionWaiting;
  checkResults();
  for(const hit of precise)if(hit.attackId!==keep)hit.roll=removePrecisionDamage(hit.roll);
  const result=await publishDamage({actor,message,target,hits:precise,map:snapshot.map,action:'dual:double-slice',minimumPrivacy:snapshot.minimumPrivacy,beforePublish:async()=>{
   checkResults();await receipt.update({[`flags.${MODULE_ID}.dualStrikePublishing`]:true});checkResults();
  }});
  return done(result===manualSettlement);
 }
 async function resumePrecision(id,user){
  const message=game.messages.get(id),receipt=game.messages.get(message&&own(message).dualStrikePrecision?.receiptId);
  const snapshot=receipt&&own(receipt).dualStrikePrecisionSnapshot,actor=snapshot&&await fromUuid(snapshot.actorUuid);
  if(!isActiveGM(game)||!user||!actor||!user.isGM&&user.id!==authorId(message))throw new UserFacingError('仅原操作者或 GM 可以继续此双重切割。');
  return queue.run(actor.uuid,async()=>{
   const result=await finishPrecision({actor,message,user,receipt});
   if(result!==precisionWaiting)await message.update({[`flags.${MODULE_ID}.usage`]:{...own(message).usage,status:result.status??'done',result:result.result??result}});
   return result;
  });
 }
 function register({Hooks,socket:api}={}){
  socket=api;ownerOperations.register({Hooks,socket});
  socket?.register('dual-strike:setup',async function({actorUuid,messageId,form}){
   if(this.socketdata.userId!==game.users.activeGM?.id)throw Error('双武器活动选择必须来自当前主 GM。');
   const actor=await fromUuid(actorUuid),message=game.messages.get(messageId);
   if(authorId(message)!==game.user.id||!actor?.testUserPermission(game.user,'OWNER'))throw new UserFacingError('此双武器活动的操作者已改变。');
   return showDualStrikeSetup(form,{game,message});
  });
  socket?.register('dual-strike:precision',function(id){return resumePrecision(id,game.users.get(this.socketdata.userId));});
  const hook=Hooks?.on('renderChatMessageHTML',(message,html)=>{
   const root=html?.[0]??html;addFlatCheckReviewButtons({game,message,root});root?.querySelector?.('[data-tpa-dual-precision]')?.remove();
   if(own(message).dualStrikePrecision?.status!=='waiting'||message.isContentVisible===false||!game.user.isGM&&authorId(message)!==game.user.id)return;
   const content=root?.querySelector?.('.message-content');if(!content)return;
   const button=content.ownerDocument.createElement('button');button.type='button';button.dataset.tpaDualPrecision='';button.textContent='继续选择精准伤害';
   button.addEventListener('click',async()=>{
    button.disabled=true;
    try{if(isActiveGM(game))await resumePrecision(message.id,game.user);else if(socket&&game.users.activeGM)await socket.executeAsUser('dual-strike:precision',game.users.activeGM.id,message.id);else throw new UserFacingError('需要在线的主 GM 继续结算精准伤害。');}
    catch(error){onError(error);}finally{button.disabled=false;}
   });content.append(button);
  });
  return ()=>{if(hook!==undefined)Hooks.off('renderChatMessageHTML',hook);};
 }
 return {resolveAction,executeUsage,maintain,register,resumePrecision};
}
