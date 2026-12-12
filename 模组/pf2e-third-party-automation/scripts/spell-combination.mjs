import {MODULE_ID} from './rules.mjs';
import {withDamageMessageTarget} from './damage-message-targets.mjs';
import {getSourceId,isActiveGM,resolveMessageTargets,nativeStrikeChoiceLabel} from './native-context.mjs';
import {SerialActions} from './runtime.mjs';
import {getNativeCastEvents,matchesNativeCastMessageInput} from './amp-cast-events.mjs';
import {preserveDamagePartForMerge,preserveMergedDamageBypass} from './native-damage-components.mjs';
import {isCuttingWeapon} from './rune-transfer.mjs';
import {isActualUseMessage} from './usage-events.mjs';
import {createAttackSequence} from './activity-attack-sequence.mjs';
import {createNativeOwnerOperations,nativeTransientItems} from './native-owner-operations.mjs';
import {requestTargetSaveForCard,rollNativeTargetSave} from './native-target-saves.mjs';
import {nativeRollEvent} from './manual-native-roll.mjs';
import {mergeDamageMessagePrivacy} from './damage-message-privacy.mjs';
import {VOLATILE_SPARK_SOURCES as V,hasVolatileSpark,heldFirearm} from './volatile-spark.mjs';
import {createVolatileSparkReload} from './volatile-spark-reload.mjs';
import {createVolatileSparkDamage,prepareVolatileSparkDamage} from './volatile-spark-damage.mjs';
import {canPreflightFlatChecks} from './dual-strike-flat-checks.mjs';
import {createSpellCombinationSetup,spellSwipeCapacity,validateSpellCombinationSetup} from './spell-combination-choices.mjs';
import {strikeAttackMaps} from './strike-choice-fields.mjs';
import {keptManeuverResult,maneuverResult,maneuverTarget,restrictedResult,telekineticManeuvers} from './telekinetic-maneuver.mjs';
import {clearEndedEncounter,encounterIds,isSpent,recharge,rechargeRecorded,spend,spendRecorded} from './spellstrike-charge.mjs';
import {UserFacingError} from './errors.mjs';
export {preserveDamagePartForMerge} from './native-damage-components.mjs';

export const SPELL_COMBINATION_SOURCES=Object.freeze({
 strike:'Compendium.pf2e.actionspf2e.Item.QDW9H8XLIjuW2fE4',
 swipe:'Compendium.pf2e.feats-srd.Item.Fs88vjez9px2mmrC',
 combination:'Compendium.pf2e.actionspf2e.Item.zUWj4zmBNWOTzeFJ',
 disintegrate:'Compendium.pf2e.spells-srd.Item.r7ihOgKv19eJQnik',
 ignition:'Compendium.pf2e.spells-srd.Item.6DfLZBl8wKIV03Iq',
 needleDarts:'Compendium.pf2e.spells-srd.Item.iYRDFxeVpJ5KIjmr',
 telekineticManeuver:'Compendium.pf2e.spells-srd.Item.mrDi3v933gsmnw25',
});
const S=SPELL_COMBINATION_SOURCES,values=c=>Array.from(c?.values?.()??c??[]),own=d=>d?.flags?.[MODULE_ID]??{};
const Message=()=>globalThis.CONFIG?.ChatMessage?.documentClass??globalThis.ChatMessage;
const clone=data=>globalThis.foundry?.utils?.deepClone?.(data)??structuredClone(data);
const escape=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const hit=outcome=>['success','criticalSuccess'].includes(outcome);
const activeItem=item=>!!item&&!item.suppressed&&!item.isSuppressed&&!item.system?.suppressed;
const spellstrike=actor=>values(actor?.items).find(i=>i.type==='action'&&i.actor===actor&&activeItem(i)&&getSourceId(i)===S.strike);
const hasSpellstrike=actor=>!!spellstrike(actor);
const isConflux=item=>item?.type==='spell'&&activeItem(item)&&hasSpellstrike(item.actor)&&item.system.traits.value.includes('focus')&&item.system.traits.value.includes('magus')&&/[1-3]/.test(item.system.time?.value??'');
const actionKind=item=>activeItem(item)&&['action','feat'].includes(item?.type)?['strike','swipe','combination'].find(kind=>getSourceId(item)===S[kind]):null;
const hasAttackOrSave=spell=>spell.isAttack||spell.system.traits?.value.includes('attack')||!!spell.system.defense?.save;
const hasEligibleTime=spell=>/^[12]$|^[12] (?:or|to) [23]$/.test(String(spell.system.time?.value??''));
const eligibleSpell=spell=>spell?.type==='spell'&&hasAttackOrSave(spell)&&hasEligibleTime(spell);
const melee=strike=>strike?.type==='strike'&&strike.ready!==false&&strike.item?.type==='weapon'&&strike.item.isMelee;
const unarmed=item=>(item.category??item.system.category)==='unarmed';
const fist=strike=>melee(strike)&&unarmed(strike.item)&&['fist','basic-unarmed'].includes(strike.item.slug??strike.item.system.slug);
const held=strike=>melee(strike)&&!unarmed(strike.item)&&strike.item.system.equipped?.carryType==='held'&&strike.item.system.equipped.handsHeld>0;
const allowedCombinationWeapon=strike=>held(strike)&&isCuttingWeapon(strike.item);
const strikeKey=strike=>`${strike.item.id}:${strike.item.altUsageType??''}`;
const skipEvent=(game,kind)=>nativeRollEvent(game,kind==='damage'?'damage':'check');

const publicTargetName=(game,target)=>!game.pf2e?.settings?.tokens?.nameVisibility||target.playersCanSeeName===true;
/** Shared damage cards are created by the GM: use PF2e's per-viewer visibility,
 * never the creating client's isOwner/isGM result for the target name. */
export function spellCombinationDamageHeading({game,target,kind}){
 const visibility=publicTargetName(game,target)?'':' data-visibility="gm"';
 return `<h4>${escape(kind==='combination'?'神威连击':kind==='swipe'?'法术横扫':kind==='booming'?'裂胆鸣爆':'法术打击')}<span${visibility}>：${escape(target.name??target.actor?.name??'目标')}</span> · 合并伤害</h4>`;
}
export function spellCombinationTargetChoices({game,targets,user}){
 return targets.map((target,index)=>({value:target.uuid,label:publicTargetName(game,target)||user?.isGM===true||!!user&&target.actor?.testUserPermission?.(user,'OWNER')===true?target.name??target.actor?.name??`目标 ${index+1}`:`目标 ${index+1}`}));
}

function spellPaymentDescription(spell,receipt){
 if(!receipt)return '法术已消耗。';
 const entry=spell.spellcasting;
 const source=entry?.name??'施法栏';
 if(spell.atWill)return `通过${source}随意施放。`;
 if(receipt.focusPoints>0)return `通过${source}施放，已消耗 ${receipt.focusPoints} 点聚能。`;
 if(spell.isCantrip||spell.isFocusSpell)return `通过${source}施放，无需消耗法术位。`;
 if(entry?.isInnate)return `${source}已消耗一次天生法术使用次数。`;
 const slot=Number.isInteger(receipt.slotId)?`（第 ${receipt.slotId+1} 位）`:'';
 return `${source}已消耗 ${receipt.rank} 环法术位${slot}。`;
}

export function criticalSpellPersistentFormula(spell,damage){
 if(getSourceId(spell)===S.ignition)return `${spell.rank}d${spell.system.range?.value==='touch'?6:4}[persistent,fire]`;
 if(getSourceId(spell)===S.needleDarts&&!damage?.instances?.some(i=>i.persistent&&i.type==='bleed')){
  // PF2e puts the critical bleed on the spell card, outside getDamage().
  const link=spell.system?.description?.value?.match(/@Damage\[((?:\(@item\.level\)|@item\.level)\[bleed\])\]/);
  const DamageRoll=globalThis.CONFIG?.Dice?.rolls?.find(c=>c.name==='DamageRoll');
  if(link&&DamageRoll?.replaceFormulaData&&spell.getRollData)return DamageRoll.replaceFormulaData(link[1],spell.getRollData({castRank:spell.rank}));
  return `${spell.rank}[persistent,bleed]`;
 }
 return null;
}

/** DamageRoll.alter(2) normally marks a critical hit. A critically failed basic
 * save doubles damage without granting critical-hit immunity that protection. */
export function scaleSpellDamage(roll,multiplier,{critical=false}={}){
 if(multiplier===1)return roll;
 const scaled=roll.alter(multiplier,0);
 if(multiplier!==2||critical||!scaled.instances.length)return scaled;
 const data=clone(scaled.toJSON());
 for(const instance of data.terms?.[0]?.rolls??[])for(const term of instance.terms??[])if(term.class==='ArithmeticExpression'&&term.operator==='*'&&term.operands?.[0]?.number===2){
  // PF2e recognizes a left-hand literal 2 as critical doubling regardless of
  // options.crit. Reuse the evaluated base twice as addition: no reroll and no
  // accidental critical-hit exemption on a basic save's failure multiplier.
  const base=term.operands[1];term.operator='+';term.operands=[base,clone(base)];if(term.options)delete term.options.crit;
 }
 const D=globalThis.CONFIG.Dice.rolls.find(c=>c.name==='DamageRoll');return D.fromData(data);
}

/** Source based activities; normal player choices finish before any resource or die is spent. */
export function createSpellCombination({game,fromUuid=globalThis.fromUuid,Hooks=globalThis.Hooks,choose,chooseSetup,runTargetSave,onError=()=>{},afterAttack=async()=>{},nativeCasts=getNativeCastEvents({game,fromUuid}),nativeOperations,volatileSparkEnabled=false,volatileSparkReload,getRollContext}={}){
 const queue=new SerialActions(),damageContexts=new WeakMap(),scopes=new WeakMap();
 const setup=createSpellCombinationSetup({game,fromUuid});
 const ownerOperations=nativeOperations??createNativeOwnerOperations({game,fromUuid,scope:'spell-combination'});
 const volatile=actor=>volatileSparkEnabled&&hasVolatileSpark(actor);
 const reloading=volatileSparkReload??createVolatileSparkReload({game,fromUuid});
 const volatileDamage=createVolatileSparkDamage({game,getRollContext});
 const booming=item=>volatileSparkEnabled&&getSourceId(item)===V.booming&&isConflux(item);
 const allowedStrike=(actor,strike,kind)=>held(strike)||unarmed(strike.item)&&melee(strike)||kind==='strike'&&volatile(actor)&&heldFirearm(strike);
 const privacy=(...cards)=>mergeDamageMessagePrivacy(cards.filter(Boolean).map(card=>({blind:card.blind===true,whisper:[...card.whisper??[]]})));
 const privateSummary='本次活动已处理，结果只有能看到掷骰的人可见。';
 function observeResultAudience(activity,result){
  if(restrictedResult(activity,result))scopes.get(activity).privateSummary=true;
 }
 const hideSaveResult=message=>scopes.get(message).privateSummary||message.blind||game.pf2e?.settings?.metagame?.results===false;
 const damageFromResult=result=>result.nativeRoll??globalThis.CONFIG.Dice.rolls.find(c=>c.name==='DamageRoll').fromData(result.roll);
 const requireGM=document=>{if(!isActiveGM(game))throw Error('主 GM 已交接；旧客户端停止组合活动，已发生的消耗与攻击不会重试。');scopes.get(document)?.assertLive();};
 const resolveAction=item=>{
  if(volatile(item?.actor)&&activeItem(item)&&item.type==='action'&&getSourceId(item)===V.reload)return 'spell-combination:reload';
  const kind=actionKind(item);if(kind)return `spell-combination:${kind}`;
  if(item?.type==='action'&&activeItem(item)&&own(item).spellstrikeRecharge===true&&hasSpellstrike(item.actor))return 'spell-combination:recharge';
  return isConflux(item)?'spell-combination:conflux':null;
 };
 const requiresActualUse=(item,action)=>action==='spell-combination:combination'&&actionKind(item)==='combination'||action==='spell-combination:reload'&&getSourceId(item)===V.reload;
 nativeCasts.addMatcher(isConflux);
 nativeCasts.addActorMatcher?.(hasSpellstrike);
 nativeCasts.addActivityMatcher?.(item=>['strike','swipe'].includes(actionKind(item)));
 const captureUsage=(item,context)=>nativeCasts.captureUsage(item,context);
 async function select(actor,user,title,prompt,choices){
  requireGM(actor);
  if(!choices.length)throw new UserFacingError(`${title}：没有合法选项。`);
  if(choices.length===1)return choices[0].value;
  const result=await choose({actor,user,title,prompt,choices});
  requireGM(actor);
  if(result===null||result===undefined)return null;
  if(!choices.some(c=>c.value===result))throw new UserFacingError('组合活动选择已失效。');return result;
 }
 const demand=(ok,reason='无权执行此组合活动；原操作者、能力或来源已改变，既有消耗与攻击不会重试。')=>{if(!ok)throw Error(reason)};
 const rechargeLost='法术打击充能未保存；既有消耗不会重试。';
 const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 const actorProof=actor=>({actor,uuid:actor?.uuid,token:actor?.isToken?actor.token:null,scene:actor?.isToken?actor.token?.parent:null,baseActor:actor?.isToken?actor.token?.baseActor:null,actorId:actor?.isToken?actor.token?.actorId:null});
 function currentActor(p){
  if(!p.actor?.uuid||p.actor.uuid!==p.uuid)return false;
  if(!p.token)return !p.actor.isToken&&game.actors?.get(p.actor.id)===p.actor;
  return p.actor.isToken&&p.actor.token===p.token&&p.token.documentName==='Token'&&p.token.actorLink===false&&p.token.actor===p.actor&&p.token.parent===p.scene&&game.scenes.get(p.scene?.id)===p.scene&&p.scene.tokens.get(p.token.id)===p.token&&p.token.baseActor===p.baseActor&&p.token.actorId===p.actorId&&!!p.baseActor&&game.actors.get(p.actorId)===p.baseActor;
 }
 function assertUse(actor,item,message,user,action,scope,{receipt=true}={}){
  const gm=scope?.gm??game.user;
  demand(gm?.active===true&&gm.isGM===true&&game.user===gm&&game.users?.get(gm.id)===gm&&game.users.activeGM===gm&&user?.active===true&&game.users.get(user.id)===user);
  demand(currentActor(scope?.actorProof??actorProof(actor))&&actor.testUserPermission(user,'OWNER')===true&&item?.actor===actor&&actor.items?.get(item.id)===item&&activeItem(item)&&resolveAction(item)===action&&game.messages.get(message?.id)===message&&(message.author?.id??message.user?.id??message.user)===user.id&&message.flags?.pf2e?.origin?.uuid===item.uuid);
  if(scope){
   demand(gm.id===scope.gmId&&user.id===scope.userId&&item.uuid===scope.itemUuid&&getSourceId(item)===scope.itemSource);
   if(scope.parentFeature)demand(actor.items.get(scope.parentFeature.id)===scope.parentFeature&&activeItem(scope.parentFeature)&&getSourceId(scope.parentFeature)===S.strike);
   if(receipt)demand(equal(own(message).spellCombinationUse,scope.receipt));
   for(const p of scope.tokens)demand(p.token.documentName==='Token'&&p.token.uuid===p.uuid&&p.token.actor===p.actor&&p.token.parent===p.scene&&game.scenes.get(p.scene?.id)===p.scene&&p.scene.tokens.get(p.token.id)===p.token&&currentActor(p.actorProof),'组合活动的原场景目标已改变；已有消耗与攻击不会重试。');
  }
  if(requiresActualUse(item,action)&&!isActualUseMessage(message))throw new UserFacingError('此组合活动需要从原技能的实际使用入口执行。');
 }
 async function sourceToken(actor,message,target){
  if(message.speaker?.scene&&message.speaker?.token){
   requireGM(actor);const doc=await fromUuid(`Scene.${message.speaker.scene}.Token.${message.speaker.token}`);requireGM(actor);
   if(doc?.actor?.uuid===actor.uuid&&doc.parent?.id===target.parent?.id)return doc;
   throw Error('组合活动的来源 Token 不匹配。');
  }
  const docs=values(actor.getActiveTokens?.(true,true)).map(t=>t.document??t).filter(t=>t.actor?.uuid===actor.uuid&&t.parent?.id===target.parent?.id);
  if(docs.length!==1)throw new UserFacingError('无法唯一确定组合活动的来源指示物；请从场景角色使用。');return docs[0];
 }
 function requireSceneTarget(actor,origin,target){
  // Preserve the original native Strike recipient without policing spatial legality.
  const scene=origin.parent;
  if(origin.actor?.uuid!==actor.uuid||!scene||game.scenes?.get(scene.id)!==scene||scene.tokens?.get(origin.id)!==origin||target.parent!==scene||scene.tokens.get(target.id)!==target||!target.object||!target.actor)throw new UserFacingError('组合活动的来源或场景目标已改变。');
 }
 const strikes=actor=>values(actor.system.actions).flatMap(s=>[s,...s.altUsages??[]]).filter(s=>melee(s)||volatileSparkEnabled&&heldFirearm(s));
 async function spellChoices(actor){
  const entries=values(actor.spellcasting?.contents).filter(e=>e.type==='spellcastingEntry');
  const available=[];
  for(const entry of entries){
   requireGM(actor);const data=await entry.getSheetData();requireGM(actor);
   for(const group of data.groups??[]){
    if(group.uses?.value===0&&!(entry.isPrepared&&!entry.isFlexible)&&group.id!=='cantrips')continue;
    for(const [slotId,slot] of (group.active??[]).entries()){
     const spell=slot?.spell;if(!spell||slot.expended&&!spell.atWill||!hasAttackOrSave(spell))continue;
     const rank=slot.castRank??group.maxRank??spell.rank;
     const variants=Array.from(spell.overlays?.entries()??[]).filter(([,v])=>v.overlayType==='override').sort((a,b)=>(a[1].sort??0)-(b[1].sort??0));
     const prepared=entry.isPrepared&&!entry.isFlexible&&group.id!=='cantrips';
     for(const [id] of variants.length?variants:[[null]]){
      const item=spell.loadVariant?.({castRank:rank,...id?{overlayIds:[id]}:{}})??spell;
      if(!eligibleSpell(item))continue;
      const time=String(item.system.time.value).replace(/\bor\b/g,'或').replace(/\bto\b/g,'至');
      available.push({spell:item,rank,slotId:prepared?slotId:null,key:`${entry.id}:${spell.id}:${rank}:${slotId}:${id??''}`,label:`${item.name} · ${rank}环（${entry.name??'施法栏'}${prepared?`，第${slotId+1}位`:''}） · ${time} 动作`});
     }
    }
   }
  }
  return available;
 }
 async function prepare({actor,user,message,kind,available,targets}){
  const fists=kind==='combination'?strikes(actor).filter(fist):[];
  const spells=['strike','swipe'].includes(kind)?await spellChoices(actor):[];
  if(!available.length)throw new UserFacingError('没有可用于此活动的武器。');
  if(kind==='combination'&&!fists.length)throw new UserFacingError('没有可用的拳头攻击。');
  if(['strike','swipe'].includes(kind)&&!spells.length)throw new UserFacingError('没有合法的灌注法术或可用法术位。');
  const form={kind,targets:kind==='strike'?[{value:targets[0].uuid}]:spellCombinationTargetChoices({game,targets,user}),
   // Overwhelming Combination's first attack may be the fist, so its attack numbers stay generic.
   weapons:available.map(s=>({value:strikeKey(s),label:nativeStrikeChoiceLabel(s)+(kind==='strike'&&heldFirearm(s)?'（选择即确认目标在第一射程增量内）':''),...kind==='combination'?{}:{maps:strikeAttackMaps(s)}})),
   fists:fists.map(s=>({value:strikeKey(s),label:nativeStrikeChoiceLabel(s)})),
    spells:spells.map(s=>({value:s.key,label:s.label,capacity:spellSwipeCapacity(s.spell),telekineticManeuver:kind==='strike'&&getSourceId(s.spell)===S.telekineticManeuver}))};
  requireGM(message);
  const result=chooseSetup?await chooseSetup(form):await setup.choose(actor,user,message,form);
  requireGM(message);
  const selected=validateSpellCombinationSetup(form,result);
  if(!selected)return null;
  const choice=spells.find(s=>s.key===result.spell);
  if(kind==='swipe'&&spellSwipeCapacity(choice.spell)==='uncertain'&&!user.isGM){
   const recipient=result.recipient==='both'?'两名命中者':form.targets.find(t=>t.value===result.recipient).label;
   const text=choice.spell.system.target?.value??'未标明目标数量';
   const decision=await select(actor,game.user,'法术横扫',`${choice.spell.name}（${text}）`,[{value:'confirm',label:`确认法术分配给${recipient}`},{value:'cancel',label:'取消本次活动'}]);
   if(decision!=='confirm')return null;
  }
  const maneuver=kind==='strike'&&getSourceId(choice?.spell)===S.telekineticManeuver?telekineticManeuvers.find(option=>option.value===result.maneuver):null;
  return {key:result.weapon,second:fists.find(s=>strikeKey(s)===result.fist),choice,maneuver,order:result.order,map:Number(result.map),
   spellTarget:kind==='swipe'&&result.recipient!=='both'?result.recipient:null,
   target:targets.find(t=>t.uuid===result.recipient),saveTargets:targets.filter(t=>result.saves?.includes(t.uuid))};
 }
 async function record(message,state,extra={}){
  requireGM(message);const scope=scopes.get(message),next={...own(message).spellCombinationUse,state,...extra};
  await message.update({[`flags.${MODULE_ID}.spellCombinationUse`]:next});
  if(scope){scope.assertLive({receipt:false});demand(equal(own(message).spellCombinationUse,next));scope.receipt=clone(next);}requireGM(message);
 }
 async function attack(actor,strike,target,map,message,index,kind,sequence,user,beforeRoll,origin,onRequest){
  requireGM(message);
  if(heldFirearm(strike)&&!game.modules.get('pf2e-ranged-combat')?.active)throw new UserFacingError('火器组合活动需要启用 Ranged Combat 的弹药处理。');
  let created;
  if(!['combination','booming'].includes(kind)){
   const infused=actor.clone({items:[...clone(actor._source.items),{_id:globalThis.foundry?.utils?.randomID?.()??'ComboArcane00001',name:'Spellstrike infusion',type:'effect',system:{duration:{value:-1,unit:'unlimited'},rules:[{key:'AdjustStrike',mode:'add',property:'traits',value:'arcane',definition:[`item:id:${strike.item.id}`]},{key:'AdjustStrike',mode:'add',property:'weapon-traits',value:'magical',definition:[`item:id:${strike.item.id}`]}]}}]},{keepId:true});
   strike=strikes(infused).find(s=>strikeKey(s)===strikeKey(strike));if(!strike)throw Error('无法构建灌注奥术能量的原生打击。');
  }
  const frame=sequence.begin(strike,target);
  const options=new Set([`action:${kind==='combination'?'overwhelming-combination':kind==='swipe'?'spell-swipe':kind==='booming'?'booming-blast':'spellstrike'}`,`${MODULE_ID}:spell-combination:${message.id}`,...frame.attackOptions]);
  if(kind==='combination')options.add('overwhelming-combination');else if(kind!=='booming'){options.add('arcane');options.add('magical');options.add('item:trait:magical');}
  if(kind==='swipe'&&strike.item.system.traits.value.includes('sweep'))options.add('sweep-bonus');
  // Flat checks resolve before the attack, as for dual Strikes: Utility Buttons
  // would otherwise hide the card this activity waits for. Sure Strike and
  // Blind-Fight exemptions skip the check entirely.
  const preflight=canPreflightFlatChecks(game,actor,strike.item)?{tokenUuid:origin.uuid,automaticFlatChecks:true}:{};
  onRequest?.();
  const nativeResult=await ownerOperations.run({actor,message,user},{type:'attack',weaponId:strike.item.id,altUsageType:strike.item.altUsageType??'',map,targetUuid:target.uuid,minimumPrivacy:privacy(message),...preflight,options:[...options],transientItems:nativeTransientItems(strike,actor),flags:{spellCombinationAttack:{activityMessageId:message.id,index,kind}}},async()=>{
  const check=await strike.variants[map].roll({target:target.object,options,event:skipEvent(game,'attack'),createMessage:false,callback:async(_roll,_outcome,raw)=>{
   requireGM(message);
   const data=raw.toObject();delete data._id;
   data.author=message.author?.id??message.user?.id??message.user;
   data.flags={...data.flags,'xdy-pf2e-workbench':{...data.flags?.['xdy-pf2e-workbench'],noAutoDamageRoll:true},[MODULE_ID]:{...data.flags?.[MODULE_ID],usageGenerated:true,spellCombinationAttack:{activityMessageId:message.id,index,kind}}};
   Object.assign(data,privacy(message,data));
   created=await Message().create(data);
   requireGM(message);
  }});
  return !check&&!created?{status:'cancelled'}:created?{status:'rolled',messageId:created.id}:{status:'uncertain'};
  },beforeRoll);
  requireGM(message);
  if(nativeResult.status==='cancelled')throw Object.assign(new UserFacingError('本次攻击已取消。'),{nativeCancelled:true});
  if(nativeResult.status==='flat-check-failed'){
   // The Strike was still attempted: its spell and charge are spent and
   // next-Strike effects are used, but nothing is rolled against the target.
   const receipt=game.messages.get(nativeResult.messageId);
   observeResultAudience(message,own(receipt).dualStrikeFlatCheck?.privacy??receipt);
   await beforeRoll?.();requireGM(message);
   sequence.recordFlatCheckFailure(frame);await frame.consume();requireGM(message);
   return {strike,target,map,message:null,outcome:'flat-check-failed',frame,activityMessage:message,user};
  }
  created=game.messages.get(nativeResult.messageId);
  if(!created)throw Error('组合活动的原生攻击未完成，已发生的攻击不会重试。');
  observeResultAudience(message,created);
  frame.capture(created);
  await afterAttack(created);
  requireGM(message);
  const outcome=created.flags.pf2e.context.outcome;
  sequence.record(frame,outcome);
  await frame.consume();
  requireGM(message);
  return {strike,target,map,message:created,outcome,frame,activityMessage:message,user};
 }
 async function weaponDamage(attack,{allowCancelled=false}={}){
  requireGM(attack.activityMessage);
  const {strike,target,map,message,outcome}=attack;if(!hit(outcome))return null;
  const {strike:damageStrike,options:sequenceOptions}=attack.frame.damage(strike);
  const options=new Set([`${MODULE_ID}:bear-attack:${message.id}`,...sequenceOptions]);
  const nativeResult=await ownerOperations.run({actor:strike.item.actor,message:attack.activityMessage,user:attack.user},{type:'damage',weaponId:damageStrike.item.id,altUsageType:damageStrike.item.altUsageType??'',map,targetUuid:target.uuid,minimumPrivacy:privacy(attack.activityMessage,message),critical:outcome==='criticalSuccess',checkContext:clone(message.flags.pf2e.context),options:[...options],transientItems:nativeTransientItems(damageStrike,strike.item.actor)},async()=>{
   const roll=await damageStrike[outcome==='criticalSuccess'?'critical':'damage']({target:target.object,checkContext:message.flags.pf2e.context,mapIncreases:map,options,event:skipEvent(game,'damage'),createMessage:false});return roll?{status:'rolled',nativeRoll:roll}:{status:'cancelled'};
  });
  requireGM(attack.activityMessage);
  if(allowCancelled&&nativeResult.status==='cancelled')return null;
  if(nativeResult.status!=='rolled')throw Error('攻击已发生，但原生武器伤害尚未完成。');
  const result=damageFromResult(nativeResult);
  damageContexts.set(result,{...clone(message.flags.pf2e.context),...nativeResult.context,manualPrivacy:privacy(attack.activityMessage,message,nativeResult.privacy),sourceType:'attack',domains:nativeResult.context?.domains??['damage','strike-damage'],options:[...attack.frame.damageOptions([...(nativeResult.context?.options??[]),...(message.flags.pf2e.context.options??[]),...strike.item.getRollOptions?.('item')??[],...strike.item.actor.getRollOptions?.(['damage','strike-damage'])??[],...options])]});
  return result;
 }
 async function publishSpell({actor,user,message,choice,payment,targets,kind}){
  requireGM(message);
  const raw=await choice.spell.toMessage(null,{create:false,data:{castRank:choice.rank}}),data=raw.toObject();delete data._id;
  requireGM(message);
  data.author=user.id;data.flags??={};data.flags[MODULE_ID]={...data.flags[MODULE_ID],...payment.flags,usageGenerated:true,usageInput:{...data.flags[MODULE_ID]?.usageInput,targetUuids:targets.map(t=>t.uuid)},spellCombination:{activityMessageId:message.id,kind}};
  data.flags.pf2e??={};data.flags.pf2e.origin={...data.flags.pf2e.origin,uuid:choice.spell.uuid,type:'spell',actor:actor.uuid,castRank:choice.rank};
  Object.assign(data,privacy(message,data));
  const card=await Message().create(data);
  requireGM(message);
  observeResultAudience(message,card);
  await nativeCasts.ensurePaid({actor,item:choice.spell,message:card,user});
  requireGM(message);
  return card;
 }
 async function save(spell,target,attack,card,defense=spell.system.defense.save){
  requireGM(attack.activityMessage);
  const dc=spell.spellcasting?.statistic?.getChatData({item:spell})?.dc?.value;
  const adjust=getSourceId(spell)===S.disintegrate&&attack.outcome==='criticalSuccess';
  const marker=`${MODULE_ID}:spell-combination-save:${card.id}`;
  const minimumPrivacy=privacy(card,attack.message,attack.activityMessage);
  const source={spellMessageId:card.id,targetUuid:target.uuid,activityMessageId:attack.activityMessage.id};
  if(target.actor.type==='character'){
   if(typeof runTargetSave!=='function')throw Error('缺少目标角色的玩家豁免连接，尚未由GM代投。');
   const result=await requestTargetSaveForCard(runTargetSave,{sourceActor:spell.actor,sourceItem:spell,sourceMessage:card,target},{statistic:defense.statistic,action:'spell-combination-save',dc:{value:dc},traits:[...spell.system.traits.value],options:[...spell.getRollOptions?.('item')??[],...(defense.basic?['damaging-effect']:[]),marker],rank:spell.rank,overlayIds:[...spell.appliedOverlays?.values?.()??[]],minimumPrivacy,...adjust?{adjustment:'one-degree-worse'}:{}},{hideResult:hideSaveResult(attack.activityMessage)});
   requireGM(attack.activityMessage);
   if(result?.status==='cancelled')return null;
   if(result?.status!=='rolled')throw Error('目标玩家的原生豁免未确认。');
   const check=result.check;await check.update({[`flags.${MODULE_ID}.usageGenerated`]:true,[`flags.${MODULE_ID}.spellCombinationSave`]:source});requireGM(attack.activityMessage);
   observeResultAudience(attack.activityMessage,check);
   const outcome=check.flags?.pf2e?.context?.outcome;if(!['criticalFailure','failure','success','criticalSuccess'].includes(outcome))throw Error('原生豁免尚未完成，不会重复投骰。');return {outcome,check};
  }
  const roller=adjust?target.actor.clone({items:[...clone(target.actor._source.items),{_id:globalThis.foundry?.utils?.randomID?.()??'ComboSave0000001',name:spell.name,type:'effect',system:{duration:{value:-1,unit:'unlimited'},rules:[{key:'AdjustDegreeOfSuccess',selector:'saving-throw',predicate:[marker],adjustment:{all:'one-degree-worse'}}]}}]},{keepId:true}):target.actor;
  const statistic=roller.getStatistic(defense.statistic);if(!statistic?.check||!Number.isFinite(dc))throw Error('无法确定该法术的原生豁免与 DC。');
  let outcome,check;
  const dialogMarker=`${marker}:${target.uuid}`;
  const {roll,cancelled}=await rollNativeTargetSave({Hooks,marker:dialogMarker,assertLive:()=>requireGM(attack.activityMessage),native:()=>statistic.check.roll({origin:spell.actor,item:spell,token:target,dc:{value:dc},extraRollOptions:[...spell.getRollOptions?.('item')??[],...(defense.basic?['damaging-effect']:[]),marker,dialogMarker],skipDialog:false,event:null,createMessage:false,callback:async(_roll,result,raw)=>{
    requireGM(attack.activityMessage);
    outcome=result;const data=raw.toObject();delete data._id;
    data.flags??={};data.flags[MODULE_ID]={...data.flags[MODULE_ID],usageGenerated:true,spellCombinationSave:source};
    Object.assign(data,privacy(minimumPrivacy,data));
    check=await Message().create(data);
    requireGM(attack.activityMessage);
   }})});
  requireGM(attack.activityMessage);
  if(cancelled&&outcome===undefined&&!check)return null;
  if(!roll||!check||!['criticalFailure','failure','success','criticalSuccess'].includes(outcome))throw Error('原生豁免尚未完成，不会重复投骰。');
  observeResultAudience(attack.activityMessage,check);
  return {outcome,check};
 }
 async function cancelTargetSave(message,payment){
  await record(message,'cancelled');
  const next=hideSaveResult(message)?'请由能看到掷骰的人核对已有结果，手动补齐剩余步骤。':'目标豁免已取消。请核对已有的攻击、豁免和伤害卡，只手动补齐尚未结算的部分。';
  return {status:'cancelled',result:payment+next};
 }
 async function spellDamage(spell,target,outcome,{saveOutcome,shared,activityMessage,user,minimumPrivacy}={}){
  requireGM(activityMessage);
  if(saveOutcome==='criticalSuccess'||Object.keys(spell.system.damage??{}).length===0)return null;
  const native=shared?.native??await ownerOperations.run({actor:spell.actor,message:activityMessage,user},{type:'spell-damage',spellId:spell.id,rank:spell.rank,overlayIds:[...spell.appliedOverlays?.values?.()??[]],targetUuid:target.uuid,minimumPrivacy},async()=>{
   const data=await spell.getDamage({target,skipDialog:false,event:null});if(!data)return {status:'cancelled'};
   const roll=data.template.damage.roll;if(!roll)throw Error('该法术没有可识别的原生伤害骰。');
   return {status:'rolled',nativeRoll:await roll.evaluate(),context:data.context};
  });if(native.status!=='rolled')throw new UserFacingError('法术伤害未完成；请在施法卡上继续。');
  requireGM(activityMessage);
  let damage=shared?.roll??damageFromResult(native);if(shared){shared.native=native;shared.roll=damage;}
  requireGM(activityMessage);
  const multiplier=saveOutcome?{criticalSuccess:0,success:0.5,failure:1,criticalFailure:2}[saveOutcome]:outcome==='criticalSuccess'?2:1;
  if(multiplier===0)return null;
  if(multiplier!==1)damage=scaleSpellDamage(damage,multiplier,{critical:!saveOutcome&&outcome==='criticalSuccess'});
  damageContexts.set(damage,{...native.context,manualPrivacy:privacy(minimumPrivacy,native.privacy),options:[...native.context.options??[]],outcome:saveOutcome??outcome});
  return damage;
 }
 async function damageCard({actor,message,target,parts,attacks,saves=[],kind,volatileSpell=false}){
  requireGM(message);
  if(!parts.length)return;
  const targetContext={actor:target.actor.uuid,token:target.uuid};
  const proof={activityMessageId:message.id,kind,targetUuid:target.uuid,attacks:attacks.map(a=>({messageId:a.message.id,weaponUuid:a.strike.item.uuid,outcome:a.outcome})),saves,parts:parts.map(p=>({itemUuid:p.item.uuid,total:p.roll.total}))};
  const audience=privacy(message,...attacks.map(a=>a.message),...saves.map(s=>game.messages.get(s.messageId)),...parts.map(p=>damageContexts.get(p.roll)?.manualPrivacy));
  observeResultAudience(message,audience);
  const merge=game.modules.get('pf2e-toolbelt')?.active&&game.toolbelt?.api?.betterChat?.mergeDamageMessages;
  async function manualSettlement(){
   const rows=parts.map(({item,roll})=>{
    const instances=roll.instances?.map(i=>`${i.formula??''} ${i.type??''}（${i.persistent?'持续':i.total}）`).join(' + ');
    return `<li>${escape(item.name)} · ${escape(instances||roll.total)}</li>`;
   }).join('');
   // This is one settlement. Separate apply buttons would apply IWR multiple times.
   proof.manualParts=parts.map(({item,roll})=>({itemUuid:item.uuid,roll:roll.toJSON()}));
   const gmIds=values(game.users).filter(u=>u.isGM).map(u=>u.id);
   await Message().create({speaker:message.speaker,...audience,whisper:audience.whisper.length?audience.whisper:gmIds,
    content:spellCombinationDamageHeading({game,target,kind})+`<p>伤害合并失败，请 GM 手算：按下列结果对目标算一次抗力、免疫和弱点后扣 HP，并处理持续伤害。不用重新施法或掷攻击。</p><ul>${rows}</ul>`,
    flags:{[MODULE_ID]:{usageGenerated:true,spellCombinationDamage:proof}}});
   requireGM(message);return 'manual';
  }
  if(parts.length>1&&typeof merge!=='function')return manualSettlement();
  const docs=[];
  for(const part of parts){
   if(parts.length>1)preserveDamagePartForMerge(part.roll);
   const context=damageContexts.get(part.roll)??{};
   const sourceType=context.sourceType??(part.item.type==='spell'&&part.item.system.defense?.save?'save':'attack');
   const data=await part.roll.toMessage({speaker:message.speaker,flavor:escape(part.item.name),flags:{pf2e:{origin:{uuid:part.item.uuid,type:part.item.type,actor:actor.uuid},context:{type:'damage-roll',sourceType,outcome:context.outcome??'success',domains:context.domains??['damage'],options:[...context.options??part.item.getRollOptions?.('item')??[]],target:targetContext}}}},{create:false});
   requireGM(message);
   docs.push(new (Message())(typeof data.toObject==='function'?data.toObject():data));
  }
  let combined=docs[0];
  for(const next of docs.slice(1)){
   try{combined=await game.toolbelt.api.betterChat.mergeDamageMessages(combined,next,{updateMessages:false});}
   catch(error){requireGM(message);onError(error);return manualSettlement();}
   requireGM(message);
   if(!combined)return manualSettlement();
  }
  if(docs.length>1){
   preserveMergedDamageBypass(combined.rolls[0],parts.map(part=>part.roll));
   if(attacks.some(a=>a.outcome==='criticalSuccess'))combined.rolls[0].options.degreeOfSuccess=3;
  }
  const volatileProof=volatileSpell?prepareVolatileSparkDamage(combined.rolls[0],parts):null;
  const data=combined.toObject();delete data._id;Object.assign(data,privacy(audience,...docs));data.flags??={};data.flags.pf2e??={};
  data.rolls=combined.rolls.map(roll=>roll.toJSON());
  data.flags[MODULE_ID]={...data.flags[MODULE_ID],usageGenerated:true,spellCombinationDamage:proof};
  if(docs.length>1){
   const markers=attacks.filter(a=>hit(a.outcome)).map(a=>`${MODULE_ID}:bear-attack:${a.message.id}`);
   if(attacks.some(a=>a.outcome==='criticalSuccess'))markers.push('check:outcome:critical-success');
   data.flags.pf2e.context={...data.flags.pf2e.context,type:'damage-roll',sourceType:'attack',outcome:'success',options:[...new Set([...(data.flags.pf2e.context?.options??[]),...parts.flatMap(p=>damageContexts.get(p.roll)?.options??p.item.getRollOptions?.('item')??[]),...markers])],target:targetContext};
   data.flavor=spellCombinationDamageHeading({game,target,kind})+(data.flavor??'');
  }
  if(volatileProof)data.flags[MODULE_ID].volatileSparkSpellDamage={activityMessageId:message.id,targetUuid:target.uuid,spellUuid:parts.find(p=>p.item.type==='spell')?.item.uuid,weaponUuid:attacks[0].strike.item.uuid,...volatileProof};
  if(volatileProof?.mixedParts.length){
   const details=volatileProof.mixedParts.map(({type,weapon,spell})=>`${escape(game.i18n?.localize(globalThis.CONFIG.PF2E.damageTypes[type]??type)??type)}（武器 ${weapon}，法术 ${spell}）`).join('、');
   data.flavor+=`<p>轰燃枪火：${details}。请 GM 核定法术部分的最低抗力，并在伤害调整栏修正；本卡只结算一次。</p>`;
  }
  const card=await Message().create(withDamageMessageTarget(data,target.uuid));requireGM(message);
  return card;
 }
 async function boomingBlast({actor,item,message,user,captureTokens}){
  const nativeCast=own(message).nativeCast;let paid=false,charged=false,attackRequested=false;
  function hasCastToReview(){
   if(!nativeCast?.id||nativeCast.actorUuid!==actor.uuid||nativeCast.itemUuid!==item.uuid||nativeCast.userId!==user.id||nativeCast.activityMessageId)return false;
   const receipt=own(actor).nativeCasts?.find(r=>r.id===nativeCast.id);
   if(!receipt||receipt.actorUuid!==actor.uuid||receipt.itemUuid!==item.uuid||receipt.sourceId!==getSourceId(item)||receipt.userId!==user.id)return false;
   if(receipt.activity||receipt.messageId&&receipt.messageId!==message.id||!['paid','used'].includes(receipt.state))return false;
   return matchesNativeCastMessageInput(receipt,item,message);
  }
  const followUp=verifyRolls=>{
   const charge=charged||rechargeRecorded(actor)?'法术打击已充能。':'法术打击充能待 GM 确认。';
   const steps=verifyRolls?'先看已有的枪击、伤害和范围意志豁免，只补做还没做的步骤。':'手动进行一次枪击，命中时结算伤害，再让范围内选定的敌人进行意志豁免。';
   return `聚能点已用掉，${charge}不用重新施法，${steps}`;
  };
  if(!nativeCast&&!isActualUseMessage(message))throw new UserFacingError('裂胆鸣爆需要从法术的实际施放入口执行。');
  const chargeConflux=async()=>{
   if(charged)return;
   requireGM(message);await nativeCasts.ensurePaid({actor,item,message,user});paid=true;requireGM(message);
   await recharge(actor);requireGM(message);
   demand(rechargeRecorded(actor),rechargeLost);charged=true;
  };
  const cancelled=async()=>{
   if(own(message).spellCombinationUse)await record(message,'cancelled');
   return {status:'cancelled',result:paid?followUp(false):'火器打击已取消，没有再消耗资源或充能。'};
  };
  // A native Cast has already paid before publishing this card. Its conflux
  // recharge survives closing the follow-up Strike window.
  try{
   if(nativeCast){await record(message,'started',{kind:'booming'});await chargeConflux();}
   const targets=await resolveMessageTargets(message,{game,fromUuid});requireGM(message);
   if(!targets.length||targets.some(t=>!t.object||!t.actor))throw new UserFacingError(charged?'施法卡缺少可用的场景目标。':'请选择枪击目标及要进行意志豁免的敌人。');
   captureTokens(targets);
   const origin=await sourceToken(actor,message,targets[0]);captureTokens([origin]);
   for(const target of targets)requireSceneTarget(actor,origin,target);
   const selection=await prepare({actor,user,message,kind:'booming',available:strikes(actor).filter(heldFirearm),targets});
   if(!selection)return cancelled();
   const {key,target,saveTargets,map}=selection;
   const selected=strikes(actor).find(s=>strikeKey(s)===key);
   if(!selected||!heldFirearm(selected))throw new UserFacingError('所选火器已不再持用。');
   await record(message,'started',{kind:'booming',weaponUuid:selected.item.uuid});
   const result=await attack(actor,selected,target,map,message,0,'booming',createAttackSequence({actor}),user,chargeConflux,origin,()=>{attackRequested=true});
   const damage=await weaponDamage(result);
   if(damage)await damageCard({actor,message,target,parts:[{roll:damage,item:selected.item}],attacks:[result],kind:'booming'});
   for(const recipient of saveTargets){
    const saved=await save(item,recipient,result,message,{statistic:'will',basic:false});requireGM(message);
    if(!saved)return await cancelTargetSave(message,'聚能点已用掉，法术打击已充能。');
    const {outcome}=saved;
    const value=outcome==='criticalFailure'?2:outcome==='failure'?1:0;
    if(value>(recipient.actor.getCondition('frightened')?.value??0)&&!recipient.actor.isImmuneTo?.(item))await recipient.actor.increaseCondition('frightened',{value,max:value});
    requireGM(message);
   }
   await record(message,'done');
   if(scopes.get(message).privateSummary)return privateSummary+'法术打击已充能。';
   return `裂胆鸣爆已完成${result.outcome==='flat-check-failed'?'火器打击（平检未通过，未进行攻击掷骰）':'火器打击'}、所选敌人的意志豁免与惊惧；法术打击已充能。`;
  }catch(error){
   if(error.nativeCancelled)return cancelled();
   const guidance=paid?followUp(attackRequested):hasCastToReview()?'请沿用这次施法，由 GM 先核对聚能点、法术打击充能、已有枪击和范围意志豁免记录，再补齐确认尚未进行的步骤。':null;
   const failure=guidance?new Error(`${error.message??error} ${guidance}`,{cause:error}):error;
   if(isActiveGM(game)&&own(message).spellCombinationUse)await record(message,'error',{error:String(failure.message??failure)}).catch(onError);
   throw failure;
  }
 }
 async function executeUsage({actor,item,message,user,action}){
  assertUse(actor,item,message,user,action);
  const scope={gm:game.user,gmId:game.user.id,userId:user.id,actorProof:actorProof(actor),itemUuid:item.uuid,itemSource:getSourceId(item),parentFeature:['spell-combination:recharge','spell-combination:conflux'].includes(action)?spellstrike(actor):null,receipt:clone(own(message).spellCombinationUse),tokens:[]};
  scope.assertLive=options=>assertUse(actor,item,message,user,action,scope,options);
  const captureTokens=docs=>{for(const token of docs)scope.tokens.push({token,uuid:token.uuid,actor:token.actor,scene:token.parent,actorProof:actorProof(token.actor)});scope.assertLive();};
  return queue.run(actor.uuid,async()=>{
   scope.assertLive();scopes.set(actor,scope);scopes.set(message,scope);
   try{
   const prior=own(message).spellCombinationUse;
   if(prior?.state==='done')return '本次组合活动已经结算。';
   if(prior)throw new UserFacingError('本次组合活动已开始但未完成；为避免重复消耗与攻击，不会自动重试。');
   const kind=action.split(':')[1];
   if(kind==='reload'){
    const available=strikes(actor).filter(heldFirearm),key=await select(actor,user,'填弹奔涌','选择要装填的火器',available.map(s=>({value:strikeKey(s),label:nativeStrikeChoiceLabel(s)})));
    if(key===null)return {status:'cancelled',result:'已取消。'};
    const selected=available.find(s=>strikeKey(s)===key);
    await record(message,'reloading',{kind,userId:user.id,weaponId:selected.item.id});
    try{
     const result=await reloading.run({actor,item,message,user,weaponId:selected.item.id,assertLive:scope.assertLive});requireGM(message);
     await record(message,result.status==='cancelled'?'cancelled':'done');
     return result.status==='cancelled'?{status:'cancelled',result:'已取消装填，未追加奥术奔涌效果。'}:'已装填一次并进入奥术奔涌；法术打击充能不变。';
    }catch(error){if(isActiveGM(game))await record(message,'error',{error:String(error.message??error)});throw error;}
   }
   if(kind==='conflux'&&booming(item))return await boomingBlast({actor,item,message,user,captureTokens});
   if(kind==='recharge'||kind==='conflux'){
    await record(message,'started',{kind});
    if(kind==='conflux'){requireGM(message);await nativeCasts.ensurePaid({actor,item,message,user});requireGM(message);}
    requireGM(message);
    await recharge(actor);requireGM(message);demand(rechargeRecorded(actor),rechargeLost);await record(message,'done');return '法术打击已充能。';
   }
   if(kind!=='combination'&&isSpent(actor,game))throw new UserFacingError('法术打击尚未充能；请使用充能动作或施放汇聚法术。');
   const targets=await resolveMessageTargets(message,{game,fromUuid});
   requireGM(message);captureTokens(targets);
   if(targets.length!==(kind==='swipe'?2:1)||targets.some(t=>!t.object||!t.actor))throw new UserFacingError(`请选定${kind==='swipe'?'两个相邻的':'一个'}场景目标。`);
   const origin=await sourceToken(actor,message,targets[0]),available=strikes(actor).filter(kind==='combination'?allowedCombinationWeapon:s=>allowedStrike(actor,s,kind));
   captureTokens([origin]);
   for(const target of targets)requireSceneTarget(actor,origin,target);
   const selection=await prepare({actor,user,message,kind,available,targets});
   if(!selection)return {status:'cancelled',result:'已取消，法术和充能都没有消耗。'};
   const {key,second,choice,maneuver,spellTarget,map,order}=selection;
   const privateManeuver=()=>maneuver&&(scope.privateSummary||message.blind||game.pf2e?.settings?.metagame?.results===false);
   let payment;
   scope.assertLive();
   // Recheck equipped state and recipient identity after normal player choices.
   const current=strikes(actor).find(s=>strikeKey(s)===key);
   if(!current||!(kind==='combination'?allowedCombinationWeapon(current):allowedStrike(actor,current,kind)))throw new UserFacingError('所选武器的持用状态已改变，尚未攻击。');
   for(const target of targets)requireSceneTarget(actor,origin,target);
   await record(message,'started',{kind,weaponUuid:current.item.uuid,spellUuid:choice?.spell.uuid??null,...(maneuver?{maneuver:maneuver.value}:{})});
   const commitAttack=choice?async()=>{
    scope.assertLive();for(const target of targets)requireSceneTarget(actor,origin,target);
    if(payment)return;
    payment=await nativeCasts.payForActivity({actor,item:choice.spell,message,user,rank:choice.rank,slotId:choice.slotId});requireGM(message);
    const combatId=[...encounterIds(actor,game)][0]??null;
    await spend(actor,{messageId:message.id,combatId,img:spellstrike(actor)?.img});requireGM(message);demand(spendRecorded(actor,game,combatId),'法术打击的已用效果未保存；既有消耗与攻击不会重试。');
   }:undefined;
   try{
    requireGM(message);
    const attacks=[],sequence=createAttackSequence({actor});
    if(kind==='combination'){
     for(const [index,selected]of (order==='fist'?[second,current]:[current,second]).entries()){
      requireGM(message);
      const strike=strikes(actor).find(s=>strikeKey(s)===strikeKey(selected));
      if(!strike||!(fist(strike)||allowedCombinationWeapon(strike)))throw new UserFacingError('连击的下一把武器已不可用。');
      requireSceneTarget(actor,origin,targets[0]);attacks.push(await attack(actor,strike,targets[0],Math.min(map+index,2),message,index,kind,sequence,user,undefined,origin));
     }
    }else for(const [index,target]of targets.entries()){requireGM(message);requireSceneTarget(actor,origin,target);attacks.push(await attack(actor,current,target,map,message,index,kind,sequence,user,index===0?commitAttack:undefined,origin));}
    // A failed flat check leaves the target unaffected, even by a save spell.
    const receivesSpell=attack=>choice&&!!attack.message&&(!spellTarget||attack.target.uuid===spellTarget)&&(kind==='swipe'&&!spellTarget?hit(attack.outcome):choice.spell.isAttack||choice.spell.system.traits.value.includes('attack')?hit(attack.outcome):attack.outcome!=='criticalFailure');
    const spellCard=choice?await publishSpell({actor,user,message,choice,payment,targets:spellTarget?targets.filter(target=>target.uuid===spellTarget):targets,kind}):null;
    const sharedSpellDamage=choice?.spell.system.defense?.save&&!choice.spell.isAttack&&!choice.spell.system.traits.value.includes('attack')?{}:null;
    let manual=false,maneuverDamage=null;
    for(const target of targets){
     requireGM(message);
     const forTarget=attacks.filter(a=>a.target.uuid===target.uuid),parts=[],saves=[];
     const spellAttack=forTarget.find(receivesSpell);
     const defense=spellAttack&&choice.spell.system.defense?.save;
     const saved=defense?await save(choice.spell,target,spellAttack,spellCard):null;
     if(defense&&!saved)return await cancelTargetSave(message,'本次法术已施放，法术打击充能已消耗。');
     for(const a of forTarget){const damage=await weaponDamage(a,{allowCancelled:!!maneuver});if(damage)parts.push({roll:damage,item:a.strike.item});}
     if(spellAttack){
      const spell=choice.spell;
      if(saved)saves.push({messageId:saved.check.id,spellMessageId:spellCard.id,targetUuid:target.uuid,outcome:saved.outcome});
      const minimumPrivacy=privacy(message,spellCard,spellAttack.message,saved?.check);
      const damage=await spellDamage(spell,target,spellAttack.outcome,{saveOutcome:defense?.basic?saved.outcome:null,shared:sharedSpellDamage,activityMessage:message,user,minimumPrivacy});if(damage)parts.push({roll:damage,item:spell});
      const extra=spellAttack.outcome==='criticalSuccess'&&!defense?criticalSpellPersistentFormula(spell,damage):null;
      if(extra&&damage){
       requireGM(message);const result=await ownerOperations.run({actor,message,user},{type:'formula-damage',itemUuid:item.uuid,tokenUuid:origin.uuid,formula:extra,minimumPrivacy});requireGM(message);
       if(result.status!=='rolled')throw new UserFacingError('法术的额外持续伤害掷骰已取消；已掷的攻击、伤害和已消耗的资源保留，不会自动重骰。');
       const roll=result.roll;damageContexts.set(roll,{...damageContexts.get(damage),manualPrivacy:privacy(minimumPrivacy,result.privacy)});parts.push({roll,item:spell});
      }
     }
     const settlement=await damageCard({actor,message,target,parts,attacks:forTarget.filter(a=>a.message),saves,kind,volatileSpell:kind==='strike'&&volatile(actor)&&heldFirearm(current)&&current.item.system.traits.value.includes('concussive')&&parts.some(p=>p.item.type==='spell')});
     if(settlement==='manual')manual=true;
     else if(maneuver&&settlement){maneuverDamage=settlement;observeResultAudience(message,settlement);}
    }
    requireGM(message);
    if(maneuver){
     const paid=`念动战技（${maneuver.label}）。`+spellPaymentDescription(choice.spell,payment.receipt)+'法术打击充能已消耗。';
     const privateResult=!!privateManeuver();
     await record(message,'done',{maneuverPayment:paid,maneuverPrivate:privateResult});
     const attack=attacks[0],subject=maneuverTarget(game,attack.target);
     const keptId=own(message).activityResultChecks?.[attack.message?.id],kept=keptId&&game.messages.get(keptId);
     if(kept){
      const result=keptManeuverResult({subject,maneuver,outcome:kept.flags.pf2e.context.outcome,previousOutcome:attack.outcome,
       privateResult:privateResult||restrictedResult(message,kept),hasOldDamage:!!maneuverDamage});
      return {status:'waiting',result:paid+result};
     }
     if(privateResult)return {status:'waiting',result:paid+privateSummary};
     const result=paid+maneuverResult({subject,maneuver,outcome:attack.outcome,hasWeaponDamage:!!maneuverDamage});
     return {status:['failure','flat-check-failed'].includes(attack.outcome)?'done':'waiting',result};
    }
    await record(message,'done');
    if(scope.privateSummary)return privateSummary;
    if(manual)return '攻击已完成，需手工合算的目标已记录各项伤害，请 GM 对每个目标应用一次。';
    const flatFailures=attacks.filter(a=>a.outcome==='flat-check-failed').length;
    if(flatFailures)return `${flatFailures===attacks.length?'平检未通过':`有 ${flatFailures} 次平检未通过`}，该击没有攻击或伤害掷骰${choice?'；法术和法术打击充能已消耗':''}。${flatFailures<attacks.length?'其余攻击已按各自的伤害卡结算。':''}`;
    return '活动已结算。每名目标按自己的伤害卡应用一次。'+(choice&&getSourceId(choice.spell)===S.disintegrate?'若强韧豁免重骰了，先撤销该目标已应用的旧伤害，再在施法卡上重新结算法术伤害，不用重新施法。':'');
   }catch(error){
    if(error.nativeCancelled&&isActiveGM(game)){
     if(payment&&!values(game.messages).some(card=>own(card).spellCombination?.activityMessageId===message.id))await publishSpell({actor,user,message,choice,payment,targets:spellTarget?targets.filter(target=>target.uuid===spellTarget):targets,kind});
     await record(message,'cancelled',{error:undefined});
     if(scope.privateSummary)return {status:'cancelled',result:privateSummary+(payment?'本次法术和充能已消耗。':'')};
     const rolled=values(game.messages).some(card=>own(card).spellCombinationAttack?.activityMessageId===message.id);
     // A failed flat check already paid without any attack card.
     return {status:'cancelled',result:rolled?'后续攻击已取消；已掷的攻击和已消耗的资源保留，可在打击卡上继续处理。':payment?'后续攻击已取消；平检未通过的那一击已消耗法术和法术打击充能。':'本次攻击已取消，法术和充能都没有消耗。'};
    }
    const failure=privateManeuver()?new UserFacingError('请由能看到这次掷骰的人查看结果后继续。',{cause:error}):error;
    if(isActiveGM(game))await record(message,'error',{error:String(failure.message??failure)});throw failure;
   }
   }finally{scopes.delete(actor);scopes.delete(message);}
  });
 }
 async function maintain(actor){
  if(!isActiveGM(game)||!hasSpellstrike(actor))return;
  if(!values(actor.items).some(i=>own(i).spellstrikeRecharge===true))await actor.createEmbeddedDocuments('Item',[{type:'action',name:'法术打击充能 Recharge Spellstrike',img:'systems/pf2e/icons/actions/OneAction.webp',system:{actionType:{value:'action'},actions:{value:1},category:'interaction',description:{value:'<p>以一个具有专注特征的动作，为你的法术打击充能。</p>'},traits:{value:['concentrate']},rules:[]},flags:{[MODULE_ID]:{spellstrikeRecharge:true}}}]);
  if(volatile(actor)&&!values(actor.items).some(item=>getSourceId(item)===V.reload)){
   const source=await fromUuid(V.reload);requireGM();if(!source)throw Error('原生填弹奔涌动作不可用。');
   const data=source.toObject();delete data._id;data._stats??={};data._stats.compendiumSource=V.reload;
   await actor.createEmbeddedDocuments('Item',[data]);
  }
 }
 function register({Hooks,libWrapper,socket}){
  setup.register(socket);
  ownerOperations.register({Hooks,socket});
  if(volatileSparkEnabled)reloading.register({socket});
  const unregister=nativeCasts.register({libWrapper,socket});
  const id=Hooks.on('pf2e.restForTheNight',actor=>{
   if(!actor?.testUserPermission(game.user,'OWNER')||!hasSpellstrike(actor))return;
   const startedAsGM=isActiveGM(game);
   queue.run(actor.uuid,()=>{if(startedAsGM)requireGM();if(!hasSpellstrike(actor))return;return recharge(actor)}).catch(onError);
  });
  const ended=Hooks.on('deleteCombat',combat=>{if(isActiveGM(game))clearEndedEncounter(combat,game).catch(onError)});
  return()=>{Hooks.off('pf2e.restForTheNight',id);Hooks.off('deleteCombat',ended);unregister();};
 }
 return {resolveAction,requiresActualUse,captureUsage,executeUsage,maintain,register,applyDamage:(actor,params,next)=>volatileSparkEnabled?volatileDamage.applyDamage(actor,params,next):next(params)};
}
