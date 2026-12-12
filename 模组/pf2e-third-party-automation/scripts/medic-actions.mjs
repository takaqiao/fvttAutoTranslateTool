import {MODULE_ID,hasSource} from './rules.mjs';
import {CAMPAIGN_SOURCES} from './campaign-feats.mjs';
import {SerialActions} from './runtime.mjs';
import {isActiveGM,resolveMessageTargets,showNativeChoice,publicTargetName} from './native-context.mjs';
import {medicAction,medicFeat,visitationBranches,values,usableToolkit,validateTreatment,conditionValue,conditionBound,conditionSnapshot,treatmentValue} from './medic-rules.mjs';
import {createMedicNative,pinnedMedicTarget,checkWorkbenchSelection} from './medic-native.mjs';
import {createMedicOwner} from './medic-owner.mjs';
import {UserFacingError} from './errors.mjs';
import {reportError} from './usage-events.mjs';
import {canReadCard,canSeeToken,cardButtons,cardStatusElement} from './card-markup.mjs';

const sessions=new WeakMap();
const own=m=>m?.flags?.[MODULE_ID]?.medic;
const input=m=>m?.flags?.[MODULE_ID]?.medicInput;
const activeFeat=(actor,key)=>values(actor?.items).some(item=>!item.suppressed&&!item.isSuppressed&&!item.system?.suppressed&&hasSource(item,CAMPAIGN_SOURCES[key]));
const uid=()=>globalThis.foundry?.utils?.randomID?.(16)??globalThis.crypto.randomUUID();
const author=m=>m.author?.id??m.user?.id??m.user;
const terminal=s=>['done','manual','cancelled','failed','uncertain'].includes(s);
const rollData=roll=>JSON.stringify(roll?.toJSON?.()??roll);
const turn=game=>game.combat?.started?`${game.combat.id}:${game.combat.round}:${game.combat.turn}`:null;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

/** This dialog exists only on the authority client. No facts are persisted on the public activity. */
async function nativeFacts({actor,target,condition,committed}){
 const Dialog=globalThis.foundry?.applications?.api?.DialogV2;
 if(!Dialog)throw Error('缺少 GM 裁定对话框。');
 const cost=committed?'医师探访已记录动作与华丽，取消也会保留。':'可施治时才记录 2 动作，取消不消耗动作。';
 const content=`<p><strong>${esc(actor.name)} → ${esc(target.name??target.actor.name)}</strong> · ${esc(condition.name??condition.slug)}</p>
 <p>请确认能接触患者，并核对状态来源。${cost}原使用者掷盲骰，仅 GM 可见结果。</p>
 <label>来源 DC <input name="dc" type="number" min="1" required></label>
 <label><input name="restricted" type="checkbox">来源是神器或高于 20 级的效果（需传奇医师，DC 自动 +10）</label>
 <label><input name="continuous" type="checkbox">导致状态的情境仍存在（处理无效）</label>`;
 return Dialog.wait({window:{title:'处理状态 · GM 裁定'},content,rejectClose:false,buttons:[
  {action:'confirm',label:'确认裁定',callback:(_event,button)=>{
   const f=new FormData(button.form);
   return {dc:Number(f.get('dc')),restricted:f.has('restricted'),continuous:f.has('continuous')};
  }},
  {action:'cancel',label:'取消',callback:()=>false},
 ]});
}

/** Original Use is the sole entry. Authority and durable nonce checks also apply to card continuation. */
export function createMedicActions({game,fromUuid=globalThis.fromUuid,choose,requestFacts=nativeFacts,rollCheck,delegateTreatment,commitActivity,onError=console.error}={}){
 delegateTreatment??=createMedicNative({game,fromUuid,choose:args=>game.user.id===args.user.id?showNativeChoice(args):choose?.(args)});
 if(!sessions.has(game))sessions.set(game,{actors:new SerialActions(),targets:new SerialActions()});
 const queues=sessions.get(game),hooks=[],movementCards=new Map();let hookApi,socket,movementsIndexed=false;
 const indexMovement=message=>{if(message?.id&&game.messages.get(message.id)===message&&own(message)?.status==='movement')movementCards.set(message.id,message);else if(message?.id)movementCards.delete(message.id);};
 const restoreMovements=()=>{if(movementsIndexed)return;movementsIndexed=true;for(const message of values(game.messages))indexMovement(message);};
 const gm=()=>{if(!isActiveGM(game)||!game.user?.isGM)throw Error('医疗结算需要当前主GM。');};
 const save=async(m,changes)=>{gm();if(game.messages.get(m.id)!==m)throw Error('原始动作消息不存在。');await m.update({[`flags.${MODULE_ID}.medic`]:{...own(m),...changes}});indexMovement(m);gm();};
 function validate(ctx,{authority=true}={}){
  if(authority)gm();const {actor,item,message,user,action}=ctx;
  if(!user?.active||game.users.get(user.id)!==user||!actor?.testUserPermission?.(user,'OWNER'))throw new UserFacingError('需要原使用者的角色所有权。');
  if(actor.items.get(item?.id)!==item||item.actor!==actor||medicAction(item)!==action)throw new UserFacingError('医疗专长来源已变化。');
  if(!message?.id||game.messages.get(message.id)!==message||author(message)!==user.id||message.speaker?.actor!==actor.id||message.flags?.pf2e?.origin?.uuid!==item.uuid||message.flags?.[MODULE_ID]?.usageInput?.actualUse!==true||typeof input(message)?.nonce!=='string')throw Error('需要原始专长的真实Use回执。');
  const record=own(message);
  if(record){
   const original=record.nonce===input(message).nonce&&record.actorUuid===actor.uuid&&record.itemUuid===item.uuid&&record.userId===user.id;
   const bound=record.uncommitted?record.status==='cancelled'&&record.cardId===message.id:actor.flags?.[MODULE_ID]?.medicUses?.[record.nonce]===message.id;
   if(!original||!bound)throw Error('医疗回执不属于此原始消息。');
  }
  return ctx;
 }
 const pick=async(actor,user,title,prompt,choices)=>{if(!choices.length)throw new UserFacingError('没有合法医疗选项。');const selected=choices.length===1?choices[0].value:await choose?.({actor,user,title,prompt,choices});if(selected==null||selected===false)return null;if(!choices.some(c=>c.value===selected))throw Error('无效的医疗选择。');return selected;};
 function requireTurn(actor){if(game.combat?.started&&game.combat.combatant?.actor?.uuid!==actor.uuid)throw new UserFacingError('医师探访需要角色自己的回合。');return turn(game);}
 async function healerToken(actor,message){const uuid=message.speaker?.scene&&message.speaker?.token?`Scene.${message.speaker.scene}.Token.${message.speaker.token}`:null;const token=uuid?await fromUuid(uuid):null;if(token?.actor?.uuid!==actor.uuid)throw new UserFacingError('需要这张卡对应场景里的施术者指示物。');return token;}
 function validatePatientContext(actor,healer,target){
  if(!usableToolkit(actor))throw new UserFacingError('需要持握医疗工具包，或穿戴工具包且有空手。');
  const scene=healer.parent;
  if(healer.actor?.uuid!==actor.uuid||!scene||game.scenes?.get(scene.id)!==scene||scene.tokens?.get(healer.id)!==healer||target.parent!==scene||scene.tokens.get(target.id)!==target)throw new UserFacingError('这张卡对应的场景里需要仍有施术者和医疗目标的指示物。');
 }
 async function targetFor(ctx){const targets=await resolveMessageTargets(ctx.message,{fromUuid});if(targets.length!==1)throw new UserFacingError('请先选中一名患者，再使用医疗专长。');return targets[0];}
 async function commit(ctx,cost,flourish){
  validate(ctx);const {actor,message}=ctx,key=input(message).nonce,ledger=actor.flags?.[MODULE_ID]?.medicUses??{};
  if(ledger[key])throw new UserFacingError('本次医疗动作已有记录，请看卡上的进度。');
  const currentTurn=flourish?requireTurn(actor):turn(game);
  if(flourish&&currentTurn){
   const existing=actor.flags?.[MODULE_ID]?.medicFlourish;
   const other=values(game.messages).some(m=>m.id!==message.id&&m.speaker?.actor===actor.id&&m.flags?.[MODULE_ID]?.medicObservedFlourishTurn===currentTurn&&m.flags?.pf2e?.origin?.rollOptions?.includes('origin:action:slug:use-action')&&m.flags?.pf2e?.origin?.rollOptions?.includes('origin:item:trait:flourish'));
   if(existing?.turn===currentTurn||other)throw new UserFacingError('本回合已使用华丽动作。');
  }
  await actor.update({[`flags.${MODULE_ID}.medicUses`]:{...ledger,[key]:message.id},...(flourish?{[`flags.${MODULE_ID}.medicFlourish`]:{turn:currentTurn,messageId:message.id}}:{})},{render:false});
  await save(message,{status:'committed',nonce:key,userId:ctx.user.id,actorUuid:actor.uuid,itemUuid:ctx.item.uuid,cost,turn:currentTurn,flourish});
  // No system-wide action pool is invented. Integrations can account for this single activity here.
  await commitActivity?.({...ctx,cost,flourish,nonce:key});
 }
 async function nativeRoll({actor,item,healer,target,nonce,dc}){
  const stat=actor.getStatistic?.('medicine')??actor.skills?.medicine;
  if(!stat?.clone)throw Error('缺少原生医疗Statistic接口。');
  let receipt=null;
  await stat.clone({check:{domains:['counteract-check']}}).check.roll({item,token:healer,dc:{value:dc,visible:false,slug:'medicine'},extraRollOptions:['action:treat-condition',`${MODULE_ID}:medic:${nonce}`],action:'treat-condition',traits:['healing','manipulate'],target:pinnedMedicTarget(target),createMessage:true,skipDialog:false,messageMode:'blind',callback:(roll,_outcome,message)=>{receipt={roll,message};}});
  return receipt;
 }
 const owner=createMedicOwner({game,fromUuid,context:async message=>{
  const state=own(message),item=await fromUuid(state.itemUuid);
  return validate({actor:item?.actor,item,message,user:game.users.get(state.userId),action:medicAction(item)},{authority:false});
 },execute:async ctx=>{
  const {actor,message,healer,target,state}=ctx;
  if(state.nativeKind==='treat-condition'){
   if(!Number.isInteger(ctx.dc)||ctx.dc<1)throw Error('缺少GM提供的医疗来源DC。');
   const receipt=await (rollCheck??nativeRoll)({...ctx,item:medicFeat(actor,'treatCondition'),nonce:state.nonce});
   if(receipt&&rollData(receipt.roll)!==rollData(receipt.message?.rolls?.[0]))throw Error('原生医疗回调与保存的骰子不一致。');
   return receipt?{status:'delegated',checkId:receipt.message?.id}:{status:'cancelled'};
  }
  return delegateTreatment({...ctx,branch:state.branch,continuation:{actorUuid:actor.uuid,cardId:message.id,nonce:state.nonce}});
 }});
 function validateDelegated(ctx,target,result){
  const state=own(ctx.message),check=result.check,proof=check?.flags?.[MODULE_ID]?.medicNative;
  if(!check?.id||game.messages.get(check.id)!==check||author(check)!==ctx.user.id||check.speaker?.actor!==ctx.actor.id||check.flags?.[MODULE_ID]?.medicReceipt||proof?.nonce!==state.nonce||proof.cardId!==ctx.message.id||proof.actorUuid!==ctx.actor.uuid||proof.targetUuid!==target.uuid||proof.branch!==state.branch)throw Error('医疗原生结果不属于本次操作者和患者。');
  const pf=check.flags?.pf2e?.context,roll=check.rolls?.[0],degree=roll?.options?.degreeOfSuccess;
  if(!Number.isFinite(roll?.total)||check.rolls.length!==1)throw Error('医疗原生骰子尚未完成。');
  const hasOutcome=pf?.dc!=null||degree!=null||pf?.outcome!=null;
  if(pf?.type!=='skill-check'||pf.isReroll||!pf.options?.includes(`${MODULE_ID}:medic-native:${state.nonce}`)||pf.target?.actor!==target.actor.uuid||pf.target?.token!==target.uuid||hasOutcome&&(!Number.isInteger(degree)||degree<0||degree>3||pf.outcome!==['criticalFailure','failure','success','criticalSuccess'][degree]))throw Error('医疗检定来源、目标或成功度不匹配。');
 }
 async function cancelBeforeRoll(ctx,reason){
  const {actor,item,message,user}=ctx,committed=!!own(message)?.cost;
  const result=reason+(committed?'本次动作与华丽已记录。':'未记录动作。');
  const identity={cardId:message.id,nonce:input(message).nonce,actorUuid:actor.uuid,itemUuid:item.uuid,userId:user.id};
  await save(message,{...identity,status:'cancelled',result,...committed?{}:{uncommitted:true,cost:0}});
  return result;
 }
 async function treat(ctx,healer,target){
  const {actor,message,user}=ctx;
  const options=values(target.actor.items).filter(c=>c.type==='condition'&&['clumsy','enfeebled','sickened'].includes(c.slug)&&conditionValue(c)>0&&!conditionBound(c)).map(c=>({value:c.id,label:`${c.name??c.slug} ${conditionValue(c)}`}));
  if(!options.length)return cancelBeforeRoll(ctx,'没有可单独调整的状态，未施治。');
  const selected=await pick(actor,user,'处理状态',own(message)?.cost?'选择一种状态（动作已记录）':'选择状态，GM 确认后记录 2 动作',options);
  if(!selected)return cancelBeforeRoll(ctx,'已取消选择，未施治。');
  return queues.targets.run(target.actor.uuid,async()=>{
   validate(ctx);const condition=target.actor.items.get(selected);const before=condition&&conditionSnapshot(condition);
   if(!condition||conditionBound(condition))return cancelBeforeRoll(ctx,'所选状态已变化，未施治。');
   const facts=await requestFacts({actor,target,condition,user,message,committed:!!own(message)?.cost});
   validate(ctx);validatePatientContext(actor,healer,target);
   if(!facts)return cancelBeforeRoll(ctx,'已取消施治。');
   if(target.actor.items.get(selected)!==condition||conditionSnapshot(condition)!==before)return cancelBeforeRoll(ctx,'所选状态已变化，未施治。');
   let dc;
   try{({dc}=validateTreatment({actor,condition,facts}));}
   catch(error){reportError(error);return cancelBeforeRoll(ctx,'GM 确认后未施治。');}
   if(!own(message)?.cost)await commit(ctx,2,false);
   await save(message,{status:'rolling',nativeKind:'treat-condition',healerUuid:healer.uuid,targetUuid:target.uuid,targetActorUuid:target.actor.uuid});
   // Counteract's generic global dialog fields are not used; the native Check API receives exact local DC.
   const receipt=await owner.run(ctx,{dc});
   validate(ctx);validatePatientContext(actor,healer,target);
   if(receipt.status==='cancelled'){const result='原操作者已取消盲骰，已记录 2 动作。';await save(message,{status:'cancelled',result});return result;}
   const check=receipt.check,roll=check?.rolls?.[0],pf=check?.flags?.pf2e?.context,degree=roll?.options?.degreeOfSuccess;
   if(!check?.id||game.messages.get(check.id)!==check||author(check)!==user.id||check.speaker?.actor!==actor.id||pf?.type!=='skill-check'||pf.isReroll||!pf.options?.includes(`${MODULE_ID}:medic:${own(message).nonce}`)||pf.dc?.value!==dc||pf.target?.actor!==target.actor.uuid||pf.target?.token!==target.uuid||check.rolls.length!==1||!Number.isFinite(roll?.total)||!Number.isInteger(degree)||degree<0||degree>3||pf.outcome!==['criticalFailure','failure','success','criticalSuccess'][degree]||check.flags?.[MODULE_ID]?.medicReceipt)throw Error('原生医疗检定回执不匹配或已经使用。');
   const current=target.actor.items.get(selected);
   if(current!==condition||conditionSnapshot(current)!==before)throw new UserFacingError('目标状态或来源在检定期间已变化，未覆盖新状态。');
   validateTreatment({actor,condition:current,facts});
   const after=treatmentValue(conditionValue(current),degree);
   await check.update({[`flags.${MODULE_ID}.medicReceipt`]:{messageId:message.id,nonce:own(message).nonce}});
   await save(message,{status:'applying',checkId:check.id});
   gm();if(after===0)await current.delete();else if(after!==conditionValue(current))await current.update({'system.value.value':after});
   const result='本次处理状态已结算。';
   await save(message,{status:'done',result});return result;
  });
 }
 async function executeUsage(ctx){const result=await queues.actors.run(ctx.actor?.uuid,async()=>{
  validate(ctx);if(own(ctx.message))return own(ctx.message).result??'此医疗动作已开始。';
  const {actor,message,user}=ctx,target=await targetFor(ctx),healer=await healerToken(actor,message);
  if(ctx.action==='medic:treat-condition'){
   validatePatientContext(actor,healer,target);
   try{return await treat(ctx,healer,target);}catch(error){if(own(message)?.cost)await save(message,{status:own(message).nativeKind?'uncertain':'failed',result:'本次医疗待 GM 确认。'});throw error;}
  }
  const branch=await pick(actor,user,'医师探访','选择本次医疗动作',visitationBranches(actor));if(!branch)return {status:'cancelled',result:'已取消医师探访。'};
  const cost=visitationBranches(actor).find(b=>b.value===branch).cost;
  validatePatientContext(actor,healer,target);await commit(ctx,cost,true);
  if(branch==='battle-medicine')return handoffBattleMedicine(ctx,healer,target);
  await save(message,{status:'treatment',branch,nativeKind:branch,healerUuid:healer.uuid,targetUuid:target.uuid,targetActorUuid:target.actor.uuid});
  return finishTreatment(ctx,healer,target);
 });const status=own(ctx.message)?.status;return status==='cancelled'?{status:'cancelled',result}:status&&status!=='done'?{status:'waiting',result}:result;}
 async function handoffBattleMedicine(ctx,healer,target){
  const result='已记录医师探访的 1 动作与华丽。战地医疗由原使用者另行处理。';
  await save(ctx.message,{status:'handoff',branch:'battle-medicine',healerUuid:healer.uuid,targetUuid:target.uuid,targetActorUuid:target.actor.uuid,result});
  return result;
 }
 async function finishTreatment(ctx,healer,target){
  const {message}=ctx,state=own(message);
  try{
   if(state.branch==='treat-condition')return await treat(ctx,healer,target);
   if(state.branch==='battle-medicine')return handoffBattleMedicine(ctx,healer,target);
   const result=await owner.run(ctx);validate(ctx);
   if(result.status!=='cancelled'){validateDelegated(ctx,target,result);await result.check.update({[`flags.${MODULE_ID}.medicReceipt`]:{messageId:message.id,nonce:state.nonce}});}
   await save(message,{status:result?.status==='cancelled'?'cancelled':'done',result:result?.text??(result.status==='cancelled'?'已取消本次医疗。':'本次医疗已完成。')});return own(message).result;
  }catch(error){await save(message,{status:own(message).nativeKind?'uncertain':'failed',result:'本次医疗待 GM 确认。'});throw error;}
 }
 async function continuationContext(message,user){const state=own(message);if(!state||state.userId!==user?.id)throw new UserFacingError('只能由原使用者继续医疗。');const item=await fromUuid(state.itemUuid);return validate({actor:item?.actor,item,message,user,action:medicAction(item)});}
 async function continueUsage(message,user,{cancel=false,openWorkbench=false}={}){
  const ctx=await continuationContext(message,user);
  return queues.actors.run(ctx.actor.uuid,async()=>{
   validate(ctx);const state=own(message);if(terminal(state.status))return state.result;
   if(state.status==='handoff'){
    if(!openWorkbench||state.branch!=='battle-medicine')return state.result;
    const healer=await fromUuid(state.healerUuid),target=await fromUuid(state.targetUuid);
    if(!healer||!target?.actor||target.actor.uuid!==state.targetActorUuid)throw new UserFacingError('原患者或施治者已改变。');
    validatePatientContext(ctx.actor,healer,target);
    if(turn(game)!==state.turn||!medicFeat(ctx.actor,'battleMedicine'))throw new UserFacingError('回合或战地医疗资格已改变，已记录的动作待 GM 确认。');
    await save(message,{status:'treatment',nativeKind:'battle-medicine'});
    try{
     const reply=await owner.run(ctx);validate(ctx);
     if(reply.status!=='handoff')throw Error('未确认交接至 Workbench。');
     await save(message,{status:'manual',result:'已交给使用者打开 Workbench。宏的实际检定、治疗和免疫待 GM 确认。'});
    }catch(error){await save(message,{status:'uncertain',result:'已记录动作与华丽。Workbench 是否已打开及其结果待 GM 确认。'});throw error;}
    return own(message).result;
   }
   if(state.status!=='movement')throw new UserFacingError('此活动正在处理或不可继续。');
   if(turn(game)!==state.turn){await save(message,{status:'cancelled',result:'回合已改变，后续医疗已过期。'});throw new UserFacingError('医疗延续已过期。');}
   if(cancel){await save(message,{status:'cancelled',result:'已取消后续医疗；已承诺动作与华丽不回退。'});return;}
   requireTurn(ctx.actor);
   const healer=await fromUuid(state.healerUuid),target=await fromUuid(state.targetUuid);if(healer?.actor!==ctx.actor||!target?.actor)throw new UserFacingError('原始医疗指示物不存在。');
   validatePatientContext(ctx.actor,healer,target);if(!visitationBranches(ctx.actor).some(b=>b.value===state.branch))throw new UserFacingError('医疗分支资格已变化。');
   await save(message,{status:'treatment',nativeKind:state.branch});
   return finishTreatment(ctx,healer,target);
  });
 }
 function captureUsage(item){return medicAction(item)?{medicInput:{nonce:uid()}}:null;}
 function renderChatMessage(message,html){
  const state=own(message),el=html?.[0]??html;if(!state||!el?.querySelector)return;
  el.querySelector('.medic-activity')?.remove();
  if(!canReadCard(message,game.user))return;
  const glyph=el.querySelector('.action-glyph');if(glyph&&state.cost)glyph.textContent=state.cost===2?'D':'A';
  const original=game.user.id===state.userId;
  if(state.branch!=='battle-medicine'||!['handoff','treatment','manual','uncertain'].includes(state.status)||(!game.user.isGM&&!original))return;
  const scene=game.scenes.get(message.speaker.scene),target=scene?.tokens.get(state.targetUuid?.split('.').at(-1));
  const actor=scene?.tokens.get(message.speaker.token)?.actor;
  const patient=target?.uuid===state.targetUuid&&target?.actor?.uuid===state.targetActorUuid?target?.actor:null;
  const visible=patient&&(canSeeToken(target,game.user)||patient.testUserPermission?.(game.user,'OWNER'));
  const name=visible?publicTargetName(target,{game}):'原患者';
  const workbench=game.modules.get('xdy-pf2e-workbench')?.active;
  const lines=[{label:'战地医疗',text:`${name} · 已记录 1 动作与华丽。`}];
  if(state.status==='handoff'){
   const text=!workbench?'手动施治，按结果处理治疗和免疫。':original?'只控制施治者，选中原患者，在宏中选「战地医疗」。':'从本卡打开 Workbench，选择「战地医疗」。';
   lines.push({label:original?'下一步':'下一步（原使用者）',text});
  }else if(state.status==='treatment')lines.push({label:'正在请求 Workbench',text:'请勿重复施治。'});
  else if(state.status==='manual')lines.push({label:'已交给 Workbench',text:'原使用者按结果卡应用治疗和免疫，GM 核对结算。'});
  else lines.push({label:'结果未确认',text:'请 GM 先核对检定、治疗和免疫，避免重复施治。'});
  const notes=[];
  if(activeFeat(actor,'medic'))notes.push(`若患者已免疫，请 GM 确认医师入门的例外（${(actor.skills?.medicine?.rank??0)>=3?'每小时':'每日'}一次）。`);
  if(visible&&(game.user.isGM||patient.testUserPermission?.(game.user,'OBSERVER'))&&(actor===patient||patient.isAllyOf?.(actor))&&(activeFeat(patient,'robust')||activeFeat(patient,'godless')))notes.push('患者对该治疗者的免疫为 1 小时。');
  if(activeFeat(actor,'paragon')){
   notes.push('成功后按原结果处理典范战地医疗。');
   if(activeFeat(actor,'mortal'))notes.push('请 GM 确认人本主义疗法适用的状态。');
  }
  if(notes.length)lines.push({label:'专长',text:notes.join('')});
  const doc=el.ownerDocument,section=doc.createElement('section');section.className='medic-activity';
  section.append(cardStatusElement(doc,lines));
  if(state.status==='handoff'&&original&&workbench){
   section.append(cardButtons(doc,[{label:'打开 Workbench 战地医疗',owner:true,onClick:async(event,button)=>{
    event.preventDefault();event.stopPropagation();
    button.disabled=true;
    try{
     const healer=await fromUuid(state.healerUuid);
     if(!game.users.activeGM)throw new UserFacingError('请等 GM 上线后从本卡继续。');
     if(!isActiveGM(game)&&!socket?.executeAsUser)throw new UserFacingError('无法连接 GM。请刷新后从本卡继续。');
     checkWorkbenchSelection(game,healer,target);
     const args={messageId:message.id,nonce:state.nonce,openWorkbench:true};
     if(isActiveGM(game))await continueUsage(message,game.user,args);
     else await socket.executeAsUser('continueMedic',game.users.activeGM.id,args);
    }catch(error){onError(error);button.disabled=own(message)?.status!=='handoff';}
   }}]));
  }
  (el.querySelector('.message-content')??el).append(section);
 }
 async function maintain(){if(!isActiveGM(game))return;restoreMovements();for(const m of [...movementCards.values()]){if(game.messages.get(m.id)!==m||own(m)?.status!=='movement'){movementCards.delete(m.id);continue;}if(own(m).turn!==turn(game))await save(m,{status:'cancelled',result:'回合已改变，后续医疗已过期。'});}}
 function register({Hooks=globalThis.Hooks,socket:providedSocket}={}){
  if(hookApi)return;hookApi=Hooks;socket=providedSocket??globalThis.socketlib?.registerModule?.(MODULE_ID);
  owner.register({Hooks,socket});
  socket?.register?.('continueMedic',async function(args){gm();const message=game.messages.get(args.messageId),user=game.users.get(this.socketdata?.userId);if(own(message)?.nonce!==args.nonce)throw Error('原卡医疗回执不匹配。');return continueUsage(message,user,args);});
  const observeFlourish=message=>{if(input(message)?.nonce)return;const opts=message.flags?.pf2e?.origin?.rollOptions??[];if(turn(game)&&opts.includes('origin:action:slug:use-action')&&opts.includes('origin:item:trait:flourish'))message.updateSource({[`flags.${MODULE_ID}.medicObservedFlourishTurn`]:turn(game)});};
  for(const [event,fn]of [['preCreateChatMessage',observeFlourish],['createChatMessage',indexMovement],['updateChatMessage',indexMovement],['deleteChatMessage',message=>movementCards.delete(message.id)],['renderChatMessageHTML',renderChatMessage],['updateCombat',()=>maintain().catch(onError)]])hooks.push([event,Hooks.on(event,fn)]);
  if(isActiveGM(game))restoreMovements();
  return ()=>{for(const [event,id]of hooks)Hooks.off(event,id);};
 }
 return {resolveAction:medicAction,captureUsage,executeUsage,continueUsage,register,renderChatMessage,maintain};
}
