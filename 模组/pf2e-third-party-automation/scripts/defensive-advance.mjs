import {MODULE_ID} from './rules.mjs';
import {SerialActions} from './runtime.mjs';
import {canReadCard,canSeeToken} from './card-markup.mjs';
import {getSourceId,isActiveGM,publicTargetName} from './native-context.mjs';
import {isActualUseMessage,reportError} from './usage-events.mjs';
import {DEFENSIVE_ADVANCE_SOURCE,RAISED_SHIELD_SOURCE} from './defensive-advance-compat.mjs';
import {defensiveAdvanceContext,defensiveAdvanceMeleeChoices} from './defensive-advance-rules.mjs';
import {rollDefensiveAdvanceStrike,defensiveAdvanceStrikeProof} from './defensive-advance-native.mjs';
import {DEFENSIVE_ADVANCE_WORLDS} from './world-gates.mjs';
import {attackMaps,attackNumberLabel,followWeaponMaps,strikeAttackMaps,strikeChoiceField} from './strike-choice-fields.mjs';
import {AlreadyHandledError,UserFacingError,failedReply,replyError} from './errors.mjs';

const values=c=>Array.from(c?.values?.()??c??[]),own=m=>m?.flags?.[MODULE_ID]?.defensiveAdvance,input=m=>m?.flags?.[MODULE_ID]?.defensiveAdvanceInput;
const author=m=>m?.author?.id??m?.user?.id??m?.user;
const nonce=()=>globalThis.foundry?.utils?.randomID?.(16)??globalThis.crypto.randomUUID();
const shieldReady=a=>{const s=a.attributes?.shield;return !!(s?.itemId&&s.raised&&!s.broken&&!s.destroyed)};
const isAdvance=item=>item?.type==='feat'&&getSourceId(item)===DEFENSIVE_ADVANCE_SOURCE;
const afterMovement='移动结束后，用 T 选中一个触及内的敌人，再从本卡使用内含打击。';
const actionCost='已用的 2 个动作和本回合的华丽次数不退。';
const cancelledStrike='已取消这次打击。'+actionCost;

export async function showDefensiveAdvanceSetup({target,weapons}){
 const result=await globalThis.foundry.applications.api.DialogV2.wait({
  classes:['tpa-native-choice','tpa-advance-setup'],position:{width:540},window:{title:`列盾突进 · ${target}`},
  content:strikeChoiceField('weapon','近战打击',weapons)+`<p>确认目标在武器触及内，选择${attackNumberLabel}。</p><p>关闭窗口也会略过打击。${actionCost}</p>`,
  render:(_event,dialog)=>followWeaponMaps(dialog.element,weapons),
  buttons:[...(weapons[0]?.maps??attackMaps).map(({value,label})=>({action:`map-${value}`,label,callback:(_event,button)=>({weaponKey:button.form.elements.namedItem('weapon').value,map:Number(value)})})),
   {action:'skip',label:'略过打击',type:'button',callback:()=>false}],rejectClose:false,
 });
 return result||null;
}

/** The original two-action flourish owns the native shield and included Strike.
 * The operator moves on the map; a reload/GM migration never replays this Use. */
export function createDefensiveAdvance({game,fromUuid=globalThis.fromUuid,showSetup=showDefensiveAdvanceSetup,startupCompatibility,shieldSyncTimeoutMs=15000,onError=reportError}={}){
 const startup=Object.freeze({...startupCompatibility}),queue=new SerialActions(),ownerEntered=new Set();let socket,Hooks;
 const enabled=()=>DEFENSIVE_ADVANCE_WORLDS.has(game.world?.id);
 const resolveAction=item=>enabled()&&isAdvance(item)?'defensive-advance':null;
 function gm(){if(!isActiveGM(game)||!game.user.isGM)throw Error('列盾突进需要当前主GM。');}
 const captureUsage=item=>resolveAction(item)?{defensiveAdvanceInput:{nonce:nonce()}}:null;
 function captureCard(message){
  if(!enabled()||!isActualUseMessage(message)||message.isRoll||message.rolls?.length)return;
  const actor=message.actor??game.actors.get(message.speaker?.actor),origin=message.flags?.pf2e?.origin;
  if(actor?.type!=='character'||!origin||origin.actor&&origin.actor!==actor.uuid)return;
  const item=actor.items.get(origin.uuid?.split('.').at(-1));
  const advance=isAdvance(item)&&item.uuid===origin.uuid,flourish=origin.rollOptions?.includes('origin:item:trait:flourish');
  if(!advance&&(!flourish||!values(actor.itemTypes?.feat??actor.items).some(isAdvance)))return;
  const token=game.scenes.get(message.speaker?.scene)?.tokens.get(message.speaker?.token);
  if(token?.actor!==actor)return;
  let turn;try{turn=defensiveAdvanceContext({game,actor,token}).turn}catch{return}
  if(flourish)message.updateSource({[`flags.${MODULE_ID}.defensiveAdvanceObservedTurn`]:turn});
  if(!advance)return;
  message.updateSource({[`flags.${MODULE_ID}.defensiveAdvanceInput`]:{...input(message),nonce:input(message)?.nonce??nonce(),turn,tokenUuid:token.uuid}});
 }
 async function context(message,user){
  const item=await fromUuid(message?.flags?.pf2e?.origin?.uuid),actor=item?.actor;
  const token=await fromUuid(`Scene.${message?.speaker?.scene}.Token.${message?.speaker?.token}`);
  const ctx={actor,item,message,user,token};validate(ctx);return ctx;
 }
 function validate(ctx){
  const {actor,item,message,user,token}=ctx,r=own(message),i=input(message);
  if(!user?.active||game.users.get(user.id)!==user||!actor?.testUserPermission?.(user,'OWNER')||actor.items.get(item?.id)!==item||!resolveAction(item))throw new UserFacingError('列盾突进的原操作者或专长来源已改变。');
  if(!message?.id||game.messages.get(message.id)!==message||author(message)!==user.id||message.speaker?.actor!==actor.id||message.flags?.pf2e?.origin?.uuid!==item.uuid||!isActualUseMessage(message)||message.isRoll||message.rolls?.length||typeof i?.nonce!=='string'||!i.nonce||i.tokenUuid!==token?.uuid)throw Error('需要列盾突进原始使用卡与 Token。');
  const current=defensiveAdvanceContext({game,actor,token});if(current.turn!==i.turn||r&&r.turn!==current.turn)throw new UserFacingError('列盾突进的实际回合已改变，后续活动过期。');
  if(r&&(r.nonce!==i.nonce||r.userId!==user.id||r.actorUuid!==actor.uuid||r.itemUuid!==item.uuid||r.tokenUuid!==token.uuid||r.gmId!==game.users.activeGM?.id))throw Error('列盾突进回执或主GM已改变；不会重放。');
  return current;
 }
 async function save(message,changes){
  gm();if(game.messages.get(message.id)!==message)throw new UserFacingError('原始列盾突进卡已不存在。');
  const update={[`flags.${MODULE_ID}.defensiveAdvance`]:{...own(message),...changes}},usage=message.flags?.[MODULE_ID]?.usage;
  if(usage?.status==='waiting'&&changes.result){
   const status=changes.status==='uncertain'?'error':['done','cancelled'].includes(changes.status)?changes.status:'waiting';
   const updatedUsage={...usage,status,result:changes.result};
   if(status==='error')updatedUsage.error=changes.result;
   update[`flags.${MODULE_ID}.usage`]=updatedUsage;
  }
  await message.update(update);gm();
 }
 async function ownerContext(payload,sender,status){
  if(sender?.id!==game.users.activeGM?.id)throw Error('只有当前主GM可以请求原操作者的列盾突进。');
  const message=game.messages.get(payload.messageId),r=own(message);if(!r||r.nonce!==payload.nonce||r.status!==status||r.userId!==game.user.id)throw Error('列盾突进原操作者认领不匹配。');
  return context(message,game.user);
 }
 async function resolveTarget(ctx,source){
  if(!Array.isArray(source)||source.some(uuid=>typeof uuid!=='string'))return null;
  const uuids=[...new Set(source)];if(uuids.length!==1||!/^Scene\.[A-Za-z0-9_-]+\.Token\.[A-Za-z0-9_-]+$/.test(uuids[0]))return null;
  const target=await fromUuid(uuids[0]);
  if(target?.uuid!==uuids[0]||target.hidden&&!ctx.user.isGM)return null;
  return defensiveAdvanceMeleeChoices({...ctx,game,target}).length?target:null;
 }
 function targetContext(ctx){
  validate(ctx);const r=own(ctx.message),target=ctx.token.parent.tokens.get(r.targetId),options=defensiveAdvanceMeleeChoices({...ctx,game,target});
  if(target?.uuid!==r.targetUuid||target?.actor?.uuid!==r.targetActorUuid||target?.hidden&&!ctx.user.isGM||!options.length)throw new UserFacingError('所选近战打击或卡上的目标已改变。');
  return {target,options};
 }
 function selected(ctx){const {target,options}=targetContext(ctx),r=own(ctx.message),option=options.find(o=>o.key===r.weaponKey);if(!shieldReady(ctx.actor)||game.modules?.get('pf2e-auto-action-tracker')?.active||!option||!Number.isInteger(r.map)||r.map<0||r.map>2||typeof option.strike.variants?.[r.map]?.roll!=='function')throw new UserFacingError('举盾状态、所选近战打击、卡上的目标或MAP已改变。');return {target,option};}
 async function ownerSetup(payload,sender){
  const ctx=await ownerContext(payload,sender,'ready-to-strike'),{target,options}=targetContext(ctx);
  const visible=canReadCard(ctx.message,ctx.user)&&canSeeToken(target,ctx.user)&&(ctx.user.isGM||target.name);
  const name=visible?publicTargetName(target,{game,user:ctx.user}):'目标';
  return showSetup({target:name,weapons:options.map(o=>({value:o.key,label:o.strike.label??o.strike.item.name,maps:strikeAttackMaps(o.strike)}))});
 }
 async function ownerStrike(payload,sender){
  const ctx=await ownerContext(payload,sender,'striking'),r=own(ctx.message);
  if(ownerEntered.has(r.nonce))throw new AlreadyHandledError('本阶段已经进入；不会重放。');
  ownerEntered.add(r.nonce);
  const {target,option}=selected(ctx);
  return rollDefensiveAdvanceStrike({...ctx,game,Hooks,target,option,receipt:r,validate:()=>selected(ctx).option});
 }
 async function callOwner(ctx,operation,local){
  const payload={messageId:ctx.message.id,nonce:own(ctx.message).nonce};gm();
  if(ctx.user.id===game.user.id)return local(payload,game.user);
  if(!socket)throw Error('缺少原操作者客户端通讯。');
  const r=await socket.executeAsUser(`defensive-advance:${operation}`,ctx.user.id,payload);
  if(!r?.ok)throw replyError(r,'原操作者结果尚未确认。');
  return r.value;
 }
 async function raiseNativeShield(ctx){
  const {actor}=ctx;
  if(game.modules?.get('patreon-v3')?.active||shieldReady(actor))return;
  const effect=await fromUuid(RAISED_SHIELD_SOURCE);
  gm();validate(ctx);
  const shield=actor.attributes?.shield;
  if(!shield?.itemId||shield.broken||shield.destroyed||shield.raised||effect?.uuid!==RAISED_SHIELD_SOURCE||effect.type!=='effect'||values(actor.items).some(i=>getSourceId(i)===RAISED_SHIELD_SOURCE))return;
  const data=effect.toObject();delete data._id;
  await actor.createEmbeddedDocuments('Item',[data]);
 }
 function waitForShield(ctx){
  validate(ctx);if(shieldReady(ctx.actor))return true;
  if(!Hooks?.on||startup.status!=='ready'||!game.modules?.get('patreon-v3')?.active)return false;
  return new Promise((resolve,reject)=>{
   const ids=[];let done=false;
   const finish=error=>{if(done)return;done=true;clearTimeout(timer);for(const[name,id]of ids)Hooks.off(name,id);error?reject(error):resolve(shieldReady(ctx.actor));};
   const check=()=>{try{validate(ctx);if(shieldReady(ctx.actor))finish();}catch(error){finish(error);}};
   const timer=setTimeout(()=>finish(),shieldSyncTimeoutMs);
   for(const name of ['updateActor','createItem','updateItem'])ids.push([name,Hooks.on(name,check)]);check();
  });
 }
 async function executeUsage({actor,item,message,user,action}){
  gm();if(action!=='defensive-advance'||resolveAction(item)!==action)throw Error('不是列盾突进的准确入口。');
  const ctx=await context(message,user);if(ctx.actor!==actor||ctx.item!==item)throw Error('原卡角色不匹配。');
  const entered=await queue.run(actor.uuid,async()=>{
   gm();validate(ctx);if(own(message))return false;
   if(item.system.actionType?.value!=='action'||item.system.actions?.value!==2||!item.system.traits?.value?.includes('flourish'))throw new UserFacingError('原始双动作华丽专长已改变。');
   const current=validate(ctx),uses=actor.flags?.[MODULE_ID]?.defensiveAdvanceUses??[];
   if(uses.some(r=>r.nonce===input(message).nonce))throw new UserFacingError('这张卡的记录已失效，请重新使用该能力。');
   if(current.turn&&(uses.some(r=>r.turn===current.turn)||values(game.messages).some(m=>m.id!==message.id&&m.speaker?.actor===actor.id&&m.flags?.[MODULE_ID]?.defensiveAdvanceObservedTurn===current.turn&&isActualUseMessage(m)&&m.flags?.pf2e?.origin?.rollOptions?.includes('origin:item:trait:flourish'))))throw new UserFacingError('实际本回合已承诺华丽动作。');
   const target=await resolveTarget(ctx,message.flags?.[MODULE_ID]?.usageInput?.targetUuids);gm();validate(ctx);
   const r={nonce:input(message).nonce,messageId:message.id,actorUuid:actor.uuid,itemUuid:item.uuid,tokenUuid:ctx.token.uuid,userId:user.id,gmId:game.user.id,turn:current.turn,cost:2,flourish:true,status:'ready-to-strike',targetId:target?.id??null,targetUuid:target?.uuid??null,targetActorUuid:target?.actor?.uuid??null};
   await actor.update({[`flags.${MODULE_ID}.defensiveAdvanceUses`]:[...uses.slice(-63),{nonce:r.nonce,messageId:message.id,turn:r.turn,cost:2}]},{render:false});await save(message,r);return true;
  });
  if(!entered){const state=own(message),result=state?.result??'本次列盾突进尚未结束。';return state?.status==='done'?result:{status:state?.status==='cancelled'?'cancelled':'waiting',result};}
  try{
   await queue.run(actor.uuid,()=>raiseNativeShield(ctx));
   if(game.modules?.get('pf2e-auto-action-tracker')?.active){
    const result='双动作华丽活动已记录。请确认举盾效果，移动结束后可进行近战打击；动作追踪器里内含的这次打击请手动调整。';
    await save(message,{status:'manual',result});return {status:'waiting',result};
   }
   return await offerStrikeAfterMovement(ctx);
  }catch(error){await markUncertain(ctx);throw error;}
 }
 async function markUncertain({message}){
  if(isActiveGM(game)&&own(message)?.gmId===game.user.id&&game.messages.get(message.id)===message)await save(message,{status:'uncertain',result:'本次列盾突进待 GM 确认。'});
 }
 async function offerStrikeAfterMovement(ctx){
  validate(ctx);
  const result=(!shieldReady(ctx.actor)?'请先确认本次活动的举盾效果。':'')+afterMovement+(own(ctx.message).targetId?' 可以保留或更换预选目标。':'');
  await save(ctx.message,{status:'awaiting-target',result});return {status:'waiting',result};
 }
 async function finishStrike(ctx){
   const {message}=ctx;
   if(!await waitForShield(ctx))return offerStrikeAfterMovement(ctx);
   const choice=await callOwner(ctx,'setup',ownerSetup);validate(ctx);
   if(choice===null){await save(message,{status:'cancelled',result:cancelledStrike});return {status:'cancelled',result:own(message).result};}
   const {options}=targetContext(ctx);
   if(!options.some(o=>o.key===choice?.weaponKey)||![0,1,2].includes(choice.map))throw new UserFacingError('所选近战打击或 MAP 已改变。');
   if(!shieldReady(ctx.actor))return offerStrikeAfterMovement(ctx);
   await save(message,{status:'striking',weaponKey:choice.weaponKey,map:choice.map});selected(ctx);
   const checkId=await callOwner(ctx,'strike',ownerStrike);validate(ctx);
   if(checkId===null){await save(message,{status:'cancelled',result:cancelledStrike});return {status:'cancelled',result:own(message).result};}
   const selection=selected(ctx);defensiveAdvanceStrikeProof(game.messages.get(checkId),{...ctx,...selection,game,receipt:own(message)});
   await save(message,{status:'done',checkId,result:'列盾突进后续已完成：举盾与一次内含的近战打击；移动由玩家在地图上完成。'});return own(message).result;
 }
 async function continueUsage(message,user,{nonce:claim,targetUuid,skip=false}={}){
  gm();const ctx=await context(message,user);
  await queue.run(ctx.actor.uuid,async()=>{
   gm();validate(ctx);const r=own(message),uses=ctx.actor.flags?.[MODULE_ID]?.defensiveAdvanceUses??[];
   if(r?.status!=='awaiting-target'||r.nonce!==claim||!uses.some(u=>u.messageId===message.id&&u.nonce===claim)||r.turn===null&&uses.at(-1)?.nonce!==claim)throw new UserFacingError('这张列盾突进卡已过期或正在结算。');
   if(skip){await save(message,{status:'cancelled',result:cancelledStrike});return;}
   const target=await resolveTarget(ctx,[targetUuid]);gm();validate(ctx);
   if(!target)throw new UserFacingError('请用 T 选中一个可用的敌方目标，并准备近战武器。');
   await save(message,{status:'ready-to-strike',targetId:target.id,targetUuid:target.uuid,targetActorUuid:target.actor.uuid});
  });
  if(!skip)try{return await finishStrike(ctx);}catch(error){await markUncertain(ctx);throw error;}
 }
 function renderCard(message,html){
  const r=own(message),root=html?.[0]??html;
  root?.querySelector?.('.tpa-defensive-advance')?.remove();
  if(r?.status!=='awaiting-target'||message.flags?.[MODULE_ID]?.usage?.status==='pending'||r.userId!==game.user?.id||!canReadCard(message,game.user))return;
  const doc=root?.ownerDocument,container=root?.querySelector?.('.message-content')??root;
  if(!doc||!container?.append)return;
  const controls=doc.createElement('div');controls.className='tpa-defensive-advance';
  for(const [label,skip] of [['对所选目标使用内含打击',false],['略过打击',true]]){
   const button=doc.createElement('button');button.type='button';button.textContent=label;
   button.addEventListener('click',async()=>{
    try{
     const targets=skip?[]:values(game.user.targets);
     if(!skip&&targets.length!==1)throw new UserFacingError('请用 T 选中一个敌方目标。');
     const payload={messageId:message.id,nonce:r.nonce,targetUuid:targets[0]?.document?.uuid,skip};
     if(isActiveGM(game))await continueUsage(message,game.user,payload);
     else{
      const gmId=game.users.activeGM?.id;if(!socket||!gmId)throw new UserFacingError('列盾突进需要在线的主 GM。');
      const reply=await socket.executeAsUser('defensive-advance:continue',gmId,payload);if(!reply?.ok)throw replyError(reply,'未收到列盾突进结果，请核对原卡。');
     }
    }catch(error){onError(error);}
   });controls.append(button);
  }
  container.append(controls);
 }
 function register({Hooks:hooks,socket:api}={}){
  Hooks=hooks;socket=api;
  const id=Hooks.on('preCreateChatMessage',captureCard),render=Hooks.on('renderChatMessageHTML',renderCard);
  socket?.register('defensive-advance:setup',async function(payload){try{return {ok:true,value:await ownerSetup(payload,game.users.get(this.socketdata.userId))}}catch(error){return failedReply(error)}});
  socket?.register('defensive-advance:strike',async function(payload){try{return {ok:true,value:await ownerStrike(payload,game.users.get(this.socketdata.userId))}}catch(error){return failedReply(error)}});
  socket?.register('defensive-advance:continue',async function(payload){try{await continueUsage(game.messages.get(payload.messageId),game.users.get(this.socketdata.userId),payload);return {ok:true}}catch(error){return failedReply(error)}});
  return()=>{Hooks.off('preCreateChatMessage',id);Hooks.off('renderChatMessageHTML',render);};
 }
 return {resolveAction,requiresActualUse:item=>!!resolveAction(item),captureUsage,executeUsage,continueUsage,register,get diagnostic(){return startup}};
}
