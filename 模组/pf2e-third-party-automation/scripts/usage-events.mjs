import {MODULE_ID,SOURCES,hasSource} from './rules.mjs';
import {registerNativeSheetHandlers} from './native-sheet-handlers.mjs';
import {canReadCard,cardStatusHTML} from './card-markup.mjs';
import {UserFacingError,isAlreadyHandled,isChoiceCancelled,isUserFacing} from './errors.mjs';
import {unlinkedTokenActors} from './actor-state-index.mjs';

export {AlreadyHandledError,UserFacingError,isAlreadyHandled,isUserFacing} from './errors.mjs';
const STOPPED_NOTICE='没能自动完成，已停下。请照卡上已有结果手动完成。';
const STOPPED_CARD='已停下，没有重复消耗或掷骰。请照本卡已有结果手动完成。';

/**
 * Show player-facing failures and cancelled choices on the current client.
 * A repeated event is logged at debug level. Internal failures get a short notice.
 */
export function reportError(error,{notify=message=>globalThis.ui?.notifications?.warn(message)}={}){
 if(isAlreadyHandled(error))return console.debug(MODULE_ID,error.message);
 if(isUserFacing(error)||isChoiceCancelled(error))return notify(error.message);
 console.error(MODULE_ID,error);
 notify(STOPPED_NOTICE);
}

export const USE_ACTION_OPTION='origin:action:slug:use-action';
export const isActualUseMessage=message=>message?.flags?.[MODULE_ID]?.usageInput?.actualUse===true||message?.flags?.pf2e?.origin?.rollOptions?.includes(USE_ACTION_OPTION)===true;
const entries=[['breath','breath'],['circadian','rest'],['cycle','cycle']];
const values=collection=>Array.from(collection?.values?.()??collection??[]);
const authorId=message=>message.author?.id??message.user?.id??message.user;
export const defaultUsageAction=item=>entries.find(([key])=>hasSource(item,SOURCES[key]))?.[1];
const defaultFrequencyMatch=item=>hasSource(item,SOURCES.breath);
const usageLabels={waiting:'下一步',cancelled:'已取消',done:'已完成',error:'没能自动完成'};

// Older cards also keep a human-readable account of the operation in flags.
// Project only known routine receipts. Unknown results, private checks and recovery instructions stay intact.
function completionText({action,result}){
 if(action==='counter-performance'||action==='defensive-advance')return '';
 if(action==='medic:treat-condition'||action==='medic:doctors-visitation'){
  if(result==='本次处理状态已结算。'||result==='本次医疗已完成。')return '';
 }
 if(action==='dual:double-slice'||action==='dual:twin-takedown'){
  const hit=/^已完成两次打击尝试，(1次平检失败，)?([12])次命中；合并伤害只需应用一次。$/.exec(result);
  if(hit)return hit[1]?'一次平检失败。':hit[2]==='2'?'合并伤害只需应用一次。':'';
  if(result==='已生成合并伤害，请从伤害卡应用一次。')return '合并伤害只需应用一次。';
 }
 if(action?.startsWith?.('spell-combination:')&&typeof result==='string'&&result.startsWith('活动已结算。每名目标按自己的伤害卡应用一次。')){
  return result.slice('活动已结算。'.length);
 }
 return null;
}

/**
 * The stored error text of an internal failure stays in the flag for the GM and is never rendered.
 * `next` shows only while waiting: providers that later mark the usage done spread the old flag.
 */
export function usageStatusHTML(usage,spellUse){
 const maneuver=spellUse?.kind==='strike'&&spellUse.maneuver&&['waiting','done'].includes(usage?.status);
 const label=maneuver?'法术打击结果':usageLabels[usage?.status];
 if(!label)return '';
 let lines;
 const summary=usage.status==='done'&&!maneuver?completionText(usage):null;
 if(summary==='')return '';
 if(summary!==null)lines=[{text:summary}];
 else if(usage.status==='error')lines=[{label,text:usage.userFacing?usage.error:STOPPED_CARD}];
 else if(usage.status==='waiting'&&usage.next)lines=[...usage.result?[{label:maneuver?label:'结果',text:usage.result}]:[],{label:'下一步',text:usage.next}];
 else lines=[{label,text:usage.result}];
 return cardStatusHTML(lines,{className:'third-party-usage-result'});
}

const usageItemTypes=['feat','action','spell'];
function isUsageCard(message){
 const own=message?.flags?.[MODULE_ID],pf=message?.flags?.pf2e;
 if(!pf||own?.usage||own?.usageGenerated||message.isRoll||message.rolls?.length||message.isCheckRoll)return false;
 const context=pf.context?.type;
 if(pf.context&&context!=='self-effect'&&context!=='spell-cast')return false;
 return pf.origin?usageItemTypes.includes(pf.origin.type):context==='self-effect';
}

export function parseUsageMessage(message,item,{resolveAction=defaultUsageAction}={}){
 if(!item?.actor||!usageItemTypes.includes(item.type)||!isUsageCard(message))return null;
 const flags=message?.flags??{},own=flags[MODULE_ID]??{},pf=flags.pf2e??{};
 if(pf.context?.type==='spell-cast'&&item.type!=='spell')return null;
 const actor=item.actor,origin=pf.origin;
 if(origin){
  if(origin.uuid!==item.uuid||(origin.actor&&origin.actor!==actor.uuid))return null;
 }else if(pf.context?.type!=='self-effect'||pf.context.item!==item.id)return null;
 if(message.speaker?.actor!==actor.id)return null;
 const action=resolveAction(item,message);if(!action)return null;
 return {action,itemUuid:item.uuid,actorUuid:actor.uuid,userId:authorId(message),actualUse:isActualUseMessage(message),frequencyReceiptId:own.usageInput?.frequencyReceiptId??null};
}

/** Mirror committed frequency values so concurrent stale writes cannot pay for two usages. */
export function createFrequencyTracker({now=Date.now,ttl=Infinity,matches=defaultFrequencyMatch}={}){
 const observed=new Map(),receipts=new Map(),consumed=new Map();
 return {
  seed(item,{ifMissing=false}={}){
   const frequency=item.system?.frequency;
   if(!frequency||(ifMissing&&observed.has(item.uuid))||!matches(item))return;
   observed.set(item.uuid,frequency.value??frequency.max);
  },
  observe(item,options,userId){
   if(!item.system?.frequency){if(observed.size)observed.delete(item.uuid);return null;}
   if(!matches(item))return null;
   const before=observed.get(item.uuid),after=item.system.frequency?.value;
   observed.set(item.uuid,after);
   const proof=options?.[MODULE_ID]?.frequencyReceipt;
   if(ttl!==Infinity)for(const[id,entry]of receipts)if(now()-entry.observedAt>ttl)receipts.delete(id);
   if(!proof||typeof proof.id!=='string'||proof.itemUuid!==item.uuid||proof.userId!==userId||proof.before!==before||proof.after!==after||!Number.isInteger(before)||before<1||after!==before-1||receipts.has(proof.id)||consumed.has(proof.id))return null;
   const receipt={id:proof.id,itemUuid:item.uuid,userId,before,after,createdAt:proof.createdAt};
   receipts.set(proof.id,{receipt,observedAt:now()});return receipt;
  },
  claim(id,{itemUuid,userId,messageId=null}){
   const entry=receipts.get(id);
   if(!entry||entry.receipt.itemUuid!==itemUuid||entry.receipt.userId!==userId||now()-entry.observedAt>ttl)throw Error('技能使用次数回执无效或已经结算。');
   receipts.delete(id);consumed.set(id,{itemUuid,messageId});return entry.receipt;
  },
  remember(receipt,messageId){if(receipt?.id&&receipt.itemUuid&&messageId){receipts.delete(receipt.id);consumed.set(receipt.id,{itemUuid:receipt.itemUuid,messageId});}},
  forgetMessage(messageId){for(const[id,entry]of consumed)if(entry.messageId===messageId)consumed.delete(id);},
  forget(itemUuid){observed.delete(itemUuid);for(const[id,entry]of receipts)if(entry.receipt.itemUuid===itemUuid)receipts.delete(id);for(const[id,entry]of consumed)if(entry.itemUuid===itemUuid)consumed.delete(id);},
  clear(){observed.clear();receipts.clear();consumed.clear();},
  diagnostic(){return {observed:observed.size,unclaimed:receipts.size,consumed:consumed.size};},
 };
}

/**
 * Install on every client at ready; only activeGM calls executeUsage. Returns an unregister function.
 * A failed usage is reported on its card; `onError` only logs, it must not notify the GM again.
 */
export function registerUsageEvents({game,Hooks,executeUsage,resolveAction=defaultUsageAction,requiresActualUse=()=>false,observeOnly=()=>false,captureUsage=()=>null,onMessageOutcome=()=>false,observeItemUse=(_item,native)=>native(),tracksFrequency=defaultFrequencyMatch,fromUuid=globalThis.fromUuid,libWrapper=globalThis.libWrapper,canvas=globalThis.canvas,onError=error=>{if(!isUserFacing(error))console.error(MODULE_ID,error)},now=Date.now}){
 const tracker=createFrequencyTracker({now,matches:tracksFrequency}),pending=new Map(),scopes=new Map(),inFlight=new Set(),processing=new Set(),registrations=[],wrappers=[],sheetWrappers=[],listeners=new Map();
 const on=(name,callback)=>registrations.push([name,Hooks.on(name,callback)]);
 const scopeActive=item=>scopes.has(item.uuid);
 const tracksUse=item=>!!resolveAction(item)||observeOnly(item);
 const selectedTargets=()=>[...new Set(values(game.user.targets).map(t=>t.document?.uuid??t.uuid).filter(uuid=>typeof uuid==='string'))];
 const takeReceipt=(item,actualUse)=>{
  const key=item.uuid+':'+game.user.id,receipts=pending.get(key)??[];
  const receipt=actualUse?receipts.shift()??null:null;
  if(receipts.length)pending.set(key,receipts);else pending.delete(key);
  return receipt;
 };
 const randomId=()=>globalThis.foundry?.utils?.randomID?.()??globalThis.crypto.randomUUID();
 on('deleteItem',item=>{tracker.forget(item.uuid);scopes.delete(item.uuid);for(const key of pending.keys())if(key.startsWith(item.uuid+':'))pending.delete(key);});
 if(tracksFrequency){
  // Remote GMs receive the committed update without a preUpdateItem hook.
  const gm=game.user.isGM??game.user.id===game.users.activeGM?.id;
  if(gm){
   const seedActor=actor=>{for(const item of values(actor?.items))tracker.seed(item);};
   const seedScene=(scene,visit)=>{for(const token of values(scene?.tokens))visit(token.actor);};
   const seen=new WeakSet(),seedOnce=actor=>{if(actor&&!seen.has(actor)){seen.add(actor);seedActor(actor);}};
   // An unlinked Token's Actor is built only where it could hold a tracked item: one stored
   // in its delta, a base item the tracker matches, or a base item whose match may depend
   // on a feature the delta adds.
   const frequent=item=>!!item?.system?.frequency,trackedBases=new Map();
   const baseTracked=base=>{if(!trackedBases.has(base))trackedBases.set(base,values(base.items).some(item=>frequent(item)&&tracksFrequency(item)));return trackedBases.get(base);};
   const maySeed=(delta,base)=>values(delta.items).some(frequent)||baseTracked(base)||values(delta.items).length>0&&values(base.items).some(frequent);
   for(const actor of values(game.actors))seedOnce(actor);
   for(const actor of unlinkedTokenActors(game,maySeed))seedOnce(actor);
   // The canvas has already built the Actors of the scene it shows.
   seedScene(canvas?.scene,seedOnce);
   on('createItem',item=>tracker.seed(item));
   on('createActor',seedActor);
   on('createToken',token=>seedActor(token.actor));
   on('canvasReady',view=>seedScene(view?.scene,seedActor));
  }
  const remember=message=>tracker.remember(message.flags?.[MODULE_ID]?.usage?.frequencyReceipt,message.id);
  let restored=false;
  on('updateChatMessage',remember);
  on('deleteChatMessage',message=>tracker.forgetMessage(message.id));
  on('preUpdateItem',(item,changes,options,userId)=>{
   const before=item.system?.frequency?.value,after=changes['system.frequency.value']??changes.system?.frequency?.value;
   if(!Number.isInteger(before)||before<1||after!==before-1||processing.has(item.uuid)||options?.[MODULE_ID]?.usageInternal||!tracksFrequency(item))return;
   if(!gm)tracker.seed(item,{ifMissing:true});
   const receipt={id:randomId(),itemUuid:item.uuid,userId,before,after,createdAt:now()};
   options[MODULE_ID]={...options[MODULE_ID],frequencyReceipt:receipt};
  });
  on('updateItem',(item,changes,options,userId)=>{
   if(!gm&&userId!==game.user.id){tracker.observe(item,null,userId);return;}
   // Recover spent IDs before this client accepts its first native payment.
   if(!restored&&options?.[MODULE_ID]?.frequencyReceipt){
    for(const message of values(game.messages))remember(message);
    restored=true;
   }
   const receipt=tracker.observe(item,options,userId);
   if(receipt&&userId===game.user.id){const key=item.uuid+':'+userId;pending.set(key,[...(pending.get(key)??[]),receipt]);}
  });
 }
 // PF2e's private native Use builder bypasses toMessage for selfEffect items.
 // This hook runs on the creating client and preserves that use boundary.
 on('preCreateChatMessage',message=>{
  const pf=message.flags?.pf2e,own=message.flags?.[MODULE_ID];
  if(pf?.context?.type!=='self-effect'||own?.usageInput||own?.usage||own?.usageGenerated)return;
  const actor=message.actor??game.actors.get?.(message.speaker?.actor),item=actor?.items?.get?.(pf.context.item);
  if(!item||!tracksUse(item))return;
  const scope=scopeActive(item)?scopes.get(item.uuid):null;
  const receipt=takeReceipt(item,true),actualUse=!!scope||!!receipt;
  const targetUuids=scope?.targetUuids??selectedTargets();scopes.delete(item.uuid);
  message.updateSource({[`flags.${MODULE_ID}.usageInput`]:{actualUse,frequencyReceiptId:receipt?.id??null,targetUuids,...(scope?.shiftKey?{shiftKey:true}:{})}});
 });

 // Original native sheet Use buttons call a private PF2e function; capture its actual DOM boundary.
 const nativeSheetClasses=new Set();
 const releaseNativeUse=app=>{const previous=listeners.get(app);if(previous){previous.element.removeEventListener('click',previous.listener,true);listeners.delete(app);}for(const[uuid,scope]of scopes)if(scope.app===app&&!scope.running)scopes.delete(uuid);};
 const captureNativeUse=(app,html)=>{
  const element=html?.[0]??html,actor=app.actor??app.document;
  if(!element?.addEventListener||!actor?.items||listeners.get(app)?.element===element)return;
  releaseNativeUse(app);
  const listener=event=>{
   const button=event.target?.closest?.('[data-action="use-action"],button.use-action');
   const id=button?.closest?.('[data-item-id]')?.dataset.itemId;
   const item=actor.items.get?.(id);if(!item||!tracksUse(item))return;
   // Supported native sheets have a Promise boundary below; this capture is
   // only for external sheets. Their one-use scope ends at the card or close.
   if(![...nativeSheetClasses].some(cls=>app instanceof cls))scopes.set(item.uuid,{app,running:false,targetUuids:selectedTargets(),shiftKey:event.shiftKey===true});
  };
  element.addEventListener('click',listener,true);listeners.set(app,{element,listener});
 };
 on('renderActorSheetPF2e',captureNativeUse);
 on('renderCharacterSheetPF2e',captureNativeUse);
 on('renderActorSheetV2',captureNativeUse);
 for(const hook of ['closeApplication','closeApplicationV2','closeActorSheetPF2e','closeCharacterSheetPF2e','closeActorSheetV2'])on(hook,releaseNativeUse);

 if(libWrapper){
  const wrap=(path,callback,type='WRAPPER')=>{libWrapper.register(MODULE_ID,path,callback,type);wrappers.push(path)};
  for(const[type,definitions]of Object.entries(globalThis.CONFIG?.Actor?.sheetClasses??{}))for(const[key,definition]of Object.entries(definitions??{})){
   const cls=definition.cls;if(!cls?.prototype?.activateClickListener||nativeSheetClasses.has(cls))continue;nativeSheetClasses.add(cls);
   sheetWrappers.push(registerNativeSheetHandlers(libWrapper,`CONFIG.Actor.sheetClasses.${type}[${JSON.stringify(key)}].cls.prototype.activateClickListener`,(app,handlers)=>{
    const native=handlers?.['use-action'];if(typeof native!=='function')return handlers;
    handlers['use-action']=async function(event,button){
     const id=button?.closest?.('[data-item-id]')?.dataset.itemId,item=app.actor?.items?.get?.(id);
     if(!item||!tracksUse(item))return native.call(this,event,button);
     const scope={app,running:true,targetUuids:selectedTargets(),shiftKey:event?.shiftKey===true};scopes.set(item.uuid,scope);
     try{return await observeItemUse(item,()=>native.call(this,event,button),{entry:'native-sheet'});}finally{if(scopes.get(item.uuid)===scope)scopes.delete(item.uuid);}
    };return handlers;
   }));
  }
  // Auto Action Tracker 0.19.1 calls setFlag even when toMessage(create:false)
  // returned an unsaved draft. Keep its exact item-usage annotation in the draft.
  wrap('CONFIG.ChatMessage.documentClass.prototype.setFlag',async function(wrapped,namespace,key,value){
   if(!this.id&&namespace==='pf2e-auto-action-tracker'&&key==='itemUsage'&&value?.uuid===this.flags?.pf2e?.origin?.uuid){
    const item=await fromUuid(value.uuid);
    if(item&&tracksUse(item)){this.updateSource({[`flags.${namespace}.${key}`]:value});return this;}
   }
   return wrapped(namespace,key,value);
  },'MIXED');
  // This public native hotbar entry encloses its frequency update and private message builder.
  wrap('game.pf2e.rollItemMacro',async function(wrapped,uuid,event){
   let item=typeof uuid==='string'&&uuid.includes('.')?await fromUuid(uuid):null;
   if(!item&&typeof uuid==='string'){
    const speaker=globalThis.ChatMessage?.getSpeaker?.()??{};
    const actor=globalThis.canvas?.tokens?.get?.(speaker.token)?.actor??game.actors.get?.(speaker.actor);
    item=actor?.items.get?.(uuid);
   }
   if(!item)return wrapped(uuid,event);
   if(!tracksUse(item))return observeItemUse(item,()=>wrapped(uuid,event));
   const scope={running:true,targetUuids:selectedTargets(),shiftKey:event?.shiftKey===true};scopes.set(item.uuid,scope);
   try{return await observeItemUse(item,()=>wrapped(uuid,event))}finally{if(scopes.get(item.uuid)===scope)scopes.delete(item.uuid)}
  });
  for(const type of ['feat','action','spell'])wrap(`CONFIG.PF2E.Item.documentClasses.${type}.prototype.toMessage`,async function(wrapped,event,options={}){
   const route=resolveAction(this),captured=captureUsage(this,{options,event});
   if(!route&&!captured?.nativeCast&&!observeOnly(this))return wrapped(event,options);
   const scope=scopeActive(this)?scopes.get(this.uuid):null;
   const targetUuids=scope?.targetUuids??selectedTargets();
   const usingItem=options.actualUse===true||!!scope;
   scopes.delete(this.uuid);
   const castNonce=captured?.nativeCast?.id,settle=outcome=>castNonce?onMessageOutcome(this,options,{...outcome,castNonce}):false;
   try{
   // Building a draft first preserves Toolbelt's own actualUse roll option and its normal card template.
   const message=await wrapped(event,{...options,create:false});if(!message){settle({error:Error('原生施法未生成消息。')});return message;}
   if(captured)message.updateSource(Object.fromEntries(Object.entries(captured).map(([key,value])=>[`flags.${MODULE_ID}.${key}`,value])));
   if(route&&message.flags?.pf2e?.origin)message.updateSource({'flags.pf2e.origin.rollOptions':[...new Set([...(message.flags.pf2e.origin.rollOptions??[]),`${MODULE_ID}:usage:${route}`])]});
   const actualUse=usingItem||isActualUseMessage(message);
   const receipt=takeReceipt(this,actualUse);
   message.updateSource({[`flags.${MODULE_ID}.usageInput`]:{...message.flags?.[MODULE_ID]?.usageInput,actualUse,frequencyReceiptId:receipt?.id??null,targetUuids:message.flags?.[MODULE_ID]?.usageInput?.targetUuids??targetUuids,...(actualUse&&(scope?.shiftKey||event?.shiftKey===true)?{shiftKey:true}:{})}});
   if(options.create===false)return message;
   const cls=globalThis.getDocumentClass('ChatMessage');
   const created=await cls.create(message.toObject(),{renderSheet:false});
   if(created)settle({message:created});else settle({error:Error('原生施法未生成消息。')});
   return created;
   }catch(error){if(settle({error})===true)return null;throw error;}
  });
 }

 on('renderChatMessageHTML',(message,html)=>{
  const element=html?.[0]??html,flags=message.flags?.[MODULE_ID];
  element?.querySelector?.('.third-party-usage-result')?.remove();
  if((flags?.spellCombinationUse?.maneuver||flags?.medicInput||flags?.medic||flags?.defensiveAdvance)&&!canReadCard(message,game.user))return;
  // The saved handoff can outlive the button. Suppress its stale copy even for viewers without controls.
  const usage=flags?.usage;
  if(usage?.action==='medic:doctors-visitation'&&usage.status==='waiting'&&flags.medic?.branch==='battle-medicine')return;
  const markup=usageStatusHTML(flags?.usage,flags?.spellCombinationUse);
  if(markup)(element?.querySelector?.('.message-content')??element)?.insertAdjacentHTML?.('beforeend',markup);
 });

 on('createChatMessage',async(message,_options,creatingUserId)=>{
  if(game.user?.id!==game.users.activeGM?.id||inFlight.has(message.id))return;
  let event,claimed=false;
  try{
   if(!isUsageCard(message))return;
   inFlight.add(message.id);
   const pf=message.flags?.pf2e??{},itemUuid=pf.origin?.uuid;
   const item=itemUuid?await fromUuid(itemUuid):message.item??message.actor?.items?.get?.(pf.context?.item)??game.actors.get?.(message.speaker?.actor)?.items.get?.(pf.context?.item);
   event=parseUsageMessage(message,item,{resolveAction});if(!event)return;
   // Opted-in activities ignore display cards before claiming a usage or resource.
   if(!event.actualUse&&(event.action===defaultUsageAction(item)||requiresActualUse(item,event.action)))return;
   const user=game.users.get(event.userId);
   if(!user||(creatingUserId&&event.userId!==creatingUserId)||!item.actor.testUserPermission(user,'OWNER'))return;
   if(game.user?.id!==game.users.activeGM?.id||message.flags?.[MODULE_ID]?.usage)return;
   const frequencyReceipt=event.frequencyReceiptId?tracker.claim(event.frequencyReceiptId,{itemUuid:item.uuid,userId:user.id,messageId:message.id}):null;
   await message.update({[`flags.${MODULE_ID}.usage`]:{status:'pending',action:event.action,userId:user.id,processedBy:game.user.id,frequencyReceipt}});claimed=true;
   if(game.user?.id!==game.users.activeGM?.id)throw new UserFacingError('主GM已改变；本次消耗已记录，请由GM继续处理。');
   processing.add(item.uuid);
   try{
    const result=await executeUsage({actor:item.actor,item,message,user,action:event.action,frequencyReceipt});
    const status=['waiting','cancelled','done'].includes(result?.status)?result.status:'done',detail=typeof result==='string'?result:typeof result?.result==='string'?result.result:undefined;
    const next=typeof result?.next==='string'?result.next:undefined;
    await message.update({[`flags.${MODULE_ID}.usage`]:{status,action:event.action,userId:user.id,processedBy:game.user.id,frequencyReceipt,result:detail,...next?{next}:{}}});
   }finally{processing.delete(item.uuid)}
  }catch(error){
   // The work was done by another run. A card this run already marked pending
   // must not stay pending: nothing happened on it.
   if(isAlreadyHandled(error)){
    console.debug(MODULE_ID,error.message);
    if(claimed&&message.flags?.[MODULE_ID]?.usage?.status==='pending')await message.update({[`flags.${MODULE_ID}.usage`]:{...message.flags[MODULE_ID].usage,status:'cancelled',result:'已经处理过，没有重复执行。'}}).catch(onError);
    return;
   }
   // A choice the player closed ends the usage the same way a returned cancellation does.
   if(event&&isChoiceCancelled(error)){
    await message.update({[`flags.${MODULE_ID}.usage`]:{...message.flags?.[MODULE_ID]?.usage,status:'cancelled',action:event.action,result:error.message,processedBy:game.user.id}}).catch(onError);
    return;
   }
   if(event)await message.update({[`flags.${MODULE_ID}.usage`]:{...message.flags?.[MODULE_ID]?.usage,status:'error',action:event.action,error:error.message,userFacing:isUserFacing(error),processedBy:game.user.id}}).catch(onError);
   onError(error);
  }finally{inFlight.delete(message.id)}
 });
 return ()=>{
  for(const[name,id]of registrations)Hooks.off(name,id);
  for(const path of wrappers)libWrapper.unregister(MODULE_ID,path);
  for(const release of sheetWrappers)release();
  for(const app of listeners.keys())releaseNativeUse(app);
  tracker.clear();pending.clear();scopes.clear();
 };
}
