import {METAPOWER_SOURCES,metapowerKind,powerProfile,sourceUuid,buildChannelSnapshot,siphonMultiplier} from './rules.mjs';
import {MODULE_ID,createMetapowerLedger,chargedEffect} from './lifecycle.mjs';
import {createMetapowerObserver} from './observer.mjs';
import {renderMetapowerCard} from './card.mjs';
import {installActionEntrances,wrapSheetHandlers,createToolbeltEntrance,patchHudController,installLegacyActionBoundary,ensureNativeUseControls} from './entrances.mjs';
import {registerNativeSheetHandlers} from '../native-sheet-handlers.mjs';
import {convertSiphonRoll,applyNativeOutcomeInPlace,SiphonMaterialChoice} from './damage.mjs';
import {showNativeChoice,publicTargetName} from '../native-context.mjs';
import {createActorStateIndex,deltaOrBase} from '../actor-state-index.mjs';
import {activeElectricityEffect} from '../eldamon-electricity.mjs';
import {ELEMENTAL_POWERS_SOURCE} from '../eldamon-voltage.mjs';
import {UserFacingError,failedReply,replyError} from '../errors.mjs';
const values=c=>Array.from(c?.values?.()??c??[]);
const metapowerPending=data=>{const state=data.flags?.[MODULE_ID]?.metapower;return !!(state?.armed||state?.pending||Object.values(state?.receipts??{}).some(r=>r.delivery&&r.delivery.status!=='done'))};
const prefix=`${MODULE_ID}:metapower:`;
const receiptSnapshot=(actor,nonce)=>structuredClone(actor.flags?.[MODULE_ID]?.metapower?.receipts?.[nonce]);
const targetSnapshot=(actor,nonce)=>structuredClone(actor.flags?.[MODULE_ID]?.metapower?.receipts?.[nonce]?.selection?.targetUuids);
/** Ordinary native actions need no transaction while the metapower window is idle.
 * Read live flags: cloning the growing receipt ledger is itself unnecessary here. */
export function needsMetapowerObservation({actor,item},supportsOriginalUse=()=>false){
 const state=actor?.flags?.[MODULE_ID]?.metapower;
 return !!(metapowerKind(item)||powerProfile(item)||sourceUuid(item)===ELEMENTAL_POWERS_SOURCE||item&&supportsOriginalUse(item)||state?.armed||state?.pending||
  Object.values(state?.receipts??{}).some(receipt=>receipt.delivery&&receipt.delivery.status!=='done'));
}
export function adjustMetapowerCheckContext(snapshot,context){
 if(context.type!=='saving-throw'||snapshot.saveDowngrade!==1)return context;
 return {...context,dosAdjustments:[...(context.dosAdjustments??[]),{adjustments:{all:{label:'报复电击 · 放电',amount:-1}}}]};
}
export function preserveMetapowerOnAlter(original,result){
 const proof=original?.options?.[MODULE_ID]?.metapowerDamage;
 if(proof&&result?.options)result.options[MODULE_ID]={...result.options[MODULE_ID],metapowerDamage:structuredClone(proof)};
 const manual=original?.options?.[MODULE_ID]?.manualSiphonDamage;
 if(manual&&result?.options)result.options[MODULE_ID]={...result.options[MODULE_ID],manualSiphonDamage:structuredClone(manual)};
 const failure=original?.options?.[MODULE_ID]?.metapowerShotFailure;
 if(failure&&result?.options)result.options[MODULE_ID]={...result.options[MODULE_ID],metapowerShotFailure:structuredClone(failure)};
 return result;
}

export function createMetapowerProvider({game,fromUuid,onError=console.error,selectChoice=showNativeChoice,onCommittedChannel=async()=>{},beforeChannel,validateSelection,supportsOriginalUse=()=>false,interceptDamageMessage=(_roll,data,options,native)=>native(data,options)}){
 const ledger=createMetapowerLedger({game,fromUuid,validateSelection}),deliveries=new Map();let socket;
 const activeActors=createActorStateIndex({game,matches:metapowerPending,mayMatch:deltaOrBase(metapowerPending)});
 const eligible=actor=>actor?.type==='character'&&values(actor.items).some(item=>metapowerKind(item)||powerProfile(item)||sourceUuid(item)===ELEMENTAL_POWERS_SOURCE);
 const request=async(method,payload)=>{
  if(!socket||!game.users.activeGM)throw new UserFacingError('威能调整自动化需要在线的主GM与socketlib。');
  const response=await socket.executeAsUser(`metapower:${method}`,game.users.activeGM.id,payload);
  if(!response?.ok)throw replyError(response,'威能调整协调器未响应。');
  return response.value;
 };
 async function deliverCommitted({actorUuid,nonce}){
  if(game.user?.id!==game.users.activeGM?.id)throw Error('已提交动作的后续结算需要主GM执行。');
  const key=`${actorUuid}:${nonce}`;if(deliveries.has(key))return deliveries.get(key);
  const task=(async()=>{
   const actor=await fromUuid(actorUuid),initial=receiptSnapshot(actor,nonce);
   if(initial?.status!=='committed'||!initial.delivery||initial.delivery.status==='done')return initial;
   try{
    const receipt=await ledger.delivery({actorUuid,nonce,status:'started'},game.user),message=await fromUuid(receipt.messageUuid),user=game.users.get(receipt.userId);
    if(!user||!message||message.flags?.[MODULE_ID]?.metapowerUse?.nonce!==nonce||message.speaker?.actor!==actor.id)throw Error('无法取得已提交的原始卡或操作者；需要GM核对。');
    // Both consume the already-persisted receipt. Publish the card without
    // making its acknowledgement block effects; settle both before recovery.
    const outcomes=await Promise.allSettled([
     Promise.resolve().then(()=>message.update({[`flags.${MODULE_ID}.metapowerUse.status`]:'committed'})),
     Promise.resolve().then(()=>onCommittedChannel({receipt,message,user})),
    ]);
    const failure=outcomes.find(result=>result.status==='rejected');if(failure)throw failure.reason;
    const result=await ledger.delivery({actorUuid,nonce,status:'done'},game.user);
    await message.update({[`flags.${MODULE_ID}.metapowerUse.deliveryStatus`]:'done'});return result;
   }catch(error){
    const result=await ledger.delivery({actorUuid,nonce,status:'pending',error:error.message},game.user).catch(()=>receiptSnapshot(actor,nonce));onError(error);return result;
   }
  })().finally(()=>deliveries.delete(key));deliveries.set(key,task);return task;
 }
 async function select(item,input={}){
  const profile=powerProfile(item);
  if(!profile)return {};
  const armedKind=structuredClone(item.actor.flags?.[MODULE_ID]?.metapower?.armed?.kind);
  let selection={discharge:false};
  if(profile.id!=='high-voltage'){
   const choices=[];
   for(const discharge of [false,true]){
    if(discharge&&!chargedEffect(item.actor))continue;
    if(discharge&&armedKind==='siphoning'&&profile.id==='reactive-chain')continue;
    const distances=profile.areaType?Array.from({length:25},(_,i)=>5+i*5):[null];
    for(const baseDistance of distances){
     const candidate={discharge,...(baseDistance?{baseDistance}:{})};let snapshot;
     try{snapshot=buildChannelSnapshot({kind:armedKind??'normal',item,selection:candidate,policy:{dischargeNonDamage:'remove',dischargeArea:'retain',dischargeRange:'retain',dischargeSaveDowngrade:'retain',highVoltage:'convert'}})}catch{continue}
     choices.push({value:JSON.stringify(candidate),label:`${discharge?'放电：蓄电 −1':'普通分支'}${snapshot.area?` · ${snapshot.area.distance} 尺` : ''}${armedKind==='siphoning'?' · 虹吸':''}`});
    }
   }
   const result=choices.length===1?choices[0].value:await selectChoice({title:item.name,prompt:'选择本次使用的分支',choices});if(!result)return null;selection=JSON.parse(result);
  }
  if(beforeChannel){selection=await beforeChannel({item,selection:{...selection,...input},kind:armedKind??'normal'});if(!selection||profile.id==='reactive-chain')return selection;}
  if(profile.reaction){
   const chain=profile.id==='reactive-chain';
   // The actual native reaction Use is already the operator's declaration.
   // Only Reactive Chain's damage basis can require an additional real input.
   selection.triggerConfirmed=true;
   if(chain){
    selection.eligibleTargetConfirmed=true;
    const supplied=selection.triggerDamage??input.triggerDamage;
    if(Number.isFinite(supplied)&&supplied>0)selection.triggerDamage=supplied;
    else{
     const damage=await globalThis.foundry.applications.api.DialogV2.wait({
      window:{title:item.name},content:'<label>本次触发已结算的电击伤害 <input name="triggerDamage" type="number" min="1" step="1" required></label>',
      buttons:[
       {action:'use',label:'使用此伤害值',callback:(_event,button)=>button.form.elements.namedItem('triggerDamage').valueAsNumber},
       {action:'cancel',label:'取消',type:'button',callback:()=>false}
      ],rejectClose:false
     });
     if(!Number.isInteger(damage)||damage<1)return null;
     selection.triggerDamage=damage;
    }
   }
  }
  return selection;
 }
 const observer=createMetapowerObserver({request,select,captureInput:()=>({targetUuids:values(game.user.targets).map(t=>t.document?.uuid??t.uuid).filter(Boolean)}),onError});
 const observe=(context,native)=>eligible(context.actor)&&needsMetapowerObservation(context,supportsOriginalUse)?observer.observe(context,native):native();
 async function validateDamageProof(proof){
  const card=game.messages.get(proof?.cardId),actor=await fromUuid(proof?.actorUuid),receipt=actor?.flags?.[MODULE_ID]?.metapower?.receipts?.[proof?.nonce];
  if(!card||!receipt||receipt.status!=='committed'||receipt.messageUuid!==card.uuid||card.flags?.[MODULE_ID]?.metapowerUse?.nonce!==proof.nonce||receipt.snapshot?.itemUuid!==card.flags?.pf2e?.origin?.uuid)throw Error('威能调整的伤害来源或聊天卡绑定无效。');
  return receipt.snapshot;
 }
 async function beforeDamage(actor,params){
  if(params.damage?.options?.[MODULE_ID]?.manualSiphonDamage)throw new UserFacingError('请由 GM 按本卡的骰子分别算出材质、目标倍率和无类型实伤，再手动应用。');
  const failure=params.damage?.options?.[MODULE_ID]?.metapowerShotFailure;
  if(failure){const snapshot=await validateDamageProof(failure),source=await fromUuid(failure.actorUuid),targets=targetSnapshot(source,failure.nonce),token=await fromUuid(failure.targetTokenUuid);if(snapshot.powerId!=='electric-shot'||failure.targetActorUuid!==actor.uuid||targets?.length!==1||targets[0]!==failure.targetTokenUuid||token?.actor?.uuid!==actor.uuid||(params.token?.document??params.token)?.uuid!==failure.targetTokenUuid)throw Error('电能射击对带电目标的失败伤害绑定原始目标。');}
  const proof=params.damage?.options?.[MODULE_ID]?.metapowerDamage;if(!proof)return null;
  const snapshot=await validateDamageProof(proof),multiplier=siphonMultiplier(snapshot,actor.traits??actor.system?.traits?.value??[]);
  return {params:multiplier===1?params:{...params,damage:params.damage.alter(multiplier,0)}};
 }
 async function interceptCheck(wrapped,check,context={},...args){
  const option=values(context.options).find(o=>o.startsWith(prefix));if(!option)return wrapped(check,context,...args);
  const [cardId,nonce]=option.slice(prefix.length).split(':'),card=game.messages.get(cardId),proof={cardId,nonce,actorUuid:card?.flags?.[MODULE_ID]?.metapowerUse?.actorUuid};
  const snapshot=await validateDamageProof(proof);
  if(context.item?.uuid!==snapshot.itemUuid&&context.origin?.item?.uuid!==snapshot.itemUuid)throw Error('原生检定来源与绑定威能不一致。');
  return wrapped(check,adjustMetapowerCheckContext(snapshot,context),...args);
 }
 function register({Hooks,libWrapper,socket:api}){
  // Only the active GM reads this index; it is built on that first read.
  socket=api;activeActors.register(Hooks,{recover:false});
  for(const method of ['begin','start','finish','clear','expire','reconcile'])socket.register(`metapower:${method}`,async function(payload){try{const result=await ledger[method](payload,game.users.get(this.socketdata.userId));return {ok:true,value:method==='finish'&&result?.delivery?await deliverCommitted({actorUuid:payload.actorUuid,nonce:result.nonce}):result}}catch(error){return failedReply(error)}});
  socket.register('metapower:deliver',async function(payload){try{const actor=await fromUuid(payload.actorUuid),user=game.users.get(this.socketdata.userId);if(!actor?.testUserPermission(user,'OWNER'))throw new UserFacingError('需要拥有此角色的权限。');return {ok:true,value:await deliverCommitted(payload)}}catch(error){return failedReply(error)}});
  socket.register('metapower:ack-delivery',async function(payload){try{const user=game.users.get(this.socketdata.userId);if(user!==game.users.activeGM||payload.confirmation!=='gm-manual-effects-settled'||deliveries.has(`${payload.actorUuid}:${payload.nonce}`))throw new UserFacingError('自动后续结算停止后，只有主GM可以确认已手动完成结算。');return {ok:true,value:await ledger.delivery({...payload,status:'done'},user)}}catch(error){return failedReply(error)}});
  const recoverDeliveries=()=>{if(game.user?.id!==game.users.activeGM?.id)return;for(const actor of activeActors.values())for(const r of Object.values(actor.flags?.[MODULE_ID]?.metapower?.receipts??{}))if(r.delivery&&r.delivery.status!=='done')deliverCommitted({actorUuid:actor.uuid,nonce:r.nonce}).catch(onError)};
  Hooks.on('userConnected',recoverDeliveries);Hooks.on('updateUser',recoverDeliveries);Promise.resolve().then(recoverDeliveries);
  const wrap=(path,fn,type='WRAPPER')=>libWrapper.register(MODULE_ID,path,fn,type);
  // Endpoint is synchronous admission evidence collection, not an async create
  // hook; original batch/options and the actual native document objects survive.
  wrap('CONFIG.ChatMessage.documentClass.createDocuments',async function(wrapped,data,options){const created=await wrapped(data.map(d=>observer.decorate(d)),options);observer.record(created);return created});
  // Public sheet controllers return the same handler map their listener awaits.
  // Find each most-derived registered class; inherited implementations are
  // wrapped once per class and only modify its actual use-action handler.
  const seen=new Set();
  for(const [key,definition]of Object.entries(globalThis.CONFIG.Actor.sheetClasses.character??{})){
   if(!definition.cls?.prototype?.activateClickListener||seen.has(definition.cls))continue;seen.add(definition.cls);
   registerNativeSheetHandlers(libWrapper,`CONFIG.Actor.sheetClasses.character[${JSON.stringify(key)}].cls.prototype.activateClickListener`,(sheet,handlers)=>wrapSheetHandlers(sheet,handlers,observe,eligible));
  }
  // Toolbelt 3.56.2 freezes its API (non-configurable descriptor). Its owned DOM
  // entrance calls the same captured helper; never try to replace that API.
  const toolbeltNative=game.toolbelt?.api?.actionable?.useAction;
  const useToolbelt=toolbeltNative?createToolbeltEntrance({native:toolbeltNative,eligible,observe}):null;
  if(useToolbelt&&game.modules.get('pf2e-hud')?.active&&game.modules.get('pf2e-toolbelt')?.active){
   const patchHUD=(app,kind)=>{
    // HUD 2.55.2 preserves these class names. Both collections also contain
    // strikes, stances, spells and other controls with different use contracts.
    const className=kind==='sidebar'?'ActionsSidebarAction':'ActionShortcut';
    for(const controller of values(kind==='sidebar'?app.sidebarItems:app.shortcuts)){
     if(!controller?.item||Object.getPrototypeOf(controller)?.constructor?.name!==className||kind==='persistent'&&controller.type!=='action')continue;
     patchHudController(controller,{kind,eligible,useToolbelt}).catch(onError);
    }
   };
   Hooks.on('renderActionsSidebarPF2eHUD',app=>patchHUD(app,'sidebar'));
   Hooks.on('renderPersistentShortcutsPF2eHUD',app=>patchHUD(app,'persistent'));
  }
  const roots=new WeakSet();
  const renderSheet=(app,html)=>{
   const root=html?.[0]??html;if(!root?.addEventListener||!app.actor?.isOwner||app.isEditable===false)return;
   ensureNativeUseControls(root,app.actor,item=>!!metapowerKind(item)||!!powerProfile(item)||supportsOriginalUse(item));
   root.querySelector('.metapower-clear-armed')?.remove();
   const armed=app.actor.flags?.[MODULE_ID]?.metapower?.armed;
   if(armed?.nonce&&!app.actor.flags?.[MODULE_ID]?.metapower?.pending){
    const activationNonce=armed.nonce,button=root.ownerDocument.createElement('button');button.type='button';button.className='metapower-clear-armed';
    button.textContent=`已采取其他动作：清除待用${armed.kind==='widen'?'增广元素':'虹吸元素'}`;
    button.addEventListener('click',async event=>{event.preventDefault();event.stopPropagation();button.disabled=true;try{await clearArmed(app.actor,{activationNonce})}catch(error){onError(error)}finally{button.disabled=false}});
    (root.querySelector('.tab.actions, [data-tab="actions"].tab')??root).append(button);
   }
   root.querySelector('.metapower-reconcile')?.remove();
   const state=app.actor.flags?.[MODULE_ID]?.metapower,pending=structuredClone(state?.pending);
   root.querySelector('.metapower-delivery-recovery')?.remove();
   const undelivered=Object.values(state?.receipts??{}).find(r=>r.delivery&&r.delivery.status!=='done'),undeliveredNonce=structuredClone(undelivered?.nonce);
   if(undelivered&&game.user.id===game.users.activeGM?.id){
    const button=root.ownerDocument.createElement('button');button.type='button';button.className='metapower-delivery-recovery';button.textContent='恢复已提交动作的后续结算';button.addEventListener('click',async event=>{event.preventDefault();event.stopPropagation();try{
     const result=await selectChoice({title:'恢复原始动作后续结算',prompt:'重试会沿用已有记录，不会重复结算。若卡已删除或只能手动结算，请 GM 先手动完成频次、蓄电、延迟触发等全部后续，再选「GM已手动完成全部后续」；不会退还消耗或补发效果。',choices:[{value:'retry',label:'重试原始后续'},{value:'manual',label:'GM已手动完成全部后续'}]});
     if(result==='retry')await request('deliver',{actorUuid:app.actor.uuid,nonce:undeliveredNonce});
     if(result==='manual')await request('ack-delivery',{actorUuid:app.actor.uuid,nonce:undeliveredNonce,confirmation:'gm-manual-effects-settled'});
    }catch(error){onError(error)}});(root.querySelector('.tab.actions, [data-tab="actions"].tab')??root).append(button);
   }
   if(pending&&game.user.id===game.users.activeGM?.id){
    const button=root.ownerDocument.createElement('button');button.type='button';button.className='metapower-reconcile';button.textContent='处理未完成的威能动作';
    button.addEventListener('click',async event=>{event.preventDefault();event.stopPropagation();try{
     const yes=await globalThis.foundry.applications.api.DialogV2.confirm({window:{title:'处理未完成的威能动作'},content:'<p>只在使用者的客户端已停止或断线后使用。先看卡上的结果、频次和蓄电；这会把本次动作记为结果不确定并解除锁定，不退还消耗、不重试、不补发伤害或效果。需要的规则结算请 GM 手动完成。</p>'});
     if(yes)await request('reconcile',{actorUuid:app.actor.uuid,nonce:pending,confirmation:'archive-uncertain'});
    }catch(error){onError(error)}});
    (root.querySelector('.tab.actions, [data-tab="actions"].tab')??root).append(button);
   }
   if(roots.has(root)||!eligible(app.actor))return;roots.add(root);
   root.addEventListener('click',event=>{
    const button=event.target?.closest?.('button.use-action:not([data-action])'),item=app.actor.items.get(button?.closest?.('[data-item-id]')?.dataset.itemId);
    if(!item||!useToolbelt||button.disabled)return;
    event.preventDefault();event.stopImmediatePropagation();Promise.resolve(useToolbelt(event,item)).catch(onError);
   },true);
  };
  for(const hook of ['renderActorSheetPF2e','renderCharacterSheetPF2e','renderActorSheetV2'])Hooks.on(hook,renderSheet);
  installActionEntrances({game,eligible,observe,continuation:(actor,proof)=>{
   const card=game.messages.get(proof.cardId),state=card?.flags?.[MODULE_ID]?.medic;
   return proof.actorUuid===actor.uuid&&state?.actorUuid===actor.uuid&&state.nonce===proof.nonce&&state.status==='treatment'&&card.flags?.pf2e?.origin?.uuid===state.itemUuid;
  }});
  installLegacyActionBoundary({game,blocked:actor=>eligible(actor)&&actor.flags?.[MODULE_ID]?.metapower,
   decide:()=>selectChoice({title:'待用威能',prompt:'执行旧式动作宏前，选择如何处理待用威能。',choices:[{value:'clear',label:'清除待用威能并执行宏'},{value:'cancel',label:'取消宏，保留待用威能'}]}),clear:clearArmed});
  const rolls=globalThis.CONFIG?.Dice?.rolls??[];
  const index=rolls.findIndex(cls=>cls?.name==='DamageRoll'&&typeof cls.prototype?.toMessage==='function');
  let canPublish=false,canScale=false;
  async function publishDamage(wrapped,data={},options={}){
   const nativeMessage=async(data,options)=>{
   const option=data.flags?.pf2e?.context?.options?.find(o=>o.startsWith(prefix));if(!option)return wrapped(data,options);
   const [cardId,nonce]=option.slice(prefix.length).split(':'),card=game.messages.get(cardId),proof={cardId,nonce,actorUuid:card?.flags?.[MODULE_ID]?.metapowerUse?.actorUuid};
   const snapshot=await validateDamageProof(proof);
   if(data.flags?.pf2e?.origin?.uuid!==snapshot.itemUuid)throw Error('原生伤害来源与绑定威能不一致。');
   if(!canScale)return wrapped(data,options);
   if(data.flags?.pf2e?.context?.options?.includes(`${MODULE_ID}:electric-shot-failure-half`)){
    if(snapshot.powerId!=='electric-shot')throw new UserFacingError('基础半伤的失败分支仅适用于电能射击。');
    const targets=values(game.user.targets),selected=targets[0]?.document??targets[0];
    const source=await fromUuid(proof.actorUuid),originalTargets=targetSnapshot(source,proof.nonce),targetTokenUuid=originalTargets?.[0];
    if(originalTargets?.length!==1||targets.length>1||selected&&selected.uuid!==targetTokenUuid)throw new UserFacingError('电能射击对已带电目标的失败分支须选择原始目标。');
    const target=(selected??await fromUuid(targetTokenUuid))?.actor;
    if(!target||!values(target.items).some(i=>activeElectricityEffect(i)&&['Compendium.battlezoo-eldamon-pf2e.conditions.1fZbuJEbVmE3J4XL','Compendium.battlezoo-eldamon-pf2e.conditions.Item.1fZbuJEbVmE3J4XL'].includes(sourceUuid(i))))throw new UserFacingError('电能射击的基础半伤失败分支需要选定一个已带电的目标。');
    const prior=this.options?.[MODULE_ID]?.metapowerShotFailure;
    if(prior&&(prior.nonce!==proof.nonce||prior.targetTokenUuid!==targetTokenUuid))throw Error('电能射击失败伤害骰已绑定其他来源或目标。');
    if(!prior)applyNativeOutcomeInPlace(this,.5);this.options[MODULE_ID]={...this.options[MODULE_ID],metapowerShotFailure:{...proof,targetActorUuid:target.uuid,targetTokenUuid}};
   }
   if(snapshot.siphon?.applies){
    try{convertSiphonRoll(this,{rejectMixedPartitions:true});this.options[MODULE_ID]={...this.options[MODULE_ID],metapowerDamage:proof};}
    catch(error){
     if(!(error instanceof SiphonMaterialChoice))throw error;
     this.options[MODULE_ID]={...this.options[MODULE_ID],manualSiphonDamage:proof};
    }
   }
   return wrapped(data,options);
   };
   return interceptDamageMessage(this,data,options,nativeMessage);
  }
  if(index>=0){
   try{
    wrap(`CONFIG.Dice.rolls.${index}.prototype.toMessage`,publishDamage);
    canPublish=true;canScale=typeof rolls[index].prototype.alter==='function';
   }catch(error){onError(error);}
  }
  Hooks.on('renderChatMessageHTML',(message,html)=>{
   if(message.isContentVisible===false)return;
   const half=message.rolls?.[0]?.options?.[MODULE_ID]?.metapowerShotFailure,root=html?.[0]??html;
   if(message.rolls?.[0]?.options?.[MODULE_ID]?.manualSiphonDamage&&root?.querySelector&&!root.querySelector('[data-siphon-material]')){
    const note=root.ownerDocument.createElement('p');note.dataset.siphonMaterial='';note.textContent='虹吸混合材质：本卡保留原骰。请由 GM 排除持续伤害，再按各目标倍率、材质及无类型实伤手工应用。';(root.querySelector('.message-content')??root).append(note);
   }
   if(half&&root?.querySelector&&!root.querySelector('[data-eldamon-shot-half]')){
    const parts=half.targetTokenUuid?.split('.'),token=game.scenes?.get(parts?.[1])?.tokens?.get(parts?.[3]);
    const note=root.ownerDocument.createElement('p');note.dataset.eldamonShotHalf='';note.textContent=`${publicTargetName(token,{game})}：已计失败半伤，按全额应用。`;(root.querySelector('.message-content')??root).append(note);
   }
   const proof=message.flags?.[MODULE_ID]?.metapowerUse;if(!proof)return;
   const actor=message.speakerActor??message.actor??game.actors.get(message.speaker.actor),receipt=actor?.flags?.[MODULE_ID]?.metapower?.receipts?.[proof.nonce];
   if(receipt?.messageUuid!==message.uuid||receipt.status!=='committed')return;
   renderMetapowerCard(message,html,{receipt,canScale,canPublish,onClear:r=>request('clear',{actorUuid:r.actorUuid,activationNonce:r.nonce}),onRetryDelivery:r=>request('deliver',{actorUuid:r.actorUuid,nonce:r.nonce}),onError});
  });
  const expire=()=>{if(game.user?.id===game.users.activeGM?.id)for(const actor of activeActors.values())if(actor.flags?.[MODULE_ID]?.metapower?.armed)ledger.expire({actorUuid:actor.uuid},game.user).catch(onError)};
  Hooks.on('updateCombat',expire);Hooks.on('deleteCombat',expire);
 }
 function wrapStrike(strike,actor){
  if(!eligible(actor))return strike;
  for(const variant of strike?.variants??[]){const native=variant.roll;if(typeof native!=='function'||native.metapowerWrapped)continue;const wrapped=function(...args){return observe({actor,entry:'native-check'},()=>native.apply(this,args))};wrapped.metapowerWrapped=true;variant.roll=wrapped;}
  if(strike?.variants?.[0])strike.roll=strike.attack=strike.variants[0].roll;
  return strike;
 }
 async function clearArmed(actor,{activationNonce}={}){
  if(!actor?.testUserPermission?.(game.user,'OWNER'))throw new UserFacingError('需要拥有此角色的权限。');
  const state=actor.flags?.[MODULE_ID]?.metapower;
  if(state?.pending)throw new UserFacingError('另一项动作正在处理；请先完成它，再清除待用威能。');
  const original=activationNonce??state?.armed?.nonce;if(!original)return null;
  return request('clear',{actorUuid:actor.uuid,activationNonce:original});
 }
 return {register,beforeDamage,wrapStrike,observe,interceptCheck,validateDamageProof,deliverCommitted,clearArmed,diagnostic:{unsupported:['legacy callback-only actions','direct frozen Toolbelt API macro calls','custom macros','automated reaction providers without actual-use entrance'],highVoltage:'delegated-native-voltage-executor'}};
}
