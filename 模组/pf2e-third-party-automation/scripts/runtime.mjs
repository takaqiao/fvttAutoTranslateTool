import {MODULE_ID,SOURCES,readAttunement,findFeature,focusRecovery,levelDC,restRecovery,buildLegendEffect,buildCycleEffect} from './rules.mjs';
import {isDailyLegendItem,prepareAttunementEffect,preparedEffects,clearUnregisteredPreparations} from './dailies-integration.mjs';
import {buildRepairPlan,applyReviewedRepairs,undoReviewedRepairs,repairReviewHTML} from './repairs.mjs';
import {showChatMessage} from './card-markup.mjs';
import {UserFacingError} from './errors.mjs';
import {reportError} from './usage-events.mjs';

export function requireOwner(actor,user){
 if(actor?.type!=='character'||!user||!actor.testUserPermission(user,'OWNER'))throw new UserFacingError('没有此角色的所有者权限。');
}
export class SerialActions{
 #pending=new Map();
 run(key,fn){const next=(this.#pending.get(key)??Promise.resolve()).catch(()=>{}).then(fn);this.#pending.set(key,next);next.finally(()=>{if(this.#pending.get(key)===next)this.#pending.delete(key)}).catch(()=>{});return next}
}
/**
 * PF2e's effect tracker deletes an expired effect itself on encounter turn changes
 * and on world-time changes outside an encounter, but not when an encounter is
 * deleted. The setting is read from PF2e's prepared copy: the registered key is
 * `automation.removeExpiredEffects`, and reading `automation.removeEffects` through
 * game.settings throws.
 */
export function nativeRemovesExpired(effect,game=globalThis.game){
 return !!game?.pf2e?.settings?.automation?.removeEffects&&effect?.isExpired===true;
}
const effectDeletions=new SerialActions();
const alreadyDeleted=error=>/does not exist/.test(error?.message??'');
/**
 * Delete effects TPA still owns, one request per Actor at a time. Callers leave
 * effects PF2e removes itself to the system: Foundry shows its error notification
 * before rejecting a failed delete, so the single retry only covers an unexpected
 * overlap. Failures are written to the console only.
 */
export function safeDeleteEffects(actor,ids){
 return effectDeletions.run(actor.uuid,async()=>{
  for(let retried=false;;retried=true){
   const present=[...new Set(ids)].filter(id=>actor.items.has(id));
   if(!present.length)return [];
   try{return await actor.deleteEmbeddedDocuments('Item',present)}
   catch(error){
    if(retried||!alreadyDeleted(error)){console.error(MODULE_ID,error);return []}
    console.warn(MODULE_ID,'要删除的效果已被移除，剔除后重试一次。',error);
   }
  }
 });
}
export function resolveProviderAction(providers,item,message){
 for(const provider of providers){const action=provider.resolveAction?.(item,message);if(action)return action;}
}
export {isDailyLegendItem as isLegendEligible};
const queue=new SerialActions();
const itemsOf=a=>Array.from(a.items?.values?.()??a.items??[]);
const effectsOf=actor=>actor.itemTypes?.effect??itemsOf(actor);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const feature=(actor,key)=>{const f=findFeature(actor,key);if(!f)throw new UserFacingError('角色没有对应的第三方专长。');return f};
const kinds=new Set(['legend','attunement','cycle']);
const damageLabels={air:'气',cold:'寒冷',earth:'土',electricity:'电击',fire:'火焰',metal:'金',poison:'毒素',sonic:'音波',vitality:'命能',void:'虚能',water:'水',wood:'木',slashing:'挥砍',bludgeoning:'钝击',piercing:'穿刺'};
const day=86400;
function verifyPartialRest(actor){
 const now=game.time.worldTime,{restAt,lastNightAt}=actor.flags?.[MODULE_ID]??{};
 if(Number.isFinite(restAt)&&now-restAt<day)throw new UserFacingError('记录显示24小时内已经获得休息效果。时间记录有误时由GM重置。');
 if(Number.isFinite(lastNightAt)&&now-lastNightAt>day)throw new UserFacingError('已超过1日未整夜休息，昼夜规律师本次自动失败。');
}
function restState(actor){
 const hp=actor.system.attributes.hp,drained=actor.getCondition?.('drained');
 return {hp:actor._source?.system?.attributes?.hp?.value??hp.value,max:hp.max,effectiveMax:Math.max(0,hp.max-(hp.unrecoverable??0)),drained:drained?.value??0,drainedId:drained?.id??null,fatigued:actor.hasCondition('fatigued')};
}
const nightStarts=new WeakMap();
export async function trackCircadianNight(wrapped,options,...args){
 const snapshots=[];
 for(const actor of new Set([options?.actors].flat())){
  const partial=actor?.flags?.[MODULE_ID]?.partialRest;
  if(!partial||partial.night||game.time.worldTime-partial.at>=day)continue;
  const hp=actor.hitPoints,base=restRecovery({level:actor.level,constitution:actor.system.abilities.con.mod,degree:3});
  const snapshot={messageId:partial.messageId,before:restState(actor),recovery:base*(hp?.recoveryMultiplier??1)+(hp?.recoveryAddend??0)};
  // Overlapping native rest dialogs cannot attribute the observed HP delta to one call.
  if(nightStarts.has(actor)){nightStarts.get(actor).ambiguous=true;snapshot.ambiguous=true;}
  snapshots.push([actor,snapshot]);nightStarts.set(actor,snapshot);
 }
 try{return await wrapped(options,...args);}
 finally{for(const [actor,snapshot] of snapshots)if(nightStarts.get(actor)===snapshot)nightStarts.delete(actor);}
}

async function returnDrainedLevel(actor,before,after){
 const expectedHP=Math.max(0,after.hp-Math.max(1,actor.level));
 let observed,timer;
 const changed=new Promise(resolve=>{observed=resolve;});
 // A newly created Drained item starts an actor HP update from onCreate without awaiting it.
 const hooks=globalThis.Hooks;
 const listener=hooks?.on('updateActor',(updated,changes)=>{
  const value=changes.system?.attributes?.hp?.value??changes['system.attributes.hp.value'];
  if(updated===actor&&value===expectedHP)observed();
 });
 try{
  const condition=await actor.increaseCondition('drained',{max:before.drained});
  const hasNativeLoss=condition?.system?.rules?.some(r=>r.key==='LoseHitPoints'&&!r.ignored)===true;
  if(hooks&&hasNativeLoss&&after.drained===0&&expectedHP!==after.hp&&restState(actor).hp===after.hp){
   await Promise.race([changed,new Promise(resolve=>{timer=setTimeout(resolve,5000);})]);
  }
  const live=restState(actor);
  return {live,hpMatches:live.hp===(hasNativeLoss?expectedHP:after.hp)};
 }finally{
  if(listener!=null)hooks.off('updateActor',listener);
  clearTimeout(timer);
 }
}

async function settleOvernightHP(actor,key,summary,overlap,status,updates={}){
 const before=restState(actor),target=summary.targetHP;
 if(target>before.effectiveMax){
  await actor.update({...updates,[key]:{...summary,hpStatus:'review',observedHP:before.hp,effectiveMax:before.effectiveMax}});return;
 }
 if(target!==before.hp){
  await actor.update({...updates,[key]:{...summary,hpStatus:'pending'},'system.attributes.hp.value':target});
  updates={};
 }
 const actual=restState(actor),landed=actual.hp===target&&actual.effectiveMax===before.effectiveMax&&actual.drained===before.drained&&actual.drainedId===before.drainedId;
 await actor.update({...updates,[key]:{...summary,status:landed?status:'review',hpStatus:landed?'accounted':'review',
  hpCorrected:landed?overlap:0,observedHP:actual.hp,effectiveMax:actual.effectiveMax}});
}

async function recordFullRest(actor,night){
 const now=game.time.worldTime,flags=actor.flags?.[MODULE_ID]??{},partial=flags.partialRest;
 const update={[`flags.${MODULE_ID}.restAt`]:now,[`flags.${MODULE_ID}.lastNightAt`]:now};
 if(!partial||partial.night||now-partial.at>=day){await actor.update(update);return;}
 const key=`flags.${MODULE_ID}.partialRest.night`,before=night?.before,after=night?.after;
 const summary={at:now,status:'review',hpStatus:'review',hpCorrected:0,drainedRestored:0};
 const matched=night?.messageId===partial.messageId&&!night?.ambiguous&&before&&after;
 if(matched)Object.assign(summary,{before,after});
 if(partial.status!=='applied'||!matched){
  await actor.update({...update,[key]:summary});return;
 }
 const live=restState(actor),normal=Math.min(Math.max(0,before.max-before.hp),night.recovery);
 const remaining=Math.min(Math.max(0,before.max-before.hp),Math.max(0,night.recovery-partial.healed));
 const hpVerified=Number.isFinite(normal)&&normal>=0&&after.hp-before.hp===normal&&live.hp===after.hp;
 const overlap=normal-remaining;
 const drainedOverlap=partial.drainedReduced>0&&before.drained>after.drained;
 const restoreDrained=drainedOverlap&&before.drainedId===partial.drainedId&&after.drained===before.drained-1&&live.drained===after.drained&&live.drainedId===after.drainedId;
 const status=partial.fatigueRemoved&&before.fatigued||drainedOverlap&&!restoreDrained?'review':'accounted';
 if(!hpVerified){await actor.update({...update,[key]:summary});return;}
 summary.targetHP=after.hp-overlap;
 if(!restoreDrained){
  await settleOvernightHP(actor,key,summary,overlap,status,update);return;
 }
 // The first write reserves both steps. A later duplicate overnight hook only records the night.
 Object.assign(summary,{hpStatus:'pending',drainedStatus:'applying'});
 await actor.update({...update,[key]:summary});
 const current=restState(actor);
 if(current.drained!==after.drained||current.drainedId!==after.drainedId||current.hp!==after.hp){
  await actor.update({[key]:{...summary,hpStatus:'review',drainedStatus:'not-applied'}});return;
 }
 let result;
 try{result=await returnDrainedLevel(actor,before,after);}
 catch(error){
  const observed=restState(actor),restored=observed.drained===before.drained;
  await actor.update({[key]:{...summary,hpStatus:'review',drainedStatus:restored?'applied':'uncertain',drainedRestored:Number(restored),observed}});
  throw error;
 }
 const observed=result.live,restored=observed.drained===before.drained;
 Object.assign(summary,{drainedRestored:Number(restored),drainedStatus:restored?'applied':'uncertain',observed});
 if(!restored||!result.hpMatches){
  await actor.update({[key]:{...summary,hpStatus:'review'}});return;
 }
 summary.nativeDrainedHPLoss=after.hp-observed.hp;
 await actor.update({[key]:summary});
 const confirmed=restState(actor);
 if(confirmed.hp!==observed.hp||confirmed.drained!==observed.drained||confirmed.drainedId!==observed.drainedId){
  await actor.update({[key]:{...summary,hpStatus:'review'}});return;
 }
 await settleOvernightHP(actor,key,summary,overlap,status);
}

async function replaceEffect(actor,kind,data){
 const existing=data?preparedEffects(actor,kind):itemsOf(actor).filter(i=>i.type==='effect'&&i.flags?.[MODULE_ID]?.kind===kind);
 if(!data){if(existing.length)await actor.deleteEmbeddedDocuments('Item',existing.map(i=>i.id));return}
 if(existing.length){await existing[0].update(data);if(existing.length>1)await actor.deleteEmbeddedDocuments('Item',existing.slice(1).map(i=>i.id))}
 else await actor.createEmbeddedDocuments('Item',[data]);
}

export async function executeActorAction(actor,action,payload={},user=game.user,context={}){
 requireOwner(actor,user);
 return queue.run(actor.uuid,async()=>{
  requireOwner(actor,user);
  if(action==='breath'){
   const f=feature(actor,'breath'),focus=actor.system.resources.focus;
   const oldUses=f.system.frequency?.value??f.system.frequency?.max;
   const receipt=context.frequencyReceipt;
   if(receipt&&(receipt.itemUuid!==f.uuid||receipt.userId!==user.id||receipt.before-receipt.after!==1))throw Error('使用次数回执与本角色、本次使用不符。');
   const refund=()=>f.update({'system.frequency.value':Math.min(f.system.frequency.max,(f.system.frequency.value??0)+1)});
   if(receipt&&focus.value>=focus.max){await refund();return '聚能点已满；已返还使用按钮扣除的本次次数。'}
   const result=focusRecovery({value:focus.value,max:focus.max,uses:receipt?1:oldUses});
   if(!receipt)await f.update({'system.frequency.value':result.uses});
   try{await actor.update({'system.resources.focus.value':result.value})}
   catch(e){if(receipt)await refund();else await f.update({'system.frequency.value':oldUses});throw e}
   return '已恢复1点聚能点，并消耗鼓舞之息的每日次数。';
  }
  if(action==='legend'){
   feature(actor,'legend');const ids=[...new Set(payload.itemIds??[])];
   if(ids.length>2)throw new UserFacingError('最多选择两件物品。');
   for(const id of ids)if(!isDailyLegendItem(actor.items.get(id)))throw new UserFacingError('请选择持有、非消耗品且具有可调整固定启动DC的魔法物品。');
   await replaceEffect(actor,'legend',ids.length?buildLegendEffect(ids):null);
   return ids.length?'魔法物品传奇已生效；完整休息后清除并重新准备。':'已清除魔法物品传奇选择。';
  }
  if(action==='attunement'){
   feature(actor,'attunement');
   const effect=await prepareAttunementEffect(actor,payload.trait);feature(actor,'attunement');
   await replaceEffect(actor,'attunement',effect);
   return `已记录能量调谐，本次覆盖${effect.flags[MODULE_ID].spellIds.length}道剑气波。之后取得的剑气波需重新准备。`;
  }
  if(action==='cycle'){
   feature(actor,'cycle');feature(actor,'attunement');
   const {trait,damageType}=readAttunement(actor)??{};
   if(!damageType)throw new UserFacingError('请先选择每日能量调谐。');
   const allowed=['void','vitality'].includes(trait)?['void','vitality']:[damageType];
   if(!allowed.includes(payload.damageType))throw new UserFacingError('伤害类型与已调谐特征不符。');
   if(payload.triggerConfirmed!==true)throw new UserFacingError('请确认触发伤害具有已调谐特征，并消耗反应。');
   const combatant=game.combat?.combatants.find(c=>c.actor?.uuid===actor.uuid);
   if(!game.combat?.started||combatant?.initiative==null)throw new UserFacingError('请在已掷先攻的遭遇中使用，以正确追踪下一回合结束。');
   const index=game.combat.turns.findIndex(c=>c.id===combatant.id);
   const timing=context.cycleTiming;
   if(timing&&timing.combatId!==game.combat.id)throw new UserFacingError('循环能量的原遭遇已经结束。');
   const rounds=timing?.rounds??(index>game.combat.turn?0:1);
   const effect=buildCycleEffect(payload.damageType,{worldTime:timing?.worldTime??game.time.worldTime,initiative:timing?.initiative??combatant.initiative});
   effect.system.duration.value=rounds;
   Object.assign(effect.flags[MODULE_ID],{combatId:game.combat.id,combatantId:combatant.id,endRound:timing?.endRound??game.combat.round+rounds});
   if(context.cycleReactionId)effect.flags[MODULE_ID].reactionId=context.cycleReactionId;
   await replaceEffect(actor,'cycle',effect);
   return '已自动登记循环能量的打击加伤，持续到下一次自己的回合结束。';
  }
  if(action==='rest'){
   feature(actor,'circadian');
   if(payload.eligible!==true)throw new UserFacingError('必须确认休息资格与所需时间。');
   const now=game.time.worldTime;
   verifyPartialRest(actor);
   const message=game.messages.get(payload.messageId),context=message?.flags?.pf2e?.context;
   const sourceToken=message?.speaker?.token?game.scenes?.get(message.speaker.scene)?.tokens?.get(message.speaker.token):null;
   if(message?.speaker?.actor!==actor.id||message.actor?.uuid!==actor.uuid||message.speaker.token&&sourceToken?.actor?.uuid!==actor.uuid||!context?.options?.includes('action:third-party-circadian')||context.dc?.value!==levelDC(actor.level)||context.type!=='skill-check')throw new UserFacingError('未找到该角色的有效昼夜规律师生存检定。');
   if(!context.domains?.includes('survival')||(!user.isGM&&message.author?.id!==user.id&&!message.author?.isGM))throw new UserFacingError('必须使用当前操作者或执行GM的生存检定。');
   if(message.flags?.[MODULE_ID]?.restApplied)throw new UserFacingError('此检定已经结算过，不能重复使用。');
   const degree=message.rolls[0]?.options.degreeOfSuccess;
   if(![0,1,2,3].includes(degree))throw Error('检定缺少成功等级。');
   if(degree<2)return '检定失败，没有获得休息效果。';
   const healing=restRecovery({level:actor.level,constitution:actor.system.abilities.con.mod,degree});
   // Reserve before multi-document effects; a failed operation remains visible for GM review.
   await message.update({[`flags.${MODULE_ID}.restApplied`]:actor.uuid});
   const before=restState(actor),partial={at:now,messageId:message.id,status:'applying',before,degree};
   const partialKey=`flags.${MODULE_ID}.partialRest`;
   await actor.update({[`flags.${MODULE_ID}.restAt`]:now,[`flags.${MODULE_ID}.restMessage`]:message.id,[partialKey]:partial});
   if(actor.hasCondition('fatigued'))await actor.decreaseCondition('fatigued',{forceRemove:true});
   if(actor.hasCondition('drained'))await actor.decreaseCondition('drained');
   const after=restState(actor),planned=Math.max(0,Math.min(after.effectiveMax-after.hp,healing));
   const drainedReduced=Math.max(0,before.drained-after.drained),fatigueRemoved=before.fatigued&&!after.fatigued;
   const applying={...partial,drainedReduced,drainedId:before.drainedId,fatigueRemoved,targetHP:after.hp+planned};
   if(planned>0)await actor.update({'system.attributes.hp.value':applying.targetHP,[partialKey]:applying});
   const actual=restState(actor),healed=actual.hp-after.hp;
   if(healed!==planned||actual.effectiveMax!==after.effectiveMax||actual.drained!==after.drained||actual.drainedId!==after.drainedId){
    await actor.update({[partialKey]:{...applying,status:'review',observedHP:actual.hp,effectiveMax:actual.effectiveMax}});
    return '休息期间生命值或流失另有变化，本次实际恢复量待 GM 确认。';
   }
   await actor.update({[partialKey]:{...applying,status:'applied',healed,observedHP:actual.hp}});
   return `部分休息恢复${healed}点生命值，流失减${drainedReduced}${fatigueRemoved?'，已移除疲乏':''}。整夜休息后可在维护面板查看。`;
  }
  if(action==='repair'||action==='undo-repairs'){
   if(!user.isGM)throw new UserFacingError('只有GM可以执行角色卡维护。');
   return action==='repair'?applyReviewedRepairs(actor,{fromUuid:globalThis.fromUuid,automatic:context.automatic===true,review:payload.review}):undoReviewedRepairs(actor);
  }
  if(action==='enable-maintenance'){
   if(!user.isGM)throw new UserFacingError('只有GM可以恢复队伍维护。');
   await actor.update({[`flags.${MODULE_ID}.autoRepairDisabled`]:false});return '此角色将在下次队伍维护时重新接受检查。';
  }
  if(action==='review-cycle'){
   if(!user.isGM)throw new UserFacingError('只有 GM 可以确认循环能量结算。');
   const flag=actor.flags?.[MODULE_ID]?.cyclePending;
   if(!flag?.reactionId||flag.reactionId!==payload.reactionId||!['claimed','settling','error'].includes(flag.status))throw new UserFacingError('此反应的结算状态已改变，请重新打开面板。');
   if(![payload.incoming,payload.strike].every(value=>['applied','not-applied'].includes(value)))throw new UserFacingError('请分别选择来袭抗力和打击加伤的结果。');
   await actor.update({[`flags.${MODULE_ID}.cyclePending`]:{...flag,status:'reviewed',incoming:payload.incoming,strike:payload.strike,reviewedBy:user.id}});
   return '已记录 GM 确认的结果。';
  }
  if(action==='clear'){
   for(const kind of kinds)await replaceEffect(actor,kind,null);return '已清除本模组创建的准备与反应效果。';
  }
  if(action==='reset-rest'){
   if(!user.isGM)throw new UserFacingError('只有GM可以重置休息记录。');
   await actor.update({[`flags.${MODULE_ID}.-=restAt`]:null,[`flags.${MODULE_ID}.-=restMessage`]:null,[`flags.${MODULE_ID}.-=partialRest`]:null,[`flags.${MODULE_ID}.-=lastNightAt`]:null});return '休息记录已重置。';
  }
  if(action==='full-rest'){
   // Dailies owns temporary and legacy daily effect cleanup. Do not race its rest hook.
   if(findFeature(actor,'circadian')||actor.flags?.[MODULE_ID]?.partialRest)await recordFullRest(actor,payload.night);
   await clearUnregisteredPreparations(game,actor);
   return '第三方每日选择与休息记录已更新。';
  }
  throw Error('未知操作。');
 });
}

/** Invoked by the authenticated, idempotent native/chat usage adapter on the active GM. */
export function createUsageExecutor({cycleUse,runNative,choose}={}){
 const usageQueue=new SerialActions();
 return context=>usageQueue.run(context.actor?.uuid,async()=>{
  const {actor,item,message,user,action,frequencyReceipt}=context;
  requireOwner(actor,user);
  if(action==='breath')return executeActorAction(actor,'breath',{},user,{frequencyReceipt});
  if(action==='cycle'){
   if(!cycleUse)throw Error('循环能量的伤害入口尚未就绪。');
   return cycleUse(actor,message,user);
  }
  if(action==='rest'){
   feature(actor,'circadian');
   verifyPartialRest(actor);
   const minutes=(actor.skills.survival.rank??actor.system?.skills?.survival?.rank??0)>=3?10:60;
   const night=actor.flags?.[MODULE_ID]?.lastNightAt,unknown=!Number.isFinite(night);
   const answer=await choose?.({actor,user,title:'昼夜规律师',prompt:`已休息${minutes}分钟？${unknown?'没有整夜休息记录，请同时确认过去1日内已整夜休息，且24小时内未曾获得休息效果。':''}`,choices:[{value:'rested',label:'确认休息资格并检定'},{value:'cancel',label:'取消'}]});
   if(answer!=='rested')return {status:'cancelled',result:'未确认休息资格，生存检定未完成。'};
   requireOwner(actor,user);feature(actor,'circadian');verifyPartialRest(actor);
   let result='生存检定未完成。';
   if(runNative){
    const native=await runNative(context,{type:'check',statistic:'survival',itemUuid:item.uuid,tokenUuid:message.speaker?.scene&&message.speaker?.token?`Scene.${message.speaker.scene}.Token.${message.speaker.token}`:undefined,dc:{value:levelDC(actor.level)},action:'third-party-circadian',options:['action:third-party-circadian']});
    if(native.status==='rolled')result=await executeActorAction(actor,'rest',{eligible:true,messageId:native.check.id},user);
   }else await actor.skills.survival.roll({
    dc:{value:levelDC(actor.level)},skipDialog:false,event:null,
    extraRollOptions:['action:third-party-circadian'],
    callback:async(_roll,_outcome,rollMessage)=>{result=await executeActorAction(actor,'rest',{eligible:true,messageId:rollMessage.id},user);},
   });
   return result;
  }
  throw Error('没有此技能的自动执行入口。');
 });
}

function maintenanceHelp(game,api,hasCycle){
 const capabilities=api?.capabilities;
 if(!game.user.isGM||!capabilities)return '';
 const local=capabilities.mode==='local';
 const notes=local?[...capabilities.manual]:[];
 if(!local){
  if(hasCycle){
   if(!capabilities.cycle)notes.push('循环能量读不到伤害骰。调谐特征、抗力和实际受到的伤害请在伤害卡上手动结算。');
   else if(game.pf2e?.settings?.iwr===false)notes.push('PF2e 已关闭自动应用免疫、弱点与抗力（IWR）。使用循环能量时，请在伤害卡上手动结算本次抗力。');
   else notes.push('循环能量须先掷先攻。实际伤害以本角色为目标且符合调谐特征时，先在伤害卡上使用反应，再应用伤害。启用 PF2e 免疫、弱点与抗力（IWR）后，等级抗力随这次伤害结算。');
  }
  notes.push(capabilities.dailies?'持有相应专长的角色可在 Dailies 的「每日准备」选择魔法物品传奇或能量调谐。':'每日准备接口不可用时，GM 可用本页的对应专长按钮选择魔法物品传奇或能量调谐。奥术演化请在角色卡手动准备。');
 }
 if(typeof api.exploration?.open==='function'){
  notes.push('GM 在遭遇外从角色卡顶部的「快速休息」打开。勾选成员后按当前 HP 与聚能恢复至可恢复上限，世界时间按实际用时推进一次。');
 }
 notes.push(local?'在「配置设置」的「第三方世界设置维护」查看已有备份，主 GM 可恢复旧值。':'在「配置设置」的「第三方世界设置维护」查看本世界的规则改动和备份，由主 GM 采纳或恢复。');
 return `<details><summary>当前可用接口与手动结算</summary><ul>${notes.map(note=>`<li>${esc(note)}</li>`).join('')}</ul></details>`;
}

export function createPanel(request){
 return async function open(actor=canvas.tokens.controlled[0]?.actor??game.user.character){
  requireOwner(actor,game.user);
  const present=Object.keys(SOURCES).filter(k=>findFeature(actor,k));
  const plan=buildRepairPlan(actor.toObject());
  const magical=itemsOf(actor).filter(isDailyLegendItem);
  const att=readAttunement(actor),stored=actor.flags?.[MODULE_ID]??{};
  const partial=stored.partialRest,night=partial?.night,pending=stored.cyclePending;
  const [{runeTransferSummary},{widenRepairReview}]=await Promise.all([import('./rune-transfer.mjs'),import('./eldamon-data-repair.mjs')]);
  const widen=widenRepairReview(actor),api=game.modules?.get(MODULE_ID)?.api,keen=game.user.isGM?await api?.inspectKeenEye?.(actor):null;
  const phase={pending:'待处理',armed:'已准备',claimed:'已认领，待确认','not-applied':'未应用',applied:'已应用',applying:'正在应用',uncertain:'待 GM 确认',expired:'已到期'};
  const strikeFound=pending?.reactionId&&itemsOf(actor).some(i=>i.flags?.[MODULE_ID]?.kind==='cycle'&&i.flags[MODULE_ID].reactionId===pending.reactionId);
  const canReview=game.user.isGM&&pending?.reactionId&&['claimed','settling','error'].includes(pending.status);
  const damageCard=pending&&game.messages?.get(pending.messageId);
  const sourceReceipt=damageCard?.flags?.[MODULE_ID]?.cycleApplications?.findLast(r=>r.actorUuid===actor.uuid&&r.rollIndex===pending.rollIndex);

  const legendSelection=itemsOf(actor).find(i=>i.flags?.[MODULE_ID]?.kind==='legend')?.flags?.[MODULE_ID]?.itemIds??[];
  const section=(key,html)=>present.includes(key)?html:'';
  const checkbox=(name,label,checked=false)=>`<label style="display:block"><input type="checkbox" name="${name}" ${checked?'checked':''}> ${label}</label>`;
  const content=`<div style="display:grid;gap:12px;max-height:70vh;overflow:auto"><p>仅结算这张角色卡拥有的第三方能力。操作会由在线GM统一执行。</p>
   ${maintenanceHelp(game,api,present.includes('cycle'))}
   ${section('breath',`<fieldset><legend>鼓舞之息</legend><p>恢复1聚能点，消耗每日次数；满值不消耗。</p></fieldset>`)}
   ${section('legend',`<fieldset><legend>魔法物品传奇 · 每日准备</legend><p>选择最多两件物品。固定启动DC = 职业／法术DC较高值 − 2。纯文字或锁定DC请按此值手动结算。</p>${magical.map(i=>checkbox('legend-'+i.id,esc(i.name),legendSelection.includes(i.id))).join('')||'<p>没有符合条件的物品。</p>'}</fieldset>`)}
   ${section('attunement',`<fieldset><legend>能量调谐 · 每日准备</legend><select name="trait">${[['air','气（挥砍）'],['cold','寒冷'],['earth','土（钝击）'],['electricity','电击'],['fire','火焰'],['metal','金（挥砍）'],['poison','毒素'],['sonic','音波'],['vitality','命能'],['void','虚能'],['water','水（钝击）'],['wood','木（穿刺）']].map(([v,n])=>`<option value="${v}" ${att?.trait===v?'selected':''}>${n}</option>`).join('')}</select></fieldset>`)}
   ${section('cycle',`<fieldset><legend>循环能量 · 反应</legend><p>当前调谐：${esc(damageLabels[att?.trait]??'尚未选择')}。本次触发伤害抗力${actor.level}须在伤害结算时应用；此按钮登记后续打击加伤。</p>${checkbox('trigger','已确认伤害具有调谐特征，并使用反应')}<select name="cycleType">${(att&&['void','vitality'].includes(att.trait)?['void','vitality']:[att?.damageType??'']).map(t=>`<option value="${t}">${damageLabels[t]||'先进行调谐'}</option>`).join('')}</select></fieldset>`)}
   ${section('circadian',`<fieldset><legend>昼夜规律师 · 部分休息</legend><p>生存DC ${levelDC(actor.level)}；生存大师10分钟，否则1小时。成功恢复一半，大成功恢复全部正常休息生命值，并移除疲乏、流失减1。</p>${checkbox('eligible','已休息规定时间；距离上次整夜休息未超过1日，且24小时内未获得休息效果')}</fieldset>`)}
   ${partial?`<fieldset><legend>昼夜规律师休息记录</legend><p>部分休息恢复 ${esc(partial.healed??'待 GM 确认')} HP，流失减 ${esc(partial.drainedReduced??'待 GM 确认')}，${partial.fatigueRemoved?'已移除疲乏':'未记录移除疲乏'}。${partial.status==='review'?'待 GM 确认：部分休息预期 '+esc(partial.targetHP)+' HP 与实际 '+esc(partial.observedHP)+' HP。':''}</p>${night?`<p>整夜休息已完成，已扣回重复治疗 ${esc(night.hpCorrected)} HP，已返还重复降低的流失 ${esc(night.drainedRestored)} 级。${night.status==='review'?`两次恢复及状态待 GM 确认。${night.before&&night.after?'整夜休息 HP '+esc(night.before.hp)+' → '+esc(night.after.hp)+'。':''}${Number.isFinite(night.targetHP)?'预期结算后 '+esc(night.targetHP)+' HP。':''}${Number.isFinite(night.observedHP)?'实际回读 '+esc(night.observedHP)+' HP，可恢复上限 '+esc(night.effectiveMax)+'。':''}${night.drainedStatus==='applied'?'流失已确认。':''}${night.hpStatus==='pending'||night.hpStatus==='review'?'生命值待 GM 确认。':''}`:''}</p>`:''}</fieldset>`:''}
   ${pending?`<fieldset><legend>循环能量结算记录</legend><p>本次伤害抗力：${sourceReceipt?.applied===false?'伤害已撤销':phase[pending.incoming]??'旧记录，待 GM 确认'}；后续打击加伤：${strikeFound?'已应用，效果仍在':phase[pending.strike]??'旧记录，待 GM 确认'}。</p>${damageCard?'<button type="button" data-tpa-show-damage>查看伤害卡</button>':''}${canReview?`<p>若结算已中断，请对照伤害卡、角色生命值和打击效果选择下面的结果。提交只记录当前结果。</p>${['incoming','strike'].map((key,i)=>`<label>${i?'打击加伤':'来袭抗力'} <select name="${key}"><option value="">请选择</option><option value="applied">已应用</option><option value="not-applied">未应用</option></select></label>`).join(' ')}`:''}</fieldset>`:''}
   ${repairReviewHTML(actor,plan)}${runeTransferSummary(actor,game)}
   ${widen.map(w=>`<p>${esc(w.name)} · 当前动作类型 ${esc(w.actionType??'空')}，动作数 ${esc(w.actions??'空')}。请手动检查专长条目的自定义设置。</p>`).join('')}
   ${keen&&keen.action!=='none'?`<p>灵识 · ${keen.action==='remove'?'可移除旧生命感知修补。':'可补入缺失的生命感知。'}</p>`:''}
   </div>`;
  const run=async(action,payload)=>{try{const result=await request(actor.uuid,action,payload);ui.notifications.info(result);return result}catch(e){reportError(e);throw e}};
  const form=b=>b.form;
  const buttons=[];
  const add=(action,label,callback)=>buttons.push({action,label,callback});
  if(present.includes('breath'))add('breath','使用鼓舞之息',()=>run('breath',{}));
  if(present.includes('legend'))add('legend','准备物品传奇',(_e,b)=>run('legend',{itemIds:magical.filter(i=>form(b).elements['legend-'+i.id]?.checked).map(i=>i.id)}));
  if(present.includes('attunement'))add('attunement','准备能量调谐',(_e,b)=>run('attunement',{trait:form(b).elements.trait.value}));
  if(present.includes('cycle'))add('cycle','使用循环能量',(_e,b)=>run('cycle',{damageType:form(b).elements.cycleType.value,triggerConfirmed:form(b).elements.trigger.checked}));
  if(present.includes('circadian'))add('circadian','检定部分休息',async(_e,b)=>{
   if(!form(b).elements.eligible.checked)throw new UserFacingError('请先确认休息资格。');
   verifyPartialRest(actor);
   return actor.skills.survival.roll({dc:{value:levelDC(actor.level)},skipDialog:false,event:null,extraRollOptions:['action:third-party-circadian'],callback:async(_roll,_outcome,message)=>run('rest',{eligible:true,messageId:message.id})});
  });
  if(keen&&keen.action!=='none')add('keen-eye',keen.action==='remove'?'移除灵识旧修补':'修复灵识',()=>api.repairKeenEye(actor));
  if(canReview)add('review-cycle','记录循环能量结算结果',(_e,b)=>run('review-cycle',{reactionId:pending.reactionId,incoming:form(b).elements.incoming.value,strike:form(b).elements.strike.value}));
  if(plan.updates.length||plan.missingSpells.some(s=>s.spellcastingEntryId))add('repair','备份并修复所列缺口',()=>run('repair',{review:JSON.stringify(plan)}));
  if(stored.autoRepairDisabled&&game.user.isGM)add('enable-maintenance','恢复此角色的队伍维护',()=>run('enable-maintenance',{}));
  if(itemsOf(actor).some(i=>i.flags?.[MODULE_ID]?.repairBackup))add('undo','回滚数据修复',()=>run('undo-repairs',{}));
  if(itemsOf(actor).some(i=>kinds.has(i.flags?.[MODULE_ID]?.kind)))add('clear','清除本模组效果',()=>run('clear',{}));
  if(game.user.isGM&&Number.isFinite(actor.flags?.[MODULE_ID]?.restAt))add('reset','GM重置休息记录',()=>run('reset-rest',{}));
  add('close','关闭',()=>null);
  const render=(_event,dialog)=>dialog.element.querySelector('[data-tpa-show-damage]')?.addEventListener('click',()=>showChatMessage(pending.messageId));
  return foundry.applications.api.DialogV2.wait({window:{title:`第三方自动化 · ${actor.name}`,resizable:true},position:{width:640},content,buttons,render,rejectClose:false});
 };
}

export async function onFullRest(actor,request){
 if(actor.type!=='character')return;
 if(!findFeature(actor,'circadian')&&!actor.flags?.[MODULE_ID]?.partialRest&&!itemsOf(actor).some(i=>['legend','attunement'].includes(i.flags?.[MODULE_ID]?.kind)))return;
 const start=nightStarts.get(actor),night=start?{...start,after:restState(actor)}:undefined;
 return request(actor.uuid,'full-rest',night?{night}:{});
}

export async function expireCycles(combat,deleted=false){
 if(game.user!==game.users.activeGM)return;
 const actors=new Map([...game.actors,...combat.combatants.map(c=>c.actor).filter(Boolean)].map(a=>[a.uuid,a]));
 const shouldExpire=item=>{
  const flag=item.flags?.[MODULE_ID];
  if(flag?.kind!=='cycle'||flag.combatId!==combat.id)return false;
  if(deleted)return true;
  const index=combat.turns.findIndex(c=>c.id===flag.combatantId);
  return (index<0||combat.round>flag.endRound||(combat.round===flag.endRound&&combat.turn>index))&&!nativeRemovesExpired(item,game);
 };
 for(const actor of actors.values()){
  if(effectsOf(actor).some(shouldExpire))await queue.run(actor.uuid,async()=>{
   if(game.user!==game.users.activeGM)return;
   const ids=effectsOf(actor).filter(shouldExpire).map(i=>i.id);
   if(ids.length)await safeDeleteEffects(actor,ids);
  });
 }
}
