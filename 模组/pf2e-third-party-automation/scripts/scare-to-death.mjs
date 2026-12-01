import {MODULE_ID} from './rules.mjs';
import {SerialActions} from './runtime.mjs';
import {getSourceId,isActiveGM,resolveMessageTargets} from './native-context.mjs';
import {SCARE_SOURCE,scareState,scareResult,scareLanguagePenalty,scareTemporarilyImmune,scareImmunityExpired,scareEffectData,scareDeathImmune,scareSensePair,assertScareTokens} from './scare-to-death-rules.mjs';
import {createScareExecutor,validateScareCard} from './scare-to-death-executor.mjs';
import {createScareDeathReview} from './scare-to-death-review.mjs';
import {UserFacingError} from './errors.mjs';

const values=c=>Array.from(c?.values?.()??c??[]);
const languages=actor=>[...new Set(actor.system?.details?.languages?.value??[])];
const author=m=>m.author?.id??m.user?.id??m.user;

export function createScareToDeath({game,fromUuid=globalThis.fromUuid,choose,onError=console.error,sense=scareSensePair,
 makeEffect=data=>new globalThis.CONFIG.Item.documentClass(data),executor=createScareExecutor({game,fromUuid})}={}){
 const queue=new SerialActions(),tracked=new Map(),deathReviews=createScareDeathReview({game,fromUuid,onError});
 const gm=()=>{if(!isActiveGM(game))throw Error('肝胆俱裂必须由当前主GM结算。');};
 const now=()=>game.time.worldTime;
 const resolveAction=item=>item?.type==='feat'&&getSourceId(item)===SCARE_SOURCE?'scare-to-death':undefined;
 const write=async operation=>{gm();const value=await operation();gm();return value;};
 const saveClaim=(message,claim)=>write(()=>message.update({[`flags.${MODULE_ID}.scare.claim`]:structuredClone(claim)}));
 const pending=actor=>scareState(actor).pending;
 const forget=actor=>{if(actor&&tracked.get(actor.uuid)===actor)tracked.delete(actor.uuid);};
 function liveActor(actor){
  if(!actor?.uuid)return false;
  if(!actor.isToken)return game.actors?.get?.(actor.id)===actor;
  const token=actor.token,scene=token?.parent;
  return !!scene&&game.scenes?.get?.(scene.id)===scene&&scene.tokens?.get?.(token.id)===token&&token.actorLink===false&&
   !!token.baseActor&&game.actors?.get?.(token.actorId)===token.baseActor&&token.actor===actor;
 }
 function track(actor){
  if(liveActor(actor)&&scareTemporarilyImmune(actor,now()))tracked.set(actor.uuid,actor);else forget(actor);
 }
 // PF2e registers owned effects during actor preparation and removes expired
 // ones through its primary updater. Never race that request, or override the
 // user's removeEffects=false preference. The timestamp fallback is only for
 // effects without the native duration/tracker interface.
 const nativeExpiry=item=>item.type==='effect'&&typeof item.remainingDuration?.expired==='boolean'&&typeof game.pf2e?.effectTracker?.refresh==='function';
 async function clearCompletedReservation(actor,validate=()=>{}){
  const reservation=pending(actor),claim=reservation&&scareState(game.messages.get(reservation.usageId)).claim;
  if(claim?.state==='done'&&claim.nonce===reservation.nonce&&claim.targetActorUuid===actor.uuid&&claim.actorUuid===reservation.sourceActorUuid){await write(()=>{validate();return actor.update({[`flags.${MODULE_ID}.scare.pending`]:null});});validate();}
 }
 function eligible(actor,item,origin,target){
  gm();assertScareTokens(origin,target);
  if(origin.actor!==actor||item.actor!==actor||actor.items.get(item.id)!==item||resolveAction(item)!=='scare-to-death')throw new UserFacingError('肝胆俱裂来源专长或角色已改变。');
  if(actor.isDead||actor.hasCondition?.('unconscious')||(actor.getStatistic?.('intimidation')?.rank??0)<4)throw new UserFacingError('肝胆俱裂需要能行动且威吓传奇。');
  if(target.actor?.modeOfBeing!=='living'||target.actor.isDead)throw new UserFacingError('肝胆俱裂需要一个活物目标。');
  const distance=origin.object.distanceTo?.(target.object);if(!Number.isFinite(distance)||distance<0||distance>30)throw new UserFacingError('肝胆俱裂目标必须在30尺内。');
  const senses=sense(origin,target);
  if(senses.originSensesTarget===false||senses.targetSensesOrigin===false)throw new UserFacingError('肝胆俱裂双方必须能够感知到彼此。');
  return senses;
 }
 async function confirmSenses(actor,target,facts){
  if(Object.values(facts).every(fact=>typeof fact==='boolean'))return facts.targetHearsOrigin;
  const choices=[];
  if(facts.targetHearsOrigin!==false)choices.push({value:'heard',label:'双方能相互感知，目标听得到使用者'});
  if(facts.targetHearsOrigin!==true)choices.push({value:'unheard',label:'双方能相互感知，目标听不到使用者（威吓 −4）'});
  choices.push({value:'stop',label:'双方无法相互感知或取消使用'});
  const answer=await choose({actor,user:game.user,title:'肝胆俱裂',prompt:`GM 确认 ${actor.name} 与 ${target.name??target.actor.name} 的感知`,cancel:'stop',choices});
  if(!answer||answer==='stop')return null;
  if(!choices.some(choice=>choice.value===answer))throw Error('肝胆俱裂的感知裁定无效。');
  return answer==='heard';
 }
 async function executeUsage({actor,item,message,user,action}){
  gm();if(game.messages.get(message?.id)!==message||author(message)!==user?.id||!user?.active||!actor?.testUserPermission?.(user,'OWNER')||resolveAction(item)!==action||message.actor?.uuid!==actor.uuid)throw Error('肝胆俱裂的原使用卡、来源或操作者无效。');
  const targets=await resolveMessageTargets(message,{fromUuid});if(targets.length!==1)throw new UserFacingError('肝胆俱裂需要选中一个目标。');
  const target=targets[0],origin=game.scenes.get(message.speaker?.scene)?.tokens.get(message.speaker?.token);
  const targetActor=target.actor,scene=origin?.parent,actorUUID=actor.uuid,targetActorUUID=targetActor.uuid,itemUUID=item.uuid,userId=user.id;
  const assertBindings=()=>{
   gm();assertScareTokens(origin,target);
   if(game.messages.get(message.id)!==message||message.actor!==actor||author(message)!==userId||game.users.get(userId)!==user||!user.active||!actor.testUserPermission?.(user,'OWNER')||actor.uuid!==actorUUID||origin.actor!==actor||game.scenes.get(scene?.id)!==scene||target.parent!==scene||target.actor!==targetActor||targetActor.uuid!==targetActorUUID||[actor,targetActor].some(current=>!current.isToken&&game.actors.get(current.id)!==current)||item.actor!==actor||actor.items.get(item.id)!==item||item.uuid!==itemUUID||resolveAction(item)!=='scare-to-death')throw Error('肝胆俱裂原来源、目标文档或操作者已改变；保存的认领不会重放。');
  };
  const writeTarget=operation=>write(async()=>{assertBindings();const value=await operation();assertBindings();return value;});
  async function targetEffect(key,data){
   assertBindings();const existing=values(targetActor.items).filter(item=>item.type==='effect'&&item.flags?.[MODULE_ID]?.nativeEffectKey===key),next=structuredClone(data);delete next._id;
   next.flags={...next.flags,[MODULE_ID]:{...next.flags?.[MODULE_ID],nativeEffectKey:key}};
   const assertItem=item=>{assertBindings();if(item.actor!==targetActor||targetActor.items.get(item.id)!==item||item.type!=='effect'||item.flags?.[MODULE_ID]?.nativeEffectKey!==key)throw Error('肝胆俱裂的原派生效果文档已改变，保留现场。');};
   if(existing.length){
    await writeTarget(()=>{assertItem(existing[0]);return existing[0].update(next);});assertItem(existing[0]);
    if(existing.length>1)await writeTarget(()=>{for(const item of existing.slice(1))assertItem(item);return targetActor.deleteEmbeddedDocuments('Item',existing.slice(1).map(item=>item.id));});return existing[0];
   }
   return (await writeTarget(()=>targetActor.createEmbeddedDocuments('Item',[next])))[0];
  }
  return queue.run(targetActorUUID,async()=>{
   assertBindings();await clearCompletedReservation(targetActor,assertBindings);assertBindings();const previous=scareState(message).claim;
   if(previous){if(previous.state==='done')return '本次肝胆俱裂已经结算。';throw Error('本次肝胆俱裂已有未确认的执行记录，不会重复投骰。');}
   if(pending(targetActor))throw new UserFacingError('该目标有一项进行中或未确认的肝胆俱裂，不会再次投骰。');
   eligible(actor,item,origin,target);if(scareTemporarilyImmune(targetActor,now()))throw new UserFacingError('目标仍在1分钟肝胆俱裂暂时免疫中。');
   const spoken=languages(actor),choices=spoken.map(value=>({value,label:game.i18n?.localize?.(globalThis.CONFIG?.PF2E?.languages?.[value]??value)??value}));
   const language=choices.length>1?await choose({actor,user,title:'肝胆俱裂',prompt:'本次使用的语言',choices}):choices[0]?.value??null;
   if(choices.length>1&&language==null)return {status:'cancelled',result:'已取消肝胆俱裂。'};
   if(language!==null&&!spoken.includes(language))throw Error('肝胆俱裂语言选择无效。');
   assertBindings();const senses=eligible(actor,item,origin,target),heard=await confirmSenses(actor,target,senses);
   if(heard===null)return {status:'cancelled',result:'已取消肝胆俱裂。'};
   assertBindings();const currentSenses=eligible(actor,item,origin,target);
   if(Object.keys(senses).some(key=>currentSenses[key]!==senses[key])||scareTemporarilyImmune(targetActor,now()))throw new UserFacingError('感知裁定期间目标的感知或免疫已改变，请重新使用。');
   if(!actor.testUserPermission(user,'OWNER')||!user.active)throw new UserFacingError('肝胆俱裂操作者已改变。');
   const saveUser=values(game.users).find(u=>u.active&&!u.isGM&&targetActor.testUserPermission?.(u,'OWNER'))??game.users.activeGM;
   const claim={usageId:message.id,actorUuid:actorUUID,originUuid:origin.uuid,targetUuid:target.uuid,targetActorUuid:targetActorUUID,itemUuid:itemUUID,userId,saveUserId:saveUser.id,
    language,penalty:scareLanguagePenalty({heard,understood:language!==null&&languages(targetActor).includes(language)}),nonce:globalThis.foundry?.utils?.randomID?.()??globalThis.crypto.randomUUID(),state:'intimidation-ready'};
   try{
    await saveClaim(message,claim);assertBindings();
    await writeTarget(()=>targetActor.update({[`flags.${MODULE_ID}.scare.pending`]:{usageId:message.id,nonce:claim.nonce,sourceActorUuid:actorUUID}}));
    const check=await executor.roll(claim,'intimidation');assertBindings();const degree=validateScareCard({game,message:check,claim,stage:'intimidation'});
    Object.assign(claim,{checkId:check.id,state:'intimidation-done',effectStart:now()});await saveClaim(message,claim);
    const effectData=kind=>scareEffectData({kind,item,origin,now:claim.effectStart,usageId:message.id,checkId:check.id});
    assertBindings();if(typeof targetActor.isImmuneTo!=='function')throw Error('缺少原生恐惧/心智免疫接口。');
    const effectImmune=targetActor.isImmuneTo(makeEffect(effectData('test')));let fortitude;
    if(scareResult({check:degree,effectImmune}).save){
     claim.state='fortitude-ready';await saveClaim(message,claim);
     assertBindings();const card=await executor.roll(claim,'fortitude');assertBindings();fortitude=validateScareCard({game,message:card,claim,stage:'fortitude'});
     Object.assign(claim,{fortitudeId:card.id,state:'fortitude-done'});await saveClaim(message,claim);
    }
    assertBindings();const deathImmune=degree===3&&fortitude===0&&scareDeathImmune(targetActor,makeEffect(effectData('death')).getRollOptions('item'),game.pf2e.settings.iwr);
    const result=scareResult({check:degree,fortitude,effectImmune,deathImmune});
    claim.state='applying';await saveClaim(message,claim);
    assertBindings();if(pending(targetActor)?.nonce!==claim.nonce)throw Error('肝胆俱裂目标保留记录已变，尚未应用结果。');
    await targetEffect('scare-to-death:immunity',effectData('immunity'));track(targetActor);
    if(result.frightened>(targetActor.getCondition?.('frightened')?.value??0))await writeTarget(()=>targetActor.increaseCondition('frightened',{value:result.frightened,max:result.frightened}));
    if(result.fleeing)await targetEffect(`scare-to-death:fleeing:${message.id}`,effectData('fleeing'));
    if(result.death)await writeTarget(()=>deathReviews.record(message,claim,target));
    claim.state='done';await saveClaim(message,claim);
    if(pending(targetActor)?.nonce===claim.nonce)await writeTarget(()=>targetActor.update({[`flags.${MODULE_ID}.scare.pending`]:null}));
    return '肝胆俱裂的检定已完成，目标已获得1分钟暂时免疫。';
   }catch(error){
    if(isActiveGM(game)&&game.messages.get(message.id)===message&&scareState(message).claim?.nonce===claim.nonce&&claim.state!=='done')await saveClaim(message,{...claim,state:'uncertain',lastStage:claim.state,error:String(error.message??error)}).catch(()=>{});
    throw error;
   }
  });
 }
 const lifecycle=()=>JSON.stringify([now(),game.combat?.id,game.combat?.started,game.combat?.round,game.combat?.turn]);
 async function maintain(actor,state=lifecycle()){
  if(!liveActor(actor)){forget(actor);return;}if(!isActiveGM(game))return;
  return queue.run(actor.uuid,async()=>{
   if(!liveActor(actor)){forget(actor);return;}if(!isActiveGM(game)||state!==lifecycle())return;
   await clearCompletedReservation(actor);
   if(!liveActor(actor)){forget(actor);return;}
   if(state!==lifecycle())return;
   const expired=values(actor.items).filter(i=>scareState(i).kind==='immunity'&&scareImmunityExpired(i,now())&&!nativeExpiry(i));
   if(expired.length)await write(()=>{
    if(!liveActor(actor)){forget(actor);return;}if(state!==lifecycle())return;
    const ids=expired.filter(i=>actor.items.get(i.id)===i&&scareImmunityExpired(i,now())&&!nativeExpiry(i)).map(i=>i.id);
    if(ids.length)return actor.deleteEmbeddedDocuments('Item',ids);
   });
   track(actor);
  });
 }
 function register({Hooks,socket}={}){
  executor.register({socket});for(const actor of new Set([...values(game.actors),...values(game.pf2e?.effectTracker?.effects).map(i=>i.actor).filter(Boolean)]))track(actor);
  const registrations=[];for(const event of ['updateWorldTime','updateCombat','deleteCombat'])registrations.push([event,Hooks.on(event,()=>{
   // PF2e also defers combat-linked time changes to the committed encounter:
   // core.time can arrive while game.combat still points at the previous turn.
   if(event==='updateWorldTime'&&game.combat?.started)return;
   const state=lifecycle();if(isActiveGM(game))for(const actor of tracked.values())maintain(actor,state).catch(onError);
  })]);
  const on=(event,fn)=>registrations.push([event,Hooks.on(event,fn)]);
  deathReviews.register(on);
  on('deleteActor',actor=>{for(const current of tracked.values())if(current===actor||current.isToken&&current.token?.actorId===actor.id)forget(current);});
  on('deleteToken',token=>{for(const actor of tracked.values())if(actor.isToken&&actor.token===token)forget(actor);});
  on('deleteScene',scene=>{for(const actor of tracked.values())if(actor.isToken&&actor.token?.parent===scene)forget(actor);});
  on('deleteItem',item=>{if(scareState(item).kind==='immunity')track(item.actor);});
  return()=>{for(const[name,id]of registrations)Hooks.off(name,id);tracked.clear();};
 }
 return {resolveAction,executeUsage,maintain,register};
}
