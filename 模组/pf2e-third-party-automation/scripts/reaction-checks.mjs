import {MODULE_ID} from './rules.mjs';
import {SerialActions} from './runtime.mjs';
import {getSourceId,isActiveGM,resolveMessageTargets} from './native-context.mjs';
import {genericReactionAvailable,withReactionReservation} from './fear-automation.mjs';
import {createEatFortune} from './eat-fortune.mjs';
import {reactionPermitted} from './reaction-restriction.mjs';
import {beforeNativeRoll} from './native-owner-operations.mjs';
import {confirmManualFlatCheck} from './manual-native-roll.mjs';
import {UserFacingError,failedReply,replyError} from './errors.mjs';
import {unlinkedTokenActors,deltaOrBase} from './actor-state-index.mjs';

export const REACTION_CHECK_SOURCES=Object.freeze({pointed:'Compendium.pf2e.actionspf2e.Item.xccOiNL2W1EtfUYl',pointedEffect:'Compendium.pf2e.feat-effects.Item.SScln8qRQgVC6Brz',clock:'Compendium.pf2e.feats-srd.Item.3aG0gkHulBIHqqGE',clockEffect:'Compendium.pf2e.feat-effects.Item.LbICHKe5jLMxhaOw',squawk:'Compendium.pf2e.feats-srd.Item.CCmiEmS7ZgyQUfhn',eat:'Compendium.pf2e.feats-srd.Item.rFmJVDdB313EibTs'});
const values=c=>Array.from(c?.values?.()??c??[]),own=d=>d?.flags?.[MODULE_ID]?.reactionChecks??{},OUTCOMES=['criticalFailure','failure','success','criticalSuccess'];
// Stored items from which track() could find a timed effect or a reacting feat.
const trackedSource=deltaOrBase(data=>values(data.items).some(i=>own(i).expiresAt||own(i).turnEnd||i?.type==='feat'&&[REACTION_CHECK_SOURCES.clock,REACTION_CHECK_SOURCES.squawk].includes(getSourceId(i))));
const escape=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const languages=a=>a?.system?.details?.languages?.value??[];
const POINTED_TRAITS=['auditory','concentrate','investigator','linguistic','mental'];

function paidReferenceActor(game,context,decision,nativeCardData){
 const candidate=context.actor??(context.origin?.self?context.origin.actor:context.target?.actor),nonce=decision?.nonce;
 if(typeof nonce!=='string'||!/^[A-Za-z0-9_-]{1,100}$/.test(nonce)||decision.actorUuid!==candidate?.uuid)throw Error('已付款反应与原角色无法关联。');
 const token=context.token??(context.origin?.self?context.origin.token:context.target?.token),document=token?.document??token;
 const actor=candidate.isToken?document?.actor:game.actors?.get(candidate.id);
 if(actor?.uuid!==candidate.uuid||nativeCardData.speaker?.actor!==actor.id)throw Error('原检定角色来源无法确认。');
 const authorId=nativeCardData.user?.id??nativeCardData.user??nativeCardData.author?.id??nativeCardData.author;
 const user=game.users?.get(authorId);
 if(user?.id!==game.user?.id||actor.testUserPermission?.(user,'OWNER')!==true)throw Error('原检定操作者无法确认。');
 if(decision.reaction==='clock'){
  const record=own(actor).reactions?.find(record=>record.nonce===nonce&&record.kind==='clock'&&['claimed','used'].includes(record.state)),card=game.messages?.get(record?.checkId),proof=own(card);
  if(!record||!card||card.speaker?.actor!==actor.id||proof.kind!=='reaction-use'||proof.reaction!=='clock'||proof.nonce!==nonce||actor.testUserPermission?.(game.users?.get(record.userId),'OWNER')!==true)throw Error('倒转光阴的已付款凭据无法确认。');
 }else throw Error('未知的已付款重掷来源。');
 return actor;
}

export async function savePaidRerollReference({game,context,decision,original,rollJSON,nativeCardData,referencePublisher,error}){
 try{
  const actor=paidReferenceActor(game,context,decision,nativeCardData),whisper=values(game.users).filter(user=>user.isGM&&typeof user.id==='string'&&user.id.length>0).map(user=>user.id);
  if(!whisper.length||typeof referencePublisher!=='function')throw Error('缺少GM接收者或参考凭据发布接口。');
  let rendered='';try{rendered=await original.roll.render?.()??'';}catch{/* The full evaluated roll remains in the reference flags. */}
  // This is deliberately a non-roll message. PF2e and the reaction listeners
  // must never interpret a discarded original die as the final check result.
  const message=await referencePublisher({user:game.user.id,speaker:{...nativeCardData.speaker},blind:true,whisper,rolls:[],content:`<p><strong>原检定参考，非最终结果</strong></p><p>重骰已取消或未确认；次数已用掉，不会自动重试。此记录仅供 GM 查看，不结算原检定效果。</p>${rendered}`,flags:{[MODULE_ID]:{reference:{kind:'paid-reroll-original',reaction:decision.reaction,nonce:decision.nonce,actorUuid:actor.uuid,rollJSON,nativeCardData,outcome:original.outcome}}}});
  if(!message?.id)throw Error('参考凭据未能保存。');
 }catch(referenceError){
  // Keep the original native failure, including its identity, while exposing
  // that the already evaluated original die has no durable GM reference.
  if(error instanceof Error)error.message+=`；原检定参考未保存：${referenceError.message??referenceError}`;
  else throw Error(`${error}；原检定参考未保存：${referenceError.message??referenceError}`,{cause:error});
 }
}

/** Keep the ordinary native modifier dialog, dice and DC calculation. Deliver only
 * the final result with the caller's publication choice, then its callback once.
 */
export async function runCheckReactionPipeline({game,check,context,event=null,callback,native,decide,beforeReroll,Hooks,publish=data=>globalThis.ChatMessage.create(data),referencePublisher=data=>globalThis.ChatMessage.create(data)}){
 const createMessage=context.createMessage!==false;
 let captured;const collect=async(roll,outcome,card,callbackEvent)=>{captured={roll,outcome,card,event:callbackEvent}};
 const options=context.options instanceof Set?context.options:new Set(context.options??[]),draftContext={...context,options,createMessage:false};
 const originalReturn=await native(check,draftContext,event,collect);if(!captured)return originalReturn;
 const original=captured,originalRollData=captured.roll.toJSON(),decision=await decide({...original,check,context:draftContext});
 let reaction=typeof decision==='string'?decision:decision?.reaction??null;
 const deferred=reaction==='clock'&&typeof decision.submit==='function';
 const arbitrate=()=>beforeReroll?.({...original,check,context:draftContext,decision});
 let disruption=reaction==='clock'&&!deferred?await arbitrate():null;
 let reroll=reaction==='clock'&&!disruption?.disrupted;
 if(reroll){
  const rerollCheck=new game.pf2e.CheckModifier(check.slug,{modifiers:check.modifiers},[new game.pf2e.Modifier({slug:'turn-back-the-clock',label:'倒转光阴',modifier:1,type:'circumstance'})]);
  const options=new Set(draftContext.options);options.add('fortune');options.add('check:reroll');
  const nativeCardData=original.card.toObject();captured=null;
  const rerollContext={...draftContext,options,isReroll:true,skipDialog:false,event:null,rollTwice:false,substitutions:[],createMessage:false};
  let paid=!deferred;
  const originalKept=Error('保留原检定');
  try{
   const roll=()=>native(rerollCheck,rerollContext,null,collect);
   if(deferred){
    const marker=`${MODULE_ID}:clock-submit:${decision.nonce}`;options.add(marker);
    const submit=async()=>{
     if(!await decision.submit())throw originalKept;
     paid=true;disruption=await arbitrate();
     if(disruption?.disrupted)throw originalKept;
    };
    await beforeNativeRoll({Hooks,marker,showDialog:true,native:roll,commit:submit});
    // Another roll handler may skip the dialog. A returned die still spends
    // the accepted reaction and must not be rolled again.
    if(!paid&&captured)await submit();
    if(!paid){captured=original;reroll=false;reaction=null;}
   }else await roll();
   if(!captured)throw Error('倒转光阴的原生重掷未完成；次数已使用，不会自动重试。');
  }catch(error){
   if(error===originalKept){
    captured=original;reroll=false;if(!paid)reaction=null;
   }else{
    if(paid||decision?.submitted?.())await savePaidRerollReference({game,context:draftContext,decision,original,rollJSON:originalRollData,nativeCardData,referencePublisher,error});
    throw error;
   }
  }finally{if(deferred)await decision.close();}
 }
 const data=captured.card.toObject();delete data._id;
 if(reaction==='squawk'){
  captured.roll.options.degreeOfSuccess=1;captured.outcome='failure';data.flags.pf2e.context.outcome='failure';
  const root=globalThis.document?.createElement?.('div');if(root){root.innerHTML=data.flavor??'';const result=root.querySelector('.degree-of-success');if(result)result.textContent='喀咯！：大失败 → 失败';root.querySelector('ul.notes')?.remove();data.flavor=root.innerHTML;}else data.flavor=(data.flavor??'')+'<p>喀咯！：大失败 → 失败。</p>';
  // The original context keeps the raw degree; only this committed result is changed.
  data.content=await captured.roll.render();
 }
 if(reroll&&typeof game.pf2e.Check?.renderReroll==='function')data.content=`<div class="reroll-discard">${await game.pf2e.Check.renderReroll(original.roll,{isOld:true})}</div><div class="reroll-second">${await game.pf2e.Check.renderReroll(captured.roll,{isOld:false})}</div>`;
 if(reaction){data.flags??={};data.flags[MODULE_ID]={...data.flags[MODULE_ID],reactionChecks:{kind:'check-reaction-result',reaction,nonce:decision?.nonce??null,actorUuid:decision?.actorUuid??context.actor?.uuid??null,previousRoll:originalRollData,...(disruption?.disrupted?{disrupted:true}:{})}};}
 if(disruption?.disrupted){const options=new Set(data.flags.pf2e.context.options??[]);for(const option of ['fortune','misfortune',`${MODULE_ID}:eat:${disruption.nonce}`])options.add(option);data.flags.pf2e.context.options=[...options];data.flags.pf2e.context.eatFortune=disruption;data.flavor=(data.flavor??'')+'<p>倒转光阴被吞噬福祸打断；保留原检定，双方反应和次数已使用。</p>';}
 const finalContext=data.flags.pf2e.context;for(const key of ['outcome','unadjustedOutcome','isReroll','rollTwice','substitutions'])if(key in finalContext)context[key]=finalContext[key];
 for(const option of finalContext.options??[])options.add(option);context.options=options;
 data.rolls=[captured.roll.toJSON()];let message=captured.card;
 if(createMessage){message=await publish(data);if(!message)throw Error('原生检定结果未能发布；不会自动重掷。');}
 // Native Check supplies a ChatMessage draft even when it is not published.
 // Keep that document (and its privacy fields) for Toolbelt's original callback.
 else message.updateSource(data);
 if(callback)await callback(captured.roll,captured.outcome,message,captured.event);return captured.roll;
}

export function createReactionChecks({game,reactionRestriction,fromUuid=globalThis.fromUuid,choose,runNative,nativeInvocation,onError=()=>{},nativeCheckMiddleware}={}){
 const queue=new SerialActions(),tracked=new Map(),reactors=new Map(),nativeInvocations=new Map(),clockOffers=new Map();let socket;
 const eatFortune=createEatFortune({game,reactionRestriction,fromUuid,choose,onError});
 const requireReactionGM=()=>{if(!isActiveGM(game))throw Error('主GM已交接，本次反应已停止；已有认领或费用不会自动回滚或重试。')};
 // A request already sent may have committed. Stop on handoff without undoing it.
 const asReactionGM=async operation=>{requireReactionGM();const result=await operation();requireReactionGM();return result};
 const now=()=>game.time.worldTime??0;
 const epoch=actor=>{const c=game.combat,index=c?.turns?.findIndex(t=>t.actor?.uuid===actor.uuid)??-1;return c?.started&&index>=0?`${c.id}:${c.round-(index>c.turn?1:0)}`:null};
 const reactionAvailable=actor=>reactionPermitted(actor,reactionRestriction)&&(!epoch(actor)||genericReactionAvailable(actor,game));
 const canReact=actor=>!actor.isDead&&actor.canAct!==false&&!actor.hasCondition?.('unconscious')&&!actor.hasCondition?.('stunned');
 const resolveAction=item=>item?.type==='action'&&getSourceId(item)===REACTION_CHECK_SOURCES.pointed?'reaction-checks:pointed-question':null;
 const immune=(actor,kind)=>values(actor.items).some(i=>own(i).kind===kind&&(own(i).expiresAt??0)>now());
 const activeFeature=(actor,item,key)=>item?.type==='feat'&&item.actor===actor&&!item.suppressed&&!item.isSuppressed&&!item.system?.suppressed&&getSourceId(item)===REACTION_CHECK_SOURCES[key];
 const feature=(actor,key)=>values(actor?.items).find(i=>activeFeature(actor,i,key));
 const forget=actor=>{if(!actor?.uuid)return;if(tracked.get(actor.uuid)===actor)tracked.delete(actor.uuid);if(reactors.get(actor.uuid)===actor)reactors.delete(actor.uuid)};
 function liveActor(actor){
  if(!actor?.uuid)return false;if(!actor.isToken)return game.actors?.get?.(actor.id)===actor;
  const token=actor.token,scene=token?.parent;
  return token?.documentName==='Token'&&!!scene&&game.scenes?.get?.(scene.id)===scene&&scene.tokens?.get?.(token.id)===token&&token.actorLink===false&&!!token.baseActor&&game.actors?.get?.(token.actorId)===token.baseActor&&token.actor===actor;
 }
 // PF2e's primary updater already dispatches expiration on combat/world time
 // changes. Never send a competing delete or override removeEffects=false.
 const nativeExpiry=item=>item.type==='effect'&&typeof item.remainingDuration?.expired==='boolean'&&typeof game.pf2e?.effectTracker?.refresh==='function';
 const fallbackExpired=item=>!nativeExpiry(item)&&((own(item).expiresAt&&own(item).expiresAt<=now())||own(item).turnEnd&&ended(own(item).turnEnd));
 const track=actor=>{if(!liveActor(actor)){forget(actor);return;}if(values(actor.items).some(i=>own(i).expiresAt||own(i).turnEnd))tracked.set(actor.uuid,actor);else tracked.delete(actor.uuid);if(feature(actor,'clock')||feature(actor,'squawk'))reactors.set(actor.uuid,actor);else reactors.delete(actor.uuid)};
 const pick=async(actor,user,title,prompt,choices,cancel)=>{const selected=choices.length===1?choices[0].value:await choose({actor,user,title,prompt,choices,cancel});if(selected!=null&&!choices.some(c=>c.value===selected))throw Error('无效的规则选择。');return selected};
 function turnEnd(actor){const c=game.combat,index=c?.turns?.findIndex(t=>t.actor?.uuid===actor.uuid)??-1;return c?.started&&index>=0?{combatId:c.id,combatantId:c.turns[index].id,round:c.round+(index<c.turn?1:0),initiative:c.turns[index].initiative}:null}
 function ended(t){const c=game.combat,index=c?.turns?.findIndex(x=>x.id===t.combatantId)??-1;return !c?.started||c.id!==t.combatId||index<0||c.round>t.round||c.round===t.round&&c.turn>index}
 async function mark(actor,key,data,assertLive){
  const step=async operation=>{assertLive?.();const result=await asReactionGM(operation);assertLive?.();return result;};
  const existing=values(actor.items).filter(i=>i.type==='effect'&&i.flags?.[MODULE_ID]?.nativeEffectKey===key),next=structuredClone(data);delete next._id;
  next.flags={...next.flags,[MODULE_ID]:{...next.flags?.[MODULE_ID],nativeEffectKey:key}};
  // The shared upsert can issue a second write for duplicates: guard both writes.
  if(existing.length){await step(()=>existing[0].update(next));if(existing.length>1)await step(()=>actor.deleteEmbeddedDocuments('Item',existing.slice(1).map(i=>i.id)))}
  else await step(()=>actor.createEmbeddedDocuments('Item',[next]));
  track(actor);
 }
 async function reactionCard(actor,item,nonce,kind,assertLive){
  // AAT annotates the native card with its exact frequency update. Its wrapper
  // cannot annotate unsaved drafts, so this is a regular posted feature card.
  assertLive?.();const card=await asReactionGM(()=>item.toMessage());assertLive?.();if(!card?.id||game.messages.get(card.id)!==card)throw Error('原生反应卡未创建，不能重试已认领反应。');
  assertLive?.();await asReactionGM(()=>card.update({[`flags.${MODULE_ID}.usageGenerated`]:true,[`flags.${MODULE_ID}.reactionChecks`]:{kind:'reaction-use',reaction:kind,nonce}}));assertLive?.();if(game.messages.get(card.id)!==card)throw Error('原始反应卡已改变，不能重试本次认领。');return card;
 }
 async function squawkWitnesses(actor,origin,target,assertLive){
  const visible=values(origin.parent.tokens).filter(t=>t.actor&&t.actor.uuid!==actor.uuid&&t.actor.canSee!==false&&!t.actor.hasCondition?.('unconscious')&&t.object&&typeof t.object.checkCollision==='function'&&!t.object.checkCollision(origin.object.center,{origin:t.object.center,type:'sight',mode:'any'}));
  const unique=[...new Map(visible.map(t=>[t.actor.uuid,t])).values()],proofs=unique.map(token=>({token,actor:token.actor,scene:token.parent}));
  const live=()=>{assertLive?.();for(const p of proofs)if(game.scenes.get(p.scene.id)!==p.scene||p.scene.tokens.get(p.token.id)!==p.token||p.token.actor!==p.actor||!liveActor(p.actor))throw new UserFacingError('喀咯！的原目击者已改变，反应不再继续。');};live();if(!unique.length)return [];
  if(unique.length===1){
   const witness=unique[0],answer=await asReactionGM(()=>pick(actor,game.user,'喀咯！','实际目击者',[{value:'visible',label:`${witness.name??witness.actor.name} 目击了本次表现`},{value:'none',label:'无人目击'}]));
   live();if(answer==null)return null;return answer==='visible'?[witness]:[];
  }
  const mode=await asReactionGM(()=>pick(actor,game.user,'喀咯！','实际目击本次表现的生物',[{value:'target',label:'只有本次检定目标目击'},{value:'visible',label:`场景内这 ${unique.length} 位有视线的生物均目击`},{value:'select',label:'逐一选择实际目击者'}]));
  live();
  if(mode==='target')return unique.filter(t=>t.uuid===target.uuid);if(mode==='visible')return unique;if(mode!== 'select')return null;
  const selected=[];while(unique.length){live();const value=await asReactionGM(()=>pick(actor,game.user,'喀咯！','选择目击者',[{value:'done',label:'完成'},...unique.map(t=>({value:t.uuid,label:t.name??t.actor.name}))]));live();if(!value)return null;if(value==='done')break;const index=unique.findIndex(t=>t.uuid===value);selected.push(unique.splice(index,1)[0]);}return selected;
 }
 async function decideCheckReaction(payload,user){
  if(!isActiveGM(game)||!user||typeof payload?.nonce!=='string'||!/^[A-Za-z0-9-]{8,80}$/.test(payload.nonce))throw Error('反应检定回执或GM权限无效。');
  const gm=game.user,gmId=gm?.id,userId=user.id;
  const demand=ok=>{if(!ok)throw Error('反应的原操作者、能力或当前来源已改变；已有认领与费用不会回滚或重试。');};
  const authority=()=>{requireReactionGM();demand(gm?.active===true&&gm.isGM===true&&game.user===gm&&gm.id===gmId&&game.users.get(gmId)===gm&&game.users.activeGM===gm&&user.active===true&&user.id===userId&&game.users.get(userId)===user);};
  authority();const actor=await fromUuid(payload.actorUuid);authority();
  const actorToken=actor?.isToken?actor.token:null,actorScene=actorToken?.parent,baseActor=actorToken?.baseActor;
  let origin=null,target=null,item=null,selected=null,claim=null,witnesses=[];const tokens=[];
  const captureToken=token=>{demand(token?.documentName==='Token');tokens.push({token,actor:token.actor,scene:token.parent,uuid:token.uuid});};
  const assertLive=()=>{
   authority();demand(actor?.uuid===payload.actorUuid&&liveActor(actor)&&actor.testUserPermission?.(user,'OWNER')===true);
   if(actorToken)demand(actor.token===actorToken&&actorToken.parent===actorScene&&actorToken.baseActor===baseActor);
   for(const p of tokens)demand(p.token.uuid===p.uuid&&p.token.parent===p.scene&&game.scenes.get(p.scene?.id)===p.scene&&p.scene.tokens.get(p.token.id)===p.token&&p.token.actor===p.actor&&liveActor(p.actor));
   if(item)demand(actor.items.get(item.id)===item&&activeFeature(actor,item,selected));
   if(claim){const matches=(own(actor).reactions??[]).filter(r=>r.nonce===payload.nonce);demand(matches.length===1&&['nonce','kind','state','time','epoch','userId'].every(k=>matches[0][k]===claim[k]));}
  };
  const step=async operation=>{assertLive();const result=await asReactionGM(operation);assertLive();return result;};assertLive();
  return queue.run(`reaction:${actor.uuid}`,async()=>{
   assertLive();
   if(clockOffers.has(payload.nonce))return null;
   if(own(actor).reactions?.some(r=>r.nonce===payload.nonce))return null;
   if(!['skill-check','saving-throw'].includes(payload.type)||![0,1].includes(payload.degree)||!canReact(actor)||!reactionAvailable(actor))return null;
   const triggerEpoch=epoch(actor);
   if(payload.tokenUuid){origin=await step(()=>fromUuid(payload.tokenUuid));demand(origin?.uuid===payload.tokenUuid&&origin.actor===actor);captureToken(origin);assertLive();}
   const clock=feature(actor,'clock'),squawk=feature(actor,'squawk'),choices=[];
   if(clock&&!payload.isReroll&&payload.rerollable!==false&&!payload.fortune&&(clock.system.frequency?.value??clock.system.frequency?.max??0)>0)choices.push({value:'clock',label:payload.deferClock?'倒转光阴：在重骰窗口提交时消耗反应和每日次数，获得 +1；被吞噬福祸打断也会消耗':'使用倒转光阴（立即消耗反应和每日次数，重骰获得 +1）'});
   if(payload.targetUuid){target=await step(()=>fromUuid(payload.targetUuid));demand(target?.uuid===payload.targetUuid);captureToken(target);assertLive();}
   if(squawk&&payload.degree===0&&payload.type==='skill-check'&&payload.domains?.some(d=>['deception','diplomacy','intimidation'].includes(d))&&origin?.object&&target?.object&&target.parent?.id===origin.parent?.id&&target.actor?.uuid!==actor.uuid&&!values(target.actor?.traits??target.actor?.system?.traits?.value).includes('tengu')&&!immune(target.actor,'squawk-immunity'))choices.push({value:'squawk',label:'使用喀咯！（反应；大失败视为失败）'});
   if(!choices.length)return null;
   selected=await step(()=>pick(actor,user,'反应','本次检定失败：是否使用反应',[...choices,{value:'decline',label:'不使用反应'}],'decline'));if(!selected||selected==='decline')return null;
   item=selected==='clock'?clock:squawk;assertLive();witnesses=selected==='squawk'?await squawkWitnesses(actor,origin,target,assertLive):[];assertLive();if(!witnesses)return null;for(const t of witnesses)captureToken(t);assertLive();
   const spend=async()=>{
    const reserved=await withReactionReservation(actor,game,async()=>{
     assertLive();
     if(epoch(actor)!==triggerEpoch||!canReact(actor)||!reactionAvailable(actor)||own(actor).reactions?.some(r=>r.nonce===payload.nonce))return false;
     const uses=selected==='clock'?(clock.system.frequency?.value??clock.system.frequency.max):null;if(selected==='clock'&&uses<1)return false;
     const nextClaim={nonce:payload.nonce,kind:selected,state:'claimed',time:now(),epoch:epoch(actor),userId:user.id};
     await step(()=>actor.update({[`flags.${MODULE_ID}.reactionChecks.reactions`]:[...(own(actor).reactions??[]),nextClaim]}));claim=nextClaim;assertLive();
     if(selected==='clock'){await step(()=>clock.update({'system.frequency.value':uses-1},{[MODULE_ID]:{usageInternal:true}}));demand(clock.system.frequency.value===uses-1);}return true;
    });assertLive();if(!reserved)return null;
    for(const t of witnesses)await mark(t.actor,'reaction-checks:squawk-immunity',{name:'喀咯！：暂时免疫',type:'effect',img:item.img??'icons/creatures/birds/corvid-watchful-glowing-red.webp',system:{slug:'squawk-immunity',rules:[],duration:{value:24,unit:'hours',expiry:'turn-start',sustained:false},start:{value:now(),initiative:null},tokenIcon:{show:false}},flags:{[MODULE_ID]:{reactionChecks:{kind:'squawk-immunity',expiresAt:now()+86400,nonce:payload.nonce}}}},assertLive);
    const card=await reactionCard(actor,item,payload.nonce,selected,assertLive);assertLive();await step(()=>actor.update({[`flags.${MODULE_ID}.reactionChecks.reactions`]:(own(actor).reactions??[]).map(r=>r.nonce===payload.nonce?{...r,checkId:card.id}:r)}));demand(game.messages.get(card.id)===card);return selected;
   };
   if(selected==='clock'&&payload.deferClock){
    clockOffers.set(payload.nonce,{user,submit:()=>queue.run(`reaction:${actor.uuid}`,spend)});
    return selected;
   }
   return spend();
  });
 }
 async function finishClock({nonce,submit},user){
  requireReactionGM();const offer=clockOffers.get(nonce);
  if(!offer||offer.user!==user)return false;
  clockOffers.delete(nonce);
  return submit===true?!!await offer.submit():true;
 }
 const decide=async(state,targetSnapshot=null,userSnapshot=null)=>{
  const {context,roll,card}=state,actor=context.actor??(context.origin?.self?context.origin?.actor:context.target?.actor),pf=card.flags?.pf2e?.context??{},opts=new Set(pf.options??context.options??[]);
  if(card.blind||card.whisper?.length||['gm','blind','self'].includes(context.messageMode)||opts.has('secret')||pf.secret||context.secret||['gm','blind','self'].includes(pf.messageMode)||game.pf2e?.settings?.metagame?.results===false)return null;
  const payload={deferClock:true,actorUuid:actor.uuid,tokenUuid:context.token?.uuid??(context.origin?.self?context.origin?.token?.uuid:context.target?.token?.uuid)??null,targetUuid:(context.origin?.self?context.target?.token?.uuid:context.origin?.token?.uuid)??pf.target?.token??targetSnapshot,nonce:globalThis.foundry?.utils?.randomID?.()??globalThis.crypto.randomUUID(),type:context.type,domains:context.domains??[],degree:roll.options?.degreeOfSuccess??OUTCOMES.indexOf(pf.outcome),isReroll:!!(context.isReroll||roll.options?.isReroll),rerollable:roll.isRerollable,fortune:opts.has('fortune')||pf.substitutions?.some(s=>s.selected&&s.effectType==='fortune')||pf.rollTwice==='keep-higher',misfortune:opts.has('misfortune')||pf.substitutions?.some(s=>s.selected&&s.effectType==='misfortune')||pf.rollTwice==='keep-lower'};
  const gm=game.users.activeGM,user=userSnapshot??game.user,local=isActiveGM(game);
  let reaction;if(local)reaction=await decideCheckReaction(payload,user);
  else {if(!socket||!game.users.activeGM)return null;const response=await socket.executeAsUser('reaction-checks:decide',game.users.activeGM.id,payload);if(!response.ok)throw replyError(response);reaction=response.value;}
  if(!reaction)return null;
  const decision={reaction,nonce:payload.nonce,actorUuid:actor.uuid};
  if(reaction==='clock'){
   const finish=async submit=>{
    if(game.users.activeGM!==gm){if(submit)throw Error('主GM已交接，倒转光阴已停止。');return;}
    const request={nonce:payload.nonce,submit};
    if(local)return finishClock(request,user);
    const reply=await socket.executeAsUser('reaction-checks:clock',gm.id,request);
    if(!reply?.ok)throw replyError(reply,'倒转光阴付款未确认。');return reply.value;
   };
   let submitted=false;
   decision.submit=()=>{submitted=true;return finish(true)};
   decision.submitted=()=>submitted;decision.close=()=>submitted?undefined:finish(false);
  }
  return decision;
 };
 async function settleReaction(message){
  const proof=own(message),context=message.flags?.pf2e?.context;if(!isActiveGM(game)||proof.kind!=='check-reaction-result'||!proof.nonce||!proof.actorUuid||!message.id||game.messages.get(message.id)!==message||!message.rolls?.length||!['skill-check','saving-throw'].includes(context?.type)||proof.reaction==='squawk'&&context.outcome!=='failure')return;
  if(proof.reaction==='clock'&&!context.isReroll){
   const eat=context.eatFortune,options=new Set(context.options??[]);if(!proof.disrupted||!eat?.disrupted||eat.sourceKind!=='clock'||eat.clockNonce!==proof.nonce||eat.sourceActorUuid!==proof.actorUuid||!options.has('fortune')||!options.has('misfortune')||!options.has(`${MODULE_ID}:eat:${eat.nonce}`))return;
   const reactor=await fromUuid(eat.reactorActorUuid);requireReactionGM();if(!own(reactor).reactions?.some(r=>r.kind==='eat'&&r.nonce===eat.nonce&&r.clockNonce===proof.nonce&&r.sourceActorUuid===proof.actorUuid&&r.sourceItemUuid===eat.sourceItemUuid&&['claimed','used'].includes(r.state)))return;
  }
  const actor=await fromUuid(proof.actorUuid),user=message.author??game.users.get(message.user?.id??message.user);if(!actor?.testUserPermission?.(user,'OWNER'))return;
  return queue.run(`reaction:${actor.uuid}`,async()=>{requireReactionGM();const records=own(actor).reactions??[],record=records.find(r=>r.nonce===proof.nonce&&r.kind===proof.reaction);if(!record||record.state==='used')return;const next=records.map(r=>r===record?{...r,state:'used',resultMessageId:message.id}:r),used=next.filter(r=>r.state==='used').slice(-128),unresolved=next.filter(r=>r.state!=='used');await asReactionGM(()=>actor.update({[`flags.${MODULE_ID}.reactionChecks.reactions`]:[...unresolved,...used]}))});
 }
 async function chooseConversationTarget(actor){
  const candidates=values(game.actors).filter(a=>['character','npc','familiar'].includes(a.type)&&a!==actor&&!a.isAllyOf?.(actor)).sort((a,b)=>String(a.name).localeCompare(String(b.name)));
  const pageSize=12;
  for(let page=0;candidates.length;){
   const first=page*pageSize,choices=candidates.slice(first,first+pageSize).map(a=>({value:a.uuid,label:a.name}));
   if(page>0)choices.push({value:'previous',label:'上一页'});
   if(first+pageSize<candidates.length)choices.push({value:'next',label:'下一页'});
   choices.push({value:'cancel',label:'取消讯问'});
   const answer=await asReactionGM(()=>pick(actor,game.user,'针对讯问','选择交谈中的非盟友',choices));
   if(answer==='previous'){page--;continue;}if(answer==='next'){page++;continue;}
   return candidates.find(a=>a.uuid===answer)??null;
  }
  return null;
 }
 async function pointed({actor,item,message,user}){
  requireReactionGM();
  const cancelled=result=>({status:'cancelled',result});
  if(own(actor).uses?.includes(message.id))return '本次针对讯问已处理；不会重复检定。';
  const targetList=await asReactionGM(()=>resolveMessageTargets(message,{fromUuid}));
  const savedTargets=message.flags?.pf2e?.context?.target?.token?[message.flags.pf2e.context.target.token]:message.flags?.[MODULE_ID]?.usageInput?.targetUuids??message.flags?.['pf2e-toolbelt']?.targetHelper?.targets??[];
  if(targetList.length>1||savedTargets.length>1||savedTargets.length&&!targetList.length)throw new UserFacingError('针对讯问需要一个仍可识别的非盟友目标。');
  const target=targetList[0],origin=game.scenes.get(message.speaker?.scene)?.tokens.get(message.speaker?.token);
  if(origin&&origin.actor?.uuid!==actor.uuid)throw Error('针对讯问的原棋子与角色不符。');
  const recipient=target?.actor??await chooseConversationTarget(actor);
  if(!recipient)return cancelled('已取消针对讯问。');
  const checkTarget=()=>{
   requireReactionGM();
   if(target?(target.parent?.tokens?.get(target.id)!==target||target.actor!==recipient):game.actors.get(recipient.id)!==recipient)throw new UserFacingError('针对讯问的原目标已改变。');
   if(origin&&(origin.parent?.tokens?.get(origin.id)!==origin||origin.actor?.uuid!==actor.uuid))throw new UserFacingError('针对讯问的原指示物已改变。');
  };
  checkTarget();
  if(recipient.uuid===actor.uuid||recipient.isAllyOf?.(actor))throw new UserFacingError('针对讯问的目标必须是非盟友生物。');
  if(immune(recipient,'pointed-immunity'))return '该目标仍暂时免疫针对讯问（1小时）。';
  if(actor.canSee===false||actor.isDead||actor.hasCondition?.('unconscious')||target?.hidden&&!user.isGM)throw new UserFacingError('目前无法看见目标并向其提问。');
  const onMap=!!(origin?.object&&target?.object&&target.parent===origin.parent&&typeof origin.object.checkCollision==='function');
  if(onMap&&origin.object.checkCollision(target.object.center,{origin:origin.object.center,type:'sight',mode:'any'}))throw new UserFacingError('目标不在本次针对讯问的视线内。');
  if(recipient.hasCondition?.('deafened')||recipient.isImmuneTo?.(item))throw new UserFacingError('目标无法受到本次听觉、语言或心灵效果影响。');
  const spoken=languages(actor);
  const choices=spoken.map(value=>({value,label:game.i18n?.localize?.(globalThis.CONFIG?.PF2E?.languages?.[value]??value)??value}));
  // A shared language can be supplied by a temporary spell or an interpreter.
  if(choices.length!==1||!languages(recipient).includes(spoken[0]))choices.push({value:'gm-language',label:'请 GM 确认临时通语或翻译'});
  const language=await asReactionGM(()=>pick(actor,user,'针对讯问','使用的语言',choices));
  if(!language)return cancelled('已取消针对讯问。');
  if(!onMap||language==='gm-language'||!languages(recipient).includes(language)){
   const answer=await asReactionGM(()=>pick(actor,game.user,'针对讯问',`${actor.name} 与 ${recipient.name} 能否看见对方并交流？`,[{value:'yes',label:'可以交流，进行交涉检定'},{value:'no',label:'取消讯问'}],'no'));
   if(answer!=='yes')return cancelled('已取消针对讯问。');
  }
  checkTarget();
  const stat=actor.getStatistic?.('diplomacy'),dc=recipient.getStatistic?.('will')?.dc?.value;
  if(!stat?.check?.roll||!Number.isFinite(dc))throw Error('缺少原生交涉检定或目标意志DC。');
  let recording;
  const record=()=>recording??=asReactionGM(async()=>{
   checkTarget();
   await actor.update({[`flags.${MODULE_ID}.reactionChecks.uses`]:[...(own(actor).uses??[]).slice(-127),message.id]});
   if(!own(actor).uses?.includes(message.id))throw Error('针对讯问使用记录未保存。');
  });
  if(message.flags?.pf2e?.flatCheck?.result==='fail'){
   await record();return '听觉动作平检失败，针对讯问未生效。';
  }
  if(actor.hasCondition?.('deafened')){
   const pf=message.flags?.pf2e??{},alreadyGated=game.modules?.get('patreon-v3')?.active&&Object.keys(pf).length===1&&pf.origin&&!pf.origin.sourceId&&['all','attack'].includes(game.settings?.get('patreon-v3','flatCheck'));
   if(!alreadyGated){
    let total;
    if(runNative){
     const native=await asReactionGM(()=>runNative({actor,item,message,user},{type:'flat',itemUuid:item.uuid,tokenUuid:origin?.uuid,dc:{value:5},label:'针对讯问 · 耳聋听觉动作平检',action:'pointed-question',options:['action:pointed-question']},undefined,record));
     if(native.status!=='rolled')return cancelled('已取消投骰，本次针对讯问不产生效果。');await record();total=native.check.rolls[0].total;
    }else{
     if(!await confirmManualFlatCheck({label:'针对讯问 · 耳聋听觉动作平检',dc:5}))return cancelled('已取消投骰，本次针对讯问不产生效果。');
     if(!game.pf2e.Check?.roll||!game.pf2e.CheckModifier)throw Error('无法进行耳聋的原生听觉动作平检。');
     await record();
     await asReactionGM(()=>game.pf2e.Check.roll(new game.pf2e.CheckModifier('pointed-question-deafened',{modifiers:[]},[]),{actor,token:origin,type:'flat-check',dc:{value:5},domains:['flat-check'],options:new Set(['action:pointed-question']),skipDialog:false,event:null},null,async r=>{total=r.total}));
    }
    if(!Number.isFinite(total))throw new UserFacingError('听觉动作平检未完成，不能重试本条使用。');if(total<5)return '耳聋的DC 5听觉动作平检失败。';
   }
  }
  const marker=`${MODULE_ID}:pointed-question:${globalThis.foundry?.utils?.randomID?.()??globalThis.crypto.randomUUID()}`;
  let result;
  if(runNative){
   const native=await asReactionGM(()=>runNative({actor,item,message,user},{type:'check',statistic:'diplomacy',itemUuid:item.uuid,tokenUuid:origin?.uuid,targetUuid:target?.object?target.uuid:undefined,action:'pointed-question',dc:{value:dc,visible:false},traits:POINTED_TRAITS,options:['action:pointed-question',marker,...POINTED_TRAITS.map(t=>`item:trait:${t}`)]},undefined,record));
   if(native.status!=='rolled')return cancelled('已取消交涉投骰，本次针对讯问不产生效果。');
   await record();
   const card=native.check,roll=card.rolls[0];result={roll,card,degree:roll.options?.degreeOfSuccess??OUTCOMES.indexOf(card.flags.pf2e.context.outcome)};
  }else{
   nativeInvocations.set(marker,{actorUuid:actor.uuid,tokenUuid:origin?.uuid,targetUuid:target?.uuid,user,usageId:message.id});
   let returned;try{returned=await asReactionGM(()=>stat.check.roll({token:origin,target:target?recipient:null,item,action:'pointed-question',dc:{value:dc,visible:false},traits:POINTED_TRAITS,extraRollOptions:['action:pointed-question',marker,...POINTED_TRAITS.map(t=>`item:trait:${t}`)],skipDialog:false,event:null,createMessage:true,callback:async(roll,outcome,card)=>{await record();result={roll,card,degree:roll.options?.degreeOfSuccess??OUTCOMES.indexOf(outcome)}}}))}finally{nativeInvocations.delete(marker)};
   if(returned&&!result){await record();throw new UserFacingError('交涉已掷骰但读不到结果，待 GM 确认。');}
  }
  if(!result)return cancelled('已取消交涉投骰，本次针对讯问不产生效果。');
  if(!Number.isInteger(result.degree)||result.degree<0||result.degree>3)throw new UserFacingError('交涉检定结果无法确认；本次使用不会自动重骰。');
  checkTarget();
  const start=now(),{degree,card}=result,targetKey=target?.uuid??recipient.uuid;
  const conversationMark=`pointed-question:${message.id}`;
  await mark(recipient,'reaction-checks:pointed-immunity',{type:'effect',name:'针对讯问：暂时免疫',img:item.img??'icons/magic/symbols/question-stone-yellow.webp',system:{slug:'pointed-question-immunity',duration:{value:1,unit:'hours',expiry:'turn-start',sustained:false},start:{value:start,initiative:null},rules:target?[]:[{key:'RollOption',domain:'all',option:`self:${conversationMark}`}],tokenIcon:{show:false}},flags:{[MODULE_ID]:{reactionChecks:{kind:'pointed-immunity',sourceId:REACTION_CHECK_SOURCES.pointed,usageId:message.id,checkId:card.id,expiresAt:start+3600}}}});
  if(degree>=2){
   const native=await fromUuid(REACTION_CHECK_SOURCES.pointedEffect);if(!native?.toObject)throw Error('缺少原生针对讯问效果。');const data=native.toObject();delete data._id;const end=turnEnd(actor),bonus=degree===3?4:2;
   if(!target)data.system.rules=data.system.rules.filter(r=>r.key!=='TokenMark');
   for(const r of data.system.rules){
    if(!target&&r.key==='FlatModifier'&&Array.isArray(r.predicate))r.predicate=r.predicate.map(o=>o==='origin:mark:pointed-question'?`origin:${conversationMark}`:o);
    if(r.key==='TokenMark'&&r.slug==='pointed-question')r.uuid=target.uuid;
    if(r.key==='ChoiceSet'&&r.flag==='pointedQuestion')r.selection=bonus;
    if(r.key==='EphemeralEffect')r.predicate=[target?'self:mark:pointed-question':`target:${conversationMark}`,'self:mark:devise-a-stratagem','devise-a-stratagem:attack',{or:['item:trait:agile','item:trait:finesse',{nor:['item:melee','item:thrown']}]},{not:'misfortune'}];
   }
   data.system.start={value:start,initiative:end?.initiative??null};data.system.duration=end?{value:end.round-game.combat.round,unit:'rounds',expiry:'turn-end',sustained:false}:{value:1,unit:'rounds',expiry:'turn-end',sustained:false};
   data.system.context={origin:{actor:actor.uuid,item:item.uuid,token:origin?.uuid??null},target:{actor:recipient.uuid,token:target?.uuid??null},roll:{total:result.roll.total,degreeOfSuccess:degree}};
   data.flags??={};data.flags.system={...data.flags.system,rulesSelections:{...data.flags.system?.rulesSelections,pointedQuestion:bonus}};data.flags[MODULE_ID]={...data.flags[MODULE_ID],reactionChecks:{kind:'pointed-benefit',targetUuid:targetKey,usageId:message.id,checkId:card.id,turnEnd:end,expiresAt:end?null:start+6}};
   await mark(actor,`reaction-checks:pointed-benefit:${targetKey}`,data);
  }
  const narrative=degree>=2?'目标必须直接回答（可以说谎）；已建立察觉DC及本回合指定策略打击效果。':degree===0?'目标可以拒绝回答，并且对提问者的态度降低一阶。':'目标可以拒绝回答。';
  await asReactionGM(()=>globalThis.ChatMessage.create({speaker:globalThis.ChatMessage.getSpeaker({actor,token:origin}),whisper:values(game.users).filter(u=>u.isGM).map(u=>u.id),content:`<p>${escape(recipient.name)}：${OUTCOMES[degree]}。${narrative} 暂时免疫针对讯问1小时。</p>`,flags:{[MODULE_ID]:{usageGenerated:true,reactionChecks:{kind:'pointed-result',usageId:message.id,checkId:card.id,degree,targetUuid:targetKey}}}},{notify:false,scroll:false}));
  return '已完成针对讯问的交涉检定、对应效果与1小时暂时免疫。';
 }
 async function executeUsage(ctx){if(!isActiveGM(game)||!ctx.actor?.testUserPermission(ctx.user,'OWNER')||ctx.item?.actor?.uuid!==ctx.actor.uuid||resolveAction(ctx.item)!==ctx.action)throw Error('针对讯问的来源或操作权限无效。');return queue.run('reaction-checks:pointed',()=>pointed(ctx))}
 async function maintain(actor){
  if(!liveActor(actor)){forget(actor);return;}if(!isActiveGM(game))return;
  return queue.run('reaction-checks:pointed',async()=>{
   requireReactionGM();if(!liveActor(actor)){forget(actor);return;}
   const expired=values(actor.items).filter(fallbackExpired);
   if(expired.length)await asReactionGM(()=>{if(!liveActor(actor)){forget(actor);return;}const ids=expired.filter(i=>values(actor.items).includes(i)&&fallbackExpired(i)).map(i=>i.id);if(ids.length)return actor.deleteEmbeddedDocuments('Item',ids)});
   track(actor);
  });
 }
 function register({Hooks,libWrapper,socket:socketApi}={}){
  socket=socketApi;
  const unregisterEat=eatFortune.register({Hooks,socket:socketApi});
  for(const a of values(game.actors))track(a);for(const a of unlinkedTokenActors(game,trackedSource))track(a);
  const registrations=[],on=(name,fn)=>registrations.push([name,Hooks.on(name,(...args)=>Promise.resolve().then(()=>fn(...args)).catch(onError))]);
  on('createItem',i=>i.actor&&track(i.actor));on('deleteItem',i=>i.actor&&track(i.actor));
  on('updateItem',i=>i.actor&&track(i.actor));
  on('createActor',track);on('createToken',t=>t.actor&&track(t.actor));
  on('deleteActor',forget);
  on('deleteToken',token=>{for(const actor of new Set([...tracked.values(),...reactors.values()]))if(actor.isToken&&actor.token===token)forget(actor)});
  on('deleteScene',scene=>{for(const actor of new Set([...tracked.values(),...reactors.values()]))if(actor.isToken&&actor.token?.parent===scene)forget(actor)});
  on('createChatMessage',settleReaction);
  if(socket)socket.register('reaction-checks:decide',async function(payload){try{return {ok:true,value:await decideCheckReaction(payload,game.users.get(this.socketdata.userId))}}catch(e){return failedReply(e)}});
  if(socket)socket.register('reaction-checks:clock',async function(payload){try{return {ok:true,value:await finishClock(payload,game.users.get(this.socketdata.userId))}}catch(e){return failedReply(e)}});
  const checkPath='game.pf2e.Check.roll';if(libWrapper)libWrapper.register(MODULE_ID,checkPath,async function(wrapped,check,context={},event=null,callback){
   const existingEntry=(check,context={},event=null,callback)=>{
   const requestedPublication=context.createMessage!==false;
   const native=(c,ctx,e,cb)=>eatFortune.interceptCheck(wrapped,c,ctx,e,cb,{allowReaction:requestedPublication});
   const actor=context.actor??(context.origin?.self?context.origin?.actor:context.target?.actor);
   const tokenUuid=context.token?.uuid??(context.origin?.self?context.origin?.token?.uuid:context.target?.token?.uuid),ownerInvocation=nativeInvocation?.(context.options);
   const owner=ownerInvocation?.actorUuid===actor?.uuid&&ownerInvocation.user?.id===game.user.id&&(!ownerInvocation.tokenUuid||ownerInvocation.tokenUuid===tokenUuid)?ownerInvocation:null;
   if(!actor||!reactors.has(actor.uuid)||!['skill-check','saving-throw'].includes(context.type)||context.createMessage===false&&!owner||context.isReroll)return native(check,context,event,callback);
   // Numeric DCs drop native targets. Only this invocation's random marker and
   // exact source actor/token can recover the verified GM-proxied Use target.
   const invocation=values(context.options).map(o=>nativeInvocations.get(o)).find(i=>i?.actorUuid===actor.uuid&&i.tokenUuid===tokenUuid)??owner;
   const selected=values(game.user?.targets),targetSnapshot=invocation?.targetUuid??(selected.length===1?(selected[0].document??selected[0]).uuid:null);
   // Preserve ordinary player rolls. A pipeline started by the primary GM must
   // stop on handoff before its next roll, publication or mechanical callback.
   const run=isActiveGM(game)?asReactionGM:operation=>operation();
   return runCheckReactionPipeline({game,Hooks,check,context,event,callback:callback?(...args)=>run(()=>callback(...args)):undefined,native:(...args)=>run(()=>native(...args)),beforeReroll:requestedPublication?state=>run(()=>eatFortune.beforeReroll(state)):undefined,decide:state=>run(()=>decide(state,targetSnapshot,invocation?.user)),publish:data=>run(()=>globalThis.ChatMessage.create(data))});
   };
   return nativeCheckMiddleware?nativeCheckMiddleware(existingEntry,check,context,event,callback):existingEntry(check,context,event,callback);
  // Eat's authenticated preparation probe returns before the native die.
  // MIXED explicitly permits that branch to omit the wrapped call.
  },'MIXED');
  for(const event of ['updateCombat','deleteCombat','updateWorldTime'])on(event,async()=>{if(isActiveGM(game))for(const a of tracked.values())await maintain(a)});
  return()=>{clockOffers.clear();unregisterEat();for(const[name,id]of registrations)Hooks.off(name,id);if(libWrapper)libWrapper.unregister(MODULE_ID,checkPath)};
 }
 return {resolveAction,requiresActualUse:item=>!!resolveAction(item),executeUsage,maintain,register,decideCheckReaction,settleReaction,eatFortune};
}
