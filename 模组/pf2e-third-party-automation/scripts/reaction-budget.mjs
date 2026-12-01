import {MODULE_ID,hasSource} from './rules.mjs';
import {SerialActions} from './runtime.mjs';
import {isActiveGM,isUnappliedDamageError,markUnappliedDamageError} from './native-context.mjs';
import {createShieldReactionResources} from './shield-reaction-resources.mjs';
import {shieldWardenSource,canApplyWarden,wardenReceipt} from './shield-warden.mjs';
import {reactionPermitted,requireReactionPermitted} from './reaction-restriction.mjs';
import {GLIMPSE_SOURCES,glimpseSourceId,glimpseClaims,provenGlimpseReactionCard} from './glimpse-source.mjs';
import {paidSpiritualScarClaims,provenSpiritualScarReactionCard} from './spiritual-scar-reaction-proof.mjs';
import {AlreadyHandledError,UserFacingError,failedReply,replyError} from './errors.mjs';

const AAT='pf2e-auto-action-tracker',values=c=>Array.from(c?.values?.()??c??[]),own=d=>d?.flags?.[MODULE_ID]??{};
const shieldPrefix=`${MODULE_ID}:native-shield:`,authorId=m=>m.author?.id??m.user?.id??m.user;
const shieldReady=actor=>{const s=actor?.attributes?.shield;return !!(actor?.hitPoints&&s?.itemId&&s.raised&&!s.broken&&!s.destroyed);};
const textOnly=html=>String(html??'').replace(/<[^>]*>/g,'').replace(/&(?:amp|lt|gt|quot|#39|#x27);/g,e=>({'&amp;':'&','&lt;':'<','&gt;':'>','&quot;':'"','&#39;':"'",'&#x27;':"'"}[e])).replace(/\s+/g,' ').trim();
const regexEscape=s=>s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
// PF2e 8.5 keeps no structured block flag when hardness absorbs all damage.
// Read only its exact damage-taken statement element, including nested actor span.
function damageStatement(content){
 if(!/^\s*<section\s+class=["']damage-taken["'][^>]*>/.test(content??''))return null;
 const start=/<span\s+class=["']statements["'][^>]*>/.exec(content);if(!start)return null;
 const offset=start.index+start[0].length,tags=/<\/?span\b[^>]*>/g;tags.lastIndex=offset;let depth=1,tag;
 while((tag=tags.exec(content))){depth+=tag[0].startsWith('</')?-1:1;if(depth===0)return textOnly(content.slice(offset,tag.index));}return null;
}
function nativeDamageStatement(message,token,game,keys){
 const statement=damageStatement(message.content);if(!statement)return false;
 for(const key of keys){
  const path=`PF2E.Actor.ApplyDamage.${key}`,template=game.i18n?.localize?.(path);if(!template||template===path)continue;
  const placeholders={actor:regexEscape(textOnly(String(token.name??'').replace(/[<>]/g,''))),absorbedDamage:'[1-9][0-9]*(?:[.,][0-9]+)?',hpDamage:'[0-9]+(?:[.,][0-9]+)?'};
  const pattern=textOnly(template).split(/(\{[^}]+\})/).map(part=>part.startsWith('{')?(placeholders[part.slice(1,-1)]??'(?!)'):regexEscape(part)).join('');
  // Additional native statements describe damage to the shield/death. They do
  // not establish the block; only the complete localized primary statement does.
  if(new RegExp(`^${pattern}(?:$|\\s)`).test(statement))return true;
 }
 return false;
}
/** null means unproven, rather than a confirmed non-block. No budget mutation. */
export function classifyNativeShieldBlock(message,{token,shieldId,nativeBlockNonce=null,game}){
 if(message?.flags?.pf2e?.context?.type!=='damage-taken')return null;
 const opts=message.flags.pf2e.context.options??[],custom=opts.filter(o=>typeof o==='string'&&o.startsWith(`${MODULE_ID}:destructive-block:`));
 if(custom.length){
  const proof=own(message).shieldBlock;
  if(custom.length!==1||proof?.kind!=='destructive-block'||proof.uncertain||(proof.nativeBlockNonce??null)!==nativeBlockNonce||proof.shieldId!==shieldId||custom[0]!==`${MODULE_ID}:destructive-block:${proof.nonce}`||!Number.isFinite(proof.incoming)||proof.incoming<0||proof.blocked!==(proof.incoming>0))return null;
  return proof.blocked;
 }
 const shield=message.flags.pf2e.appliedDamage?.shield;
 // A structured ID outranks prose: a shield changed while waiting cannot be
 // identified as the original shield solely by the localized absorption text.
 if(shield&&shield.id!==shieldId)return null;
 if(shield?.id===shieldId&&Number(shield.damage)>0||nativeDamageStatement(message,token,game,['DamagedForNShield','ShieldAbsorbsAll']))return true;
 if(!shield&&nativeDamageStatement(message,token,game,['TakesNoDamage','DamagedForN']))return false;
 return null;
}
const queues=new WeakMap(),restricted={
 'combat-reflexes':['reactive-strike'],'tactical-reflexes':['reactive-strike'],
 'quick-shield-block':['shield-block'],
 'divine-reflexes':['retributive-strike','glimpse-of-redemption','liberating-step','iron-command','selfish-shield','destructive-vengeance'],
 'esoteric-reflexes':['implements-interruption','amulets-abeyance','bells-disruption'],
};
export function reactionEpoch(actor,game){const c=game.combat,index=c?.turns?.findIndex(t=>t.actor?.uuid===actor.uuid)??-1;return c?.started&&index>=0?`${c.id}:${c.round-(index>c.turn?1:0)}`:null;}
const combatantFor=(actor,game)=>game.combat?.turns?.find(t=>t.actor?.uuid===actor.uuid);
export function shieldEncounter(actor,token,game){
 const matches=values(game.combats??(game.combat?[game.combat]:[])).flatMap(combat=>combat.started?values(combat.turns).flatMap((combatant,index)=>combatant.actor?.uuid===actor.uuid&&combatant.token?.uuid===token.uuid?[{combat,combatant,index}]:[]):[]);
 if(matches.length>1)throw new UserFacingError('角色与Token对应多个进行中遭遇；本次格挡未应用伤害，请先明确实际遭遇。');
 if(!matches.length)return null;
 const result=matches[0],{combat,index}=result;
 if(!Number.isInteger(combat.round)||!Number.isInteger(combat.turn)||combat.turn<0)throw new UserFacingError('实际遭遇的回合状态尚未确定，不能自动记录盾牌格挡。');
 return {...result,epoch:`${combat.id}:${combat.round-(index>combat.turn?1:0)}`};
}
const paidDeflectionClaims=actor=>(own(actor).transcendentDeflection?.reactions??[]).filter(r=>['claimed','prevented','done','uncertain'].includes(r.state)&&typeof r.nonce==='string'&&r.nonce&&r.claimKey===`deflect:${r.nonce}`&&r.actorUuid===actor.uuid).map(r=>({...r,cost:1,slug:'transcendent-deflection'}));
const paidCastClaims=actor=>(own(actor).nativeCasts??[]).filter(r=>['paid','used','disrupted','uncertain'].includes(r.state)&&r.actorUuid===actor.uuid&&r.nativeCastScope?.castNonce===r.id&&r.sourceAction?.type==='reaction'&&r.sourceAction.value===1&&typeof r.sourceAction.epoch==='string').map(r=>({...r,epoch:r.sourceAction.epoch,cost:1,slug:'cast-a-spell',claimKey:`cast:${r.id}`,checkId:r.messageId}));
function provenCastClaim(message,actor,game){
 const proof=own(message).nativeCast;
 if(!message?.id||game.messages?.get?.(message.id)!==message||!proof||message.rolls?.length||message.speaker?.actor!==actor.id||proof.actorUuid!==actor.uuid||proof.userId!==authorId(message))return null;
 const matches=paidCastClaims(actor).filter(r=>r.id===proof.id&&r.itemUuid===proof.itemUuid&&r.userId===proof.userId&&(!r.messageId||r.messageId===message.id)&&(!r.nativeCastScope.tokenUuid||r.nativeCastScope.tokenUuid===`Scene.${message.speaker.scene}.Token.${message.speaker.token}`)&&message.flags?.pf2e?.origin?.uuid===r.itemUuid&&(!message.flags.pf2e.origin.actor||message.flags.pf2e.origin.actor===actor.uuid));
 return matches.length===1?matches[0]:null;
}
const sameClaim=(entry,claim)=>!!(claim.checkId&&entry.msgId===claim.checkId||claim.claimKey&&entry.claimKey===claim.claimKey);
/** Only the availability recheck and durable claim write belong in this lock. */
export function withReactionReservation(actor,game,fn){let queue=queues.get(game);if(!queue){queue=new SerialActions();queues.set(game,queue);}return queue.run(actor.uuid,fn);}

// AAT dehydrates dynamic cost functions when saving its combatant log. Its
// private registry restores these two slugs from the persisted fields below.
// undefined preserves ordinary accounting; null means the dynamic cost is unproven.
function aatReactionCost(entry,log){
 const {cost,slug}=entry;
 let restored;
 if(typeof cost==='number'){
  if(!Number.isFinite(cost))return null;
  restored=cost;
 }else{
  if(typeof cost==='function'||typeof cost==='symbol'||cost!==null&&typeof cost==='object')return null;
  if(slug==='quickened-casting')restored=0;
  else if(slug==='force-barrage'){
   const rank=entry.rank===0?1:entry.rank??1,links=entry.linkedMessages;
   if(!Number.isInteger(rank)||rank<1||!Array.isArray(links)||links.some(link=>!link||typeof link.type!=='string'))return null;
   const damage=links.filter(link=>link.type==='damage').length;
   restored=damage?Math.ceil(damage/(1+Math.floor((rank-1)/2))):1;
  }else return undefined;
 }
 if(entry.category==='spell'&&restored>0){
  // Keep the full ordered log: a preceding ordinary spell can consume Quickened.
  const index=log.indexOf(entry);if(index<0)return null;
  const previous=log.slice(0,index).reverse(),quickened=previous.findIndex(row=>row.slug==='quickened-casting');
  if(quickened>=0&&!previous.slice(0,quickened).some(row=>row.category==='spell'))restored=Math.max(1,restored-1);
 }
 return Math.max(1,restored);
}

function reactionSlots(actor,game,{pending=[],current=reactionEpoch(actor,game),combatant=combatantFor(actor,game),entriesOverride,excludeClaimKeys=[],audit}={}){
 if(!current)return [];
 const ledger=own(combatant).reactionBudget;
 const aatLog=game.modules?.get(AAT)?.active?(combatant.getFlag?.(AAT,'log')??combatant.flags?.[AAT]?.log??[]):null;
 const c=game.combat,index=c.turns.indexOf(combatant),hadOwnTurn=c.round>1||index<=c.turn;
 const slots=(hadOwnTurn?Object.entries(restricted):[]).filter(([slug])=>values(actor.items).some(i=>slug==='quick-shield-block'&&(i.sourceId??i._stats?.compendiumSource)?(i.sourceId??i._stats?.compendiumSource)==='Compendium.pf2e.feats-srd.Item.pRqcm5P2ZFihSpVI':(i.slug??i.system?.slug)===slug)).map(([kind,allowed])=>({kind,allowed})).sort((a,b)=>a.allowed.length-b.allowed.length);
 for(let n=0;n<(actor.system?.resources?.reactions?.max||1);n++)slots.push({kind:'generic',allowed:null});
 // Restore against original entry identity and ordering before filtering or claim copies.
 let entries=aatLog?aatLog.map(entry=>{
  if(entry.type!=='reaction')return entry;
  const cost=aatReactionCost(entry,aatLog);
  // Unproven dynamic data consumes every potentially eligible slot, in bounded work.
  return cost===undefined?entry:{...entry,cost:cost??slots.length,estimated:cost===null};
 }).filter(entry=>entry.type==='reaction'):[...(ledger?.epoch===current?ledger.entries??[]:[])];
 if(entriesOverride)entries=[...entriesOverride];
 const fear=(own(actor).fear?.reactions??[]).map(r=>({...r,claimKey:r.id?`battle:${r.id}`:null,slug:'demoralize'}));
 const checks=(own(actor).reactionChecks?.reactions??[]).filter(r=>['claimed','used'].includes(r.state)&&['clock','squawk','eat'].includes(r.kind)).map(r=>({...r,claimKey:r.nonce?`check:${r.nonce}`:null,slug:{clock:'turn-back-the-clock',squawk:'squawk',eat:'eat-fortune'}[r.kind]}));
 const casts=paidCastClaims(actor);
 const glimpse=glimpseClaims(combatant).filter(r=>['paid','native','followup','done','uncertain'].includes(r.status)&&r.actorUuid===actor.uuid&&r.tokenUuid===combatant.token?.uuid&&r.combatId===c.id&&r.combatantId===combatant.id&&typeof r.nonce==='string'&&r.nonce&&r.claimKey===`glimpse:${r.nonce}`).map(r=>({...r,cost:1,slug:'glimpse-of-redemption',checkId:r.messageId}));
 const scar=paidSpiritualScarClaims(actor,combatant,c);
 // AAT only stores a message ID. Its create hook can finish before the provider
 // writes that ID back to the pending claim: derive identity from that exact
 // live native card, never from a recent-message or weapon-name search.
 if(casts.length)entries=entries.flatMap(entry=>{const claim=provenCastClaim(game.messages?.get?.(entry.msgId),actor,game);return !claim?[entry]:claim.epoch!==current?[]:[{...entry,claimKey:claim.claimKey,slug:claim.slug}];});
 if(scar.length)entries=entries.flatMap(entry=>{const claim=provenSpiritualScarReactionCard(game.messages?.get?.(entry.msgId),actor,game);return !claim?[entry]:claim.epoch!==current?[]:[{...entry,claimKey:claim.claimKey,slug:claim.slug}];});
 for(const claim of [...fear,...checks,...casts,...glimpse,...scar,...paidDeflectionClaims(actor),...pending])if(claim.epoch===current&&!entries.some(e=>sameClaim(e,claim)))entries.push({type:'reaction',cost:claim.cost??1,slug:claim.slug??'demoralize',msgId:claim.checkId,claimKey:claim.claimKey});
 const corrections=own(combatant).reactionCorrections;
 const keyFor=entry=>JSON.stringify([aatLog?'tracker':'ledger',entry.msgId??null,entry.claimKey??null,entry.slug,entry.cost??1,!!entry.estimated,entry.shield?.nonce??null]);
 const overrides=corrections?.epoch===current?corrections.rows:null;
 const keys=audit||overrides?.length?entries.map(keyFor):null;
 const occurrences=new Map();
 for(const key of keys??[])occurrences.set(key,(occurrences.get(key)??0)+1);
 for(const [index,entry] of entries.entries()){
  if(excludeClaimKeys.includes(entry.claimKey))continue;
  const key=keys?.[index],unique=occurrences.get(key)===1;
  const override=unique?overrides?.find(row=>row.key===key):null;
  const count=override?.cost??Math.max(1,Number(entry.cost)||0);
  const spent=audit?[]:null;
  for(let n=0;n<count;n++){
   const slot=slots.find(s=>!s.spent&&(!entry.shield?.resourceSlot||s.kind===entry.shield.resourceSlot)&&(!s.allowed||entry.msgId==='System'||s.allowed.includes(entry.slug)));
   if(!slot)break;
   slot.spent=true;slot.entry=entry;spent?.push(slot.kind);
  }
  audit?.push({key,unique,editable:unique&&!entry.claimKey&&!entry.shield&&entry.slug!=='shield-block',slug:entry.slug,msgId:entry.msgId,estimated:!!entry.estimated,cost:count,adjusted:!!override,spent,shield:entry.shield});
 }
 return slots;
}
export function genericReactionAvailable(actor,game,options={}){return reactionPermitted(actor,options.reactionRestriction)&&reactionSlots(actor,game,{pending:options.pending??[]}).some(s=>!s.spent&&!s.allowed);}
/** Resource accounting for refunding one's own unattempted reservation. Being
 * currently unable to react is separate from having spent the resource. */
export function genericReactionSpent(actor,game,{excludeClaimKeys=[]}={}){return !reactionSlots(actor,game,{excludeClaimKeys}).some(s=>!s.spent&&!s.allowed);}

const isReactionItem=item=>item?.actor&&(item.system?.actionType?.value==='reaction'||item.system?.time?.value==='reaction');
function reactionData(message,item){
 const context=message.flags?.pf2e?.context??{},proof=own(message).reactionChecks;
 if(context.isReroll||proof?.kind==='check-reaction-result'||['damage-roll','damage-taken'].includes(context.type))return null;
 const options=context.options??[],rolled=message.rolls?.length>0;
 const marker=options.includes('action:reaction')||options.includes('trait:reaction')||context.type==='reaction';
 const glyph=/class=["'][^"']*\baction-glyph\b[^"']*["'][^>]*>\s*R\s*</.test(message.flavor??'');
 const itemReaction=!rolled&&(!context.type||['self-effect','spell-cast'].includes(context.type))&&isReactionItem(item);
 if(!(rolled&&(marker||glyph)||itemReaction))return null;
 const action=options.find(o=>/^action:[a-z][a-z-]*$/.test(o)&&!['action:reaction','action:free'].includes(o))?.slice(7);
 const battle=options.find(o=>o.startsWith(`${MODULE_ID}:battle-cry:`))?.slice(`${MODULE_ID}:battle-cry:`.length);
 const claimKey=battle?`battle:${battle}`:proof?.kind==='reaction-use'&&proof.nonce?`check:${proof.nonce}`:null;
 return {type:'reaction',msgId:message.id,cost:1,slug:action??item?.slug??item?.system?.slug??'reaction',...(claimKey?{claimKey}:{})};
}

export function createReactionBudget({game,reactionRestriction,getRollContext=()=>null,fromUuid=globalThis.fromUuid,onError=console.error,notify=message=>globalThis.ui?.notifications?.warn(message),reactionResources=createShieldReactionResources({game,reactionRestriction}),handlesGlimpse=()=>false}={}){
 const scopes=new Map();let socket;
 const owner=(actor,user)=>{if(!isActiveGM(game)||!user||!actor?.testUserPermission?.(user,'OWNER'))throw Error('盾牌格挡回执需要当前主GM验证角色所有者。');};
 const persist=(combatant,data,changes={})=>{if(!isActiveGM(game))throw Error('主GM已改变，不能写入格挡回执。');return combatant.update({[`flags.${MODULE_ID}.reactionBudget`]:data,...changes});};
 const resolveShield=async(payload,user)=>{const actor=await fromUuid(payload.actorUuid),token=await fromUuid(payload.tokenUuid);owner(actor,user);if(token?.documentName!=='Token'||token.actor?.uuid!==actor.uuid)throw Error('盾牌格挡Token来源不匹配。');return {actor,token};};
 function targetFor(token,claim,user){
  if(!claim.warden)return token;
  const target=token.parent?.tokens?.get(claim.warden.targetTokenId);
  if(!target?.actor||target.actor.uuid!==claim.warden.targetActorUuid||target===token)throw new UserFacingError('盾牌戒卫的受击者已改变。');
  owner(target.actor,user);return target;
 }
 function checkWarden(token,claim,user){
  if(!claim.warden){
   if(shieldWardenSource(token,game)!==null)throw Error('无法将借用的盾牌格挡记给受击者。');
   return;
  }
  const target=targetFor(token,claim,user),source=shieldWardenSource(target,game);
  if(source?.token!==token||source.effect.id!==claim.warden.effectId||source.shield.id!==claim.shieldId||!canApplyWarden(source,target,user))throw new UserFacingError('盾牌戒卫的来源或权限已改变。');
 }
 const boundEncounter=(actor,token,payload)=>{const context=shieldEncounter(actor,token,game);if(!context||context.combat.id!==payload.combatId||context.combatant.id!==payload.combatantId||context.epoch!==payload.epoch)throw new UserFacingError('盾牌格挡的实际遭遇或回合已经改变；本次未继续应用伤害。');return context;};
 const slotsFor=(actor,context,entries)=>reactionSlots(actor,{combat:context.combat,modules:game.modules,messages:game.messages,users:game.users},{current:context.epoch,combatant:context.combatant,entriesOverride:entries});
 async function isPrepaid(entry,actor,token,context,user){
  if(entry.slug!=='shield-block'||entry.shield)return false;
  const message=game.messages.get(entry.msgId),proof=own(message).reactionBudget,origin=message?.flags?.pf2e?.origin;
  // The authorized GM may settle a player's payment; other players must still
  // be the payer. Recheck payer ownership after resolving the original item.
  const payerPermitted=()=>{const author=message?.author??game.users?.get?.(authorId(message??{}));return !!author&&(author.id===user.id||user.isGM===true)&&actor.testUserPermission?.(author,'OWNER');};
  if(!message||!payerPermitted()||message.rolls?.length||message.actor?.uuid!==actor.uuid||message.speaker?.actor!==actor.id||`Scene.${message.speaker?.scene}.Token.${message.speaker?.token}`!==token.uuid||proof?.epoch!==context.epoch||proof.actorUuid!==actor.uuid||proof.combatantId!==context.combatant.id||origin?.actor!==actor.uuid||origin.type!=='feat')return false;
  const evidence=()=>JSON.stringify({author:authorId(message),speaker:message.speaker,pf:message.flags?.pf2e,payment:own(message).reactionBudget,rolls:message.rolls?.length??0}),before=evidence();
  const item=message.item??await fromUuid(origin.uuid);
  return game.messages.get(message.id)===message&&evidence()===before&&payerPermitted()&&item?.actor?.uuid===actor.uuid&&item.uuid===origin.uuid&&item.system?.actionType?.value==='reaction'&&hasSource(item,'Compendium.pf2e.feats-srd.Item.jM72TjJ965jocBV8');
 }
 async function beginShield(payload,user){
  if(typeof payload?.nonce!=='string'||!/^[A-Za-z0-9-]{8,80}$/.test(payload.nonce))throw Error('盾牌格挡认领编号无效。');
  const {actor,token}=await resolveShield(payload,user);
  return withReactionReservation(actor,game,async()=>{
   owner(actor,user);if(game.modules?.get(AAT)?.active)return null;
   checkWarden(token,payload,user);
   const context=boundEncounter(actor,token,payload);
   if(!shieldReady(actor)||actor.attributes.shield.itemId!==payload.shieldId)return null;
   const {combatant}=context,previous=own(combatant).reactionBudget,entries=previous?.epoch===payload.epoch?[...previous.entries??[]]:[];
   if(entries.some(e=>e.shield?.nonce===payload.nonce))throw new AlreadyHandledError('本次盾牌格挡已认领，不会重复执行。');
   let index=-1;for(let i=0;i<entries.length;i++)if(await isPrepaid(entries[i],actor,token,context,user)){index=i;break;}
   const source=index<0?null:entries[index],resources=await reactionResources.snapshot(combatant);owner(actor,user);boundEncounter(actor,token,payload);
   if(source&&!await isPrepaid(source,actor,token,context,user))throw Error('盾牌格挡预付款的原卡在验证期间已改变，本次未应用伤害。');
   owner(actor,user);boundEncounter(actor,token,payload);checkWarden(token,payload,user);requireReactionPermitted(actor,reactionRestriction);
   const slots=slotsFor(actor,context,entries),slot=source?slots.find(s=>s.entry?.msgId===source.msgId):slots.find(s=>!s.spent&&(!s.allowed||s.allowed.includes('shield-block'))&&reactionResources.available(resources,s.kind));
   if(!slot)throw new UserFacingError('盾牌格挡的反应已经使用；本次未应用伤害，请取消格挡或使用手工结算流程。');
   const reservation=reactionResources.reserve(resources,slot.kind,{prepaid:!!source});
   const original=game.messages.get(payload.damageMessageId);
   const canRead=original&&(user.isGM||original.author?.id===user.id||!original.blind&&(!original.whisper?.length||original.whisper.includes(user.id)));
   const damageMessageId=canRead&&original.isDamageRoll&&Number.isInteger(payload.rollIndex)&&original.rolls?.[payload.rollIndex]?original.id:null;
   const receipt={...payload,damageMessageId,userId:user.id,state:'pending',sourceCardId:source?.msgId??null,resourceSlot:slot.kind,reaction:reservation.proof};
   const entry={...source,type:'reaction',cost:1,slug:'shield-block',msgId:source?.msgId??`shield:${payload.nonce}`,shield:receipt};
   if(index<0)entries.push(entry);else entries[index]=entry;
   await persist(combatant,{epoch:payload.epoch,entries},reservation.changes);owner(actor,user);return receipt;
  });
 }
 function outcomeChanges(combatant,claim,state,messageId,gmDecision=false){
  const prior=own(combatant).shieldReactionOutcomes??[];
  const receipt={nonce:claim.nonce,resourceSlot:claim.resourceSlot,sourceCardId:claim.sourceCardId,damageMessageId:claim.damageMessageId,messageId,epoch:claim.epoch,state,gmDecision,...claim.warden?{warden:true}:{}};
  return {[`flags.${MODULE_ID}.shieldReactionOutcomes`]:[...prior.filter(row=>row.nonce!==claim.nonce).slice(-31),receipt]};
 }
 async function finishShield(payload,user,unapplied=null){
  const {actor,token}=await resolveShield(payload,user);
  return withReactionReservation(actor,game,async()=>{
   owner(actor,user);const context=boundEncounter(actor,token,payload),{combatant}=context,ledger=own(combatant).reactionBudget,index=ledger?.entries?.findIndex(e=>e.shield?.nonce===payload.nonce)??-1;
   if(ledger?.epoch!==payload.epoch||index<0)throw Error('盾牌格挡认领回执不存在。');
   const entries=[...ledger.entries],entry=entries[index],claim=entry.shield;if(claim.userId!==user.id||claim.actorUuid!==actor.uuid||claim.tokenUuid!==token.uuid||['shieldId','combatId','combatantId','epoch'].some(key=>claim[key]!==payload[key]))throw Error('盾牌格挡认领所有者或来源不匹配。');
   const target=targetFor(token,claim,user);
   let message,source;
   const evidence=()=>JSON.stringify(message.toObject?.(true)??{author:authorId(message),speaker:message.speaker,content:message.content,flags:message.flags});
   const verifyCard=()=>{
    const pf=message?.flags?.pf2e;
    if(!message||game.messages.get(payload.messageId)!==message||authorId(message)!==user.id||message.actor?.uuid!==target.actor.uuid||message.speaker?.actor!==target.actor.id||`Scene.${message.speaker?.scene}.Token.${message.speaker?.token}`!==target.uuid||pf?.context?.type!=='damage-taken'||claim.warden&&pf.appliedDamage&&pf.appliedDamage.uuid!==target.actor.uuid||!pf.context.options?.includes(shieldPrefix+payload.nonce)||message.content!==payload.content||typeof payload.content!=='string'||payload.content.length>100000||classifyNativeShieldBlock(message,{token:target,shieldId:claim.shieldId,nativeBlockNonce:claim.nonce,game})!==payload.blocked||typeof payload.blocked!=='boolean'||source!==undefined&&evidence()!==source)throw Error('原生盾牌格挡回执已改变、结果不明确或不匹配，保留反应认领。');
   };
   const verifyUnapplied=()=>{
    // This proof stays on the executing GM. A socket DTO cannot establish that
    // a remote native call never entered, even when it reports the same error.
    const scope=unapplied?.scope;
    if(payload.messageId||!isUnappliedDamageError(unapplied?.error)||!scope||scopes.get(payload.nonce)!==scope||scope.payerToken?.actor!==actor||scope.payerToken!==token||scope.token!==target||scope.messageId||JSON.stringify(scope.receipt)!==JSON.stringify(claim))throw Error('未获得确切本地未执行证明，保留认领，需要核对原生结果。');
   };
   if(payload.messageId){
    message=game.messages.get(payload.messageId);verifyCard();source=evidence();
    if(claim.state==='used'){if(claim.messageId!==message.id)throw Error('同一格挡已绑定另一张伤害回执。');return true;}
   }else if(payload.enteredNative===false)verifyUnapplied();
   let changes={};
   if(payload.messageId&&payload.blocked===true){
    entries[index]={...entry,shield:{...claim,state:'used',messageId:payload.messageId}};
   }else if(payload.messageId&&payload.blocked===false||payload.enteredNative===false){
    if(claim.state!=='pending')return false;
    if(claim.sourceCardId){const restored={...entry};delete restored.shield;entries[index]=restored;}else entries.splice(index,1);
    const stillSpent=slotsFor(actor,context,entries).some(s=>s.kind===claim.resourceSlot&&s.spent);
    changes=await reactionResources.release(combatant,claim.reaction,{stillSpent});owner(actor,user);boundEncounter(actor,token,payload);if(message)verifyCard();else verifyUnapplied();
   }else{
    if(claim.state==='pending'){
     const observed=game.messages.get(payload.unconfirmedMessageId);
     const same=observed&&authorId(observed)===user.id&&observed.speaker?.actor===target.actor.id&&`Scene.${observed.speaker?.scene}.Token.${observed.speaker?.token}`===target.uuid&&observed.flags?.pf2e?.context?.type==='damage-taken'&&observed.flags.pf2e.context.options?.includes(shieldPrefix+claim.nonce);
     entries[index]={...entry,shield:{...claim,needsReview:true,messageId:same?observed.id:null}};
     await persist(combatant,{epoch:ledger.epoch,entries});
    }
    throw new UserFacingError('格挡结果待 GM 确认。主 GM 可在角色的反应记录里确认或释放这次预留。');
   }
   const state=payload.blocked===true?'used':claim.sourceCardId?'prepaid':'released';
   await persist(combatant,{epoch:ledger.epoch,entries},{...changes,...outcomeChanges(combatant,claim,state,message?.id??null)});return payload.blocked===true;
  });
 }
 async function shieldRpc(method,payload,unappliedError=null){
  if(isActiveGM(game))return method==='begin'?beginShield(payload,game.user):finishShield(payload,game.user,{error:unappliedError,scope:scopes.get(payload.nonce)});
  if(!socket||!game.users.activeGM)throw Error('原生格挡反应记录需要在线主GM。');
  const result=await socket.executeAsUser(`reaction-budget:shield-${method}`,game.users.activeGM.id,payload);if(!result?.ok)throw replyError(result,'格挡反应回执失败。');return result.value;
 }
 function captureShield(message,creator,beforeCreate=false){
  const opts=message.flags?.pf2e?.context?.options??[],markers=opts.filter(o=>typeof o==='string'&&o.startsWith(shieldPrefix));if(markers.length!==1)return;
  const scope=scopes.get(markers[0].slice(shieldPrefix.length));if(!scope||scope.messageId||creator!==game.user.id||authorId(message)!==game.user.id||message.speaker?.actor!==scope.actor.id||message.flags.pf2e.context.type!=='damage-taken'||`Scene.${message.speaker?.scene}.Token.${message.speaker?.token}`!==scope.token.uuid)return;
  if(beforeCreate&&!scope.warden)return;
  const blocked=classifyNativeShieldBlock(message,{token:scope.token,shieldId:scope.receipt.shieldId,nativeBlockNonce:scope.receipt.nonce,game});
  if(beforeCreate){
   const absorbedAll=!message.flags.pf2e.appliedDamage?.shield&&nativeDamageStatement(message,scope.token,game,['ShieldAbsorbsAll']);
   const receipt=blocked===true&&wardenReceipt(message,scope.token,scope.warden,absorbedAll);
   if(receipt)message.updateSource({[`flags.${MODULE_ID}.shieldWarden`]:receipt});
   return;
  }
  if(message.actor?.uuid!==scope.actor.uuid)return;
  if(blocked===null)scope.unconfirmedMessageId=message.id;
  else{scope.messageId=message.id;scope.content=message.content;scope.blocked=blocked;}
 }
 async function applyDamage(actor,params,apply){
  const damage=typeof params.damage==='number'?params.damage:params.damage?.total,token=params.token?.document??params.token;
  if(!params.shieldBlockRequest||params.final||!Number.isFinite(damage)||damage<=0||!shieldReady(actor)||token?.actor?.uuid!==actor.uuid)return apply(params);
  const warden=shieldWardenSource(token,game);
  if(warden===false||warden&&actor.attributes.shield.itemId!==warden.shield.id){
   const message='本次由谁持盾待 GM 确认，重新指定后再应用；本次尚未扣血。';
   notify(message);throw markUnappliedDamageError(Error(message));
  }
  const tracked=game.modules?.get(AAT)?.active;
  if(!warden&&tracked)return apply(params);
  const payerToken=warden?.token??token;
  // PF2e applies chat damage to getContextualClone(), never the live document.
  const live=payerToken.actor;
  const checkSource=()=>{
   if(!warden)return;
   if(!canApplyWarden(warden,token,game.user)){
    const message='请 GM 在伤害卡上勾选盾牌格挡并应用，本次尚未扣血。';notify(message);throw Error(message);
   }
   const current=shieldWardenSource(token,game);
   if(current?.effect!==warden.effect||current.shield!==warden.shield||current.token!==payerToken)throw new UserFacingError('盾牌戒卫的来源已改变，本次尚未扣血。');
  };
  let context;try{checkSource();if(!tracked){requireReactionPermitted(live,reactionRestriction);context=shieldEncounter(live,payerToken,game);}}catch(error){throw markUnappliedDamageError(error);}
  if(!context&&!warden)return apply(params);
  if(!actor.testUserPermission?.(game.user,'OWNER'))throw new UserFacingError('无权使用这个角色的盾牌格挡。');
  const source=getRollContext(params.damage);
  const payload={damageMessageId:source?.messageId??null,rollIndex:source?.rollIndex??null,nonce:globalThis.foundry?.utils?.randomID?.(24)??globalThis.crypto.randomUUID(),actorUuid:live.uuid,tokenUuid:payerToken.uuid,shieldId:actor.attributes.shield.itemId,
   ...context?{combatId:context.combat.id,combatantId:context.combatant.id,epoch:context.epoch}:{},
   ...warden?{warden:{targetActorUuid:actor.uuid,targetTokenId:token.id,effectId:warden.effect.id}}:{}};
  let receipt;try{if(context)receipt=await shieldRpc('begin',payload);}catch(error){throw markUnappliedDamageError(error);}
  if(!receipt&&!warden)return apply(params);
  const scope={actor,token,payerToken,warden,receipt:receipt??payload};scopes.set(payload.nonce,scope);let completed=false;
  try{try{if(receipt){boundEncounter(live,payerToken,payload);requireReactionPermitted(live,reactionRestriction);}checkSource();}catch(error){throw markUnappliedDamageError(error);}const result=await apply({...params,rollOptions:new Set([...params.rollOptions??[],shieldPrefix+payload.nonce])});completed=true;
   if(!receipt)return result;
   try{await shieldRpc('finish',{...payload,messageId:scope.messageId??null,unconfirmedMessageId:scope.unconfirmedMessageId??null,content:scope.content??null,blocked:scope.blocked});}catch(error){try{onError(error)}catch{/* Native damage already completed; preserve its result. */}}
   return result;
  }
  catch(error){
   if(!receipt)throw error;
   // A thrown native call may already have applied damage. Only a captured real
   // block can commit it; absence of a card is not proof of non-execution.
   if(!completed&&scope.messageId)try{await shieldRpc('finish',{...payload,messageId:scope.messageId,content:scope.content,blocked:scope.blocked});}catch(e){try{onError(e)}catch{/* Preserve native failure. */}}
   else if(!completed&&!scope.messageId&&isUnappliedDamageError(error))try{
    // The final adapter explicitly proved it never called native damage. Restore
    // only this pending reservation, retaining a previously posted manual card.
    await shieldRpc('finish',{...payload,enteredNative:false},error);
   }catch(e){try{onError(e)}catch{/* Preserve the original pre-native failure. */}}
   else if(!completed&&!scope.messageId)try{await shieldRpc('finish',{...payload,unconfirmedMessageId:scope.unconfirmedMessageId??null});}catch(e){try{onError(e)}catch{/* Preserve the native error. */}}
   throw error;
  }finally{scopes.delete(payload.nonce);}
 }
 async function record(message,creator){
  if(!isActiveGM(game)||game.modules?.get(AAT)?.active||!message?.id||game.messages.get(message.id)!==message)return false;
  // A prepared encounter that has not started still sits in game.combats.
  if(!values(game.combats??(game.combat?[game.combat]:[])).some(combat=>combat.started))return false;
  const author=message.author??game.users.get(message.user?.id??message.user);
  if(!author||creator&&creator!==author.id&&creator!==game.users.activeGM?.id)return false;
  const pf=message.flags?.pf2e;
  // A no-roll card can still expose an owned reaction through ChatMessage.item alone.
  if(!message.rolls?.length&&!pf?.origin&&!pf?.context&&!pf?.casting&&!message.flags?.[MODULE_ID]&&!isReactionItem(message.item))return false;
  const actorId=message.speaker?.actor,actor=message.actor??(typeof actorId==='string'?await fromUuid?.(`Actor.${actorId}`):null);if(!actor?.testUserPermission?.(author,'OWNER'))return false;
  // The viewed encounter can differ on each client. Bind native card payment
  // to its actor/token's unique actual encounter and recheck it after awaits.
  const encounter=()=>{
   const token=message.speaker?.scene&&message.speaker?.token?`Scene.${message.speaker.scene}.Token.${message.speaker.token}`:null;
   const matches=values(game.combats??(game.combat?[game.combat]:[])).filter(c=>c.started&&c.turns?.some(t=>t.actor?.uuid===actor.uuid&&(!token||t.token?.uuid===token)));
   return matches.length===1?matches[0]:null;
  };
  const combat=encounter();if(!combat)return false;
  const bounded={combat,modules:game.modules,messages:game.messages,users:game.users};
  const receipt=own(message).reactionBudget,epoch=reactionEpoch(actor,bounded),current=()=>encounter()===combat&&epoch===reactionEpoch(actor,bounded);
  if(!epoch||receipt?.epoch&&receipt.epoch!==epoch&&!provenCastClaim(message,actor,game)&&!provenGlimpseReactionCard(message,actor,game)&&!provenSpiritualScarReactionCard(message,actor,game))return false;
  // Queue before resolving the item: a competing automatic reaction must wait
  // for this already-posted native reaction to be persisted first.
  return withReactionReservation(actor,game,async()=>{
   if(!isActiveGM(game)||!current())return false;
   const itemUuid=message.flags?.pf2e?.origin?.uuid,item=message.item??(typeof itemUuid==='string'?await fromUuid?.(itemUuid):null);
   if(!isActiveGM(game)||!current()||game.messages.get(message.id)!==message||!actor.testUserPermission?.(author,'OWNER'))return false;
   if(item?.actor&&item.actor.uuid!==actor.uuid)return false;
   const glimpse=provenGlimpseReactionCard(message,actor,game);
   // The native card can arrive before its paid claim has acquired messageId.
   // Unsupported actors and unavailable providers retain manual accounting.
   if(!glimpse&&glimpseSourceId(item)===GLIMPSE_SOURCES.glimpse&&handlesGlimpse(actor))return false;
   const cast=provenCastClaim(message,actor,game),scar=provenSpiritualScarReactionCard(message,actor,game),known=cast??glimpse??scar,entry=known?{type:'reaction',cost:1,slug:known.slug,msgId:message.id,claimKey:known.claimKey}:reactionData(message,item);if(!entry)return false;
   if(known&&known.epoch!==epoch){
    // Keep the current combatant ledger untouched, even when it already has a
    // different reaction. Stamp only this verified card for duplicate delivery.
    if(receipt?.epoch===known.epoch)return false;
    if(!isActiveGM(game))return false;
    await message.update({[`flags.${MODULE_ID}.reactionBudget`]:{epoch:known.epoch,actorUuid:actor.uuid,combatantId:combatantFor(actor,bounded)?.id}});
    return true;
   }
   const combatant=combatantFor(actor,bounded),previous=own(combatant).reactionBudget,entries=previous?.epoch===epoch?[...previous.entries??[]]:[],index=entries.findIndex(e=>e.msgId===entry.msgId||(glimpse??scar)&&e.claimKey===(glimpse??scar).claimKey);
   if(index>=0){const updated={...entries[index],...entry};if(JSON.stringify(entries[index])===JSON.stringify(updated))return false;entries[index]=updated;}else entries.push(entry);
   if(!isActiveGM(game)||!current())return false;
   await combatant.update({[`flags.${MODULE_ID}.reactionBudget`]:{epoch,entries}});
   if(!receipt&&isActiveGM(game))await message.update({[`flags.${MODULE_ID}.reactionBudget`]:{epoch,actorUuid:actor.uuid,combatantId:combatant.id}});
   return true;
  });
 }
 function reviewRows(actor,token){
  if(!isActiveGM(game))throw Error('只有当前主 GM 可以核对反应账本。');
  const context=shieldEncounter(actor,token,game);
  if(!context)throw new UserFacingError('角色当前没有对应的遭遇。');
  const audit=[],bounded={combat:context.combat,modules:game.modules,messages:game.messages,users:game.users};
  const slots=reactionSlots(actor,bounded,{current:context.epoch,combatant:context.combatant,audit});
  return {...context,audit,slots};
 }
 async function correct(actor,token,epoch,selected,cost){
  return withReactionReservation(actor,game,async()=>{
   const context=reviewRows(actor,token),row=context.audit.find(row=>row.unique&&row.key===selected.key);
   if(context.epoch!==epoch||!row||row.cost!==selected.cost||row.shield?.state!==selected.shield?.state||row.shield?.needsReview!==selected.shield?.needsReview)throw new UserFacingError('反应或回合已改变，请重新打开账本。');
   const {combatant}=context;
   if(row.shield){
    if(!(row.shield.state==='used'||row.shield.needsReview)||![0,1].includes(cost))throw Error('这次格挡尚待实际伤害回执。');
    const ledger=own(combatant).reactionBudget,entries=[...ledger.entries],index=entries.findIndex(e=>e.shield?.nonce===row.shield.nonce);
    if(index<0)throw Error('原格挡预留已改变。');
    let changes={};
    if(cost===1)entries[index]={...entries[index],shield:{...row.shield,state:'used',gmDecision:true}};
    else{
     if(row.shield.sourceCardId){const restored={...entries[index]};delete restored.shield;entries[index]=restored;}else entries.splice(index,1);
     const stillSpent=slotsFor(actor,context,entries).some(slot=>slot.kind===row.shield.resourceSlot&&slot.spent);
     changes=await reactionResources.release(combatant,row.shield.reaction,{stillSpent});
    }
    if(reviewRows(actor,token).epoch!==epoch||own(combatant).reactionBudget!==ledger)throw Error('格挡回执在核对期间发生变化。');
    const state=cost?'used':row.shield.sourceCardId?'prepaid':'released';
    return persist(combatant,{epoch,entries},{...changes,...outcomeChanges(combatant,row.shield,state,row.shield.messageId??null,true)});
   }
   if(!row.editable||!Number.isSafeInteger(cost)||cost<0||cost>context.slots.length)throw new UserFacingError('手工次数超出这次反应的可用范围。');
   const previous=own(combatant).reactionCorrections,rows=previous?.epoch===epoch?previous.rows.filter(record=>record.key!==row.key):[];
   return combatant.update({[`flags.${MODULE_ID}.reactionCorrections`]:{epoch,rows:[...rows,{key:row.key,cost}]}});
  });
 }
 const slotLabel=kind=>kind==='generic'?'普通反应':kind==='quick-shield-block'?'快速盾牌格挡专用反应':kind;
 const stateLabel=claim=>claim.state==='used'?(claim.gmDecision?'GM 已确认':'已确认'):claim.needsReview?'待 GM 确认':claim.state==='released'?'本次预留已释放':claim.state==='prepaid'?'本次未格挡，专长卡上的反应仍算已用':'已预留，等待格挡结果';
 async function showReview(actor,token){
  const {audit,epoch,slots}=reviewRows(actor,token);
  const section=document.createElement('section'),select=document.createElement('select');select.name='entry';
  for(const [index,row] of audit.entries()){
   const line=document.createElement('p'),message=game.messages.get(row.msgId);
   const name=row.slug==='shield-block'?'盾牌格挡':message?.item?.name??row.slug??'反应';
   line.textContent=`${name} · ${row.shield?stateLabel(row.shield):row.adjusted?'GM 已校正':row.estimated?'保守估算':'已记录'} · ${row.cost} 次 · ${row.spent.map(slotLabel).join('、')||'未占槽位'}`;
   section.append(line);
   if(row.unique&&(row.editable||row.shield&&(row.shield.state==='used'||row.shield.needsReview))){
    const option=document.createElement('option');option.value=String(index);option.textContent=line.textContent;select.append(option);
   }
  }
  if(!audit.length)section.textContent='本回合尚无已记录的反应。';
  const buttons=[{action:'close',label:'关闭',callback:()=>null}];
  if(select.childElementCount){
   const label=document.createElement('label');label.textContent='校正一笔反应';label.append(select);section.append(label);
   const input=document.createElement('input');input.type='number';input.name='cost';input.min='0';input.max=String(slots.length);input.value='1';input.step='1';
   const amount=document.createElement('label');amount.textContent='实际次数（格挡填 1 确认，填 0 释放这次预留）';amount.append(input);section.append(amount);
   buttons.push({action:'save',label:'按实际次数校正',callback:(_event,button)=>{const data=new FormData(button.form);return {row:audit[Number(data.get('entry'))],cost:Number(data.get('cost'))}}});
  }
  const decision=await globalThis.foundry.applications.api.DialogV2.wait({window:{title:'本回合反应账本'},content:section.outerHTML,buttons,rejectClose:false});
  if(decision?.row)await correct(actor,token,epoch,decision.row,decision.cost);
 }
 function renderSheet(app,html){
  const actor=app.actor,root=html?.[0]??html;
  if(!actor||!isActiveGM(game)||!root?.querySelector||root.querySelector('[data-tpa-reaction-budget]'))return;
  const targets=values(game.combats??(game.combat?[game.combat]:[])).filter(c=>c.started).flatMap(combat=>values(combat.turns).filter(t=>t.actor?.uuid===actor.uuid));
  for(const combatant of targets){
   const button=root.ownerDocument.createElement('button');button.dataset.tpaReactionBudget='';button.type='button';
   button.textContent=targets.length>1?`反应账本 · ${combatant.token?.name??combatant.name}`:'本回合反应账本';
   button.addEventListener('click',()=>showReview(actor,combatant.token).catch(onError));
   (root.querySelector('.tab.actions[data-tab="actions"],section[data-tab="actions"]')??root).append(button);
  }
 }
 function renderReceipt(message,html){
  const root=html?.[0]??html;
  if(!root?.querySelector||message.visible===false||message.isContentVisible===false)return;
  const options=message.flags?.pf2e?.context?.options??[];
  if(!message.isDamageRoll&&!options.some(o=>typeof o==='string'&&o.startsWith(shieldPrefix)))return;
  for(const combat of values(game.combats??(game.combat?[game.combat]:[])))for(const combatant of values(combat.turns)){
   if(!combatant.actor?.testUserPermission?.(game.user,'OWNER'))continue;
   const flags=own(combatant),claims=new Map();
   for(const row of flags.shieldReactionOutcomes??[])claims.set(row.nonce,row);
   for(const e of flags.reactionBudget?.entries??[])if(e.shield)claims.set(e.shield.nonce,e.shield);
   for(const claim of claims.values()){
    if(claim.warden)continue;
    if(!(message.isDamageRoll&&claim.damageMessageId===message.id||options.includes(shieldPrefix+claim.nonce)))continue;
    const line=root.ownerDocument.createElement('p');line.textContent=`${combatant.token?.name??combatant.actor.name} · ${slotLabel(claim.resourceSlot)} · ${stateLabel(claim)}${claim.sourceCardId?'（反应已在专长卡上用掉）':''}`;
    (root.querySelector('.message-content')??root).append(line);
   }
  }
 }
 const refreshCards=(combatant,changes)=>{
  if(!(changes.flags?.[MODULE_ID]?.reactionBudget||Object.hasOwn(changes,`flags.${MODULE_ID}.reactionBudget`)))return;
  const ids=new Set();
  const flags=own(combatant),recent=flags.shieldReactionOutcomes?.at(-1);
  for(const claim of [recent,...(flags.reactionBudget?.entries??[]).map(e=>e.shield)])if(claim){ids.add(claim.damageMessageId);ids.add(claim.messageId);}
  for(const id of ids){const message=id&&game.messages.get(id);if(message)Promise.resolve(globalThis.ui?.chat?.updateMessage?.(message,{notify:false})).catch(onError);}
 };
  function register({Hooks,socket:socketApi}={}){
   socket=socketApi;
   if(socket)for(const method of ['begin','finish'])socket.register(`reaction-budget:shield-${method}`,async function(payload){try{return {ok:true,value:await (method==='begin'?beginShield:finishShield)(payload,game.users.get(this.socketdata.userId))}}catch(error){return failedReply(error)}});
   const onCreate=(message,_options,userId)=>{captureShield(message,userId);record(message,userId).catch(onError);};
   const onPreCreate=(message,_data,_options,userId)=>{if(scopes.size)captureShield(message,userId,true);};
  const onUpdate=(message,changes,_options,userId)=>{if(['reactionChecks','glimpseUse'].some(key=>changes.flags?.[MODULE_ID]?.[key]||Object.keys(changes).some(k=>k.startsWith(`flags.${MODULE_ID}.${key}`))))record(message,userId).catch(onError);};
  const ids=[['preCreateChatMessage',onPreCreate],['createChatMessage',onCreate],['updateChatMessage',onUpdate],['renderChatMessageHTML',renderReceipt],['updateCombatant',refreshCards],
   ...['renderActorSheetPF2e','renderCharacterSheetPF2e','renderActorSheetV2'].map(name=>[name,renderSheet])].map(([name,fn])=>[name,Hooks.on(name,fn)]);
  return()=>{for(const[name,id]of ids)Hooks.off(name,id);};
 }
  return {record,register,applyDamage,reviewRows,correct,needsDamage:(actor,params)=>!!params?.shieldBlockRequest&&!params.final&&shieldReady(actor),available:actor=>genericReactionAvailable(actor,game,{reactionRestriction})};
}
export function registerReactionBudget({Hooks,...options}){return createReactionBudget(options).register({Hooks});}
