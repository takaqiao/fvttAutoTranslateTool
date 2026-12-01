import {MODULE_ID as ID} from './rules.mjs';
import {getSourceId,isActiveGM,publicTargetName} from './native-context.mjs';
import {getNativeCastEvents} from './amp-cast-events.mjs';
import {registerAvDamageSnapshot} from './av-damage-snapshot.mjs';
import {isSuppressedItem} from './exploration/capabilities.mjs';
import {SerialActions} from './runtime.mjs';
import {COMMUNAL_HEALING_WORLDS,worldFeatureEnabled} from './world-gates.mjs';
import {UserFacingError} from './errors.mjs';

const HEAL='Compendium.pf2e.spells-srd.Item.rfZpqmj0AIIdkVIs',FEAT='Compendium.pf2e.feats-srd.Item.yExxOkHN1PN37hUa';
export {FEAT as COMMUNAL_HEALING_SOURCE};
const TAG=`${ID}:communal-healing:cast:`,PATH=`flags.${ID}.communalHealing`;
const values=c=>Array.from(c?.values?.()??c??[]),author=m=>m?.author?.id??m?.user?.id??m?.user;
const feature=a=>values(a?.items).find(i=>i.type==='feat'&&getSourceId(i)===FEAT&&!isSuppressedItem(i));
const isHeal=item=>item?.type==='spell'&&getSourceId(item)===HEAL;
const living=a=>a?.modeOfBeing==='living'&&a.isDead!==true&&a.system?.attributes?.hp?.negativeHealing!==true;
function fullHealth(actor){
 const hp=actor.hitPoints??actor.system?.attributes?.hp;
 return Number.isFinite(hp?.value)&&Number.isFinite(hp.max)&&hp.value>=Math.max(0,hp.max-(hp.unrecoverable??0));
}
const single=i=>['1','2'].includes(String(i?.system?.time?.value))&&!i.system.area;

export function createCommunalHealing({game,fromUuid=globalThis.fromUuid,choose,onError=error=>console.error(ID,error),castEvents=getNativeCastEvents({game,fromUuid})}={}){
 const queue=new SerialActions(),rolling=new WeakMap();let installed=false;
 const enabled=()=>installed&&worldFeatureEnabled(game,COMMUNAL_HEALING_WORLDS);
 const matches=item=>isHeal(item)&&enabled()&&!!feature(item.actor);
 function sourceContext(message){
  if(!enabled()||!message||game.messages.get(message.id)!==message||message.rolls?.length)return null;
  const proof=message.flags?.[ID]?.nativeCast,input=message.flags?.[ID]?.nativeCastInput,origin=message.flags?.pf2e?.origin;
  // ChatMessagePF2e#item rebuilds the spell on every read; only a TPA cast card can qualify.
  if(message.flags?.[ID]?.communalHealingEligible===false||!proof?.id)return null;
  const item=message.item,actor=item?.actor;
  if(!matches(item)||proof.actorUuid!==actor.uuid||proof.itemUuid!==item.uuid||proof.userId!==author(message)||origin?.uuid!==item.uuid)return null;
  const user=game.users.get(proof.userId),receipt=actor.flags?.[ID]?.nativeCasts?.find(r=>r.id===proof.id);
  if(!user||!actor.testUserPermission(user,'OWNER')||!receipt||!['paid','used'].includes(receipt.state)||receipt.userId!==user.id||receipt.itemUuid!==item.uuid||receipt.messageId&&receipt.messageId!==message.id)return null;
  const rank=input?.rank;
  if(!Number.isInteger(rank)||rank<1||rank>10||receipt.rank!==rank||origin.castRank!==rank)return null;
  return {message,item,actor,user,rank,castId:proof.id};
 }
 function rollSource(item,event){
  if(!matches(item))return null;
  const node=event?.target?.closest?.('[data-message-id]')??event?.currentTarget?.closest?.('[data-message-id]');
  const context=sourceContext(game.messages.get(node?.dataset?.messageId));
  return context&&item.uuid===context.item.uuid&&item.rank===context.rank?context:null;
 }
 function healingSource(message){
  if(!enabled()||game.messages.get(message?.id)!==message)return null;
  const pf=message.flags?.pf2e,context=pf?.context,applied=pf?.appliedDamage;
  if(context?.type!=='damage-taken'||!context.domains?.includes('healing-received')||applied?.isReverted||applied&&applied.isHealing!==true)return null;
  const tags=context.options?.filter(o=>typeof o==='string'&&o.startsWith(TAG))??[];
  if(tags.length!==1)return null;
  const source=sourceContext(game.messages.get(tags[0].slice(TAG.length)));if(!source)return null;
  const item=message.item;
  if(!single(item)||getSourceId(item)!==HEAL||pf.origin?.uuid!==source.item.uuid||pf.origin.castRank!==source.rank)return null;
  const scene=game.scenes.get(message.speaker?.scene),token=scene?.tokens.get(message.speaker?.token),primary=token?.actor;
  if(!primary||message.speaker.actor!==primary.id||!living(primary)||applied&&applied.uuid!==primary.uuid)return null;
  return {...source,result:message,scene,primary};
 }
 function candidates(context){
  const seen=new Set([context.primary.uuid]),result=[];
  for(const token of values(context.scene.tokens)){
   const actor=token.actor;
   if(!living(actor)||seen.has(actor.uuid)||token.hidden&&!context.user.isGM&&!actor.testUserPermission(context.user,'OWNER'))continue;
   seen.add(actor.uuid);result.push(token);
  }
  return result;
 }
 async function settle(message){
  if(!isActiveGM(game))return;
  const initial=healingSource(message);if(!initial)return;
  return queue.run(`${initial.actor.uuid}:${initial.castId}`,async()=>{
   const context=healingSource(message);if(!context||!isActiveGM(game)||context.message.flags?.[ID]?.communalHealing)return;
   const gmId=game.user.id;
   // A nativeCast receipt is required before ensurePaid: a display card must
   // never enter the helper's separate chat-payment path.
   await castEvents.ensurePaid({actor:context.actor,item:context.item,message:context.message,user:context.user});
   if(!feature(context.actor))return;
   const state={castId:context.castId,resultMessageId:message.id,primaryUuid:context.primary.uuid,rank:context.rank,status:'choosing'};
   const cancel=()=>context.message.update({[PATH]:{...state,status:'cancelled'}});
   await context.message.update({[PATH]:state});
   try{
    if(!feature(context.actor))return await cancel();
    const targets=candidates(context),injured=[],full=[];
    for(const token of targets){
     const list=fullHealth(token.actor)?full:injured;
     list.push({value:token.uuid,label:publicTargetName(token,{game,user:context.user})});
    }
    const selected=targets.length&&await choose({actor:context.actor,user:context.user,title:`共享治疗 · 恢复 ${context.rank} HP`,mode:'communalHealing',choices:injured.concat(full)});
    if(!enabled()||!isActiveGM(game)||game.user.id!==gmId)throw Error('共享治疗结算期间主GM或功能状态已改变。');
    if(!selected){await context.message.update({[PATH]:{...state,status:'declined'}});return;}
    const target=targets.find(t=>t.uuid===selected),current=healingSource(message);
    if(!current&&!feature(context.actor))return await cancel();
    if(!current||!target||current.scene.tokens.get(target.id)!==target||!candidates(current).includes(target))throw new UserFacingError('共享治疗所选受益人无效或已改变。');
    const application={...state,targetUuid:target.uuid,status:fullHealth(target.actor)?'full':'applying'};
    await context.message.update({[PATH]:application});
    if(application.status==='full')return;
    const feat=feature(context.actor);
    if(!feat)return await cancel();
    if(fullHealth(target.actor))return await context.message.update({[PATH]:{...application,status:'full'}});
    // final keeps this fixed-rank benefit from rolling receiver bonus dice.
    await target.actor.applyDamage({damage:-context.rank,token:target,item:feat,final:true,skipIWR:true,rollOptions:new Set(['item:slug:communal-healing','item:trait:healing','item:trait:vitality'])});
    await context.message.update({[PATH]:{...application,status:'applied'}});
   }catch(error){
    const current=context.message.flags?.[ID]?.communalHealing;
    await context.message.update({[PATH]:{...current,status:current?.status==='applying'?'uncertain':'cancelled'}});
    throw error;
   }
  });
 }
 function register({Hooks=globalThis.Hooks,libWrapper=globalThis.libWrapper}={}){
  if(installed||!worldFeatureEnabled(game,COMMUNAL_HEALING_WORLDS))return()=>{};installed=true;
  castEvents.addMatcher(matches);
  // Losing a secondary benefit in the cast queue must not block Heal itself.
  castEvents.addCapture('communalHealingEligible',item=>isHeal(item)&&enabled()?!!feature(item.actor):undefined,{recheck:false});
  const damagePath='CONFIG.PF2E.Item.documentClasses.spell.prototype.getDamage';
  const unregisterRoll=registerAvDamageSnapshot({game,libWrapper,interceptRollDamage:async function(wrapped,event,...args){
   const context=rollSource(this,event);if(!context)return wrapped(event,...args);
   rolling.set(this,context);
   try{return await wrapped(event,...args);}finally{if(rolling.get(this)===context)rolling.delete(this);}
  }});
  libWrapper.register(ID,damagePath,async function(wrapped,...args){
   const context=rolling.get(this),result=await wrapped(...args);
   if(context&&single(this)&&sourceContext(context.message)&&result?.context?.options instanceof Set)result.context.options.add(TAG+context.message.id);
   return result;
  },'WRAPPER');
  const hook=Hooks.on('createChatMessage',message=>settle(message).catch(onError));
  return()=>{installed=false;Hooks.off('createChatMessage',hook);unregisterRoll();libWrapper.unregister(ID,damagePath);};
 }
 return {register};
}
