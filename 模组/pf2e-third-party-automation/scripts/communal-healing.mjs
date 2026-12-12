import {MODULE_ID as ID} from './rules.mjs';
import {getSourceId,isActiveGM,publicTargetName,showNativeChoice} from './native-context.mjs';
import {getNativeCastEvents} from './amp-cast-events.mjs';
import {registerAvDamageSnapshot} from './av-damage-snapshot.mjs';
import {isSuppressedItem} from './exploration/capabilities.mjs';
import {SerialActions,requireOwner} from './runtime.mjs';
import {COMMUNAL_HEALING_WORLDS,worldFeatureEnabled} from './world-gates.mjs';
import {AlreadyHandledError,UserFacingError} from './errors.mjs';
import {canReadCard,canSeeToken,cardButtons,cardStatusElement} from './card-markup.mjs';

const HEAL='Compendium.pf2e.spells-srd.Item.rfZpqmj0AIIdkVIs',FEAT='Compendium.pf2e.feats-srd.Item.yExxOkHN1PN37hUa';
export {FEAT as COMMUNAL_HEALING_SOURCE};
const TAG=`${ID}:communal-healing:cast:`,PATH=`flags.${ID}.communalHealing`;
const CHOICES='communal-healing:choices',APPLY='communal-healing:apply';
// 0.12.2 pushed its window from `choosing`; such a card never reached the healing call.
const OPEN=new Set(['ready','choosing']);
const taggedCast=context=>{const tags=context?.options?.filter?.(o=>typeof o==='string'&&o.startsWith(TAG))??[];return tags.length===1?tags[0].slice(TAG.length):null;};
const rollCastId=message=>message?.flags?.pf2e?.context?.type==='damage-roll'?taggedCast(message.flags.pf2e.context):null;
const values=c=>Array.from(c?.values?.()??c??[]),author=m=>m?.author?.id??m?.user?.id??m?.user;
const feature=a=>values(a?.items).find(i=>i.type==='feat'&&getSourceId(i)===FEAT&&!isSuppressedItem(i));
const isHeal=item=>item?.type==='spell'&&getSourceId(item)===HEAL;
const living=a=>a?.modeOfBeing==='living'&&a.isDead!==true&&a.system?.attributes?.hp?.negativeHealing!==true;
function fullHealth(actor){
 const hp=actor.hitPoints??actor.system?.attributes?.hp;
 return Number.isFinite(hp?.value)&&Number.isFinite(hp.max)&&hp.value>=Math.max(0,hp.max-(hp.unrecoverable??0));
}
const single=i=>['1','2'].includes(String(i?.system?.time?.value))&&!i.system.area;

export function createCommunalHealing({game,fromUuid=globalThis.fromUuid,show=showNativeChoice,refresh=message=>globalThis.ui?.chat?.updateMessage(message,{notify:false}),onError=error=>console.error(ID,error),castEvents=getNativeCastEvents({game,fromUuid})}={}){
 const queue=new SerialActions(),rolling=new WeakMap(),picking=new Set();let installed=false,socket;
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
  const castId=taggedCast(context);if(!castId)return null;
  const source=sourceContext(game.messages.get(castId));if(!source)return null;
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
   // The feat names a willing creature, so hostile tokens (CONST.TOKEN_DISPOSITIONS.HOSTILE) are not offered.
   if(!living(actor)||seen.has(actor.uuid)||token.disposition===-1||token.hidden&&!context.user.isGM&&!actor.testUserPermission(context.user,'OWNER'))continue;
   seen.add(actor.uuid);result.push(token);
  }
  return result;
 }
 async function settle(message){
  if(!isActiveGM(game))return;
  const initial=healingSource(message);if(!initial)return;
  return queue.run(`${initial.actor.uuid}:${initial.castId}`,async()=>{
   const context=healingSource(message);if(!context||!isActiveGM(game))return;
   const previous=context.message.flags?.[ID]?.communalHealing;
   // An unclaimed offer whose primary healing was undone moves to this later result of the same cast.
   if(previous&&(!OPEN.has(previous.status)||healingSource(game.messages.get(previous.resultMessageId))))return;
   // A nativeCast receipt is required before ensurePaid: a display card must
   // never enter the helper's separate chat-payment path.
   await castEvents.ensurePaid({actor:context.actor,item:context.item,message:context.message,user:context.user});
   if(!feature(context.actor))return;
   await context.message.update({[PATH]:{castId:context.castId,resultMessageId:message.id,primaryUuid:context.primary.uuid,rank:context.rank,status:'ready'}});
  });
 }
 /** The open offer on a cast card, rechecked for the user answering it; candidates are listed for that user. */
 function offer(cast,user){
  if(!isActiveGM(game))throw Error('共享治疗必须由当前主GM结算。');
  const state=cast?.flags?.[ID]?.communalHealing;
  if(!state)throw Error('这张卡没有共享治疗。');
  if(!OPEN.has(state.status))throw new AlreadyHandledError('这次共享治疗已经结算。');
  const context=healingSource(game.messages.get(state.resultMessageId));
  if(context?.message!==cast||context.castId!==state.castId||context.rank!==state.rank||context.primary.uuid!==state.primaryUuid){
   const caster=cast.item?.actor;
   throw new UserFacingError(caster&&!feature(caster)?'施法者现在没有可用的共享治疗专长。':'这次治疗术的治疗已撤销或改变，不能再结算共享治疗。');
  }
  requireOwner(context.actor,user);
  return {...context,user,state};
 }
 function withOffer(cast,user,fn){
  const initial=offer(cast,user);
  return queue.run(`${initial.actor.uuid}:${initial.castId}`,()=>fn(offer(cast,user)));
 }
 const recipientChoices=(cast,user)=>withOffer(cast,user,async context=>{
  const targets=candidates(context),injured=[],full=[];
  if(!targets.length)throw new UserFacingError('场景里没有可以选的第二人。');
  for(const token of targets){
   const name=publicTargetName(token,{game,user});
   const label=token.actor.uuid===context.actor.uuid?`${name}（施法者）`:name;
   (fullHealth(token.actor)?full:injured).push({value:token.uuid,label});
  }
  return {title:`共享治疗 · 恢复 ${context.rank} HP`,choices:injured.concat(full)};
 });
 const apply=(cast,user,targetUuid)=>withOffer(cast,user,async context=>{
  const {message,state}=context,target=candidates(context).find(token=>token.uuid===targetUuid);
  if(!target)throw new UserFacingError('共享治疗所选受益人无效或已改变。');
  const application={...state,targetUuid,status:fullHealth(target.actor)?'full':'applying'};
  await message.update({[PATH]:application});
  if(application.status==='full')return;
  try{
   const feat=feature(context.actor);
   if(!feat)return await message.update({[PATH]:{...application,status:'cancelled'}});
   if(fullHealth(target.actor))return await message.update({[PATH]:{...application,status:'full'}});
   // final keeps this fixed-rank benefit from rolling receiver bonus dice.
   await target.actor.applyDamage({damage:-context.rank,token:target,item:feat,final:true,skipIWR:true,rollOptions:new Set(['item:slug:communal-healing','item:trait:healing','item:trait:vitality'])});
   await message.update({[PATH]:{...application,status:'applied'}});
  }catch(error){
   await message.update({[PATH]:{...application,status:'uncertain'}});
   throw error;
  }
 });
 const handlers={[CHOICES]:({messageId},user)=>recipientChoices(game.messages.get(messageId),user),[APPLY]:({messageId,targetUuid},user)=>apply(game.messages.get(messageId),user,targetUuid)};
 function askGM(name,payload){
  if(isActiveGM(game))return handlers[name](payload,game.user);
  const gm=game.users.activeGM;
  if(!gm||!socket)throw new UserFacingError('需要在线 GM 才能结算共享治疗。');
  return socket.executeAsUser(name,gm.id,payload);
 }
 /** The window opens on the clicking user's own screen; closing it leaves the offer open. */
 async function pick(cast){
  if(picking.has(cast.id))return;
  picking.add(cast.id);
  try{
   const {title,choices}=await askGM(CHOICES,{messageId:cast.id});
   const targetUuid=await show({title,mode:'communalHealing',choices});
   if(targetUuid)await askGM(APPLY,{messageId:cast.id,targetUuid});
  }finally{picking.delete(cast.id);}
 }
 function tokenAt(uuid){
  const [,sceneId,,tokenId]=String(uuid).split('.');
  return game.scenes.get(sceneId)?.tokens.get(tokenId);
 }
 function statusBlock(cast,state,doc){
  if(OPEN.has(state.status)){
   // PF2e does not hide owner buttons on damage cards.
   if(!cast.actor?.testUserPermission?.(game.user,'OWNER'))return null;
   return cardButtons(doc,[{label:`共享治疗：选第二人（+${state.rank} HP）`,owner:true,onClick:(event,button)=>{
    event.preventDefault();event.stopPropagation();button.disabled=true;
    return pick(cast).catch(onError).finally(()=>{button.disabled=false;});
   }}]);
  }
  const token=tokenAt(state.targetUuid);
  if(!game.user.isGM&&!canSeeToken(token,game.user)&&!token?.actor?.testUserPermission?.(game.user,'OWNER')){
   const text={applying:'处理中。',applied:'已处理。',full:'已处理。',cancelled:'已取消。',uncertain:'请 GM 核对结果。'}[state.status];
   return text?cardStatusElement(doc,[{label:'共享治疗',text}]):null;
  }
  const name=publicTargetName(token,{game}),hp=`${state.rank} HP`;
  const lines={
   applying:[{label:'共享治疗',text:`正在为 ${name} 应用 ${hp} 治疗。`}],
   applied:[{label:'共享治疗',text:`已为 ${name} 应用 ${hp} 治疗。`}],
   full:[{label:'共享治疗',text:`${name} 已满血，没有恢复。`}],
   cancelled:[{label:'共享治疗',text:'已取消。'}],
   uncertain:[{label:'共享治疗',text:`未确认是否已为 ${name} 应用 ${hp} 治疗。`},{label:'下一步（GM）',text:'核对治疗记录和 HP，确认未应用再手动治疗。'}],
  }[state.status];
  return lines?cardStatusElement(doc,lines):null;
 }
 /** The offer is stored on the cast but displayed on the roll. Both cards must be readable. */
 function render(message,html){
  const castId=rollCastId(message);if(!castId||!enabled()||!canReadCard(message,game.user))return;
  const cast=game.messages.get(castId);
  if(!canReadCard(cast,game.user))return;
  const state=cast.flags?.[ID]?.communalHealing,content=(html?.[0]??html)?.querySelector?.('.message-content');
  if(!state||!content)return;
  const block=statusBlock(cast,state,content.ownerDocument);
  if(block){block.dataset.tpaCommunalHealing='';content.append(block);}
 }
 function refreshRolls(message,changes){
  if(changes?.flags?.[ID]?.communalHealing===undefined)return;
  for(const card of values(game.messages))if(card.logged&&rollCastId(card)===message.id)refresh(card);
 }
 function register({Hooks=globalThis.Hooks,libWrapper=globalThis.libWrapper,socket:api}={}){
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
  socket=api;
  for(const [name,handler] of Object.entries(handlers))socket?.register(name,async function(payload){return handler(payload,game.users.get(this.socketdata.userId));});
  const hooks=[['createChatMessage',message=>settle(message).catch(onError)],['renderChatMessageHTML',render],['updateChatMessage',refreshRolls]].map(([name,fn])=>[name,Hooks.on(name,fn)]);
  // The chat log draws its latest cards before ready, without the render hook: redraw the roll cards whose offer is still open.
  for(const card of values(game.messages))if(card.logged&&OPEN.has(game.messages.get(rollCastId(card))?.flags?.[ID]?.communalHealing?.status))Promise.resolve(refresh(card)).catch(onError);
  return()=>{installed=false;for(const [name,id] of hooks)Hooks.off(name,id);unregisterRoll();libWrapper.unregister(ID,damagePath);};
 }
 return {register};
}
