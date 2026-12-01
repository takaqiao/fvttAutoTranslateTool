import {MODULE_ID} from './rules.mjs';
import {isActiveGM} from './native-context.mjs';
import {SerialActions} from './runtime.mjs';
import {cardStatusElement} from './card-markup.mjs';
import {UserFacingError,failedReply,replyError} from './errors.mjs';

const UNDO_BUTTON='button[data-action="revertDamage"]';
const SOCKET_REVERT='damage-undo:revert';

export function askGMToRevert(root){
 if(root.querySelector('[data-tpa-damage-undo]'))return;
 const line=cardStatusElement(root.ownerDocument,[{text:'请 GM 撤销。'}]);
 line.dataset.tpaDamageUndo='';root.append(line);
}

/** The same edits PF2e's revertDamage makes to the rendered card, applied to the stored content. */
export function revertedDamageContent(content,parse=html=>new DOMParser().parseFromString(html,'text/html')){
 const doc=parse(content);
 doc.querySelector('span.statements')?.classList.add('reverted');
 doc.querySelector(UNDO_BUTTON)?.remove();
 return doc.body.innerHTML;
}

/**
 * Players who own the damaged actor keep PF2e's Undo button; their click is
 * carried out by the active GM, who can always mark the card as reverted.
 */
export function createDamageUndo({game,fromUuidSync=uuid=>globalThis.fromUuidSync(uuid),parseContent,
 info=message=>globalThis.ui.notifications.info(message),warn=message=>globalThis.ui.notifications.warn(message),
 onError=error=>console.error(MODULE_ID,'damage-undo',error)}={}){
 const queue=new SerialActions(),started=new Set(),inFlight=new Set();let socket;
 const available=()=>!!socket&&!!game.users.activeGM;

 function revert(messageId,user){
  if(!isActiveGM(game))throw Error('撤销必须由当前主GM执行。');
  return queue.run(messageId,async()=>{
   const message=game.messages.get(messageId),pf=message?.flags?.pf2e,applied=pf?.appliedDamage;
   if(pf?.context?.type!=='damage-taken'||!applied)throw Error('找不到这次伤害的回执。');
   const actor=fromUuidSync(applied.uuid);
   if(typeof actor?.undoDamage!=='function')throw new UserFacingError('找不到这次伤害的角色。');
   if(!user||!actor.testUserPermission(user,'OWNER'))throw Error('请求者不是该角色的拥有者。');
   if(applied.isReverted||started.has(messageId))return {reverted:false};
   const content=revertedDamageContent(message.content,parseContent);
   // Once undoDamage has run, another run would heal again even if the card write below fails.
   started.add(messageId);
   await actor.undoDamage(applied);
   await message.update({'flags.pf2e.appliedDamage.isReverted':true,content});
   return {reverted:true,actor:actor.name,isHealing:applied.isHealing===true};
  });
 }

 async function request(messageId,button){
  if(inFlight.has(messageId))return;
  inFlight.add(messageId);button.disabled=true;
  try{
   const result=await socket.executeAsUser(SOCKET_REVERT,game.users.activeGM.id,messageId);
   if(!result?.ok)throw replyError(result,'主GM没有返回撤销结果。');
   const {reverted,actor,isHealing}=result.value;
   info(reverted?game.i18n.format(`PF2E.RevertDamage.${isHealing?'Healing':'Damage'}Message`,{actor}):'这次伤害已经撤销。');
  }catch(error){
   // The button stays disabled: the GM may have restored HP before the failure.
   onError(error);warn('撤销没有完成，请 GM 在那张伤害卡上撤销。');
  }finally{inFlight.delete(messageId)}
 }

 /** Call only for a non-GM owner whose rendered card keeps the native button. */
 function bind(message,root){
  // Capture on the card runs before ChatLog's delegated revertDamage action.
  root.addEventListener('click',event=>{
   const button=event.target?.closest?.(UNDO_BUTTON);
   if(!button||game.user.isGM)return;
   if(!available()&&message.canUserModify?.(game.user,'update'))return;
   event.preventDefault();event.stopPropagation();
   if(available())return request(message.id,button);
   button.remove();askGMToRevert(root);warn('撤销没有完成，请 GM 在那张伤害卡上撤销。');
  },{capture:true});
 }

 function register({socket:api}={}){
  socket=api;
  socket?.register(SOCKET_REVERT,async function(messageId){
   try{return {ok:true,value:await revert(messageId,game.users.get(this.socketdata.userId))}}
   catch(error){onError(error);return failedReply(error)}
  });
 }

 return {register,available,bind};
}
