import {glimpseClaims} from './glimpse-source.mjs';
import {MODULE_ID} from './rules.mjs';

const paidStatus={
 paid:'已扣普通反应，等待应用伤害。',
 native:'已扣普通反应，正在读取伤害结果。',
 followup:'已扣普通反应，正在施加力竭。',
 done:'已扣普通反应，本次结算完成。',
 refunded:'本次反应已退回，伤害尚未应用。',
 uncertain:'已扣普通反应，伤害结果和敌方状态待 GM 确认。'
};
const waitingStatus={
 champion:'决定是否使用反应',enemy:'选择忏悔或抗拒',
 declined:'神卫未使用，伤害照常结算。',
 stopped:'选择中断。反应和伤害卡待 GM 确认。',
 canceled:'敌方尚未决定，未扣反应，伤害尚未应用。可在伤害卡上重新申请。',
 combined:'合并多击由 GM 按各次伤害裁定，未自动扣反应。',
 unsupported:'本次伤害来源不支持自动反应，待 GM 确认。未自动扣反应。'
};

function canRead(message,user){
 if(!message||!user?.active)return false;
 if(message.whisper?.length)return message.whisper.includes(user.id)||!message.blind&&message.author?.id===user.id;
 return !message.blind;
}

/** Waiting belongs to the live decision. Paid and refunded states come from the encounter ledger. */
export function createGlimpseStatus({game,manualNote,onError}){
 const waiting=new Map(),claimsByMessage=new Map();
 let byCombatant=new WeakMap();
 const refresh=id=>{
  const message=game.messages.get(id);
  if(message?.isContentVisible===true)Promise.resolve().then(()=>globalThis.ui?.chat?.updateMessage?.(message,{notify:false})).catch(onError);
 };
 function receive(note){
  const message=game.messages.get(note.messageId);
  if(!message?.isDamageRoll||!canRead(message,game.user)||!Object.hasOwn(waitingStatus,note.stage))return;
  if(!waiting.has(message.id))waiting.set(message.id,new Map());
  waiting.get(message.id).set(note.targetUuid,note);
  refresh(message.id);
 }
 function announce(snapshot,scopeId,stage,user,participants,socket){
  const message=game.messages.get(snapshot.damageMessageId);
  const note={messageId:snapshot.damageMessageId,rollIndex:snapshot.rollIndex,targetUuid:snapshot.tokenUuid,scopeId,stage,userId:user?.id,gmId:game.user.id};
  receive(note);
  for(const id of new Set(participants)){
   if(id===game.user.id||!canRead(message,game.users.get(id)))continue;
   if(socket)Promise.resolve().then(()=>socket.executeAsUser('glimpse:status',id,note)).catch(onError);
  }
 }
 function render(message,html){
  const root=html?.[0]??html;
  root?.querySelector?.('.tpa-glimpse-status')?.remove();
  if(!message.isDamageRoll||message.isContentVisible!==true||!canRead(message,game.user)||!root?.ownerDocument)return;
  const lines=new Map();
  for(const [key,note]of waiting.get(message.id)??[]){
   const who=game.users.get(note.userId)?.name??(note.stage==='champion'?'神卫操作者':'敌方操作者');
   lines.set(key,['champion','enemy'].includes(note.stage)?`等待 ${who} ${waitingStatus[note.stage]}。尚未扣除反应。`:waitingStatus[note.stage]);
  }
  for(const claim of claimsByMessage.get(message.id)?.values()??[]){
   if(!claim.source?.tokenUuid||!Object.hasOwn(paidStatus,claim.status))continue;
   if(!game.user.isGM&&![claim.userId,claim.enemyUserId,claim.sourceUserId].includes(game.user.id))continue;
   // A refunded attempt can be followed by a new, still unpaid decision.
   const latest=waiting.get(message.id)?.get(claim.source.tokenUuid);
   if(claim.status==='refunded'&&latest&&latest.scopeId!==claim.scopeId)continue;
   lines.set(claim.source.tokenUuid,paidStatus[claim.status]);
  }
  const hasManualReason=Array.from(waiting.get(message.id)?.values()??[]).some(record=>['combined','unsupported'].includes(record.stage));
  const note=hasManualReason?null:manualNote(message);
  const content=root.querySelector('.message-content')??root;
  if(!lines.size&&!note)return;
  const section=root.ownerDocument.createElement('section');section.className='tpa-glimpse-status';section.setAttribute('role','status');
  for(const [targetUuid,line]of lines){
   const [,sceneId,,tokenId]=targetUuid.split('.');
   const target=game.scenes?.get(sceneId)?.tokens?.get(tokenId);
   const name=(game.user.isGM||target?.actor?.testUserPermission?.(game.user,'OWNER')||target?.playersCanSeeName)&&target?.name;
   const p=root.ownerDocument.createElement('p');p.textContent=`救赎瞥视${name?`（${name}）`:''}：${line}`;section.append(p);
  }
  if(note){const p=root.ownerDocument.createElement('p');p.textContent=note;section.append(p);}
  content.append(section);
 }
 function index(combatant,records){
  const before=byCombatant.get(combatant)??new Map(),next=new Map(),changed=new Set();
  for(const claim of records){
   const id=claim.source?.damageMessageId??claim.sourceKey?.split(':',1)[0],key=claim.nonce??claim.sourceKey;
   if(!id||!key)continue;
   next.set(key,{id,status:claim.status});
   if(!claimsByMessage.has(id))claimsByMessage.set(id,new Map());
   claimsByMessage.get(id).set(key,claim);
   if(before.get(key)?.status!==claim.status)changed.add(id);
  }
  for(const [nonce,{id}]of before){
   if(next.has(nonce))continue;
   const entries=claimsByMessage.get(id);entries?.delete(nonce);if(!entries?.size)claimsByMessage.delete(id);
   changed.add(id);
  }
  if(next.size)byCombatant.set(combatant,next);else byCombatant.delete(combatant);
  return changed;
 }
 function register(){
  for(const combat of game.combats?.values?.()??[])for(const combatant of combat.turns??[])index(combatant,glimpseClaims(combatant));
 }
 function claimsChanged(combatant,change){
  if(!('glimpseClaims' in (change.flags?.[MODULE_ID]??{}))&&!Object.hasOwn(change,`flags.${MODULE_ID}.glimpseClaims`))return;
  for(const id of index(combatant,glimpseClaims(combatant)))refresh(id);
 }
 function hasClaim(source){
  const key=`${source.damageMessageId}:${source.rollIndex}:${source.tokenUuid}`;
  for(const claim of claimsByMessage.get(source.damageMessageId)?.values()??[]){
   if(claim.sourceKey===key&&claim.status!=='refunded')return true;
  }
  return false;
 }
 function awaitingChoice(source){
  const note=waiting.get(source.damageMessageId)?.get(source.tokenUuid);
  if(note?.gmId!==game.users.activeGM?.id||note?.rollIndex!==source.rollIndex||!['champion','enemy'].includes(note?.stage))return false;
  for(const claim of claimsByMessage.get(source.damageMessageId)?.values()??[]){
   if(claim.scopeId===note.scopeId)return false;
  }
  return true;
 }
 return {announce,receive,render,register,claimsChanged,hasClaim,awaitingChoice,forget(id){waiting.delete(id);claimsByMessage.delete(id)},clear(){waiting.clear();claimsByMessage.clear();byCombatant=new WeakMap()}};
}
