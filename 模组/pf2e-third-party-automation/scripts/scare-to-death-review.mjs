import {MODULE_ID} from './rules.mjs';
import {isActiveGM} from './native-context.mjs';
import {SerialActions} from './runtime.mjs';
import {validateScareCard} from './scare-to-death-executor.mjs';
import {scareState} from './scare-to-death-rules.mjs';
import {cardButtons,showChatMessage} from './card-markup.mjs';
import {UserFacingError} from './errors.mjs';

const reviewOf=message=>scareState(message).deathReview;
const author=message=>message?.author?.id??message?.author??message?.user?.id??message?.user;
const permits=(message,user)=>!!message&&(!message.whisper?.length||message.whisper.includes(user.id)||!message.blind&&author(message)===user.id);
const stateLabels={pending:'待 GM 确认',updating:'上次修改待 GM 确认',kept:'GM 已保留原标记',updated:'GM 已确认标记'};
const rollEvidence=card=>({total:card.rolls[0].total,dc:card.flags.pf2e.context.dc.value});

async function chooseMarkers({actor,combatant,status}){
 const pending=status==='pending',dead=actor.statuses.has('dead'),defeated=combatant?.defeated;
 const checkbox=(name,label,checked)=>`<label class="form-group"><input type="checkbox" name="${name}" ${checked?'checked':''}> ${label}</label>`;
 return globalThis.foundry.applications.api.DialogV2.wait({
  window:{title:'肝胆俱裂 · 确认标记'},content:`<p>当前死亡标记：${dead?'有':'无'}。原战斗员击败标记：${combatant?(defeated?'有':'无'):'无对应战斗员'}。请勾选裁定后的状态。</p>`+
   checkbox('dead','角色死亡',pending||dead)+(combatant?checkbox('defeated','原战斗员已击败',pending||defeated):''),
  buttons:[{action:'keep',label:'保留当前标记',default:true,callback:()=>({keep:true})},
   {action:'apply',label:'应用勾选状态',callback:(_event,button)=>({dead:button.form.elements.dead.checked,...combatant?{defeated:button.form.elements.defeated.checked}:{}})}],
  rejectClose:false,
 });
}

export function createScareDeathReview({game,fromUuid,onError,choose=chooseMarkers}){
 const notes=new Map(),issuedTargets=new WeakMap(),queue=new SerialActions();
 const gmNote=note=>game.users.get(author(note))?.isGM&&note.whisper?.length&&note.whisper.every(id=>game.users.get(id)?.isGM);
 function tokenCombatant(target){
  const combatant=target?.combatant,combat=combatant?.parent;
  return combatant?.token===target&&combatant?.actor===target?.actor&&combat&&game.combats?.get(combat.id)===combat&&combat.combatants.get(combatant.id)===combatant?combatant:null;
 }
 function index(note){
  const review=reviewOf(note);
  if(!review||!gmNote(note))return;
  notes.set(review.usageId,note);
 }
 function evidence(message,note){
  const review=reviewOf(note),claim=scareState(message).claim;
  if(!game.user.isGM||!review||!gmNote(note)||game.messages.get(note.id)!==note||game.messages.get(message.id)!==message||claim?.state!=='done'||
   claim.usageId!==message.id||review.usageId!==message.id||review.nonce!==claim.nonce||review.targetUuid!==claim.targetUuid||
   author(message)!==claim.userId||message.actor?.uuid!==claim.actorUuid||`Scene.${message.speaker?.scene}.Token.${message.speaker?.token}`!==claim.originUuid||
   review.targetActorUuid!==claim.targetActorUuid||review.checkId!==claim.checkId||review.fortitudeId!==claim.fortitudeId) return null;
  const check=game.messages.get(review.checkId),save=game.messages.get(review.fortitudeId);
  if([message,check,save,note].some(doc=>!permits(doc,game.user)||doc.visible===false||doc.isContentVisible===false))return null;
  if(validateScareCard({game,message:check,claim,stage:'intimidation'})!==3||validateScareCard({game,message:save,claim,stage:'fortitude'})!==0)return null;
  if([check,save].some((card,index)=>{const {total,dc}=rollEvidence(card),saved=review.rolls[index];return total!==saved?.total||dc!==saved.dc;}))return null;
  return {check,save};
 }
 async function record(message,claim,target){
  const sources=[message,game.messages.get(claim.checkId),game.messages.get(claim.fortitudeId)];
  const whisper=[...game.users.values()].filter(user=>user.isGM&&sources.every(doc=>permits(doc,user))).map(user=>user.id);
  if(!whisper.includes(game.user.id)||sources.some(doc=>doc.isContentVisible===false||doc.visible===false)){
   globalThis.ui?.notifications?.info('这张卡或检定限制了可见范围，肝胆俱裂的标记请手动处理。');
   return;
  }
  const combatant=tokenCombatant(target);
  const deathReview={usageId:message.id,nonce:claim.nonce,targetUuid:target.uuid,targetActorUuid:target.actor.uuid,
   actorId:target.actorId,actorLink:target.actorLink,targetCreated:target._stats?.createdTime??null,actorCreated:target.actor._stats?.createdTime??null,
   combatantUuid:combatant?.uuid??null,
   checkId:claim.checkId,fortitudeId:claim.fortitudeId,rolls:sources.slice(1).map(rollEvidence),status:'pending',revision:0};
  const note=await globalThis.ChatMessage.create({whisper,content:'<p>肝胆俱裂的死亡标记待 GM 确认，请在专长卡上处理。</p>',
   flags:{[MODULE_ID]:{usageGenerated:true,scare:{deathReview}}}},{notify:false,scroll:false});
  if(reviewOf(note)?.nonce!==claim.nonce)throw Error('肝胆俱裂的 GM 核对记录未确认。');
  issuedTargets.set(note,{target,actor:target.actor,base:target.baseActor});index(note);
 }
 async function edit(message,note,revision){
  if(!isActiveGM(game)||!evidence(message,note))throw new UserFacingError('只有能看到专长卡和两次检定的主 GM 可以确认。');
  const review=reviewOf(note);
  return queue.run(review.targetUuid,async()=>{
   const target=await fromUuid(review.targetUuid),actor=target?.actor,scene=target?.parent,base=target?.baseActor;
   const issued=issuedTargets.get(note);
   const originalCombatant=()=>{const current=tokenCombatant(target);return current?.uuid===review.combatantUuid?current:null;};
   const combatant=originalCombatant();
   let expectedRevision=revision;
   const current=()=>{
    if(!isActiveGM(game)||notes.get(message.id)!==note||!evidence(message,note)||reviewOf(note).revision!==expectedRevision||
     !target||target.documentName!=='Token'||target.uuid!==review.targetUuid||!scene||game.scenes.get(scene.id)!==scene||scene.tokens.get(target.id)!==target||
     target.actor!==actor||actor?.uuid!==review.targetActorUuid||target.actorId!==review.actorId||target.actorLink!==review.actorLink||target.baseActor!==base||
     issued&&(target!==issued.target||actor!==issued.actor||base!==issued.base)||(target._stats?.createdTime??null)!==review.targetCreated||(actor._stats?.createdTime??null)!==review.actorCreated||
     (actor.isToken?actor.token!==target||!base||game.actors.get(target.actorId)!==base:game.actors.get(actor.id)!==actor)||originalCombatant()!==combatant)
     throw new UserFacingError('目标、战斗员或确认记录已经变化，请在专长卡上重新确认。');
   };
   current();
   const markers=()=>[actor.statuses.has('dead'),combatant?.defeated],before=markers();
   const decision=await choose({actor,combatant,status:review.status});
   if(!decision)return;
   current();if(markers().some((value,index)=>value!==before[index]))throw new UserFacingError('确认期间标记已经改变，请重新查看。');
   const saveStatus=async status=>{
    const next={...reviewOf(note),status,revision:expectedRevision+1};
    await note.update({[`flags.${MODULE_ID}.scare.deathReview`]:next});expectedRevision=next.revision;current();
   };
   if(decision.keep){if(review.status!=='kept')await saveStatus('kept');return;}
   if(typeof decision.dead!=='boolean'||combatant&&typeof decision.defeated!=='boolean')throw Error('缺少裁定后的死亡或击败标记。');
   if(before[0]===decision.dead&&before[1]===decision.defeated){if(review.status!=='updated')await saveStatus('updated');return;}
   await saveStatus('updating');
   if(markers().some((value,index)=>value!==before[index]))throw new UserFacingError('确认期间标记已经改变，请重新查看。');
   if(actor.statuses.has('dead')!==decision.dead){await actor.toggleStatusEffect('dead',{active:decision.dead,overlay:true});current();}
   if(actor.statuses.has('dead')!==decision.dead)throw new UserFacingError('死亡标记还没确认写入，请在专长卡上查看。');
   // PF2e's toggleDefeated ignores a true request once the actor's death
   // overlay is present. The GM chose the encounter flag independently.
   if(combatant&&combatant.defeated!==decision.defeated){await combatant.update({defeated:decision.defeated});current();}
   if(combatant&&combatant.defeated!==decision.defeated)throw Error('击败标记写入尚未确认，请从原卡核对。');
   await saveStatus('updated');
  });
 }
 function linkUsage(usageId,root){
  root.querySelector('[data-scare-death-review-link]')?.remove();
  const buttons=cardButtons(root.ownerDocument,[{label:'查看专长卡',onClick:()=>showChatMessage(usageId,{game})}]);
  buttons.dataset.scareDeathReviewLink='';
  (root.querySelector('.message-content')??root).append(buttons);
 }
 function render(message,html){
  const usageId=reviewOf(message)?.usageId,root=html?.[0]??html;
  if(!root?.querySelector)return;
  if(usageId&&notes.get(usageId)===message)return linkUsage(usageId,root);
  const note=notes.get(message.id);
  if(!note)return;
  root.querySelector('[data-scare-death-review]')?.remove();
  let facts;
  try{facts=evidence(message,note);}catch{return;}
  if(!facts)return;
  const review=reviewOf(note),section=root.ownerDocument.createElement('section');
  section.dataset.scareDeathReview='';
  const result=card=>`${card.rolls[0].total} / DC ${card.flags.pf2e.context.dc.value}`;
  section.textContent=`肝胆俱裂 · ${stateLabels[review.status]}。威吓大成功（${result(facts.check)}），强韧大失败（${result(facts.save)}）。结算时目标未免疫恐惧、心智或死亡效果。`;
  if(isActiveGM(game)){
   const button=root.ownerDocument.createElement('button');button.type='button';button.textContent='确认死亡与击败标记';
   button.addEventListener('click',()=>edit(message,note,review.revision).catch(onError));section.append(button);
  }
  (root.querySelector('.message-content')??root).append(section);
 }
 function register(on){
  if(!game.user.isGM)return;
  for(const note of game.messages.values())index(note);
  const refresh=note=>{
   const message=game.messages.get(reviewOf(note)?.usageId);
   if(message?.logged)globalThis.ui?.chat?.updateMessage(message,{notify:false});
  };
  on('createChatMessage',note=>{index(note);refresh(note);});
  on('updateChatMessage',note=>{index(note);refresh(note);});
  on('deleteChatMessage',note=>{const id=reviewOf(note)?.usageId;if(notes.get(id)===note){notes.delete(id);refresh(note);}});
  on('renderChatMessageHTML',render);
 }
 return {record,register,render,edit};
}
