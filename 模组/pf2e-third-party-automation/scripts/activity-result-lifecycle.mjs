import {MODULE_ID as ID} from './rules.mjs';
import {isActiveGM,markUnappliedDamageError} from './native-context.mjs';
import {SerialActions} from './runtime.mjs';
import {keptManeuverResult,maneuverTarget,restrictedResult,telekineticManeuvers} from './telekinetic-maneuver.mjs';
import {UserFacingError} from './errors.mjs';

const values=collection=>Array.from(collection?.values?.()??collection??[]);
const own=message=>message?.flags?.[ID]??{};
const author=message=>message?.author?.id??message?.author??message?.user?.id??message?.user;
const damageActivity=message=>own(message).spellCombinationDamage?.activityMessageId??own(message).dualStrike?.usageMessageId;
const targetOf=card=>own(card).spellCombinationDamage?.targetUuid??card.flags?.pf2e?.context?.target?.token;
const nativeReroll=message=>message.isCheckRoll&&message.rolls?.some(roll=>roll._evaluated===true)&&(message.flags?.pf2e?.context?.isReroll===true||message.rolls.some(roll=>roll.options?.isReroll===true));
const sourceIds=message=>values(message.flags?.pf2e?.context?.options).filter(option=>typeof option==='string'&&option.startsWith(`${ID}:source:`)).map(option=>option.slice(`${ID}:source:`.length).split(':')[0]);
const hasApplication=message=>{
 const native=message?.flags?.pf2e?.appliedDamage;if(native&&!native.isReverted)return true;
 const applied=message?.flags?.['pf2e-toolbelt']?.targetHelper?.applied;
 const seen=value=>value===true||typeof value==='number'&&value!==0||value&&typeof value==='object'&&Object.values(value).some(seen);
 return !!seen(applied);
};

function checkProof(message){
 const flags=own(message),type=message.flags?.pf2e?.context?.type;
 if(type==='saving-throw'&&flags.spellCombinationSave)return {...flags.spellCombinationSave,type:'save'};
 if(type!=='attack-roll')return null;
 if(flags.spellCombinationAttack)return {...flags.spellCombinationAttack,type:'spell'};
 if(flags.dualStrikeAttack)return {...flags.dualStrikeAttack,type:'dual',activityMessageId:flags.dualStrikeAttack.usageMessageId};
 return null;
}

function usesCheck(card,record){
 if(damageActivity(card)!==record.activityMessageId)return false;
 const proof=own(card).spellCombinationDamage??own(card).dualStrike;
 if(record.type==='save'){
  if(Array.isArray(proof.saves))return proof.saves.some(save=>save.messageId===record.messageId);
  // Earlier damage cards recorded the target, but did not store its save ID.
  return proof.kind!=='booming'&&targetOf(card)===record.targetUuid;
 }
 return proof.attacks?.some(attack=>attack.messageId===record.messageId);
}

export function createActivityResultLifecycle({game,getRollContext=()=>null,onError=()=>{},onReroll=async()=>{},refresh=message=>globalThis.ui?.chat?.updateMessage?.(message,{notify:false})}={}){
 const checks=new Map(),damage=new Map(),receipts=new Map(),replacements=new Map(),stale=new Set(),queue=new SerialActions();
 const add=(map,key,id)=>{const ids=map.get(key)??new Set();ids.add(id);map.set(key,ids);};
 const documents=ids=>[...ids??[]].map(id=>game.messages.get(id)).filter(Boolean);
 const affected=record=>documents(damage.get(record.activityMessageId)).filter(card=>usesCheck(card,record));
 const applied=card=>hasApplication(card)||documents(receipts.get(card.id)).some(hasApplication);
 function recordCheck(message,proof){
  const context=message.flags.pf2e.context;
  return {...proof,messageId:message.id,actorUuid:message.flags.pf2e.origin?.actor,itemUuid:message.flags.pf2e.origin?.uuid,
   contextTarget:context.target?.token,targetActorUuid:context.target?.actor,targetUuid:proof.targetUuid??context.target?.token,
   userId:author(message),speakerActor:message.speaker?.actor,speakerToken:message.speaker?.token,
   outcome:context.outcome,blind:message.blind,whisper:[...message.whisper??[]],
   nonce:values(context.options).find(option=>typeof option==='string'&&(option.startsWith(`${ID}:native-operation:`)||option.startsWith(`${ID}:target-save:`)))};
 }
 function track(message){
  const proof=checkProof(message),context=message.flags?.pf2e?.context;
  if(proof){
   const record=recordCheck(message,proof);checks.set(message.id,record);
   if(proof.previousCheckId)replacements.set(proof.previousCheckId,{...record,messageId:proof.previousCheckId,keptId:message.id});
  }
  const activity=damageActivity(message);
  if(activity){
   add(damage,activity,message.id);
   if(own(message).activityResult||[...replacements.values()].some(record=>usesCheck(message,record)))stale.add(message.id);
  }
  if(context?.type==='damage-taken'&&message.flags?.pf2e?.appliedDamage)for(const id of sourceIds(message))add(receipts,id,message.id);
 }
 function rerolledCheck(message){
  if(!nativeReroll(message)||game.messages.get(message.id)!==message)return null;
  const context=message.flags.pf2e?.context,options=new Set(values(context?.options));
  const matches=[...checks.values()].filter(record=>{
   if(record.messageId===message.id||replacements.has(record.messageId)||game.messages.has(record.messageId))return false;
   if(![record.userId,game.users.activeGM?.id].includes(author(message)))return false;
   const save=record.type==='save',tag=save?'spell-combination-save':record.type==='spell'?'spell-combination':'dual-strike';
   if(context.type!==(save?'saving-throw':'attack-roll')||!options.has(`${ID}:${tag}:${save?record.spellMessageId:record.activityMessageId}`))return false;
   return (!record.nonce||options.has(record.nonce))&&record.actorUuid===message.flags.pf2e.origin?.actor&&record.itemUuid===message.flags.pf2e.origin?.uuid&&record.contextTarget===context.target?.token&&record.targetActorUuid===context.target?.actor&&record.speakerActor===message.speaker?.actor&&record.speakerToken===message.speaker?.token;
  });
  return matches.length===1?matches[0]:null;
 }
 async function markDamage(card,record){
  stale.add(card.id);
  await card.update({[`flags.${ID}.activityResult`]:{status:applied(card)?'undo-required':'superseded',activityMessageId:record.activityMessageId,previousCheckId:record.messageId,keptCheckId:record.keptId}});
 }
 function rerollReview(activity,record,kept,oldDamage){
  const use=own(activity).spellCombinationUse;
  const maneuver=record.type==='spell'&&record.kind==='strike'&&use?.kind==='strike'&&telekineticManeuvers.find(option=>option.value===use.maneuver);
  if(maneuver){
   const paid=use.maneuverPayment??`念动战技（${maneuver.label}）。本次施法和充能已消耗，不会再扣。`;
   const privateResult=use.maneuverPrivate||activity.blind||game.pf2e?.settings?.metagame?.results===false||[record,kept,...oldDamage].some(doc=>restrictedResult(activity,doc));
   const target=record.targetUuid&&globalThis.fromUuidSync?.(record.targetUuid);
   const subject=maneuverTarget(game,target?.actor?.uuid===record.targetActorUuid?target:null);
   return paid+keptManeuverResult({subject,maneuver,outcome:kept.flags.pf2e.context.outcome,previousOutcome:record.outcome,privateResult,hasOldDamage:oldDamage.length>0});
  }
  if(record.type==='save'&&record.spellMessageId===activity.id&&use?.kind==='booming')return '请 GM 按保留的意志豁免核定本次惊惧，保留枪击伤害与已付聚能。';
  const continuation=record.type==='save'?'请按保留的豁免结果重新结算法术部分，不用重新施法。':record.type==='spell'?'法术已消耗，可在施法卡上继续。倍伤与重击附加项请手动处理。':'双重切割的精准伤害只保留一次。';
  return `检定已重骰，之前的组合伤害已失效。如旧伤害已应用，请先在那张伤害卡上撤销。${continuation}由 GM 对每个目标合算一次。`;
 }
 async function process(message){
  const previous=rerolledCheck(message);if(!previous)return;
  const activity=game.messages.get(previous.activityMessageId);if(!activity)return;
  const record={...previous,keptId:message.id};
  replacements.set(previous.messageId,record);
  for(const card of affected(record)){stale.add(card.id);if(card.logged)refresh(card);}
  if(!isActiveGM(game))return;
  return queue.run(activity.id,async()=>{
   if(!isActiveGM(game))return;
   const flag={save:'spellCombinationSave',spell:'spellCombinationAttack',dual:'dualStrikeAttack'}[record.type];
   const proof=record.type==='save'?{activityMessageId:activity.id,spellMessageId:record.spellMessageId,targetUuid:record.targetUuid}:
    record.type==='dual'?{usageMessageId:activity.id,index:record.index}:{activityMessageId:activity.id,index:record.index,kind:record.kind};
   await message.update({[`flags.${ID}.${flag}`]:{...proof,previousCheckId:record.messageId}});
   for(const card of affected(record)){
    if(!isActiveGM(game))return;
    await markDamage(card,record);
   }
   if(!isActiveGM(game))return;
   const result=rerollReview(activity,record,message,affected(record));
   await activity.update({[`flags.${ID}.activityResultChecks.${record.messageId}`]:message.id,[`flags.${ID}.usage`]:{...own(activity).usage,status:'waiting',result}});
   track(message);await onReroll({activity,previous,message,applied:affected(record).some(applied)});
  });
 }
 function beforeDamage(_actor,params){
  const ids=new Set(),tracked=getRollContext(params.damage);if(tracked?.messageId)ids.add(tracked.messageId);
  for(const option of values(params.rollOptions))if(typeof option==='string'&&option.startsWith(`${ID}:source:`))ids.add(option.slice(`${ID}:source:`.length).split(':')[0]);
  if([...ids].some(id=>stale.has(id)||own(game.messages.get(id)).activityResult))throw markUnappliedDamageError(new UserFacingError('组合检定已重骰，旧伤害已失效；如已应用，请先在那张伤害卡上撤销。'));
  return null;
 }
 function applyNativeDamage(actor,params,native){
  beforeDamage(actor,params);return native(params);
 }
 function refreshRelated(message){
  const activityIds=new Set();
  if(damageActivity(message))activityIds.add(damageActivity(message));
  for(const id of sourceIds(message)){
   const card=game.messages.get(id);
   if(!card)continue;
   const comparison=own(card).counterPerformance;
   const counterSource=comparison&&!comparison.status&&message.flags?.pf2e?.context?.type==='damage-taken'&&message.flags.pf2e.appliedDamage;
   if(card.logged&&(stale.has(id)||counterSource))refresh(card);
   if(stale.has(id))activityIds.add(damageActivity(card));
   if(counterSource){
    const Popout=globalThis.CONFIG?.ChatMessage?.popoutClass;
    if(Popout)for(const app of Object.values(card.apps??{})){
     if(app instanceof Popout&&app.message===card&&app.rendered)app.render();
    }
   }
  }
  for(const id of activityIds){const activity=game.messages.get(id);if(activity?.logged&&own(activity).activityResultChecks)refresh(activity);}
 }
 function renderReview(activity,root){
  if(!game.user.isGM||activity.isContentVisible===false||!own(activity).activityResultChecks)return;
  const document=root?.ownerDocument;if(!document)return;
  const list=document.createElement('section');list.className='third-party-reroll-review';
  const targets=new Map();
  const group=uuid=>{
   if(!targets.has(uuid)){
    const section=document.createElement('div'),label=document.createElement('strong');
    label.textContent=uuid?(globalThis.fromUuidSync?.(uuid)?.name??uuid):'当前目标';
    section.append(label);list.append(section);targets.set(uuid,section);
   }
   return targets.get(uuid);
  };
  const link=(section,card,label)=>{
   if(!card||card.isContentVisible===false)return;
   const row=document.createElement('p'),button=document.createElement('button');
   button.type='button';button.textContent=label;button.dataset.messageId=card.id;
   button.addEventListener('click',()=>{
    const current=game.messages.get(card.id);if(!current||current.isContentVisible===false)return;
    const entry=globalThis.ui?.chat?.element?.querySelector?.(`.message[data-message-id="${CSS.escape(card.id)}"]`);
    if(entry)entry.scrollIntoView({block:'center'});
    else if(globalThis.CONFIG?.ChatMessage?.popoutClass)new CONFIG.ChatMessage.popoutClass({message:current}).render({force:true});
   });
   row.append(button);section.append(row);
  };
  for(const keptId of new Set(Object.values(own(activity).activityResultChecks))){
   const kept=game.messages.get(keptId);
   if(!kept||kept.isContentVisible===false)continue;
   const record=checks.get(keptId);if(record)link(group(record.targetUuid),kept,record.type==='save'?'保留的豁免':'保留的攻击');
  }
  for(const card of documents(damage.get(activity.id))){
   if(!stale.has(card.id)||card.isContentVisible===false)continue;
   const section=group(targetOf(card));link(section,card,applied(card)?'旧伤害已应用，请先撤销':'旧伤害已弃用');
   for(const receipt of documents(receipts.get(card.id)))link(section,receipt,hasApplication(receipt)?'应用回执 · 待撤销':'应用回执 · 已撤销');
  }
  if(targets.size)(root.querySelector?.('.message-content')??root).append(list);
 }
 function render(message,html){
  const root=html?.[0]??html;
  root?.querySelector?.('.third-party-reroll-review')?.remove();renderReview(message,root);
  root?.querySelector?.('.third-party-stale-damage')?.remove();
  if(!stale.has(message.id)&&!own(message).activityResult)return;
  for(const button of root?.querySelectorAll?.('[data-action="apply-damage"],[data-action="applyDamage"],.damage-buttons button,.damage-application button,.target-damage-application button')??[])button.disabled=true;
  (root?.querySelector?.('.message-content')??root)?.insertAdjacentHTML?.('beforeend',`<p class="third-party-stale-damage" role="status">检定已重骰，此卡伤害已失效。${applied(message)?'请先在本卡上撤销。':'如旧伤害已应用，请先在本卡上撤销。'}</p>`);
 }
 function register({Hooks}={}){
  const registrations=[],on=(event,fn)=>registrations.push([event,Hooks.on(event,fn)]);
  for(const message of values(game.messages))track(message);
  for(const record of replacements.values())for(const card of affected(record))stale.add(card.id);
  on('preCreateChatMessage',message=>{
   if(!nativeReroll(message))return;
   const options=values(message.flags?.pf2e?.context?.options);
   if(options.some(option=>typeof option==='string'&&(option.startsWith(`${ID}:spell-combination:`)||option.startsWith(`${ID}:dual-strike:`))))message.updateSource({'flags.xdy-pf2e-workbench.noAutoDamageRoll':true});
  });
  on('createChatMessage',async message=>{
   const pending=process(message);track(message);
   if(stale.has(message.id)&&!own(message).activityResult&&isActiveGM(game)){
    const record=[...replacements.values()].find(record=>usesCheck(message,record));
    if(record)await markDamage(message,record).catch(onError);
   }
   refreshRelated(message);await pending.catch(onError);
  });
  on('updateChatMessage',message=>{track(message);refreshRelated(message);});
  on('deleteChatMessage',message=>{
   stale.delete(message.id);
   const activity=damageActivity(message);if(activity)damage.get(activity)?.delete(message.id);
   for(const id of sourceIds(message)){const set=receipts.get(id);set?.delete(message.id);if(!set?.size)receipts.delete(id);}
   damage.delete(message.id);
   // A native reroll deletes the original check before publishing its replacement.
   for(const [key,record]of checks)if(record.activityMessageId===message.id)checks.delete(key);
   for(const [key,record]of replacements)if(record.activityMessageId===message.id)replacements.delete(key);
   refreshRelated(message);
  });
  on('renderChatMessageHTML',render);
  return()=>{for(const[event,id]of registrations)Hooks.off(event,id);checks.clear();damage.clear();receipts.clear();replacements.clear();stale.clear();};
 }
 return {register,beforeDamage,applyNativeDamage,process,damageReceiptsFor:source=>documents(receipts.get(source.id))};
}
