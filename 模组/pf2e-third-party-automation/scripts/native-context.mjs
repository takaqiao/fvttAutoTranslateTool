import {MODULE_ID} from './rules.mjs';
import {requireOwner} from './runtime.mjs';
import {ChoiceCancelled,isChoiceCancelled} from './errors.mjs';

export const getSourceId=item=>item?.sourceId??item?._stats?.compendiumSource??item?.flags?.core?.sourceId??null;
export const isActiveGM=game=>!!game?.users?.activeGM?.id&&game.user?.id===game.users.activeGM.id;
/** Require the live scene document and its actual canvas object, never a UUID-shaped copy. */
export function isCurrentSceneToken(token,game){
 return !!(token?.documentName==='Token'&&token.id&&token.uuid&&token.actor?.uuid&&
  game?.scenes?.get(token.parent?.id)===token.parent&&token.parent?.tokens?.get(token.id)===token&&
  token.object?.document===token);
}
/** Choice text is delivered to this recipient, which can differ from the GM. */
export function publicTargetName(token,{game,user=game?.user}={}){
 const target=token?.document??token;
 const visible=!game?.pf2e?.settings?.tokens?.nameVisibility||target?.playersCanSeeName===true||user?.isGM===true||!!user&&target?.actor?.testUserPermission?.(user,'OWNER')===true;
 return visible?target?.name??target?.actor?.name??'目标':'目标';
}
const values=collection=>Array.from(collection?.values?.()??collection??[]);
const unappliedDamageErrors=new WeakSet();
/** Brand only failures known to precede the native damage call; never serialize. */
export function markUnappliedDamageError(error){
 if(error!==null&&(['object','function'].includes(typeof error)))unappliedDamageErrors.add(error);
 return error;
}
export const isUnappliedDamageError=error=>unappliedDamageErrors.has(error);

/** Resolve recorded targets only; the executing GM's current selection is unrelated. */
export async function resolveMessageTargets(message,{fromUuid=globalThis.fromUuid,game=globalThis.game}={}){
 const target=message?.flags?.pf2e?.context?.target;
 const nativeToken=typeof target?.token==='string'?target.token:target?.token?.uuid;
 const input=message?.flags?.[MODULE_ID]?.usageInput;
 let candidates=nativeToken?[nativeToken]:input?.targetUuids;
 if(!Array.isArray(candidates)){
  const helper=game?.toolbelt?.api?.targetHelper;
  if(typeof helper?.getMessageTargets==='function'&&typeof message?.getFlag==='function'){
   const recorded=await helper.getMessageTargets(message);
   candidates=Array.isArray(recorded)?recorded.map(token=>typeof token==='string'?token:token?.uuid):[];
  }else{
   const legacy=message?.flags?.['pf2e-toolbelt']?.targetHelper?.targets;
   candidates=Array.isArray(legacy)?legacy:[];
  }
 }
 const result=[];
 for(const uuid of new Set(candidates)){
  if(typeof uuid!=='string'||!/^Scene\.[^.]+\.Token\.[^.]+$/.test(uuid))continue;
  const doc=await fromUuid(uuid);
  if(doc?.documentName==='Token'&&doc.uuid===uuid&&doc.actor)result.push(doc);
 }
 return result;
}

/** Key ownership prevents name collisions with system and third-party effects. */
export async function upsertOwnedEffect(actor,key,data){
 if(typeof key!=='string'||!key||data?.type!=='effect')throw Error('需要有效的自动化效果及唯一标识。');
 const existing=values(actor.items).filter(i=>i.type==='effect'&&i.flags?.[MODULE_ID]?.nativeEffectKey===key);
 const next=structuredClone(data);delete next._id;
 next.flags={...next.flags,[MODULE_ID]:{...next.flags?.[MODULE_ID],nativeEffectKey:key}};
 if(existing.length){
  await existing[0].update(next);
  if(existing.length>1)await actor.deleteEmbeddedDocuments('Item',existing.slice(1).map(i=>i.id));
  return existing[0];
 }
 return (await actor.createEmbeddedDocuments('Item',[next]))[0];
}

export function nativeStrikeChoiceLabel(strike){
 const item=strike.item,mode=item.isMelee?'近战':item.isRanged?(item.isThrown?'远程（投掷）':'远程'):null;
 return mode?`${mode} · ${item.name}`:item.name;
}

const invalidGroup=group=>group!==undefined&&(typeof group?.key!=='string'||typeof group.label!=='string'||group.label.length>500);
export function validateNativeChoices(choices,mode){
 if(!Array.isArray(choices)||choices.length<1||(mode!=='communalHealing'&&choices.length>100)||choices.some(c=>typeof c?.value!=='string'||!c.value||c.value.length>256||typeof c.label!=='string'||c.label.length>500||invalidGroup(c.group))||new Set(choices.map(c=>c.value)).size!==choices.length)throw Error('规则选择列表无效。');
 return choices.map(({value,label,group})=>group?{value,label,group:{key:group.key,label:group.label}}:{value,label});
}
const choiceTitle=title=>String(title||'请选择').slice(0,200);
const choicePrompt=prompt=>prompt?String(prompt).slice(0,500):'';
function choiceGroups(list){
 const groups=new Map();
 if(list.every(option=>option.group))for(const option of list){
  if(!groups.has(option.group.key))groups.set(option.group.key,{label:option.group.label,options:[]});
  groups.get(option.group.key).options.push(option);
 }
 return [...groups.values()];
}

/**
 * One choice window. `title` names the ability and `prompt` asks the question.
 * The option whose value equals `cancel` becomes the cancel button and keeps
 * its value; without one a plain 取消 is added. Nothing is preselected, and
 * cancelling or closing the window returns null. When every option carries a
 * `group` ({key,label}) and there are two or more groups, such as weapons
 * whose attack numbers are the options, the window shows a select of groups
 * and the picked group's options as buttons.
 */
export async function showNativeChoice({title,prompt,choices,mode,cancel='cancel'}){
 const options=validateNativeChoices(choices,mode),recipients=mode==='communalHealing';
 if(!recipients&&options.length===1)return options[0].value;
 const escape=text=>String(text).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
 const question=escape(choicePrompt(prompt));
 const dialog={position:{width:560},window:{title:choiceTitle(title)},rejectClose:false};
 const Dialog=globalThis.foundry.applications.api.DialogV2;
 const own=recipients?undefined:options.find(option=>option.value===cancel);
 const list=options.filter(option=>option!==own);
 const cancelButton={action:'cancel',label:recipients?'跳过':own?.label??'取消',default:true,callback:()=>own?.value??false};
 const groups=recipients?[]:choiceGroups(list);
 let result;
 if(groups.length>1){
  const size=Math.max(...groups.map(group=>group.options.length));
  const picker=`<select name="group">${groups.map((group,index)=>`<option value="${index}">${escape(group.label)}</option>`).join('')}</select>`;
  result=await Dialog.wait({...dialog,classes:['tpa-native-choice','tpa-option-buttons'],content:picker+(question&&`<p>${question}</p>`),
   render:(_event,app)=>{
    const picked=app.element.querySelector('select[name="group"]');
    const relabel=()=>{
     for(let index=0;index<size;index++){
      const option=groups[picked.value].options[index],button=app.element.querySelector(`button[data-action="choice-${index}"]`);
      button.hidden=!option;if(option)button.querySelector('span').textContent=option.label;
     }
    };
    picked.addEventListener('change',relabel);relabel();
   },
   buttons:[...Array.from({length:size},(_,index)=>({action:`choice-${index}`,label:groups[0].options[index]?.label??'',callback:(_event,button)=>groups[button.form.elements.group.value].options[index].value})),cancelButton],
  });
 }
 else if(!recipients&&list.length<=5)result=await Dialog.wait({...dialog,classes:['tpa-native-choice','tpa-option-buttons'],content:question&&`<p>${question}</p>`,
  buttons:[...list.map((option,index)=>({action:`choice-${index}`,label:option.label,callback:()=>option.value})),cancelButton],
 });
 else{
  const rows=list.map((option,index)=>`<label><input type="radio" name="choice" value="${index}"><span>${escape(option.label)}</span></label>`);
  const legend=recipients?'选择另一名法术范围内的自愿活体。':question;
  result=await Dialog.wait({...dialog,classes:['tpa-native-choice','tpa-choice-list'],
   content:`<fieldset>${legend&&`<legend>${legend}</legend>`}<div class="tpa-choice-options">${rows.join('')}</div></fieldset>`,
   render:(_event,app)=>{
    const fieldset=app.element.querySelector('fieldset'),confirm=app.element.querySelector('button[data-action="confirm"]');
    fieldset.addEventListener('change',()=>{confirm.disabled=!fieldset.querySelector('input:checked');});
   },
   buttons:[
    {action:'confirm',label:recipients?'应用共享治疗':'确认',disabled:true,callback:(_event,button)=>list[button.form.querySelector('input[name="choice"]:checked')?.value]?.value??false},
    cancelButton,
   ],
  });
 }
 return result===false?null:result;
}

/** Thrown where a helper cannot return null; the usage that called it reports a cancellation. */
export {ChoiceCancelled};
export function cancelledUsage(error){
 if(isChoiceCancelled(error))return {status:'cancelled',result:error.message};
 throw error;
}

/** The active GM requests only a bounded rule decision from the original owner. */
export function createNativeChooser({game,send,show=showNativeChoice}){
 return async({actor,user,title,prompt,choices,mode,cancel})=>{
  if(!isActiveGM(game))throw Error('规则选择必须由当前主GM请求。');
  requireOwner(actor,user);
  const options=validateNativeChoices(choices,mode);
  if(mode!=='communalHealing'&&options.length===1)return options[0].value;
  const payload={actorUuid:actor.uuid,title:choiceTitle(title),choices:options};
  if(prompt)payload.prompt=choicePrompt(prompt);
  if(typeof cancel==='string')payload.cancel=cancel;
  if(mode==='communalHealing')payload.mode=mode;
  const selected=user.id===game.user.id?await show(payload):await send(user.id,payload);
  if(selected===null||selected===undefined||selected===false)return null;
  if(!options.some(option=>option.value===selected))throw Error('收到无效的规则选择。');
  return selected;
 };
}

/** One native application, with independently claimed provider effects around it. */
export async function runDamagePipeline({actor,params,providers,apply,onError=()=>{}}){
 const receipts=[];let actual=params,enteredNative=false,applied=false;
 try{
  // An earlier application may have paid a different ability on this same card.
  for(const provider of providers)provider.assertDamageOpen?.(actor,params);
  for(const provider of providers){
   if(!provider.beforeDamage||provider.needsDamage?.(actor,actual)===false)continue;
   const candidate=provider.beforeDamage(actor,actual);
   const prepared=candidate&&typeof candidate.then==='function'?await candidate:candidate;
   if(!prepared)continue;
   actual=prepared.params??actual;
   if(Object.hasOwn(prepared,'receipt'))receipts.push([provider,prepared.receipt]);
  }
  enteredNative=true;
  const result=await apply(actual);applied=true;return result;
 }catch(error){
  if(isUnappliedDamageError(error))enteredNative=false;
  throw error;
 }finally{
  for(const [provider,receipt]of receipts){
   try{await provider.afterDamage?.(receipt,{applied,uncertain:enteredNative&&!applied});}
   catch(error){try{onError(error)}catch{/* Never replay or mask native damage. */}}
  }
 }
}
