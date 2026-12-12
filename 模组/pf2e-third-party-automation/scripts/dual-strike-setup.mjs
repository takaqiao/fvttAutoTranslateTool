import {validateNativeChoices} from './native-context.mjs';
import {attackMaps,attackNumberLabel,originalTargetField} from './strike-choice-fields.mjs';

const escape=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

export async function showDualStrikeSetup({twin,weapons,targetUuid},context){
 const choices=validateNativeChoices(weapons);
 const options=list=>list.map(({value,label})=>`<option value="${escape(value)}">${escape(label)}</option>`).join('');
 const result=await globalThis.foundry.applications.api.DialogV2.wait({
  classes:['tpa-native-choice'],position:{width:520},window:{title:twin?'双重攻击':'双重切割'},
  content:`${twin?'':originalTargetField(targetUuid,context)}<label>第一击<select name="first">${options(choices)}</select></label>
<label>第二击<select name="second">${options(choices.slice(1))}</select></label>
<label>${attackNumberLabel}<select name="map">${options(attackMaps)}</select></label>`,
  render:(_event,dialog)=>{
   const first=dialog.element.querySelector('[name=first]'),second=dialog.element.querySelector('[name=second]');
   first.addEventListener('change',()=>{
    const previous=second.value;second.innerHTML=options(choices.filter(choice=>choice.value!==first.value));
    if(previous!==first.value)second.value=previous;
   });
  },
  buttons:[{action:'attack',label:'开始打击',default:true,callback:(_event,button)=>{
   const {first,second,map}=button.form.elements;return {first:first.value,second:second.value,map:Number(map.value)};
  }},{action:'cancel',label:'取消',callback:()=>false}],rejectClose:false,
 });
 return result===false?null:result;
}
