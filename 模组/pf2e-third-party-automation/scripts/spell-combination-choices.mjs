import {isActiveGM} from './native-context.mjs';
import {telekineticManeuvers} from './telekinetic-maneuver.mjs';
import {requireOwner} from './runtime.mjs';
import {attackMaps as maps,attackNumberField,followWeaponMaps,originalTargetField,strikeChoiceField as select} from './strike-choice-fields.mjs';
import {UserFacingError} from './errors.mjs';

const escape=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const titles={strike:'法术打击',swipe:'法术横扫',combination:'神威连击',booming:'裂胆鸣爆'};
const orders=[{value:'weapon',label:'先武器，后拳头'},{value:'fist',label:'先拳头，后武器'}];

export function spellSwipeCapacity(spell){
 if(spell.system.area)return 'multiple';
 const text=String(spell.system.target?.value??'').trim();
 const several=/^(?:all|each|any number of|(?:up to )?(?:two|three|[2-9]\d*|1\d+)|1 (?:or|to) [2-9])\s+(?:willing |living |undead )?(?:creatures?|targets?|enemies|allies|objects?)$/i;
 const severalCN=/^(?:所有|每个|任意数量|(?:至多|最多)?(?:[2-9]\d*|1\d+|两|二|三)|1\s*(?:至|或)\s*[2-9])\s*[个位名只枚]?(?:自愿的?|活着的?)?(?:生物|目标|敌人|盟友|物体)$/;
 if(several.test(text)||severalCN.test(text))return 'multiple';
 if(/^(?:1|one|a single|a|an)\s+(?:willing |living |undead |unwilling |touched )?(?:creature|target|enemy|ally|object)$/i.test(text)||/^(?:1|一)\s*[个位名只枚]?(?:自愿的?|接触的?)?(?:生物|目标|敌人|盟友|物体)$/.test(text))return 'single';
 return 'uncertain';
}

function targetOptions(capacity,targets){
 const both={value:'both',label:capacity==='uncertain'?'两名命中者均承受法术（由 GM 核定）':'两名命中者均承受武器与法术'};
 const options=targets.map((t,index)=>({value:t.value,label:`${t.label} 承受武器与法术，${targets[1-index].label} 只承受武器`}));
 return capacity==='multiple'?[both]:capacity==='single'?options:[...options,both];
}

export async function showSpellCombinationSetup(form,context){
 const {kind,weapons,fists,spells,targets}=form;
 const controls=[select('weapon','打击',weapons)];
 if(kind==='strike')controls.unshift(originalTargetField(targets[0]?.value,context));
 if(spells.length)controls.push(select('spell','灌注法术、法术位与变体',spells));
 const hasManeuver=kind==='strike'&&spells.some(spell=>spell.telekineticManeuver);
 if(hasManeuver)controls.push(`<div data-telekinetic-maneuver${spells[0].telekineticManeuver?'':' hidden'}>${select('maneuver','念动战技',telekineticManeuvers)}</div>`);
 if(kind==='combination')controls.push(select('fist','拳头',fists),select('order','攻击顺序',orders));
 const allocation=(spell,selected)=>select('recipient','两名相邻目标的分配',targetOptions(spell.capacity,targets),selected);
 if(kind==='swipe')controls.push(`<div data-swipe-allocation>${allocation(spells[0])}</div>`);
 if(kind==='booming'){
  controls.push(select('recipient','火器打击目标',targets));
  const boxes=targets.map(t=>`<label><input type="checkbox" name="save" value="${escape(t.value)}"> ${escape(t.label)}</label>`).join('');
  controls.push(`<fieldset><legend>对 20 尺内哪些敌人进行意志豁免？</legend>${boxes}</fieldset>`);
 }
 controls.push(attackNumberField(weapons));
 const result=await globalThis.foundry.applications.api.DialogV2.wait({
  classes:['tpa-native-choice'],position:{width:570},window:{title:titles[kind]},content:controls.join(''),
  render:(_event,dialog)=>{
   followWeaponMaps(dialog.element,weapons);
   if(spells.length<=1||kind!=='swipe'&&!hasManeuver)return;
   const spell=dialog.element.querySelector('[name="spell"]');
   if(hasManeuver){
    const row=dialog.element.querySelector('[data-telekinetic-maneuver]');
    spell.addEventListener('change',()=>{row.hidden=!spells.find(option=>option.value===spell.value)?.telekineticManeuver});
    return;
   }
   const row=dialog.element.querySelector('[data-swipe-allocation]');
   let lastRecipient;
   spell.addEventListener('change',()=>{
    const current=row.querySelector('[name="recipient"]');
    if(current.type!=='hidden'||lastRecipient===undefined)lastRecipient=current.value;
    row.innerHTML=allocation(spells.find(s=>s.value===spell.value),lastRecipient);
   });
  },
  buttons:[{action:'use',label:'确认',default:true,callback:(_event,button)=>{
   const data=new FormData(button.form);
   return {weapon:data.get('weapon'),spell:data.get('spell'),maneuver:data.get('maneuver'),fist:data.get('fist'),order:data.get('order'),map:data.get('map'),recipient:data.get('recipient'),saves:data.getAll('save')};
  }},{action:'cancel',label:'取消',type:'button',callback:()=>false}],rejectClose:false,
 });
 return result===false?null:result;
}

export function validateSpellCombinationSetup(form,result){
 if(!result)return null;
 const has=(choices,key)=>choices.some(option=>option.value===result[key]);
 const spell=form.spells.find(s=>s.value===result.spell);
 const validRecipients=form.kind==='swipe'&&spell?targetOptions(spell.capacity,form.targets):form.targets;
 if(!has(form.weapons,'weapon')||!has(maps,'map')||form.spells.length&&!spell||
    spell?.telekineticManeuver&&!has(telekineticManeuvers,'maneuver')||
    form.kind==='combination'&&(!has(form.fists,'fist')||!has(orders,'order'))||
    ['swipe','booming'].includes(form.kind)&&!has(validRecipients,'recipient')||
    form.kind==='booming'&&(!Array.isArray(result.saves)||new Set(result.saves).size!==result.saves.length||!result.saves.every(id=>form.targets.some(t=>t.value===id))))throw new UserFacingError('组合活动的选择无效，请从原活动重新选择。');
 return result;
}

export function createSpellCombinationSetup({game,fromUuid,show=showSpellCombinationSetup}){
 let socket;
 function register(api){
  socket=api;
  socket?.register('spell-combination:setup',async function({actorUuid,messageId,form}){
   if(this.socketdata.userId!==game.users.activeGM?.id)throw Error('组合活动选择必须来自当前主 GM。');
   const actor=await fromUuid(actorUuid),message=game.messages.get(messageId);
   requireOwner(actor,game.user);
   if((message?.author?.id??message?.user?.id??message?.user)!==game.user.id)throw new UserFacingError('组合活动的原操作者已经改变。');
   return show(form,{game,message});
  });
 }
 async function choose(actor,user,message,form){
  if(!isActiveGM(game))throw Error('组合活动的主 GM 已改变。');
  requireOwner(actor,user);
  if(user.id===game.user.id)return show(form,{game,message});
  if(!socket)throw Error('缺少组合活动的原操作者连接。');
  return socket.executeAsUser('spell-combination:setup',user.id,{actorUuid:actor.uuid,messageId:message.id,form});
 }
 return {register,choose};
}
