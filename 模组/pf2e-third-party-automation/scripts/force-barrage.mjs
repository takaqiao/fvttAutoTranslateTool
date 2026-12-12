import {MODULE_ID as ID} from './rules.mjs';
import {publicTargetName} from './native-context.mjs';
import {assessForceBarrageCard,validateForceBarrageTargets,validateForceBarrageAllocation,getMissileCount,distributeMissiles} from './force-barrage-rules.mjs';
import {UserFacingError} from './errors.mjs';
import {canReadCard,canSeeToken,cardStatusElement} from './card-markup.mjs';

const SPLIT='forceBarrageSplit',VOLLEY='forceBarrageVolley';
const escapeHTML=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const authorId=message=>message.author?.id??message.author;
// 0.11.x split inside the cast itself and left this proof on the cast card.
const splitRecord=message=>message.flags?.[ID]?.[SPLIT]??(message.flags?.[ID]?.forceBarrageCast?{legacy:true}:null);
function sceneToken(game,uuid){
 const [,sceneId,tokenId]=/^Scene\.([^.]+)\.Token\.([^.]+)$/.exec(uuid??'')??[];
 return game.scenes?.get(sceneId)?.tokens?.get(tokenId)??null;
}
function targetLabel(game,token,targetNumber){
 const name=canSeeToken(token,game.user)?publicTargetName(token,{game}):'目标';
 // Older cards omit zero shares, so their row order cannot recover the chooser number.
 return name==='目标'&&Number.isInteger(targetNumber)&&targetNumber>0&&targetNumber<=15?`目标 ${targetNumber}`:name;
}

/** SpellPF2e#rollDamage reads event.target first, and eventToRollParams lets
 * Shift invert the owner's showDamageDialogs. Matching Shift to that
 * preference always skips the native damage window. */
export function skipDamageDialogEvent(game){
 return {target:null,shiftKey:Boolean(game.user.settings?.showDamageDialogs),ctrlKey:false,metaKey:false};
}

async function chooseAllocation({game,rank,targets}){
 const count=actions=>getMissileCount({rank,actions}),single=targets.length===1;
 const names=targets.map((target,i)=>escapeHTML(targetLabel(game,target,i+1)));
 const shares=distributeMissiles(count(1),targets.length);
 const rows=single?`<p>全部飞弹命中 <strong>${names[0]}</strong>。</p>`
  :names.map((name,i)=>`<label class="form-group">${name} <input type="number" name="target${i}" min="0" max="${count(3)}" value="${shares[i]}" required></label>`).join('')+`<p aria-live="polite" data-total>已分配 ${count(1)} / ${count(1)} 枚</p>`;
 const actions=[1,2,3].map(n=>`<option value="${n}">${n} 动作 · ${count(n)} 枚</option>`).join('');
 const answer=await globalThis.foundry.applications.api.DialogV2.wait({classes:['tpa-native-choice'],window:{title:`力场飞弹 · ${rank}环`},
  content:`<label>动作数 <select name="actions">${actions}</select></label>${rows}<p>目标须在 120 尺内且在视线内。每个目标合并为一次力场伤害。</p>`,
  render:(_event,app)=>{
   if(single)return;
   const form=app.element.querySelector('form'),inputs=targets.map((_,i)=>form.elements.namedItem(`target${i}`)),select=form.elements.namedItem('actions');
   const update=()=>{
    const total=inputs.reduce((sum,input)=>sum+input.valueAsNumber,0),max=count(Number(select.value));
    form.querySelector('[data-total]').textContent=`已分配 ${Number.isFinite(total)?total:'—'} / ${max} 枚`;
    inputs[0].setCustomValidity(total===max?'':`请分配全部 ${max} 枚飞弹。`);
   };
   select.addEventListener('change',()=>{
    const next=distributeMissiles(count(Number(select.value)),inputs.length);
    inputs.forEach((input,i)=>input.valueAsNumber=next[i]);
    update();
   });
   for(const input of inputs)input.addEventListener('input',update);
  },
  buttons:[{action:'split',label:'确认分弹',default:true,callback:(_event,button)=>{
   const data=new FormData(button.form),actions=Number(data.get('actions'));
   return {actions,allocations:targets.map((t,i)=>({targetUuid:t.uuid,count:single?count(actions):Number(data.get(`target${i}`))}))};
  }},{action:'cancel',label:'取消',type:'button',callback:()=>false}],rejectClose:false});
 return answer||null;
}

/** Splits a paid native Force Barrage cast card into one native damage roll
 * per target. The cast itself is untouched, so cancelling refunds nothing. */
export function createForceBarrageBridge({game,choose=chooseAllocation,assess=assessForceBarrageCard,onError=()=>{}}={}){
 let active=null,pending=null;

 function statusLines(record){
  if(record.legacy)return [{label:'分弹',text:'施放时已完成，以聊天里的伤害卡为准。'}];
  const allocation={label:'分配',text:record.targets.map(t=>`${targetLabel(game,sceneToken(game,t.token),t.targetNumber)}（${t.count} 枚）`).join('、')+'。'};
  if(record.state==='done')return [{label:'分弹',text:`已完成（${record.actions} 动作）。`},allocation];
  const progress=`已出 ${record.completed}/${record.targets.length} 张伤害卡。`;
  return record.state==='rolling'?[{label:'分弹',text:`进行中，${progress}`},allocation,{label:'下一步',text:'如果停住了，照这个分配手动补掷没出卡的目标。'}]
   :[{label:'分弹',text:`没能自动完成，${progress}`},allocation,{label:'下一步',text:'照这个分配手动补掷没出卡的目标。'}];
 }

 // A non-attack spell's native damage card has no target. Only the roll this
 // bridge is awaiting gets one; a roll that never posts leaves nothing behind.
 function stampVolley(message){
  const pf=message.flags?.pf2e;
  if(!pending||pending.stamped||pf?.origin?.uuid!==pending.itemUuid||authorId(message)!==game.user.id)return;
  pending.stamped=true;
  const target={actor:pending.target.actor.uuid,token:pending.target.uuid};
  const changes={'flags.pf2e.context.target':target,'flags.pf2e.target':target,[`flags.${ID}.${VOLLEY}`]:{count:pending.count,targetNumber:pending.targetNumber}};
  // Toolbelt's target helper otherwise lists every current user target.
  if(game.modules?.get('pf2e-toolbelt')?.active)changes['flags.pf2e-toolbelt.targetHelper.targets']=[target.token];
  message.updateSource(changes);
 }
 function preCreate(message){
  if(message.flags?.pf2e?.context?.type==='damage-roll'){stampVolley(message);return;}
  // Workbench's nonSaveSpell/anySpell auto-roll would post one unsplit volley.
  if(assess({game,message}).eligible)message.updateSource({'flags.xdy-pf2e-workbench.noAutoDamageRoll':true});
 }

 async function rollVolley({spell,card,target,count,targetNumber}){
  const [damageId]=Object.keys(spell.system.damage);
  // One combined roll per target, so native spell-damage modifiers stack once
  // on that target's volley. keepId keeps the origin and item damage domains.
  const volley=spell.clone({system:{damage:{[damageId]:{formula:`${count}d4+${count}`}}}},{keepId:true});
  pending={itemUuid:card.base.uuid,target,count,targetNumber,stamped:false};
  try{
   const roll=await volley.rollDamage(skipDamageDialogEvent(game));
   if(!roll||!pending.stamped)throw new UserFacingError('这一目标的伤害卡没有生成或没有带上目标，已停下。请照施法卡上的分配手动补掷其余目标。');
  }finally{pending=null;}
 }

 async function split(message){
  if(active)return;
  active=message.id;
  try{
   if(splitRecord(message)||game.messages?.get(message.id)!==message)return;
   const card=assess({game,message});
   if(!card.eligible)throw new UserFacingError(card.reason??'这张施法卡不能自动分弹，请手动掷伤害。');
   const source=message.token,targets=Array.from(game.user.targets??[],t=>t.document??t);
   validateForceBarrageTargets({game,actor:card.actor,token:source,targets});
   const answer=await choose({game,rank:card.rank,targets});
   if(!answer||splitRecord(message))return;
   validateForceBarrageTargets({game,actor:card.actor,token:source,targets});
   const allocations=validateForceBarrageAllocation({targets,allocations:answer.allocations,missiles:getMissileCount({rank:card.rank,actions:answer.actions})});
   const spell=message.item;
   if((spell?.original??spell)!==card.base||spell.rank!==card.rank)throw new UserFacingError('施法卡上的法术已经改变，请手动掷伤害。');
   const rows=allocations.filter(a=>a.count>0).map(({targetUuid,count})=>({
    token:targetUuid,count,targetNumber:targets.findIndex(t=>t.uuid===targetUuid)+1
   }));
   const record={actions:answer.actions,targets:rows,completed:0,state:'rolling'};
   const save=()=>message.update({[`flags.${ID}.${SPLIT}`]:record});
   await save();
   try{
    for(const {targetNumber,count} of rows){
     await rollVolley({spell,card,target:targets[targetNumber-1],count,targetNumber});
     record.completed++;
     if(record.completed===rows.length)record.state='done';
     await save();
    }
   }catch(error){
    if(record.state!=='done'){
     record.state='stopped';
     try{await save();}catch(saveError){onError(saveError);}
    }
    throw error;
   }
  }finally{active=null;}
 }

 function renderVolley(message,content,{count,targetNumber}){
  const token=sceneToken(game,message.flags?.pf2e?.context?.target?.token);
  const status=cardStatusElement(content.ownerDocument,[{label:'目标',text:`${targetLabel(game,token,targetNumber)}，${count} 枚飞弹。`},{label:'下一步',text:'应用伤害时只选中这个目标。'}]);
  status.dataset.tpaForceBarrage='';
  content.append(status);
 }
 function render(message,html){
  const root=html?.[0]??html,content=root?.querySelector?.('.message-content');
  if(!content)return;
  const own=message.flags?.[ID],volley=own?.[VOLLEY]??own?.forceBarrage;
  const record=splitRecord(message),card=record||volley?.count?null:assess({game,message});
  if(!record&&!volley?.count&&!card.eligible)return;
  content.querySelector('[data-tpa-force-barrage]')?.remove();
  if(!canReadCard(message,game.user))return;
  if(volley?.count){renderVolley(message,content,volley);return;}
  const doc=content.ownerDocument,damage=root.querySelector('[data-action="spell-damage"]');
  if(record){
   const status=cardStatusElement(doc,statusLines(record));
   status.dataset.tpaForceBarrage='';
   content.append(status);
   if(damage)damage.disabled=true;
   return;
  }
  if(authorId(message)!==game.user.id||card.actor.testUserPermission?.(game.user,'OWNER')!==true)return;
  const button=doc.createElement('button');
  button.type='button';button.dataset.tpaForceBarrage='';button.textContent='分弹';
  button.addEventListener('click',async event=>{
   event.preventDefault();event.stopPropagation();
   button.disabled=true;
   try{await split(message);}catch(error){onError(error);}finally{button.disabled=false;}
  });
  if(damage)damage.after(button);else content.append(button);
 }

 function register({Hooks}){
  const ids=[['renderChatMessageHTML',render],['preCreateChatMessage',preCreate]].map(([name,fn])=>[name,Hooks.on(name,fn)]);
  return()=>{for(const [name,id] of ids)Hooks.off(name,id);};
 }
 return {register};
}
