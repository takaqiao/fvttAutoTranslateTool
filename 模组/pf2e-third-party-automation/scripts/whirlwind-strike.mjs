import {MODULE_ID} from './rules.mjs';
import {originalFeatCardActor,claimFeatCard,selectedTargetList,selectedEnemyName,readyMeleeStrikes,checkMeleeTargets} from './selected-target-card.mjs';
import {nativeStrikeChoiceLabel} from './native-context.mjs';
import {attackNumberField,followWeaponMaps,strikeAttackMaps,strikeChoiceField} from './strike-choice-fields.mjs';
import {nativeRollEvent,restrictNativePrivacy} from './manual-native-roll.mjs';
import {createAttackSequence} from './activity-attack-sequence.mjs';
import {cardButtons,cardStatusElement,showChatMessage} from './card-markup.mjs';
import {UserFacingError} from './errors.mjs';
import {reportError} from './usage-events.mjs';

const source='Compendium.pf2e.feats-srd.Item.AGydz5DKJ2KHSO4S';
const key='whirlwindStrike',flag=`flags.${MODULE_ID}.${key}`,action='action:whirlwind-strike';
const progress=message=>message.flags?.[MODULE_ID]?.[key];
const requested=message=>Object.keys(message.flags?.[MODULE_ID]?.whirlwindStrikeClaims??{}).length>0;
const manual='请按同样的 MAP 对剩下的敌人各打一次。';
const startedBefore='这张卡已经开始过一次。';
const manualClaim=startedBefore+manual;
const validate=(ctx,targets)=>checkMeleeTargets(ctx,targets,source,'旋风打击');

async function chooseStrikeSetup({names,weapons}){
 const result=await foundry.applications.api.DialogV2.wait({
  classes:['tpa-native-choice'],window:{title:'旋风打击 · 确认打击'},
  content:selectedTargetList(names)+strikeChoiceField('weapon','近战打击',weapons)+attackNumberField(weapons)+
   '<p>确认上列目标是所选武器近战触及内的所有敌人，且本回合仍可使用这项三动作绝技。每名敌人单独掷一次打击，整组沿用所选 MAP。</p><label><input type="checkbox" name="adjust"> 逐目标调整修正</label>',
  render:(_event,dialog)=>followWeaponMaps(dialog.element,weapons),
  buttons:[{action:'roll',label:'开始打击',callback:(event,button)=>{
   const {weapon,map,adjust}=button.form.elements;return {weapon:weapon.value,map:Number(map.value),adjust:adjust.checked,secret:event.ctrlKey||event.metaKey};
  }},{action:'cancel',label:'取消',callback:()=>false}],rejectClose:false,
 });
 return result||null;
}

const strikeNumbers=(from,to)=>Array.from({length:to-from},(_,i)=>from+i+1).join('、');

/** `running` is true only while this client is still rolling; a stale rolling record is an interruption. */
function receiptLines({completed,total,map,state},running){
 if(state==='done')return [{label:'旋风打击',text:`${total} 击都已掷（从本回合第 ${map+1} 次攻击起算）。`},{label:'下一步',text:'命中的在各自打击卡上点伤害。'}];
 const rolled=[completed&&`第 ${strikeNumbers(0,completed)} 击已掷`,`第 ${strikeNumbers(completed,total)} 击未掷`].filter(Boolean).join('，')+'。';
 if(running)return [{label:'旋风打击',text:rolled}];
 return [{label:'旋风打击中断',text:rolled},{label:'下一步',text:manual}];
}

function forcefulDamageNote(ordinal){
 const second='「叠劲第二次攻击」',third='「叠劲第3+次攻击」';
 let choice;
 if(ordinal===1)choice=`按本回合此前用这把武器攻击的次数选择。零次不选，一次选${second}，两次或更多选${third}。`;
 else if(ordinal===2)choice=`若本回合在活动前没用这把武器攻击过，勾选${second}。若用过，勾选${third}。`;
 else choice=`勾选${third}。`;
 return `<p>本活动第 ${ordinal} 击。掷此击伤害时，${choice}启用快速掷伤害时，按住 Shift 点击伤害按钮可打开修正窗口。</p>`;
}

function nativeStrikeCard(card,{game,actor,origin,target,strike,map,marker}){
 const pf=card?.flags?.pf2e,c=pf?.context;
 return card?.id&&game.messages.get(card.id)===card&&card.author?.id===game.user.id&&card.isCheckRoll&&
  card.rolls?.length===1&&Number.isFinite(card.rolls[0].total)&&card.speaker?.actor===actor.id&&card.speaker.scene===origin.parent.id&&card.speaker.token===origin.id&&
  pf?.origin?.uuid===strike.item.uuid&&pf.origin.actor===actor.uuid&&c?.type==='attack-roll'&&c.action==='strike'&&c.origin?.token===origin.uuid&&
  c.target?.token===target.uuid&&c.target.actor===target.actor.uuid&&c.mapIncreases===map&&(c.altUsage??null)===(strike.item.altUsageType??null)&&
  !c.isReroll&&Number.isFinite(c.dc?.value)&&['criticalFailure','failure','success','criticalSuccess'].includes(c.outcome)&&c.options?.includes(marker);
}

function damageTarget(game,message){
 const pf=message.flags?.pf2e,c=pf?.context;
 if(c?.type!=='damage-roll'||c.sourceType!=='attack'||!game.modules?.get('pf2e-toolbelt')?.active)return;
 const prefix=`${MODULE_ID}:bear-attack:`;
 const link=c.options?.find(o=>o.startsWith(prefix));
 if(!link)return;
 const attack=game.messages.get(link.slice(prefix.length))?.flags?.pf2e,prior=attack?.context;
 if(prior?.options?.includes(action)&&prior.target?.token&&prior.target.token===c.target?.token&&prior.target.actor===c.target.actor&&attack.origin?.uuid===pf.origin?.uuid){
  message.updateSource({'flags.pf2e-toolbelt.targetHelper.targets':[prior.target.token]});
 }
}

export function registerWhirlwindStrike({game,Hooks,canvas=globalThis.canvas,chooseSetup=chooseStrikeSetup,onError=reportError}){
 const busy=new Set();
 async function run(message,actor){
  if(requested(message)||progress(message))return;
  const targets=Array.from(game.user.targets,t=>({token:t.document,defender:t.document?.actor}));
  const origin=canvas?.scene?.tokens.get(message.speaker.token);
  const ctx={game,canvas,message,actor,origin};validate(ctx,targets);
  if(new Set(targets.map(t=>t.defender.uuid)).size!==targets.length)throw new UserFacingError('同一敌人选中了多个 Token，请只保留一个。');
  const weapons=Array.from(readyMeleeStrikes(actor),([value,strike])=>({value,label:nativeStrikeChoiceLabel(strike),maps:strikeAttackMaps(strike)}));
  if(!weapons.length)throw new UserFacingError('角色当前没有可用的近战打击。');
  // selectedTargetList renders an ordered list, which already numbers the strikes.
  const names=targets.map(t=>selectedEnemyName(game,t.token)),setup=await chooseSetup({weapons,names});
  if(!setup||requested(message)||progress(message))return;
  validate(ctx,targets);
  if(game.user.targets.size!==targets.length||targets.some(t=>!game.user.targets.has(t.token.object)))throw new UserFacingError('确认期间选敌已改变，请重新确认。');
  const map=setup.map;
  const currentStrike=()=>{
   const strike=readyMeleeStrikes(actor).get(setup.weapon);
   if(![0,1,2].includes(map)||typeof strike?.variants?.[map]?.roll!=='function')throw new UserFacingError('所选近战打击或 MAP 已不可用。');
   return strike;
  };
  if(!weapons.some(w=>w.value===setup.weapon))throw new UserFacingError('请选择列表中的近战武器。');
  currentStrike();
  const runId=foundry.utils.randomID(),receipt={runId,map,total:targets.length,completed:0,state:'rolling'};
  await claimFeatCard(game,message,key,runId,manualClaim);
  await message.update({[flag]:{...receipt}});
  const sequence=createAttackSequence({actor});
  function assertRun(){if(game.messages.get(message.id)!==message||progress(message)?.runId!==runId)throw new UserFacingError(manual);}
  async function save(state){assertRun();receipt.state=state;await message.update({[flag]:{...receipt}});}
  for(const entry of targets){
   assertRun();
   const target=entry.token,marker=`${MODULE_ID}:whirlwind-strike:${message.id}:${runId}:${receipt.completed}`;
   let strike;
   try{validate(ctx,[entry]);strike=currentStrike();}catch(error){await save('stopped');throw error;}
   const frame=sequence.begin(strike,target),event=nativeRollEvent(game);
   if(!setup.adjust)event.shiftKey=!event.shiftKey;
   event.ctrlKey=setup.secret===true;
   let card;
   const confirmed=()=>nativeStrikeCard(card,{game,actor,origin,target,strike,map,marker});
   try{
    // Publish the evaluated native card ourselves. Multi-Target Checks otherwise expands each single Strike again.
    const roll=await strike.variants[map].roll({target:target.object,event,altUsage:strike.item.altUsageType,options:new Set([action,marker,...frame.attackOptions]),createMessage:false,callback:async(_roll,_outcome,raw)=>{
     const data=raw.toObject();delete data._id;
     const c=data.flags?.pf2e?.context;
     if(c?.type==='attack-roll'&&c.options?.includes(marker))data.flavor=(data.flavor??'')+`<p>旋风打击 · 第 ${receipt.completed+1} 击</p>`;
     const forceful=(receipt.completed>0||map>0)&&strike.item.system.traits?.value?.includes('forceful')&&c?.type==='attack-roll'&&c.target?.token===target.uuid&&c.options?.includes(marker);
     if(forceful)data.flavor=(data.flavor??'')+forcefulDamageNote(receipt.completed+1);
     if(message.blind||message.whisper?.length){
      const privacy=restrictNativePrivacy({messageMode:c.messageMode,blind:!!data.blind,whisper:data.whisper??[]},message,game.user.id);
      data.blind=privacy.blind;data.whisper=privacy.whisper;c.messageMode=privacy.messageMode;
     }
     const saved=await game.messages.documentClass.create(data);
     if(card)throw new UserFacingError(manual);
     card=saved;
    }});
    if(!roll||!confirmed())throw new UserFacingError(manual);
   }catch(error){
    if(confirmed())receipt.completed++;
    await save('review');throw error;
   }
   sequence.record(frame,card.flags.pf2e.context.outcome);
   receipt.completed++;await save(receipt.completed===targets.length?'done':'rolling');
  }
 }
 const render=Hooks.on('renderChatMessageHTML',(message,html)=>{
  const actor=originalFeatCardActor(game,message,source,key);if(!actor)return;
  const content=(html?.[0]??html)?.querySelector('.message-content');if(!content)return;
  content.querySelector('[data-tpa-whirlwind-strike]')?.remove();
  const doc=content.ownerDocument,receipt=progress(message);
  let control;
  if(receipt){
   const lines=receiptLines(receipt,busy.has(message.id));
   if(game.user.isGM&&game.modules?.get(MODULE_ID)?.api?.capabilities?.mode==='local'&&game.modules.get('pf2e-toolbelt')?.active&&game.toolbelt?.getToolSetting?.('targetHelper','enabled')!==false){
    lines.push({text:'精简模式下，应用伤害前请在 Toolbelt 里只勾选该次打击的目标。'});
   }
   control=doc.createElement('div');control.append(cardStatusElement(doc,lines));
   if(receipt.completed)control.append(cardButtons(doc,Array.from({length:receipt.completed},(_,i)=>({label:`查看第 ${i+1} 击`,onClick:()=>{
    const marker=`${MODULE_ID}:whirlwind-strike:${message.id}:${receipt.runId}:${i}`;
    const card=Array.from(game.messages.values()).find(m=>m.isCheckRoll&&m.flags?.pf2e?.context?.options?.includes(marker));
    return showChatMessage(card?.id,{game});
   }})),{horizontal:true}));
  }
  else if(requested(message))control=cardStatusElement(doc,[{label:'旋风打击中断',text:startedBefore},{label:'下一步',text:manual}]);
  else control=cardButtons(doc,[{label:'旋风打击 · 打击选定敌人',title:'请先选定所选武器触及内的所有敌人，确认本回合可用三动作绝技。',owner:true,onClick:async(event,button)=>{
   event.preventDefault();event.stopPropagation();if(busy.has(message.id))return;
   busy.add(message.id);button.disabled=true;
   try{await run(message,actor);}catch(error){onError(error);}finally{busy.delete(message.id);button.disabled=false;}
  }}]);
  control.dataset.tpaWhirlwindStrike='';
  content.append(control);
 });
 const damage=game.modules?.get('pf2e-toolbelt')?.active?Hooks.on('preCreateChatMessage',message=>damageTarget(game,message)):undefined;
 return ()=>{Hooks.off('renderChatMessageHTML',render);if(damage!==undefined)Hooks.off('preCreateChatMessage',damage);};
}
