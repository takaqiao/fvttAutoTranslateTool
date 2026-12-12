import {MODULE_ID} from './rules.mjs';
import {publicTargetName} from './native-context.mjs';
import {canReadCard,canSeeToken} from './card-markup.mjs';
import {originalFeatCardActor,claimFeatCard,selectedTargetList} from './selected-target-card.mjs';
import {nativeRollEvent} from './manual-native-roll.mjs';
import {attackNumberLabel,maneuverMaps,strikeChoiceField} from './strike-choice-fields.mjs';
import {AlreadyHandledError,UserFacingError} from './errors.mjs';
import {reportError} from './usage-events.mjs';

const source='Compendium.pf2e.feats-srd.Item.goFxIDlbWd8GN0kj';
const flag=`flags.${MODULE_ID}.clearTheWay`;
const progress=message=>message.flags?.[MODULE_ID]?.clearTheWay;
const claims=message=>message?.flags?.[MODULE_ID]?.clearTheWayClaims??{};
const started=message=>!!progress(message)||Object.keys(claims(message)).length>0;
const manualClaim='这张卡的推撞请求不止一个。请先看已掷的推撞卡，手动完成余下推撞。';
const movement='按推撞结果处理位移。随后可行进至多半速，只有被成功推撞的生物无法因这段行进触发反应。每次推撞尝试都计入后续 MAP。';

function originalActor(game,message,showProgress=false){
 return originalFeatCardActor(game,message,source,showProgress?'clearTheWay':null);
}

function checkTargets({game,canvas,message,actor,targets}){
 if(game.messages.get(message.id)!==message||originalActor(game,message)!==actor)throw new UserFacingError('专长卡、角色或所有权已改变。');
 if(actor.canAct===false||!actor.itemTypes.weapon.some(w=>w.isEquipped&&w.isMelee&&w.handsHeld===2))throw new UserFacingError('猪突猛进需要能够行动，并且正双手持用一件近战武器。');
 const scene=canvas?.scene,origin=scene?.tokens.get(message.speaker.token);
 if(scene?.id!==message.speaker.scene||origin?.actor!==actor)throw new UserFacingError('请在专长卡对应的场景和角色指示物上使用猪突猛进。');
 if(!targets.length||targets.length>5)throw new UserFacingError('请用 T 选定一至五个相邻生物，再点这张卡上的推撞按钮。');
 if(game.modules?.get('pf2e-multi-target-checks')?.active&&game.user.targets.size>1)throw new UserFacingError('Multi-Target Checks 会对当前多选目标重复处理检定。请逐次只选一个目标，手动推撞，每次都用同一个 MAP。');
 // Shove takes the actor's first active origin. StatisticCheck reselects its target from the actor as well.
 const origins=actor.getActiveTokens(false,true);
 if(origins.length!==1||origins[0]!==origin)throw new UserFacingError('推撞无法确定发起者的指示物。请按正确的指示物、强韧 DC 和修正手动掷运动。');
 for(const token of targets){
  if(!token||scene.tokens.get(token.id)!==token||token.object?.document!==token||token.actor===actor||!token.actor?.isOfType('creature'))throw new UserFacingError('目标必须是本场景中其他生物的指示物。');
  const active=token.actor.getActiveTokens(true,true);
  if(active.length!==1||active[0]!==token)throw new UserFacingError('推撞无法确定目标指示物。请按正确的指示物、强韧 DC 和修正手动掷运动。');
  if(!Number.isFinite(token.actor.getStatistic('fortitude')?.dc?.value))throw new UserFacingError('目标没有可用的强韧 DC，请手动掷运动。');
 }
 return origin;
}

async function chooseShoveSetup({names}){
 const choice=await foundry.applications.api.DialogV2.wait({
  window:{title:'猪突猛进 · 确认推撞目标'},classes:['tpa-native-choice'],
  content:selectedTargetList(names)+'<p>确认这些生物都与你相邻且可被推撞。按当前掷骰模式，为每个目标各掷一次运动，对抗其强韧 DC。每次都按下面选的攻击次数算 MAP。</p>'+strikeChoiceField('map',attackNumberLabel,maneuverMaps)+'<label><input type="checkbox" name="adjust"> 逐目标调整修正</label>',
  buttons:[{action:'roll',label:'开始推撞',callback:(event,button)=>({map:Number(button.form.elements.map.value),adjust:button.form.elements.adjust.checked,secret:event.ctrlKey||event.metaKey})},
   {action:'cancel',label:'取消',callback:()=>false}],rejectClose:false,
 });
 return choice||null;
}

function confirmedCheck(results,{game,actor,origin,target,marker}){
 const card=results?.length===1&&results[0]?.message,context=card?.flags?.pf2e?.context;
 if(!card?.id||game.messages.get(card.id)!==card||card.author?.id!==game.user.id||card.speaker?.actor!==actor.id||
    context?.type!=='skill-check'||context.origin?.token!==origin.uuid||context.target?.token!==target.uuid||context.target.actor!==target.actor.uuid||
    context.dc?.slug!=='fortitude'||!Number.isFinite(context.dc.value)||!context.options?.includes(marker)||!context.options.includes('action:shove')||
    !['criticalFailure','failure','success','criticalSuccess'].includes(context.outcome))throw new UserFacingError('请先看这个目标的运动检定卡和强韧 DC，再手动处理余下目标。');
 return card;
}

const numberedTarget=index=>`第 ${index+1} 个目标`;
function progressText(receipt,names){
 names??=Array.from({length:receipt.total},(_,index)=>numberedTarget(index));
 const count=receipt.completed,next=names[count];
 const lines=[`${attackNumberLabel}：${maneuverMaps[receipt.map].label}。已收到 ${count}/${names.length} 张推撞卡。`];
 if(count)lines.push('已掷：'+names.slice(0,count).join('、')+'。');
 if(receipt.state==='result')lines.push('请先看最后一张推撞卡：大失败时发起者倒地，再决定余下推撞和行进。');
 if(next){
  if(receipt.state==='rolling')lines.push('掷骰窗口还开着时请等候。若操作中断，请看下面的目标。');
  if(receipt.state==='rolling'||receipt.state==='review')lines.push(`请先看「${next}」是否已经掷过。`);
  lines.push('余下目标请按原顺序手动完成：'+names.slice(count).join('、')+'。');
 }
 lines.push(movement);
 return lines.join(' ');
}

export function registerClearTheWay({game,Hooks,canvas=globalThis.canvas,chooseSetup=chooseShoveSetup,locks=globalThis.navigator?.locks,onError=reportError}){
 const busy=new Set(),namesByCard=new WeakMap();
 function targetLabel(token,index){
  const name=canSeeToken(token,game.user)?publicTargetName(token,{game}):'目标';
  return name==='目标'?numberedTarget(index):name;
 }
 async function run(message,actor){
  if(started(message))return;
  const targets=Array.from(game.user.targets,t=>t.document);
  const context={game,canvas,message,actor,targets};
  checkTargets(context);
  const shove=game.pf2e?.actions?.get('shove')?.toActionVariant?.({cost:'free'});
  if(typeof shove?.use!=='function')throw new UserFacingError('推撞动作不可用，请逐个目标手动掷运动对抗强韧 DC。');
  const names=targets.map(targetLabel),setup=await chooseSetup({names}),map=setup?.map;
  if(![0,1,2].includes(map)||started(message))return;
  checkTargets(context);
  if(game.user.targets.size!==targets.length||targets.some(t=>!game.user.targets.has(t.object)))throw new UserFacingError('确认期间选敌已改变，请重新确认目标。');
  const runId=foundry.utils.randomID(),marker=`${MODULE_ID}:clear-the-way:${message.id}:${runId}`;
  const receipt={runId,map,total:targets.length,completed:0,state:'rolling'};
  await claimFeatCard(game,message,'clearTheWay',runId,manualClaim);
  namesByCard.set(message,{runId,labels:targets.map((t,i)=>({id:t.id,actor:t.actor.uuid,name:names[i]}))});
  await message.update({[flag]:receipt});
  function assertRun(){if(progress(message)?.runId!==runId||game.messages.get(message.id)!==message)throw new UserFacingError('这张卡或本次推撞记录已改变，请先看已掷的推撞卡。');}
  async function save(state){assertRun();receipt.state=state;await message.update({[flag]:{...receipt}});}
  for(const target of targets){
   assertRun();
   let origin;
   try{origin=checkTargets({...context,targets:[target]});}
   catch(error){await save('stopped');throw error;}
   let card;
   try{
    const event=nativeRollEvent(game);
    if(!setup.adjust)event.shiftKey=!event.shiftKey;
    event.ctrlKey=setup.secret===true;
    const result=await shove.use({actors:[actor],target:target.object,multipleAttackPenalty:map,event,
     rollOptions:[marker,'action:free']});
    card=confirmedCheck(result,{game,actor,origin,target,marker});
   }catch(error){await save('review');throw error;}
   receipt.completed++;
   const concealed=card.blind||card.whisper?.length||card.isContentVisible===false||game.pf2e?.settings?.metagame?.results===false;
   if(concealed||card.flags.pf2e.context.outcome==='criticalFailure'){await save('result');return;}
   await save(receipt.completed===targets.length?'done':'rolling');
  }
 }

 const hook=Hooks.on('renderChatMessageHTML',(message,html)=>{
  if(!canReadCard(message,game.user))return;
  const actor=originalActor(game,message,true);
  if(!actor)return;
  const root=html?.[0]??html,content=root?.querySelector('.message-content');
  if(!content)return;
  content.querySelector('[data-tpa-clear-the-way]')?.remove();
  const receipt=progress(message),requests=Object.values(claims(message)),doc=content.ownerDocument,control=doc.createElement(receipt||requests.length?'p':'button');
  control.dataset.tpaClearTheWay='';
  if(receipt?.state==='done')control.textContent=movement;
  else if(receipt){
   const local=namesByCard.get(message);
   // A redraw must not expose a newly hidden target or a replacement token.
   const names=local&&local.runId===receipt.runId?local.labels.map(({id,actor,name},index)=>{
    const token=game.scenes.get(message.speaker.scene)?.tokens.get(id);
    return token?.actor?.uuid===actor&&targetLabel(token,index)===name?name:numberedTarget(index);
   }):undefined;
   control.textContent=progressText(receipt,names);
  }else if(requests.length)control.textContent=requests.length>1||requests.includes('review')?manualClaim:'已收到推撞请求，请等掷骰窗口结算。若已中断，请先看已掷的推撞卡，再手动完成余下推撞。';
  else {
   control.type='button';control.textContent='猪突猛进 · 推撞选定目标';
   control.addEventListener('click',async event=>{
    event.preventDefault();event.stopPropagation();
    if(busy.has(message.id))return;
    busy.add(message.id);control.disabled=true;
    try{
     if(locks)await locks.request(`${MODULE_ID}:${game.world.id}:clear-the-way:${message.id}`,{ifAvailable:true},lock=>{
      if(!lock)throw new AlreadyHandledError('另一窗口正在处理这张猪突猛进卡。');
      return run(message,actor);
     });
     else await run(message,actor);
    }catch(error){onError(error);}finally{busy.delete(message.id);control.disabled=false;}
   });
  }
  content.append(control);
 });
 return ()=>Hooks.off('renderChatMessageHTML',hook);
}
