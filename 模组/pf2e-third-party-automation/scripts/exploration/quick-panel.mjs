import {escapeHTML} from './proposal-panel.mjs';
import {UserFacingError} from '../errors.mjs';

function memberRow({actorUUID,name,hp,focus}) {
 const hpLimit=Math.max(0,hp.max-hp.unrecoverable);
 const stats=[`HP ${hp.value}/${hp.max}`];
 if(hpLimit<hp.max)stats.push(`可恢复至 ${hpLimit}`);
 if(focus.max>0)stats.push(`聚能 ${focus.value}/${focus.max}`);
 return `<label class="quick-recovery-member">
  <input type="checkbox" name="actorUUIDs" value="${escapeHTML(actorUUID)}" checked>
  <strong>${escapeHTML(name)}</strong><span class="quick-recovery-stats">${stats.map(escapeHTML).join(' · ')}</span>
 </label>`;
}

function dialogContent(actors,calendar) {
 const clockMessage=calendar?.status()??'';
 return `<fieldset class="quick-recovery-roster"><legend>参与休息的成员</legend>
  ${actors.length?actors.map(memberRow).join(''):'<p>当前名单没有可参与休息的角色。</p>'}
 </fieldset>
 <label class="quick-recovery-budget">时间上限
  <input type="number" name="minutes" min="0" max="1440" step="1" placeholder="不限"> 分钟
 </label>
 <p>HP 和聚能达到可恢复上限即结束。世界时间按实际用时推进。</p>
 ${calendar?.available()?`<div class="quick-recovery-clock" ${clockMessage?'':'hidden'}>
  <span role="status">${escapeHTML(clockMessage)}</span>
  <button type="button" data-quick-rest-pause ${calendar.canStop()?'':'hidden'}>暂停实时计时</button>
 </div>`:''}
 <p class="quick-recovery-validation" role="status" aria-live="polite"></p>`;
}

function selection(form) {
 const actorUUIDs=Array.from(form.querySelectorAll('input[name="actorUUIDs"]:checked'),input=>input.value);
 const field=form.elements.minutes;
 const minutes=field.value===''&&!field.validity.badInput?undefined:field.valueAsNumber;
 return {actorUUIDs,minutes};
}

function selectionError({actorUUIDs,minutes}) {
 if(!actorUUIDs.length)return '请至少勾选一名成员。';
 if(minutes!==undefined&&(!Number.isInteger(minutes)||minutes<0||minutes>1440))return '时间上限须为 0 至 1440 的整数分钟。';
 return '';
}

export function createQuickRecoveryPanel({game,quick,calendar,onError=console.error}) {
 let pending;

 async function show(actorUUIDs) {
  const user=game.user;
  const isGM=()=>user===game.user&&user?.isGM;
  const defaultParty=actorUUIDs===undefined?game.actors?.party:null;
  const checkRoster=selected=>{
   if(!defaultParty)return;
   if(game.actors?.party!==defaultParty)throw new UserFacingError('当前队伍已切换，请从新的队伍卡重新打开快速休息。');
   if(selected){
    const members=new Set(defaultParty.members.map(actor=>actor.uuid));
    if(selected.some(uuid=>!members.has(uuid)))throw new UserFacingError('有勾选的成员已离队，请重新打开快速休息，核对名单。');
   }
  };
  if(!isGM())throw new UserFacingError('请由 GM 打开快速休息。');
  const {actors}=await quick.describe(actorUUIDs,{resourcesOnly:true});
  if(!isGM())throw new UserFacingError('请由 GM 打开快速休息。');
  checkRoster();

  let settlement;
  const buttons=[
   {action:'settle',label:'结算休息',icon:'fa-solid fa-campground',type:'submit',default:true,disabled:!actors.length||!!calendar?.status(),
    callback:(_event,button)=>{
     if(settlement)return settlement.catch(()=>false);
     const request=selection(button.form);
     if(selectionError(request)||calendar?.status())return false;
     button.disabled=true;
     button.textContent='正在结算…';
     settlement=(async()=>{
      if(!isGM())throw new UserFacingError('请由 GM 结算快速休息。');
      checkRoster(request.actorUUIDs);
      return quick.submit(request);
     })();
     // DialogV2 closes after the callback resolves. Report any error through open().
     return settlement.catch(()=>false);
    }},
   {action:'cancel',label:'取消',type:'button',callback:()=>false}
  ];
  let stopWatching;
  await foundry.applications.api.DialogV2.wait({
   classes:['tpa-quick-recovery'],window:{title:'快速休息'},position:{width:510},
   content:dialogContent(actors,calendar),buttons,rejectClose:false,
   render:(_event,dialog)=>{
    const form=dialog.element.querySelector('form'),submit=form.querySelector('button[data-action="settle"]');
    const validation=form.querySelector('.quick-recovery-validation');
    const clock=form.querySelector('.quick-recovery-clock'),pause=clock?.querySelector('button');
    const update=()=>{
     if(settlement)return;
     const message=selectionError(selection(form));
     const clockMessage=calendar?.status()??'';
     if(clock){
      clock.hidden=!clockMessage;
      clock.querySelector('span').textContent=clockMessage;
      pause.hidden=!calendar.canStop();
     }
     submit.disabled=!!message||!!clockMessage;
     validation.textContent=message;
    };
    pause?.addEventListener('click',()=>{
     if(!isGM())return;
     calendar.stop();
     update();
    });
    stopWatching?.();
    form.addEventListener('input',update);
    if(clock)stopWatching=calendar.watch(update);
    else update();
   }
  }).finally(()=>stopWatching?.());
  if(!settlement)return;
  const result=await settlement;
  if(!isGM())return result;
  if(result.status==='noop'){
   ui.notifications.info(['本次休息未推进时间。',...result.notes].join(' '));
  }else if(result.summarySaved===false){
   await foundry.applications.api.DialogV2.wait({
    window:{title:'快速休息 · 本次结果（本地）'},content:result.summaryHTML,
    buttons:[{action:'close',label:'关闭',default:true}],rejectClose:false
   });
  }else if(result.status==='partial'){
   ui.notifications.warn('本次休息结算中断，详情见你的私聊结果卡。');
  }
  return result;
 }

 function open(actorUUIDs) {
  pending??=show(actorUUIDs).catch(onError).finally(()=>{pending=undefined;});
  return pending;
 }

 return {open};
}
