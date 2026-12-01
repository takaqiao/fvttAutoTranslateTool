import {UserFacingError} from '../errors.mjs';
export function createQuickCalendar({game,Hooks}){
 const calendar=()=>game.modules?.get('calendaria')?.active?globalThis.CALENDARIA:null;
 const api=()=>calendar()?.api;
 const canStop=clock=>typeof clock?.isClockRunning==='function'&&typeof clock.stopClock==='function'&&clock.isClockRunning();
 function pendingBatch(){
  // stopClock returns before the final accumulated batch reaches Foundry.
  const predicted=calendar()?.managers?.TimeClock?.predictedWorldTime;
  return Number.isFinite(predicted)&&predicted!==game.time.worldTime;
 }
 function status(){
  const clock=api();
  if(typeof clock?.isClockRunning!=='function')return '';
  if(clock.isClockRunning()){
   return typeof clock.stopClock==='function'?
    'Calendaria 正在实时计时。请先暂停，休息后可在 Calendaria 恢复计时。':
    'Calendaria 正在实时计时。请从 Calendaria 计时器暂停，再结算休息。';
  }
  if(pendingBatch())return 'Calendaria 正在提交最后一批走时，请稍候。';
  return '';
 }
 return {
  available:()=>typeof api()?.isClockRunning==='function',
  status,
  canStop:()=>canStop(api()),
  stop:()=>{const clock=api();if(canStop(clock))clock.stopClock();},
  check(){const message=status();if(message)throw new UserFacingError(message);},
  watch(update){
   const events=['calendaria.clockStartStop','calendaria.worldTimeUpdated'];
   let timer;
   function changed(){
    clearTimeout(timer);
    update();
    // A failed clock flush also clears its pending seconds, without emitting a time update.
    const clock=api();
    if(typeof clock?.isClockRunning==='function'&&clock.isClockRunning()===false&&pendingBatch())timer=setTimeout(changed,500);
   }
   const ids=events.map(name=>Hooks?.on(name,changed));
   changed();
   return ()=>{
    clearTimeout(timer);
    events.forEach((name,i)=>{if(ids[i]!==undefined)Hooks.off(name,ids[i]);});
   };
  }
 };
}
