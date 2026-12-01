import {createHpPools} from './hp-pool.mjs';
import {createQuickRest} from './quick-rest.mjs';
import {createQuickRecoveryPanel} from './quick-panel.mjs';
import {createQuickCalendar} from './quick-calendar.mjs';
import {UserFacingError} from '../errors.mjs';

export function createQuickExploration({game, Hooks, fromUuid, hpPools, onError}) {
 const calendar=createQuickCalendar({game,Hooks});
 const quick=createQuickRest({game,fromUuid,hpPools:hpPools??createHpPools({game}),checkClock:calendar.check});
 const panel=createQuickRecoveryPanel({game,quick,calendar,onError});

 function open(uuids) {
  if(!game.user?.isGM)throw new UserFacingError('请由 GM 打开快速休息。');
  return panel.open(uuids);
 }

 return {open,quick,api:Object.freeze({version:1,open,quick})};
}
