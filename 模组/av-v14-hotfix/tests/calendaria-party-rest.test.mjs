import assert from 'node:assert/strict';
import test from 'node:test';
import {installCalendariaPartyRestPatch} from '../scripts/patches/calendaria-party-rest.mjs';
import {nativeHooks} from './hook-harness.mjs';

const ACTOR_REST = 'pf2e.restForTheNight';
// Calendaria 1.4.11 callback, Copyright (c) 2025 3 Death Saves (MIT).
const native = function Fm(){if(!ATLAS.isPrimaryGM)return;if(Mm)return;if(Mm=setTimeout(()=>{Mm=null},500),ct.locked)return void ATLAS.log(2,"PF2E rest time advancement blocked (clock locked)");if(!game.settings.get(e.ID,n.ADVANCE_TIME_ON_REST))return;const t=jc.getActiveCalendar();if(!t)return;const a=t.days?.minutesPerHour??60,o=t.days?.secondsPerMinute??60,i=game.settings.get(e.ID,n.REST_ADVANCE_MODE);if("automatic"===i){const e=8*a*o;return qd.gatedAdvance(e,{source:"rest"}),void ATLAS.log(3,"PF2E rest advancing 8 hours (system default)")}if("fixed"===i){const t=game.settings.get(e.ID,n.REST_FIXED_HOURS);if(t<=0)return void ATLAS.log(3,"PF2E rest time advancement suppressed (fixed hours = 0)");const i=t*a*o;return qd.gatedAdvance(i,{source:"rest"}),void ATLAS.log(3,`PF2E rest advancing ${t} hours`)}const s=xm(t,i),r=Nl(),l=r.hour*a+r.minute,c=s*a,d=(t.days?.hoursPerDay??24)*a-l+c;qd.gatedAdvance(d*o,{source:"rest"}),ATLAS.log(3,`PF2E rest advancing ${d} minutes to ${s}:00`)};
const flush = () => new Promise(resolve => setImmediate(resolve));

function environment({mode = 'automatic', registered = [native]} = {}) {
  const Hooks = nativeHooks();
  for (const fn of registered) Hooks.on(ACTOR_REST, fn);
  const settings = {restAdvanceMode: mode, restFixedHours: 3, advanceTimeOnRest: true, cinematicOnRest: true, cinematicEnabled: true};
  const zone = {}, activeScene = {}, errors = [], writes = [];
  let time = 20 * 3600;
  const runtime = {
    Hooks, ATLAS: {isPrimaryGM: true},
    game: {system: {id: 'pf2e'}, user: {id: 'local'}, scenes: {active: activeScene},
      modules: new Map([['calendaria', {active: true}]]), settings: {get: (_id, key) => settings[key]}},
    CALENDARIA: {managers: {TimeClock: {locked: false}, WeatherManager: {getActiveZone(id, scene) {
      assert.equal(id, null); assert.equal(scene, activeScene); return zone;
    }}}, api: {
      getActiveCalendar: () => ({sunrise(_date, localZone) { assert.equal(localZone, zone); return 6.5; }}),
      getCurrentDateTime: () => ({hour: Math.floor(time / 3600) % 24, minute: Math.floor(time / 60) % 60}),
      isCinematicActive: () => false,
      async advanceTime(delta, options) {
        const target = time + delta;
        writes.push({delta, ...options});
        await flush();
        time = target;
      },
    }},
  };
  Hooks.onError = (_name, error) => errors.push(error.message);
  return {runtime, Hooks, settings, writes, errors, api: runtime.CALENDARIA.api,
    install: () => installCalendariaPartyRestPatch({runtime}),
    message: (op = {restForTheNight: true}, user = 'local') => Hooks.callAll('createChatMessage', {}, op, user),
    time: () => time};
}

test('one operation advances once and a second operation waits for the first write', async () => {
  const c = environment();
  let actorEvents = 0;
  c.Hooks.on(ACTOR_REST, () => actorEvents++);
  assert.equal(c.install().status, 'installed');
  const operation = {restForTheNight: true};
  for (let i = 0; i < 6; i++) { c.Hooks.callAll(ACTOR_REST, {}); c.message(operation); }
  c.message();
  await flush(); await flush(); await flush();
  assert.equal(actorEvents, 6);
  assert.deepEqual(c.writes, Array(2).fill({delta: 28800, cinematic: true}));
  assert.equal(c.time(), 36 * 3600);
});

for (const [mode, deltas] of Object.entries({fixed: [10800, 10800], newDay: [43200, 86400], sunrise: [37800, 86400]})) {
  test(`${mode} uses the active calendar after the previous operation completes`, async () => {
    const c = environment({mode}); c.install(); c.message(); c.message();
    await flush(); await flush(); await flush();
    assert.deepEqual(c.writes.map(w => w.delta), deltas);
  });
}

test('custom calendar units, fixed zero, ordinary chat, permissions, lock and cinematic settings', async () => {
  const c = environment({mode: 'fixed'}); c.install();
  c.api.getActiveCalendar = () => ({days: {minutesPerHour: 40, secondsPerMinute: 30}});
  c.message({}); c.message({restForTheNight: 1}); c.message({restForTheNight: true}, 'other');
  c.runtime.ATLAS.isPrimaryGM = false; c.message(); c.runtime.ATLAS.isPrimaryGM = true;
  c.runtime.CALENDARIA.managers.TimeClock.locked = true; c.message(); c.runtime.CALENDARIA.managers.TimeClock.locked = false;
  c.settings.advanceTimeOnRest = false; c.message(); c.settings.advanceTimeOnRest = true;
  c.settings.restFixedHours = 0; c.message(); await flush();
  c.settings.restFixedHours = 2; c.settings.cinematicEnabled = false; c.message(); await flush(); await flush();
  c.settings.cinematicEnabled = true; c.settings.cinematicOnRest = false; c.message(); await flush(); await flush();
  c.settings.cinematicOnRest = true; c.api.isCinematicActive = () => true; c.message(); await flush(); await flush();
  assert.deepEqual(c.writes, Array(3).fill({delta: 2400, cinematic: false}));
});

test('queued operations recheck authority and recover after a failed write', async () => {
  const c = environment(); c.install();
  const advance = c.api.advanceTime;
  let reject;
  c.api.advanceTime = () => new Promise((_resolve, fail) => { reject = fail; });
  c.message(); c.message(); await flush();
  c.runtime.ATLAS.isPrimaryGM = false;
  reject(new Error('clock write failed')); await flush();
  c.api.advanceTime = advance; c.runtime.ATLAS.isPrimaryGM = true; c.message(); await flush(); await flush();
  assert.deepEqual(c.errors, ['clock write failed']);
  assert.equal(c.writes.length, 1);
});

test('unrelated hooks, an already-repaired release and incomplete integrations stay native', () => {
  for (const registered of [[], [() => {}], [native, native]]) {
    const c = environment({registered});
    assert.equal(c.install().reason, 'no-matching-rest-handler');
    assert.deepEqual(Array.from(c.Hooks.events[ACTOR_REST] ?? [], e => e.fn), registered);
    assert.equal(c.Hooks.events.createChatMessage, undefined);
  }
  const c = environment();
  c.runtime.game.system.id = 'pf1'; assert.equal(c.install().reason, 'unsupported-system');
  c.runtime.game.system.id = 'pf2e'; c.runtime.game.modules.get('calendaria').active = false;
  assert.equal(c.install().reason, 'module-inactive');
  c.runtime.game.modules.get('calendaria').active = true; delete c.api.advanceTime;
  assert.equal(c.install().reason, 'unsupported-calendar-api');
  assert.equal(c.Hooks.events[ACTOR_REST][0].fn, native);
});

test('minifier renames keep the fix but changed native timing keeps the upstream hook', () => {
  const source = native.toString();
  const renamed = Function(`return (${source.replaceAll('Fm', 'Rm').replaceAll('jc.', 'Wc.')})`)();
  assert.equal(environment({registered: [renamed]}).install().status, 'installed');
  const changed = Function(`return (${source.replace('},500)', '},900)')})`)();
  const c = environment({registered: [changed]});
  assert.equal(c.install().reason, 'no-matching-rest-handler');
  assert.equal(c.Hooks.events[ACTOR_REST][0].fn, changed);
});

test('repeat installs reuse the listener and restoring it cancels pending work', async () => {
  const c = environment();
  const first = c.install(); assert.equal(c.install(), first);
  c.message(); first.restore(); first.restore(); await flush();
  assert.equal(c.writes.length, 0);
  assert.equal(c.Hooks.events.createChatMessage.length, 0);
  assert.deepEqual(Array.from(c.Hooks.events[ACTOR_REST], e => e.fn), [native]);
});
