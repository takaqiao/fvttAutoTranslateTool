import {sha256Fallback} from '../source-hash.mjs';
import {normalizeSourceShape} from '../source-shape.mjs';

const ACTOR_REST = 'pf2e.restForTheNight';
const FEATURE = 'calendariaPartyRest';
// The 1.4.10 and 1.4.11 callbacks differ only in minified binding names.
const DEBOUNCED_REST = '4e9adf08ba155240424c50e6595e4cdc52623edfced49d0a38915a62240672e6';
const installed = new WeakMap();

function matchesDebouncedRest({fn}) {
  const source = Function.prototype.toString.call(fn);
  if (!source.includes('PF2E rest advancing 8 hours (system default)')) return false;
  try {
    return sha256Fallback(normalizeSourceShape(source)) === DEBOUNCED_REST;
  } catch (error) {
    if (error.message === 'source-shape-unsupported') return false;
    throw error;
  }
}

function restSeconds(calendar, mode, runtime) {
  const {minutesPerHour = 60, secondsPerMinute = 60, hoursPerDay = 24} = calendar.days ?? {};
  if (mode === 'automatic') return 8 * minutesPerHour * secondsPerMinute;
  if (mode === 'fixed') {
    const hours = runtime.game.settings.get('calendaria', 'restFixedHours');
    return hours * minutesPerHour * secondsPerMinute;
  }
  let targetHour = 8;
  if (mode === 'sunrise') {
    const zone = runtime.CALENDARIA.managers.WeatherManager.getActiveZone(null, runtime.game.scenes.active);
    targetHour = calendar.sunrise?.(undefined, zone) ?? targetHour;
  }
  // Calendaria targets tomorrow even if today's target hour has not yet passed.
  const {hour, minute} = runtime.CALENDARIA.api.getCurrentDateTime();
  return ((hoursPerDay - hour + targetHour) * minutesPerHour - minute) * secondsPerMinute;
}

export function installCalendariaPartyRestPatch({moduleId = 'av-v14-hotfix', runtime = globalThis, report = () => {}} = {}) {
  const {game, Hooks, CALENDARIA: calendar} = runtime;
  function skip(reason) {
    const result = {feature: FEATURE, status: 'skipped', reason};
    report(result);
    return result;
  }
  if (game?.system?.id !== 'pf2e') return skip('unsupported-system');
  if (!game.modules.get('calendaria')?.active) return skip('module-inactive');
  if (installed.has(Hooks)) return installed.get(Hooks);
  const callbacks = (Hooks.events[ACTOR_REST] ?? []).filter(matchesDebouncedRest);
  if (callbacks.length !== 1) return skip('no-matching-rest-handler');
  const {api, managers} = calendar ?? {};
  if (!managers?.TimeClock || typeof managers.WeatherManager?.getActiveZone !== 'function'
      || ['advanceTime', 'getActiveCalendar', 'getCurrentDateTime', 'isCinematicActive'].some(key => typeof api?.[key] !== 'function')) {
    return skip('unsupported-calendar-api');
  }

  const seen = new WeakSet();
  let queue = Promise.resolve();
  let active = true;
  const setting = key => game.settings.get('calendaria', key);
  const canAdvance = () => active && runtime.ATLAS?.isPrimaryGM && !managers.TimeClock.locked && setting('advanceTimeOnRest');
  async function advance() {
    if (!canAdvance()) return;
    const current = api.getActiveCalendar();
    if (!current) return;
    const seconds = restSeconds(current, setting('restAdvanceMode'), runtime);
    if (seconds <= 0) return;
    const cinematic = setting('cinematicEnabled') && setting('cinematicOnRest') && !api.isCinematicActive();
    await api.advanceTime(seconds, {cinematic});
  }
  function onRestMessage(_message, operation, userId) {
    if (operation?.restForTheNight !== true || userId !== game.user.id || seen.has(operation)) return;
    // PF2e creates all messages for one confirmed rest in the same document operation.
    seen.add(operation);
    if (canAdvance()) queue = queue.then(advance).catch(error => Hooks.onError(`${moduleId}.${FEATURE}`, error, {log: 'error'}));
  }

  const listener = Hooks.on('createChatMessage', onRestMessage);
  const [native] = callbacks;
  Hooks.off(ACTOR_REST, native.id);
  const result = {feature: FEATURE, status: 'installed', restore() {
    if (!active) return;
    active = false;
    Hooks.off('createChatMessage', listener);
    Hooks.on(ACTOR_REST, native.fn);
    installed.delete(Hooks);
  }};
  installed.set(Hooks, result);
  report(result);
  return result;
}
