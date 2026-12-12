import test from 'node:test';
import assert from 'node:assert/strict';
import {exclusive, runApplyCheck} from '../../scripts/main/apply.mjs';
import {actorDoc, applyEnvironment, makeCopy, refOf} from '../helpers/apply-environment.mjs';
import {OWN_FLAG} from '../../scripts/lib/rules.mjs';

class Application {
  async render() { this.body = await this._renderHTML(); this.rendered = true; return this; }
  bringToFront() {}
  element = {querySelectorAll: () => []};
}

async function setup() {
  const env = applyEnvironment();
  const dialogs = [], notifications = [];
  foundry.applications.api = {ApplicationV2: Application, DialogV2: {
    async wait(options) { dialogs.push(options); return env.choice; },
    async confirm(options) { dialogs.push(options); return env.confirm; },
  }};
  ui.notifications.info = ui.notifications.warn = ui.notifications.error = message => notifications.push(message);
  globalThis.document = {createElement: () => ({innerHTML: ''}), querySelectorAll: () => []};
  const api = await import('../../scripts/main/panel.mjs');
  return Object.assign(env, {dialogs, notifications, ...api});
}

function click(panel, label) {
  const buttons = [...panel.body.innerHTML.matchAll(/<button[^>]*data-index="(\d+)"[^>]*>(.*?)<\/button>/g)];
  const button = buttons.find(([, , text]) => text === label);
  assert.ok(button, `missing button: ${label}`);
  return panel.runAction({dataset: {index: button[1]}});
}

test('login lists only actionable copies and offers no bulk action for review-only submissions', async () => {
  const env = await setup();
  const paused = {actorId: 'paused', reason: 'paused', copy: null};
  await env.showPendingDialog([paused]);
  assert.equal(env.dialogs.length, 0);
  const old = env.mapped('old');
  await env.showPendingDialog([paused,
    {actorId: null, reason: 'new', copy: makeCopy('new-hero', 'new', {replaces: 'old'})},
    {actorId: old.id, reason: 'stale', copy: makeCopy('old')},
    {actorId: old.id, reason: 'pred', copy: makeCopy('old'), message: '<历史未发布>'},
    {actorId: old.id, reason: 'error', copy: null, message: 'HTTP 503'},
  ]);
  const [dialog] = env.dialogs;
  assert.match(dialog.window.title, /4 项/);
  assert.deepEqual(dialog.buttons.map(button => button.action), ['review', 'later']);
  assert.equal(dialog.buttons.find(button => button.default).action, 'review');
  assert.match(dialog.content, /替换.*main-old/);
  assert.match(dialog.content, /不再提醒/);
  assert.match(dialog.content, /&lt;历史未发布&gt;/);
  assert.doesNotMatch(dialog.content, /暂停|全部套用/);
  assert.deepEqual(env.writes, []);
});

test('the count and the actual batch include conflicts and whole cards, but skip errors, stale and new cards', async () => {
  const env = await setup();
  const force = env.mapped('force');
  const conflict = env.mapped('conflict');
  const old = env.mapped('old');
  const whole = env.publishCopy(makeCopy('force', 'force'));
  conflict.system.details.xp.value = 1000;
  conflict.system.abilities = {str: {mod: 2}};
  const source = actorDoc('conflict');
  source.system.details.level.value = 3;
  source.system.abilities = {str: {mod: 4}};
  const level = env.publishCopy(makeCopy('conflict', 'level', {level: 3}), source);
  const {pending} = await runApplyCheck({trigger: 'ready'});
  assert.deepEqual(pending.map(item => item.reason), ['force', 'conflict']);
  assert.deepEqual(env.writes, []);
  env.choice = 'all';
  await env.showPendingDialog([...pending,
    {actorId: old.id, reason: 'stale', copy: makeCopy('old')},
    {actorId: old.id, reason: 'error', copy: makeCopy('old'), message: '重试'},
    {actorId: null, reason: 'new', copy: makeCopy('new-hero', 'new')},
    {actorId: null, reason: 'paused', copy: null},
  ]);
  const [dialog] = env.dialogs;
  assert.match(dialog.window.title, /5 项/);
  const bulk = dialog.buttons.find(button => button.action === 'all');
  assert.match(bulk.label, /2 项/);
  assert.match(bulk.label, /覆盖/);
  assert.equal(dialog.buttons.find(button => button.default).action, 'review');
  assert.match(dialog.content, /3 项.*逐张/);
  assert.match(dialog.content, /血量.*物品.*金币/);
  assert.match(dialog.content, /冲突.*查看变动/);
  assert.deepEqual(force._source.flags[OWN_FLAG].applied.ref, refOf(whole));
  assert.deepEqual(conflict._source.flags[OWN_FLAG].applied.ref, refOf(level));
  assert.deepEqual([...new Set(env.writes.map(write => write.id))], [force.id, conflict.id]);
  assert.equal(env.messages.length, 2);
  assert.match(env.notifications[0], /套用.*2 项/);
});

test('an already-applied copy is counted as skipped, without replacing the undo point', async () => {
  const env = await setup();
  const actor = env.mapped('old');
  const copy = makeCopy('old');
  actor._source.flags[OWN_FLAG] = {applied: {ref: refOf(copy), undoPath: 'saved'}};
  env.choice = 'all';
  await env.showPendingDialog([{actorId: actor.id, reason: 'same-level', copy}]);
  assert.match(env.notifications[0], /跳过.*1 项/);
  assert.doesNotMatch(env.notifications[0], /套用.*1 项/);
  assert.deepEqual(env.writes, []);
  assert.equal(actor._source.flags[OWN_FLAG].applied.undoPath, 'saved');
});

test('a queued batch cannot start writing after another GM takes over', async () => {
  const env = await setup();
  const actor = env.mapped('old');
  const copy = env.publishCopy(makeCopy('old', 'force'));
  const gate = Promise.withResolvers();
  const blocked = exclusive(() => gate.promise);
  env.choice = 'all';
  const batch = env.showPendingDialog([{actorId: actor.id, reason: 'force', copy}]);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(env.dialogs.length, 1);
  game.users.activeGM = {isSelf: false, name: 'GM2'};
  gate.resolve();
  await Promise.all([blocked, batch]);
  assert.deepEqual(env.writes, []);
  assert.deepEqual(env.messages, []);
  assert.match(env.notifications.join(''), /GM2/);
});

test('a handoff during a batch lets the current write finish but stops the next one', async () => {
  const env = await setup();
  const first = env.mapped('first');
  const second = env.mapped('second');
  const copy = env.publishCopy(makeCopy('first', 'force'));
  env.publishCopy(makeCopy('second', 'force'));
  const {pending} = await runApplyCheck({trigger: 'ready'});
  env.choice = 'all';
  env.failures.update = () => {
    game.users.activeGM = {isSelf: false, name: 'GM2'};
    return false;
  };
  await env.showPendingDialog(pending);
  assert.deepEqual(first._source.flags[OWN_FLAG].applied.ref, refOf(copy));
  assert.equal(second._source.flags[OWN_FLAG], undefined);
  assert.deepEqual([...new Set(env.writes.map(write => write.id))], [first.id]);
  assert.equal(env.messages.length, 1);
  assert.match(env.notifications.join(''), /GM2/);
});

test('whole-card confirmation identifies the target, and handoff during confirmation cancels the write', async () => {
  const env = await setup();
  env.mapped('source');
  env.publishCopy(makeCopy('source', 'force'));
  await runApplyCheck({trigger: 'tick'});
  const panel = await env.openPanel();
  await click(panel, '整卡覆盖');
  assert.match(env.dialogs[0].content, /main-source.*血量.*物品.*金币/s);
  assert.match(env.dialogs[0].content, /经验/);
  assert.deepEqual(env.writes, []);
  foundry.applications.api.DialogV2.confirm = async () => {
    game.users.activeGM = {isSelf: false, name: '<接手 GM>'};
    return true;
  };
  await click(panel, '整卡覆盖');
  assert.deepEqual(env.writes, []);
  assert.match(env.notifications.join(''), /&lt;接手 GM&gt;/);
  assert.doesNotMatch(panel.body.innerHTML, /没有待处理|整卡覆盖/);
  assert.match(panel.body.innerHTML, /只读|只能看/);
});

test('a retry only rereads the panel, even if a submitted upgrade is now auto-eligible', async () => {
  const env = await setup();
  const actor = env.mapped('source');
  env.files.delete('meta.json');
  await runApplyCheck({trigger: 'tick'});
  const panel = await env.openPanel();
  assert.match(panel.body.innerHTML, /重新读取/);
  env.files.set('meta.json', env.meta);
  actor._source.system.details.xp.value = 1000;
  env.publishCopy(makeCopy('source', 'level', {level: 3}));
  await panel.constructor.DEFAULT_OPTIONS.actions.retry.call(panel, {}, {});
  assert.match(panel.body.innerHTML, /尚未检查/);
  assert.doesNotMatch(panel.body.innerHTML, /没有待处理/);
  assert.deepEqual(env.writes, []);
  assert.deepEqual(env.messages, []);
  assert.ok(!env.requests.some(path => path.includes('copies/')));
});

test('secondary GM sees read-only status instead of a false empty result', async () => {
  const env = await setup();
  env.mapped('source');
  await runApplyCheck({trigger: 'tick'});
  let panel = await env.openPanel();
  assert.match(panel.body.innerHTML, /没有待处理/);
  game.users.activeGM = {isSelf: false, name: '<GM2>'};
  panel = await env.openPanel();
  assert.match(panel.body.innerHTML, /&lt;GM2&gt;/);
  assert.match(panel.body.innerHTML, /只读|只能看/);
  assert.doesNotMatch(panel.body.innerHTML, /没有待处理|上次检查/);
  assert.deepEqual(env.writes, []);
});

test('a failure reading other working cards keeps mapped cards visible and offers a read-only retry', async () => {
  const env = await setup();
  const actor = env.mapped('mapped');
  await runApplyCheck({trigger: 'tick'});
  env.meta.working.extra = {name: 'Extra', owner: 'char-player', hash: 'extra', readAt: 1234};
  const read = globalThis.fetch;
  globalThis.fetch = url => {
    if (url.endsWith('working/extra.json')) throw new Error('<offline>');
    return read(url);
  };
  const panel = await env.openPanel();
  assert.match(panel.body.innerHTML, /&lt;offline&gt;/);
  assert.match(panel.body.innerHTML, /重新读取/);
  assert.ok(panel.body.innerHTML.includes(actor.name));
  globalThis.fetch = read;
  env.files.set('working/extra.json', {doc: actorDoc('extra')});
  await panel.constructor.DEFAULT_OPTIONS.actions.retry.call(panel, {}, {});
  assert.match(panel.body.innerHTML, /Extra/);
  assert.doesNotMatch(panel.body.innerHTML, /offline|重新读取/);
  assert.deepEqual(env.writes, []);
});

test('a successful application is not reported as a failed write when the next check loses its connection', async t => {
  const env = await setup();
  const actor = env.mapped('source');
  const copy = env.publishCopy(makeCopy('source'));
  await runApplyCheck({trigger: 'tick'});
  const panel = await env.openPanel();
  const read = globalThis.fetch;
  globalThis.fetch = url => {
    if (env.messages.length) throw new Error('HTTP 503');
    return read(url);
  };
  t.mock.method(console, 'error', () => {});
  await click(panel, '套用');
  assert.deepEqual(actor._source.flags[OWN_FLAG].applied.ref, refOf(copy));
  assert.match(env.notifications.join(''), /操作已完成.*检查失败.*503/);
  assert.doesNotMatch(env.notifications.join(''), /同步操作失败/);
  assert.match(panel.body.innerHTML, /重新读取/);
  assert.equal(env.messages.length, 1);
});
