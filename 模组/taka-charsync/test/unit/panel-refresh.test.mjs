import test from 'node:test';
import assert from 'node:assert/strict';
import {applyForce, runApplyCheck} from '../../scripts/main/apply.mjs';
import {OWN_FLAG} from '../../scripts/lib/rules.mjs';
import {actorDoc, applyEnvironment, makeCopy, refOf} from '../helpers/apply-environment.mjs';

class Application {
  async render() { this.body = await this._renderHTML(); this.rendered = true; return this; }
  bringToFront() {}
  element = {querySelectorAll: () => []};
}

test('a button detached by a tick cannot apply the next actor now occupying the same index', async () => {
  const env = applyEnvironment();
  env.mapped('first');
  env.mapped('second');
  env.publishCopy(makeCopy('first'));
  env.publishCopy(makeCopy('second'));
  foundry.applications.api = {ApplicationV2: Application};
  globalThis.document = {createElement: () => ({innerHTML: ''}), querySelectorAll: () => []};
  const {openPanel, checkNow} = await import('../../scripts/main/panel.mjs');
  const panel = await openPanel();
  const firstApply = () => panel.body.innerHTML.match(/<button[^>]*data-index="(\d+)"[^>]*>套用<\/button>/)[1];
  const index = firstApply();
  const old = {dataset: {index}, isConnected: false};
  env.files.delete('copies/first.json');
  const {pending} = await checkNow('tick');
  assert.deepEqual(pending.map(item => item.actorId), ['main-second']);
  assert.equal(firstApply(), index);
  await panel.runAction(old);
  assert.deepEqual(env.writes, []);
  assert.deepEqual(env.messages, []);
  await panel.runAction({dataset: {index}, isConnected: true});
  assert.deepEqual([...new Set(env.writes.map(row => row.id))], ['main-second']);
  assert.equal(env.messages.length, 1);
});

test('an open undo confirmation cannot restore a newer upgrade applied by the timer', async t => {
  const env = applyEnvironment();
  const actor = env.mapped('hero');
  const initial = env.publishCopy(makeCopy('hero', 'force'));
  const opened = Promise.withResolvers(), answer = Promise.withResolvers();
  const notifications = [];
  let now = Date.now();
  t.mock.method(Date, 'now', () => now);
  foundry.applications.api = {ApplicationV2: Application, DialogV2: {
    confirm(options) { opened.resolve(options); return answer.promise; },
  }};
  globalThis.document = {createElement: () => ({innerHTML: ''}), querySelectorAll: () => []};
  ui.notifications.warn = ui.notifications.error = message => notifications.push(message);
  await applyForce(actor, initial);
  await runApplyCheck({trigger: 'tick'});
  const {openPanel, checkNow} = await import('../../scripts/main/panel.mjs');
  const panel = await openPanel();
  const index = panel.body.innerHTML.match(/<button[^>]*data-index="(\d+)"[^>]*>恢复到套用前<\/button>/)[1];
  const action = panel.runAction({dataset: {index}, isConnected: true});
  const prompt = await opened.promise;
  assert.match(prompt.content, /hero/);

  now += 60000;
  actor.system.details.xp.value = 1000;
  const doc = actorDoc('hero');
  doc.system.details.level.value = 3;
  const upgrade = env.publishCopy(makeCopy('hero', 'level', {
    level: 3, copyId: 'next', rev: 300, pred: refOf(initial),
  }), doc);
  assert.deepEqual((await checkNow('tick')).applied, [actor.id]);
  const writes = env.writes.length;
  assert.deepEqual(actor._source.flags[OWN_FLAG].applied.ref, refOf(upgrade));
  answer.resolve(true);
  await action;
  assert.equal(env.writes.length, writes);
  assert.deepEqual(actor._source.flags[OWN_FLAG].applied.ref, refOf(upgrade));
  assert.equal(actor.system.details.level.value, 3);
  assert.match(notifications.join(''), /恢复.*重新确认/);
  const current = panel.body.innerHTML.match(/<button[^>]*data-index="(\d+)"[^>]*>恢复到套用前<\/button>/)[1];
  await panel.runAction({dataset: {index: current}, isConnected: true});
  assert.equal(env.writes.length, writes + 1);
  assert.equal(actor.system.details.level.value, 2);
  assert.deepEqual(actor._source.flags[OWN_FLAG].applied.ref, refOf(initial));
});
