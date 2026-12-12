import test from 'node:test';
import assert from 'node:assert/strict';
import {runApplyCheck} from '../../scripts/main/apply.mjs';
import {actorDoc, applyEnvironment, makeCopy} from '../helpers/apply-environment.mjs';

class Application {
  async render() { this.body = await this._renderHTML(); this.rendered = true; return this; }
  bringToFront() {}
  element = {querySelectorAll: () => []};
}

for (const path of ['meta.json', 'working/extra.json']) {
  test(`a click while the panel waits for ${path} gives feedback without applying or replaying`, async () => {
    const env = applyEnvironment();
    env.mapped('hero');
    env.publishCopy(makeCopy('hero'));
    const notices = [];
    ui.notifications.info = message => notices.push(message);
    foundry.applications.api = {ApplicationV2: Application};
    globalThis.document = {createElement: () => ({innerHTML: ''}), querySelectorAll: () => []};
    await runApplyCheck({trigger: 'ready'});
    const {openPanel, checkNow} = await import('../../scripts/main/panel.mjs');
    const panel = await openPanel();
    const button = () => ({isConnected: true, disabled: false, dataset: {
      index: panel.body.innerHTML.match(/<button[^>]*data-index="(\d+)"[^>]*>套用<\/button>/)[1],
    }});

    const read = globalThis.fetch;
    const pending = Promise.withResolvers(), release = Promise.withResolvers();
    env.meta.working.extra = {owner: 'char-player', hash: path};
    env.files.set('working/extra.json', {doc: actorDoc('extra', {type: 'familiar'})});
    // The first meta read belongs to the apply check, the second to panel rendering.
    let skip = path === 'meta.json' ? 1 : 0;
    globalThis.fetch = async url => {
      if (url === 'published/' + path && skip-- === 0) {
        pending.resolve();
        await release.promise;
      }
      return read(url);
    };
    const target = button();
    const tick = checkNow('tick');
    await pending.promise;
    try {
      assert.deepEqual(notices, []);
      await panel.runAction(target);
      assert.equal(notices.length, 1);
      assert.match(notices[0], /刷新.*稍后/);
      assert.equal(target.disabled, false);
      assert.deepEqual(env.writes, []);
    } finally {
      release.resolve();
      await tick;
    }
    assert.deepEqual(env.writes, []);
    assert.deepEqual(env.messages, []);
    assert.equal(notices.length, 1);
    await panel.runAction(button());
    assert.equal(env.messages.length, 1);
    assert.deepEqual([...new Set(env.writes.map(write => write.id))], ['main-hero']);
  });
}
