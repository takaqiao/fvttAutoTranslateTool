import test from 'node:test';
import assert from 'node:assert/strict';
import {addCycleReactionButtons, getCycleContext} from '../scripts/cycle-automation.mjs';
import {createCycleCoordinator} from '../scripts/cycle-coordinator.mjs';
import {MODULE_ID, SOURCES} from '../scripts/rules.mjs';

function character(id, isOwner = true) {
  const actor = {id, uuid: 'Actor.' + id, type: 'character', name: id, level: 6, isOwner,
    testUserPermission: () => isOwner, flags: {pf2e: {cultivator: {energy: 'fire'}}}, itemReads: 0};
  actor.items = {*values() {
    actor.itemReads++;
    yield {actor, type: 'action', sourceId: SOURCES.cycle};
    yield {actor, type: 'feat', sourceId: SOURCES.attunement};
  }};
  return actor;
}

function target(actor, id = actor.id) {
  return {actor, token: {id, uuid: 'Scene.arena.Token.' + id}};
}

function damageMessage(flags = {}) {
  return {id: 'damage', isDamageRoll: true, item: {traits: ['fire']}, flags,
    rolls: [{total: 5, instances: [{}]}, {total: 1, instances: [{}]}]};
}

function render(message, targets) {
  const buttons = [], uses = [];
  const root = {
    querySelectorAll: selector => selector === '[data-cycle-reaction]' ? buttons : [],
    querySelector: () => ({append: button => buttons.push(button)}),
    ownerDocument: {createElement: () => ({dataset: {}, addEventListener(_event, fn) { this.click = fn; }})},
  };
  addCycleReactionButtons(message, root, {targets, onUse: (actor, source) => uses.push({actor, ...source})});
  return {buttons, uses, keys: buttons.map(button => button.dataset.cycleReaction)};
}

test('Cycle checks owned actors only on their targeted rolls and keeps token identity on click', async () => {
  const a = target(character('a')), other = target(a.actor, 'other'), b = target(character('b'));
  const bystander = target(character('bystander')), unowned = target(character('unowned', false));
  const message = damageMessage({'pf2e-toolbelt': {targetHelper: {
    targets: [a.token.uuid, unowned.token.uuid], splashIndex: 1, splashTargets: [b.token.uuid],
  }}});
  const result = render(message, [other, bystander, a, unowned, b]);
  assert.deepEqual(result.keys, ['Actor.a:0:fire', 'Actor.a:1:fire', 'Actor.b:1:fire']);
  for (const button of result.buttons) await button.click({preventDefault() {}, stopPropagation() {}});
  assert.deepEqual(result.uses.map(({tokenUuid, rollIndex}) => [tokenUuid, rollIndex]),
    [[a.token.uuid, 0], [a.token.uuid, 1], [b.token.uuid, 1]]);
  assert.equal(bystander.actor.itemReads, 0);
  assert.equal(unowned.actor.itemReads, 0);
  assert.equal(a.actor.itemReads, 4);
  assert.equal(b.actor.itemReads, 2);
});

test('a native actor target keeps the first linked token and a native token target identifies only that token', async () => {
  const first = target(character('a')), second = target(first.actor, 'second');
  for (const [native, expected] of [
    [{actor: first.actor.uuid}, first], [{token: second.token.uuid}, second],
    [{actor: first.actor.uuid, token: second.token.uuid}, first],
  ]) {
    const message = damageMessage({pf2e: {context: {target: native}}});
    const result = render(message, [first, second]);
    assert.deepEqual(result.keys, ['Actor.a:0:fire', 'Actor.a:1:fire']);
    await result.buttons[0].click({preventDefault() {}, stopPropagation() {}});
    assert.equal(result.uses[0].tokenUuid, expected.token.uuid);
  }
});

test('old damage cards with missing or malformed target lists still render', () => {
  const a = target(character('a'));
  for (const helper of [undefined, {targets: {}}, {targets: 1, splashIndex: 1, splashTargets: {}}]) {
    const message = damageMessage({'pf2e-toolbelt': {targetHelper: helper}});
    assert.deepEqual(render(message, [a]).keys, []);
    message.flags.pf2e = {context: {target: {actor: a.actor.uuid}}};
    assert.deepEqual(render(message, [a]).keys, ['Actor.a:0:fire', 'Actor.a:1:fire']);
  }
});

test('legacy includes and iterable splash target data keep their original per-roll meaning', () => {
  const a = target(character('a')), bystander = target(character('b'));
  bystander.actor.items = [];
  const message = damageMessage({'pf2e-toolbelt': {targetHelper: {
    targets: a.token.uuid, splashIndex: 1, splashTargets: [a.token.uuid].values(),
  }}});
  assert.deepEqual(render(message, [bystander, a]).keys, ['Actor.a:0:fire', 'Actor.a:1:fire']);
  const untargeted = getCycleContext(a.actor, damageMessage(), {token: a.token});
  assert.equal(untargeted.status, 'not-targeted');
  assert.equal(untargeted.trait, 'fire');
});

test('native Undo reopens only the matching roll even if Toolbelt still marks both applied', async () => {
  const a = target(character('a')), gm = {id: 'gm', isGM: true, active: true};
  const message = damageMessage({'pf2e-toolbelt': {targetHelper: {
    targets: [a.token.uuid], applied: {a: {0: true, 1: true}},
  }}, [MODULE_ID]: {cycleApplications: [0, 1].map(rollIndex => ({
    actorUuid: a.actor.uuid, tokenUuid: a.token.uuid, messageId: 'damage', rollIndex, applied: true,
  }))}});
  message.update = async changes => {
    message.flags[MODULE_ID].cycleApplications = changes[`flags.${MODULE_ID}.cycleApplications`];
    return message;
  };
  const receipt = {id: 'receipt', flags: {pf2e: {appliedDamage: {isReverted: true, uuid: a.actor.uuid},
    context: {options: [`${MODULE_ID}:source:damage:1`]}}}};
  const game = {user: gm, users: Object.assign(new Map([[gm.id, gm]]), {activeGM: gm}),
    actors: new Map([[a.actor.id, a.actor]]), messages: new Map([[message.id, message], [receipt.id, receipt]])};
  assert.deepEqual(render(message, [a]).keys, []);
  await createCycleCoordinator({game, fromUuid: async () => a.actor}).undo(receipt, gm);
  assert.deepEqual(render(message, [a]).keys, ['Actor.a:1:fire']);
});
