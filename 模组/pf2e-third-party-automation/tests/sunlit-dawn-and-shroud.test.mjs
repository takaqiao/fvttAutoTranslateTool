import test from 'node:test';
import assert from 'node:assert/strict';
import {MODULE_ID} from '../scripts/rules.mjs';
import {abilityTrigger, createSunlitDawnAndShroud, sunlitDawnTargets} from '../scripts/sunlit-dawn-and-shroud.mjs';

const dawn = 'Compendium.witches-remaster.witches-remaster-familiar-abilities.Item.zEmYY8001YEtSvHf';
const shroud = 'Compendium.battlezoo-eldamon-pf2e.eldamon-features.Item.1ZMzXDwwYipZShTG';
const tendrils = 'Compendium.battlezoo-eldamon-pf2e.powers.Item.AFlHh4LgGwLjLnF0';
const dazzled = 'Compendium.pf2e.conditionitems.Item.TkIyaNPgTZFBCCuh';
const shrouded = 'Compendium.battlezoo-eldamon-pf2e.conditions.Item.SXQzSmgPZv0IFSlN';
const limned = 'Compendium.battlezoo-eldamon-pf2e.conditions.Item.5tWqbv3Iu1FlrOx6';
// Trimmed from the Battlezoo Eldamon conditions pack.
const shroudedSource = {
 _id: 'SXQzSmgPZv0IFSlN', name: 'Shrouded', type: 'effect', img: 'icons/magic/unholy/silhouette-robe-evil-glow.webp',
 system: {
  slug: 'shrouded',
  rules: [{key: 'FlatModifier', selector: 'stealth', value: '@item.badge.value', predicate: ['action:hide', 'action:sneak'], type: 'circumstance'}],
  duration: {value: -1, unit: 'unlimited', expiry: null, sustained: false}, start: {value: 0, initiative: null},
  badge: {type: 'counter', value: 1, max: 3, min: 1, labels: null, loop: false}, context: null, tokenIcon: {show: true},
 },
 _stats: {compendiumSource: null}, flags: {core: {}},
};

let serial = 0;
const key = item => item.flags?.[MODULE_ID]?.nativeEffectKey;
const effects = actor => [...actor.items.values()].filter(item => item.type === 'effect');

function setPath(object, path, value) {
 const fields = path.split('.'), last = fields.pop();
 fields.reduce((node, field) => node[field] ??= {}, object)[last] = structuredClone(value);
}

/** Foundry calls hooks synchronously and does not wait for what they return. */
function hookBus() {
 const hooks = new Map();
 return {
  on(name, fn) { const id = ++serial; if (!hooks.has(name)) hooks.set(name, new Map()); hooks.get(name).set(id, fn); return id; },
  off(name, id) { hooks.get(name)?.delete(id); },
  call(name, ...args) { return [...hooks.get(name)?.values() ?? []].map(fn => fn(...args)); },
  has(name) { return !!hooks.get(name)?.size; },
 };
}

function users() {
 const player = {id: 'player', isGM: false, targets: new Set()}, gm = {id: 'gm', isGM: true, targets: new Set()}, observer = {id: 'observer', isGM: false, targets: new Set()};
 const all = new Map([[player.id, player], [gm.id, gm], [observer.id, observer]]);
 all.activeGM = gm;
 return {player, gm, observer, all};
}

function makeActor(people, type, name, alliance = 'party') {
 const id = type + ++serial;
 return {
  id, type, name, alliance, uuid: 'Actor.' + id, items: new Map(), itemTypes: {feat: [], action: [], spell: [], effect: []},
  testUserPermission(user, level) { return level === 'OWNER' && (user?.isGM === true || user === people.player && this.alliance === 'party'); },
  isEnemyOf(other) { return this.alliance !== null && other.alliance !== null && this.alliance !== other.alliance; },
  async createEmbeddedDocuments(_type, data) { return data.map(entry => addItem(this, entry.type, null, entry)); },
  async deleteEmbeddedDocuments(_type, ids) { for (const id of ids) this.items.delete(id); },
 };
}

function addItem(actor, type, sourceId, data = {}) {
 const id = 'i' + ++serial;
 const item = {...structuredClone(data), id, type, uuid: actor.uuid + '.Item.' + id, actor,
  async update(changes) { Object.assign(this, structuredClone(changes)); return this; }};
 if (sourceId) item.sourceId = sourceId;
 actor.items.set(id, item);
 actor.itemTypes[type]?.push(item);
 return item;
}

function chatCard(actor, item, {author, rollOptions = [], casting = null} = {}) {
 const id = 'm' + ++serial;
 return {
  id, author, actor, isRoll: false, visible: true, isContentVisible: true,
  flags: {pf2e: {...casting ? {casting} : {}, origin: {uuid: item.uuid, type: item.type, actor: actor.uuid, rollOptions}}},
  async update(changes) { for (const [path, value] of Object.entries(changes)) setPath(this, path, value); },
 };
}

function fakeRoot() {
 const lines = [];
 const body = {
  ownerDocument: {createElement: () => ({dataset: {}, textContent: ''})},
  querySelector: selector => selector === '[data-tpa-sunlit-dawn]' ? lines.find(line => 'tpaSunlitDawn' in line.dataset) ?? null : null,
  append: line => lines.push(line),
 };
 return {lines, querySelector: selector => selector === '.message-content' ? body : null};
}

function dawnTable({world = 'sog-2', socket = true, gmOnline = true, familiarAt = 0} = {}) {
 const people = users();
 if (!gmOnline) people.all.activeGM = null;
 const master = makeActor(people, 'character', '女巫'), familiar = makeActor(people, 'familiar', '魔宠');
 master.familiar = familiar;
 familiar.master = master;
 const feature = addItem(familiar, 'action', dawn, {img: 'sunlit-dawn.webp'}), hex = addItem(master, 'spell', null);
 const scene = {id: 'scene', tokens: new Map()}, registry = new Map();
 const place = (actor, x, {visible = true} = {}) => {
  const id = 't' + ++serial;
  const token = {documentName: 'Token', id, uuid: `Scene.scene.Token.${id}`, name: actor.name, actor, actorId: actor.id, parent: scene, playersCanSeeName: visible};
  token.object = {document: token, x, distanceTo: other => Math.abs(x - other.x)};
  scene.tokens.set(id, token);
  registry.set(token.uuid, token);
  return token;
 };
 if (familiarAt !== null) place(familiar, familiarAt);
 const shared = {world: {id: world}, system: {id: 'pf2e'}, users: people.all, messages: new Map(), time: {worldTime: 600}, combat: null,
  pf2e: {settings: {tokens: {nameVisibility: true}}}};
 const clients = {player: {...shared, user: people.player}, gm: {...shared, user: people.gm}};
 const handlers = new Map(), requests = [], errors = [];
 const sockets = {
  gm: {register: (name, fn) => handlers.set(name, fn)},
  player: {register() {}, executeAsUser(name, userId, ...args) {
   requests.push(args);
   assert.equal(userId, people.gm.id);
   return handlers.get(name).call({socketdata: {userId: people.player.id}}, ...args);
  }},
 };
 const hooks = {player: hookBus(), gm: hookBus()};
 const options = {fromUuid: async uuid => registry.get(uuid), fromUuidSync: uuid => registry.get(uuid), onError: error => errors.push(error)};
 createSunlitDawnAndShroud({game: clients.gm, ...options}).register({Hooks: hooks.gm, socket: sockets.gm});
 createSunlitDawnAndShroud({game: clients.player, ...options}).register({Hooks: hooks.player, socket: socket ? sockets.player : null});
 const target = (...tokens) => { people.player.targets = new Set(tokens.map(token => token.object)); };
 const post = async message => {
  shared.messages.set(message.id, message);
  await Promise.all(['player', 'gm'].flatMap(client => hooks[client].call('createChatMessage', message, {}, message.author.id)));
 };
 const cast = () => chatCard(master, hex, {author: people.player, casting: {id: 'entry'}, rollOptions: ['origin:item:trait:hex', 'origin:action:slug:cast-a-spell']});
 const render = (message, client) => {
  const root = fakeRoot();
  hooks[client].call('renderChatMessageHTML', message, root);
  hooks[client].call('renderChatMessageHTML', message, root);
  return root.lines.map(line => line.textContent);
 };
 return {people, master, familiar, feature, hex, place, target, post, cast, render, hooks, handlers, requests, errors, shared};
}

test('a hex cast dazzles the one targeted enemy until the master\'s next turn, with the master as origin', async () => {
 const t = dawnTable();
 t.master.combatant = {initiative: 18};
 const skeleton = makeActor(t.people, 'npc', '骷髅守卫', 'opposition'), token = t.place(skeleton, 10, {visible: false});
 t.target(token);
 const message = t.cast();
 await t.post(message);
 const [effect] = effects(skeleton);
 assert.equal(effects(skeleton).length, 1);
 assert.equal(key(effect), 'sunlit-dawn:' + t.master.uuid);
 assert.equal(effect.name, '日出之魔宠：目眩');
 assert.deepEqual(effect.system.duration, {value: 1, unit: 'rounds', expiry: 'turn-start', sustained: false});
 assert.deepEqual(effect.system.start, {value: 600, initiative: 18});
 assert.equal(effect.system.context.origin.actor, t.master.uuid);
 assert.equal(effect.system.context.origin.item, t.feature.uuid);
 assert.deepEqual(effect.system.context.target, {actor: skeleton.uuid, token: token.uuid});
 assert.deepEqual(effect.system.rules, [{key: 'GrantItem', uuid: dazzled, onDeleteActions: {grantee: 'cascade'}}]);
 assert.deepEqual(t.errors, []);
 assert.deepEqual(t.render(message, 'gm'), ['日出之魔宠：骷髅守卫目眩，至女巫下回合开始。']);
 assert.deepEqual(t.render(message, 'player'), ['日出之魔宠：目标目眩，至女巫下回合开始。']);
});

test('Sunlit Dawn resolves a publicly named enemy only while the reader can see it', async () => {
 const t = dawnTable();
 const token = t.place(makeActor(t.people, 'npc', '巡逻员乙', 'opposition'), 10);
 t.target(token);
 const message = t.cast();
 await t.post(message);
 const flags = structuredClone(message.flags);
 const named = ['日出之魔宠：巡逻员乙目眩，至女巫下回合开始。'];
 const generic = ['日出之魔宠：目标目眩，至女巫下回合开始。'];
 token.object.isVisible = true;
 assert.deepEqual(t.render(message, 'player'), named);
 token.playersCanSeeName = false;
 assert.deepEqual(t.render(message, 'player'), generic);
 token.playersCanSeeName = true;
 for (const state of [{hidden:true}, {hidden:false,object:{isVisible:false}}, {object:null}]) {
  Object.assign(token, state);
  assert.deepEqual(t.render(message, 'gm'), named);
  assert.deepEqual(t.render(message, 'player'), generic);
 }
 assert.deepEqual(message.flags, flags);
});

test('unreadable spell cards and blind cards for players get no Sunlit Dawn receipt', () => {
 const t = dawnTable();
 const message = {flags:{[MODULE_ID]:{sunlitDawn:{targetUuid:'missing', master:t.master.name}}}};
 for (const guard of [{visible:false}, {isContentVisible:false}, {blind:true}]) {
  assert.deepEqual(t.render({...message,...guard}, 'player'), []);
 }
 assert.equal(t.render({...message,blind:true}, 'gm').length, 1);
});

test('Sustain posted from the familiar ability also dazzles, still with the master as origin', async () => {
 const t = dawnTable();
 const enemy = makeActor(t.people, 'npc', '敌人', 'opposition');
 t.target(t.place(enemy, 5));
 await t.post(chatCard(t.familiar, t.feature, {author: t.people.player}));
 assert.equal(effects(enemy)[0].system.context.origin.actor, t.master.uuid);
});

test('allies, neutrals and enemies beyond 15 feet of the familiar are not candidates', () => {
 const t = dawnTable({familiarAt: 0});
 const ally = makeActor(t.people, 'character', '队友'), neutral = makeActor(t.people, 'npc', '路人', null);
 const near = makeActor(t.people, 'npc', '近敌', 'opposition'), far = makeActor(t.people, 'npc', '远敌', 'opposition');
 const tokens = [t.place(ally, 5), t.place(neutral, 5), t.place(near, 15), t.place(far, 20)];
 const result = sunlitDawnTargets(tokens.map(token => token.object), t);
 assert.deepEqual(result.map(token => token.actor), [near]);
});

test('without a familiar token on the scene the distance is not measured', () => {
 const t = dawnTable({familiarAt: null});
 const enemy = makeActor(t.people, 'npc', '敌人', 'opposition'), token = t.place(enemy, 200);
 assert.deepEqual(sunlitDawnTargets([token.object], t), [token]);
});

test('no candidate or two candidates leave everything to the player', async () => {
 const t = dawnTable();
 const ally = makeActor(t.people, 'character', '队友'), a = makeActor(t.people, 'npc', '甲', 'opposition'), b = makeActor(t.people, 'npc', '乙', 'opposition');
 const tokens = {ally: t.place(ally, 5), a: t.place(a, 5), b: t.place(b, 10)};
 t.target(tokens.ally);
 await t.post(t.cast());
 t.target(tokens.a, tokens.b);
 const message = t.cast();
 await t.post(message);
 assert.deepEqual(t.requests, []);
 assert.deepEqual([...effects(ally), ...effects(a), ...effects(b)], []);
 assert.deepEqual(t.render(message, 'gm'), []);
 assert.deepEqual(t.errors, []);
});

for (const [name, setup] of [['without socketlib', {socket: false}], ['without an active GM', {gmOnline: false}]]) {
 test(`${name} Sunlit Dawn does nothing`, async () => {
  const t = dawnTable(setup);
  const enemy = makeActor(t.people, 'npc', '敌人', 'opposition');
  t.target(t.place(enemy, 5));
  await t.post(t.cast());
  assert.deepEqual(effects(enemy), []);
  assert.deepEqual(t.errors, []);
 });
}

test('a second cast on the same target refreshes the effect and writes its new start', async () => {
 const t = dawnTable();
 t.master.combatant = {initiative: 18};
 const enemy = makeActor(t.people, 'npc', '敌人', 'opposition');
 t.target(t.place(enemy, 5));
 await t.post(t.cast());
 const [first] = effects(enemy);
 t.shared.time.worldTime = 606;
 t.master.combatant = {initiative: 21};
 await t.post(t.cast());
 assert.deepEqual(effects(enemy), [first]);
 assert.deepEqual(first.system.start, {value: 606, initiative: 21});
});

test('the GM refuses a request for a card the requester did not post', async () => {
 const t = dawnTable();
 const enemy = makeActor(t.people, 'npc', '敌人', 'opposition'), token = t.place(enemy, 5);
 const message = chatCard(t.master, t.hex, {author: t.people.gm, casting: {id: 'entry'}, rollOptions: ['origin:item:trait:hex', 'origin:action:slug:cast-a-spell']});
 t.shared.messages.set(message.id, message);
 const result = await t.handlers.get('sunlit-dawn:apply').call({socketdata: {userId: t.people.player.id}}, message.id, token.uuid);
 assert.equal(result.ok, false);
 assert.deepEqual(effects(enemy), []);
});

test('spell previews, ordinary casts, damage rolls and an unrelated familiar are not triggers', () => {
 for (const change of [
  f => f.message.flags.pf2e.origin.rollOptions.pop(),
  f => f.message.flags.pf2e.origin.rollOptions.shift(),
  f => f.message.flags.pf2e.context = {type: 'damage-roll'},
  f => f.message.isRoll = true,
  f => f.familiar.master = {},
  f => f.familiar.testUserPermission = () => false,
  f => f.feature.suppressed = true,
  f => f.master.familiar = null,
  f => f.message.isContentVisible = false,
  f => f.message.visible = false,
 ]) {
  const t = dawnTable(), fixture = {...t, message: t.cast()};
  assert.equal(abilityTrigger(fixture.message, t.people.player)?.kind, 'sunlit-dawn');
  change(fixture);
  assert.equal(abilityTrigger(fixture.message, t.people.player), null);
 }
 const t = dawnTable();
 assert.equal(abilityTrigger(t.cast(), t.people.observer), null);
});

test('Sunlit Dawn stays off outside its campaign', async () => {
 for (const world of ['sog', 'cotct']) {
  const t = dawnTable({world});
  const enemy = makeActor(t.people, 'npc', '敌人', 'opposition');
  t.target(t.place(enemy, 5));
  await t.post(t.cast());
  assert.deepEqual(effects(enemy), [], world);
  assert.equal(t.handlers.size, 0, world);
  assert.equal(t.hooks.gm.has('renderChatMessageHTML'), false, world);
 }
});

function shroudTable({world = 'cotct', round = 0, turn = null} = {}) {
 const people = users();
 const cat = makeActor(people, 'character', '游荡者'), feat = addItem(cat, 'feat', shroud);
 const combat = {id: 'combat1', round, turn, combatants: new Map(), turns: [],
  get started() { return this.round > 0; },
  get combatant() { return this.turn === null ? null : this.turns[this.turn]; }};
 const game = {world: {id: world}, system: {id: 'pf2e'}, user: people.player, users: people.all, combat, time: {worldTime: 1200}};
 const errors = [], hooks = hookBus(), registry = new Map([[shrouded, {toObject: () => structuredClone(shroudedSource)}]]);
 createSunlitDawnAndShroud({game, fromUuid: async uuid => registry.get(uuid), fromUuidSync: uuid => registry.get(uuid), onError: error => errors.push(error)})
  .register({Hooks: hooks, socket: null});
 // Combat keeps the current combatant when the order changes (Foundry passes combatTurn).
 const sortTurns = () => {
  const current = combat.combatant;
  combat.turns = [...combat.combatants.values()].sort((a, b) => (b.initiative ?? -Infinity) - (a.initiative ?? -Infinity));
  if (current) combat.turn = combat.turns.indexOf(current);
 };
 const join = (actor, initiative = null) => {
  const id = 'c' + ++serial;
  const combatant = {id, uuid: `Combat.combat1.Combatant.${id}`, actor, parent: combat, initiative, roundOfLastTurn: null};
  combat.combatants.set(id, combatant);
  sortTurns();
  return combatant;
 };
 // The update hook runs before Combat re-sorts its turns, in the same task.
 const setInitiative = async (combatant, initiative, userId = people.player.id) => {
  hooks.call('preUpdateCombatant', combatant, {initiative}, {}, userId);
  combatant.initiative = initiative;
  const pending = hooks.call('updateCombatant', combatant, {initiative}, {}, userId);
  sortTurns();
  await Promise.all(pending);
 };
 const start = () => { combat.round = 1; combat.turn = 0; };
 const npc = (initiative, name = '敌人') => join(makeActor(people, 'npc', name, 'opposition'), initiative);
 const shrouds = () => effects(cat).filter(item => key(item) === 'contingent-shroud:combat1');
 return {people, cat, feat, combat, game, hooks, errors, join, npc, setInitiative, start, shrouds};
}

test('rolling before the encounter starts gives Shrouded 1 until the end of the first turn', async () => {
 const t = shroudTable();
 t.npc(20);
 const self = t.join(t.cat);
 await t.setInitiative(self, 15);
 const [effect] = t.shrouds();
 assert.equal(t.shrouds().length, 1);
 assert.equal(effect.name, 'Shrouded');
 assert.equal(effect._id, undefined);
 assert.equal(effect.system.badge.value, 1);
 assert.deepEqual(effect.system.rules, shroudedSource.system.rules);
 assert.deepEqual(effect.system.duration, {value: 0, unit: 'rounds', expiry: 'turn-end', sustained: false});
 assert.deepEqual(effect.system.start, {value: 1200, initiative: 15});
 assert.equal(effect._stats.compendiumSource, shrouded);
 t.start();
 assert.deepEqual(t.shrouds(), [effect]);
 assert.deepEqual(effect.system.start, {value: 1200, initiative: 15});
 assert.deepEqual(t.errors, []);
});

test('an initiative edit before the first turn moves the existing effect, and never creates one', async () => {
 const t = shroudTable();
 t.npc(20);
 const self = t.join(t.cat);
 await t.setInitiative(self, 15);
 const [effect] = t.shrouds();
 t.start();
 await t.setInitiative(self, 22, t.people.player.id);
 assert.deepEqual(t.shrouds(), [effect]);
 assert.deepEqual(effect.system.start, {value: 1200, initiative: 22});
 assert.equal(effect.system.duration.value, 1, 'its slot in round 1 has passed, so the first turn is in round 2');
 t.cat.items.delete(effect.id);
 await t.setInitiative(self, 12);
 assert.deepEqual(t.shrouds(), []);
});

test('rolling in round 1 counts whether this combatant\'s slot has passed', async () => {
 const ahead = shroudTable({round: 1, turn: 0});
 ahead.npc(20);
 ahead.npc(10);
 await ahead.setInitiative(ahead.join(ahead.cat), 15);
 assert.equal(ahead.shrouds()[0].system.duration.value, 0);
 const passed = shroudTable({round: 1, turn: 1});
 passed.npc(20);
 passed.npc(10);
 await passed.setInitiative(passed.join(passed.cat), 15);
 assert.equal(passed.shrouds()[0].system.duration.value, 1);
 assert.equal(passed.shrouds()[0].system.start.initiative, 15);
});

test('Limned is removed instead of adding Shrouded', async () => {
 const t = shroudTable();
 const glow = addItem(t.cat, 'effect', limned, {name: 'Limned'});
 const self = t.join(t.cat);
 await t.setInitiative(self, 15);
 assert.equal(t.cat.items.has(glow.id), false);
 assert.deepEqual(t.shrouds(), []);
 await t.setInitiative(self, 16);
 assert.deepEqual(t.shrouds(), []);
});

test('other Shrouded effects, including an unlimited leftover, are left alone', async () => {
 const t = shroudTable();
 const leftover = addItem(t.cat, 'effect', shrouded, structuredClone(shroudedSource));
 const fromTendrils = addItem(t.cat, 'effect', tendrils, {name: 'Shrouded', system: {duration: {value: 1, unit: 'minutes'}}});
 await t.setInitiative(t.join(t.cat), 15);
 assert.equal(t.shrouds().length, 1);
 assert.equal(t.cat.items.get(leftover.id), leftover);
 assert.deepEqual(leftover.system.duration, shroudedSource.system.duration);
 assert.equal(t.cat.items.get(fromTendrils.id), fromTendrils);
});

test('nothing happens after acting, after round 1, on another client\'s update, or without an active feature', async () => {
 const cases = [
  t => { t.self.roundOfLastTurn = 1; t.combat.round = 1; },
  t => { t.combat.round = 2; },
  t => { t.userId = t.people.gm.id; },
  t => { t.feat.suppressed = true; },
  t => { t.cat.items.delete(t.feat.id); },
 ];
 for (const change of cases) {
  const t = shroudTable();
  t.self = t.join(t.cat);
  t.userId = t.people.player.id;
  change(t);
  await t.setInitiative(t.self, 15, t.userId);
  assert.deepEqual(t.shrouds(), []);
 }
});

test('phasing in on the first round from the feature card gives Shrouded 1', async () => {
 const t = shroudTable({round: 1, turn: 0});
 t.npc(20);
 t.join(t.cat, 8);
 const card = chatCard(t.cat, t.feat, {author: t.people.player});
 assert.equal(abilityTrigger(card, t.people.player)?.kind, 'contingent-shroud');
 await Promise.all(t.hooks.call('createChatMessage', card, {}, t.people.player.id));
 assert.deepEqual(t.shrouds()[0].system.start, {value: 1200, initiative: 8});
 assert.equal(t.shrouds()[0].system.duration.value, 0);
 const other = addItem(t.cat, 'feat', tendrils);
 assert.equal(abilityTrigger(chatCard(t.cat, other, {author: t.people.player}), t.people.player), null);
});

test('Contingent Shroud stays off outside its campaign', async () => {
 for (const world of ['sog-2', 'bob-2']) {
  const t = shroudTable({world});
  await t.setInitiative(t.join(t.cat), 15);
  assert.deepEqual(t.shrouds(), [], world);
  assert.equal(t.hooks.has('updateCombatant'), false, world);
 }
});
