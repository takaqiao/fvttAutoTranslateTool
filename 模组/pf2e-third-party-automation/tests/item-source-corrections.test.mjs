import test from 'node:test';
import assert from 'node:assert/strict';
import {registerItemSourceCorrections} from '../scripts/item-source-corrections.mjs';

const magic = 'pf2e-team-plus-magic.items';
const ac = 'pf2e-animal-companions.AC-Features';
const spellId = 'UmgLEQYOnYTXMeZq', featId = 'iunzITJGz0QUudUk';
const one = 'tXw6QZ0VMwRmKMCE', two = 'UGKbe95mlWjWfLPJ', blast = '2zKE73D6VQ9ufbsp', splash = '2zKE73D6VQ9ufbss';

function host(useLibrary) {
  class Item {
    constructor(data, options = {}) {
      this.parent = options.parent;
      this.source = this._initializeSource(data, options);
    }
    _initializeSource(data) { return structuredClone(data); }
  }
  const classes = {feat: class extends Item {}, spell: class extends Item {}};
  const libWrapper = useLibrary && {
    register(_module, path, wrapper) {
      const prototype = classes[path.split('.')[4]].prototype;
      const initialize = prototype._initializeSource;
      prototype._initializeSource = function(data, options) {
        return wrapper.call(this, initialize.bind(this), data, options);
      };
    },
  };
  registerItemSourceCorrections({game: {system: {id: 'pf2e'}}, config: {PF2E: {Item: {documentClasses: classes}}}, libWrapper});
  return (data, options) => new classes[data.type](data, options).source;
}

function burst(actions, radius, key, category) {
  return {overlayType: 'override', system: {time: {value: actions}, area: {type: 'burst', value: radius},
    defense: {save: {statistic: 'reflex', basic: false}},
    damage: {[key]: {type: 'acid', category, formula: category ? '2' : '1d8'}}}};
}

function spell() {
  return {_id: spellId, type: 'spell', name: 'Custom name', flags: {notes: 'custom'}, system: {
    slug: 'caustic-blast', description: {value: 'current text'}, location: {value: 'custom-entry'},
    overlays: {
      [one]: {overlayType: 'override', system: {time: {value: '1'}, defense: {save: {statistic: 'fortitude', basic: true}}}},
      [two]: burst('2', 5, 'kOfoTuyeAYAGbsbO', null),
      [blast]: burst('3', 5, 'rdYOFHNisCHmNVe7', null),
      [splash]: burst('3', 10, 'j2dNyrLPCqrvEB0g', 'splash'),
    },
  }};
}

function feat() {
  return {_id: featId, type: 'feat', name: 'Tendril Strike', system: {
    slug: 'tendril-strike', rules: [], traits: {value: ['eidolon']}, publication: {license: 'ORC'},
  }};
}

for (const useLibrary of [true, false]) {
  test(`only native saving throws change on pack, world and owned spells (libWrapper ${useLibrary})`, () => {
    const initialize = host(useLibrary);
    const original = spell();
    for (const options of [{pack: magic}, {}, {parent: {}}]) {
      const input = structuredClone(original);
      if (!options.pack) Object.assign(input, {_id: 'local-spell', _stats: {compendiumSource: `Compendium.${magic}.Item.${spellId}`}});
      const expected = structuredClone(input);
      const overlays = expected.system.overlays;
      overlays[one].system.defense.save.basic = false;
      overlays[two].system.defense.save.basic = true;
      overlays[blast].system.defense.save.basic = true;
      overlays[splash].system.defense = null;
      const corrected = initialize(input, options);
      assert.deepEqual(corrected, expected);
      assert.deepEqual(initialize(corrected, options), expected);
    }
  });
}

test('keeps custom damage, unmatched defense shapes, other packs and same-slug items', () => {
  const initialize = host(true);
  const input = spell();
  const overlays = input.system.overlays;
  overlays[one].system.time.value = '2';
  overlays[two].system.defense.save.statistic = 'will';
  overlays[blast].system.damage.custom = {type: 'fire'};
  overlays[splash].system.defense.save.notes = 'custom save';
  assert.deepEqual(initialize(input, {pack: magic}), input);
  const unrelated = spell();
  assert.deepEqual(initialize(unrelated, {pack: 'pf2e.spells-srd'}), unrelated);
  assert.deepEqual(initialize(unrelated, {parent: {}, pack: magic}), unrelated);
  const custom = spell();
  custom.system.overlays[splash].system.defense.passive = {statistic: 'ac'};
  assert.deepEqual(initialize(custom, {pack: magic}).system.overlays[splash].system.defense, {passive: {statistic: 'ac'}, save: null});
});

test('AC feat gains the PF2e reach toggle on pack access, legacy actor loading and later imports', () => {
  const initialize = host(true);
  const original = feat();
  const corrected = initialize(original, {pack: ac});
  assert.deepEqual(corrected.system.rules, [
    {key: 'RollOption', option: 'tendril-strike', toggleable: true},
    {key: 'ActiveEffectLike', mode: 'add', path: 'system.attributes.reach.base',
      phase: 'afterDerived', predicate: ['tendril-strike'], value: 5},
  ]);
  for (const path of [`${ac}.${featId}`, `${ac}.Item.${featId}`]) {
    const input = {...original, _id: 'local-feat', _stats: {compendiumSource: 'Compendium.' + path}};
    const expected = {...input, system: {...input.system, rules: corrected.system.rules}};
    assert.deepEqual(initialize(input, {parent: {}}), expected);
    const toggled = structuredClone(expected);
    toggled.system.rules[0].value = true;
    assert.deepEqual(initialize(toggled, {parent: {}}), toggled);
  }
});

test('a different AC printing, custom rules and an upstream correction survive initialization', () => {
  const initialize = host(false);
  const oldPrinting = {...feat(), _id: 'fNTyFkFxNCi5O5SE'};
  assert.deepEqual(initialize(oldPrinting, {pack: ac}), oldPrinting);
  for (const rules of [[{key: 'Note', text: 'custom'}], [{key: 'RollOption', option: 'tendril-strike', toggleable: true}]]) {
    const item = feat();
    item.system.rules = rules;
    assert.deepEqual(initialize(item, {pack: ac}), item);
  }
});
