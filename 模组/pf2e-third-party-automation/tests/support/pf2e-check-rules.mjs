import assert from 'node:assert/strict';

function capture(source, pattern) {
  const match = pattern.exec(source);
  assert.ok(match, 'PF2e fixture lacks ' + pattern);
  return match[1];
}

function evaluate(source, bindings) {
  return new Function(...Object.keys(bindings), 'return (' + source + ');')(...Object.values(bindings));
}

const identity = value => value;
const foundry = {utils: {deepClone: structuredClone}};

export function readDegreeContract(source) {
  const body = capture(source, /\b(class DegreeOfSuccess \{[\s\S]*?\n\}), \w+ = \{/);
  const outcomes = ['criticalFailure', 'failure', 'success', 'criticalSuccess'];
  const keys = capture(body, /this\.key = (\w+)\[this\.value\]/);
  class Die { constructor(data) { Object.assign(this, data); } }
  class NumericTerm { constructor(total) { this.total = total; } }
  class Roll {}
  const dice = {terms: {Die, NumericTerm}};
  const Degree = evaluate(body, {
    Roll, foundry: {...foundry, dice}, Math: {clamp: (value, min, max) => Math.min(max, Math.max(min, value))},
    [capture(body, /\b(\w+)\.INCREASE\b/)]: {INCREASE: 1, LOWER: -1},
    [keys]: outcomes, sluggify: identity, _loc: identity,
  });

  const checkRoll = capture(source, /\b(class CheckRoll extends Roll \{[\s\S]*?\n\}), StrikeAttackRoll = /);
  const getter = checkRoll.match(/get naturalResult\(\) \{\n([\s\S]*?)\n\t\}/);
  if (getter) {
    const diceLibrary = capture(getter[1], /instanceof (\w+)\.terms\.NumericTerm/);
    Object.defineProperty(Roll.prototype, 'naturalResult', {get: new Function(diceLibrary,
      'return function() {' + getter[1] + '};')(dice)});
  }
  const checkClass = source.slice(source.indexOf('class Check {'));
  const block = capture(checkClass, / allowInteractive: m \}\), (g = h\.[\s\S]*?t\.dosAdjustments\?\.filter[\s\S]*?\}\)\(\)), y = t\.dc \?/);
  const adjustments = new Function('h', 't', 'i', 'o', keys, 'foundry', 'let ' + block + '; return v;');
  return {
    Degree,
    fixedNatural: value => getter ? value : undefined,
    roll({total, die, dice: diceData}) {
      const dice = diceData.map(data => new Die({...data, faces: 20, total: data.results.find(r => r.active && !r.discarded)?.result}));
      const terms = dice.length ? dice : [new NumericTerm(die ?? 10)];
      return Object.assign(new Roll(), {total, dice, terms, isDeterministic: !dice.length});
    },
    adjustments(roll, dc, entries, options) {
      return adjustments(roll, {dc: {value: dc}, dosAdjustments: entries}, new Set(options), value => value != null, outcomes, foundry);
    },
  };
}

export function readModifier(source) {
  const body = capture(source, /\b(class Modifier \{[\s\S]*?\n\});\nfunction createAttributeModifier/);
  class Predicate extends Array {
    constructor(options = []) { super(...options); }
    test() { return true; }
    toObject() { return Array.from(this); }
  }
  return evaluate(body, {
    _loc: identity, sluggify: identity, setHasElement: (set, value) => set.has(value),
    [capture(body, /this\.type = setHasElement\((\w+),/)]: new Set(['ability', 'proficiency', 'circumstance']),
    foundry: {utils: {deepClone: identity}},
    [capture(body, /this\.predicate = new (\w+)\(/)]: Predicate,
    [capture(body, /this\.tags = (\w+)\(foundry/)]: values => [...new Set(values)],
    objectHasKey: Object.hasOwn, CONFIG: {PF2E: {damageTypes: {}}},
    [capture(body, /\]\.filter\((\w+)\)/)]: Boolean,
    [capture(body, /let t = (\w+)\.fromDamageType/)]: {fromDamageType: () => null},
    [capture(body, /\.\.\.(\w+)\(this, \[/)]: (object, keys) => Object.fromEntries(Object.entries(object).filter(([key]) => !keys.includes(key))),
  });
}

export function readDamageDicePreparation(source) {
  const rule = source.slice(source.indexOf('DamageDiceRuleElement = class'));
  const body = capture(rule, /\n\t(beforePrepareData\(\) \{[\s\S]*?\n\t\})\n/);
  return evaluate('function' + body.slice('beforePrepareData'.length), {
    CONFIG: {PF2E: {damageTypes: {spirit: 'Spirit'}}}, objectHasKey: Object.hasOwn,
    tupleHasValue: (list, value) => list.includes(value),
    [capture(body, /tupleHasValue\((\w+),/)]: ['d6'],
    sluggify: () => 'weapon-surge', extractDamageAlterations: () => [], foundry,
    [capture(body, /return new (\w+)\(\{\s*selector:/)]: class DamageDice { constructor(data) { Object.assign(this, data); } },
  });
}
