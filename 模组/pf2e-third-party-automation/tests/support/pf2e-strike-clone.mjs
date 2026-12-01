import assert from 'node:assert/strict';

// Minified helper names change between PF2e builds, so each one is found by
// the code around it rather than by its name.
function groups(source, pattern) {
  const match = pattern.exec(source);
  assert.ok(match, 'PF2e fixture lacks ' + pattern);
  return match.slice(1);
}

function offset(source, pattern, from = 0) {
  const index = source.slice(from).search(pattern);
  assert.ok(index >= 0, 'PF2e fixture lacks ' + pattern);
  return from + index;
}

// The block whose header line starts at `start` and ends with " {".
function block(source, start) {
  let end = source.indexOf(' {\n', start) + 2, depth = 1;
  for (; depth && end < source.length; end++) {
    if (source[end] === '{') depth++;
    else if (source[end] === '}') depth--;
  }
  return source.slice(start, end);
}

function evaluate(body, bindings, roles, self) {
  for (const [name, value] of Object.entries(roles)) {
    assert.ok(!(name in bindings), `PF2e role ${name} reuses another binding`);
    bindings[name] = value;
  }
  return new Function(...Object.keys(bindings), body).apply(self, Object.values(bindings));
}

export function readRuleElement(source, key, {Rule, Item, ...globals}) {
  const start = offset(source, new RegExp(`\\b${key}RuleElement = class extends \\w+ \\{`));
  const body = block(source, start).slice(`${key}RuleElement = `.length);
  const roles = {[groups(body, /^class extends (\w+) \{/)[0]]: Rule};
  if (Item) roles[groups(body, /instanceof (\w+) && \w+\.isOfType\(`condition`, `effect`\)/)[0]] = Item;
  return evaluate(`return (${body});`, {...globals}, roles);
}

export function readCheckContext(source, globals) {
  const extract = block(source, offset(source, /\basync function extractEphemeralEffects\(/));
  const extractEphemeralEffects = evaluate(`return (${extract});`, {game: globals.game},
    {[groups(extract, /\)\)\)\)\.filter\((\w+)\)\.map\(/)[0]]: value => !!value});
  const start = offset(source, /\bvar RollContext = class \{/), roll = block(source, start);
  const next = start + roll.length;
  assert.ok(source.startsWith(', CheckContext = class extends RollContext {\n', next), 'PF2e CheckContext no longer follows RollContext');
  const check = block(source, next + 2);
  const [options] = groups(roll, /\]\.flat\(\)\.filter\((\w+)\)\), \w+ = \(\(\) => \{/);
  const [adjustments] = groups(roll, /getPropertyRuneStrikeAdjustments\([^)]*\)\]\.flat\(\)\.filter\((\w+)\);/);
  const [unique] = groups(roll, /return (\w+)\(e\);\n\t+\}\)\(\)/);
  const [items] = groups(roll, /\]\.flat\(\)\.filter\((\w+)\), \w+\);/);
  const [hierarchy] = groups(roll, /return (\w+)\([^;]*\) \? \w+ \?\? \w+ : \w+;/);
  assert.equal(new Set([options, adjustments, unique, items, hierarchy]).size, 5, 'PF2e roll context roles overlap');
  return evaluate(`${roll}, ${check};\nreturn CheckContext;`, {...globals, extractEphemeralEffects}, {
    [options]: value => value != null, [adjustments]: value => value != null, [unique]: array => [...new Set(array)],
    [items]: value => !!value, [hierarchy]: () => true,
  });
}

// The variant roll closure from CharacterPF2e#prepareStrike, with its
// enclosing variables supplied by role.
export function readStrikeRoll(source) {
  const prepare = offset(source, /\n\tprepareStrike\(\w+, \{ handsReallyFree: /);
  const body = block(source, offset(source, /\broll: async \(n = \{\}\) => \{\n/, prepare));
  const [statistic, weapon] = groups(body, /statistic: (\w+),\n\t+item: (\w+)\n/);
  const [domains] = groups(body, /new CheckContext\(\{\n\t+domains: (\w+),/);
  const [options] = groups(body, /new Set\(\[\.\.\.(\w+), \.\.\.n\.options\]\)/);
  const [traits] = groups(body, /\n\t+traits: (\w+)\n\t+\}\)\.resolve\(\)/);
  const [filter, maps, map] = groups(body, /\]\.flat\(\)\.filter\((\w+)\), \w+ = (\w+)\[(\w+)\]\(/);
  const [slug, usage] = groups(body, new RegExp(`identifier: \`\\$\\{${weapon}\\.id\\}\\.\\$\\{(\\w+)\\}\\.\\$\\{(\\w+)\\}\``));
  const [Check] = groups(body, /await (\w+)\.roll\(/);
  const names = {weapon, statistic, domains, options, traits, filter, maps, map, slug, usage, Check};
  assert.equal(new Set(Object.values(names)).size, 11, 'PF2e strike roll roles overlap');
  return (actor, values, globals) => {
    const roles = Object.fromEntries(Object.entries(names).map(([role, name]) => [name, values[role]]));
    return evaluate(`return ({${body}}).roll;`, {...globals}, roles, actor);
  };
}

export function readActorMethod(source, header) {
  const actor = block(source, offset(source, /\b\w+ = class ActorPF2e extends Actor \{/));
  const start = actor.indexOf('\n\t' + header + '\n');
  assert.ok(start >= 0, 'PF2e ActorPF2e lacks ' + header);
  return block(actor, start + 2);
}
