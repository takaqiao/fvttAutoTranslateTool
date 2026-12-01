import {MODULE_ID} from './rules.mjs';

const MAGIC_PACK = 'pf2e-team-plus-magic.items';
const CAUSTIC_BLAST = 'UmgLEQYOnYTXMeZq';
const AC_PACK = 'pf2e-animal-companions.AC-Features';
const TENDRIL_STRIKE = 'iunzITJGz0QUudUk';

function matchesSource(source, pack, sourcePack, id) {
  if (pack) return pack === sourcePack && source._id === id;
  const uuid = source._stats?.compendiumSource ?? source.flags?.core?.sourceId;
  return uuid === `Compendium.${sourcePack}.Item.${id}` || uuid === `Compendium.${sourcePack}.${id}`;
}

function correctCausticBlast(source, pack) {
  if (!matchesSource(source, pack, MAGIC_PACK, CAUSTIC_BLAST)) return;
  const spell = source.system;
  if (spell?.slug !== 'caustic-blast' || !spell.overlays) return;

  const override = (id, actions) => {
    const overlay = spell.overlays[id];
    return overlay?.overlayType === 'override' && overlay.system?.time?.value === actions ? overlay.system : null;
  };
  const one = override('tXw6QZ0VMwRmKMCE', '1');
  const fortitude = one?.defense?.save;
  if (fortitude?.statistic === 'fortitude' && fortitude.basic === true
    && !one.area && !Object.keys(one.damage ?? {}).length) fortitude.basic = false;

  for (const [id, actions, radius, damageId, category] of [
    ['UGKbe95mlWjWfLPJ', '2', 5, 'kOfoTuyeAYAGbsbO', null],
    ['2zKE73D6VQ9ufbsp', '3', 5, 'rdYOFHNisCHmNVe7', null],
    ['2zKE73D6VQ9ufbss', '3', 10, 'j2dNyrLPCqrvEB0g', 'splash'],
  ]) {
    const variant = override(id, actions);
    const damage = variant?.damage?.[damageId];
    const save = variant?.defense?.save;
    if (variant?.area?.type !== 'burst' || variant.area.value !== radius || damage?.type !== 'acid'
      || Object.keys(variant.damage).length !== 1
      || damage.category !== category || save?.statistic !== 'reflex' || save.basic !== false) continue;

    if (category !== 'splash') save.basic = true;
    else if (Object.keys(save).every(key => key === 'basic' || key === 'statistic')) {
      if (Object.keys(variant.defense).length === 1) variant.defense = null;
      else variant.defense.save = null;
    }
  }
}

function correctTendrilStrike(source, pack) {
  if (!matchesSource(source, pack, AC_PACK, TENDRIL_STRIKE)) return;
  const feat = source.system;
  if (feat?.slug !== 'tendril-strike' || !feat.traits?.value?.includes('eidolon')
    || !Array.isArray(feat.rules) || feat.rules.length) return;
  // Compendium.pf2e.actionspf2e.Item.YpuEmI1fJBZD3kMc
  feat.rules = [
    {key: 'RollOption', option: 'tendril-strike', toggleable: true},
    {key: 'ActiveEffectLike', mode: 'add', path: 'system.attributes.reach.base', phase: 'afterDerived',
      predicate: ['tendril-strike'], value: 5},
  ];
}

// Foundry hands the constructor its own mutable source. PF2e builds spell
// variants from it, and a native toggle writes back to its source rule index.
export function registerItemSourceCorrections({game, config = globalThis.CONFIG, libWrapper = globalThis.libWrapper}) {
  if (game.system?.id !== 'pf2e') return;
  for (const [type, correct] of [['spell', correctCausticBlast], ['feat', correctTendrilStrike]]) {
    const prototype = config?.PF2E?.Item?.documentClasses?.[type]?.prototype;
    const initialize = prototype?._initializeSource;
    if (typeof initialize !== 'function') continue;
    function initializeSource(wrapped, data, options) {
      const source = wrapped(data, options);
      correct(source, this.parent ? null : options?.pack);
      return source;
    }
    if (typeof libWrapper?.register === 'function') {
      libWrapper.register(MODULE_ID, `CONFIG.PF2E.Item.documentClasses.${type}.prototype._initializeSource`, initializeSource, 'WRAPPER');
    } else {
      Object.defineProperty(prototype, '_initializeSource', {configurable: true, writable: true, value(data, options) {
        return initializeSource.call(this, initialize.bind(this), data, options);
      }});
    }
  }
}
