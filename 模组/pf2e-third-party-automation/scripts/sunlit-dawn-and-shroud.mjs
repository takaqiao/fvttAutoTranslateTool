import {MODULE_ID, hasSource} from './rules.mjs';
import {isSuppressedItem} from './exploration/capabilities.mjs';
import {isActiveGM, publicTargetName, upsertOwnedEffect} from './native-context.mjs';
import {SerialActions} from './runtime.mjs';
import {canReadCard, canSeeToken} from './card-markup.mjs';
import {nextOwnTurnTiming} from './campaign-feats.mjs';
import {CONTINGENT_SHROUD_WORLDS, SUNLIT_DAWN_WORLDS} from './world-gates.mjs';
import {UserFacingError, failedReply, replyError} from './errors.mjs';

const dawn = 'Compendium.witches-remaster.witches-remaster-familiar-abilities.Item.zEmYY8001YEtSvHf';
const shroud = 'Compendium.battlezoo-eldamon-pf2e.eldamon-features.Item.1ZMzXDwwYipZShTG';
export {dawn as SUNLIT_DAWN_SOURCE, shroud as CONTINGENT_SHROUD_SOURCE};
const dazzled = 'Compendium.pf2e.conditionitems.Item.TkIyaNPgTZFBCCuh';
const shrouded = 'Compendium.battlezoo-eldamon-pf2e.conditions.Item.SXQzSmgPZv0IFSlN';
const limned = 'Compendium.battlezoo-eldamon-pf2e.conditions.Item.5tWqbv3Iu1FlrOx6';
const DAWN_RANGE = 15;
const SOCKET_DAWN = 'sunlit-dawn:apply';

const values = collection => Array.from(collection?.values?.() ?? collection ?? []);
const activeSource = (item, source) => hasSource(item, source) && !isSuppressedItem(item);
const authorId = message => message?.author?.id ?? message?.user?.id ?? message?.user;
const ownEffect = (actor, key) => values(actor?.items).find(item => item.type === 'effect' && item.flags?.[MODULE_ID]?.nativeEffectKey === key);

/**
 * The ability a posted card starts, judged for `user`: the author on the
 * author's client, the requesting player on the GM's.
 */
export function abilityTrigger(message, user) {
 const pf = message?.flags?.pf2e;
 if (!pf || message.visible === false || message.isContentVisible === false || message.isRoll) return null;
 const origin = pf.origin;
 const cast = origin?.type === 'spell' && pf.casting && origin.rollOptions?.includes('origin:action:slug:cast-a-spell')
  && origin.rollOptions.includes('origin:item:trait:hex') && (!pf.context || pf.context.type === 'spell-cast');
 const ability = !pf.context && ['action', 'feat'].includes(origin?.type);
 if (!cast && !ability) return null;
 const actor = message.actor;
 if (!actor?.testUserPermission(user, 'OWNER') || origin.actor !== actor.uuid || typeof origin.uuid !== 'string') return null;
 const item = actor.items.get(origin.uuid.split('.').at(-1));
 if (item?.uuid !== origin.uuid || item.type !== origin.type || isSuppressedItem(item)) return null;
 if (cast) {
  const familiar = actor.familiar;
  const feature = familiar?.master === actor && familiar.testUserPermission(user, 'OWNER')
   ? familiar.itemTypes.action.find(action => activeSource(action, dawn)) : null;
  return feature ? {kind: 'sunlit-dawn', master: actor, familiar, feature} : null;
 }
 if (actor.type === 'familiar' && activeSource(item, dawn)) {
  return actor.master ? {kind: 'sunlit-dawn', master: actor.master, familiar: actor, feature: item} : null;
 }
 return activeSource(item, shroud) ? {kind: 'contingent-shroud', actor} : null;
}

/**
 * Enemies of the master among `targets`, within 15 feet of the familiar's
 * token on their scene. A familiar with no token there is not measured.
 */
export function sunlitDawnTargets(targets, {master, familiar}) {
 return values(targets).map(target => target?.document ?? target).filter(target => {
  if (!target?.actor || target.actor.isEnemyOf?.(master) !== true) return false;
  const own = values(target.parent?.tokens).find(token => token.actorId === familiar.id);
  if (!own) return true;
  const feet = own.object?.distanceTo?.(target.object);
  return Number.isFinite(feet) && feet <= DAWN_RANGE;
 });
}

export function sunlitDawnEffect({master, feature, target, worldTime, combat}) {
 return {
  name: '日出之魔宠：目眩', type: 'effect', img: feature.img,
  system: {
   duration: {value: 1, unit: 'rounds', expiry: 'turn-start', sustained: false},
   // PF2e sets the start when it creates an effect, not when an existing one is refreshed.
   start: {value: worldTime, initiative: master.combatant?.initiative ?? combat?.combatant?.initiative ?? null},
   // A familiar shares its master's combatant but is never the turn's actor,
   // so with the familiar as origin the effect would end a round late.
   context: {origin: {actor: master.uuid, token: null, item: feature.uuid, rollOptions: []}, target: {actor: target.actor.uuid, token: target.uuid}, roll: null},
   // Rubbing its eyes deletes the Dazzled condition, and with it this effect.
   rules: [{key: 'GrantItem', uuid: dazzled, onDeleteActions: {grantee: 'cascade'}}],
   tokenIcon: {show: false},
  },
 };
}

/** Rounds until the end of the combatant's first turn, or null without an initiative. */
export function contingentShroudTiming(combatant) {
 const combat = combatant.parent;
 if (combat.started) {
  const timing = nextOwnTurnTiming(combatant.actor, combat);
  return timing && {rounds: timing.rounds, initiative: timing.initiative};
 }
 // Before the encounter starts there is no current combatant, and PF2e keeps a
 // 0-round turn-end effect for one more second. Starting the encounter does not
 // advance world time; from round 1 the effect ends once the turn passes this initiative.
 return typeof combatant.initiative === 'number' ? {rounds: 0, initiative: combatant.initiative} : null;
}

export function contingentShroudEffect(source, {rounds, initiative, worldTime}) {
 if (source?.type !== 'effect' || source.system?.badge?.type !== 'counter') throw new UserFacingError('应变影蔽：读不到原包的影蔽效果。');
 const data = structuredClone(source);
 delete data._id;
 data.system.badge.value = 1;
 data.system.duration = {value: rounds, unit: 'rounds', expiry: 'turn-end', sustained: false};
 data.system.start = {value: worldTime, initiative};
 data._stats = {...data._stats, compendiumSource: shrouded};
 return data;
}

/**
 * Sunlit Dawn and Contingent Shroud put on their effects when the ability is
 * used; PF2e's effect tracker removes them when they expire.
 */
export function createSunlitDawnAndShroud({game, fromUuid = globalThis.fromUuid, fromUuidSync = uuid => globalThis.fromUuidSync(uuid), onError = console.error}) {
 const queue = new SerialActions(), rolling = new Set();
 let socket = null;

 async function requestDawn(message, trigger) {
  if (!socket || !game.users.activeGM) return;
  const targets = sunlitDawnTargets(game.user.targets, trigger);
  if (targets.length !== 1) return;
  const result = await socket.executeAsUser(SOCKET_DAWN, game.users.activeGM.id, message.id, targets[0].uuid);
  if (!result?.ok) throw replyError(result, '主 GM 没有返回日出之魔宠的结果。');
 }

 function applyDawn(messageId, targetUuid, user) {
  return queue.run(SOCKET_DAWN, async () => {
   if (!isActiveGM(game)) throw Error('日出之魔宠须由当前主 GM 执行。');
   const message = game.messages.get(messageId), trigger = abilityTrigger(message, user);
   if (trigger?.kind !== 'sunlit-dawn' || authorId(message) !== user?.id) throw new UserFacingError('日出之魔宠：找不到这张施法卡。');
   if (message.flags?.[MODULE_ID]?.sunlitDawn) return;
   const target = await fromUuid(targetUuid);
   if (target?.documentName !== 'Token' || target.actor?.isEnemyOf?.(trigger.master) !== true) throw new UserFacingError('日出之魔宠：目标不是主人的敌人。');
   const data = sunlitDawnEffect({...trigger, target, worldTime: game.time.worldTime, combat: game.combat});
   await upsertOwnedEffect(target.actor, 'sunlit-dawn:' + trigger.master.uuid, data);
   await message.update({[`flags.${MODULE_ID}.sunlitDawn`]: {targetUuid: target.uuid, master: trigger.master.name}});
  });
 }

 function renderReceipt(message, html) {
  if (!canReadCard(message, game.user)) return;
  const receipt = message.flags?.[MODULE_ID]?.sunlitDawn, root = html?.[0] ?? html;
  const body = receipt && root?.querySelector?.('.message-content');
  if (!body || body.querySelector('[data-tpa-sunlit-dawn]')) return;
  const target = fromUuidSync(receipt.targetUuid);
  const name = canSeeToken(target, game.user) ? publicTargetName(target, {game}) : '目标';
  const line = body.ownerDocument.createElement('p');
  line.dataset.tpaSunlitDawn = '';
  line.textContent = `日出之魔宠：${name}目眩，至${receipt.master}下回合开始。`;
  body.append(line);
 }

 function shroudEligible(combatant) {
  const combat = combatant?.parent, actor = combatant?.actor;
  return !!actor && combat === game.combat && combat.round <= 1 && combatant.roundOfLastTurn == null
   && typeof combatant.initiative === 'number' && actor.testUserPermission(game.user, 'OWNER')
   && values(actor.items).some(item => item.type === 'feat' && activeSource(item, shroud));
 }

 /** Without `create`, only an effect this encounter already has is refreshed. */
 function applyShroud(combatant, {create}) {
  if (!shroudEligible(combatant)) return;
  const actor = combatant.actor, key = 'contingent-shroud:' + combatant.parent.id;
  return queue.run(actor.uuid, async () => {
   const existing = ownEffect(actor, key);
   if (!existing && !create) return;
   const glowing = values(actor.items).filter(item => item.type === 'effect' && hasSource(item, limned));
   if (!existing && glowing.length) return actor.deleteEmbeddedDocuments('Item', glowing.map(item => item.id));
   const source = await fromUuid(shrouded);
   // updateCombatant runs before Combat sorts the new initiative into its
   // turns; after the await above the turn order includes it.
   const timing = contingentShroudTiming(combatant);
   if (!timing) return;
   await upsertOwnedEffect(actor, key, contingentShroudEffect(source?.toObject?.(), {...timing, worldTime: game.time.worldTime}));
  });
 }

 function register({Hooks, socket: channel} = {}) {
  const enabled = gate => game.system?.id === 'pf2e' && gate.has(game.world?.id);
  const dawnEnabled = enabled(SUNLIT_DAWN_WORLDS), shroudEnabled = enabled(CONTINGENT_SHROUD_WORLDS);
  const subscriptions = [];
  const on = (name, fn) => subscriptions.push([name, Hooks.on(name, fn)]);
  if (dawnEnabled) {
   socket = channel ?? null;
   socket?.register(SOCKET_DAWN, async function(messageId, targetUuid) {
    try {
     await applyDawn(messageId, targetUuid, game.users.get(this.socketdata.userId));
     return {ok: true};
    } catch (error) {
     onError(error);
     return failedReply(error);
    }
   });
   on('renderChatMessageHTML', renderReceipt);
  }
  if (dawnEnabled || shroudEnabled) on('createChatMessage', (message, _options, userId) => {
   if (userId !== game.user.id) return;
   const trigger = abilityTrigger(message, game.user);
   if (dawnEnabled && trigger?.kind === 'sunlit-dawn') return requestDawn(message, trigger).catch(onError);
   if (shroudEnabled && trigger?.kind === 'contingent-shroud') {
    // Phasing in on the first round is declared by posting the feature.
    const combatant = values(game.combat?.combatants).find(c => c.actor?.uuid === trigger.actor.uuid);
    return applyShroud(combatant, {create: true})?.catch(onError);
   }
  });
  if (shroudEnabled) {
   // Rolling initiative fills an empty value; a later edit only refreshes an existing effect.
   on('preUpdateCombatant', (combatant, changes, _options, userId) => {
    if (userId === game.user.id && combatant.initiative == null && typeof changes?.initiative === 'number') rolling.add(combatant.uuid);
   });
   on('updateCombatant', (combatant, changes, _options, userId) => {
    const rolled = rolling.delete(combatant.uuid);
    if (userId === game.user.id && typeof changes?.initiative === 'number') return applyShroud(combatant, {create: rolled})?.catch(onError);
   });
  }
  return () => {
   for (const [name, id] of subscriptions) Hooks.off(name, id);
  };
 }

 return {register};
}
