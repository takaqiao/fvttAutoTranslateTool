import {MODULE_ID} from './rules.mjs';
import {upsertOwnedEffect} from './native-context.mjs';
import {safeDeleteEffects} from './runtime.mjs';

const EXPENDED_KEY='spellstrike-expended';
const values=c=>Array.from(c?.values?.()??c??[]),own=d=>d?.flags?.[MODULE_ID]??{};
const expendedEffects=actor=>values(actor.items).filter(i=>i.type==='effect'&&own(i).nativeEffectKey===EXPENDED_KEY);
// 0.11.x stored the charge as an actor flag. It is still honoured and removed on the next spend or recharge.
const legacy=actor=>own(actor).spellstrike;
const clearLegacy=actor=>legacy(actor)===undefined?undefined:actor.update({[`flags.${MODULE_ID}.-=spellstrike`]:null});

/** Started encounters the actor fights in. Recharging is free outside them, so a spent charge only blocks here. */
export const encounterIds=(actor,game)=>new Set(values(game.combats).filter(combat=>combat?.started===true&&values(combat.combatants).some(c=>c?.actor?.uuid===actor.uuid)).map(combat=>combat.id));

export function isSpent(actor,game){
 const current=encounterIds(actor,game),old=legacy(actor);
 return expendedEffects(actor).some(effect=>current.has(own(effect).combatId))||old?.charged===false&&typeof old.combatId==='string'&&current.has(old.combatId);
}

/** Outside a started encounter nothing is recorded: the next Strike would recharge for free anyway. */
export async function spend(actor,{messageId,combatId,img}){
 if(combatId)await upsertOwnedEffect(actor,EXPENDED_KEY,{type:'effect',name:'法术打击已用 Spellstrike Expended',img:img??'systems/pf2e/icons/actions/OneAction.webp',
  system:{slug:'tpa-spellstrike-expended',description:{value:'<p>本场遭遇已用过法术打击。使用法术打击充能、施放汇聚法术或魔战士分析后移除。</p>'},duration:{value:-1,unit:'encounter',expiry:null,sustained:false},rules:[]},
  flags:{[MODULE_ID]:{messageId,combatId}}});
 await clearLegacy(actor);
}
export const spendRecorded=(actor,game,combatId)=>combatId?isSpent(actor,game):!isSpent(actor,game)&&legacy(actor)===undefined;

export async function recharge(actor){
 const ids=expendedEffects(actor).map(effect=>effect.id);
 if(ids.length)await safeDeleteEffects(actor,ids);
 await clearLegacy(actor);
}
export const rechargeRecorded=actor=>!expendedEffects(actor).length&&legacy(actor)===undefined;

/**
 * PF2e deletes encounter-length effects when a started encounter is deleted, but
 * only while automation.removeExpiredEffects is on. Otherwise the active GM
 * removes the Expended effects this encounter left on its combatants.
 */
export async function clearEndedEncounter(combat,game){
 if(game.pf2e?.settings?.automation?.removeEffects)return;
 for(const actor of new Set(values(combat?.combatants).map(c=>c?.actor).filter(Boolean))){
  const ids=expendedEffects(actor).filter(effect=>own(effect).combatId===combat.id).map(effect=>effect.id);
  if(ids.length)await safeDeleteEffects(actor,ids);
 }
}
