import {MODULE_ID,findFeature} from './rules.mjs';
import {buildRepairPlan} from './repairs.mjs';
import {widenRepairReview} from './eldamon-data-repair.mjs';

/** Whether the GM has something to fix or settle in this character's 第三方维护
 * panel (createPanel in runtime.mjs): data repairs, a keen eye patch, an
 * interrupted reaction or rest record, a paused party repair, or daily
 * preparations that only the panel can make when Dailies is missing. */
export function hasMaintenanceGap(actor,api){
 const stored=actor.flags?.[MODULE_ID]??{},partial=stored.partialRest,pending=stored.cyclePending;
 const plan=buildRepairPlan(actor._source??actor.toObject()),keen=api?.inspectKeenEye?.(actor)?.action;
 const dailies=api?.capabilities?.dailies??api?.capabilities?.features?.dailies;
 return !!(plan.updates.length||plan.missingSpells.length||plan.warnings.length||widenRepairReview(actor).length||stored.autoRepairDisabled
  ||keen&&keen!=='none'||pending?.reactionId&&['claimed','settling','error'].includes(pending.status)
  ||partial?.status==='review'||partial?.night?.status==='review'
  ||!dailies&&(findFeature(actor,'legend')||findFeature(actor,'attunement')));
}
