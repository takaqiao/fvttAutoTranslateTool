import {MODULE_ID} from "./rules.mjs";
import {UserFacingError} from './errors.mjs';

const GREAT_SWORD_SOURCE = "Compendium.pf2e-team-plus-magic.items.Item.xG5u93m95hjqPR4b";
const VOID_WARP_SOURCE = "Compendium.pf2e-team-plus-magic.items.Item.g2xM25qb607keJxw";
const QI_FEAT_SOURCE = "Compendium.pf2e-team-plus-tian-xia.player-options.Item.ny1FcO87ZDyDQYAu";
const QI_SPELL_SOURCE = "Compendium.pf2e-team-plus-tian-xia.player-options.Item.cRnnxbFQLUzvgnPG";
const WRONG_DRAGONBREATH_FORMULA = "((@item.system.runes.striking + 2) * 2)";
const CORRECT_DRAGONBREATH_FORMULA = "((@item.system.runes.striking + 1) * 2)";
const VOID_WARP_PATH = "system.overlays.np6AuFc56zRKjwBM.system.damage.XoyXJJytPkTqPW6c.formula";

/**
 * Inspect serialized actor data without accessing Foundry or changing the input.
 * Each update includes flat document paths and their exact original values so
 * the caller can back up and recheck the original immediately before applying it.
 * Missing spells are recommendations, never fetched or created by this function.
 */
export function buildRepairPlan(actorData) {
  const plan = { updates: [], missingSpells: [], warnings: [] };
  const items = Array.isArray(actorData?.items) ? actorData.items : [];

  for (const item of items) {
    const source = item?._stats?.compendiumSource;
    if (source === GREAT_SWORD_SOURCE && item.type === "weapon") {
      const description = item.system?.description?.value;
      if (typeof description === "string" && description.includes(WRONG_DRAGONBREATH_FORMULA)) {
        plan.updates.push({
          itemId: item._id,
          reason: "dragonbreath-damage-scaling",
          changes: { "system.description.value": description.replaceAll(WRONG_DRAGONBREATH_FORMULA, CORRECT_DRAGONBREATH_FORMULA) },
          originals: { "system.description.value": description },
        });
      } else if (typeof description !== "string" || !description.includes(CORRECT_DRAGONBREATH_FORMULA)) {
        plan.warnings.push({
          code: "dragonbreath-formula-unrecognized", itemId: item._id,
          message: "龙息武器的伤害公式与已知版本不符，保留原文。",
        });
      }

      const mismatchedRule = (item.system?.rules ?? []).some((rule) =>
        rule.key === "AdjustModifier" && Array.isArray(rule.predicate) &&
        rule.predicate.some((predicate) => Array.isArray(predicate?.eq) &&
          predicate.eq[0] === "{actor|flags.pf2e.dragonblood.dragon}" && predicate.eq[1] === "adamantine"));
      if (mismatchedRule) {
        plan.warnings.push({
          code: "dragonbreath-dragon-mismatch", itemId: item._id,
          message: "圣天龙息巨剑的龙血判定仍引用 adamantine；尚未确认正确龙种标识，保留规则，待 GM 确认。",
        });
      }
    }

    if (source === VOID_WARP_SOURCE && item.type === "spell") {
      const formula = item.system?.overlays?.np6AuFc56zRKjwBM?.system?.damage?.XoyXJJytPkTqPW6c?.formula;
      if (formula === "1d4") {
        plan.updates.push({
          itemId: item._id,
          reason: "dynamic-void-warp-two-action-damage",
          changes: { [VOID_WARP_PATH]: "2d4" },
          originals: { [VOID_WARP_PATH]: "1d4" },
        });
      } else if (formula !== "2d4") {
        plan.warnings.push({
          code: "void-warp-overlay-unrecognized", itemId: item._id,
          message: "动态虚能噬的两动作变体与已知版本不符，保留原有伤害。",
        });
      }
    }
  }

  const qiFeat = items.find((item) => item?.type === "feat" && item._stats?.compendiumSource === QI_FEAT_SOURCE);
  const hasQiSpell = items.some((item) => item?.type === "spell" && item._stats?.compendiumSource === QI_SPELL_SOURCE);
  if (qiFeat && !hasQiSpell) {
    const candidateEntryIds = items.filter((item) => item?.type === "spellcastingEntry" &&
      item.system?.prepared?.value === "focus" && item.system?.tradition?.value === "occult" &&
      item.system?.ability?.value === "wis").map((entry) => entry._id);
    const spellcastingEntryId = candidateEntryIds.length === 1 ? candidateEntryIds[0] : null;
    plan.missingSpells.push({
      featId: qiFeat._id, sourceUuid: QI_SPELL_SOURCE, spellcastingEntryId, candidateEntryIds,
      reason: "sword-qi-wave-spell-missing",
    });
    if (!spellcastingEntryId) {
      plan.warnings.push({
        code: "sword-qi-focus-entry-unresolved", itemId: qiFeat._id,
        message: "缺少剑气波法术，但无法唯一确定使用感知的异能聚能施法条目。",
      });
    }
  }
  return plan;
}

const itemsOf=actor=>Array.from(actor.items?.values?.()??actor.items??[]);
const atPath=(object,path)=>path.split(".").reduce((at,key)=>at?.[key],object);
const escape=value=>String(value??"").replace(/[&<>"']/g,ch=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]));
const autoField=update=>update.reason==="dynamic-void-warp-two-action-damage";
export const needsAutomaticRepair=plan=>plan.updates.some(autoField);

export async function applyReviewedRepairs(actor,{fromUuid,automatic=false,review}={}) {
 const plan=buildRepairPlan(actor.toObject()),results=[];
 if(review!==undefined&&review!==JSON.stringify(plan))throw new UserFacingError("待修项目已改变，请重新打开角色维护查看。");
 for(const update of plan.updates.filter(update=>!automatic||autoField(update))){
  const item=actor.items.get(update.itemId);
  if(!item)continue;
  const raw=item.toObject(),prior=item.flags?.[MODULE_ID]?.repairBackup??[];
  const additions=Object.entries(update.changes).map(([path,after])=>{
   if(atPath(raw,path)!==update.originals[path])throw new UserFacingError(`${item.name}已被同时编辑，已停止修复。`);
   return {path,before:update.originals[path],after};
  });
  await item.update({...update.changes,[`flags.${MODULE_ID}.repairBackup`]:[...prior.filter(entry=>!additions.some(a=>a.path===entry.path)),...additions]});
  results.push(`${item.name}（${additions.map(a=>a.path).join("、")}）`);
 }
 if(!automatic)for(const missing of plan.missingSpells){
  if(!missing.spellcastingEntryId)continue;
  const source=await fromUuid(missing.sourceUuid);
  if(source?.type!=="spell"||source.uuid!==missing.sourceUuid)throw new UserFacingError("无法读取剑气波源法术，请确认天夏+已启用。");
  const live=buildRepairPlan(actor.toObject()).missingSpells.find(s=>s.featId===missing.featId);
  if(!live)continue;
  if(live.spellcastingEntryId!==missing.spellcastingEntryId)throw new UserFacingError("剑气波施法栏已改变，请重新打开维护面板查看。");
  const entry=actor.items.get(live.spellcastingEntryId),data=source.toObject();
  delete data._id;
  data.system.location={...data.system.location,value:entry.id};
  data.flags={...data.flags,[MODULE_ID]:{...data.flags?.[MODULE_ID],importedSpell:true,importedEntryId:entry.id}};
  data._stats={...data._stats,compendiumSource:missing.sourceUuid};
  const [spell]=await actor.createEmbeddedDocuments("Item",[data]);
  if(!spell)throw new UserFacingError("剑气波未补入，请在角色卡上手动补上。");
  results.push(`新增 ${spell.name} → ${entry.name}`);
 }
 return results.length?`已修复：${results.join("；")}。`:"没有可执行的修复。";
}

export async function undoReviewedRepairs(actor) {
 const items=itemsOf(actor).filter(item=>item.flags?.[MODULE_ID]?.repairBackup?.length);
 const rollback=item=>{
  const raw=item.toObject(),changes={};
  for(const {path,before,after} of item.flags[MODULE_ID].repairBackup){
   if(atPath(raw,path)!==after)throw new UserFacingError(`${item.name} 的 ${path} 已被再次编辑，停止回滚以保留新修改。`);
   changes[path]=before;
  }
  return changes;
 };
 if(!items.length)return "没有可回滚的字段。";
 for(const item of items)rollback(item);
 await actor.update({[`flags.${MODULE_ID}.autoRepairDisabled`]:true});
 for(const item of items)await item.update({...rollback(item),[`flags.${MODULE_ID}.-=repairBackup`]:null});
 return `已回滚 ${items.map(item=>item.name).join("、")} 的字段，并暂停此角色的队伍维护。补入的剑气波可在法术栏手动删除。`;
}

export function repairReviewHTML(actor,plan=buildRepairPlan(actor.toObject())) {
 const items=itemsOf(actor),name=id=>escape(actor.items.get(id)?.name??id),rows=[];
 for(const update of plan.updates)rows.push(`<li>${name(update.itemId)} · ${Object.keys(update.changes).map(escape).join("、")} · ${autoField(update)?"两动作从 1d4 改为 2d4":"旧装备迁移：每颗武器伤害骰对应 2d6 龙息伤害"}</li>`);
 for(const spell of plan.missingSpells)rows.push(`<li>补入剑气波 → ${spell.spellcastingEntryId?name(spell.spellcastingEntryId):"施法栏待 GM 选择，跳过补入"}</li>`);
 for(const item of items){
  const flags=item.flags?.[MODULE_ID],raw=item.toObject?.()??item;
  for(const backup of flags?.repairBackup??[])rows.push(`<li>${escape(item.name)} · ${escape(backup.path)} · ${atPath(raw,backup.path)===backup.after?"可回滚至备份":"已另行编辑，暂停回滚"}</li>`);
  if(flags?.importedSpell)rows.push(`<li>已补入 ${escape(item.name)}（${escape(item.id)}） · 当前施法栏 ${name(raw.system?.location?.value??"未分配")}。如需撤销，请从角色卡手动删除该法术。</li>`);
  const manual=[...Object.keys(flags?.eldamonDataRepair?.before??{}),...Object.keys(flags?.fortressRuleRepair?.before??{}),...(flags?.avWaveRepair?.changes??[]).map(c=>`system.rules.${c.index}.${c.path}`)];
  if(manual.length)rows.push(`<li>${escape(item.name)} · ${[...new Set(manual)].map(escape).join("、")} · 专项修复备份，须由 GM 在物品上单独检查和恢复。</li>`);
 }
 rows.push(...plan.warnings.map(w=>`<li>${escape(w.message)}</li>`));
 const disabled=actor.flags?.[MODULE_ID]?.autoRepairDisabled;
 return `<fieldset><legend>角色卡维护</legend><p>当前角色的队伍维护${disabled?"已暂停":"已启用"}。回滚会暂停此角色的队伍批处理，包括动态虚能噬、爱达梦资料、特殊效果规则、符文绑定与灵识等能力的定期检查。可在此面板手动修复或恢复队伍维护。</p>${rows.length?`<ul>${rows.join("")}</ul>`:"<p>没有待修复或已备份的条目。</p>"}</fieldset>`;
}
