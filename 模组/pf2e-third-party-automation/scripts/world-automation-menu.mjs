import {MODULE_ID,normalizeUuid} from './rules.mjs';
import {DESTRUCTIVE_BLOCK_SOURCE} from './shield-damage-adapter.mjs';
import {DISARMING_BLOCK_SOURCE} from './disarming-block.mjs';
import {DEFENSIVE_ADVANCE_SOURCE} from './defensive-advance-compat.mjs';
import {GLIMPSE_SOURCES} from './glimpse-source.mjs';
import {SPIRITUAL_SCAR_SOURCE} from './spiritual-scar-native.mjs';
import {RUNE_TRANSFER_SOURCE} from './rune-transfer.mjs';
import {DOUBLE_SLICE} from './dual-strike-roll.mjs';
import {dualStrikeSwordCompatibilityOn} from './dual-strike-critical-compat.mjs';
import {FEAR_SOURCES} from './fear-automation.mjs';
import {FORCE_BARRAGE_SOURCE} from './force-barrage-rules.mjs';
import {ROARING_APPLAUSE_SOURCE} from './roaring-applause-rules.mjs';
import {COMMUNAL_HEALING_SOURCE} from './communal-healing.mjs';
import {PRAYER_SOURCES} from './desperate-prayer.mjs';
import {SUNLIT_DAWN_SOURCE,CONTINGENT_SHROUD_SOURCE} from './sunlit-dawn-and-shroud.mjs';
import {ELECTRICITY_BASIC_SOURCES} from './eldamon-electricity.mjs';
import {BOB2_SWASHBUCKLER_SOURCES} from './bob2-swashbuckler.mjs';
import {MAGUS_ANALYSIS_SOURCE} from './magus-analysis.mjs';
import {BOB2_RULE_SOURCES} from './bob2-rule-links.mjs';
import {COUNTER_PERFORMANCE_SOURCE} from './counter-performance.mjs';
import {DEATHS_CALL_SOURCE} from './deaths-call.mjs';
import {PREMONITION_SOURCE} from './premonition-of-avoidance.mjs';
import {BRAVERY_SOURCE} from './bravery.mjs';
import {BARD_FAMILIAR_SOURCES} from './bard-familiar.mjs';
import {ALBATROSS_CURSE_SOURCE} from './fortress-rule-compat.mjs';
import {TRANSCENDENT_DEFLECTION_SOURCE} from './transcendent-deflection-rules.mjs';
import {ELEMENTAL_POWERS_SOURCE} from './native-iwr-status.mjs';
import {hasMaintenanceGap} from './maintenance-gap.mjs';
import {UserFacingError} from './errors.mjs';
import {reportError} from './usage-events.mjs';

const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const values=c=>Array.from(c?.values?.()??c??[]);
const setting=(game,key)=>game.settings.settings.get(`${MODULE_ID}.${key}`);

// Each row is a registered world setting. `sources` are the items the feature
// itself looks for; `read`/`write` map a non-Boolean setting to the checkbox.
const GROUPS=[
 ['盾牌与防御反应',[
  {key:'enableDestructiveBlock',sources:[DESTRUCTIVE_BLOCK_SOURCE]},
  {key:'enableShieldBlock',sources:[DISARMING_BLOCK_SOURCE]},
  {key:'enableDefensiveAdvance',sources:[DEFENSIVE_ADVANCE_SOURCE]},
  {key:'enableGlimpse',sources:[GLIMPSE_SOURCES.glimpse]},
  {key:'enableSpiritualScar',sources:[SPIRITUAL_SCAR_SOURCE]},
 ]],
 ['打击与战技',[
  {key:'enableRuneTransfer',sources:[RUNE_TRANSFER_SOURCE]},
  {key:'dualStrikeSwordCompatibility',sources:[DOUBLE_SLICE],read:dualStrikeSwordCompatibilityOn,write:on=>on?'on':'off'},
  {key:'battleCryInitiativeProvider',sources:[FEAR_SOURCES.battle],read:game=>game.settings.get(MODULE_ID,'battleCryInitiativeProvider')!=='table',write:on=>on?'auto':'table'},
 ]],
 ['法术与聚能',[
  {key:'enableForceBarrage',sources:[FORCE_BARRAGE_SOURCE]},
  {key:'enableRoaringApplause',sources:[ROARING_APPLAUSE_SOURCE]},
  {key:'enableCommunalHealing',sources:[COMMUNAL_HEALING_SOURCE]},
  {key:'enableDesperatePrayer',sources:[PRAYER_SOURCES.prayer]},
  {key:'enableSunlitDawn',sources:[SUNLIT_DAWN_SOURCE]},
 ]],
 ['爱达梦 Eldamon',[
  {key:'enableElectricitySettlement',sources:[ELECTRICITY_BASIC_SOURCES.element]},
  {key:'enableContingentShroud',sources:[CONTINGENT_SHROUD_SOURCE]},
 ]],
 ['职业联动',[
  {key:'enableCharacterLinks',sources:[BOB2_SWASHBUCKLER_SOURCES.feature,MAGUS_ANALYSIS_SOURCE,BOB2_RULE_SOURCES.overture,COUNTER_PERFORMANCE_SOURCE,
   DEATHS_CALL_SOURCE,PREMONITION_SOURCE,BRAVERY_SOURCE,BARD_FAMILIAR_SOURCES.focus,BARD_FAMILIAR_SOURCES.accompanist]},
 ]],
 ['规则修正与提醒',[
  {key:'enableRuleCompatibility',sources:[BOB2_RULE_SOURCES.overture,BOB2_RULE_SOURCES.blood]},
  {key:'enableSpellRuleCompatibility',sources:[PRAYER_SOURCES.lay,ALBATROSS_CURSE_SOURCE]},
  {key:'enableNativeIwrStatus',sources:[TRANSCENDENT_DEFLECTION_SOURCE,ELEMENTAL_POWERS_SOURCE,SPIRITUAL_SCAR_SOURCE]},
  {key:'configurationAutoApply'},
 ]],
];

const registeredGroups=game=>GROUPS.map(([label,rows])=>[label,rows.filter(row=>setting(game,row.key))]).filter(([,rows])=>rows.length);
const isOn=(game,row)=>row.read?row.read(game):game.settings.get(MODULE_ID,row.key)===true;

/** Character names per row key, from one pass over the world's actors. A
 * familiar's ability counts for its master. */
function holdersByKey(game,rows){
 const keysBySource=new Map(),holders=new Map();
 for(const row of rows){
  if(!row.sources)continue;
  holders.set(row.key,new Set());
  for(const source of row.sources){const id=normalizeUuid(source);keysBySource.set(id,[...keysBySource.get(id)??[],row.key]);}
 }
 for(const actor of values(game.actors)){
  if(!['character','familiar'].includes(actor.type))continue;
  const name=actor.type==='familiar'?actor.master?.name??actor.name:actor.name;
  for(const item of values(actor.items))for(const source of new Set([item.sourceId,item._stats?.compendiumSource,item.flags?.core?.sourceId].map(normalizeUuid)))
   for(const key of keysBySource.get(source)??[])holders.get(key).add(name);
 }
 return holders;
}

export function worldAutomationGroups(game){
 const groups=registeredGroups(game),holders=holdersByKey(game,groups.flatMap(([,rows])=>rows));
 return groups.map(([label,rows])=>({label,rows:rows.map(row=>{
  const {name,hint}=setting(game,row.key);
  return {key:row.key,name,hint,checked:isOn(game,row),holders:holders.has(row.key)?[...holders.get(row.key)]:null};
 })}));
}

/** Writes only the rows whose checkbox changed. Returns whether one of them needs a reload. */
export async function saveWorldAutomation(game,checked){
 let reload=false;
 for(const [,rows] of registeredGroups(game))for(const row of rows){
  if(typeof checked[row.key]!=='boolean'||checked[row.key]===isOn(game,row))continue;
  await game.settings.set(MODULE_ID,row.key,row.write?row.write(checked[row.key]):checked[row.key]);
  reload||=setting(game,row.key).requiresReload===true;
 }
 return reload;
}

// 角色维护 opens the panel behind a character sheet's 第三方维护 button, which
// shows only while hasMaintenanceGap holds. The panel accepts only characters
// (requireOwner in runtime.mjs), so familiars are not listed.
// `gap` is null when the check itself failed: one character's broken data must not
// keep the whole menu from opening, and the GM can still open that panel.
function maintenanceRow(actor,api){
 let gap=null;
 try{gap=hasMaintenanceGap(actor,api);}
 catch(error){console.warn(MODULE_ID,`无法检查角色「${actor.name}」是否有待修复。`,error);}
 return {id:actor.id,name:actor.name,gap};
}

/** The world's characters, the ones with something to repair or that could not be checked first. */
export function maintenanceCharacters(game){
 const api=game.modules.get(MODULE_ID)?.api;
 return values(game.actors).filter(actor=>actor.type==='character').map(actor=>maintenanceRow(actor,api)).sort((a,b)=>(b.gap!==false)-(a.gap!==false));
}

/** Opens a character's maintenance panel for a GM. Resolves with the character's row once the panel closes. */
export async function openCharacterMaintenance(game,actorId){
 if(!game.user.isGM)throw new UserFacingError('只有 GM 能打开角色维护。');
 const actor=game.actors.get(actorId),api=game.modules.get(MODULE_ID)?.api;
 if(actor?.type!=='character')throw new UserFacingError('这个角色已经不在本世界了，请重新打开本窗口。');
 await api.open(actor);
 return maintenanceRow(actor,api);
}

const characterLabel=row=>{
 const mark=row.gap===null?'无法检查':row.gap?'有待修复':'';
 return `${esc(row.name)}${mark?` <span class="tpa-maintenance-gap">${mark}</span>`:''}`;
};
function renderCharacterMaintenance(characters){
 const list=characters.map(row=>`<button type="button" data-action="openMaintenance" data-actor-id="${esc(row.id)}">${characterLabel(row)}</button>`).join('');
 return `<fieldset class="tpa-character-maintenance"><legend>角色维护</legend><p class="hint">打开某个角色的维护面板：回滚数据修复、清除本模组效果、重置休息记录。</p>${list?`<div class="tpa-maintenance-actors">${list}</div>`:'<p>本世界还没有角色。</p>'}</fieldset>`;
}

function renderRow(row){
 const holders=row.holders&&`<p class="tpa-automation-holders">${row.holders.length?`本团持有人：${row.holders.map(esc).join('、')}`:'本团没有人有这项能力'}</p>`;
 return `<div class="tpa-automation-row"><label><input type="checkbox" name="${esc(row.key)}" ${row.checked?'checked':''}> ${esc(row.name)}</label>${holders||''}<p class="hint">${esc(row.hint)}</p></div>`;
}

export function registerWorldAutomationMenu(game){
 const {ApplicationV2}=globalThis.foundry.applications.api;
 class WorldAutomationMenu extends ApplicationV2{
  static DEFAULT_OPTIONS={id:'tpa-world-automation',tag:'form',classes:['tpa-world-automation'],window:{title:'本团自动化',resizable:true,contentClasses:['standard-form']},position:{width:600,height:680},
   // The mark is redrawn in place: rendering the form again would drop unsaved checkboxes.
   actions:{openMaintenance:(_event,target)=>openCharacterMaintenance(game,target.dataset.actorId).then(row=>{target.innerHTML=characterLabel(row);}).catch(error=>reportError(error))},
   form:{closeOnSubmit:true,handler:async(_event,_form,formData)=>{
    if(await saveWorldAutomation(game,formData.object))await globalThis.foundry.applications.settings.SettingsConfig.reloadConfirm({world:true});
   }}};
  async _prepareContext(){return {groups:worldAutomationGroups(game),characters:game.user.isGM?maintenanceCharacters(game):null};}
  async _renderHTML({groups,characters}){
   const body=groups.map(group=>`<fieldset><legend>${esc(group.label)}</legend>${group.rows.map(renderRow).join('')}</fieldset>`).join('');
   return `<div class="tpa-world-automation-body"><p class="hint">改完点保存，各客户端刷新后生效。</p>${body}${characters?renderCharacterMaintenance(characters):''}</div><footer class="form-footer"><button type="submit"><i class="fa-solid fa-floppy-disk"></i> 保存</button></footer>`;
  }
  _replaceHTML(result,content){content.innerHTML=result;}
 }
 game.settings.registerMenu(MODULE_ID,'worldAutomation',{
  name:'本团自动化',label:'选择本团用哪些自动化',icon:'fa-solid fa-list-check',
  hint:'按能力列出 TPA 的每个开关，写明本团谁有这项能力、玩家怎么用；末尾可打开各角色的维护面板。',type:WorldAutomationMenu,restricted:true,
 });
}
