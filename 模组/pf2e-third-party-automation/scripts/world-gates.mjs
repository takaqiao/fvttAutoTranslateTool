import {MODULE_ID} from './rules.mjs';
import {isActiveGM} from './native-context.mjs';

const AV1='avvvvvv',AV3='-',SOG='sog',SOG2='sog-2',FOTRP='pnvfcgjbf2cjp7gz',FORTRESS='ujx5r8oipw7ercdr',ECNU='avecnu',BOB2='bob-2',COTCT='cotct';
const TEAM_QA='team-automation-qa2',PILGRIM_QA='sog-pilgrim-qa';
const existingWorlds=new Set([AV1,AV3,SOG,SOG2,FOTRP,FORTRESS,ECNU,BOB2,COTCT,TEAM_QA,PILGRIM_QA]);
const shieldTeams=[AV1,AV3,SOG,SOG2,FOTRP,ECNU,TEAM_QA];
const shieldAndFortress=[...shieldTeams,FORTRESS],bothFortresses=[FORTRESS,BOB2];
const features=[];
let clientGame;
const enabledOnClient=new Map();

// The members keep the pre-0.10 defaults for existing campaigns. New PF2e
// worlds start with these providers available; each provider checks its source.
class WorldFeature extends Set {
 constructor(key,name,worlds,hint){
  super(worlds);this.key=key;this.name=name;this.hint=hint;
  features.push(this);
 }
 has(id){
  return id&&clientGame?.world?.id===id?worldFeatureEnabled(clientGame,this):super.has(id);
 }
}

const manual='关闭：照 PF2e 原样手动处理。';
export const DESTRUCTIVE_BLOCK_WORLDS=new WorldFeature('destructiveBlock','破坏性格挡 Destructive Block',shieldTeams,
 '开启后：持盾者在伤害卡上勾盾牌格挡并应用伤害时，可选普通格挡或破坏性格挡，TPA 按所选结算持盾者和盾牌受到的伤害。'+manual);
export const RUNE_TRANSFER_WORLDS=new WorldFeature('runeTransfer','断天剑，碎地拳 Cutting Heaven, Crushing Earth',shieldTeams,
 '开启后：玩家在角色卡使用这项专长并选一把武器，重拳缠手带的符文自动传到这把武器上，换装后跟着更新。关闭：不传符文，拳头和武器的接续照常。');
export const NATIVE_IWR_STATUS_WORLDS=new WorldFeature('nativeIwrStatus','提醒 GM：读不到抗力结果',shieldTeams,
 '开启后：系统更新后 TPA 读不到伤害的抗力和弱点结果时，主 GM 登入会收到提醒，列出要手动结算的能力。普通伤害不受影响。关闭：不提醒。');
export const SHIELD_BLOCK_WORLDS=new WorldFeature('shieldBlock','卸武格挡 Disarming Block',shieldAndFortress,
 '开启后：盾牌格挡完成后，弹窗问要不要对这次攻击的武器卸武，选了就由 TPA 掷卸武并结算，不再扣反应。'+manual);
// Older callers use this name for the shield-chain preference.
export const DEFENSIVE_ADVANCE_WORLDS=new WorldFeature('defensiveAdvance','列盾突进 Defensive Advance',[FORTRESS],
 '开启后：玩家在角色卡使用列盾突进，TPA 先举盾；玩家移动后，在同一张卡上选敌人和武器打击。'+manual);
export const DESPERATE_PRAYER_WORLDS=new WorldFeature('desperatePrayer','绝境祷告 Desperate Prayer',[FORTRESS],
 '开启后：没有聚能点时开始自己的回合，弹窗问要不要用，TPA 扣每日次数并给 1 点只能用于虔诚法术的聚能。'+manual);
export const ELECTRICITY_SETTLEMENT_WORLDS=new WorldFeature('electricitySettlement','电击元素 Electricity Element',[FORTRESS],
 '开启后：使用元素护盾或元素操控后，在那张卡上点按钮，TPA 让触发的敌人带电，并按回合到期。'+manual);
export const FORCE_BARRAGE_WORLDS=new WorldFeature('forceBarrage','力场飞弹 Force Barrage',[...bothFortresses,ECNU,SOG],
 '开启后：从法术所在的自发施法条目公开施放，施法卡上会出现「分弹」按钮，每个目标各出一张伤害卡。标志性法术可用任一有法术位的环，其他只用法术表中学会的那一环。Workbench 的独立分弹宏会另扣一次法术位，从角色卡施放后请用「分弹」，不要再跑宏。'+manual);
export const FORTRESS_RULE_COMPAT_WORLDS=new WorldFeature('ruleCompatibility','修正效果：振奋序曲、亡者之血',bothFortresses,
 '开启后：角色身上出现振奋序曲或亡者之血的效果时，TPA 自动修正其中已知的规则错误。'+manual);
export const FORTRESS_SPELL_RULE_WORLDS=new WorldFeature('spellRuleCompatibility','修正 Patreon 规则：圣疗、信天翁诅咒',[FORTRESS],
 '开启后：TPA 修正 Patreon 里圣疗和信天翁诅咒的已知规则错误，改动可在「第三方世界设置维护」查看和恢复。'+manual);
export const ROARING_APPLAUSE_WORLDS=new WorldFeature('roaringApplause','全场喝彩 Roaring Applause',bothFortresses,
 '开启后：在自己的回合从异能自发施法条目以三环公开施放标志性法术、只选一个目标时，TPA 按意志豁免施加效果并到期移除；维持时 GM 在施法卡上确认。'+manual);
export const SPIRITUAL_SCAR_WORLDS=new WorldFeature('spiritualScar','精神伤痕 Spiritual Scar',[FORTRESS],
 '开启后：受到魔族的精魂伤害前，弹窗问要不要用，TPA 扣次数和反应并加上抗力，完全挡住时让魔族过意志豁免。'+manual);
export const GLIMPSE_WORLDS=new WorldFeature('glimpse','救赎瞥视 Glimpse of Redemption',[FORTRESS,TEAM_QA],
 '开启后：灵光内的盟友受伤前，弹窗问神卫用不用反应，再由伤害来源一方选忏悔或抗拒，TPA 按所选结算伤害和力竭。'+manual);
export const BOB2_AUTOMATION_WORLDS=new WorldFeature('characterLinks','浪客、魔战士、吟游诗人等职业联动',[BOB2],
 '开启后：奢华拨挡、适时反击、快乐人生、魔战士分析、振奋序曲、反制表演、斩杀号令、预感回避、英勇、魔宠聚能和伴奏者照常从角色卡或聊天卡使用，TPA 接着结算加值、状态和次数。'+manual);
export const COMMUNAL_HEALING_WORLDS=new WorldFeature('communalHealing','共享治疗 Communal Healing',BOB2_AUTOMATION_WORLDS,
 '开启后：对单一目标应用治疗术后，治疗卡上出现「共享治疗：选第二人」按钮，点它选范围内另一名自愿的活物，TPA 为其恢复等于法术环级的 HP。'+manual);
export const SUNLIT_DAWN_WORLDS=new WorldFeature('sunlitDawn','日出之魔宠 Familiar of Sunlit Dawn',[SOG2],
 '开启后：施放或维持巫术时只锁定了魔宠 15 尺内的一个敌人，TPA 让它目眩，到主人下回合开始时移除。'+manual);
export const CONTINGENT_SHROUD_WORLDS=new WorldFeature('contingentShroud','应变影蔽 Contingent Shroud',[COTCT],
 '开启后：掷先攻时自动获得影蔽 1，到本场战斗自己的首个回合结束时移除；身上已有辉光时改为移除辉光。'+manual);

// These rewards use locations and items from Season of Ghosts.
export const SOG_PILGRIM_WORLDS=new Set([SOG,SOG2,PILGRIM_QA]);
export const hasLegacyWorldPreferences=id=>existingWorlds.has(id);

function initialFeature(id,gate){
 return !!id&&(existingWorlds.has(id)?Set.prototype.has.call(gate,id):true);
}

const featureKey=gate=>'enable'+gate.key[0].toUpperCase()+gate.key.slice(1);

export function worldFeatureEnabled(game,gate){
 const id=game?.world?.id;
 if(!id||game.system?.id&&game.system.id!=='pf2e')return false;
 if(gate===SOG_PILGRIM_WORLDS)return gate.has(id);
 const key=featureKey(gate);
 if(game===clientGame&&game.ready&&enabledOnClient.has(key))return enabledOnClient.get(key);
 if(game===clientGame||game.settings?.settings?.has(`${MODULE_ID}.${key}`)){
  const configured=game.settings.get(MODULE_ID,key);
  if(typeof configured==='boolean'){
   if(game===clientGame&&game.ready)enabledOnClient.set(key,configured);
   return configured;
  }
 }
 return initialFeature(id,gate);
}

export function registerWorldFeatureSettings(game,Hooks=globalThis.Hooks){
 enabledOnClient.clear();
 for(const gate of features){
  const key=featureKey(gate);
  const initial=gate===COMMUNAL_HEALING_WORLDS?game.settings.get(MODULE_ID,featureKey(BOB2_AUTOMATION_WORLDS)):initialFeature(game.world?.id,gate);
  game.settings.register(MODULE_ID,key,{
   // Shown in the 本团自动化 menu, not in the flat settings list.
   name:gate.name,hint:gate.hint,
   scope:'world',config:false,type:Boolean,default:initial,requiresReload:true,
   onChange:()=>enabledOnClient.delete(key),
  });
 }
 clientGame=game;
 // Foundry can read world settings at init, but only persists them after ready.
 Hooks?.once('ready',async()=>{
  if(!isActiveGM(game)||!game.user.hasPermission?.('SETTINGS_MODIFY'))return;
  const key=featureKey(COMMUNAL_HEALING_WORLDS),setting=game.settings.get(MODULE_ID,key,{document:true});
  if(setting._id)return;
  try{await game.settings.set(MODULE_ID,key,setting.value);}
  catch(error){Hooks.onError(MODULE_ID,error,{msg:'未能保存共享治疗的世界设置，下次载入时会重试',log:'error',notify:'error'});}
 });
}
