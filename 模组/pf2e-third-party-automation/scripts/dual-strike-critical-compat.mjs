import {MODULE_ID} from './rules.mjs';
import {isActiveGM} from './native-context.mjs';
import {createConfigurationMaintenance} from './config-maintenance.mjs';
import {UserFacingError} from './errors.mjs';
import {reportError} from './usage-events.mjs';

export const DUAL_STRIKE_CRITICAL_MARKER=`${MODULE_ID}:dual-strike-critical-specialization`;
// Trigger Trove 2.5.0 rebuilt "Critical Specialization" as NzgcT7S1lbrIAVRb (2.4.1:
// 6JdDvJY9YKdxoi2o). Its predicate node, not the graph id, identifies a saved copy.
const ENGINE='trigger-engine',SETTING='pf2e-trigger-triggers',GRAPHS=['NzgcT7S1lbrIAVRb','6JdDvJY9YKdxoi2o'];
const worldCompat=new WeakMap();
const COMPAT_SETTING='dualStrikeSwordCompatibility';
const basePredicate=['check:outcome:critical-success','critical-specialization'];
const excludedPredicate=[...basePredicate,{not:DUAL_STRIKE_CRITICAL_MARKER}];
const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
function patreonSword(game){
 if(game.system?.id!=='pf2e'||game.modules.get('patreon-v3')?.active!==true)return false;
 const groups=game.settings.get('patreon-v3','rulesV3');
 return Object.values(groups??{}).some(group=>group?.isActive===true&&group.handlerRules?.some(rule=>rule.triggerType==='damage-roll'&&rule.value==='criticalSpecializationSword'));
}
const troveActive=game=>game.modules.get(ENGINE)?.active===true&&game.modules.get('pf2e-trigger-trove')?.active===true;
// trigger-engine runs a module graph listed in `enabled` and a world copy not listed in `disabled`.
const graphEnabled=(setting,id)=>!setting?.disabled?.includes(id)&&(setting?.enabled?.includes(id)||setting?.sources?.some(graph=>graph.id===id));
function parsePredicate(node){try{return JSON.parse(node.inputs?.predicate?.value);}catch{return null;}}
function predicateNode(graph){
 return graph?.nodes?.find(node=>{
  if(node?.type!=='match-predicate')return false;
  const predicate=parsePredicate(node);
  return Array.isArray(predicate)&&predicate.includes('critical-specialization');
 })??null;
}
function readPredicate(graph){const node=predicateNode(graph);return node?parsePredicate(node):null;}
const excluded=graph=>equal(readPredicate(graph),excludedPredicate);

/** The origin on a merged damage card cannot identify two weapons. Let the
 * existing Patreon sword handler consume the separately attributed crit keys,
 * but only while Trove runs a Critical Specialization graph and every one it
 * runs carries the TPA exclusion. */
export function dualStrikeSwordAutomationReady(game){
 if(!patreonSword(game)||game.settings.get(MODULE_ID,COMPAT_SETTING)==='off')return false;
 if(!troveActive(game))return true;
 const setting=game.settings.get(ENGINE,SETTING);
 // trigger-engine runs each world copy not listed in `disabled`, in place of the
 // module graph with the same id, and each module graph listed in `enabled`.
 const world=(setting?.sources??[]).filter(graph=>!setting.disabled?.includes(graph.id));
 // The setting does not hold module graph nodes, so those are known only by id.
 if(GRAPHS.some(id=>setting?.enabled?.includes(id)&&!world.some(graph=>graph.id===id)))return false;
 const critical=world.filter(graph=>predicateNode(graph));
 return critical.length>0&&critical.every(excluded);
}

/** Pure: returns the trigger-engine.pf2e-trigger-triggers value with a world copy
 * of `graph` that excludes TPA-marked Double Slice crits. `graph` is the Critical
 * Specialization entry of the installed modules/pf2e-trigger-trove/triggers/base-triggers.json,
 * and its id is the current one. A TPA copy under the other known id is dropped and
 * that id in `enabled` is replaced in place. A copy TPA did not make throws. */
export function buildDualStrikeCriticalCompatibility(setting,{graph}){
 if(!GRAPHS.includes(graph?.id))throw new UserFacingError('Trigger Trove 的重击专精图不是已知版本，未修改设置。');
 const current=graph.id,stale=GRAPHS.find(id=>id!==current),result=structuredClone(setting),sources=result.sources??[];
 if(sources.some(source=>source.id===stale&&!excluded(source)))throw new UserFacingError('旧版重击专精图的世界副本不是 TPA 建的，未覆盖自定义配置。');
 const source=structuredClone(sources.find(source=>source.id===current)??graph);
 if(!excluded(source)){
  if(!equal(readPredicate(source),basePredicate))throw new UserFacingError('双斩剑专精的 Trigger Trove predicate 已改变，未覆盖自定义配置。');
  predicateNode(source).inputs.predicate.value=JSON.stringify(excludedPredicate);
 }
 // The copy takes the slot of the first Critical Specialization copy already saved.
 let placed=false;
 result.sources=sources.flatMap(entry=>![current,stale].includes(entry.id)?[entry]:placed?[]:(placed=true,[source]));
 if(!placed)result.sources.push(source);
 if(Array.isArray(result.enabled)&&result.enabled.includes(stale))result.enabled=result.enabled.includes(current)?result.enabled.filter(id=>id!==stale):result.enabled.map(id=>id===stale?current:id);
 return result;
}

function writes(game){
 const history=game.settings.get(MODULE_ID,'configurationBackups');
 return Array.isArray(history)?history.filter(entry=>entry.setting===`${ENGINE}.${SETTING}`&&(entry.state===undefined||entry.state==='applied')&&!entry.restorations?.[SETTING]).flatMap(entry=>entry.changes??[])
  .filter(change=>change.after?.sources?.some(source=>GRAPHS.includes(source.id)&&excluded(source))):[];
}

function restoreSwordGraph(setting,graph,changes){
 const result=structuredClone(setting);
 result.sources=(result.sources??[]).flatMap(source=>{
  if(!GRAPHS.includes(source.id)||!excluded(source))return [source];
  const change=changes.find(change=>change.after.sources.some(s=>s.id===source.id&&excluded(s)));
  const before=change?.before?.sources?.find(s=>s.id===source.id);
  const original=before&&!excluded(before)?before:graph?.id===source.id?graph:null;
  if(original&&!equal(readPredicate(original),basePredicate))return [source];
  predicateNode(source).inputs.predicate.value=original?predicateNode(original).inputs.predicate.value:JSON.stringify(basePredicate);
  // Drop an untouched module copy only when the underlying module graph runs.
  // Retain any other changes the GM made to the world copy after installation.
  if(change&&!before&&graph?.id===source.id&&result.enabled?.includes(source.id)&&equal(source,graph))return [];
  return [source];
 });
 return result;
}

export function registerDualStrikeCriticalSettings(game){
 game.settings.register(MODULE_ID,COMPAT_SETTING,{name:'双重切割 Double Slice',scope:'world',config:false,type:String,default:'existing',
  hint:'开启后：双重切割用剑打出重击时，剑的重击专精交给 Patreon 按命中的那把剑结算一次，Trigger Trove 不再重复处理。关闭：TPA 撤回对 Trigger Trove 的改动，剑的重击专精请手动处理。',
  choices:{existing:'沿用此世界已有的兼容',on:'启用剑组兼容',off:'关闭并退出兼容'},
  onChange:()=>(worldCompat.get(game)??createDualStrikeCriticalCompatibility({game})).initialize().catch(error=>reportError(error)),
 });
}

/** The 本团自动化 checkbox. `existing` reads as on when Trove is not running, or
 * when the world's Trove copy already carries the TPA exclusion. */
export function dualStrikeSwordCompatibilityOn(game){
 const mode=game.settings.get(MODULE_ID,COMPAT_SETTING);
 if(mode!=='existing')return mode==='on';
 return !troveActive(game)||!!game.settings.get(ENGINE,SETTING)?.sources?.some(source=>GRAPHS.includes(source.id)&&excluded(source));
}

export function createDualStrikeCriticalCompatibility({game,loadGraphs=async()=>{
 const response=await fetch('modules/pf2e-trigger-trove/triggers/base-triggers.json');
 if(!response.ok)throw new UserFacingError('无法读取 Trigger Trove 的剑专精图。');
 return response.json();
}}){
 if(worldCompat.has(game))return worldCompat.get(game);
 let graph;
 const mode=()=>game.settings.get(MODULE_ID,COMPAT_SETTING);
 const allowed=setting=>mode()==='on'||setting?.sources?.some(source=>GRAPHS.includes(source.id)&&excluded(source));
 const marked=setting=>setting?.sources?.some(source=>GRAPHS.includes(source.id)&&excluded(source));
 const eligible=setting=>mode()==='off'?marked(setting):!!graph&&troveActive(game)&&patreonSword(game)&&allowed(setting)&&GRAPHS.some(id=>graphEnabled(setting,id));
 const maintain=createConfigurationMaintenance({game,settings:[{module:ENGINE,key:SETTING,when:()=>eligible(game.settings.get(ENGINE,SETTING)),
  transform:setting=>mode()==='off'?restoreSwordGraph(setting,graph,writes(game)):allowed(setting)&&patreonSword(game)?buildDualStrikeCriticalCompatibility(setting,{graph}):setting,
  reason:'双重切割的剑组重击专精按原命中的武器交给 Patreon。世界设置控制 Trigger Trove 对这些卡的排除条件。',
 }]});
 const compat={async initialize(){
  if(!isActiveGM(game)||!game.modules.get(ENGINE)?.active)return;
  const setting=game.settings.get(ENGINE,SETTING);
  if(mode()==='off'){
   if(!marked(setting))return;
  }else if(!troveActive(game)||!patreonSword(game)||!allowed(setting)||!GRAPHS.some(id=>graphEnabled(setting,id)))return;
  if(!graph&&troveActive(game)){const graphs=await loadGraphs();graph=GRAPHS.map(id=>graphs.find(source=>source.id===id)).find(Boolean);}
  if(mode()==='off')await maintain.applyExit(`${ENGINE}.${SETTING}#${SETTING}`,{confirmed:()=>mode()==='off'});
  else if(!graph)throw new UserFacingError('Trigger Trove 缺少可识别的重击专精图。');
  else await maintain();
 }};
 worldCompat.set(game,compat);return compat;
}
