import {MODULE_ID} from './rules.mjs';
import {getSourceId,isActiveGM} from './native-context.mjs';
import {SerialActions} from './runtime.mjs';
import {UserFacingError} from './errors.mjs';

const clients=new WeakMap();
const histories='configurationBackups',pausedRules='configurationPausedRules';
const patreonSetting='patreon-v3.rulesV3';
const copy=structuredClone,equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const values=c=>Array.from(c?.values?.()??c??[]);
const backupId=()=>globalThis.foundry?.utils?.randomID?.()??globalThis.crypto.randomUUID();

function context(game){
 if(!clients.has(game))clients.set(game,{queue:new SerialActions(),plans:new Set()});
 return clients.get(game);
}

function settingParts(setting){
 const dot=setting.indexOf('.');
 return [setting.slice(0,dot),setting.slice(dot+1)];
}
function pathParts(setting,path){return path===settingParts(setting)[1]?[]:path.split('.')}
function ruleId(setting,path){
 // A Patreon rule group can update a predicate, its recipient and its effect
 // together. Enabling just one of those fields would create a different rule.
 return setting+'#'+(setting===patreonSetting?path.split('.')[0]:path);
}
function readPath(root,parts){
 for(const part of parts){
  if(root==null||!Object.hasOwn(root,part))return undefined;
  root=root[part];
 }
 return root;
}
function replacePath(root,parts,value){
 if(!parts.length)return copy(value);
 const parent=readPath(root,parts.slice(0,-1)),key=parts.at(-1);
 if(!parent||typeof parent!=='object'||['__proto__','prototype','constructor'].includes(key))throw new UserFacingError('备份字段的位置已改变，请手动恢复。');
 if(value===undefined)delete parent[key];
 else parent[key]=copy(value);
 return root;
}
function requireGM(game){
 if(!isActiveGM(game))throw new UserFacingError('只有当前主GM可以更改世界设置维护。');
}
const registered=(game,setting)=>!game.settings.settings||game.settings.settings.has(setting);
const active=(game,setting)=>game.modules.get(settingParts(setting)[0])?.active&&registered(game,setting);
const read=(game,key,fallback)=>game.settings.get(MODULE_ID,key)??fallback;
const historyOf=game=>read(game,histories,[]);
const pausedOf=game=>new Set(read(game,pausedRules,[]));
function affectedActors(game,rules,changes){
 const groupsBySource=new Map(),names=new Map();
 for(const change of changes){
  const group=change.path.split('.')[0];
  if(names.has(group))continue;
  names.set(group,[]);
  for(const source of rules[group]?.source??[]){
   if(!groupsBySource.has(source))groupsBySource.set(source,[]);
   groupsBySource.get(source).push(group);
  }
 }
 if(groupsBySource.size)for(const actor of values(game.actors)){
  const groups=new Set(values(actor.items).flatMap(item=>groupsBySource.get(getSourceId(item))??[]));
  for(const group of groups)names.get(group).push(actor.name);
 }
 return names;
}
function summary(change,setting,actors){
 return {...change,setting,rule:ruleId(setting,change.path),actors};
}

function restoreStatus(record,change,superseded,available,live){
 const saved=record.restorations?.[change.path];
 if(saved==='restored')return 'restored';
 if(superseded)return 'superseded';
 if(record.state!==undefined&&record.state!=='applied')return 'prepared';
 if(!available)return 'unavailable';
 if(saved==='restoring'){
  if(equal(live,change.before))return 'confirmRestore';
  return equal(live,change.after)?'retryRestore':'restoreConflict';
 }
 if(saved!==undefined)return saved;
 return equal(live,change.after)?'available':'modified';
}

export function createConfigurationMaintenance({game,repairs=[],settings=[],onRulesChanged=()=>{}}){
 const client=context(game);
 function* candidates({manual=false}={}){
  for(const entry of settings){
   const {module,key,when,transform,path=key,reason}=entry,setting=module+'.'+key;
   if(!active(game,setting)||!when(game))continue;
   const original=copy(game.settings.get(module,key));
   const proposed=transform?transform(copy(original),game):entry.value;
   const parts=pathParts(setting,path),before=readPath(original,parts),after=readPath(proposed,parts);
   if(!equal(before,after))yield {setting,original,changes:[summary({path,before,after,reason},setting,entry.actors?.(game)??[])]};
  }
  if(!repairs.length||!active(game,patreonSetting))return;
  const original=copy(game.settings.get('patreon-v3','rulesV3'));
  if(!original||typeof original!=='object'||Array.isArray(original))return;
  let rules=copy(original);
  const byPath=new Map();
  for(const repair of repairs){
   const result=repair(rules,{manual});
   rules=result.rules;
   for(const change of result.changes){
    const previous=byPath.get(change.path);
    if(previous){previous.after=change.after;previous.reason=[previous.reason,change.reason].filter(Boolean).join('。');}
    else byPath.set(change.path,{...change});
   }
  }
  if(byPath.size){
   const changes=[...byPath.values()],actors=affectedActors(game,original,changes);
   yield {setting:patreonSetting,original,changes:changes.map(c=>summary(c,patreonSetting,actors.get(c.path.split('.')[0])))};
  }
 }
 client.plans.add(candidates);

 const saveHistory=rows=>{requireGM(game);return game.settings.set(MODULE_ID,histories,rows)};
 const persist=async(setting,original,next)=>{
  requireGM(game);
  if(!active(game,setting))throw new UserFacingError('目标模组或设置已停用。');
  const [module,key]=settingParts(setting);
  if(!equal(game.settings.get(module,key),original))throw new UserFacingError('自动化配置在修复期间发生变化，请重新查看。');
  await game.settings.set(module,key,next);
 };
 const notify=(setting,changes)=>setting===patreonSetting?onRulesChanged(copy(changes)):undefined;
 async function updateBackup(index,id,patch){
  const rows=copy(historyOf(game));
  if(!rows[index]||rows[index].id!==id)throw new UserFacingError('备份已改变，请重新查看。');
  Object.assign(rows[index],patch);
  await saveHistory(rows);
 }
 async function applyPlan(plan,selected,confirmExit){
  const {setting,original}=plan,pause=pausedOf(game);
  const changes=plan.changes.filter(c=>(!selected||c.rule===selected)&&(!pause.has(c.rule)||confirmExit?.()));
  if(!changes.length)return;
  let next=copy(original);
  for(const change of changes)next=replacePath(next,pathParts(setting,change.path),change.after);
  const log=changes.map(({path,before,after,reason})=>({path,before,after,...reason===undefined?{}:{reason}}));
  const actorNames=Object.fromEntries(changes.filter(c=>c.actors.length).map(c=>[c.path,c.actors]));
  const rows=historyOf(game),index=rows.length,id=backupId();
  const row={id,state:'prepared',version:game.modules.get(MODULE_ID)?.version??null,time:new Date().toISOString(),setting,changes:log,actorNames};
  await saveHistory([...rows,row]);
  requireGM(game);
  if(confirmExit&&!confirmExit())return;
  if(!confirmExit&&(changes.some(c=>pausedOf(game).has(c.rule))||!selected&&read(game,'configurationAutoApply',true)===false))return;
  await persist(setting,original,next);
  // A backup made before a failed write must never authorize an undo.
  try{await updateBackup(index,id,{state:'applied'});}
  finally{await notify(setting,log);}
 }
 const run=(action)=>client.queue.run('world-settings',action);
 const maintain=()=>run(async()=>{
  if(!isActiveGM(game)||read(game,'configurationAutoApply',true)===false)return;
  for(const plan of candidates())await applyPlan(plan);
 });
 function historyRows(){
  const history=historyOf(game),rows=[],newer=new Map(),readSettings=new Map();
  for(let index=history.length-1;index>=0;index--){
   const record=history[index],setting=record.setting;
   if(typeof setting!=='string'||!Array.isArray(record.changes))continue;
   if(!readSettings.has(setting))readSettings.set(setting,active(game,setting)?game.settings.get(...settingParts(setting)):undefined);
   const current=readSettings.get(setting);
   for(const change of record.changes){
    const path=change.path;
    if(typeof path!=='string'||!path.length)continue;
    const parts=pathParts(setting,path),live=readPath(current,parts);
    const prior=newer.get(setting)??[];
    const superseded=prior.some(other=>parts.slice(0,Math.min(parts.length,other.length)).every((part,i)=>part===other[i]));
    const status=restoreStatus(record,change,superseded,current!==undefined,live);
    if(!prior.some(other=>equal(parts,other)))prior.push(parts);
    newer.set(setting,prior);
    rows.push({...summary(change,setting,record.actorNames?.[path]??[]),index,time:record.time,id:record.id??null,legacy:!record.state,current:live,status});
   }
  }
  return rows;
 }
 maintain.inspect=()=>{
  const pending=[],issues=[];
  for(const plans of client.plans){
   try{for(const plan of plans({manual:true}))pending.push(...plan.changes);}
   catch(error){issues.push(error.message);}
  }
  return {pending,history:historyRows(),paused:[...pausedOf(game)],automatic:read(game,'configurationAutoApply',true),issues};
 };
 const changePause=async(rule,paused)=>{
  requireGM(game);
  const current=pausedOf(game);
  if(current.has(rule)===paused)return;
  if(paused)current.add(rule);else current.delete(rule);
  await game.settings.set(MODULE_ID,pausedRules,[...current]);
 };
 maintain.setPaused=(rule,paused)=>run(()=>changePause(rule,paused));
 maintain.applyExit=(rule,{confirmed})=>run(async()=>{
  requireGM(game);
  if(!rule||!confirmed())return;
  for(const plan of candidates())if(plan.changes.some(change=>change.rule===rule))await applyPlan(plan,rule,confirmed);
 });
 maintain.apply=(rule,{expected}={})=>run(async()=>{
  requireGM(game);
  if(!rule)throw new UserFacingError('请先选择规则。');
  if(expected){
   const fields=list=>list.filter(c=>c.rule===rule).map(({setting,path,before,after})=>({setting,path,before,after}));
   if(!equal(fields(expected),fields(maintain.inspect().pending)))throw new UserFacingError('建议值已改变，请重新查看。');
  }
  let applied=false;
  for(const plans of client.plans)for(const plan of plans({manual:true})){
   if(plan.changes.some(c=>c.rule===rule)&&!pausedOf(game).has(rule)){await applyPlan(plan,rule);applied=true;}
  }
  if(!applied)throw new UserFacingError('此规则已变更或暂停，请重新查看。');
 });
 maintain.restore=(selection)=>run(async()=>{
  requireGM(game);
  const {index,time,setting,path,status='available'}=selection;
  let id=selection.id;
  const check=(expected,values)=>{
   requireGM(game);
   const row=historyRows().find(row=>row.index===index&&row.id===id&&row.time===time&&row.setting===setting&&row.path===path);
   if(!row||row.status!==expected)throw new UserFacingError('备份已改变或字段值已发生变化，请重新查看。');
   if(['before','after'].some(key=>(values.status||Object.hasOwn(values,key))&&!equal(values[key],row[key])))throw new UserFacingError('备份内容已改变，请重新查看。');
   return row;
  };
  if(!['available','confirmRestore','retryRestore'].includes(status))throw new UserFacingError('该字段已改变、已恢复或缺少成功写入记录，请重新查看。');
  const row=copy(check(status,selection));
  const markRestored=()=>{
   const backups=copy(historyOf(game));
   backups[index].restorations[path]='restored';
   return saveHistory(backups);
  };
  if(status==='confirmRestore')return markRestored();
  await changePause(row.rule,true);
  const checkPaused=expected=>{
   check(expected,row);
   if(!pausedOf(game).has(row.rule))throw new UserFacingError('规则组已恢复自动维护，请重新查看。');
  };
  checkPaused(status);
  if(status==='available'){
   const backups=copy(historyOf(game)),record=backups[index];
   record.id??=backupId();
   id=record.id;
   record.restorations={...record.restorations,[path]:'restoring'};
   await saveHistory(backups);
  }
  checkPaused('retryRestore');
  const original=game.settings.get(...settingParts(setting));
  await persist(setting,original,replacePath(copy(original),pathParts(setting,path),row.before));
  try{checkPaused('confirmRestore');await markRestored();}
  finally{await notify(setting,[{path,before:row.after,after:row.before,reason:'主 GM 选择恢复已备份字段。'}]);}
 });
 return maintain;
}
