import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createConfigurationMaintenance} from '../scripts/config-maintenance.mjs';
import {buildKnowledgePatreonRepairs} from '../scripts/knowledge-automation.mjs';
import {buildPartyPatreonRepairs} from '../scripts/party-automation.mjs';
import {buildBob2SwashbucklerPatreonRepairs} from '../scripts/bob2-swashbuckler.mjs';
import {buildBob2RuleLinkRepairs} from '../scripts/bob2-rule-links.mjs';
import {Predicate} from './knowledge-pf2e-861-fixture.mjs';
import {MODULE_ID} from '../scripts/rules.mjs';
import {loadPatreonBuild} from './patreon-builds.mjs';

// Run the selected Patreon build against the 3.2.31 rules it replaces (version 211).
const work='C:/Users/Taka/Desktop/fvtt/work';
const patreonRoot=process.env.PATREON_3232_ROOT??`${work}/main-compat-20261123/live/modules/patreon-v3`;
const previousRules=process.env.PATREON_211_RULES??`${work}/main-compat-20261108/live/modules/patreon-v3/rules/config.json`;
const build=loadPatreonBuild(patreonRoot),patreonSource=build.source,stockConfig=build.config;
const config211=JSON.parse(readFileSync(previousRules,'utf8'));
assert.equal(config211.version,211);
const main=readFileSync(new URL('../scripts/main.mjs',import.meta.url),'utf8');
const mainLine=(match,label)=>{const line=main.split(/\r?\n/).find(match);assert.ok(line,label);return line;};

/** Patreon's own syncRulesFn. Its rules getter also rebuilds rule-group class instances;
 * a deep clone keeps the same saved data for this merge. */
function patreonSync(game,{onRebuild=()=>{}}={}){
 const start=patreonSource.indexOf(`async function ${build.sync}(){`),end=patreonSource.indexOf(`r(${build.sync},"syncRulesFn")`);
 assert.ok(start>=0&&end>start,'Patreon syncRulesFn');
 const fetch=async url=>{assert.equal(url,'modules/patreon-v3/rules/config.json');return {ok:true,json:async()=>structuredClone(stockConfig)}};
 const errors=[],ui={notifications:{info:()=>{}}},log={log:()=>{},error:(...args)=>errors.push(args)};
 const sync=Function('fetch',...build.scope,'ui','game','console',`${patreonSource.slice(start,end)};return ${build.sync};`)(
  fetch,()=>structuredClone(game.settings.get('patreon-v3','rulesV3')),()=>structuredClone(game.settings.get('patreon-v3','ruleVersion3')),
  'patreon-v3','rulesV3','ruleVersion3',onRebuild,ui,game,log);
 return {run:sync,errors};
}

function fixture({world='bob-2',patreon=true}={}){
 const handlers=new Map(),writes=[],data=new Map([[`${MODULE_ID}.configurationBackups`,[]],['patreon-v3.rulesV3',Object.fromEntries(config211.groups.map(group=>[group.uuid,structuredClone(group)]))],['patreon-v3.ruleVersion3',211]]);
 const Hooks={on:(name,fn)=>{handlers.set(name,[...handlers.get(name)??[],fn]);}};
 const emit=(name,document)=>{for(const fn of handlers.get(name)??[])fn(document);};
 // Foundry calls create/updateSetting before the awaited set() resolves.
 const game={world:{id:world},system:{id:'pf2e'},user:{id:'gm'},users:{activeGM:{id:'gm'}},modules:new Map([['patreon-v3',{active:patreon}]]),
  settings:{get:(module,key)=>data.get(`${module}.${key}`),set:async(module,key,value)=>{const id=`${module}.${key}`,existed=data.has(id);data.set(id,structuredClone(value));writes.push(id);emit(existed?'updateSetting':'createSetting',{key:id,value});return value;}}};
 const warnings=[],errors=[],runs=[];
 const callback=main.match(/^const onRulesChanged=[\s\S]*?\n};/m)?.[0];
 assert.ok(callback,'Patreon settings reload notification');
 const onRulesChanged=Function('game','ui',`${callback}\nreturn onRulesChanged;`)(game,{notifications:{warn:message=>warnings.push(message)}});
 const reconcile=createConfigurationMaintenance({game,onRulesChanged,repairs:[buildPartyPatreonRepairs,buildKnowledgePatreonRepairs,(rules,{manual})=>buildBob2SwashbucklerPatreonRepairs(rules,{game,includeParry:manual})]});
 const install=Function('Hooks','report',`let configuration;${mainLine(line=>line.includes("'patreon-v3.ruleVersion3'"),'Patreon rule-sync hook')}\nreturn value=>{configuration=value};`);
 install(Hooks,error=>errors.push(error))(()=>{const run=reconcile();runs.push(run);return run;});
 const settle=async()=>{let seen;do{seen=runs.length;await Promise.allSettled(runs);}while(seen!==runs.length);};
 return {game,data,writes,warnings,errors,runs,emit,reconcile,settle,onRulesChanged};
}
const knowledgeExclusion={not:{and:['origin:item:sourceId:Compendium.pf2e.actionspf2e.Item.m0f2B7G9eaaTmhFL','feat:known-weaknesses']}};
const devise=rules=>rules.PyqEyRJewo3W4z0w.handlerRules[0].predicate.some(p=>JSON.stringify(p)===JSON.stringify(knowledgeExclusion));
const flyingBlade=(rules,index)=>JSON.stringify(rules.wmvqDMawtx5dcYHd.handlerRules[index].predicate).includes('feat:flying-blade');
const count=(list,value)=>list.filter(entry=>entry===value).length;

test('the GM can adopt an old fixed Parry mapping from the panel while automatic maintenance leaves it alone',async()=>{
 const f=fixture(),group='WJjRqP7GYCWlSnXw',stock=stockConfig.groups.find(entry=>entry.uuid===group);
 f.data.get('patreon-v3.rulesV3')[group]=structuredClone(stock);
 const original=structuredClone(stock.baseRules);
 assert.equal(original.length,1);
 await f.reconcile();
 await f.settle();
 assert.deepEqual(f.data.get('patreon-v3.rulesV3')[group].baseRules,original);
 const preview=f.reconcile.inspect().pending,row=preview.find(change=>change.path===group+'.baseRules');
 assert.ok(row);
 await f.reconcile.apply(row.rule,{expected:preview});
 await f.settle();
 assert.deepEqual(f.data.get('patreon-v3.rulesV3')[group].baseRules,[]);
 assert.equal(f.reconcile.inspect().pending.some(change=>change.path===row.path),false);
});

test(`Patreon ${build.ruleVersion} sync overwrites the repaired force groups; its setting writes run the repairs again`,async()=>{
 const f=fixture();
 await f.reconcile();await f.settle();
 const repaired=f.data.get('patreon-v3.rulesV3');
 assert.ok(devise(repaired));assert.ok(flyingBlade(repaired,0));
 const backups=f.data.get(`${MODULE_ID}.configurationBackups`).length,snapshots=[];
 f.writes.length=0;f.warnings.length=0;f.runs.length=0;
 const sync=patreonSync(f.game,{onRebuild:()=>snapshots.push(structuredClone(f.data.get('patreon-v3.rulesV3')))});
 await sync.run();await f.settle();
 assert.deepEqual(sync.errors,[]);assert.deepEqual(f.errors,[]);
 assert.equal(snapshots.length,1,'Patreon rebuilds its rule cache once, at the end of the sync');
 const rules=f.data.get('patreon-v3.rulesV3');
 assert.equal(f.data.get('patreon-v3.ruleVersion3'),build.ruleVersion);
 assert.ok(rules['0FtUFVHrdyK7xwZT'],'groups added in 212 are present');
 for(const id of stockConfig.removeIds)assert.equal(rules[id],undefined);
 assert.deepEqual(rules.cb4a9xC8VCzVtZ9Y,stockConfig.groups.find(group=>group.uuid==='cb4a9xC8VCzVtZ9Y'));
 assert.ok(devise(rules));assert.ok(flyingBlade(rules,0));assert.ok(flyingBlade(rules,1));
 // Groups outside forceIds keep the world copy, so their earlier repairs survive untouched.
 assert.deepEqual(rules.CRPyKS9y4hzRpupT,repaired.CRPyKS9y4hzRpupT);
 assert.equal(count(f.writes,'patreon-v3.rulesV3'),2,'one Patreon sync write and one repair write');
 assert.equal(count(f.writes,'patreon-v3.ruleVersion3'),1);
 const added=f.data.get(`${MODULE_ID}.configurationBackups`).slice(backups);
 assert.equal(added.length,1);
 assert.deepEqual(added[0].changes.map(change=>change.path),['PyqEyRJewo3W4z0w.handlerRules.0.predicate','wmvqDMawtx5dcYHd.handlerRules.0.predicate','wmvqDMawtx5dcYHd.handlerRules.1.predicate']);
 assert.equal(f.warnings.length,1,'the repairing GM is told to refresh every client');
 assert.equal(f.runs.length,3,'rulesV3, ruleVersion3 and the repair write each queue one pass');
});

test('Patreon applies Uplifting Overture only outside the managed Cast route',async()=>{
 const f=fixture(),id='3PPxj3uN6s2mA3yQ';
 const sync=patreonSync(f.game);
 await sync.run();await f.settle();
 assert.deepEqual(sync.errors,[]);
 const group=f.data.get('patreon-v3.rulesV3')[id];
 if(build.ruleVersion<214){assert.equal(group,undefined);return;}
 const {rules}=buildBob2RuleLinkRepairs({[id]:group},{game:f.game});
 const section=(start,end)=>patreonSource.slice(patreonSource.indexOf(start),patreonSource.indexOf(end));
 const options=Function(section('function H(a){','r(H,"triggerType")')+section('async function ce(a,e){','r(ce,"getRollOptions")')+';return ce;')();
 const target={actor:{getSelfRollOptions:()=>[],getRollOptions:()=>[]}};
 for(const managed of [false,true]){
  const rollOptions=['origin:item:uplifting-overture'];
  if(managed)rollOptions.push(MODULE_ID+':usage:bob2:overture');
  const card={flags:{pf2e:{origin:{type:'spell',rollOptions},casting:{}}},target,content:''};
  const actual=await options(card);
  assert.equal(actual.has('mType:spell-cast'),true);
  assert.equal(Predicate.test(group.baseRules[0].predicate,actual),true);
  assert.equal(Predicate.test(rules[id].baseRules[0].predicate,actual),!managed);
 }
});

test('a Patreon sync landing while the ready pass saves its backup is repaired by the next pass',async()=>{
 const f=fixture(),set=f.game.settings.set;let hold=true,entered,release;
 const started=new Promise(resolve=>{entered=resolve}),gate=new Promise(resolve=>{release=resolve});
 f.game.settings.set=async(module,key,value)=>{if(hold&&key==='configurationBackups'){hold=false;entered();await gate;}return set(module,key,value);};
 const ready=f.reconcile();await started;
 await patreonSync(f.game).run();release();
 await assert.rejects(ready,/发生变化/);await f.settle();
 const rules=f.data.get('patreon-v3.rulesV3');
 assert.equal(f.data.get('patreon-v3.ruleVersion3'),build.ruleVersion);
 assert.ok(devise(rules));assert.ok(flyingBlade(rules,0));assert.ok(flyingBlade(rules,1));
 assert.deepEqual(f.errors,[]);
});

for(const hook of ['createSetting','updateSetting'])for(const key of ['patreon-v3.rulesV3','patreon-v3.ruleVersion3'])test(`${hook} of ${key} queues one configuration pass`,async()=>{
 const f=fixture();f.emit(hook,{key});await f.settle();assert.equal(f.runs.length>=1,true);
 assert.equal(f.runs.length,1+count(f.writes,'patreon-v3.rulesV3'),'only the pass and its own repair write');
});

for(const key of ['pf2e.activeParty','patreon-v3.fastHealingTime','pf2e-third-party-automation.configurationBackups'])test(`an update of ${key} does not run Patreon configuration`,async()=>{
 const f=fixture();f.emit('updateSetting',{key});await f.settle();assert.equal(f.runs.length,0);
});

test('every world running Patreon is told to refresh after a rules repair',()=>{
 for(const world of ['cotct','sog','avvvvvv','bob-2','ujx5r8oipw7ercdr']){const f=fixture({world});f.onRulesChanged([]);assert.equal(f.warnings.length,1,world);}
 const f=fixture({patreon:false});f.onRulesChanged([]);assert.equal(f.warnings.length,0);
});
