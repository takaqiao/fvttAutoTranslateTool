import test from 'node:test';
import assert from 'node:assert/strict';
import {MODULE_ID} from '../scripts/rules.mjs';
import {registerWorldAutomationSettings} from '../scripts/world-automation-settings.mjs';
import {worldFeatureEnabled,DEFENSIVE_ADVANCE_WORLDS,GLIMPSE_WORLDS,SOG_PILGRIM_WORLDS} from '../scripts/world-gates.mjs';
import {createConfigurationMaintenance} from '../scripts/config-maintenance.mjs';

function fixture(world='new-campaign',{initial,repairs}={}){
 const data=new Map(),definitions=new Map(),menus=new Map(),writes=[];
 const game={system:{id:'pf2e'},world:{id:world},user:{id:'gm',isGM:true},users:{activeGM:{id:'gm'}},modules:new Map(),actors:new Map(),
  settings:{
   settings:definitions,register:(m,k,d)=>definitions.set(m+'.'+k,d),
   registerMenu:(m,k,d)=>menus.set(m+'.'+k,d),
   get:(m,k)=>{const id=m+'.'+k;assert.ok(definitions.has(id),'registered '+id);return data.has(id)?data.get(id):definitions.get(id).default},
   set:async(m,k,v)=>{writes.push(m+'.'+k);data.set(m+'.'+k,structuredClone(v));return v},
  },
 };
 const old=globalThis.foundry;let maintain;
 try{
  globalThis.foundry={applications:{api:{ApplicationV2:class{}}}};
  registerWorldAutomationSettings({game,getMaintenance:()=>maintain});
 }finally{globalThis.foundry=old;}
 initial??={party:{source:['Item.sourced'],a:0,b:1},unrelated:{a:4}};
 game.modules.set('patreon-v3',{active:true});game.settings.register('patreon-v3','rulesV3',{default:initial});
 const repair=rules=>{
  const changes=[];
  for(const path of ['a','b']){
   if(rules.party[path]!==10){
    const before=rules.party[path];rules.party[path]=10;
    changes.push({path:'party.'+path,before,after:10,reason:'规则修正'});
   }
  }
  return {rules,changes};
 };
 game.actors.set('pc',{name:'<测试>',items:[{sourceId:'Item.sourced'}]});
 maintain=createConfigurationMaintenance({game,repairs:repairs??[repair]});
 const set=(key,v)=>game.settings.set(MODULE_ID,key,v);
 const rules=()=>game.settings.get('patreon-v3','rulesV3');
 const edit=fn=>{const next=structuredClone(rules());fn(next);data.set('patreon-v3.rulesV3',next)};
 const panel=()=>new (menus.get(MODULE_ID+'.worldMaintenance').type)();
 return {game,maintain,set,data,definitions,menus,writes,initial,rules,edit,panel};
}

test('world preferences are listed in the automation menu, inherited from the existing campaign, and shared by both provider APIs',async()=>{
 const fortress=fixture('ujx5r8oipw7ercdr'),setting=fortress.definitions.get(MODULE_ID+'.enableDefensiveAdvance');
 assert.equal(setting.scope,'world');assert.equal(setting.config,false);assert.equal(setting.requiresReload,true);
 assert.equal(DEFENSIVE_ADVANCE_WORLDS.has(fortress.game.world.id),true);
 await fortress.set('enableDefensiveAdvance',false);
 assert.equal(worldFeatureEnabled(fortress.game,DEFENSIVE_ADVANCE_WORLDS),false);
 assert.equal(DEFENSIVE_ADVANCE_WORLDS.has(fortress.game.world.id),false);
 const cotct=fixture('cotct');
 assert.equal(worldFeatureEnabled(cotct.game,GLIMPSE_WORLDS),false);
 await cotct.set('enableGlimpse',true);assert.equal(GLIMPSE_WORLDS.has('cotct'),true);
 assert.equal(worldFeatureEnabled(fortress.game,DEFENSIVE_ADVANCE_WORLDS),false,'injected game keeps its saved selection');
 const fresh=fixture();
 assert.equal(DEFENSIVE_ADVANCE_WORLDS.has(fresh.game.world.id),true);
 assert.equal(worldFeatureEnabled(fresh.game,SOG_PILGRIM_WORLDS),false);
 assert.equal(SOG_PILGRIM_WORLDS.has('sog-2'),true);
 assert.equal(worldFeatureEnabled({...fresh.game,system:{id:'other'}},GLIMPSE_WORLDS),false);
});

test('new worlds preview every field and actor, adopt a chosen rule group, and expose the saved values in the GM settings menu',async()=>{
 const f=fixture(),app=f.panel();await f.maintain();
 assert.deepEqual(f.writes,[]);assert.equal(f.menus.get(MODULE_ID+'.worldMaintenance').restricted,true);
 const data=await app._prepareContext(),html=await app._renderHTML(data);
 assert.deepEqual(data.pending.map(c=>c.path),['party.a','party.b']);assert.deepEqual(data.pending[0].actors,['<测试>']);
 assert.ok(html.includes('规则修正（2 处改动）')&&html.includes('&lt;测试&gt;')&&html.includes('奢华拨挡')&&html.includes('猎物指定的行动卡'));
 assert.doesNotMatch(html,/<pre|<code/);assert.doesNotMatch(html.replace(/<[^>]*>/g,''),/party\.a|patreon-v3|postActionToChat/,'no setting keys or paths on the page');
 await app.perform('apply',0);
 const after=await app._prepareContext();
 assert.deepEqual(after.pending,[]);assert.deepEqual(after.history.map(c=>c.status),['available','available']);
 assert.deepEqual(after.history[0].actors,['<测试>']);
 assert.equal(f.data.get(MODULE_ID+'.configurationBackups')[0].state,'applied');
});

test('rows that differ only by which Patreon rule they change name the rule group and the rule',async()=>{
 const handler=triggerType=>({type:'handler',triggerType,target:'none',value:'deletePanache',predicate:['finisher']});
 const initial={panache:{name:'派头 Panache',source:['Item.sourced'],handlerRules:[handler('attack-roll'),handler('damage-roll')]},other:{name:'别的规则',source:[],handlerRules:[handler('attack-roll')]}};
 const repair=rules=>{
  const changes=[];
  for(const id of ['panache','other'])for(const [index,rule] of rules[id].handlerRules.entries()){
   if(rule.predicate.includes('thrown'))continue;
   const before=structuredClone(rule.predicate);rule.predicate.push('thrown');
   changes.push({path:`${id}.handlerRules.${index}.predicate`,before,after:structuredClone(rule.predicate),reason:'派头消费继续由 Patreon 处理。'});
  }
  return {rules,changes};
 };
 const summaries=html=>[...html.matchAll(/<summary>(.*?)<\/summary>/g)].map(match=>match[1]);
 const fresh=fixture('new-campaign',{initial,repairs:[repair]}),preview=await fresh.panel()._renderHTML(await fresh.panel()._prepareContext());
 assert.deepEqual(summaries(preview).slice(0,2),['「派头 Panache」 · 派头消费继续由 Patreon 处理。（2 处改动）','「别的规则」 · 派头消费继续由 Patreon 处理。（1 处改动）']);
 const f=fixture('cotct',{initial,repairs:[repair]});await f.maintain();
 const app=f.panel(),data=await app._prepareContext(),html=await app._renderHTML(data),time=data.history[0].time;
 assert.deepEqual(summaries(html).slice(0,3),[
  `${time} · 「派头 Panache」处理规则第 1 条（attack-roll） · 派头消费继续由 Patreon 处理。 · 可恢复`,
  `${time} · 「派头 Panache」处理规则第 2 条（damage-roll） · 派头消费继续由 Patreon 处理。 · 可恢复`,
  `${time} · 「别的规则」处理规则第 1 条（attack-roll） · 派头消费继续由 Patreon 处理。 · 可恢复`,
 ]);
 assert.doesNotMatch(html.replace(/<[^>]*>/g,''),/handlerRules|panache\.|patreon-v3/,'no setting keys or paths on the page');
 await app.perform('pauseHistory',1);
 assert.match(await app._renderHTML(await app._prepareContext()),/<p [^>]*data-rule="[^"]*#panache">「派头 Panache」 · 派头消费继续由 Patreon 处理。 <button/,'a paused group is named too');
});

test('a ready client reuses its feature setting until Foundry reports a world preference change',async()=>{
 const f=fixture();f.game.ready=true;
 let reads=0;const get=f.game.settings.get;
 f.game.settings.get=(module,key)=>{if(key==='enableGlimpse')reads++;return get(module,key)};
 assert.equal(GLIMPSE_WORLDS.has(f.game.world.id),true);assert.equal(GLIMPSE_WORLDS.has(f.game.world.id),true);
 assert.equal(reads,1);
 await f.set('enableGlimpse',false);f.definitions.get(MODULE_ID+'.enableGlimpse').onChange(false);
 assert.equal(GLIMPSE_WORLDS.has(f.game.world.id),false);assert.equal(reads,2);
});

test('restoring a single path preserves edited siblings, pauses its group across reload and refuses subsequent changes',async()=>{
 const f=fixture('cotct');await f.maintain();
 const [first,second]=f.maintain.inspect().history;
 f.edit(r=>{r.party.b=23;r.unrelated.a=8;});
 await assert.rejects(f.maintain.restore(second),/改变/);
 await f.maintain.restore(first);assert.deepEqual(f.rules(),{party:{source:['Item.sourced'],a:0,b:23},unrelated:{a:8}});
 await f.maintain();assert.equal(f.rules().party.a,0);
 const reload=createConfigurationMaintenance({game:f.game});
 assert.ok(reload.inspect().paused.includes('patreon-v3.rulesV3#party'));
 f.edit(r=>{r.party.a=10});await assert.rejects(reload.restore(first),/改变/);
});

test('manual adoption checks the displayed proposal before saving',async()=>{
 const f=fixture(),before=f.maintain.inspect().pending;
 f.edit(r=>{r.party.a=4});
 await assert.rejects(f.maintain.apply(before[0].rule,{expected:before}),/建议值已改变/);
 assert.deepEqual(f.writes,[]);
});

test('a prepared backup cannot restore a matching value subsequently set by the GM',async()=>{
 const f=fixture('cotct'),set=f.game.settings.set;
 f.game.settings.set=async(m,k,v)=>{if(m==='patreon-v3')throw Error('断线');return set(m,k,v)};
 await assert.rejects(f.maintain(),/断线/);
 f.edit(r=>{r.party.a=10});
 const saved=f.maintain.inspect().history[0];assert.equal(saved.status,'prepared');
 await assert.rejects(f.maintain.restore(saved),/写入记录/);
});

test('GM handoff and a concurrent edit while saving a restoration preserve the foreign setting',async()=>{
 for(const handoff of [true,false]){
  const f=fixture('cotct');await f.maintain();
  const original=f.game.settings.set,source=f.maintain.inspect().history[0];
  f.game.settings.set=async(m,k,v)=>{
   const result=await original(m,k,v);
   if(k==='configurationBackups'){
    if(handoff)f.game.users.activeGM.id='other';
    else f.edit(r=>{r.party.a=77;});
   }
   return result;
  };
  await assert.rejects(f.maintain.restore(source),handoff?/主GM/:/发生变化/);
  assert.equal(f.rules().party.a,handoff?10:77);
 }
});

test('old Ranged Combat and Reaction Checker settings are read-only until a GM selects a matching backup',async()=>{
 const f=fixture(),saved=[];
 for(const [module,key,before,after] of [['pf2e-ranged-combat','postActionToChat',0,2],['pf2e-reaction','builtinReactionsEnabled',['shield-block','disarming-block'],['shield-block']]]){
  f.game.modules.set(module,{active:true});f.game.settings.register(module,key,{default:after});
  saved.push({version:'0.3.0',time:'2026-01-01',setting:module+'.'+key,changes:[{path:key,before,after}]});
 }
 f.data.set(MODULE_ID+'.configurationBackups',saved);await f.maintain();assert.deepEqual(f.writes,[]);
 await f.game.settings.set('pf2e-reaction','builtinReactionsEnabled',['disarming-block']);
 const history=f.maintain.inspect().history;
 assert.equal(history[0].status,'modified');await assert.rejects(f.maintain.restore(history[0]),/已改变/);
 assert.equal(history[1].status,'available');await f.maintain.restore(history[1]);
 assert.equal(f.game.settings.get('pf2e-ranged-combat','postActionToChat'),0);
 assert.deepEqual(f.game.settings.get('pf2e-reaction','builtinReactionsEnabled'),['disarming-block']);
});

test('an unrelated edit during the restore write-ahead record survives alongside the restored field',async()=>{
 const f=fixture('cotct');await f.maintain();
 const set=f.game.settings.set,first=f.maintain.inspect().history[0];
 f.game.settings.set=async(m,k,v)=>{
  const result=await set(m,k,v);
  if(k==='configurationBackups'&&v[0].restorations?.['party.a']==='restoring')f.edit(r=>{r.unrelated.a=15;});
  return result;
 };
 await f.maintain.restore(first);
 assert.equal(f.rules().party.a,0);assert.equal(f.rules().unrelated.a,15);
});

test('local mode explains the paused repairs in the registered menu and still restores existing backups',async()=>{
 const f=fixture('cotct');await f.maintain();
 f.game.modules.set(MODULE_ID,{api:{capabilities:{mode:'local'}}});
 const panel=f.panel(),data=await panel._prepareContext(),html=await panel._renderHTML(data);
 assert.ok(html.includes('本地模式暂停新的跨模组修复，可查看和恢复旧备份'));
 assert.equal(html.includes('自动维护已启用'),false);assert.equal(html.includes('data-op="apply"'),false);
 assert.ok(html.includes('data-op="restore"'));await panel.perform('restore',0);
 assert.equal(f.rules().party.a,0);assert.equal(f.rules().party.b,10);
});

test('restoration removes only a newly added path and calls the Patreon refresh callback',async()=>{
 const f=fixture();
 const notices=[],other=createConfigurationMaintenance({game:f.game,onRulesChanged:changes=>notices.push(changes),repairs:[rules=>{
  if(rules.unrelated.added)return {rules,changes:[]};
  rules.unrelated.added='only TPA';return {rules,changes:[{path:'unrelated.added',after:'only TPA'}]};
 }]});
 await other.apply('patreon-v3.rulesV3#unrelated');assert.equal(f.rules().unrelated.added,'only TPA');
 await other.restore(other.inspect().history[0]);assert.deepEqual(f.rules().unrelated,{a:4});assert.equal(notices.length,2);
});

async function openHistory(f){
 const panel=f.panel(),data=await panel._prepareContext();
 return {panel,data,html:await panel._renderHTML(data)};
}

async function interruptRestore(f,landed){
 const {panel}=await openHistory(f),set=f.game.settings.set;
 f.game.settings.set=async(module,key,value)=>{
  if(module!=='patreon-v3')return set(module,key,value);
  if(landed)await set(module,key,value);
  throw Error('恢复写入断线');
 };
 try{await assert.rejects(panel.perform('restore',0),/断线/)}finally{f.game.settings.set=set}
}

for(const landed of [false,true])test(`the GM menu reconciles an interrupted field restore (foreign write landed: ${landed})`,async()=>{
 const f=fixture('cotct');await f.maintain();await interruptRestore(f,landed);
 f.edit(rules=>{rules.unrelated.a=82});
 const {panel,data,html}=await openHistory(f);
 assert.equal(data.history[0].status,landed?'confirmRestore':'retryRestore');
 assert.match(html,landed?/确认已恢复/:/再恢复一次/);
 assert.equal(data.history[1].status,'available');assert.deepEqual(data.paused,[data.history[0].rule]);
 const other=f.panel();f.game.users.activeGM.id='other-gm';
 assert.match(await other._renderHTML(await other._prepareContext()),/data-op="restore" data-row="0" disabled/);
 await assert.rejects(other.perform('restore',0),/主GM/);f.game.users.activeGM.id='gm';
 const count=f.writes.length;
 const attempts=await Promise.allSettled([panel.perform('restore',0),panel.perform('restore',0)]);
 assert.deepEqual(attempts.map(r=>r.status),['fulfilled','rejected']);
 assert.deepEqual(f.writes.slice(count),[...landed?[]:['patreon-v3.rulesV3'],MODULE_ID+'.configurationBackups']);
 await f.maintain();
 const after=(await openHistory(f)).data;
 assert.deepEqual(after.history.map(row=>row.status),['restored','available']);
 assert.deepEqual(after.paused,data.paused);assert.deepEqual(f.rules(),{party:{source:['Item.sourced'],a:0,b:10},unrelated:{a:82}});
});

test('confirming a landed restore preserves the maintenance eligibility the GM resumed',async()=>{
 const f=fixture('cotct');await f.maintain();await interruptRestore(f,true);
 const {panel,data}=await openHistory(f);
 assert.equal(data.history[0].status,'confirmRestore');
 await panel.perform('resume',0);assert.deepEqual(f.maintain.inspect().paused,[]);
 const count=f.writes.length;
 await panel.perform('restore',0);
 assert.deepEqual(f.writes.slice(count),[MODULE_ID+'.configurationBackups']);
 const after=(await openHistory(f)).data;
 assert.deepEqual(after.paused,[]);assert.deepEqual(after.history.map(row=>row.status),['restored','available']);
 assert.equal(f.rules().party.a,0);assert.equal(f.rules().party.b,10);
});

for(const scenario of ['third value','newer parent','changed original','replaced backup','changed after confirmation preview'])test(`stale restore review preserves the current field and siblings: ${scenario}`,async()=>{
 const f=fixture('cotct');await f.maintain();await interruptRestore(f,scenario==='changed after confirmation preview');
 const stale=(await openHistory(f)).panel,backup=f.data.get(MODULE_ID+'.configurationBackups')[0];
 if(scenario==='third value')f.edit(rules=>{rules.party.a=73});
 if(scenario==='newer parent')f.data.get(MODULE_ID+'.configurationBackups').push({...backup,id:'later',restorations:{},changes:[{path:'party',before:{a:8},after:{a:2}}]});
 if(scenario==='changed original')backup.changes[0].before=23;
 if(scenario==='replaced backup')backup.id='replacement';
 if(scenario==='changed after confirmation preview')f.edit(rules=>{rules.party.a=10});
 const count=f.writes.length;
 await assert.rejects(stale.perform('restore',0),/变化|改变/);
 const {data,html,panel}=await openHistory(f),index=data.history.findIndex(row=>row.path==='party.a');
 if(scenario==='third value'||scenario==='newer parent'){
  assert.equal(data.history[index].status,scenario==='third value'?'restoreConflict':'superseded');
  assert.match(html,scenario==='third value'?/恢复途中这项设置又被改过/:/请从较新的那条恢复/);
  await assert.rejects(panel.perform('restore',index),/改变/);
 }
 assert.ok(data.paused.includes('patreon-v3.rulesV3#party'));assert.equal(f.writes.length,count);
 assert.equal(f.rules().party.a,scenario==='third value'?73:10);assert.equal(f.rules().party.b,10);
});

test('a late restore acknowledgement reads the latest backup before recording a single field',async()=>{
 for(const newerBackup of [true,false]){
  const f=fixture('cotct');await f.maintain();
  const {panel}=await openHistory(f),set=f.game.settings.set;
  let entered,release;const landed=new Promise(resolve=>{entered=resolve}),ack=new Promise(resolve=>{release=resolve});
  f.game.settings.set=async(module,key,value)=>{
   const result=await set(module,key,value);
   if(module==='patreon-v3'){entered();await ack}
   return result;
  };
  const restoring=panel.perform('restore',0);await landed;
  const preview=await openHistory(f);
  assert.equal(preview.data.history[0].status,'confirmRestore');
  const duplicate=preview.panel.perform('restore',0);
  const records=f.data.get(MODULE_ID+'.configurationBackups');
  records[0].restorations['party.b']='restoring';
  if(newerBackup)records.push({...records[0],id:'later',restorations:{},changes:[{path:'party.a',before:0,after:5}]});
  release();
  const results=await Promise.allSettled([restoring,duplicate]);
  assert.equal(results[0].status,newerBackup?'rejected':'fulfilled');assert.equal(results[1].status,'rejected');
  const saved=f.data.get(MODULE_ID+'.configurationBackups');
  assert.equal(saved[0].restorations['party.a'],newerBackup?'restoring':'restored');
  assert.equal(saved[0].restorations['party.b'],'restoring');assert.equal(saved.length,newerBackup?2:1);
  assert.equal(f.rules().party.a,0);assert.equal(f.rules().party.b,10);
 }
});
