import test from 'node:test';
import assert from 'node:assert/strict';
import {createEldamonElectricityProvider} from '../scripts/eldamon-electricity-provider.mjs';
import * as electricity from '../scripts/eldamon-electricity.mjs';
import {fixture} from './eldamon-electricity-fixture.mjs';

const ID='pf2e-third-party-automation',S=electricity.ELECTRICITY_SOURCES;
function instrument(actor){
 const stats={scans:0,visits:0},values=actor.items.values.bind(actor.items);
 actor.items.values=function*(){stats.scans++;for(const item of values()){stats.visits++;yield item}};
 return {stats,reset(){stats.scans=stats.visits=0}};
}
function install(f){
 const callbacks=new Map(),errors=[];
 const Hooks={on(name,fn){callbacks.set(name,[...callbacks.get(name)??[],fn])}};
 const provider=createEldamonElectricityProvider({game:f.game,fromUuid:async uuid=>f.docs.get(uuid),onError:error=>errors.push(error)});
 provider.register({Hooks});
 return {provider,errors,async fire(name,...args){for(const fn of callbacks.get(name)??[])await fn(...args)}};
}

for(const role of ['gm','owner'])for(const event of ['updateActor','createItem','updateItem','deleteItem'])test(`${event} inspects an ordinary inventory once on ${role}`,async()=>{
 const f=fixture();f.game.user=f[role];
 for(let n=0;n<100;n++)f.item(f.target,`ordinary-${n}`,'ordinary',{type:'weapon'});
 const meter=instrument(f.target),runtime=install(f);meter.reset();
 await runtime.fire(event,event==='updateActor'?f.target:{actor:f.target},event==='updateActor'?{'system.attributes.hp.value':15}:{'system.quantity':2},{},f.game.user.id);
 assert.deepEqual(meter.stats,{scans:1,visits:100});
 assert.deepEqual(f.target.flags,{});assert.deepEqual(runtime.errors,[]);
});

test('ordinary turn checks and pure token movement do not revisit inactive inventories',async()=>{
 const f=fixture(),meter=instrument(f.target),runtime=install(f);await runtime.fire('pf2e.endTurn',f.combat.turns[0],f.combat);meter.reset();
 await runtime.fire('updateToken',f.tokens[1],{x:100,y:200});
 await runtime.fire('pf2e.endTurn',f.combat.turns[0],f.combat);
 assert.deepEqual(meter.stats,{scans:0,visits:0});assert.deepEqual(f.target.flags,{});assert.deepEqual(runtime.errors,[]);
});

for(const [world,role,scans] of [[null,'gm',0],['ujx5r8oipw7ercdr','owner',0],['ujx5r8oipw7ercdr','gm',1]])test(`registration ${scans?'builds':'defers'} the electricity index for the ${role} ${world?'where basic settlement is on':'elsewhere'}`,()=>{
 const f=fixture();if(world)f.game.world={id:world};f.game.user=f[role];const meter=instrument(f.target);
 install(f);assert.equal(meter.stats.scans,scans);
});
test('the first GM turn change builds the electricity index once',async()=>{
 const f=fixture(),meter=instrument(f.target),runtime=install(f);assert.equal(meter.stats.scans,0);
 for(let turn=0;turn<2;turn++)await runtime.fire('pf2e.endTurn',f.combat.turns[0],f.combat);
 assert.equal(meter.stats.scans,1);assert.deepEqual(runtime.errors,[]);
});

test('membership uses pending work, charge presence and only timed shock effects',()=>{
 const cases=[
  {name:'ordinary',flags:{},items:[],want:false},
  {name:'pending shock',flags:{[ID]:{electricity:{pendingShocks:{p:{}}}}},items:[],want:true},
  {name:'started operation',flags:{[ID]:{electricity:{operations:{p:{status:'started'}}}}},items:[],want:true},
  {name:'completed operation',flags:{[ID]:{electricity:{operations:{p:{status:'done'}}}}},items:[],want:false},
  {name:'zero charge still active',flags:{},items:[{sourceId:S.charged,system:{badge:{value:0}}}],want:true},
  {name:'legacy charged source',flags:{},items:[{_stats:{compendiumSource:S.charged.replace('.Item.','.')}}],want:true},
  {name:'untimed shock',flags:{},items:[{sourceId:S.shocked}],want:false},
  {name:'empty expiry still truthy',flags:{},items:[{sourceId:S.shocked,flags:{[ID]:{electricityShock:{expires:{}}}}}],want:true},
  {name:'false expiry',flags:{},items:[{sourceId:S.shocked,flags:{[ID]:{electricityShock:{expires:0}}}}],want:false},
  {name:'core source fallback',flags:{},items:[{flags:{core:{sourceId:S.shocked.replace('.Item.','.')},[ID]:{electricityShock:{expires:{combatId:'c'}}}}}],want:true},
  {name:'power alone is not active',flags:{},items:[{sourceId:S.surge}],want:false}
 ];
 for(const {name,flags,items,want} of cases){
  const actor={flags,items},before=structuredClone(actor);
  assert.equal(electricity.hasActiveElectricity(actor),want,name);assert.deepEqual(actor,before,name);
 }
 for(const state of [{pendingShocks:{p:{}}},{operations:{p:{status:'started'}}}]){
  assert.equal(electricity.hasActiveElectricity({flags:{[ID]:{electricity:state}},get items(){assert.fail('pending work must not read inventory')}}),true);
 }
});

test('new timed shock is cleaned once by the active GM and its deletion removes membership',async()=>{
 const f=fixture(),runtime=install(f),meter=instrument(f.target);
 const effect=f.item(f.target,'timed-shock',S.shocked.replace('.Item.','.'),{flags:{[ID]:{electricityShock:{expires:{combatId:'c',combatantId:'casterturn',round:1,phase:'end'}}}}});
 await runtime.fire('createItem',effect);
 let deletions=0;const original=f.target.deleteEmbeddedDocuments.bind(f.target);
 const update=f.target.update.bind(f.target);f.target.update=async changes=>{await update(changes);await runtime.fire('updateActor',f.target,changes)};
 f.target.deleteEmbeddedDocuments=async(type,ids)=>{deletions++;await original(type,ids);for(const id of ids)await runtime.fire('deleteItem',{id,actor:f.target})};
 f.game.user=f.owner;await runtime.fire('pf2e.endTurn',f.combat.turns[0],f.combat);assert.ok(f.target.items.has(effect.id));assert.equal(deletions,0);
 f.game.user=f.gm;await runtime.fire('pf2e.endTurn',f.combat.turns[0],f.combat);assert.equal(f.target.items.has(effect.id),false);assert.equal(deletions,1);
 meter.reset();await runtime.fire('pf2e.endTurn',f.combat.turns[0],f.combat);
 assert.equal(deletions,1);assert.deepEqual(meter.stats,{scans:0,visits:0});assert.deepEqual(runtime.errors,[]);
});

test('base actor updates refresh timed effects on synthetic dependents',async()=>{
 const f=fixture(),synthetic=f.target;synthetic.isToken=true;
 f.game.actors.delete(synthetic.id);synthetic.uuid='Scene.s.Token.target.Actor.target';
 f.game.scenes=new Map([['s',f.scene]]);f.caster.getDependentTokens=()=>[f.tokens[0],f.tokens[1]];
 const effect=f.item(synthetic,'timed-shock',S.shocked,{flags:{[ID]:{electricityShock:{}}}});
 Object.assign(f.tokens[1],{actorLink:false,actorId:f.caster.id,_source:{delta:{items:[effect]}}});const runtime=install(f);
 effect.flags[ID].electricityShock.expires={combatId:'c',combatantId:'casterturn',round:1,phase:'end'};
 await runtime.fire('updateActor',f.caster,{});await runtime.fire('pf2e.endTurn',f.combat.turns[0],f.combat);
 assert.equal(synthetic.items.has(effect.id),false);assert.deepEqual(runtime.errors,[]);
});

async function stampsDamage(provider){
 const roll={instances:[{type:'electricity',total:1}]};
 const message=await provider.interceptDamageMessage(roll,{},{},data=>data);
 return !!message.flags?.[ID]?.electricitySource;
}
test('registration seeds pending cleanup after an early damage publication',async()=>{
 const f=fixture(),callbacks=new Map(),errors=[];
 const provider=createEldamonElectricityProvider({game:f.game,fromUuid:async uuid=>f.docs.get(uuid),onError:e=>errors.push(e)});
 assert.equal(await stampsDamage(provider),false);
 const expires={combatId:'c',combatantId:'casterturn',round:1,phase:'end'};
 f.target.flags[ID]={electricity:{version:1,damage:{},operations:{},pendingShocks:{p:{expires}}}};
 provider.register({Hooks:{on(name,fn){callbacks.set(name,fn)}}});
 await callbacks.get('pf2e.endTurn')(f.combat.turns[0],f.combat);
 assert.deepEqual(electricity.electricityState(f.target).pendingShocks,{});
 assert.deepEqual(errors,[]);
});

test('cleanup and damage publication track separate memberships across actor updates',async()=>{
 const f=fixture(),runtime=install(f),meter=instrument(f.target),expires={combatId:'elsewhere'};
 const cases=[
  ['ordinary',{},[],false,false],
  ['pending shock',{pendingShocks:{p:{expires}}},[],true,false],
  ['unfinished operation',{operations:{p:{status:'started'}}},[],true,false],
  ['finished operation',{operations:{p:{status:'done'}}},[],false,false],
  ['expired charge',{},[{sourceId:S.charged,system:{expired:true}}],true,false],
  ['suppressed charge',{},[{sourceId:S.charged,isSuppressed:true}],true,false],
  ['legacy charge at zero',{},[{sourceId:S.charged.replace('.Item.','.'),system:{badge:{value:0}}}],true,true],
  ['untimed shock',{},[{sourceId:S.shocked}],false,true],
  ['expired untimed shock',{},[{sourceId:S.shocked,isExpired:true}],false,false],
  ['timed shock',{},[{sourceId:S.shocked,flags:{[ID]:{electricityShock:{expires}}}}],true,true],
  ['suppressed timed shock',{},[{flags:{core:{sourceId:S.shocked.replace('.Item.','.')},[ID]:{electricityShock:{expires}}},suppressed:true}],true,false],
  ['chain',{},[{sourceId:S.chain}],false,true],
  ['pending and chain',{pendingShocks:{p:{expires}}},[{sourceId:S.chain}],true,true],
  ['other power',{},[{sourceId:S.surge}],false,false],
 ];
 for(const [name,state,items,cleanup,source] of cases){
  f.target.flags[ID]={electricity:{version:1,damage:{},pendingShocks:{},operations:{},...state}};
  f.target.items.clear();
  for(const item of items)f.item(f.target,'effect',null,item);
  await runtime.fire('updateActor',f.target,{'flags.other.unknown':1});
  assert.equal(await stampsDamage(runtime.provider),source,name);
  meter.reset();await runtime.fire('pf2e.endTurn',f.combat.turns[0],f.combat);
  assert.equal(meter.stats.scans>0,cleanup,name);
 }
 assert.deepEqual(runtime.errors,[]);
});

test('token reassignment and scene deletion release both memberships, including source-only actors',async()=>{
 const f=fixture(),token=f.tokens[1],synthetic=f.target;
 f.game.scenes=new Map([['s',f.scene]]);f.game.actors.delete(synthetic.id);
 synthetic.uuid=token.uuid+'.Actor.old';synthetic.isToken=true;
 const chain=f.item(synthetic,'chain',S.chain);Object.assign(token,{actorLink:false,actorId:f.caster.id,_source:{delta:{items:[chain]}}});const runtime=install(f);
 assert.equal(await stampsDamage(runtime.provider),true);
 const replacement={uuid:token.uuid+'.Actor.new',isToken:true,items:new Map(),flags:{}};
 token.actor=replacement;await runtime.fire('updateToken',token,{actorId:'new'});
 assert.equal(await stampsDamage(runtime.provider),false);
 f.item(replacement,'shock',S.shocked,{flags:{[ID]:{electricityShock:{expires:{combatId:'elsewhere'}}}}});
 await runtime.fire('updateActor',replacement,{});
 assert.equal(await stampsDamage(runtime.provider),true);
 const meter=instrument(replacement);await runtime.fire('deleteScene',f.scene);
 assert.equal(await stampsDamage(runtime.provider),false);
 await runtime.fire('pf2e.endTurn',f.combat.turns[0],f.combat);assert.equal(meter.stats.scans,0);
 assert.deepEqual(runtime.errors,[]);
});

test('unknown actor updates recheck derived effect expiry without replacing the inventory',async()=>{
 const f=fixture(),effect=f.item(f.target,'shock',S.shocked),runtime=install(f);
 f.game.time={worldTime:4};
 Object.defineProperty(effect,'isExpired',{get:()=>f.game.time.worldTime>=5});
 for(const time of [4,5,3]){
  f.game.time.worldTime=time;await runtime.fire('updateActor',f.target,{});
  assert.equal(await stampsDamage(runtime.provider),time<5);
 }
 assert.deepEqual(runtime.errors,[]);
});

test('overlapping turn saves respect cleanup admission order and snapshot each turn separately',async()=>{
 const f=fixture(),runtime=install(f),expires={combatId:'c',combatantId:'casterturn',round:1,phase:'end'};
 const writes=[],saving=Promise.withResolvers(),resume=Promise.withResolvers();
 async function addPending(actor){
  actor.flags[ID]={electricity:{version:1,damage:{},operations:{},pendingShocks:{p:{expires}}}};
  await runtime.fire('updateActor',actor,{});
 }
 for(const actor of [f.other,f.target,f.outsider]){
  const update=actor.update.bind(actor);
  actor.update=async changes=>{
   writes.push(actor.id);
   if(actor===f.other){saving.resolve();await resume.promise}
   await update(changes);await runtime.fire('updateActor',actor,changes);
  };
 }
 const turn=()=>runtime.fire('pf2e.endTurn',f.combat.turns[0],f.combat);
 // The first turn builds the index; admissions after it follow the events below.
 await turn();await runtime.fire('createItem',f.item(f.target,'chain',S.chain));await addPending(f.other);await addPending(f.target);
 const first=turn();await saving.promise;assert.deepEqual(writes,[f.other.id]);
 const second=turn();await addPending(f.outsider);resume.resolve();
 await Promise.all([first,second]);assert.deepEqual(writes,[f.other.id,f.target.id]);
 await turn();assert.deepEqual(writes,[f.other.id,f.target.id,f.outsider.id]);
 for(const actor of [f.other,f.target,f.outsider])assert.deepEqual(electricity.electricityState(actor).pendingShocks,{});
 assert.equal(await stampsDamage(runtime.provider),true);assert.deepEqual(runtime.errors,[]);
});
