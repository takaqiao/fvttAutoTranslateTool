import test from 'node:test';
import assert from 'node:assert/strict';
import {createMaintenance,repairCandidates} from '../scripts/maintenance.mjs';
import {createPartyAutomation,PARTY_SOURCES} from '../scripts/party-automation.mjs';
const ID='pf2e-third-party-automation';
const flush=()=>new Promise(resolve=>setImmediate(resolve));
function bus(){const hooks=new Map();return {has:n=>hooks.has(n),on(n,f){const list=hooks.get(n)??[];list.push(f);hooks.set(n,list);return f},off(n,f){hooks.set(n,hooks.get(n).filter(x=>x!==f))},async emit(n,...args){await Promise.all((hooks.get(n)??[]).map(f=>f(...args)));await flush()}}}
function legacy(){
 let reads=0,repairs=0;const gm={id:'gm'},members=Array.from({length:5},(_,i)=>({uuid:`Actor.${i}`,type:'character',flags:{},data:{type:'character',items:[]},toObject(){reads++;return this.data}}));
 const game={user:gm,users:{activeGM:gm},actors:{party:{members}}},run=createMaintenance({game,repair:async()=>{repairs++}});
 return {game,members,run,counts:()=>({reads,repairs})};
}
test('single actor maintenance serializes only that eligible party member',async()=>{const f=legacy();for(const a of f.members)await f.run(a);assert.deepEqual(f.counts(),{reads:5,repairs:0})});
test('excluded or absent actors do not serialize the party',async()=>{const f=legacy();f.members[0].flags[ID]={autoRepairDisabled:true};await f.run(f.members[0]);await f.run({uuid:'Actor.absent'});assert.deepEqual(f.counts(),{reads:0,repairs:0})});
test('whole party scans leave the old dragonbreath equipment in place for GM review',async()=>{
 const f=legacy();for(const a of f.members)a.data.items=[{_id:'weapon',type:'weapon',_stats:{compendiumSource:'Compendium.pf2e-team-plus-magic.items.Item.xG5u93m95hjqPR4b'},system:{description:{value:'((@item.system.runes.striking + 2) * 2)'},rules:[]}}];
 await f.run();assert.deepEqual(f.counts(),{reads:5,repairs:0});assert.equal(repairCandidates(f.game).length,0);
});
function party(t){
 const old=globalThis.canvas;const hooks=bus(),gm={id:'gm'},actors=new Map(),docs=new Map(),errors=[];let rules=0,deletes=0,lookups=0;
 const game={user:gm,users:{activeGM:gm},actors,time:{worldTime:0}};const scene={id:'s',tokens:new Map()};globalThis.canvas={scene};t.after(()=>{globalThis.canvas=old});
 const make=(id,effects=[])=>{const ordinary=Array.from({length:100},()=>({type:'feat',system:{get rules(){rules++;return []}},flags:{}}));const a={id,uuid:`Actor.${id}`,items:[...ordinary,...effects],itemTypes:{effect:effects},flags:{},attributes:{shield:{raised:true,itemId:'shield'}}};actors.set(id,a);return a};
 const source=make('source'),target=make('target');source.items.push({sourceId:PARTY_SOURCES.guardian});
 const token=(id,actor)=>{const x={id,uuid:`Scene.s.Token.${id}`,parent:scene,actor};scene.tokens.set(id,x);docs.set(x.uuid,x);return x};const s=token('s',source),d=token('t',target),other=token('other',make('other'));
 const effect={id:'effect',type:'effect',system:{rules:[]},flags:{[ID]:{party:{kind:'guardian',sourceToken:s.uuid,targetToken:d.uuid,shieldId:'shield'}}},async delete(){deletes++;target.items=target.items.filter(x=>x!==this);target.itemTypes.effect=target.itemTypes.effect.filter(x=>x!==this)}};
 const add=()=>{target.items.push(effect);target.itemTypes.effect.push(effect);effect.actor=target};
 const provider=createPartyAutomation({game,castEvents:{addMatcher(){}},fromUuid:async uuid=>{lookups++;return docs.get(uuid)},onError:e=>errors.push(e)}),cleanup=provider.register({Hooks:hooks});t.after(cleanup);
 return {hooks,game,source,target,s,d,other,effect,add,provider,docs,errors,counts:()=>({rules,deletes,lookups})};
}
test('party movement and appearance changes leave guardian maintenance idle',async t=>{
 const f=party(t);await flush();f.add();const before=f.counts();
 await f.hooks.emit('updateToken',f.s,{x:10,y:20,rotation:90,texture:{src:'new.webp'}});
 assert.deepEqual(f.counts(),before);
});
for(const state of ['broken','destroyed'])test(`a ${state} source shield still ends guardian protection`,async t=>{const f=party(t);f.add();f.source.attributes.shield[state]=true;await f.hooks.emit('updateItem',{type:'shield'},{'system.hp.value':0});assert.equal(f.counts().deletes,1);assert.deepEqual(f.errors,[])});
test('newly created guardian effects use live source state',async t=>{const f=party(t);f.add();f.target.itemTypes={effect:[f.effect]};f.source.attributes.shield.raised=false;await f.hooks.emit('createItem',f.effect);assert.equal(f.counts().deletes,1)});
test('time maintenance still expires anoint and restores clue frequency',async t=>{
 const f=party(t);f.effect.flags[ID].party={kind:'anoint',expiresAt:10};f.add();let restored=0,cleared=0;f.source.flags[ID]={party:{clueUntil:10}};f.source.items.push({sourceId:PARTY_SOURCES.clue,system:{frequency:{max:1}},update:async c=>{restored=c['system.frequency.value']}});f.source.update=async()=>{cleared++};f.game.time.worldTime=11;await f.hooks.emit('updateWorldTime');assert.equal(f.counts().deletes,1);assert.equal(restored,1);assert.equal(cleared,1);
});
test('GM handoff checks existing guardians; former GM maintenance does no work',async t=>{
 const f=party(t);f.add();f.source.attributes.shield.raised=false;f.game.users.activeGM={id:'new'};await f.hooks.emit('updateWorldTime');assert.deepEqual(f.counts(),{rules:0,deletes:0,lookups:0});f.game.user=f.game.users.activeGM;await f.hooks.emit('userConnected',f.game.user,true);assert.equal(f.counts().deletes,1);
});
test('deleting the guardian source Token retains a maintenance checkpoint',async t=>{const f=party(t);f.add();f.docs.delete(f.s.uuid);await f.hooks.emit('deleteToken',f.s);assert.equal(f.counts().deletes,1)});
test('queued work cannot write after losing active GM authority',async t=>{
 const f=party(t);f.add();f.source.attributes.shield.raised=false;const pending=f.provider.maintain(f.target);f.game.users.activeGM={id:'other'};await pending;assert.equal(f.counts().deletes,0);
});
test('GM handoff cannot reuse a previous GM Raise Shield receipt',async t=>{
 const f=party(t),gm=f.game.user,guardian={id:'guardian',uuid:`${f.source.uuid}.Item.guardian`,type:'feat',actor:f.source,parent:f.source,sourceId:PARTY_SOURCES.guardian},shield={id:'shield',actor:f.source};f.source.items=new Map([[guardian.id,guardian],[shield.id,shield]]);f.source.type='character';f.source.testUserPermission=()=>true;f.s.documentName=f.d.documentName='Token';let created=0;f.target.createEmbeddedDocuments=async()=>{created++;return []};
 f.game.users.get=id=>id===gm.id?gm:null;f.game.scenes=new Map([[f.s.parent.id,f.s.parent]]);const message={id:'guardian-use',author:gm,speaker:{actor:f.source.id,scene:'s',token:'s'},flags:{pf2e:{origin:{actor:f.source.uuid,uuid:guardian.uuid},context:{target:{token:f.d.uuid}}}}};f.game.messages=new Map([[message.id,message]]);
 await f.hooks.emit('createChatMessage',{actor:f.source,item:{slug:'raise-a-shield'}});
 f.game.users.activeGM={id:'other'};await f.hooks.emit('userConnected',f.game.users.activeGM,true);f.game.users.activeGM=gm;await f.hooks.emit('userConnected',gm,true);
 await assert.rejects(f.provider.executeUsage({actor:f.source,item:guardian,user:gm,action:'party:guardian',message}),/上一个动作是举盾/);assert.equal(created,0);
});
test('deleting an item a guardian does not depend on leaves party maintenance idle',async t=>{
 const f=party(t);await flush();f.add();f.source.attributes.shield.raised=false;const before=f.counts();
 for(const item of [{type:'feat',actor:f.target},{type:'effect',actor:f.source},{type:'weapon',actor:f.source}])await f.hooks.emit('deleteItem',item);
 assert.deepEqual(f.counts(),before);assert.deepEqual(f.errors,[]);
});
for(const item of [{type:'shield'},{type:'effect',sourceId:PARTY_SOURCES.raiseShieldEffect},{type:'feat',sourceId:PARTY_SOURCES.guardian}])test(`deleting ${item.sourceId??item.type} rechecks guardians`,async t=>{
 const f=party(t);await flush();f.add();f.source.attributes.shield.raised=false;
 await f.hooks.emit('deleteItem',{...item,actor:f.source});assert.equal(f.counts().deletes,1);assert.deepEqual(f.errors,[]);
});
test('a party chat message reads the PF2e item once, after the authority, flag and actor checks',async t=>{
 const f=party(t);let reads=0;
 const message=(extra={})=>({actor:f.source,flags:{pf2e:{context:{type:'skill-check'}}},get item(){reads++;return {type:'action'}},...extra});
 await f.hooks.emit('createChatMessage',message({flags:{[ID]:{usageGenerated:true}}}));await f.hooks.emit('createChatMessage',message({actor:null}));
 f.game.user={id:'player'};await f.hooks.emit('createChatMessage',message());f.game.user=f.game.users.activeGM;assert.equal(reads,0);
 await f.hooks.emit('createChatMessage',message());assert.equal(reads,1);assert.deepEqual(f.errors,[]);
});
