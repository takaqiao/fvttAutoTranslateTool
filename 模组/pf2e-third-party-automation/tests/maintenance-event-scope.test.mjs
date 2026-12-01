import test from 'node:test';
import assert from 'node:assert/strict';
import {expireCycles} from '../scripts/runtime.mjs';
import {MODULE_ID} from '../scripts/rules.mjs';

const encounter={id:'combat',round:2,turn:0,turns:[{id:'c'}],combatants:[]};
const cycle=(id,endRound=1,combatId=encounter.id)=>({id,type:'effect',flags:{[MODULE_ID]:{kind:'cycle',combatantId:'c',combatId,endRound}}});

function gmWorld(t,actors){
 const previous=globalThis.game,gm={id:'gm',isGM:true};
 globalThis.game={user:gm,users:{activeGM:gm},actors};
 t.after(()=>{if(previous===undefined)delete globalThis.game;else globalThis.game=previous;});
 return globalThis.game;
}

test('cycle expiry reads prepared effects again inside the actor queue, including synthetic combatants',async t=>{
 const deleted=[],old=cycle('old'),different=cycle('other',1,'different');
 let reads=0;
 const synthetic={uuid:'Scene.s.Token.a.Actor.b',get itemTypes(){
  return {effect:++reads===1?[old,different]:[cycle('old',3),cycle('fresh'),different]};
 },items:{has:id=>id==='fresh',values(){throw Error('indexed actor inventory was scanned')}},deleteEmbeddedDocuments:async(type,ids)=>deleted.push([type,ids])};
 const idle={uuid:'Actor.idle',itemTypes:{effect:[]},get items(){throw Error('unrelated inventory was scanned')}};
 gmWorld(t,[idle]);
 await expireCycles({...encounter,combatants:[{actor:synthetic},{actor:synthetic},{actor:idle}]});
 assert.equal(reads,2);
 assert.deepEqual(deleted,[['Item',['fresh']]]);
});

test('cycle expiry supports an unindexed inventory and leaves another encounter alone',async t=>{
 const deleted=[];
 const actor={uuid:'Actor.legacy',items:new Map([['from-this',cycle('from-this',5)],['from-other',cycle('from-other',1,'another')]]),
  deleteEmbeddedDocuments:async(type,ids)=>deleted.push([type,ids])};
 gmWorld(t,[actor]);
 await expireCycles(encounter,true);
 assert.deepEqual(deleted,[['Item',['from-this']]]);
});

test('queued expiry stops writing if the current client lost GM authority',async t=>{
 const writes=[],effects=[cycle('current')];
 const actor={uuid:'Actor.authority',itemTypes:{effect:effects},items:effects,deleteEmbeddedDocuments:async(type,ids)=>writes.push(ids)};
 const world=gmWorld(t,[actor]);
 const pending=expireCycles(encounter);
 world.users.activeGM=null;
 await pending;
 assert.deepEqual(writes,[]);
});

for(const removeEffects of [true,false])test(`turn expiry ${removeEffects?'leaves a cycle effect PF2e marked expired to PF2e':'deletes a cycle effect while PF2e keeps expired effects'}`,async t=>{
 const deleted=[],effect={...cycle('cycle'),isExpired:true};
 const actor={uuid:'Actor.cycle',itemTypes:{effect:[effect]},items:new Map([[effect.id,effect]]),deleteEmbeddedDocuments:async(type,ids)=>deleted.push(ids)};
 gmWorld(t,[actor]).pf2e={settings:{automation:{removeEffects}}};
 await expireCycles(encounter);
 assert.deepEqual(deleted,removeEffects?[]:[['cycle']]);
});

test('combat deletion removes cycle effects PF2e leaves on an ended encounter',async t=>{
 const deleted=[],effect={...cycle('cycle',5),remainingDuration:{expired:true}};
 const actor={uuid:'Actor.ended',itemTypes:{effect:[effect]},items:new Map([[effect.id,effect]]),deleteEmbeddedDocuments:async(type,ids)=>deleted.push(ids)};
 gmWorld(t,[actor]).pf2e={settings:{automation:{removeEffects:true}}};
 await expireCycles(encounter,true);
 assert.deepEqual(deleted,[['cycle']]);
});

