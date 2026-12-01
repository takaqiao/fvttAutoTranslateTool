import test from 'node:test';
import assert from 'node:assert/strict';
import {MODULE_ID, SOURCES} from '../scripts/rules.mjs';
import {registerUsageEvents} from '../scripts/usage-events.mjs';

function fixture(t,{role='gm',spent=false,localOnly=false}={}) {
  const users={gm:{id:'gm',isGM:true},backup:{id:'backup',isGM:true},player:{id:'player',isGM:false}};
  const actor={id:'a',uuid:'Actor.a',testUserPermission:user=>user===users.player};
  const item={id:'i',uuid:'Actor.a.Item.i',actor,type:'feat',sourceId:SOURCES.breath,system:{frequency:{value:1,max:1}}};
  const visits={actors:0,tokens:0,history:0,matches:0};
  actor.items={*values(){visits.actors++;yield item;yield {type:'weapon',system:{}};}};
  const token={get actor(){visits.tokens++;return actor;}};
  const scene={tokens:[token]};
  const proof={id:'old-receipt',itemUuid:item.uuid,userId:'player',before:1,after:0,createdAt:1};
  const old={id:'old',whisper:['gm','backup'],blind:true,flags:{[MODULE_ID]:{usage:{status:'done',frequencyReceipt:proof}}}};
  const history=spent?[old]:[];
  const game={user:users[role],users:{activeGM:users.gm,get:id=>users[id]},actors:[actor],scenes:[scene],
    messages:{*values(){visits.history++;yield* history;}}};
  const callbacks=new Map(),Hooks={on(name,fn){callbacks.set(name,fn);return name;},off(name){callbacks.delete(name);}};
  let executions=0;
  const stop=registerUsageEvents({game,Hooks,libWrapper:null,canvas:{scene},fromUuid:async()=>item,
    tracksFrequency:localOnly?null:candidate=>{visits.matches++;return candidate.sourceId===SOURCES.breath;},
    executeUsage(){executions++;},onError(){}});
  t.after(stop);
  const hook=(name,...args)=>callbacks.get(name)?.(...args);
  function card(id,receiptId){
    return {id,author:users.player,speaker:{actor:actor.id},rolls:[],flags:{pf2e:{origin:{uuid:item.uuid,actor:actor.uuid,type:item.type}},
      [MODULE_ID]:{usageInput:{actualUse:true,frequencyReceiptId:receiptId}}},
      async update(changes){this.flags[MODULE_ID].usage=changes['flags.'+MODULE_ID+'.usage'];}};
  }
  return {game,users,item,actor,proof,old,visits,hook,card,executions:()=>executions};
}

test('GM seeds a linked actor once, checks only items with frequency and defers chat history',t=>{
  const f=fixture(t);
  assert.deepEqual(f.visits,{actors:1,tokens:1,history:0,matches:1});
});

test('a player starts without a world scan and attaches the first local native payment to its card',t=>{
  const f=fixture(t,{role:'player'}),changes={'system.frequency.value':0},options={};
  assert.deepEqual(f.visits,{actors:0,tokens:0,history:0,matches:0});
  f.hook('preUpdateItem',f.item,changes,options,'player');
  f.item.system.frequency.value=0;f.hook('updateItem',f.item,changes,options,'player');
  const original={actor:{...f.actor,items:new Map([[f.item.id,f.item]])},flags:{pf2e:{context:{type:'self-effect',item:f.item.id}}},
    updateSource(changes){this.input=changes['flags.'+MODULE_ID+'.usageInput'];}};
  f.hook('preCreateChatMessage',original);
  assert.equal(original.input.actualUse,true);
  assert.equal(original.input.frequencyReceiptId,options[MODULE_ID].frequencyReceipt.id);
  assert.equal(f.visits.history,1);
});

test('a backup GM rejects a replay from a blind historical card at the first payment',async t=>{
  const f=fixture(t,{role:'backup',spent:true});
  assert.equal(f.visits.history,0);
  f.game.users.activeGM=f.users.backup;
  f.item.system.frequency.value=0;
  f.hook('updateItem',f.item,{'system.frequency.value':0},{[MODULE_ID]:{frequencyReceipt:f.proof}},'player');
  const duplicate=f.card('copy',f.proof.id);
  await f.hook('createChatMessage',duplicate,{},'player');
  assert.equal(duplicate.flags[MODULE_ID].usage.status,'error');
  assert.equal(f.old.flags[MODULE_ID].usage.status,'done');
  assert.deepEqual(f.old.whisper,['gm','backup']);assert.equal(f.old.blind,true);
  assert.equal(f.executions(),0);assert.equal(f.visits.history,1);
});

test('a backup GM drops its locally observed receipt when the primary GM marks the original card',async t=>{
  const f=fixture(t,{role:'backup'});
  f.item.system.frequency.value=0;
  f.hook('updateItem',f.item,{'system.frequency.value':0},{[MODULE_ID]:{frequencyReceipt:f.proof}},'player');
  f.hook('updateChatMessage',f.old,{flags:f.old.flags});
  f.game.users.activeGM=f.users.backup;
  const duplicate=f.card('copy',f.proof.id);
  await f.hook('createChatMessage',duplicate,{},'player');
  assert.equal(duplicate.flags[MODULE_ID].usage.status,'error');assert.equal(f.executions(),0);
});

test('a client without frequency tracking leaves world and history untouched and rejects a receipt claim',async t=>{
  const f=fixture(t,{localOnly:true});
  assert.deepEqual(f.visits,{actors:0,tokens:0,history:0,matches:0});
  f.hook('canvasReady',{scene:{tokens:[{get actor(){throw Error('frequency disabled');}}]}});
  const duplicate=f.card('copy',f.proof.id);await f.hook('createChatMessage',duplicate,{},'player');
  assert.equal(duplicate.flags[MODULE_ID].usage.status,'error');assert.equal(f.executions(),0);
});
