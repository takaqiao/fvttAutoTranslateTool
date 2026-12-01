import test from 'node:test';
import assert from 'node:assert/strict';
import {createQuickExploration} from '../../scripts/exploration/quick-entry.mjs';

function entry(t, choose) {
 const gm={id:'gm',isGM:true},cards=[],errors=[],dialogs=[];
 const actor={uuid:'Actor.P',name:'甲',modeOfBeing:'living',items:[],
  system:{attributes:{hp:{value:10,max:10}},resources:{focus:{value:0,max:1}}},
  async update(changes){this.system.resources.focus.value=changes['system.resources.focus.value'];return this;}};
 const unexpected=()=>assert.fail('opened historical data');
 const game={user:gm,system:{id:'pf2e'},time:{worldTime:15,async advance(dt){return this.worldTime+=dt;}},
  actors:{party:{members:[actor]}},get journal(){return unexpected();},get messages(){return unexpected();},
  settings:{get:unexpected}};
 const originals={foundry:globalThis.foundry,CONFIG:globalThis.CONFIG,ui:globalThis.ui};
 t.after(()=>Object.assign(globalThis,originals));
 const form={elements:{minutes:{value:'',valueAsNumber:NaN,validity:{badInput:false}}},
  querySelectorAll:()=>[{value:actor.uuid}]};
 globalThis.foundry={applications:{api:{DialogV2:{wait:async options=>{
  dialogs.push(options);
  assert.deepEqual(options.buttons.map(b=>b.action),['settle','cancel']);
  const action=choose(game);
  return options.buttons.find(b=>b.action===action).callback(null,{form});
 }}}}};
 globalThis.CONFIG={ChatMessage:{documentClass:{database:{get:unexpected},async create(data){
  cards.push(data);
  return {id:'result-card'};
 }},popoutClass:class {constructor(){unexpected();}}}};
 globalThis.ui={notifications:{info(){},warn(){}}};
 const api=createQuickExploration({game,fromUuid:async uuid=>{assert.equal(uuid,actor.uuid);return actor;},
  Hooks:{on:unexpected},onError:e=>errors.push(e)});
 return {api,game,actor,cards,errors,dialogs};
}

test('a GM opens the party, cancels, and settles from the current state without reading history',async t=>{
 let action='cancel';
 const f=entry(t,game=>{
  if(action==='settle'&&game.time.worldTime===15){
   game.time.worldTime=500;
   game.actors.party.members[0].system.resources.focus.value=0;
  }
  return action;
 });
 await f.api.open();
 assert.equal(f.dialogs.length,1);
 assert.deepEqual(f.cards,[]);
 f.actor.system.resources.focus.value=1;
 action='settle';
 assert.equal((await f.api.open())?.status,'complete',f.errors[0]?.message);
 assert.equal(f.game.time.worldTime,1100);
 assert.equal(f.actor.system.resources.focus.value,1);
 assert.equal(f.cards.length,1);
 assert.deepEqual(f.cards[0].whisper,[f.game.user.id]);
 assert.equal((await f.api.open())?.status,'noop');
 assert.equal(f.cards.length,1);
 assert.equal(f.dialogs.length,3);
 assert.deepEqual(f.errors,[]);
});

test('the entry rejects a player before showing the party',t=>{
 const f=entry(t,assert.fail);
 f.game.user={id:'player',isGM:false};
 assert.throws(()=>f.api.open(),/GM/);
 assert.deepEqual(f.dialogs,[]);
 assert.deepEqual(f.cards,[]);
});

test('the public exploration API offers only quick rest',t=>{
 const f=entry(t,assert.fail);
 assert.deepEqual(Object.keys(f.api.api).sort(),['open','quick','version']);
 assert.equal(Object.isFrozen(f.api.api),true);
});
