import test from 'node:test';
import assert from 'node:assert/strict';
import {registerStrikeWrapper} from '../scripts/strike-wrapper.mjs';
import {MODULE_ID as ID} from '../scripts/rules.mjs';

const strikePath='CONFIG.PF2E.Actor.documentClasses.character.prototype.prepareStrike';
function fixture({wrapStrike,collection=messages=>messages}={}){
 const calls=[],context={type:'attack-roll'},messages=new Map([['other',{id:'other',isCheckRoll:true,flags:{pf2e:{context:{...context}}}}],['damage',{id:'damage',isCheckRoll:false,flags:{pf2e:{context}}}],['attack',{id:'attack',isCheckRoll:true,flags:{pf2e:{context}}}]]);
 let handler;const unregistered=[],libWrapper={register(id,path,fn,type){assert.deepEqual([id,path,type],[ID,strikePath,'WRAPPER']);handler=fn},unregister(id,path){unregistered.push([id,path])}};
 const dispose=registerStrikeWrapper({game:{messages:collection(messages)},libWrapper,wrapStrike}),actor={id:'actor'};
 const prepare=strike=>handler.call(actor,()=>strike);
 const native=method=>async function(params){calls.push({method,self:this,options:[...params.options],params});return method};
 return {prepare,native,calls,context,actor,dispose,unregistered};
}

test('native Strike damage carries the attack card that owns the exact check context',async()=>{
 const f=fixture(),strike={damage:f.native('damage'),critical:f.native('critical')};assert.equal(f.prepare(strike),strike);
 assert.equal(await strike.damage({checkContext:f.context,options:['kept'],mapIncreases:1}),'damage');assert.equal(await strike.critical({checkContext:f.context}),'critical');
 assert.deepEqual(f.calls.map(call=>call.options),[['kept',`${ID}:bear-attack:attack`],[`${ID}:bear-attack:attack`]]);assert.equal(f.calls[0].self,strike);assert.equal(f.calls[0].params.mapIncreases,1);
 // An equal copy of the context, or no context at all, identifies no attack card.
 await strike.damage({checkContext:{...f.context},options:new Set(['kept'])});await strike.damage();assert.deepEqual(f.calls.slice(2).map(call=>call.options),[['kept'],[]]);
});

test('Strike reads messages only through the first check that owns the context',async()=>{
 let reads=0;
 const f=fixture({collection(messages){
  const first=messages.get('attack');
  return {*values(){
   for(const card of [messages.get('other'),messages.get('damage'),first,{...first,id:'later'}]){
    reads++;
    yield card;
   }
  }};
 }});
 const strike=f.prepare({damage:f.native('damage'),critical:f.native('critical')});
 for(const method of ['damage','critical']){
  reads=0;
  await strike[method]();
  assert.equal(reads,0);
  await strike[method]({checkContext:f.context});
  assert.equal(reads,3);
  assert.deepEqual(f.calls.at(-1).options,[`${ID}:bear-attack:attack`]);
  reads=0;
  await strike[method]({checkContext:{...f.context}});
  assert.equal(reads,4);
  assert.deepEqual(f.calls.at(-1).options,[]);
 }
});

test('Strike also accepts a plain array of chat documents',async()=>{
 const f=fixture({collection:messages=>[...messages.values()]});
 await f.prepare({damage:f.native('damage')}).damage({checkContext:f.context});
 assert.deepEqual(f.calls[0].options,[`${ID}:bear-attack:attack`]);
});

test('an array-like chat history can have missing entries before a valid check',async()=>{
 const f=fixture({collection:messages=>({1:{isCheckRoll:true},2:messages.get('attack'),length:3})});
 await f.prepare({critical:f.native('critical')}).critical({checkContext:f.context});
 assert.deepEqual(f.calls[0].options,[`${ID}:bear-attack:attack`]);
});

test('provider rewrites follow the tagging and the attack aliases track the first variant',()=>{
 const seen=[],first=()=>'native',replaced=()=>'provider',unrelated=()=>'other';
 const f=fixture({wrapStrike:(strike,actor)=>{seen.push([typeof strike.damage,actor]);strike.variants[0].roll=replaced;return strike}});
 const strike={variants:[{roll:first},{roll:unrelated}],attack:first,roll:unrelated,damage:f.native('damage')},native=strike.damage,result=f.prepare(strike);
 assert.deepEqual(seen,[['function',f.actor]]);assert.notEqual(strike.damage,native);assert.equal(result.attack,replaced);assert.equal(result.roll,unrelated);
 // A Strike without damage methods or variants passes through untouched.
 const bare={};assert.equal(fixture().prepare(bare),bare);assert.deepEqual(bare,{});
});

test('the wrapper is registered only through libWrapper and released on the same path',()=>{
 assert.doesNotThrow(()=>registerStrikeWrapper({game:{messages:new Map()}})());
 const f=fixture();f.dispose();assert.deepEqual(f.unregistered,[[ID,strikePath]]);
});
