import test from 'node:test';
import assert from 'node:assert/strict';
import {safeDeleteEffects} from '../scripts/runtime.mjs';

function actor(uuid,ids,remove){
 const items=new Map(ids.map(id=>[id,{id}])),calls=[];
 return {uuid,items,calls,async deleteEmbeddedDocuments(type,request){assert.equal(type,'Item');calls.push([...request]);return remove(items,request,calls.length)}};
}
const drop=(items,ids)=>ids.map(id=>{const item=items.get(id);items.delete(id);return item});
const missing=id=>Error(`Item id [${id}] does not exist in the EmbeddedCollection collection.`);

test('an effect PF2e already removed sends no delete request',async t=>{
 const error=t.mock.method(console,'error',()=>{}),doc=actor('Actor.gone',[],drop);
 assert.deepEqual(await safeDeleteEffects(doc,['expired']),[]);
 assert.deepEqual(doc.calls,[]);assert.equal(error.mock.callCount(),0);
});

test('a does-not-exist rejection drops the removed effect and retries once',async t=>{
 const warn=t.mock.method(console,'warn',()=>{}),error=t.mock.method(console,'error',()=>{});
 const doc=actor('Actor.race',['native','own'],(items,ids,attempt)=>{
  if(attempt===1){items.delete('native');throw missing('native')}
  return drop(items,ids);
 });
 assert.deepEqual((await safeDeleteEffects(doc,['native','own'])).map(item=>item.id),['own']);
 assert.deepEqual(doc.calls,[['native','own'],['own']]);assert.equal(doc.items.size,0);
 assert.equal(warn.mock.callCount(),1);assert.equal(error.mock.callCount(),0);
});

test('a repeated does-not-exist rejection is logged without a third request',async t=>{
 t.mock.method(console,'warn',()=>{});const error=t.mock.method(console,'error',()=>{});
 const second=missing('own'),doc=actor('Actor.twice',['native','own'],(items,_ids,attempt)=>{
  if(attempt===1){items.delete('native');throw missing('native')}
  throw second;
 });
 assert.deepEqual(await safeDeleteEffects(doc,['native','own']),[]);
 assert.deepEqual(doc.calls,[['native','own'],['own']]);assert.deepEqual(error.mock.calls.map(call=>call.arguments[1]),[second]);
});

test('another failure is logged to the console without a retry',async t=>{
 const error=t.mock.method(console,'error',()=>{}),failure=Error('permission denied');
 const doc=actor('Actor.denied',['own'],()=>{throw failure});
 assert.deepEqual(await safeDeleteEffects(doc,['own']),[]);
 assert.deepEqual(doc.calls,[['own']]);assert.deepEqual(error.mock.calls.map(call=>call.arguments[1]),[failure]);
});

test('deletions for one actor wait for the earlier request and reread its inventory',async()=>{
 let release;const blocked=new Promise(resolve=>release=resolve);
 const doc=actor('Actor.serial',['first','second'],async(items,ids,attempt)=>{if(attempt===1)await blocked;return drop(items,ids)});
 const first=safeDeleteEffects(doc,['first','second']),second=safeDeleteEffects(doc,['second']);
 await new Promise(resolve=>setImmediate(resolve));
 assert.deepEqual(doc.calls,[['first','second']]);
 release();await Promise.all([first,second]);
 assert.deepEqual(doc.calls,[['first','second']]);
});

test('TPA yields only to effects PF2e has already marked expired',async()=>{
 const {nativeRemovesExpired}=await import('../scripts/runtime.mjs');
 const game=on=>({pf2e:{settings:{automation:{removeEffects:on}}}});
 assert.equal(nativeRemovesExpired({isExpired:true},game(true)),true);
 assert.equal(nativeRemovesExpired({isExpired:true},game(false)),false);
 // An actor outside the encounter is not reset on turn changes, so its prepared
 // flag lags; PF2e would not delete it yet and TPA must.
 assert.equal(nativeRemovesExpired({isExpired:false,remainingDuration:{expired:true}},game(true)),false);
});
