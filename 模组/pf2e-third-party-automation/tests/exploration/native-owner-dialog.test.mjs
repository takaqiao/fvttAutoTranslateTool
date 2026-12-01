// Offline interface/acceptance-boundary tests, not real Foundry/native-RNG QA.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createSalubriousCheckScope} from '../../scripts/salubrious-kiss-check-scope.mjs';
import {beforeNativeRoll} from '../../scripts/native-owner-operations.mjs';
const flush=async()=>{for(let i=0;i<25;i++)await Promise.resolve()};
function hooks(){let serial=0;const listeners=new Map();return {on:(name,fn)=>{const id=++serial;listeners.set(id,{name,fn});return id},off:(_name,id)=>listeners.delete(id),fire:(name,...args)=>{for(const row of [...listeners.values()])if(row.name===name)row.fn(...args)},get size(){return listeners.size}}}
test('unrelated ordinary native context keeps its window argument untouched',async()=>{const scope=createSalubriousCheckScope({game:{user:{id:'O'}}}),context={options:new Set(),skipDialog:false};let calls=0;await scope.interceptCheck(async(_check,actual)=>{calls++;assert.equal(actual,context);assert.equal(actual.skipDialog,false)},{},context);assert.equal(calls,1)});
test('optional execution abort signal closes only its exact native window',async()=>{const Hooks=hooks(),controller=new AbortController();let exact,unrelated,closes=0;const pending=beforeNativeRoll({Hooks,marker:'exact-marker',showDialog:true,signal:controller.signal,commit:async()=>{},assertLive:()=>{if(controller.signal.aborted)throw Error('activity-stopped')},native:()=>new Promise(resolve=>{exact={context:{options:['exact-marker']},resolve,close:async()=>{closes++}};unrelated={context:{options:['other-marker']},resolve:()=>assert.fail('unrelated dialog resolved'),close:async()=>assert.fail('unrelated dialog closed')};Hooks.fire('renderCheckModifiersDialog',unrelated);Hooks.fire('renderCheckModifiersDialog',exact)})}).catch(error=>error);await flush();controller.abort(Error('activity-stopped'));await flush();try{assert.equal(closes,1)}finally{await exact.resolve(false);await pending}assert.equal(Hooks.size,0)});

test('an already aborted signal never starts native preparation even without assertLive',async()=>{
 const controller=new AbortController();controller.abort(Error('cancelled-before-native'));let nativeCalls=0;
 await assert.rejects(beforeNativeRoll({Hooks:hooks(),marker:'A',showDialog:true,signal:controller.signal,commit:async()=>{},native:async()=>nativeCalls++}),/cancelled-before-native/);
 assert.equal(nativeCalls,0);
});

test('a late exact window stays cancelled after the helper has rejected',async()=>{
 const Hooks=hooks(),controller=new AbortController();let release,dice=0,closed=0;
 const gate=new Promise(resolve=>release=resolve);
 const task=beforeNativeRoll({Hooks,marker:'late',showDialog:true,signal:controller.signal,commit:async()=>{},native:async()=>{
  await gate;const accepted=await new Promise(resolve=>Hooks.fire('renderCheckModifiersDialog',{context:{options:['late']},resolve,close:()=>closed++}));if(accepted)dice++;
 }});
 await flush();controller.abort(Error('expired'));await assert.rejects(task,/expired/);
 assert.equal(Hooks.size,1);release();await flush();assert.equal(dice,0);assert.equal(closed,1);assert.equal(Hooks.size,0);
});

test('aborting during awaited acceptance payment closes the resolver without rolling',async()=>{
 const Hooks=hooks(),controller=new AbortController();let app,release,commits=0,dice=0,closed=0;
 const gate=new Promise(resolve=>release=resolve);
 const task=beforeNativeRoll({Hooks,marker:'pay',showDialog:true,signal:controller.signal,commit:async()=>{commits++;await gate},native:async()=>{
  if(await new Promise(resolve=>{app={context:{options:['pay']},resolve,close:()=>closed++};Hooks.fire('renderCheckModifiersDialog',app)}))dice++;
 }});
 await flush();const accepted=app.resolve(true);await flush();controller.abort(Error('stop-during-payment'));await assert.rejects(task,/stop-during-payment/);
 release();await accepted;await flush();assert.equal(commits,1);assert.equal(dice,0);assert.equal(closed,1);assert.equal(Hooks.size,0);
});

test('normal settlement removes the signal listener and leaves unrelated windows alone',async()=>{
 const Hooks=hooks(),controller=new AbortController();let added=0,removed=0;
 const add=controller.signal.addEventListener.bind(controller.signal),remove=controller.signal.removeEventListener.bind(controller.signal);
 controller.signal.addEventListener=(...args)=>{added++;return add(...args)};controller.signal.removeEventListener=(...args)=>{removed++;return remove(...args)};
 await beforeNativeRoll({Hooks,marker:'settled',showDialog:true,signal:controller.signal,commit:async()=>{},native:async()=>42});
 assert.equal(added,1);assert.equal(removed,1);assert.equal(Hooks.size,0);controller.abort();assert.equal(Hooks.size,0);
});

for(const showDialog of [false,true])test('eventless revocation after payment prevents '+(showDialog?'final window acceptance':'direct native entry'),async()=>{
 const Hooks=hooks();let live=true,paid=false,queued=false,app,commits=0,dice=0,closed=0,resolved;
 const task=beforeNativeRoll({Hooks,marker:'final-acceptance',showDialog,
  commit:async()=>{commits++;paid=true},
  assertLive:()=>{
   if(!live)throw Error('owner-revoked');
   if(paid&&!queued){queued=true;queueMicrotask(()=>{live=false})}
  },
  native:async()=>{
   if(showDialog){
    const accepted=await new Promise(resolve=>{
     app={context:{options:['final-acceptance']},resolve:value=>{resolved=value;resolve(value)},close:()=>closed++};
     Hooks.fire('renderCheckModifiersDialog',app);
    });
    if(!accepted)return;
   }
   dice++;
  }
 }).catch(error=>error);
 if(showDialog){await flush();await app.resolve(true);await app.resolve(true)}
 const error=await task;
 assert.match(error?.message??'',/owner-revoked/);
 assert.equal(commits,1);assert.equal(dice,0);assert.equal(Hooks.size,0);
 if(showDialog){assert.equal(resolved,false);assert.equal(closed,1)}
});
