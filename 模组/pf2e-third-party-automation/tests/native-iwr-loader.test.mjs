import test from 'node:test';
import assert from 'node:assert/strict';
import {createNativeIWRLoader} from '../scripts/native-iwr-loader.mjs';
import {createShieldDamageAdapter} from '../scripts/shield-damage-adapter.mjs';
import {nativeMethod} from '../scripts/native-source-shapes.mjs';
import {buildNativeBridge} from '../tools/automatic-source-patches/native.mjs';
import {native861Source} from './native-iwr-861-fixture.mjs';
import {SPIRITUAL_SCAR_SOURCE} from '../scripts/spiritual-scar-native.mjs';

const deflection='Compendium.pf2e.feats-srd.Item.WglDQlEtHnZ2eFhW';
function fixture(options){
 const actor={uuid:'Actor.hero',items:[]},other={uuid:'Actor.other',items:[]},game={system:{id:'pf2e',version:'8.6.1'},actors:[actor,other]};
 const events=new Map(),Hooks={on:(key,fn)=>(events.set(key,fn),key),off:key=>events.delete(key)};
 const loader=createNativeIWRLoader({game,Hooks,...options});return {actor,other,game,events,loader};
}
test('ordinary startup and unrelated actor edits never download PF2e; failure on a missing bridge is local',async()=>{
 let fetches=0;const reports=[],f=fixture({getNativeBridge:()=>null,loadSource:async()=>fetches++,onResult:proof=>reports.push(proof.reason)});
 await f.loader.start();assert.equal(f.loader.proof.reason,'not-requested');
 f.events.get('updateActor')(f.other);assert.equal(fetches,0);assert.deepEqual(reports,[]);
 f.actor.items.push({type:'feat',sourceId:deflection});f.events.get('createItem')({actor:f.actor});
 await f.loader.beforeDamage(f.actor,{});assert.equal(f.loader.proof.reason,'missing-native-iwr-bridge');
 assert.deepEqual(reports,['missing-native-iwr-bridge','missing-native-iwr-bridge']);assert.equal(fetches,0);f.loader.stop();assert.equal(f.events.size,0);
});
test('a newly acquired ability starts one real source verification, and its first damage waits for the proof',async()=>{
 const built=buildNativeBridge({source:native861Source(),version:'8.6.1'}),source=built.buffer;
 const method=Function('return ({'+nativeMethod(source.toString())+'}).applyDamage')();
 const bridge=Object.freeze({...built.descriptor,applyDamage:method});
 let fetches=0,release;
 const f=fixture({getNativeBridge:()=>bridge,loadSource:()=>{fetches++;return new Promise(resolve=>release=()=>resolve(source))}});
 const adapter=createShieldDamageAdapter({game:f.game,getNativeBridgeVerification:()=>f.loader.proof,getNativeBridge:()=>bridge});
 await f.loader.start();assert.equal(fetches,0);
 f.actor.items.push({type:'feat',sourceId:deflection});f.events.get('createItem')({actor:f.actor});f.events.get('updateActor')(f.actor);
 assert.equal(f.loader.needsDamage(f.actor,{}),true);assert.equal(!!f.loader.needsDamage(f.other,{}),false);
 assert.equal(f.loader.beforeDamage(f.other,{}),null);
 const first=f.loader.beforeDamage(f.actor,{});await Promise.resolve();assert.equal(fetches,1);assert.equal(adapter.nativeBridgeAvailable(),false);
 release();await first;assert.equal(f.loader.proof.ready,true);assert.equal(adapter.nativeBridgeAvailable(),true);assert.equal(f.loader.needsDamage(f.actor,{}),false);
 f.events.get('canvasReady')();assert.equal(fetches,1);
});

test('first damage finds an existing receipt or a new ability before a document hook, without scanning an unrelated scene',async()=>{
 const source={messageId:'source',rollIndex:2},f=fixture({getNativeBridge:()=>null,getRollContext:()=>source});
 const token={uuid:'Scene.map.Token.target',actor:f.actor,parent:{get tokens(){throw Error('unrelated scene scan')}}};
 await f.loader.start();assert.equal(f.loader.needsDamage(f.actor,{token,damage:{}}),false);
 f.actor.flags={'pf2e-third-party-automation':{transcendentDeflection:{applications:[{sourceKey:'source:1:Scene.map.Token.target'}]}}};
 assert.equal(f.loader.needsDamage(f.actor,{token,damage:{}}),false);
 f.actor.flags['pf2e-third-party-automation'].transcendentDeflection.applications[0].sourceKey='source:2:Scene.map.Token.target';
 assert.equal(f.loader.needsDamage(f.actor,{token,damage:{}}),true);
 f.actor.flags['pf2e-third-party-automation']={spiritualScarApplications:{'source:2:Scene:map:Token:target':'claim'}};
 assert.equal(f.loader.needsDamage(f.actor,{token,damage:{}}),true);
 delete f.actor.flags;f.actor.items.push({type:'feat',sourceId:deflection});assert.equal(f.loader.needsDamage(f.actor,{token,damage:{}}),true);
});
test('token motion and actor HP changes do not inspect abilities, and a delta change records one without loading',async()=>{
 const f=fixture({getNativeBridge:()=>null});await f.loader.start();
 const actor={get items(){throw Error('ordinary movement or HP update scanned actor items')}},token={get actor(){throw Error('ordinary movement resolved token actor')}};
 f.events.get('updateToken')(token,{x:8,y:12,elevation:3});
 f.events.get('updateToken')(token,{delta:{system:{attributes:{hp:{value:15}}}}});
 f.events.get('updateActor')(actor,{'system.attributes.hp.value':15,img:'portrait.webp'});
 assert.equal(f.loader.proof.reason,'not-requested');
 f.actor.items.push({type:'feat',sourceId:deflection});
 f.events.get('updateToken')({actor:f.actor},{'delta.items':[]});
 assert.equal(f.loader.proof.reason,'not-requested');
 // Only the recorded ability makes damage to an ally on its scene need the proof.
 assert.equal(f.loader.needsDamage(f.other,{token:{actor:f.other,parent:{tokens:[{actor:f.actor}]}}}),true);
});
test('an ability gained after ready loads PF2e once, at the first damage that needs it',async()=>{
 let fetches=0;const f=fixture({getNativeBridge:()=>null,loadSource:async()=>{fetches++;return new Uint8Array()}});
 await f.loader.start();assert.equal(fetches,0);
 f.actor.items.push({type:'feat',sourceId:deflection});
 for(const [event,...args] of [['createItem',{actor:f.actor}],['createActor',f.actor],['createToken',{actor:f.actor}],['updateActor',f.actor,{items:[]}]])f.events.get(event)(...args);
 await Promise.resolve();assert.equal(fetches,0);assert.equal(f.loader.proof.reason,'not-requested');
 await f.loader.beforeDamage(f.other,{token:{actor:f.other,parent:{tokens:[{actor:f.actor}]}}});
 assert.equal(f.loader.proof.reason,'missing-native-iwr-bridge');assert.equal(fetches,0);
});
for(const world of ['ujx5r8oipw7ercdr','sog'])test(`ready prewarms for an ability only where its world gate is on: ${world}`,async()=>{
 let fetches=0;const f=fixture({getNativeBridge:()=>null,loadSource:async()=>{fetches++;return new Uint8Array()}});
 f.game.world={id:world};f.actor.items.push({type:'action',sourceId:SPIRITUAL_SCAR_SOURCE});
 await f.loader.start();assert.equal(f.loader.proof.reason,world==='sog'?'not-requested':'missing-native-iwr-bridge');
});
test('a scene change reads only the newly viewed tokens',async()=>{
 const f=fixture({getNativeBridge:()=>null});await f.loader.start();
 for(const actor of f.game.actors)Object.defineProperty(actor,'items',{get(){throw Error('world actor rescanned on scene change')}});
 const guard={uuid:'Actor.guard',items:[{type:'feat',sourceId:deflection}]};
 f.events.get('canvasReady')({scene:{tokens:[{actor:guard}]}});
 assert.equal(f.loader.proof.reason,'not-requested');assert.equal(f.loader.needsDamage({},{token:{actor:{},parent:{tokens:[{actor:guard}]}}}),true);
});
