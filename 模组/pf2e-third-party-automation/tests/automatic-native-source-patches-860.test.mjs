import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import {buildNativeBridge} from '../tools/automatic-source-patches/native.mjs';
import {verifyNativeIWRBridge,isVerifiedNativeIWRBridge} from '../scripts/native-iwr-verification.mjs';
import {nativeMethod,automaticDescriptor,bridgeStatement} from '../scripts/native-source-shapes.mjs';
import {native860Source,hash} from './native-iwr-860-fixture.mjs';

const source=native860Source();
const bridge=(input=source,version='8.6.0')=>buildNativeBridge({source:input,version});

test('audited 8.6.0 damage source builds independently of the manifest version',()=>{
 const result=bridge(source,'unlisted-release');
 assert.equal(result.status,'patch');assert.equal(result.descriptor.version,'unlisted-release');
 assert.equal(result.descriptor.sourceSHA256,hash(source));
 assert.equal(hash(nativeMethod(result.buffer.toString())),'e1d69d11d7a4202673bd432a0f9780d082c9e8f83941910f95da6bc0db955a00');
 assert.deepEqual(bridge(result.buffer).buffer,result.buffer);
});

test('8.6.0 served source and retained native function receive identity bound IWR proof',async()=>{
 const output=bridge().buffer,text=output.toString(),applyDamage=Function('return ({'+nativeMethod(text)+'}).applyDamage')();
 const retained=Object.freeze({...automaticDescriptor(bridgeStatement(text)),applyDamage}),game={system:{id:'pf2e',version:'8.6.0'}};
 const proof=await verifyNativeIWRBridge({game,source:output,getNativeBridge:()=>retained,hash});
 assert.equal(proof.ready,true,proof.reason);assert.equal(proof.patchedSHA256,hash(output));
 assert.equal(isVerifiedNativeIWRBridge(proof,game,retained),true);
 assert.equal(isVerifiedNativeIWRBridge({...proof},game,retained),false);
 assert.equal(isVerifiedNativeIWRBridge(proof,game,Object.freeze({...retained})),false);
 const changed=Buffer.from(text.replace('actorDamage: x - O - ie','actorDamage: x - O'));
 const refused=await verifyNativeIWRBridge({game,source:changed,getNativeBridge:()=>retained,hash});
 assert.equal(refused.ready,false);assert.equal(refused.reason,'native-source-seam-mismatch');
 game.system.version='different';assert.equal(isVerifiedNativeIWRBridge(proof,game,retained),false);
});

for(const [name,before,after]of [
 ['health delta','delta: x - O - ie','delta: x - O'],
 ['IWR result','finalDamage: Math.trunc(e)','finalDamage: Math.ceil(e)'],
 ['note binding','notes: Gi.notesToHTML(s)','notes: UnknownRollNotes.notesToHTML(s)'],
])test(`unknown 8.6.0 ${name} source is refused`,()=>{
 const changed=Buffer.from(source.toString().replace(before,after));assert.notDeepEqual(changed,source);
 assert.throws(()=>bridge(changed),/native-bridge-seam-method/);
});

for(const prevent of [false,true])test(`8.6.0 native callback preserves shield damage when prevention is ${prevent}`,async()=>{
 const calls=[],stop=Error('health-delta-captured'),params={damage:15,token:{name:'Target'},shieldBlockRequest:true};
 const context=vm.createContext({game:{modules:new Map([['pf2e-third-party-automation',{api:{async nativeDamageIWR(...args){calls.push(args);return prevent}}}]])},extractNotes:()=>[],applyStackingRules:()=>0,_loc:value=>value});
 const applyDamage=vm.runInContext('({'+nativeMethod(bridge().buffer.toString())+'}).applyDamage',context);
 let delta;
 const actor={hitPoints:{value:30,max:30,temp:0},heldShield:{id:'shield',_source:{system:{hp:{value:20}}}},hardness:3,synthetics:{rollNotes:{}},
  attributes:{hp:{},shield:{itemId:'shield',hardness:5,raised:true,hp:{value:20}}},isOfType:type=>type==='character',
  calculateHealthDelta(value){delta=value.delta;throw stop}};
 await assert.rejects(applyDamage.call(actor,params),error=>error===stop);
 assert.equal(calls.length,1);assert.equal(calls[0][0],actor);assert.equal(calls[0][1],params);
 assert.deepEqual({...calls[0][4]},{actorDamage:7,shieldDamage:10});assert.equal(delta,prevent?0:7);
});
