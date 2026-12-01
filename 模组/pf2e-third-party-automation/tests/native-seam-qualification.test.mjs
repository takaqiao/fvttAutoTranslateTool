import test from 'node:test';
import assert from 'node:assert/strict';
import {buildNativeBridge} from '../tools/automatic-source-patches/native.mjs';
import {verifyNativeIWRBridge,isVerifiedNativeIWRBridge} from '../scripts/native-iwr-verification.mjs';
import {nativeMethod} from '../scripts/native-source-shapes.mjs';
import {native861Source,hash} from './native-iwr-861-fixture.mjs';
function fixture(){
 const game={system:{id:'pf2e',version:'8.6.99'}};
 const bridged=buildNativeBridge({source:Buffer.concat([native861Source(),Buffer.from('\n// changed outside seams\n')]),version:game.system.version});
 const served=bridged.buffer,applyDamage=Function('return ({'+nativeMethod(served.toString())+'}).applyDamage')();
 const bridge=Object.freeze({...bridged.descriptor,applyDamage});
 return {game,bridge,served,verify:()=>verifyNativeIWRBridge({game,source:new Uint8Array(served),getNativeBridge:()=>bridge,hash})};
}
test('a served seam build on a diagnostic new version receives private IWR proof',async()=>{
 const f=fixture(),proof=await f.verify();assert.equal(proof.ready,true,proof.reason);assert.equal(proof.patchedSHA256,hash(f.served));assert.equal(isVerifiedNativeIWRBridge(proof,f.game,f.bridge),true);
 assert.equal(isVerifiedNativeIWRBridge(Object.freeze({...proof}),f.game,f.bridge),false);
});
test('the actual served native method must agree with the retained bridge',async()=>{
 const f=fixture(),source=Buffer.from(f.served.toString().replace('delta: x - D - ae','delta: x - D'));assert.notDeepEqual(source,f.served);
 const proof=await verifyNativeIWRBridge({game:f.game,source,getNativeBridge:()=>f.bridge,hash});assert.equal(proof.ready,false);
});
test('a claimed method contract cannot approve another live method',async()=>{
 const f=fixture(),other=Object.freeze({...f.bridge,applyDamage:async()=>{}});
 assert.equal((await verifyNativeIWRBridge({game:f.game,source:f.served,getNativeBridge:()=>other,hash})).ready,false);
});
test('a system document replacement invalidates an already issued native proof',async()=>{
 const f=fixture(),proof=await f.verify();assert.equal(proof.ready,true);f.game.system={...f.game.system};assert.equal(isVerifiedNativeIWRBridge(proof,f.game,f.bridge),false);
});
test('replacing the current native class cannot reuse an issued default bridge proof',async()=>{
 const f=fixture(),original=globalThis.CONFIG,Actor=class {};Actor.thirdPartyNativeIWRBridge=f.bridge;
 globalThis.CONFIG={Actor:{documentClass:Actor}};
 try{
  const proof=await verifyNativeIWRBridge({game:f.game,source:f.served,hash});assert.equal(proof.ready,true,proof.reason);
  const replacement=class {};replacement.thirdPartyNativeIWRBridge=f.bridge;globalThis.CONFIG.Actor.documentClass=replacement;
  assert.equal(isVerifiedNativeIWRBridge(proof,f.game,f.bridge),false);
 }finally{if(original===undefined)delete globalThis.CONFIG;else globalThis.CONFIG=original}
});
