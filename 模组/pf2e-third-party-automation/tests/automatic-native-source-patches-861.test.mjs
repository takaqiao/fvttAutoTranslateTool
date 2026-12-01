import test from 'node:test';
import assert from 'node:assert/strict';
import {buildNativeBridge} from '../tools/automatic-source-patches/native.mjs';
import {verifyNativeIWRBridge,isVerifiedNativeIWRBridge} from '../scripts/native-iwr-verification.mjs';
import {NATIVE_DAMAGE_CONTRACT} from '../scripts/native-iwr-profiles.mjs';
import {sourceText,nativeMethod,automaticDescriptor,bridgeStatement,NATIVE_DAMAGE_REFERENCE,bindNativeDamage,nativeDamageLocals} from '../scripts/native-source-shapes.mjs';
import {native860} from './native-iwr-860-fixture.mjs';
import {native861,native861Source,hash} from './native-iwr-861-fixture.mjs';
import {DAMAGE_CASES,assertCallback} from './native-damage-harness.mjs';

const source=native861Source();
const bridge=(input=source,version='8.6.1')=>buildNativeBridge({source:input,version});

test('the 8.6.1 fixture holds the release bundle seams verbatim',{skip:!process.env.PF2E_NATIVE_861_BUNDLE},()=>{
 const text=sourceText(source);assert.equal(native861.sourceSHA256,hash(source));
 assert.equal(nativeMethod(text),native861.regions.nativeMethod);
 for(const [key,region]of Object.entries(native861.regions)){assert.equal(text.split(region).length,2,key);assert.equal(hash(region),native861.regionSHA256[key],key)}
 assert.equal(text.split(native861.init).length,2);
});

test('the damage reference is the 8.6.1 release method',()=>{
 assert.equal(NATIVE_DAMAGE_REFERENCE.original,nativeMethod(sourceText(source)));
});

test('each release composes its callback from the locals bound in its own method',()=>{
 const locals=method=>nativeDamageLocals(bindNativeDamage(method,'original'));
 assert.deepEqual(locals(native861.regions.nativeMethod),{damage:'x',iwr:'f',rollOptions:'r',shield:'D',hardnessApplied:'ae',shieldDamage:'ne',healthDelta:'oe'});
 assert.deepEqual(locals(native860.regions.nativeMethod),{damage:'x',iwr:'f',rollOptions:'r',shield:'O',hardnessApplied:'ie',shieldDamage:'te',healthDelta:'ae'});
 const patched=nativeMethod(bridge().buffer.toString());
 assert.ok(patched.includes('?.nativeDamageIWR?.(this, arguments[0], f, r, { actorDamage: x - D - ae, shieldDamage: ne });\n\t\tif (thirdPartyIWR && await thirdPartyIWR === true) x = D + ae;\n\t\tlet oe = this.calculateHealthDelta({'));
});

test('audited 8.6.1 damage source builds independently of the manifest version',()=>{
 const result=bridge(source,'unlisted-release');
 assert.equal(result.status,'patch');assert.equal(result.descriptor.version,'unlisted-release');
 assert.equal(result.descriptor.sourceSHA256,hash(source));assert.equal(result.descriptor.sourceContract,NATIVE_DAMAGE_CONTRACT);
 // The method bytes the 0.9.41 to 0.9.51 releases installed on 8.6.1.
 assert.equal(hash(nativeMethod(result.buffer.toString())),'4235d69229778f923d73edfac89725d0afebe14e7f68e378fe0114b0ef71ad94');
 assert.equal(result.descriptor.methodSHA256,'4235d69229778f923d73edfac89725d0afebe14e7f68e378fe0114b0ef71ad94');
 const again=bridge(result.buffer);assert.equal(again.status,'unchanged');assert.deepEqual(again.buffer,result.buffer);
});

test('8.6.1 served source and retained native function receive identity bound IWR proof',async()=>{
 const output=bridge().buffer,text=output.toString(),applyDamage=Function('return ({'+nativeMethod(text)+'}).applyDamage')();
 const retained=Object.freeze({...automaticDescriptor(bridgeStatement(text)),applyDamage}),game={system:{id:'pf2e',version:'8.6.1'}};
 const proof=await verifyNativeIWRBridge({game,source:output,getNativeBridge:()=>retained,hash});
 assert.equal(proof.ready,true,proof.reason);assert.equal(proof.patchedSHA256,hash(output));assert.equal(proof.applyDamageSHA256,hash(nativeMethod(text)));
 assert.equal(isVerifiedNativeIWRBridge(proof,game,retained),true);
 assert.equal(isVerifiedNativeIWRBridge({...proof},game,retained),false);
 assert.equal(isVerifiedNativeIWRBridge(proof,game,Object.freeze({...retained})),false);
 const changed=Buffer.from(text.replace('actorDamage: x - D - ae','actorDamage: x - D'));assert.notDeepEqual(changed,output);
 const refused=await verifyNativeIWRBridge({game,source:changed,getNativeBridge:()=>retained,hash});
 assert.equal(refused.ready,false);assert.equal(refused.reason,'native-source-seam-mismatch');
 game.system.version='different';assert.equal(isVerifiedNativeIWRBridge(proof,game,retained),false);
});

test('an 8.6.1 bridge retained under the 8.6.0 contract id is not verified',async()=>{
 const text=bridge().buffer.toString(),applyDamage=Function('return ({'+nativeMethod(text)+'}).applyDamage')();
 const retained=Object.freeze({...automaticDescriptor(bridgeStatement(text)),sourceContract:'pf2e-apply-damage:O:2',applyDamage}),game={system:{id:'pf2e',version:'8.6.1'}};
 const refused=await verifyNativeIWRBridge({game,source:Buffer.from(text),getNativeBridge:()=>retained,hash});
 assert.equal(refused.ready,false);assert.equal(refused.reason,'native-bridge-invalid');
});

for(const [name,before,after]of [
 ['health delta','delta: x - D - ae','delta: x - D'],
 ['applied hardness','ae = x > 0 ? Math.min(x - D, ie) : 0','ae = x > 0 ? Math.min(x, ie) : 0'],
 ['IWR result','finalDamage: Math.trunc(e)','finalDamage: Math.ceil(e)'],
 ['note binding','notes: qi.notesToHTML(s)','notes: UnknownRollNotes.notesToHTML(s)'],
])test(`unknown 8.6.1 ${name} source is refused`,()=>{
 const changed=Buffer.from(source.toString().replace(before,after));assert.notDeepEqual(changed,source);
 assert.throws(()=>bridge(changed),/native-bridge-seam-method/);
});

for(const row of DAMAGE_CASES)for(const prevent of [false,true])test(`8.6.1 callback on ${row[0]} keeps native amounts when prevention is ${prevent}`,async()=>{
 await assertCallback(nativeMethod(source.toString()),nativeMethod(bridge().buffer.toString()),row,prevent);
});
