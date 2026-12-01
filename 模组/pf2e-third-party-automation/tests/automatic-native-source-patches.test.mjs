import test from 'node:test';
import assert from 'node:assert/strict';
import {buildNativeBridge} from '../tools/automatic-source-patches/native.mjs';
import {nativeMethod} from '../scripts/native-source-shapes.mjs';
import {native861Source,hash} from './native-iwr-861-fixture.mjs';

const source=native861Source();
function change(bytes){return Buffer.concat([bytes,Buffer.from('\n// unrelated upstream change\n')])}
const bridge=input=>buildNativeBridge({source:input,version:'8.6.99'});
test('unrelated upstream bytes keep the patched native damage method',()=>{
 const plain=bridge(source),result=bridge(change(source));
 assert.equal(result.status,'patch');assert.equal(result.descriptor.sourceSHA256,hash(change(source)));
 assert.equal(nativeMethod(result.buffer.toString()),nativeMethod(plain.buffer.toString()));
});
test('duplicate native methods and partial bridge markers are rejected',()=>{
 assert.throws(()=>bridge(Buffer.concat([source,Buffer.from('\n\tasync applyDamage({ damage:')])),/native-.*seam/);
 assert.throws(()=>bridge(Buffer.concat([source,Buffer.from('\nconst thirdPartyIWR = 1;')])),/native-.*seam/);
});
test('a leading UTF8 BOM remains unrelated source data',()=>{
 const input=Buffer.concat([Buffer.from([0xef,0xbb,0xbf]),source]),result=bridge(input);
 assert.deepEqual(result.buffer.subarray(0,3),input.subarray(0,3));assert.equal(result.descriptor.sourceSHA256,hash(input));
});
