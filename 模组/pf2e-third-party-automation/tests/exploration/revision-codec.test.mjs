import test from 'node:test';
import assert from 'node:assert/strict';
import {canonicalJSON} from '../../scripts/exploration/revision-codec.mjs';

test('canonical JSON sorts object keys lexically, keeps array order and omits object undefined',()=>{
  assert.equal(canonicalJSON({z:undefined,b:[{y:2,x:1},null,false,'雪'],a:{'2':'two','10':'ten'},zero:-0}),'{"a":{"10":"ten","2":"two"},"b":[{"x":1,"y":2},null,false,"雪"],"zero":0}');
  assert.notEqual(canonicalJSON([1,2]),canonicalJSON([2,1]));
});
for(const [label,value]of [['NaN',NaN],['Infinity',Infinity],['undefined',undefined],['bigint',1n],['function',()=>{}],['symbol',Symbol('x')],['Date',new Date(0)],['Map',new Map()],['array undefined',[undefined]],['sparse array',Array(1)]])test(`canonical JSON rejects ${label}`,()=>assert.throws(()=>canonicalJSON(value)));
test('canonical JSON rejects prototype keys, cycles and accessor records without invoking getters',()=>{
  for(const key of ['__proto__','constructor','prototype'])assert.throws(()=>canonicalJSON(JSON.parse(`{"${key}":1}`)));
  const cycle={};cycle.self=cycle;assert.throws(()=>canonicalJSON(cycle));
  let invoked=false;const record={get a(){invoked=true;return 1}};assert.throws(()=>canonicalJSON(record));assert.equal(invoked,false);
});
test('canonical JSON rejects hidden array entries and unsupported symbol keys instead of hashing ambiguous data',()=>{
  const extra=[1];extra.extra=2;assert.throws(()=>canonicalJSON(extra));
  const symbol={a:1,[Symbol('secret')]:2};assert.throws(()=>canonicalJSON(symbol));
});
