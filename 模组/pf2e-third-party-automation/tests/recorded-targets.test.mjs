import test from 'node:test';
import assert from 'node:assert/strict';
import {resolveMessageTargets} from '../scripts/native-context.mjs';
import {MODULE_ID} from '../scripts/rules.mjs';

const a={documentName:'Token',uuid:'Scene.s.Token.a',actor:{}};
const b={documentName:'Token',uuid:'Scene.s.Token.b',actor:{}};
const fromUuid=async uuid=>[a,b].find(token=>token.uuid===uuid);
const saved=targets=>({getFlag(){},flags:{'pf2e-toolbelt':{targetHelper:{targets}}}});
const withTargets=getMessageTargets=>({fromUuid,game:{toolbelt:{api:{targetHelper:{getMessageTargets}}}}});

test('recorded targets use the public Toolbelt documents and respect an explicit empty result',async()=>{
 const message=saved([a.uuid]);
 assert.deepEqual(await resolveMessageTargets(message,withTargets(()=>[b,b])),[b]);
 assert.deepEqual(await resolveMessageTargets(message,withTargets(()=>[])),[]);
 assert.deepEqual(await resolveMessageTargets(message,withTargets(()=>undefined)),[]);
});
test('native and initiating player targets take priority and older cards work without Toolbelt',async()=>{
 const message=saved([a.uuid]);
 assert.deepEqual(await resolveMessageTargets(message,{fromUuid,game:{}}),[a]);
 message.flags[MODULE_ID]={usageInput:{targetUuids:[]}};
 assert.deepEqual(await resolveMessageTargets(message,withTargets(()=>[a])),[]);
 message.flags.pf2e={context:{target:{token:b.uuid}}};
 assert.deepEqual(await resolveMessageTargets(message,withTargets(()=>[a])),[b]);
});
