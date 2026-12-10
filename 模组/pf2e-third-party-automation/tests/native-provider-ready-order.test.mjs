import test from 'node:test';
import assert from 'node:assert/strict';
import {createNativeIWRLoader} from '../scripts/native-iwr-loader.mjs';

test('ready downloads only the PF2e source when a real consumer appears, and mismatched bytes cannot enable native reactions',async t=>{
 const original=globalThis.fetch,requests=[],hooks=new Map(),actor={items:[]},game={actors:[actor],system:{id:'pf2e',version:'8.7.2'},modules:new Map([['pf2e-toolbelt',{active:true}]])};
 t.after(()=>{globalThis.fetch=original});
 globalThis.fetch=async(url,options)=>{requests.push(url);assert.equal(options.cache,'force-cache');assert.ok(options.signal instanceof AbortSignal);return {ok:true,arrayBuffer:async()=>Uint8Array.of(1,2,3).buffer}};
 const digest='0'.repeat(64),bridge=Object.freeze({version:'8.7.2',sourceSHA256:digest,protocol:'pf2e-third-party-automation:iwr:2',sourceContract:'pf2e-apply-damage:shape:1',methodSHA256:digest,applyDamage(){}});
 const loader=createNativeIWRLoader({game,getNativeBridge:()=>bridge,Hooks:{on:(name,fn)=>hooks.set(name,fn)}});
 await loader.start();assert.deepEqual(requests,[]);
 const feat={type:'feat',sourceId:'Compendium.pf2e.feats-srd.Item.WglDQlEtHnZ2eFhW',actor};
 actor.items.push(feat);hooks.get('createItem')(feat);
 await loader.beforeDamage(actor,{});
 assert.deepEqual(requests,['systems/pf2e/pf2e.mjs']);assert.equal(loader.proof.ready,false);assert.equal(loader.proof.reason,'verification-error');
});
