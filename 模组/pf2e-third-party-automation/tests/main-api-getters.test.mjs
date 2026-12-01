import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const source=fs.readFileSync(new URL('../scripts/main.mjs',import.meta.url),'utf8');

test('every getter on the full-mode module API can be read',()=>{
 const start=source.indexOf('game.modules.get(MODULE_ID).api={'),ending='\n };',end=source.indexOf(ending,start)+ending.length;
 assert.ok(start>0&&end>start);assert.equal(source.indexOf('game.modules.get(MODULE_ID).api={',start+1),-1);
 // Any value stands in for the providers. A name main.mjs never declares is
 // left out, so a getter that reads one throws ReferenceError as it does in Foundry.
 const any=new Proxy(function(){},{get:(_target,key)=>key==='then'?undefined:any,apply:()=>any});
 const module={version:'test'},game={modules:{get:id=>id==='pf2e-third-party-automation'?module:undefined}};
 const names=['open','request','maintenance','campaign','cycleRollAvailable','voltage','electricity','electricityBasic','metapower','fromUuid','shieldAdapter',
  'patreonInitiativeCompatibility','registerPatreonCompatibility','treatmentDiagnostic','defensiveAdvance','glimpse','roaring'];
 vm.runInContext(source.slice(start,end),vm.createContext({game,MODULE_ID:'pf2e-third-party-automation',...Object.fromEntries(names.map(name=>[name,any]))}));
 const read=(object,path)=>{
  for(const [key,descriptor] of Object.entries(Object.getOwnPropertyDescriptors(object))){
   if(descriptor.get)assert.doesNotThrow(()=>object[key],`${path}.${key}`);
   else if(typeof descriptor.value==='object'&&descriptor.value)read(descriptor.value,`${path}.${key}`);
  }
 };
 read(module.api,'api');
});
