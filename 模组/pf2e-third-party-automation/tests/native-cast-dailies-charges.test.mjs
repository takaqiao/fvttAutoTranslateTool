import test from 'node:test';
import assert from 'node:assert/strict';
import {createNativeCastEvents} from '../scripts/amp-cast-events.mjs';
import {MODULE_ID as ID} from '../scripts/rules.mjs';

const ENTRY='CONFIG.PF2E.Item.documentClasses.spellcastingEntry.prototype.';
const consumePath=ENTRY+'consume',castPath=ENTRY+'cast',DAILIES='pf2e-dailies';

function createHooks(){
 const handlers=new Map();let next=0;
 return {
  on(name,fn){const id=++next;handlers.set(id,{name,fn});return id},
  off(name,id){handlers.delete(id)},
  // Foundry's Hooks.call stops at, and returns false for, the first handler returning false.
  call(name,...args){for(const {name:hook,fn} of [...handlers.values()])if(hook===name&&fn(...args)===false)return false;return true},
 };
}
// libWrapper 1.13.5.1: equal type and priority run newest registration first; a
// wrapper that settles without calling wrapped reports every other package it
// skipped through libWrapper.ConflictDetected, and false from that hook ignores it.
function createLibWrapper(Hooks){
 const chains=new Map(),notified=[],ignored=[];
 return {notified,ignored,
  register(pkg,path,fn){chains.set(path,[{pkg,fn},...chains.get(path)??[]]);},
  unregister(pkg,path){chains.set(path,(chains.get(path)??[]).filter(w=>w.pkg!==pkg));},
  call(path,obj,original,...args){
   const list=chains.get(path)??[];
   const invoke=(index,callArgs)=>{
    const wrapper=list[index];if(!wrapper)return original.apply(obj,callArgs);
    let called=false;
    const settle=value=>{
     if(!called)for(const other of list.slice(index+1).filter(w=>w.pkg!==wrapper.pkg))(Hooks.call('libWrapper.ConflictDetected',wrapper.pkg,other.pkg,null,[path])===false?ignored:notified).push([wrapper.pkg,other.pkg]);
     return value;
    };
    const result=wrapper.fn.call(obj,(...nextArgs)=>{called=true;return invoke(index+1,nextArgs)},...callArgs);
    return typeof result?.then==='function'?result.then(settle):settle(result);
   };
   return invoke(0,args);
  },
 };
}

// pf2e-dailies 4.23.1 and 4.24.0, src/spellcasting.ts spellcastingEntryConsume (registered MIXED at init).
async function dailiesConsume(wrapped,spell,rank,slotIndex){
 const actor=this.actor;
 if(!actor.isOfType('npc','character')||!actor.spellcasting||this.system.prepared.value!=='charges')return wrapped(spell,rank,slotIndex);
 const charges=this.system.slots.slot1.value;
 if(charges<rank)return false;
 await this.update({'system.slots.slot1.value':charges-rank});
 return true;
}

function fixture({dailiesFirst=false}={}){
 const gm={id:'gm',active:true,targets:new Set()},docs=new Map(),calls={dailies:0,native:0};
 const game={user:gm,users:Object.assign(new Map([['gm',gm]]),{activeGM:gm}),actors:new Map(),messages:new Map(),time:{worldTime:1}};
 const Hooks=createHooks(),libWrapper=createLibWrapper(Hooks);
 const apply=(doc,changes)=>{for(const [path,value] of Object.entries(changes)){const keys=path.split('.'),last=keys.pop();keys.reduce((obj,key)=>obj[key]??={},doc)[last]=structuredClone(value);}return doc};
 const actor={id:'npc',uuid:'Actor.npc',type:'npc',flags:{},items:new Map(),spellcasting:{},isOfType:(...types)=>types.includes('npc'),testUserPermission:user=>user===gm};
 actor.update=(changes,options={})=>libWrapper.call('CONFIG.Actor.documentClass.prototype.update',actor,async c=>apply(actor,c),changes,options);
 const entry={id:'staff',uuid:'Actor.npc.Item.staff',type:'spellcastingEntry',actor,isPrepared:false,isSpontaneous:false,system:{prepared:{value:'charges'},slots:{slot1:{value:3,max:3}}}};
 entry.update=(changes,options={})=>libWrapper.call(ENTRY+'update',entry,async c=>apply(entry,c),changes,options);
 entry.consume=(...args)=>libWrapper.call(consumePath,entry,async()=>{calls.native++;return true},...args);
 const spell={id:'bolt',uuid:'Actor.npc.Item.bolt',type:'spell',actor,rank:2,sourceId:'Compendium.test.spells.Item.bolt',spellcasting:entry,system:{location:{value:entry.id},cast:{focusPoints:0},time:{value:'2'}}};
 for(const doc of [actor,entry,spell]){docs.set(doc.uuid,doc);if(doc!==actor)actor.items.set(doc.id,doc);}
 game.actors.set(actor.id,actor);
 const casts=createNativeCastEvents({game,fromUuid:async uuid=>docs.get(uuid)});
 casts.addActorMatcher(candidate=>candidate===actor);
 const register=()=>casts.register({libWrapper,Hooks});
 const addDailies=()=>libWrapper.register(DAILIES,consumePath,async function(wrapped,...args){calls.dailies++;return dailiesConsume.call(this,wrapped,...args)},'MIXED');
 // Dailies registers at init and TPA at ready, so by default TPA runs first.
 let unregister;
 if(dailiesFirst){unregister=register();addDailies();}else{addDailies();unregister=register();}
 // PF2e's SpellcastingEntryPF2e#cast: consume decides whether the cast goes on.
 const nativeCast=async function(item,options){return options.consume===false||item.atWill||await this.consume(item,options.rank??item.rank,options.slotId)};
 const cast=()=>libWrapper.call(castPath,entry,nativeCast,spell,{rank:2,slotId:NaN});
 return {game,actor,entry,spell,libWrapper,Hooks,calls,cast,unregister,receipts:()=>actor.flags[ID]?.nativeCasts??[]};
}

test('a managed cast from a Dailies Charges entry spends its charges once, on the main GM re-entry of the consume chain',async()=>{
 const f=fixture();
 assert.equal(await f.cast(),true);
 assert.equal(f.entry.system.slots.slot1.value,1,'two charges for a 2nd-rank spell');
 assert.deepEqual(f.calls,{dailies:1,native:0});
 assert.deepEqual(f.receipts().map(r=>[r.state,r.rank,r.entryUuid]),[['used',2,f.entry.uuid]]);
 assert.deepEqual(f.libWrapper.notified,[],'the hand-off to the GM is not reported as a conflict');
 assert.deepEqual(f.libWrapper.ignored,[[ID,DAILIES]]);
});

test('only the hand-off of consume to the main GM is exempt from the libWrapper conflict report',async()=>{
 const f=fixture({dailiesFirst:true});
 assert.equal(await f.cast(),true);
 assert.equal(f.entry.system.slots.slot1.value,1);assert.deepEqual(f.calls,{dailies:1,native:0});
 assert.deepEqual(f.libWrapper.notified,[[DAILIES,ID]],'Dailies running first and skipping TPA is still reported');
 for(const args of [[ID,'other-module',null,[consumePath]],[ID,DAILIES,null,[castPath]],[DAILIES,ID,null,[consumePath]]])assert.equal(f.Hooks.call('libWrapper.ConflictDetected',...args),true,args.join(' '));
 assert.equal(f.Hooks.call('libWrapper.ConflictDetected',ID,DAILIES,null,[consumePath]),false);
 f.unregister();
 assert.equal(f.Hooks.call('libWrapper.ConflictDetected',ID,DAILIES,null,[consumePath]),true,'unregistering removes the exemption');
});
