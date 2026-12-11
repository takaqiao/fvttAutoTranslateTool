import test from 'node:test';
import assert from 'node:assert/strict';
import {BATTLE_MEDICINE_MACRO,createMedicNative,pinnedMedicTarget} from '../scripts/medic-native.mjs';
const M='pf2e-third-party-automation';
test('pinned actor scope reads native private fields and overrides locked selections without changing the actor',()=>{
 class Patient{#id='patient';get uuid(){return `Actor.${this.#id}`;}readId(){return this.#id;}}
 const actor=new Patient(),wrong={id:'wrong'},target={id:'target',actor};
 Object.defineProperty(actor,'getActiveTokens',{value:()=>[wrong],enumerable:true});
 const pinned=pinnedMedicTarget(target);
 assert.ok(pinned instanceof Patient);assert.equal(pinned.uuid,'Actor.patient');assert.equal(pinned.readId(),'patient');
 assert.deepEqual(pinned.getActiveTokens(true,true),[target]);assert.deepEqual(actor.getActiveTokens(),[wrong]);
 assert.equal('getActiveTokens'in pinned,true);assert.ok(Object.keys(pinned).includes('getActiveTokens'));
 assert.deepEqual(Object.getOwnPropertyDescriptor(pinned,'getActiveTokens').value(),[target]);
});
test('native Poison and First Aid receive exact actor/target, continuation and player variant',async()=>{
 const calls=[],actor={id:'healer',uuid:'Actor.healer'},patient={uuid:'Actor.patient'},target={uuid:'Scene.s.Token.t',actor:patient},healer={uuid:'Scene.s.Token.h',actor,object:{id:'h'}},user={id:'owner'},continuation={actorUuid:actor.uuid,cardId:'card',nonce:'nonce'};
 const game={user,messages:new Map(),pf2e:{actions:new Map(['treat-poison','administer-first-aid'].map(key=>[key,{use:async args=>{calls.push([key,args]);const roll={total:25,options:{degreeOfSuccess:2}},message={id:key,author:user,speaker:{actor:actor.id},rolls:[roll],flags:{pf2e:{context:{type:'skill-check',outcome:'success',options:args.rollOptions,target:{actor:patient.uuid,token:target.uuid}}}},async update(changes){this.flags[M]={medicNative:changes[`flags.${M}.medicNative`]};}};game.messages.set(message.id,message);return [{actor,roll,message}];}}]))}};
 const delegate=createMedicNative({game,choose:async()=> 'stabilize'});
 for(const branch of ['treat-poison','administer-first-aid']){const result=await delegate({actor,target,healer,user,branch,continuation,validate:()=>{}});assert.equal(result.checkId,branch);assert.equal(game.messages.get(branch).flags[M].medicNative.targetUuid,'Scene.s.Token.t');}
 assert.equal(calls.length,2);for(const [,args]of calls){assert.equal(args.actors[0].uuid,actor.uuid);assert.deepEqual(args.actors[0].getActiveTokens(),[healer]);assert.equal(args.target.uuid,patient.uuid);assert.deepEqual(args.target.getActiveTokens(),[target]);assert.deepEqual(args[M].metapowerContinuation,continuation);}
 assert.equal(calls[1][1].variant,'stabilize');
});

test('closing the First Aid method choice cancels before the native action',async()=>{
 const calls=[],asked=[],actor={id:'healer',uuid:'Actor.healer'},target={uuid:'Scene.s.Token.t',actor:{uuid:'Actor.patient'}},healer={uuid:'Scene.s.Token.h',actor},user={id:'owner'};
 const game={user,messages:new Map(),pf2e:{actions:new Map([['administer-first-aid',{use:async args=>{calls.push(args);return [];}}]])}};
 const delegate=createMedicNative({game,choose:async request=>{asked.push([request.title,request.prompt]);return null;}});
 const result=await delegate({actor,target,healer,user,branch:'administer-first-aid',continuation:{actorUuid:actor.uuid,cardId:'card',nonce:'nonce'},validate:()=>{}});
 assert.equal(result.status,'cancelled');assert.deepEqual(asked,[['急救','选择方式']]);assert.equal(calls.length,0);assert.equal(game.messages.size,0);
});

function workbench(){
 const actor={uuid:'Actor.healer'},healer={uuid:'Scene.s.Token.h',actor},target={uuid:'Scene.s.Token.p',actor:{uuid:'Actor.patient'}};
 const user={id:'player',targets:new Set([{document:target}])},canvas={tokens:{controlled:[{document:healer}]}};
 const calls=[],game={user,modules:new Map([['xdy-pf2e-workbench',{active:true}]])};
 const macro={uuid:BATTLE_MEDICINE_MACRO,canExecute:true,execute(...args){calls.push(args)}};
 const invoke=()=>createMedicNative({game,canvas,fromUuid:async uuid=>uuid===macro.uuid?macro:null})({actor,healer,target,user,branch:'battle-medicine',validate(){}});
 return {game,user,healer,target,macro,canvas,calls,invoke};
}

test('the original owner opens the public Workbench macro without overriding its canvas, dialog or dice',async()=>{
 const f=workbench();assert.deepEqual(await f.invoke(),{status:'handoff'});assert.deepEqual(f.calls,[[]]);
});
test('the public Workbench 7.7.6 medical macro is used after the compendium IDs changed',async()=>{
 const f=workbench();
 f.macro.uuid='Compendium.xdy-pf2e-workbench.asymonous-benefactor-macros.Macro.yM4uEoHRD36PjyBr';
 assert.deepEqual(await f.invoke(),{status:'handoff'});
 assert.deepEqual(f.calls,[[]]);
});
for(const [label,change] of Object.entries({
 'different healer':f=>f.canvas.tokens.controlled=[{document:f.target}],
 'different patient':f=>f.user.targets=new Set([{document:f.healer}]),
 'extra patient':f=>f.user.targets.add({document:f.healer}),
 'different user':f=>f.game.user={id:'gm'},
 'missing macro':f=>f.macro.uuid='other',
 'dependency disabled':f=>f.game.modules.clear(),
 'macro permission lost':f=>f.macro.canExecute=false
}))test(`Workbench respects the original selection and public macro permission: ${label}`,async()=>{
 const f=workbench();change(f);await assert.rejects(f.invoke);assert.equal(f.calls.length,0);
});
