import test from 'node:test';
import assert from 'node:assert/strict';
import {METAPOWER_SOURCES} from '../scripts/metapower/rules.mjs';
let api={};try{api=await import('../scripts/metapower/provider.mjs')}catch(e){if(e.code!=='ERR_MODULE_NOT_FOUND')throw e}
const ID='pf2e-third-party-automation';
test('idle metapower owners use ordinary native actions without a coordinator or state clone',async()=>{
 const actor={type:'character',items:new Map([['w',{sourceId:METAPOWER_SOURCES.widen}]]),flags:{[ID]:{metapower:{receipts:{old:{status:'committed',delivery:{status:'done'}}}}}}};
 const p=api.createMetapowerProvider({game:{user:{targets:new Set()},users:{}},fromUuid:async()=>null});let called=0;
 const result=await p.observe({actor,item:{sourceId:'Compendium.pf2e.actionspf2e.Item.ordinary'}},async()=>{called++;return 'native-result'});
 assert.equal(result,'native-result');assert.equal(called,1);
});
test('managed powers, armed next actions and unresolved delivery retain metapower admission',()=>{
 const actor={flags:{[ID]:{metapower:{receipts:{}}}}};
 assert.equal(api.needsMetapowerObservation({actor}),false);
 assert.equal(api.needsMetapowerObservation({actor,item:{sourceId:METAPOWER_SOURCES.widen}}),true);
 assert.equal(api.needsMetapowerObservation({actor,item:{sourceId:'Compendium.battlezoo-eldamon-pf2e.powers.Item.hQOa1yaP9C6wajNn'}}),true);
 assert.equal(api.needsMetapowerObservation({actor,item:{sourceId:'Compendium.battlezoo-eldamon-pf2e.eldamon-features.Item.naawsnBug9EOpzfN'}}),true,'native Refresh must retain its committed result delivery');
 assert.equal(api.needsMetapowerObservation({actor,item:{sourceId:'custom'}},()=>true),true);
 for(const state of [{armed:{nonce:'armed'}},{pending:'unfinished'},{receipts:{n:{delivery:{status:'pending'}}}}]){
  actor.flags[ID].metapower=state;assert.equal(api.needsMetapowerObservation({actor}),true);
 }
});

test('actual reaction Use does not ask again to confirm range or target eligibility',async t=>{
 const priorConfig=globalThis.CONFIG,priorFoundry=globalThis.foundry;t.after(()=>{globalThis.CONFIG=priorConfig;globalThis.foundry=priorFoundry});
 globalThis.CONFIG={Actor:{sheetClasses:{character:{}}},Dice:{rolls:[class DamageRoll{}]}};
 const questions=[];globalThis.foundry={applications:{api:{DialogV2:{wait:async question=>{questions.push(question);return 18}}}}};
 for(const withMetapower of [true,false])for(const [id,chain]of [['geZCat82IOuShmmk',false],['fzV5Ly3a9nEsfcAJ',true]]){
  const gm={id:'gm'},user={id:'player',targets:new Set()},users=new Map([[gm.id,gm],[user.id,user]]);users.activeGM=gm;
  const actor={id:'a',uuid:'Actor.a',type:'character',level:1,items:new Map([['w',{sourceId:METAPOWER_SOURCES.widen}]]),flags:{}};
  if(!withMetapower)actor.items.delete('w');
  const item={id:'reaction',uuid:'Actor.a.Item.reaction',name:'Reaction',actor,type:'action',sourceId:`Compendium.battlezoo-eldamon-pf2e.powers.Item.${id}`,system:{traits:{value:['electricity']}}};actor.items.set(item.id,item);
  const game={user,users,actors:new Map([[actor.id,actor]]),scenes:new Map(),messages:new Map(),modules:new Map(),pf2e:{actions:new Map()}},requests=[];
  const p=api.createMetapowerProvider({game,fromUuid:async()=>null,selectChoice:async({choices})=>choices[0].value});
  p.register({Hooks:{on:()=>1,off(){}},libWrapper:{register(){}},socket:{register(){},executeAsUser:async(name,_id,payload)=>{requests.push({name,payload});return {ok:true,value:{...payload,status:'started',nativeStartAuthorized:true}}}}});
  const before=questions.length;assert.equal(await p.observe({actor,item},async()=> 'native'),'native');
  assert.equal(questions.length-before,chain?1:0);assert.equal(requests[0].payload.selection.triggerConfirmed,true);
  if(chain){assert.equal(requests[0].payload.selection.triggerDamage,18);assert.equal(requests[0].payload.selection.eligibleTargetConfirmed,true);assert.doesNotMatch(questions.at(-1).content,/30尺|符合|资格|确认/);}
 }
});
test('target coefficient uses bound immutable source card and creature traits only before native IWR',async()=>{
 const snapshot={kind:'siphoning',siphon:{applies:true},disruptive:true,associatedTraits:['electricity'],actorUuid:'Actor.a',itemUuid:'Actor.a.Item.i'},receipt={nonce:'n',status:'committed',messageUuid:'ChatMessage.c',snapshot};
 const actor={uuid:'Actor.a',flags:{[ID]:{metapower:{receipts:{n:receipt}}}}};
 const card={id:'c',uuid:'ChatMessage.c',flags:{[ID]:{metapowerUse:{nonce:'n',actorUuid:actor.uuid,itemUuid:snapshot.itemUuid}},pf2e:{origin:{uuid:snapshot.itemUuid}}}};
 const game={messages:new Map([['c',card]])},p=api.createMetapowerProvider({game,fromUuid:async()=>actor});
 const multipliers=[],proof={actorUuid:actor.uuid,cardId:'c',nonce:'n'},damage={options:{[ID]:{metapowerDamage:proof}},alter(m){multipliers.push(m);return {scaled:m}}};
 const full=await p.beforeDamage({traits:new Set(['electricity'])},{damage});assert.equal(full.params.damage,damage);
 const half=await p.beforeDamage({traits:new Set(['humanoid']),system:{attributes:{immunities:[{type:'electricity'}]}}},{damage});assert.equal(half.params.damage.scaled,.5);assert.deepEqual(multipliers,[.5]);
 card.flags.pf2e.origin.uuid='forged';await assert.rejects(p.beforeDamage({traits:new Set()},{damage}),/来源|绑定/);
});
test('retained discharge degree downgrade augments native save arithmetic and preserves other adjustments',()=>{
 const context={type:'saving-throw',dosAdjustments:[{adjustments:{success:{label:'native',amount:1}}}]};
 const result=api.adjustMetapowerCheckContext({saveDowngrade:1},context);
 assert.equal(result.dosAdjustments[0],context.dosAdjustments[0]);assert.deepEqual(result.dosAdjustments[1].adjustments.all,{label:'报复电击 · 放电',amount:-1});
 assert.equal(context.dosAdjustments.length,1);assert.equal(api.adjustMetapowerCheckContext({saveDowngrade:1},{type:'attack-roll'}).dosAdjustments,undefined);
});
test('Electric Shot half-failure application is confined to its bound recipient through native alter',async()=>{
 const snapshot={powerId:'electric-shot',itemUuid:'Actor.a.Item.i'},actor={uuid:'Actor.a',flags:{[ID]:{metapower:{receipts:{n:{status:'committed',messageUuid:'ChatMessage.c',snapshot,selection:{targetUuids:['Scene.s.Token.t']}}}}}}},card={uuid:'ChatMessage.c',flags:{[ID]:{metapowerUse:{nonce:'n'}},pf2e:{origin:{uuid:snapshot.itemUuid}}}};
 const proof={actorUuid:actor.uuid,cardId:'c',nonce:'n',targetActorUuid:'Actor.target',targetTokenUuid:'Scene.s.Token.t'},token={uuid:'Scene.s.Token.t',actor:{uuid:'Actor.target'}},damage={options:{[ID]:{metapowerShotFailure:proof}}},p=api.createMetapowerProvider({game:{messages:new Map([['c',card]])},fromUuid:async uuid=>uuid===token.uuid?token:actor});
 assert.equal(await p.beforeDamage({uuid:'Actor.target'},{damage,token}),null);await assert.rejects(p.beforeDamage({uuid:'Actor.other'},{damage,token}),/目标/);
 actor.flags[ID].metapower.receipts.n.selection.targetUuids=['Scene.s.Token.other'];await assert.rejects(p.beforeDamage({uuid:'Actor.target'},{damage,token}),/目标/);
 const altered=api.preserveMetapowerOnAlter(damage,{options:{}});assert.deepEqual(altered.options[ID].metapowerShotFailure,proof);assert.notEqual(altered.options[ID].metapowerShotFailure,proof);
});
test('GM resumes durable downstream delivery for an offline original owner without replaying settled effects',async()=>{
 const gm={id:'gm'},owner={id:'owner',active:false},users=new Map([[gm.id,gm],[owner.id,owner]]);users.activeGM=gm;
 const receipt={nonce:'n',actorUuid:'Actor.a',userId:owner.id,status:'committed',messageUuid:'ChatMessage.c',delivery:{status:'pending',attempts:0}},actor={uuid:'Actor.a',id:'a',flags:{[ID]:{metapower:{receipts:{n:receipt}}}},testUserPermission:u=>u===gm||u===owner,async update(data){this.flags[ID].metapower=structuredClone(data[`flags.${ID}.metapower`])}},message={uuid:'ChatMessage.c',speaker:{actor:'a'},flags:{[ID]:{metapowerUse:{nonce:'n'}}},async update(){}};
 const errors=[],effects=new Set();let calls=0;
 const p=api.createMetapowerProvider({game:{user:gm,users,actors:new Map([[actor.id,actor]]),messages:new Map([['c',message]])},fromUuid:async uuid=>uuid===actor.uuid?actor:message,onError:error=>errors.push(error.message),onCommittedChannel:async({receipt:r,user})=>{assert.equal(user,owner);calls++;effects.add(r.nonce);if(calls===1)throw Error('interrupted after native resource write')}});
 const payload={actorUuid:actor.uuid,nonce:'n'};await Promise.all([p.deliverCommitted(payload),p.deliverCommitted(payload)]);assert.equal(calls,1);assert.equal(actor.flags[ID].metapower.receipts.n.delivery.status,'pending');
 await p.deliverCommitted(payload);await p.deliverCommitted(payload);assert.equal(calls,2);assert.equal(effects.size,1);assert.equal(actor.flags[ID].metapower.receipts.n.delivery.status,'done');assert.equal(errors.length,1);
});
for(const isGM of [false,true])test(`metapower registration ${isGM?'leaves the active GM index to its first read':'reads no actors on a player client'}`,async t=>{
 const priorConfig=globalThis.CONFIG;t.after(()=>{globalThis.CONFIG=priorConfig});globalThis.CONFIG={Actor:{sheetClasses:{character:{}}},Dice:{rolls:[class DamageRoll{}]}};
 const gm={id:'gm'},player={id:'player',targets:new Set()},users=new Map([[gm.id,gm],[player.id,player]]);users.activeGM=gm;
 const actors=new Map([['a',{id:'a',uuid:'Actor.a',items:new Map(),flags:{}}]]),values=actors.values.bind(actors);let scans=0;actors.values=()=>{scans++;return values()};
 const game={user:isGM?gm:player,users,actors,scenes:new Map(),messages:new Map(),modules:new Map(),pf2e:{actions:new Map()}};
 api.createMetapowerProvider({game,fromUuid:async()=>null}).register({Hooks:{on:()=>1,off(){}},libWrapper:{register(){}},socket:{register(){}}});
 assert.equal(scans,0);await new Promise(resolve=>setImmediate(resolve));assert.equal(scans,isGM?1:0);
});
