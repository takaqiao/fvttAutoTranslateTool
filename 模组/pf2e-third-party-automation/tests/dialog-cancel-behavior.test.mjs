import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {MODULE_ID} from '../scripts/rules.mjs';
import {createMedicActions} from '../scripts/medic-actions.mjs';
import {MEDIC_SOURCES} from '../scripts/medic-rules.mjs';
import {createRoaringSustain} from '../scripts/roaring-sustain.mjs';
import {createPilgrimShift} from '../scripts/sog-pilgrim-shift.mjs';

const source=readFileSync(join(process.env.FOUNDRY_NATIVE_APP_ROOT,'client/applications/api/dialog.mjs'),'utf8');
const method=source.match(/^  async _onSubmit\(target, event\) \{[\s\S]*?^  \}/m)?.[0];
assert.ok(method,'Foundry DialogV2._onSubmit');
const submit=new Function('return ({'+method+'})._onSubmit')();

function click(t,action){
 const results=[],previous=globalThis.foundry;
 const wait=async({buttons})=>{
  const options={buttons:Object.fromEntries(buttons.map(b=>[b.action,b])),form:{closeOnSubmit:false},submit:r=>results.push(r)};
  assert.ok(options.buttons[action]);
  await submit.call({options,element:{querySelector:()=>({})}},{dataset:{action}},{preventDefault(){}});
  return results.at(-1);
 };
 globalThis.foundry={applications:{api:{DialogV2:{wait}}}};
 t.after(()=>{globalThis.foundry=previous});
 return results;
}

test('cancelling the GM medical facts records a pre-roll cancellation without charging actions',async t=>{
 const results=click(t,'cancel'),gm={id:'gm',isGM:true,active:true};
 const users=Object.assign(new Map([[gm.id,gm]]),{activeGM:gm});
 const actor={id:'healer',uuid:'Actor.healer',items:new Map(),testUserPermission:()=>true};
 const feat={id:'feat',uuid:'Actor.healer.Item.feat',type:'feat',sourceId:MEDIC_SOURCES.treatCondition,actor};
 actor.items.set(feat.id,feat);actor.items.set('kit',{type:'equipment',sourceId:MEDIC_SOURCES.toolkit,system:{quantity:1,equipped:{carryType:'held'}}});
 const scene={id:'s',tokens:new Map()},token=(id,actor)=>({documentName:'Token',id,uuid:'Scene.s.Token.'+id,parent:scene,actor});
 const condition={id:'c',type:'condition',slug:'clumsy',value:2};
 const healer=token('healer',actor),target=token('patient',{uuid:'Actor.patient',items:new Map([['c',condition]])});
 scene.tokens.set(healer.id,healer);scene.tokens.set(target.id,target);
 const message={id:'card',author:gm,speaker:{actor:actor.id,scene:scene.id,token:healer.id},flags:{pf2e:{origin:{uuid:feat.uuid}},[MODULE_ID]:{usageInput:{actualUse:true,targetUuids:[target.uuid]},medicInput:{nonce:'one'}}},
  async update(patch){this.flags[MODULE_ID].medic=patch['flags.'+MODULE_ID+'.medic']}};
 const game={user:gm,users,messages:new Map([[message.id,message]]),scenes:new Map([[scene.id,scene]])};
 const api=createMedicActions({game,fromUuid:async uuid=>[healer,target].find(t=>t.uuid===uuid),rollCheck:assert.fail,commitActivity:assert.fail});
 const outcome=await api.executeUsage({actor,item:feat,message,user:gm,action:'medic:treat-condition'});
 assert.deepEqual(results,[false]);assert.match(outcome.result,/已取消施治/);
 assert.equal(outcome.status,'cancelled');assert.equal(message.flags[MODULE_ID].medic.cost,0);assert.equal(condition.value,2);
});

test('cancelling the sustain source leaves prior uses intact and does not enter the native action',async t=>{
 const results=click(t,'cancel'),user={id:'caster'},actor={uuid:'Actor.caster'},action={slug:'sustain',cost:1,traits:['concentrate']};
 const game={user,world:{id:'bob-2'},system:{id:'pf2e'},pf2e:{actions:new Map([['sustain',action]])}};
 const prior={id:'earlier'},state={sourceNonce:'src',source:{casterActorUuid:actor.uuid,targetTokenUuid:'Scene.s.Token.target'},status:'active',sustainUses:{earlier:prior}};
 let observe;
 const provider={listSources:()=>[{record:{state}}],lookupSource:assert.fail,applyLifecycleEvent:assert.fail};
 const actionEvents={addMiddleware(fn){observe=fn;return ()=>{}},register(){}};
 const api=createRoaringSustain({game,fromUuid:async()=>({name:'Target'}),provider,actionEvents});
 api.register({Hooks:{on:()=>1,off(){}},socket:{register(){}}});t.after(api.cleanup);
 const value=await observe({action,slug:'sustain',variant:{...action},actors:[actor],user,params:{}},assert.fail);
 assert.deepEqual(results,[false]);assert.equal(value,undefined);assert.deepEqual(state.sustainUses,{earlier:prior});
});

test('cancelling a weapon form leaves the branch and its previous form backup untouched',async t=>{
 const results=click(t,'cancel'),actor={id:'a',items:new Map()},key='branch-of-the-great-sugi';
 const backup={formUuid:'previous'},item={id:'branch',type:'weapon',actor,flags:{world:{sogWontonNativeAutomation:{key},sogB2Ch2Resources:{originalSlug:key,fileSha256:'a'.repeat(64)}},[MODULE_ID]:{sogPilgrim:{shiftBackup:backup}}},
  system:{equipped:{carryType:'held',handsHeld:1}},toObject(){return {system:this.system}},update:assert.fail};
 const sword={_id:'sword',type:'weapon',name:'Sword',system:{slug:'sword',baseItem:'sword',category:'martial',level:{value:0},usage:{value:'held-in-one-hand'},traits:{value:[]},damage:{dice:1,die:'d8',damageType:'slashing'}}};
 actor.items.set(item.id,item);
 const api=createPilgrimShift({game:{actors:new Map([[actor.id,actor]]),packs:new Map([['pf2e.equipment-srd',{getIndex:async()=>[sword]}]])},fromUuid:assert.fail});
 assert.equal(await api.select(item),null);assert.deepEqual(results,[false]);assert.equal(item.flags[MODULE_ID].sogPilgrim.shiftBackup,backup);
});
