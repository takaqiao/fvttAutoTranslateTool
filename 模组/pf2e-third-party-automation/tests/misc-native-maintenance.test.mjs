import assert from 'node:assert/strict';
import test from 'node:test';
import {MODULE_ID,SOURCES} from '../scripts/rules.mjs';
import {applyReviewedRepairs,buildRepairPlan,repairReviewHTML,undoReviewedRepairs} from '../scripts/repairs.mjs';
import {createDeflectionRepair} from '../scripts/transcendent-deflection-repair.mjs';

function patch(document,changes){
 for(const [path,value] of Object.entries(changes)){
  const parts=path.split('.'),last=parts.pop();
  const parent=parts.reduce((at,key)=>at[key]??={},document);
  if(last.startsWith('-='))delete parent[last.slice(2)];
  else parent[last]=structuredClone(value);
 }
}
function legacy(){
 const items=new Map(),actor={items,flags:{},toObject:()=>({items:[...items.values()].map(item=>item.toObject())}),update:async changes=>patch(actor,changes)};
 function add(data){
  const item=structuredClone(data);item.id=item._id??'new-spell';item._id=item.id;
  item.toObject=()=>({name:item.name,_id:item.id,type:item.type,_stats:structuredClone(item._stats),system:structuredClone(item.system),flags:structuredClone(item.flags??{})});
  item.update=async changes=>patch(item,changes);items.set(item.id,item);return item;
 }
 actor.createEmbeddedDocuments=async(_type,data)=>data.map(add);
 const sword=add({_id:'sword',name:'圣天龙息巨剑',type:'weapon',_stats:{compendiumSource:'Compendium.pf2e-team-plus-magic.items.Item.xG5u93m95hjqPR4b'},system:{description:{value:'((@item.system.runes.striking + 2) * 2)'}}});
 add({_id:'feat',name:'剑气波',type:'feat',_stats:{compendiumSource:SOURCES.swordQiFeat},system:{}});
 const entry=add({_id:'entry',name:'修炼者聚能栏',type:'spellcastingEntry',system:{prepared:{value:'focus'},tradition:{value:'occult'},ability:{value:'wis'}}});
 const spell={name:'剑气波',type:'spell',uuid:SOURCES.swordQiSpell,toObject:()=>({type:'spell',name:'剑气波',system:{location:{}}})};
 return {actor,entry,sword,add,fromUuid:async()=>spell};
}
test('reviewed party migrations identify the spellcasting entry, created spell and changed fields',async()=>{
 const {actor,entry,sword,fromUuid}=legacy(),before=sword.system.description.value,plan=buildRepairPlan(actor.toObject());
 assert.match(repairReviewHTML(actor,plan),/修炼者聚能栏/);
 await applyReviewedRepairs(actor,{fromUuid,automatic:true});
 assert.equal(sword.system.description.value,before);assert.equal(actor.items.has('new-spell'),false);
 assert.match(await applyReviewedRepairs(actor,{fromUuid,review:JSON.stringify(plan)}),/新增 剑气波 → 修炼者聚能栏/);
 assert.equal(actor.items.get('new-spell').system.location.value,entry.id);assert.notEqual(sword.system.description.value,before);
 assert.match(repairReviewHTML(actor),/system.description.value · 可回滚/);
 assert.match(repairReviewHTML(actor),/new-spell.*手动删除/);
 await sword.update({'system.description.value':'GM later edit'});await assert.rejects(undoReviewedRepairs(actor),/再次编辑/);
 assert.equal(actor.flags[MODULE_ID]?.autoRepairDisabled,undefined);assert.equal(sword.system.description.value,'GM later edit');
 await sword.update({'system.description.value':sword.flags[MODULE_ID].repairBackup[0].after});await undoReviewedRepairs(actor);
 assert.equal(actor.flags[MODULE_ID].autoRepairDisabled,true);assert.equal(sword.system.description.value,before);
 assert.ok(actor.items.has('new-spell'));
});
test('a changed review or a new ambiguous spellcasting entry cannot import the spell',async()=>{
 const {actor,add,entry,fromUuid}=legacy(),plan=buildRepairPlan(actor.toObject());
 add({...entry.toObject(),_id:'other',name:'另一栏'});
 await assert.rejects(applyReviewedRepairs(actor,{fromUuid,review:JSON.stringify(plan)}),/待修项目已改变/);
 assert.equal(actor.items.has('new-spell'),false);
 actor.items.delete('other');
 await assert.rejects(applyReviewedRepairs(actor,{fromUuid:async()=>{add({...entry.toObject(),_id:'later'});return fromUuid();}}),/施法栏已改变/);
 assert.equal(actor.items.has('new-spell'),false);
});
test('ordinary Repair uses its native selector and restores the broken flag only above the threshold',async()=>{
 const handlers=new Map(),calls=[],gm={id:'gm',isGM:true},marked={id:'w',uuid:'Actor.hero.Item.w',type:'weapon',flags:{[MODULE_ID]:{transcendentDeflection:{broken:{nonce:'break'}}}},system:{hp:{value:4,max:16}}};
 const actor={items:new Map([['w',marked]]),testUserPermission:()=>true};marked.actor=actor;
 const actions={repair:async params=>{calls.push(params);return 'native';}},game={user:gm,users:{activeGM:gm},actors:new Map([['hero',actor]]),pf2e:{actions}};
 const repair=createDeflectionRepair({game}),release=repair.register({Hooks:{on:(n,f)=>{handlers.set(n,f);return f;},off:n=>handlers.delete(n)}});
 const unspecified={actors:[actor]},unrelated={item:{type:'armor'}};
 for(const req of [unspecified,unrelated,{item:marked}])assert.equal(await actions.repair(req),'native');
 assert.equal(calls[0],unspecified);assert.equal(calls[1],unrelated);assert.equal(calls.length,3);
 const update=handlers.get('preUpdateItem'),partial={'system.hp.value':8},restored={'system.hp.value':9},field=`flags.${MODULE_ID}.transcendentDeflection.broken`;
 update(marked,partial);assert.equal(partial[field],undefined);update(marked,restored);assert.equal(restored[field],null);
 assert.equal(restored['system.hp.value'],9);
 release();
});

test('an explicitly selected virtual-HP weapon unlocks once from its successful native Repair card',async()=>{
 const handlers=new Map(),writes=[],messages=new Map(),gm={id:'gm',isGM:true};
 const actor={id:'hero',uuid:'Actor.hero',skills:{crafting:{rank:2}},testUserPermission:()=>true};
 const weapon={type:'weapon',uuid:'Actor.hero.Item.sword',flags:{[MODULE_ID]:{transcendentDeflection:{broken:{nonce:'original'}}}},system:{hp:{value:0,max:0}}};
 weapon.update=async changes=>{writes.push(changes);patch(weapon,changes);};
 const card={id:'repair-card',author:gm,actor,speaker:{actor:actor.id},flags:{pf2e:{context:{type:'skill-check',options:['action:repair'],outcome:'success'}}},isCheckRoll:true,
  flavor:`<div class="pf2e chat-card" data-item-uuid="${weapon.uuid}"><button data-action="repair-item" data-repair="restore" data-repair-value="15">Restore</button></div>`,
  rolls:[{_evaluated:true,total:22,toJSON:()=>({evaluated:true,total:22})}]};
 card.updateSource=changes=>patch(card,changes);card.update=async changes=>patch(card,changes);
 const actions={repair:async()=>{
  handlers.get('preCreateChatMessage')(card,{},{},gm.id);messages.set(card.id,card);
  await handlers.get('createChatMessage')(card,{},gm.id);
 }};
 const game={user:gm,users:{activeGM:gm},messages,pf2e:{actions}},errors=[];
 const provider=createDeflectionRepair({game,fromUuid:async id=>id===actor.uuid?actor:id===weapon.uuid?weapon:null,onError:e=>errors.push(e.message)});
 const release=provider.register({Hooks:{on:(name,fn)=>{handlers.set(name,fn);return fn;},off:name=>handlers.delete(name)}});
 try{
  await actions.repair({actors:[actor],item:weapon});
  assert.equal(card.flags[MODULE_ID].deflectionRepair.state,'done');assert.deepEqual(errors,[]);
  assert.equal(await provider.processCard(card,gm),'repaired');
  assert.deepEqual(writes,[{[`flags.${MODULE_ID}.transcendentDeflection.broken`]:null}]);
 }finally{release();}
});
