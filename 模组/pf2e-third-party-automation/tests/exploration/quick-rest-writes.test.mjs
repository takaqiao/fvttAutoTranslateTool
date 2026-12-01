import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createQuickRest} from '../../scripts/exploration/quick-rest.mjs';
import {createHpPools} from '../../scripts/exploration/hp-pool.mjs';
import {TREAT_WOUNDS_IMMUNITY} from '../../scripts/salubrious-kiss-rules.mjs';

const hp='system.attributes.hp.value',focus='system.resources.focus.value';

function encounter() {
 const actors=new Map(),messages=new Map(),calls=[],hooks={};
 const gm={id:'gm',isGM:true},users=new Map([[gm.id,gm]]);
 users.activeGM=gm;
 const game={user:gm,users,actors,messages,system:{id:'pf2e'},time:{worldTime:0,
  async advance(seconds){calls.push(['time',seconds]);return this.worldTime+=seconds}}};
 function save(actor,patch){
  if(hp in patch)actor.system.attributes.hp.value=patch[hp];
  if(focus in patch)actor.system.resources.focus.value=patch[focus];
  return actor;
 }
 actors.documentClass={async updateDocuments(patches,options){
  assert.equal(this,actors.documentClass);
  assert.deepEqual(options,{render:false});
  calls.push(['batch',patches]);
  if(hooks.batch)return hooks.batch(patches,save);
  return patches.map(patch=>save(actors.get(patch._id),patch)).reverse();
 }};
 function member(id,health=20,maxFocus=1){
  const actor={id,uuid:'Actor.'+id,name:id,type:'character',isOwner:true,modeOfBeing:'living',items:[],
   system:{attributes:{hp:{value:health,max:20}},resources:{focus:{value:0,max:maxFocus}}},
   hasCondition(slug){return slug==='wounded'&&this.wounded===true},
   async update(patch){calls.push(['single',id]);save(this,patch);hooks.afterWrite?.();return this},
   async createEmbeddedDocuments(type,records){calls.push(['create',id]);this.items.push(...records);return records},
   async decreaseCondition(){calls.push(['remove',id]);this.wounded=false}};
  actors.set(id,actor);
  return actor;
 }
 const medic=member('Medic',20,0),a=member('A',8),b=member('B');
 medic.getStatistic=skill=>skill==='medicine'?{rank:1,mod:12}:null;
 medic.items.push({type:'equipment',sourceId:'Compendium.pf2e.equipment-srd.Item.s1vB3HdXjMigYAnY',
  system:{quantity:1,equipped:{carryType:'held'}}});
 a.wounded=true;
 actors.party={members:[medic,a,b]};
 const chat={async create(data){
  const card={...data,id:'card'+(messages.size+1)};
  messages.set(card.id,card);return card;
 }};
 const fromUuid=async uuid=>uuid===TREAT_WOUNDS_IMMUNITY?{type:'effect',toObject:()=>({type:'effect',system:{}})}:
  [...actors.values()].find(actor=>actor.uuid===uuid);
 const quick=createQuickRest({game,fromUuid,ChatMessage:chat,hpPools:createHpPools({game}),
  random:()=>.5});
 const submit=(selection=actors.party.members)=>quick.submit({actorUUIDs:selection.map(actor=>actor.uuid),minutes:10});
 return {actors,messages,game,hooks,calls,member,medic,a,b,quick,submit};
}

test('selected world actors save HP and focus in one batch, then apply native immunity, wounded and time',async()=>{
 const f=encounter();
 const result=await f.submit();
 assert.equal(result.status,'complete');
 assert.deepEqual(f.calls,[
  ['batch',[{_id:'A',[hp]:18,[focus]:1},{_id:'B',[focus]:1}]],
  ['create','A'],['remove','A'],['time',600],
 ]);
 assert.deepEqual(result.actors.map(r=>[r.actorUUID,r.hpAfter,r.focusAfter]),[['Actor.Medic',20,0],['Actor.A',18,1],['Actor.B',20,1]]);
});

test('an interrupted focus-only batch puts each outcome and the clock on the first screen once',async()=>{
 const f=encounter();
 f.a.system.attributes.hp.value=20;f.a.attributes={immunities:[{type:'healing'}]};
 f.hooks.batch=(patches,save)=>[save(f.b,patches.find(p=>p._id==='B'))];
 const result=await f.submit([f.a,f.b]),first=result.summaryHTML.split('<details>')[0];
 assert.equal(result.status,'partial');assert.equal(result.elapsedSeconds,0);
 assert.equal(first.match(/A/g)?.length,1);assert.equal(first.match(/B/g)?.length,1);
 assert.match(first,/B[^<]*聚能[^<]*0 → 1[^<]*已恢复/);
 assert.match(first,/A[^<]*聚能 0 \/ 1[^<]*没确认是否写入（请求 1）/);
 assert.match(first,/角色表[^<]*快速休息/);
 assert.doesNotMatch(first,/治疗免疫|当前聚能|未得到确认/);
 assert.match(result.summaryHTML,/<details><summary>写入与读回[^]*未得到确认[^]*当前聚能/);
 assert.deepEqual(f.calls.map(([kind])=>kind),['batch']);
});

for(const failure of ['one skipped','wrong field','empty array','missing response','lost response']){
 test(`a batch with ${failure} reports each acknowledgement and permits a fresh rest`,async()=>{
  const f=encounter();
  f.hooks.batch=([first,second],save)=>{
   if(failure==='empty array')return [];
   if(failure==='missing response')return;
   const confirmed=save(f.b,second);
   if(failure==='lost response')throw Error('lost batch response');
   if(failure==='wrong field')return [save(f.a,{...first,[hp]:9}),confirmed];
   return [confirmed];
  };
  const result=await f.submit();
  assert.equal(result.status,'partial');
  assert.deepEqual([result.requestedSeconds,result.elapsedSeconds,f.game.time.worldTime],[0,0,0]);
  const card=f.messages.get(result.messageId);
  assert.match(card.content,/已发送，没确认是否写入：A 的HP → 18、聚能 → 1/);
  const confirmed=['one skipped','wrong field'].includes(failure);
  assert.ok(card.content.includes(`${confirmed?'已确认':'已发送，没确认是否写入'}：B 的聚能 → 1`));
  if(failure==='lost response')assert.match(card.content,/B 的聚能 → 1（当前聚能 1）/);
  assert.match(card.content,/未发送：A 的治疗伤势免疫/);
  assert.match(card.content,/未发送：移除A的受伤状态/);
  assert.deepEqual(f.calls.map(([kind])=>kind),['batch']);
  delete f.hooks.batch;
  const next=await f.submit();
  assert.equal(next.status,'complete');assert.equal(next.actors[1].hpBefore,result.actors[1].hpAfter);
  assert.equal(next.actors[2].focusBefore,result.actors[2].focusAfter);
  assert.equal(f.calls.filter(([kind])=>kind==='time').length,1);
 });
}

for(const missing of ['clock','actor update','owner','update permission','immunity','wounded']){
 test(`missing ${missing} is detected before HP, focus, effects or time are changed`,async()=>{
  const f=encounter();
  if(missing==='clock')delete f.game.time.advance;
  if(missing==='actor update')delete f.b.update;
  if(missing==='owner')f.b.isOwner=false;
  if(missing==='update permission')f.b.canUserModify=()=>false;
  if(missing==='immunity')delete f.a.createEmbeddedDocuments;
  if(missing==='wounded')delete f.a.decreaseCondition;
  await assert.rejects(f.submit(),/世界时钟|无法更新|更新权限/);
  assert.deepEqual(f.calls,[]);
  assert.equal(f.messages.size,0);
  assert.deepEqual([f.a.system.attributes.hp.value,f.b.system.resources.focus.value,f.a.wounded,f.game.time.worldTime],[8,0,true,0]);
 });
}

test('a submit reads the renamed member and treatment ability after preview',async()=>{
 const f=encounter();
 f.a.class={slug:'psychic'};
 const preview=await f.quick.describe();
 assert.equal(preview.actors[1].name,'A');
 f.a.name='新名';f.medic.getStatistic=()=>null;
 const result=await f.submit();
 assert.equal(result.status,'complete');
 assert.equal(result.actors[1].name,'新名');assert.equal(result.actors[1].hpAfter,8);
 const card=f.messages.get(result.messageId).content;
 assert.match(card,/新名：再聚能按/);
 assert.doesNotMatch(card,/A：再聚能按/);
 assert.deepEqual(f.calls.map(([kind])=>kind),['batch','time']);
});

test('an outside tick during the batch retains all acknowledgements and stops effects and rest time',async()=>{
 const f=encounter();
 f.hooks.batch=(patches,save)=>{
  f.game.time.worldTime++;
  return patches.map(patch=>save(f.actors.get(patch._id),patch));
 };
 const result=await f.submit();
 assert.equal(result.status,'partial');
 assert.deepEqual([result.requestedSeconds,result.elapsedSeconds,result.worldDeltaSeconds],[0,0,1]);
 const card=f.messages.get(result.messageId).content;
 assert.match(card,/已确认：A 的HP/);
 assert.match(card,/已确认：B 的聚能/);
 assert.match(card,/未发送：A 的治疗伤势免疫/);
 assert.deepEqual(f.calls.map(([kind])=>kind),['batch']);
});

test('a singleton, synthetic actor or missing batch method retains the document update path',async()=>{
 for(const mode of ['singleton','synthetic','missing batch']){
  const f=encounter();
  if(mode==='missing batch')delete f.actors.documentClass.updateDocuments;
  if(mode==='synthetic'){f.b.uuid='Scene.scene.Token.token.Actor.B';f.b.isToken=true}
  const result=await f.submit(mode==='singleton'?[f.b]:undefined);
  assert.equal(result.status,'complete',mode);
  assert.deepEqual(f.calls.filter(([kind])=>kind==='single'),mode==='singleton'?[['single','B']]:[['single','A'],['single','B']]);
  assert.equal(f.calls.filter(([kind])=>kind==='batch').length,0);
 }
});

test('shared HP is written once on its owner and focus stays on the native per-member path',async()=>{
 const f=encounter(),master=f.member('Master',8,0);
 const sibling=f.member('Sibling',8,0);
 const slaves=[f.a,sibling];
 for(const slave of slaves)slave.modules={'pf2e-toolbelt':{shareData:{data:{health:true}}}};
 f.game.modules=new Map([['pf2e-toolbelt',{active:true}]]);
 f.game.settings={get:()=>true};
 f.game.toolbelt={api:{shareData:{getMasterInMemory:actor=>slaves.includes(actor)?master:null,
  getSlavesInMemory:(actor,ids=true)=>actor===master?(ids?new Set(slaves.map(s=>s.uuid)):slaves):(ids?undefined:[])}}};
 const party=[f.medic,f.a,sibling,f.b];
 master.isOwner=false;
 await assert.rejects(f.submit(party),/Master的更新权限/);
 assert.deepEqual(f.calls,[]);
 master.isOwner=true;
 const result=await f.submit(party);
 assert.equal(result.status,'complete');
 assert.deepEqual(f.calls.filter(([kind])=>kind==='single'),[['single','Master'],['single','A'],['single','B']]);
 assert.deepEqual(result.actors.map(row=>row.hpAfter),[20,18,18,20]);
 assert.deepEqual(f.calls.filter(([kind])=>kind==='time'),[['time',600]]);
});

test('Toolbelt can share spellcasting while both HP pools are independent',async()=>{
 const f=encounter(),master=f.member('Master');
 f.game.modules=new Map([['pf2e-toolbelt',{active:true}]]);
 f.game.settings={get:()=>true};
 f.game.toolbelt={api:{shareData:{getMasterInMemory:actor=>actor===f.a?master:null,
  getSlavesInMemory:(actor,ids=true)=>actor===master?(ids?new Set([f.a.uuid]):[f.a]):(ids?undefined:[])}}};
 f.a.modules={'pf2e-toolbelt':{shareData:{data:{spellcasting:true}}}};
 f.a.update=async patch=>{
  f.calls.push(['forward','A']);
  await master.update({[focus]:patch[focus]});
 };
 const result=await f.submit([f.a,f.b]);
 assert.equal(result.status,'partial');
 assert.deepEqual(f.calls,[['forward','A'],['single','Master']]);
 assert.equal(master.system.resources.focus.value,1);
 assert.equal(result.requestedSeconds,0);
});

test('permission and write capabilities are checked again after the first request',async()=>{
 for(const boundary of ['owner','method','clock']){
  const f=encounter();
  delete f.actors.documentClass.updateDocuments;
  f.hooks.afterWrite=()=>{
   if(boundary==='owner')f.b.isOwner=false;
   if(boundary==='method')delete f.b.update;
   if(boundary==='clock')delete f.game.time.advance;
  };
  const result=await f.submit();
  assert.equal(result.status,'partial');
  assert.deepEqual(f.calls,[['single','A']]);
  assert.match(f.messages.get(result.messageId).content,/已确认：A 的HP/);
 }
});

test('sequential updates preserve changes to the next field and ignore unrelated HP',async()=>{
 for(const changed of ['next focus','unrelated HP']){
  const f=encounter();
  delete f.actors.documentClass.updateDocuments;
  f.hooks.afterWrite=()=>{
   if(changed==='next focus')f.b.system.resources.focus.value=1;
   else f.medic.system.attributes.hp.value=17;
  };
  const result=await f.submit();
  if(changed==='next focus'){
   assert.equal(result.status,'partial');assert.equal(result.requestedSeconds,0);
   assert.match(result.notes.join(' '),/B 的聚能点已变动/);
   assert.deepEqual(f.calls,[['single','A']]);
   assert.equal(result.actors[2].focusAfter,1);
  }else{
   assert.equal(result.status,'complete');assert.equal(result.elapsedSeconds,600);
   assert.deepEqual(f.calls,[['single','A'],['single','B'],['create','A'],['remove','A'],['time',600]]);
   assert.equal(result.actors[0].hpAfter,17);
  }
 }
});
