import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createQuickRest} from '../../scripts/exploration/quick-rest.mjs';
import {MODULE_ID} from '../../scripts/exploration/schema.mjs';
import {LAY_ON_HANDS} from '../../scripts/exploration/refocus.mjs';
import {SALUBRIOUS_SOURCE,TREAT_WOUNDS_IMMUNITY} from '../../scripts/salubrious-kiss-rules.mjs';

function fixture() {
 const actors=new Map(),messages=new Map(),roots=new Map(),calls=[],hooks={};
 const gm={id:'gm',isGM:true},users=new Map([[gm.id,gm],['other',{id:'other',isGM:true}],['player',{id:'player',isGM:false}]]);
 users.activeGM=gm;
 const game={actors,users,user:gm,messages:new Map(),system:{id:'pf2e'},time:{worldTime:100,async advance(seconds){
  calls.push(['advance',seconds]);const end=this.worldTime+seconds;this.worldTime=end;await hooks.onTime?.();return end;
 }},toolbelt:{api:{shareData:{getMasterInMemory:actor=>roots.get(actor.uuid)}}}};
 function actor(id,hpValue,focusMax=0){
  const doc={id,uuid:`Actor.${id}`,name:id,type:'character',modeOfBeing:'living',system:{attributes:{hp:{value:hpValue,max:20,unrecoverable:0,negativeHealing:false}},resources:{focus:{value:0,max:focusMax}}},
   items:[],wounded:false,hasCondition(slug){return slug==='wounded'&&this.wounded},
   async update(changes){calls.push(['actor',id,{...changes}]);for(const [key,value] of Object.entries(changes)){
    if(key==='system.attributes.hp.value')this.system.attributes.hp.value=value;
    else if(key==='system.resources.focus.value')this.system.resources.focus.value=value;
    else assert.fail(key);
   }await hooks.onActor?.(doc);return this},
   async createEmbeddedDocuments(type,records){calls.push(['items',id]);this.items.push(...records);return records},
   async decreaseCondition(){calls.push(['wounded',id]);this.wounded=false}};
  actors.set(doc.uuid,doc);return doc;
 }
 const healer=actor('Medic',20),patient=actor('<Patient>',8),root=actor('Master',8);
 healer.items.push({type:'equipment',sourceId:'Compendium.pf2e.equipment-srd.Item.s1vB3HdXjMigYAnY',system:{quantity:1,equipped:{carryType:'held'}}});
 root.system.attributes.hp.unrecoverable=2;
 healer.getStatistic=skill=>skill==='medicine'?{rank:1,mod:12}:null;
 actors.party={members:[healer,patient]};
 roots.set(patient.uuid,root);
 const hpPools={discover(doc){return {poolUUID:(roots.get(doc.uuid)??doc).uuid,ready:true}}};
 const fromUuid=async uuid=>uuid===TREAT_WOUNDS_IMMUNITY?{type:'effect',toObject:()=>({type:'effect',system:{},flags:{}})}:actors.get(uuid);
 let id=0;
 const ChatMessage={
  get database(){throw Error('unexpected chat history read')},
  async create(data){
   calls.push(['message',data.whisper]);
   if(hooks.failSummary)throw Error('summary disconnected');
   const message={...data,id:'msg'+(++id)};
   messages.set(message.id,message);return message;
  }
 };
 const draws=[];
 const service=options=>createQuickRest({game,fromUuid,hpPools,ChatMessage,random(){draws.push(true);return .5},...options});
 return {game,actors,messages,calls,hooks,healer,patient,root,actor,roots,draws,service};
}

test('one private card shows each lay on hands cost, each refocus, and the elapsed time',async()=>{
 const f=fixture();
 f.healer.system.resources.focus={value:2,max:2};
 f.healer.items=[{type:'spell',sourceId:LAY_ON_HANDS,rank:1,spellcasting:{isFocusPool:true,tradition:'divine'},system:{cast:{focusPoints:1}}}];
 const result=await f.service().submit(),card=f.messages.get(result.messageId);
 assert.equal(result.status,'complete');assert.equal(f.messages.size,1);assert.deepEqual(card.whisper,['gm']);
 const [visible,state]=card.content.split('<details><summary>全员状态');
 assert.match(visible,/时间推进了 20 分钟 12 秒/);assert.doesNotMatch(visible,/Medic/);
 assert.match(state,/<td>Medic<\/td><td>20 \/ 20<\/td><td>2 \/ 2<\/td>/);
 assert.match(card.content,/使用圣疗[^<]*HP 8 → 14[^<]*消耗 1 点聚能（2 → 1）/);
 assert.match(card.content,/使用圣疗[^<]*HP 14 → 18[^<]*消耗 1 点聚能（1 → 0）/);
 assert.match(card.content,/再聚能，恢复 1 点聚能（0 → 1）/);
 assert.match(card.content,/再聚能，恢复 1 点聚能（1 → 2）/);
});

for(const [skill,label,feat] of [['medicine','医疗'],['nature','自然','natural-medicine'],['crafting','手艺','chirurgeon'],['occultism','神秘','salubrious-kiss']]){
 test(`the private card displays the actual ${skill} check and its own focus recovery`,async()=>{
  const f=fixture();
  f.healer.getStatistic=id=>id===skill?{rank:1,mod:12}:null;
  if(feat)f.healer.items.push({type:'feat',sourceId:feat==='salubrious-kiss'?SALUBRIOUS_SOURCE:undefined,system:{slug:feat}});
  f.healer.system.resources.focus.max=1;
  const result=await f.service().submit({minutes:10}),card=f.messages.get(result.messageId);
  const detail=card.content.match(/<details><summary>行动与掷骰[\s\S]*?<\/details>/)[0];
  const rows=[...detail.matchAll(/<li>([^<]*)<\/li>/g)].map(match=>match[1]);
  assert.equal(result.status,'complete');assert.match(card.content,/时间推进了 10 分钟/);
  assert.ok(rows[0].includes(`（${label}）`));assert.match(rows[0],/d20 11，合计 23 \/ DC 15（成功）/);
  if(skill==='occultism'){
   assert.equal(rows.length,1);assert.match(detail,/行动与掷骰（1）/);
   assert.match(rows[0],/使用仙露三吻（神秘）[^<]*同时再聚能，恢复 1 点聚能（0 → 1）/);
  }else{
   assert.equal(rows.length,1);assert.match(rows[0],/使用治疗伤势/);assert.doesNotMatch(rows[0],/再聚能/);
  }
 });
}

test('party preview, an exhausted budget, and a fully recovered party produce no samples or writes',async()=>{
 const f=fixture(),quick=f.service();
 const description=await quick.describe();
 assert.deepEqual(description.actors.map(row=>row.name),['Medic','<Patient>']);
 assert.equal(description.minutes,undefined);assert.equal(description.expectedTime,100);assert.equal(description.actors[1].hp.unrecoverable,2);
 assert.deepEqual(description.actors[0].capabilities.treatmentSkills,['medicine']);
 assert.equal((await quick.submit({expectedTime:100,minutes:0})).status,'noop');
 f.root.system.attributes.hp.value=18;
 assert.equal((await quick.submit()).status,'noop');
 assert.deepEqual(f.calls,[]);assert.deepEqual(f.draws,[]);
});

test('the roster-only preview reads shared HP and focus without inspecting items or skills',async()=>{
 const f=fixture(),quick=f.service();
 f.patient.system.resources.focus={value:1,max:2};
 let itemReads=0,skillReads=0;
 for(const actor of f.game.actors.party.members){
  Object.defineProperty(actor,'items',{get(){itemReads++;throw Error('items read during roster preview')}});
  actor.getStatistic=()=>{skillReads++;throw Error('skill read during roster preview')};
 }
 const preview=await quick.describe([f.patient.uuid],{resourcesOnly:true});
 const [member]=preview.actors;
 assert.equal(preview.actors.length,1);assert.equal(member.name,'<Patient>');
 assert.equal(member.poolUUID,f.root.uuid);assert.equal(member.poolReady,true);
 assert.deepEqual(member.hp,{value:8,max:20,unrecoverable:2});
 assert.deepEqual(member.focus,{value:1,max:2});
 assert.deepEqual([itemReads,skillReads],[0,0]);
 assert.deepEqual(f.calls,[]);assert.deepEqual(f.draws,[]);
});

test('a full party at submission skips inventories and skills and keeps the no-op result',async()=>{
 const f=fixture(),quick=f.service();
 await quick.describe(undefined,{resourcesOnly:true});
 f.root.system.attributes.hp.value=18;
 for(const doc of [f.patient,f.healer,f.root]){
  Object.defineProperty(doc,'items',{get(){assert.fail('inventory scanned for full party')}});
  doc.getStatistic=()=>assert.fail('skill read for full party');
 }
 const result=await quick.submit();
 assert.equal(result.status,'noop');assert.equal(result.reason,'complete');
 assert.deepEqual(result.actors.map(row=>[row.hpAfter,row.focusAfter]),[[20,0],[18,0]]);
 assert.deepEqual(f.calls,[]);assert.deepEqual(f.draws,[]);
 f.root.system.attributes.hp={value:0,max:20,unrecoverable:20};
 const zero=await quick.submit();
 assert.equal(zero.status,'noop');assert.match(zero.notes.join(),/零 HP/);
});

test('a needed recovery reads each selected or linked inventory only once; an unresolved full-looking pool still gets reviewed',async()=>{
 const f=fixture(),reads=new Map();
 for(const doc of [f.healer,f.patient,f.root]){
  const items=doc.items;
  Object.defineProperty(doc,'items',{get(){reads.set(doc.uuid,1+(reads.get(doc.uuid)??0));return items}});
 }
 f.patient.createEmbeddedDocuments=async(_type,records)=>records;
 assert.equal((await f.service().submit()).status,'complete');
 for(const doc of [f.healer,f.patient,f.root])assert.equal(reads.get(doc.uuid),1,doc.name);
 f.patient.system.attributes.hp.value=20;reads.clear();
 const hpPools={discover:doc=>({poolUUID:doc.uuid,ready:doc!==f.patient})};
 const result=await f.service({hpPools}).submit();
 assert.equal(result.reason,'unavailable');assert.match(result.notes.join(),/共享生命池/);
 assert.equal(reads.get(f.healer.uuid),1);
});

test('the visible summary combines one shared HP change, personal focus and pending resources; routine advice and dice stay folded',async()=>{
 const f=fixture(),sibling=f.actor('Companion',8,1),bystander=f.actor('Bystander',20);
 f.game.actors.party.members.push(sibling,bystander);f.roots.set(sibling.uuid,f.root);
 bystander.getStatistic=f.healer.getStatistic;
 const result=await f.service().submit(),first=result.summaryHTML.split('<details>')[0];
 assert.match(first,/时间推进了 10 分钟/);assert.match(first,/共享/);
 assert.match(first,/&lt;Patient&gt;[^<]*Companion/);
 assert.equal(first.match(/8 → 18/g)?.length,1);
 assert.match(first,/Companion[^<]*聚能[^<]*0 → 1/);
 assert.doesNotMatch(first,/Bystander|d20|工具包|Medic/);
 assert.match(result.summaryHTML,/<details><summary>其他提示[^]*?工具包[^]*?<\/details>/);
 assert.match(result.summaryHTML,/<details><summary>全员状态/);
 assert.match(result.summaryHTML,/<details><summary>行动与掷骰/);
});

test('a broken shared link during readback displays the affected member separately',async()=>{
 const f=fixture(),sibling=f.actor('Companion',8);
 f.game.actors.party.members.push(sibling);f.roots.set(sibling.uuid,f.root);
 f.hooks.onTime=()=>f.roots.delete(sibling.uuid);
 const result=await f.service().submit(),first=result.summaryHTML.split('<details>')[0];
 assert.equal(result.reason,'changed');assert.match(first,/&lt;Patient&gt;[^<]*HP[^<]*8 → 18/);
 assert.match(first,/Companion[^<]*HP[^<]*读不到/);
});

for(const outcome of ['full','blocked','healed during advance','unknown HP'])test('a healing immunity on the result card when '+outcome,async()=>{
 const f=fixture();
 f.healer.system.resources.focus.max=1;
 f.patient.attributes={immunities:[{type:'healing'}]};
 if(outcome==='full')f.root.system.attributes.hp.value=18;
 if(outcome==='healed during advance')f.hooks.onTime=()=>{f.root.system.attributes.hp.value=18};
 if(outcome==='unknown HP')f.hooks.onTime=()=>{f.roots.delete(f.patient.uuid)};
 const result=await f.service().submit(),first=result.summaryHTML.split('<details>')[0];
 assert.match(first,/Medic · 聚能 0 → 1/);
 if(outcome==='blocked')assert.match(first,/&lt;Patient&gt;[^<]*治疗免疫/);
 else assert.doesNotMatch(first,/治疗免疫/);
 if(outcome==='healed during advance'){
  assert.equal(result.reason,'complete');assert.doesNotMatch(first,/剩余目标需要 GM 处理/);
 }
 assert.deepEqual(f.calls.filter(([kind])=>kind==='advance'),[['advance',600]]);
});

test('a focus spell can fill HP despite an unknown Treat Wounds immunity duration',async()=>{
 const f=fixture();
 f.patient.items.push({type:'effect',sourceId:TREAT_WOUNDS_IMMUNITY,system:{}});
 f.healer.items=[{type:'spell',sourceId:LAY_ON_HANDS,rank:2,spellcasting:{isFocusPool:true},system:{cast:{focusPoints:1}}}];
 f.healer.system.resources.focus={value:1,max:1};
 const result=await f.service().submit(),first=result.summaryHTML.split('<details>')[0];
 assert.match(first,/HP 8 → 18/);assert.doesNotMatch(first,/治疗免疫/);
 assert.equal(result.actors[1].hpAfter,18);assert.equal(result.elapsedSeconds,606);
});

for(const readyAfter of [true,false])test('an initially unconfirmed shared pool '+(readyAfter?'reports only its observed final HP':'keeps its final HP unknown'),async()=>{
 const f=fixture(),sibling=f.actor('Companion',8);
 f.healer.system.resources.focus.max=1;
 f.game.actors.party.members.push(sibling);f.roots.set(sibling.uuid,f.root);
 let ready=false;
 f.hooks.onTime=()=>{ready=readyAfter;f.root.system.attributes.hp.value=18};
 const hpPools={discover:doc=>doc===f.healer?{poolUUID:doc.uuid,ready:true}:{poolUUID:f.root.uuid,ready}};
 const result=await f.service({hpPools}).submit();
 const visible=result.summaryHTML.split('<details>')[0];
 assert.deepEqual(f.calls,[['actor',f.healer.id,{'system.resources.focus.value':1}],['advance',600],['message',['gm']]]);
 assert.doesNotMatch(visible,/共享 HP|8 →|结算为 8/);
 assert.doesNotMatch(result.notes.join(' '),/结算为 8/);
 for(const [i,name] of ['&lt;Patient&gt;','Companion'].entries()){
  const row=result.actors[i+1];
  assert.deepEqual([row.hpBefore,row.hpAfter],[null,readyAfter?18:null]);
  const observed=readyAfter?'18 / 20':'读不到';
  assert.match(visible,new RegExp(name+' · HP [^<]*'+observed+'[^<]*读不到原值'));
 }
});

test('unknown HP and a missing write acknowledgement both keep shared members visible individually',async()=>{
 for(const failure of ['missing max','lost receipt']){
  const f=fixture(),sibling=f.actor('Companion',8);
  f.game.actors.party.members.push(sibling);f.roots.set(sibling.uuid,f.root);
  if(failure==='missing max')f.hooks.onTime=()=>{delete f.root.system.attributes.hp.max};
  else f.hooks.onActor=()=>{throw Error('lost HP receipt')};
  const result=await f.service().submit(),first=result.summaryHTML.split('<details>')[0];
  assert.doesNotMatch(first,/共享 HP/);
  for(const name of ['&lt;Patient&gt;','Companion']){
   assert.match(first,new RegExp(name+' · HP [^<]*(读不到|没确认是否写入)'));
  }
  if(failure==='lost receipt'){
   assert.match(first,/时间没有推进/);
   assert.doesNotMatch(first,/lost HP receipt/);
   assert.match(result.summaryHTML,/<details><summary>写入与读回[^]*lost HP receipt/);
   assert.deepEqual(f.calls.filter(([kind])=>kind==='advance'),[]);
  }else assert.equal(result.reason,'changed');
 }
});

test('settles shared HP on the master, focus on the member, and final immunity before one native time advance',async()=>{
 const f=fixture(),sibling=f.actor('Another companion',8);
 f.game.actors.party.members.push(sibling);
 f.roots.set(sibling.uuid,f.root);sibling.system.resources.focus.max=1;
 f.patient.wounded=true;
 const outsiders=f.actor('Outsider',10);
 f.hooks.onTime=()=>{
  assert.equal(f.root.system.attributes.hp.value,18);assert.equal(sibling.system.resources.focus.value,1);
  assert.equal(f.patient.wounded,false);
  // Both updates originate in world-time listeners.
  f.root.system.attributes.hp.value-=3;
  outsiders.system.attributes.hp.value+=4;
 };
 const quick=f.service();
 const result=await quick.submit({minutes:10});
 assert.equal(result.status,'complete');assert.equal(result.reason,'changed');assert.equal(result.elapsedSeconds,600);
 assert.equal(f.calls.filter(([op,id])=>op==='actor'&&id===f.root.id).length,1);
 assert.equal(f.calls.filter(([op,id])=>op==='actor'&&id===f.patient.id).length,0);
 assert.deepEqual(f.calls.filter(([op])=>op==='advance'),[['advance',600]]);
 assert.deepEqual(f.calls.slice(-2).map(([op])=>op),['advance','message']);
 assert.deepEqual(f.calls.at(-1),['message',['gm']]);
 assert.deepEqual(result.actors.map(row=>row.hpAfter),[20,15,15]);
 assert.equal(outsiders.system.attributes.hp.value,14);
 const effect=f.patient.items[0];
 assert.equal(effect.system.context.origin.actor,f.healer.uuid);
 assert.equal(effect.system.start.value+effect.system.duration.value*60,3700);
 const card=f.messages.get(result.messageId);
 const visible=card.content.split('<details>')[0];
 assert.equal(visible.match(/8 → 15/g)?.length,1);
 assert.equal(visible.match(/结算[^<]*?18 HP/g)?.length,1);
 assert.match(card.content,/可恢复至 18/);assert.match(card.content,/仍有成员未达到恢复目标/);
 assert.match(card.content,/d20 11/);assert.match(card.content,/骰面 5、5/);assert.match(card.content,/&lt;Patient&gt;/);
 assert.doesNotMatch(card.content,/<Patient>/);assert.equal(quick.isRunning(),false);
 assert.equal(f.draws.length,3);
});

test('an existing immunity can expire during the interval, and the new effect reaches the true deadline',async()=>{
 const f=fixture();
 f.patient.items.push({type:'effect',sourceId:TREAT_WOUNDS_IMMUNITY,system:{start:{value:0},duration:{value:2,unit:'minutes'}}});
 const result=await f.service().submit({minutes:20});
 assert.equal(result.status,'complete');assert.equal(result.elapsedSeconds,620);
 const [visible,state]=f.messages.get(result.messageId).content.split('<details><summary>全员状态');
 assert.match(visible,/时间推进了 10 分钟 20 秒/);assert.doesNotMatch(visible,/Medic/);
 assert.match(visible,/&lt;Patient&gt;[^<]*8 → 18 \/ 20（可恢复至 18）/);
 assert.match(state,/<td>Medic<\/td><td>20 \/ 20<\/td><td>—<\/td>/);
 const fresh=f.patient.items.at(-1);assert.equal(fresh.flags[MODULE_ID].salubriousKiss.startedAt,120);
 assert.equal(fresh.system.start.value+fresh.system.duration.value*60,3720);
 assert.equal(f.patient.items.length,2);
});

test('an old pending card, ledger, socket listeners and browser lock are never consulted',async()=>{
 const f=fixture(),old={flags:{[MODULE_ID]:{quickRest:{status:'pending',startTime:0,open:true}}}};
 f.game.messages.set('old',old);
 Object.defineProperty(f.game,'messages',{get(){throw Error('unexpected chat history read')}});
 f.game.socket={connected:true,on:assert.fail,off:assert.fail,emit:assert.fail,send:assert.fail};
 const quick=f.service({beforeCommit(){throw Error('unexpected ledger read')},locks:{request(){throw Error('unexpected lock')}}});
 const result=await quick.submit({minutes:10,expectedTime:9999,requestId:'old'});
 assert.equal(result.status,'complete');assert.equal(result.summarySaved,true);
 assert.equal(result.summaryHTML,f.messages.get(result.messageId).content);
 assert.deepEqual(f.calls.map(([kind])=>kind),['actor','items','advance','message']);
 assert.equal(f.messages.get(result.messageId).flags?.[MODULE_ID]?.quickRest,undefined);
 const nonce=f.patient.items.at(-1).flags[MODULE_ID].salubriousKiss.nonce;
 assert.ok(nonce);assert.notEqual(nonce,result.messageId);assert.notEqual(nonce,'old');
 assert.equal(old.flags[MODULE_ID].quickRest.status,'pending');
});

test('an offline submit makes no rolls or writes and reconnecting reads the current HP',async()=>{
 const f=fixture(),quick=f.service();
 f.game.socket={connected:false};
 await assert.rejects(quick.submit(),/连接已断开/);
 assert.deepEqual(f.draws,[]);assert.deepEqual(f.calls,[]);assert.equal(quick.isRunning(),false);
 f.root.system.attributes.hp.value=15;
 f.game.socket.connected=true;
 const result=await quick.submit();
 assert.equal(result.status,'complete');
 assert.deepEqual([result.actors[1].hpBefore,result.actors[1].hpAfter],[15,18]);
 assert.deepEqual(f.calls.map(([kind])=>kind),['actor','items','advance','message']);
});

test('disconnecting after a native write preserves its result and keeps the summary local',async()=>{
 for(const after of ['actor','time']){
  const f=fixture(),quick=f.service();
  f.game.socket={connected:true};
  f.hooks[after==='actor'?'onActor':'onTime']=()=>{f.game.socket.connected=false};
  const result=await quick.submit();
  assert.equal(result.actors[1].hpAfter,18);
  assert.equal(result.summarySaved,false);assert.equal(result.messageId,undefined);
  assert.match(result.summaryHTML,/连接已断开/);assert.equal(f.messages.size,0);
  if(after==='time'){
   assert.equal(result.status,'complete');assert.equal(result.elapsedSeconds,600);
   assert.deepEqual(f.calls.map(([kind])=>kind),['actor','items','advance']);
  }else{
   assert.equal(result.status,'partial');assert.equal(result.requestedSeconds,0);
   assert.deepEqual(f.calls.map(([kind])=>kind),['actor']);
  }
  const before=f.calls.slice();
  f.game.socket.connected=true;
  assert.equal((await quick.submit()).status,'noop');
  assert.deepEqual(f.calls,before);
 }
});

test('double clicking the same client before native writes finish starts only one rest',async()=>{
 const f=fixture(),quick=f.service(),writing=Promise.withResolvers(),release=Promise.withResolvers();
 f.hooks.onActor=async()=>{writing.resolve();await release.promise};
 const request={minutes:10};
 const first=quick.submit(request);
 await writing.promise;
 assert.equal(quick.isRunning(),true);assert.equal(f.messages.size,0);
 await assert.rejects(quick.submit(request),/本窗口已在结算/);
 release.resolve();
 assert.equal((await first).status,'complete');assert.equal(quick.isRunning(),false);
 assert.equal((await quick.submit(request)).status,'noop');
 assert.equal(f.draws.length,3);assert.equal(f.messages.size,1);
});

test('stale forms read the current roster and clock once per submit, even following a rewind',async()=>{
 const f=fixture(),quick=f.service();
 const form=await quick.describe();
 const actorUUIDs=form.actors.map(row=>row.actorUUID);
 const request={actorUUIDs,minutes:10,expectedTime:form.expectedTime,requestId:'same-form'};
 for(const startTime of [117,60]){
  let skills=0;
  f.healer.getStatistic=skill=>{skills++;return skill==='medicine'?{rank:1,mod:12}:null};
  f.game.time.worldTime=startTime;f.root.system.attributes.hp.value=12;
  f.patient.items=[];f.patient.name='Current name';
  const result=await quick.submit(request);
  assert.equal(result.startTime,startTime);assert.equal(result.elapsedSeconds,600);
  assert.equal(skills,1);
  assert.deepEqual([result.actors[1].name,result.actors[1].hpBefore,result.actors[1].hpAfter],['Current name',12,18]);
 }
 assert.equal(f.messages.size,2);assert.equal(f.draws.length,6);
});

test('a lost actor or clock acknowledgement reports current HP and time and releases the local submit',async()=>{
 for(const failed of ['actor','clock']){
  const f=fixture(),quick=f.service();f.root.system.attributes.hp.max=45;
  if(failed==='actor')f.hooks.onActor=()=>{throw Error('actor acknowledgement lost')};
  else f.hooks.onTime=()=>{throw Error('clock acknowledgement lost')};
  const result=await quick.submit({minutes:10});
  assert.equal(result.status,'partial');assert.equal(result.actors[1].hpAfter,18);
  assert.equal(result.elapsedSeconds,failed==='actor'?0:null);
  assert.equal(result.requestedSeconds,failed==='actor'?0:600);
  assert.equal(result.worldDeltaSeconds,failed==='actor'?0:600);
  if(failed==='clock')assert.match(result.summaryHTML,/已请求推进 10 分钟，没能确认结果/);
  assert.match(result.notes.join(' '),/acknowledgement lost/);
  assert.equal(quick.isRunning(),false);assert.equal(f.draws.length,3);
  assert.equal(f.calls.filter(([op])=>op==='advance').length,failed==='actor'?0:1);
  f.hooks.onActor=f.hooks.onTime=null;
  const again=await quick.submit({minutes:10});
  assert.equal(again.actors[1].hpBefore,18);
  assert.equal(again.status,failed==='actor'?'complete':'noop');
 }
});

test('a refused clock advance leaves full HP and focus in place and the next rest does not make up time',async()=>{
 const f=fixture(),quick=f.service();
 f.patient.system.resources.focus.max=1;
 f.game.time.advance=async seconds=>{f.calls.push(['advance',seconds]);throw Error('clock refused')};
 const result=await quick.submit();
 assert.equal(result.status,'partial');
 assert.deepEqual([result.requestedSeconds,result.elapsedSeconds,result.worldDeltaSeconds],[600,null,0]);
 assert.match(result.summaryHTML,/已请求推进 10 分钟/);
 assert.match(result.summaryHTML,/少走了时间就手动补上/);
 const before=f.calls.slice();
 const fresh=await quick.describe();
 const next=await quick.submit({actorUUIDs:fresh.actors.map(actor=>actor.actorUUID)});
 assert.equal(next.status,'noop');assert.equal(next.reason,'complete');
 assert.equal(next.actors[1].hpAfter,18);assert.equal(next.actors[1].focusAfter,1);
 assert.equal(next.elapsedSeconds,0);assert.equal(f.game.time.worldTime,100);
 assert.deepEqual(f.calls,before);assert.equal(f.draws.length,3);
});

test('the default rest reaches full HP beyond two hours while an explicit limit stops earlier',async()=>{
 for(const minutes of [undefined,120]){
  const f=fixture();
  f.root.system.attributes.hp.max=100;
  const result=await f.service().submit({minutes});
  assert.equal(result.status,'complete');
  const patient=result.actors[1];
  if(minutes===undefined){
   assert.equal(result.reason,'complete');assert.equal(patient.hpAfter,98);
   assert.ok(result.elapsedSeconds>7200);
  }else{
   assert.equal(result.reason,'budget');assert.ok(patient.hpAfter<98);
   assert.ok(result.elapsedSeconds<=7200);
  }
  assert.deepEqual(f.calls.filter(([kind])=>kind==='advance'),[['advance',result.elapsedSeconds]]);
 }
});

test('a missing chat API, rejected save or missing reply leaves a complete rest and a local private summary',async()=>{
 for(const unavailable of ['API','failure','no reply']){
  const f=fixture();
  const quick=unavailable==='API'?f.service({ChatMessage:null}):
   unavailable==='no reply'?f.service({ChatMessage:{async create(data){f.calls.push(['message',data.whisper])}}}):f.service();
  f.hooks.failSummary=unavailable==='failure';
  const result=await quick.submit();
  assert.equal(result.status,'complete');assert.equal(result.summarySaved,false);
  assert.equal(result.messageId,undefined);assert.equal(quick.isRunning(),false);
  assert.match(result.summaryHTML,/时间推进了 10 分钟/);
  assert.match(result.notes.at(-1),/私聊汇总/);assert.equal(f.game.time.worldTime,700);
  assert.equal(result.actors[1].hpAfter,18);assert.equal(f.messages.size,0);
  const before=f.calls.slice();
  assert.equal((await quick.submit()).status,'noop');
  assert.deepEqual(f.calls,before);
 }
});

test('a failed private summary also preserves a partial write and leaves the next rest available',async()=>{
 const f=fixture(),quick=f.service();f.hooks.failSummary=true;f.patient.wounded=true;
 f.hooks.onActor=()=>{throw Error('actor acknowledgement lost')};
 const result=await quick.submit({minutes:10});
 assert.equal(result.status,'partial');assert.equal(result.summarySaved,false);
 assert.match(result.summaryHTML,/当前 HP 18/);assert.match(result.summaryHTML,/时间没有推进/);
 assert.equal(result.worldDeltaSeconds,0);assert.equal(f.patient.items.length,0);
 assert.equal((await quick.submit()).status,'noop');
});

test('GM, encounter and system eligibility are checked before submitting',async()=>{
 for(const reason of ['player','combat','system']){
  const f=fixture(),quick=f.service();
  if(reason==='player')f.game.user=f.game.users.get('player');
  if(reason==='combat')f.game.combat={started:true};
  if(reason==='system')f.game.system.id='other';
  await assert.rejects(quick.submit(),/GM|遭遇外/);
  assert.deepEqual(f.calls,[]);assert.deepEqual(f.draws,[]);
 }
});

test('a sole GM can settle without an active-GM election',async()=>{
 const f=fixture();
 delete f.game.users.activeGM;
 assert.equal((await f.service().submit()).status,'complete');
 assert.deepEqual([...f.messages.values()][0].whisper,['gm']);
});

test('partial readback distinguishes an outside treatment immunity from this rest',async()=>{
 const f=fixture();
 f.hooks.onActor=()=>{
  f.patient.items.push({type:'effect',sourceId:TREAT_WOUNDS_IMMUNITY,system:{start:{value:100},duration:{value:1,unit:'hours'}}});
  f.game.time.worldTime++;
 };
 const result=await f.service().submit({minutes:10});
 assert.equal(result.status,'partial');assert.match(result.notes.join(' '),/世界时间/);
 assert.equal(f.patient.items.length,1);assert.equal(result.requestedSeconds,0);
 assert.equal(f.calls.filter(([op])=>op==='items').length,0);
 assert.match(f.messages.get(result.messageId).content,/未见本次免疫，角色另有治疗伤势免疫/);
});

test('the first native request can be the immunity or the clock when a Medicine check fails',async()=>{
 for(const first of ['effect','clock']){
  const f=fixture(),quick=f.service({random:()=>.05});
  if(first==='clock'){
   f.healer.items.push({type:'feat',slug:'continual-recovery'});
   f.game.time.advance=async seconds=>{f.calls.push(['advance',seconds]);throw Error('clock ACK lost')};
  }else f.patient.createEmbeddedDocuments=async()=>{f.calls.push(['items',f.patient.id]);throw Error('effect ACK lost')};
  const result=await quick.submit({...await quick.describe(),minutes:10});
  assert.equal(result.status,'partial',first);
  assert.deepEqual(f.calls.map(([kind])=>kind),[first==='effect'?'items':'advance','message']);
  assert.deepEqual([result.requestedSeconds,result.elapsedSeconds,result.worldDeltaSeconds],first==='effect'?[0,0,0]:[600,null,0]);
  assert.equal(quick.isRunning(),false);
 }
});

test('a missing immunity source or restarted clock stops the first native write',async()=>{
 for(const boundary of ['missing source','clock restarted']){
  const f=fixture();let clockRunning=false;
  const quick=f.service({
   fromUuid:async uuid=>{
    if(uuid!==TREAT_WOUNDS_IMMUNITY)return f.actors.get(uuid);
    if(boundary==='missing source')return null;
    clockRunning=true;
    return {type:'effect',toObject:()=>({type:'effect',system:{}})};
   },
   checkClock(){if(clockRunning)throw Error('历法已启动')},
  });
  await assert.rejects(quick.submit({minutes:10}),/找不到系统|历法已启动/);
  assert.deepEqual(f.calls,[]);
  assert.equal(quick.isRunning(),false);
  assert.equal((await f.service().submit({minutes:10})).status,'complete');
 }
});

test('an outside tick or manual rewind following HP recovery never counts as quick-rest time',async()=>{
 for(const delta of [1,60,-60]){
  const f=fixture(),quick=f.service();
  f.patient.wounded=true;
  f.hooks.onActor=()=>{f.game.time.worldTime+=delta};
  const form={...await quick.describe(),minutes:10};
  const result=await quick.submit(form);
  assert.equal(result.status,'partial');
  assert.deepEqual([result.elapsedSeconds,result.requestedSeconds,result.worldDeltaSeconds],[0,0,delta]);
  assert.deepEqual(f.calls.map(([kind])=>kind),['actor','message']);
  assert.deepEqual([f.root.system.attributes.hp.value,f.patient.items.length,f.patient.wounded],[18,0,true]);
  const card=f.messages.get(result.messageId);
  assert.match(card.content,/这次休息没有推进时间，但时间变了/);
  assert.match(card.content,/请看一眼日历/);
  assert.match(card.content,/已确认[^<]*Master[^<]*HP/);
  assert.match(card.content,/未发送[^<]*治疗伤势免疫[^<]*未见本次免疫/);
  assert.match(card.content,/未发送[^<]*受伤[^<]*当前仍受伤/);
  assert.equal((await quick.submit(form)).status,'noop');
 }
});

test('a lost effect or condition acknowledgement includes the current native state in the summary',async()=>{
 for(const boundary of ['effect','condition']){
  const f=fixture(),quick=f.service();f.patient.wounded=true;
  if(boundary==='effect'){
   const create=f.patient.createEmbeddedDocuments.bind(f.patient);
   f.patient.createEmbeddedDocuments=async(...args)=>{await create(...args);throw Error('lost effect ACK')};
  }else{
   const remove=f.patient.decreaseCondition.bind(f.patient);
   f.patient.decreaseCondition=async(...args)=>{await remove(...args);throw Error('lost condition ACK')};
  }
  const result=await quick.submit({...await quick.describe(),minutes:10});
  assert.equal(result.status,'partial');assert.equal(result.elapsedSeconds,0);
  const content=f.messages.get(result.messageId).content;
  assert.match(content,boundary==='effect'?/没确认是否写入[^<]*治疗伤势免疫[^<]*已见本次免疫/:/没确认是否写入[^<]*受伤[^<]*当前无受伤/);
  assert.equal(f.calls.filter(([kind])=>kind==='advance').length,0);
 }
});

test('clock acknowledgement, independent clock changes, and a lost native clock reply stay distinct',async()=>{
 for(const clock of ['lost reply','rejected without reason','missing acknowledgement','outside tick']){
  const f=fixture(),quick=f.service();
  if(clock==='lost reply')f.hooks.onTime=()=>{throw Error('lost native clock reply')};
  if(clock==='rejected without reason')f.game.time.advance=seconds=>{f.calls.push(['advance',seconds]);return Promise.reject()};
  if(clock==='outside tick')f.hooks.onTime=()=>{f.game.time.worldTime++};
  if(clock==='missing acknowledgement')f.game.time.advance=async seconds=>{f.calls.push(['advance',seconds])};
  const result=await quick.submit({...await quick.describe(),minutes:10});
  assert.equal(result.status,'partial',clock);
  assert.equal(result.requestedSeconds,600,clock);
  assert.equal(result.elapsedSeconds,clock==='outside tick'?600:null,clock);
  assert.equal(result.worldDeltaSeconds,clock==='outside tick'?601:clock==='lost reply'?600:0);
  const card=f.messages.get(result.messageId);
  assert.match(card.content,clock==='outside tick'?/时间推进了 10 分钟 1 秒，其中 1 秒 不是这次休息造成的/:/已请求推进 10 分钟，没能确认结果/);
  const first=card.content.split('<details>')[0];
  assert.match(first,/请看一眼日历/);assert.doesNotMatch(first,/重开|重新打开/);
  // The clock line is shown once on the first screen and is not repeated in the folds.
  assert.equal(card.content.match(/请求推进|时间推进了/g)?.length,1);
  assert.equal(f.calls.filter(([kind])=>kind==='advance').length,1);
 }
});
