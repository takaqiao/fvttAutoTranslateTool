import test from 'node:test';
import assert from 'node:assert/strict';
import {createNativeOwnerOperations} from '../scripts/native-owner-operations.mjs';
import {createActivityResultLifecycle} from '../scripts/activity-result-lifecycle.mjs';

const module=await import('../scripts/counter-performance.mjs').catch(error=>{
 if(error.code==='ERR_MODULE_NOT_FOUND')return {};
 throw error;
});
const ID='pf2e-third-party-automation',TOOL='pf2e-toolbelt';
const SOURCE='Compendium.pf2e.spells-srd.Item.WILXkjU5Yq3yw10r';
const clone=value=>structuredClone(value);
function document(data){
 return {...data,async update(changes){for(const[path,value]of Object.entries(changes)){const keys=path.split('.'),key=keys.pop();let target=this;for(const part of keys)target=target[part]??={};if(key.startsWith('-='))delete target[key.slice(2)];else target[key]=clone(value);}return this;}};
}
function row(total,die=10,success='failure'){
 return {die,statistic:'will',value:total,success,private:false,rerolled:false,dosAdjustments:{},modifiers:[],notes:[],unadjustedOutcome:success,roll:JSON.stringify({class:'CheckRoll',total,evaluated:true,options:{type:'saving-throw',degreeOfSuccess:['criticalFailure','failure','success','criticalSuccess'].indexOf(success)},terms:[{class:'Die',faces:20,results:[{result:die,active:true}],total:die}]})};
}
const BOTH=['Scene.scene.Token.a','Scene.scene.Token.b'];
function fixture({answers=[],setup={performance:'singing',targets:BOTH},itemTraits=[],total=25,die=12,applied={},cancelRoll=false,damageReceiptsFor}={}){
 assert.equal(typeof module.createCounterPerformance,'function','Counter Performance provider must expose its native Cast entry');
 const gm={id:'gm',isGM:true,active:true},user={id:'owner',isGM:false,active:true};
 const actor=document({id:'bard',uuid:'Actor.bard',name:'Bard',system:{resources:{focus:{value:2}}},items:new Map(),testUserPermission:u=>['gm','owner'].includes(u?.id)});
 const item={id:'counter',uuid:'Actor.bard.Item.counter',type:'spell',sourceId:SOURCE,actor,system:{time:{value:'reaction'},traits:{value:['bard','composition','focus','fortune','mental','manipulate']}}},entry={id:'entry',actor};actor.items.set(item.id,item);
 const tokens=new Map(['a','b'].map(id=>{const targetActor={id,uuid:`Actor.${id}`,name:id};return[`Scene.scene.Token.${id}`,{id,uuid:`Scene.scene.Token.${id}`,documentName:'Token',actor:targetActor,name:id}]}));
 const helper={type:'spell',item:'Actor.enemy.Item.spell',targets:[...tokens.keys()],private:false,applied,saveVariants:{null:{dc:22,basic:true,statistic:'will',saves:{a:row(17),b:row(29,18,'success')}}}};
 const source=document({id:'source',uuid:'ChatMessage.source',blind:false,whisper:[],content:'Enemy spell',flags:{[TOOL]:{targetHelper:helper}}});
 const message=document({id:'cast',uuid:'ChatMessage.cast',author:user,speaker:{actor:actor.id},blind:false,whisper:[],rolls:[],flags:{pf2e:{origin:{uuid:item.uuid,actor:actor.uuid,type:'spell'}},[ID]:{nativeCast:{id:'payment',actorUuid:actor.uuid,itemUuid:item.uuid,userId:user.id}}}});
 const messages=new Map([[source.id,source],[message.id,message]]),game={settings:{get:()=> 'public'},world:{id:'bob-2'},user,users:new Map([[gm.id,gm],[user.id,user]]),actors:new Map([[actor.id,actor]]),messages,system:{id:'pf2e',version:'8.6.1'},modules:new Map([[TOOL,{active:true,version:'3.59.2'}]])};game.users.activeGM=gm;
 game.scenes=new Map([['scene',{tokens:new Map([...tokens.values()].map(token=>[token.id,token]))}]]);
 const items=new Map([['Actor.enemy.Item.spell',{name:'恐惧术 Fear',system:{traits:{value:itemTraits}}}]]);
 const rolls=[],payments=[],casts=[],choices=[],setups=[];
 const nativeCasts={async ensurePaid(context){payments.push(context);return {id:'payment'};}};
 const runNative=async(context,request)=>{
  rolls.push(request);if(cancelRoll)return {status:'cancelled'};
  const roll={total,_evaluated:true,dice:[{faces:20,total:die}],toJSON:()=>({class:'CheckRoll',total,options:{type:'skill-check'},terms:[{class:'Die',faces:20,total:die,results:[{result:die,active:true}]}]})};
  const check=document({id:'performance',uuid:'ChatMessage.performance',author:user,speaker:{actor:actor.id},blind:false,whisper:[],flags:{pf2e:{context:{type:'skill-check',options:['check:statistic:performance']}}},rolls:[roll]});messages.set(check.id,check);return {status:'rolled',check};
 };
 let executeNative=runNative;
 const provider=module.createCounterPerformance({game,nativeCasts,damageReceiptsFor,runNative:(...args)=>executeNative(...args),fromUuid:async uuid=>tokens.get(uuid)??items.get(uuid)??messages.get(uuid.split('.').at(-1)),chooseCast:async options=>{choices.push(options);return answers.shift();},chooseSetup:async options=>{setups.push(options);return typeof setup==='function'?setup(options):clone(setup);}});
 const ctx={actor,item,entry,user,message};
 const cast=async()=>provider.interceptCast({item,entry,options:{}},async()=>{casts.push('cast');actor.system.resources.focus.value--;message.flags[ID].counterPerformanceInput=provider.captureCast(item);return message;});
 const execute=async()=>{game.user=gm;return provider.executeUsage(ctx);};
 return {provider,actor,item,entry,user,gm,game,ctx,message,source,tokens,rolls,payments,casts,choices,setups,cast,execute,setRunNative:fn=>executeNative=fn,runNative};
}

test('one save card skips the card chooser and the form names the trigger, not a message ID',async()=>{
 const f=fixture();f.actor.isAllyOf=actor=>actor.id==='a';await f.cast();
 assert.equal(f.choices.length,0);assert.equal(f.setups.length,1);
 const [form]=f.setups[0].sources;
 assert.match(form.trigger,/恐惧术 Fear/);assert.match(form.trigger,/意志豁免/);assert.doesNotMatch(form.trigger,/source/);
 assert.deepEqual(form.targets.map(row=>[row.uuid,row.checked]),[['Scene.scene.Token.a',true],['Scene.scene.Token.b',false]]);
 assert.match(form.targets[0].label,/原豁免 17，失败/);assert.match(form.targets[1].label,/仅在确认为盟友时勾选/);
 assert.equal(form.performances.length,9);assert.equal(f.casts.length,1);
});

test('save titles omit unseen speakers for players without removing eligible saves',async()=>{
 for(const isGM of [false,true]){
  const f=fixture({setup:null});
  if(isGM)f.game.user=f.gm;
  f.game.pf2e={settings:{tokens:{nameVisibility:true}}};
  const visible={name:'TEST-ENEMY',playersCanSeeName:true,hidden:false,object:{isVisible:true}};
  const speaker={actor:'enemy',token:'enemy',alias:'GM'};
  const cases=[
   ['hidden',{...visible,hidden:true},isGM],
   ['unseen',{...visible,object:{isVisible:false}},isGM],
   ['offScene',{...visible,object:null},isGM],
   ['missing',null,false],
   ['anonymous',{...visible,playersCanSeeName:false},isGM],
   ['visible',visible,true],
  ];
  f.game.messages.clear();
  for(const [id,token]of cases)f.game.messages.set(id,{...f.source,id,speaker,token,alias:'GM'});
  await f.cast();
  const {sources}=f.setups[0];assert.equal(sources.length,cases.length);
  for(const [id,,showName]of cases){
   const entry=sources.find(row=>row.key===id+':null');
   assert.equal(entry.trigger.includes('TEST-ENEMY'),showName,id);
   assert.doesNotMatch(entry.trigger,/GM/);
   assert.deepEqual(entry.targets.map(row=>row.uuid),BOTH);
  }
  assert.equal(f.casts.length,0);
 }
});

test('only GM sees an actor-only alias while a user alias remains public',async()=>{
 for(const isGM of [false,true]){
  const f=fixture({setup:null});
  if(isGM)f.game.user=f.gm;
  Object.assign(f.source,{speaker:{actor:'enemy',alias:'Old name'},alias:'Old name'});
  f.game.messages.set('user',{...f.source,id:'user',speaker:{alias:'Player'},alias:'Player'});
  await f.cast();
  const {sources}=f.setups[0];
  assert.equal(sources.find(row=>row.key==='source:null').trigger.includes('Old name'),isGM);
  assert.match(sources.find(row=>row.key==='user:null').trigger,/Player/);
 }
});

function renderSetup(t,...targets){
 const previous=globalThis.foundry;t.after(()=>{globalThis.foundry=previous;});
 globalThis.foundry={applications:{api:{DialogV2:{wait:options=>options}}}};
 const sources=targets.map((rows,index)=>({key:String(index),targets:rows,performances:[{value:'singing',label:'歌唱'}]}));
 const dialog=module.showCounterPerformanceSetup({sources});
 const onChange=function(event,fn){assert.equal(event,'change');this.change=fn;};
 const source=sources.length>1?{addEventListener:onChange}:null;
 const controls={
  addEventListener:onChange,
  set innerHTML(html){
   this.rows=[...html.matchAll(/<input [^>]*name="target" value="([^"]+)"( checked)?>/g)].map(([,value,checked])=>({name:'target',value,checked:!!checked}));
  },
  querySelector:()=>controls.rows.find(row=>row.checked),
 };
 controls.innerHTML=dialog.content;
 const [cast,manual,cancel]=dialog.buttons.map(button=>({disabled:false,...button}));
 const fields={'[name=source]':source,'[data-counter-options]':controls,'button[data-action="cast"]':cast};
 dialog.render(null,{element:{querySelector:key=>fields[key]}});
 return {cast,manual,cancel,source,controls,toggle(index){
  const target=controls.rows[index];target.checked=!target.checked;controls.change({target});
 }};
}

test('a single save card enables the reaction only while a target is checked',t=>{
 const {cast,manual,cancel,toggle}=renderSetup(t,BOTH.map(uuid=>({uuid,checked:false})));
 assert.equal(cast.disabled,true);
 toggle(0);assert.equal(cast.disabled,false);
 toggle(1);toggle(0);assert.equal(cast.disabled,false);
 toggle(1);assert.equal(cast.disabled,true);
 assert.ok(!manual.disabled&&!cancel.disabled);
 assert.equal(manual.callback(),'manual');assert.equal(cancel.callback(),false);
});

test('switching save cards checks the visible targets and keeps previous choices',t=>{
 const {cast,source,controls,toggle}=renderSetup(t,[{uuid:BOTH[0],checked:true}],[{uuid:BOTH[1],checked:false}]);
 assert.equal(cast.disabled,false);
 source.value='1';source.change();assert.equal(cast.disabled,true);
 toggle(0);assert.equal(cast.disabled,false);
 source.value='0';source.change();toggle(0);assert.equal(cast.disabled,true);
 source.value='1';source.change();assert.equal(cast.disabled,false);
 assert.deepEqual(controls.rows.map(row=>row.value),[BOTH[1]]);
 source.value='0';source.change();assert.equal(cast.disabled,true);
});

test('an auditory trigger lists only auditory performances and refuses a visual one',async()=>{
 const f=fixture({itemTraits:['auditory','mental'],setup:{performance:'dance',targets:BOTH}});
 await assert.rejects(f.cast(),/不符/);
 const [source]=f.setups[0].sources;
 const values=source.performances.map(choice=>choice.value);
 assert.ok(values.includes('singing'));assert.ok(!values.includes('dance'));assert.match(source.hint,/听觉/);
 assert.equal(f.casts.length,0);
});

test('several save cards are offered by name and the chosen one is bound',async()=>{
 const f=fixture({setup:{source:'second:null',performance:'singing',targets:BOTH}});
 const helper=structuredClone(f.source.flags[TOOL].targetHelper);helper.saveVariants.null.statistic='reflex';
 const second={...f.source,id:'second',uuid:'ChatMessage.second',flags:{[TOOL]:{targetHelper:helper}}};
 f.game.messages.set(second.id,second);
 await f.cast();
 assert.equal(f.choices.length,0);assert.equal(f.setups.length,1);
 const labels=f.setups[0].sources.map(source=>source.trigger);
 assert.ok(labels.every(label=>!/source|second/.test(label)),labels.join(' | '));
 assert.match(labels[0],/反射豁免/);assert.match(labels[1],/意志豁免/);
 assert.equal(f.message.flags[ID]?.counterPerformanceInput?.sourceMessageId,'second');
});

test('same-name sources show the chat time and distinguish repeated casts in the same second or without timestamps',async()=>{
 const f=fixture({setup:{source:'source:null',performance:'singing',targets:BOTH}});
 f.source.timestamp=Date.UTC(2026,10,28,9,17,20);
 for(const [id,timestamp] of [['later',f.source.timestamp+10000],['same',f.source.timestamp+10500],['older',undefined],['undated',undefined]]){
  f.game.messages.set(id,{...f.source,id,uuid:`ChatMessage.${id}`,timestamp});
 }
 await f.cast();
 assert.equal(f.choices.length,0);
 const labels=f.setups[0].sources.map(source=>source.trigger);
 assert.equal(new Set(labels).size,5);
 for(const label of labels.slice(-3))assert.match(label,/\d\d:\d\d:\d\d/);
 assert.equal(f.message.flags[ID].counterPerformanceInput.sourceMessageId,'source');
});

test('one form binds only public sources and validates its source, targets and performance before casting',async()=>{
 for(const setup of [{source:'private:null',performance:'singing',targets:BOTH},{source:'other:null',performance:'singing',targets:[BOTH[1]]},{source:'other:null',performance:'dance',targets:[BOTH[0]]}]){
  const f=fixture({setup});
  const helper=clone(f.source.flags[TOOL].targetHelper);helper.targets=[BOTH[0]];helper.traits=['auditory'];
  f.game.messages.set('other',{...f.source,id:'other',uuid:'ChatMessage.other',flags:{[TOOL]:{targetHelper:helper}}});
  f.game.messages.set('private',{...f.source,id:'private',whisper:['gm'],alias:'secret'});
  await assert.rejects(f.cast(),/来源|不在|不符/);assert.equal(f.casts.length,0);assert.equal(f.payments.length,0);
  assert.deepEqual(f.setups[0].sources.map(source=>source.key),['other:null','source:null']);
 }
});

test('an unseen target cannot be bound if it becomes hidden before confirmation',async()=>{
 const f=fixture({setup:()=>{f.tokens.get(BOTH[0]).hidden=true;return {targets:[BOTH[0]],performance:'singing'};}});
 await assert.rejects(f.cast(),/改变/);assert.equal(f.casts.length,0);
});

test('the next cast preselects the performance used last time',async()=>{
 const f=fixture({setup:{performance:'strings',targets:BOTH}});await f.cast();
 f.message.flags[ID].counterPerformanceInput=undefined;await f.cast();
 assert.equal(f.setups[1].performance,'strings');
});

test('native Cast binds selected original saves, rolls Performance once and offers a replacement without editing either save',async()=>{
 const f=fixture(),before=clone(f.source.flags[TOOL].targetHelper.saveVariants.null.saves);
 await f.cast();await f.execute();await f.execute();
 assert.equal(f.actor.system.resources.focus.value,1);
 assert.equal(f.rolls.length,1);assert.equal(f.payments.length,1);
 assert.equal(f.rolls[0].statistic,'performance');assert.equal(f.rolls[0].type,'check');
 assert.ok(f.rolls[0].traits.includes('auditory'));assert.ok(f.rolls[0].options.includes('action:perform:singing'));
 const saves=f.source.flags[TOOL].targetHelper.saveVariants.null.saves;
 assert.deepEqual(saves,before);
 const record=f.source.flags[ID].counterPerformance.cast;
 assert.equal(record.performanceMessageUuid,'ChatMessage.performance');
 assert.equal(record.results[0].targetUuid,'Scene.scene.Token.a');
 assert.equal(record.results[0].original.roll,before.a.roll);
 assert.equal(record.results[0].effectiveTotal,25);
 assert.equal(record.results[1].effectiveTotal,29);
 assert.equal(f.message.flags[ID].counterPerformance.status,'done');
 assert.equal(f.message.flags[ID].counterPerformance.results,undefined);
 assert.equal(f.message.flags[ID].counterPerformanceInput.targets,undefined);
 assert.equal(f.message.flags[ID].counterPerformanceInput.source,undefined);
});

test('closing the form or ticking nobody never calls native Cast',async()=>{
 const closed=fixture({setup:null});await closed.cast();
 const empty=fixture({setup:{performance:'singing',targets:[]}});await assert.rejects(empty.cast(),/没有勾选/);
 for(const f of [closed,empty]){assert.equal(f.casts.length,0);assert.equal(f.actor.system.resources.focus.value,2);assert.equal(f.provider.captureCast(f.item),undefined);}
});

test('original natural 20 success is not worsened by a higher Performance total',async()=>{
 const f=fixture({total:26,die:11});f.source.flags[TOOL].targetHelper.saveVariants.null.dc=20;
 f.source.flags[TOOL].targetHelper.saveVariants.null.saves.a=row(20,20,'criticalSuccess');
 await f.cast();await f.execute();const result=f.source.flags[TOOL].targetHelper.saveVariants.null.saves.a;
 assert.equal(result.success,'criticalSuccess');assert.equal(result.value,20);
});

test('Performance natural 20 and natural 1 use their own dice with original save adjustments',async()=>{
 for(const [total,die,want]of [[22,20,'criticalSuccess'],[32,1,'success']]){
  const f=fixture({total,die});await f.cast();await f.execute();
  assert.equal(f.source.flags[ID].counterPerformance.cast.results[0].success,want);
  assert.equal(f.source.flags[TOOL].targetHelper.saveVariants.null.saves.a.die,10);
 }
 const f=fixture({total:18,die:20});await f.cast();await f.execute();
 assert.equal(f.source.flags[ID].counterPerformance.cast.results[0].success,'success');
});

test('visual performance uses current native variant and traits, and only explicitly selected targets change',async()=>{
 const f=fixture({setup:{performance:'dance',targets:['Scene.scene.Token.a']}});await f.cast();await f.execute();
 assert.ok(f.rolls[0].traits.includes('move'));assert.ok(f.rolls[0].traits.includes('visual'));assert.ok(!f.rolls[0].traits.includes('auditory'));
 assert.equal(f.source.flags[ID].counterPerformance.cast.results.length,1);
});

test('changing an original result during Performance stops writeback and never retries the roll',async()=>{
 const f=fixture();f.setRunNative(async(...args)=>{const result=await f.runNative(...args);f.source.flags[TOOL].targetHelper.saveVariants.null.saves.a=row(19);return result;});
 await f.cast();await assert.rejects(f.execute(),/改变/);await f.execute();
 assert.equal(f.rolls.length,1);assert.equal(f.message.flags[ID].counterPerformance.status,'uncertain');
 assert.equal(f.source.flags[TOOL].targetHelper.saveVariants.null.saves.a.value,19);
});

test('a second queued cast cannot roll again for original saves already resolved by another cast',async()=>{
 const f=fixture({total:5});await f.cast();const input=clone(f.message.flags[ID].counterPerformanceInput);
 await f.execute();
 const message=document({...f.message,id:'second',uuid:'ChatMessage.second',flags:{pf2e:clone(f.message.flags.pf2e),[ID]:{nativeCast:{id:'payment-2'},counterPerformanceInput:input}}});
 f.game.messages.set(message.id,message);
 await assert.rejects(f.provider.executeUsage({...f.ctx,message}),/使用过/);
 assert.equal(f.rolls.length,1);assert.equal(f.payments.length,1);
});

test('display cards and consume:false bypass settlement and never acquire a payment',async()=>{
 const f=fixture();delete f.message.flags[ID].nativeCast;
 await f.provider.interceptCast({item:f.item,entry:f.entry,options:{consume:false}},async()=>{f.casts.push('display');});
 await f.execute();assert.equal(f.rolls.length,0);assert.equal(f.payments.length,0);assert.equal(f.choices.length,0);assert.equal(f.setups.length,0);
});

test('a same-name spell from a different source is not intercepted',async()=>{
 const f=fixture();f.item.sourceId='Compendium.other.Item.counter';let called=0;
 await f.provider.interceptCast({item:f.item,entry:f.entry,options:{}},async()=>called++);
 assert.equal(called,1);assert.equal(f.choices.length,0);assert.equal(f.provider.resolveAction(f.item),null);
});

test('other worlds retain native Cast without provider match, capture or chat hooks',async()=>{
 const f=fixture();f.game.world.id='av';let casts=0,hooks=0;
 await f.provider.interceptCast({item:f.item,options:{}},async()=>casts++);
 f.provider.register({Hooks:{on:()=>hooks++}});
 assert.equal(casts,1);assert.equal(f.choices.length,0);assert.equal(f.provider.matches(f.item),false);
 assert.equal(f.provider.resolveAction(f.item),null);assert.equal(f.provider.captureCast(f.item),undefined);assert.equal(hooks,0);
});

test('an applied target retains applied flags and gets an explicit Undo and BUFF correction notice',async()=>{
 const f=fixture({applied:{a:{0:true}}});await f.cast();await f.execute();
 assert.deepEqual(f.source.flags[TOOL].targetHelper.applied,{a:{0:true}});
 const result=f.source.flags[ID].counterPerformance.cast.results[0];assert.equal(result.damageAlreadyApplied,true);
 const html=f.provider.resultHTML(f.source);assert.match(html,/撤销/);assert.match(html,/状态/);
 assert.match(html,/data-counter-performance-message="performance"/);assert.doesNotMatch(html,/data-counter-performance-message="source"/);
});

test('each original target follows live Toolbelt application and Undo without rewriting its comparison',async()=>{
 const f=fixture({applied:{b:{0:true}}});await f.cast();await f.execute();
 const records=clone(f.source.flags[ID]),helper=f.source.flags[TOOL].targetHelper;
 const notices=()=>Array.from(f.provider.resultHTML(f.source).matchAll(/<li>(.*?)<\/li>/gs),([,text])=>text.includes('Toolbelt 已标记'));
 assert.deepEqual(notices(),[false,true]);
 helper.applied={a:{0:false,1:true},b:{0:false}};assert.deepEqual(notices(),[true,false]);
 helper.applied={};assert.deepEqual(notices(),[false,false]);
 helper.applied={a:[false,true],b:{0:false}};assert.deepEqual(notices(),[true,false]);
 f.game.user=f.user;f.tokens.get(BOTH[0]).hidden=true;assert.deepEqual(notices(),[false]);
 assert.deepEqual(f.source.flags[ID],records);assert.equal(f.rolls.length,1);assert.equal(f.payments.length,1);
});

test('an unavailable Toolbelt applied map only supports a historical notice from a recorded application',async()=>{
 const f=fixture({applied:{a:{0:true}}});await f.cast();await f.execute();
 const helper=f.source.flags[TOOL].targetHelper,record=f.source.flags[ID].counterPerformance.cast;
 delete record.settlement;delete record.results[1].damageAlreadyApplied;
 const history=clone(record);
 for(const applied of [undefined,null,{a:{0:'unknown'}}]){
  helper.applied=applied;
  const html=f.provider.resultHTML(f.source);
  assert.match(html,/结算时已标记伤害/);assert.doesNotMatch(html,/如需更正先 Undo/);
  assert.equal((html.match(/结算时已标记伤害/g)??[]).length,1);
 }
 helper.applied={};assert.doesNotMatch(f.provider.resultHTML(f.source),/撤销|结算时已标记伤害/);
 assert.deepEqual(record,history);
});

test('native Undo refreshes the exact target receipt while the Toolbelt mark stays set',async()=>{
 let lifecycle;
 const f=fixture({applied:{a:{0:true}},damageReceiptsFor:source=>lifecycle.damageReceiptsFor(source)});
 const events=new Map(),refreshed=[];
 lifecycle=createActivityResultLifecycle({game:f.game,refresh:source=>refreshed.push(source.id)});
 lifecycle.register({Hooks:{on:(event,hook)=>events.set(event,hook)}});
 f.source.logged=true;await f.cast();await f.execute();
 const receipt={id:'receipt',uuid:'ChatMessage.receipt',blind:false,whisper:[],speaker:{actor:'a',scene:'scene',token:'a'},
  flags:{pf2e:{appliedDamage:{uuid:'Actor.a',isHealing:false},context:{type:'damage-taken',options:[ID+':source:source:0']}}}};
 const html=()=>f.provider.resultHTML(f.source),history=clone(f.source.flags[ID]);
 f.game.messages.set(receipt.id,receipt);await events.get('createChatMessage')(receipt);
 assert.match(html(),/data-counter-performance-message="receipt">伤害结果<\/a>上使用撤销/);
 receipt.flags.pf2e.appliedDamage.isReverted=true;events.get('updateChatMessage')(receipt);
 assert.match(html(),/伤害结果<\/a>已撤销/);assert.doesNotMatch(html(),/使用撤销/);
 assert.deepEqual(refreshed,['source','source']);assert.equal(f.source.flags[TOOL].targetHelper.applied.a[0],true);
 const other={...receipt,id:'other',uuid:'ChatMessage.other',speaker:{...receipt.speaker,token:'other'}};
 f.game.messages.set(other.id,other);await events.get('createChatMessage')(other);
 assert.match(html(),/伤害结果<\/a>已撤销/);assert.doesNotMatch(html(),/message="other"/);
 for(const speaker of [{...receipt.speaker}, {actor:'a'}]){
  other.speaker=speaker;assert.doesNotMatch(html(),/message="(receipt|other)"|已撤销/);
 }
 f.game.messages.delete(other.id);events.get('deleteChatMessage')(other);
 for(const change of [{whisper:['gm']},{visible:false},{isContentVisible:false}]){
  Object.assign(receipt,change);f.game.user=f.user;
  assert.doesNotMatch(html(),/message="receipt"|已撤销/);Object.assign(receipt,{whisper:[],visible:true,isContentVisible:true});
 }
 Object.assign(receipt,{whisper:['gm'],visible:true,isContentVisible:true});f.game.user=f.gm;
 assert.match(html(),/data-counter-damage-receipt data-counter-performance-message="receipt">伤害结果<\/a>已撤销/);
 receipt.flags.pf2e.context.options.push(ID+':source:other:0');assert.doesNotMatch(html(),/message="receipt"|已撤销/);
 f.game.messages.delete(receipt.id);events.get('deleteChatMessage')(receipt);
 assert.match(html(),/Toolbelt 已标记/);assert.deepEqual(f.source.flags[ID],history);
});

test('a receipt change refreshes the open source popout even when the historical source is outside the chat log',async t=>{
 const f=fixture();await f.cast();await f.execute();f.source.logged=false;
 const renders=[],events=new Map(),old=globalThis.CONFIG;
 t.after(()=>{globalThis.CONFIG=old;});
 class Popout{constructor(message,rendered=true){Object.assign(this,{message,rendered});}render(){renders.push(this.message);}}
 globalThis.CONFIG={ChatMessage:{popoutClass:Popout}};
 f.source.apps={source:new Popout(f.source),closed:new Popout(f.source,false),other:new Popout(f.message),sheet:{message:f.source,rendered:true,render(){assert.fail('unrelated source sheet');}}};
 const lifecycle=createActivityResultLifecycle({game:f.game,refresh:()=>assert.fail('historical source is outside the log')});
 lifecycle.register({Hooks:{on:(event,fn)=>events.set(event,fn)}});
 const receipt={id:'receipt',flags:{pf2e:{appliedDamage:{uuid:'Actor.a',isReverted:true},context:{type:'damage-taken',options:[ID+':source:source:0']}}}};
 events.get('updateChatMessage')(receipt);assert.deepEqual(renders,[f.source]);
 delete f.source.flags[ID].counterPerformance;events.get('updateChatMessage')(receipt);
 assert.deepEqual(renders,[f.source]);
});

test('original save changes while the player selects or rolls prevent overwrite and automatic retry',async()=>{
 const f=fixture();await f.cast();f.source.flags[TOOL].targetHelper.saveVariants.null.saves.a=row(20);
 await assert.rejects(f.execute(),/改变/);assert.equal(f.rolls.length,0);
 assert.equal(f.source.flags[TOOL].targetHelper.saveVariants.null.saves.a.value,20);
});

test('cancelling Performance after accepted Cast records the spent spell without rolling again',async()=>{
 const f=fixture({cancelRoll:true});await f.cast();const result=await f.execute();await f.execute();
 assert.equal(f.actor.system.resources.focus.value,1);assert.equal(f.rolls.length,1);assert.equal(result.status,'cancelled');
 assert.equal(f.message.flags[ID].counterPerformance.status,'cancelled');
 assert.equal(f.source.flags[TOOL].targetHelper.saveVariants.null.saves.a.value,17);
});

test('another Toolbelt version can supply original saves for a separate comparison',async()=>{
 for(const version of ['3.61.3','4.0.0']){
  const f=fixture();f.game.modules.get(TOOL).version=version;await f.cast();await f.execute();
  assert.equal(f.casts.length,1);assert.equal(f.source.flags[ID].counterPerformance.cast.results[0].effectiveTotal,25);assert.equal(f.source.flags[TOOL].targetHelper.saveVariants.null.saves.a.value,17);
 }
});

test('private saves, an inactive Toolbelt and missing original dice allow one native manual cast',async()=>{
 for(const change of [f=>f.source.blind=true,f=>f.game.modules.get(TOOL).active=false,f=>f.source.flags[TOOL].targetHelper.saveVariants.null.saves={}]){
  const f=fixture();change(f);await f.cast();assert.equal(f.casts.length,1);assert.equal(f.setups.length,0);assert.equal(f.provider.captureCast(f.item),undefined);
 }
});

test('the cast points to the original save and leaves the comparisons and roll link on that save',async()=>{
 const f=fixture();await f.cast();await f.execute();const events=new Map();
 const stop=f.provider.register({Hooks:{on:(name,fn)=>(events.set(name,fn),name),off:name=>events.delete(name)}});
 let html='';events.get('renderChatMessageHTML')(f.message,{querySelector:()=>null,insertAdjacentHTML:(_position,value)=>html=value});
 assert.match(html,/data-counter-performance-message="source"/);assert.doesNotMatch(html,/data-counter-performance-message="(?:performance|cast)"|<li>|<select|17|25|29|撤销/);
 stop();assert.equal(events.size,0);
});

test('result links open the exact saved native chat message',async()=>{
 const f=fixture();await f.cast();await f.execute();const hooks=new Map(),listeners=new Map(),opened=[];
 const node={dataset:{counterPerformanceMessage:'source'},addEventListener:(event,fn)=>listeners.set(event,fn)};
 const old=globalThis.CONFIG;
 try{
  class Popout {constructor(options){opened.push(options.message);}render(options){assert.deepEqual(options,{force:true});}}
  globalThis.CONFIG={ChatMessage:{popoutClass:Popout}};
  f.provider.register({Hooks:{on:(name,fn)=>hooks.set(name,fn)}});
  hooks.get('renderChatMessageHTML')(f.message,{querySelector:()=>null,insertAdjacentHTML(){},querySelectorAll:()=>[node]});
  assert.equal(typeof listeners.get('click'),'function');listeners.get('click')({preventDefault(){}});
  assert.deepEqual(opened,[f.source]);
  f.source.isContentVisible=false;listeners.get('click')({preventDefault(){}});
  assert.deepEqual(opened,[f.source]);
 }finally{globalThis.CONFIG=old;}
});

test('the real owner operation runs one native Performance on the casting player and binds its durable result',async()=>{
 const f=fixture(),hooks=new Map(),ownerHandlers=new Map(),gmHandlers=new Map();let seq=0,nativeRolls=0;
 const Hooks={on(event,fn){const id=++seq;hooks.set(id,{event,fn});return id;},off(_event,id){hooks.delete(id);},call(event,...args){for(const entry of [...hooks.values()])if(entry.event===event)entry.fn(...args);}};
 const ownerGame={...f.game,user:f.user},fromUuid=async uuid=>uuid===f.actor.uuid?f.actor:uuid===f.item.uuid?f.item:f.tokens.get(uuid);
 class Message {
  constructor(data){Object.assign(this,data);if(typeof this.author==='string')this.author=f.game.users.get(this.author);}toObject(){return {...this};}
  static async create(data){const check=new Message({...data,id:'performance',uuid:'ChatMessage.performance'});f.game.messages.set(check.id,check);Hooks.call('createChatMessage',check);return check;}
 }
 f.actor.getStatistic=statistic=>{
  assert.equal(statistic,'performance');
  return {check:{roll:async parameters=>{
   nativeRolls++;assert.equal(ownerGame.user,f.user);assert.equal(parameters.createMessage,false);
   let accept;const accepted=new Promise(resolve=>accept=resolve),app={context:{options:parameters.extraRollOptions},resolve:accept};Hooks.call('renderCheckModifiersDialog',app);await app.resolve(true);assert.equal(await accepted,true);
   const roll={total:25,_evaluated:true,dice:[{faces:20,total:12}],toJSON:()=>({class:'CheckRoll',total:25,options:{type:'skill-check'},terms:[{class:'Die',faces:20,total:12}]})};
   const raw=new Message({author:f.user.id,speaker:{actor:f.actor.id},blind:false,whisper:[],rolls:[roll],flags:{pf2e:{origin:{uuid:f.item.uuid,actor:f.actor.uuid},context:{type:'skill-check',options:[...parameters.extraRollOptions,'check:statistic:performance']}}}});
   await parameters.callback(roll,undefined,raw);return roll;
  }}};
 };
 const owner=createNativeOwnerOperations({game:ownerGame,fromUuid,scope:'counter-performance'}),gm=createNativeOwnerOperations({game:f.game,fromUuid,scope:'counter-performance'});
 const ownerSocket={register:(name,fn)=>ownerHandlers.set(name,fn),executeAsUser:(name,_user,payload)=>gmHandlers.get(name).call({socketdata:{userId:f.user.id}},payload)};
 const gmSocket={register:(name,fn)=>gmHandlers.set(name,fn),executeAsUser:(name,_user,payload)=>ownerHandlers.get(name).call({socketdata:{userId:f.gm.id}},payload)};
 owner.register({Hooks,socket:ownerSocket});gm.register({Hooks,socket:gmSocket});f.setRunNative(gm.run);
 const old=globalThis.CONFIG;
 try{
  globalThis.CONFIG={ChatMessage:{documentClass:Message}};
  await f.cast();await f.execute();await f.execute();assert.equal(nativeRolls,1);
  assert.equal(f.source.flags[ID].counterPerformance.cast.results[0].effectiveTotal,25);assert.equal(f.source.flags[TOOL].targetHelper.saveVariants.null.saves.a.value,17);
  const operation=Object.values(f.message.flags[ID].nativeOwnerOperations)[0];assert.equal(operation.status,'done');assert.equal(operation.scope,'counter-performance');assert.equal(operation.userId,'owner');
  assert.equal(f.game.messages.get('performance').flags[ID].nativeOwnerOperation.activityMessageId,'cast');
 }finally{globalThis.CONFIG=old;}
});

test('private Cast or explicit manual settlement never starts a public Performance or claims the spell again',async()=>{
 for(const chooseManual of [true,false]){
  const f=fixture({setup:'manual'});if(!chooseManual)f.game.settings.get=()=>'blind';
  await f.cast();await f.execute();assert.equal(f.casts.length,1);assert.equal(f.setups.length,chooseManual?1:0);assert.equal(f.rolls.length,0);assert.equal(f.payments.length,0);
  assert.equal(f.provider.matchCast(f.item),false);assert.equal(f.provider.resolveAction(f.item,f.message),null);
 }
});

test('GM can record a manual choice on the original without changing its Toolbelt outcome, damage or dice',async()=>{
 const f=fixture({applied:{a:{0:true}}});const helper=clone(f.source.flags[TOOL]);
 await f.cast();await f.execute();const hooks=new Map(),listeners=new Map();
 const select={dataset:{counterCast:'cast',counterToken:'a'},value:'performance',addEventListener:(key,fn)=>listeners.set(key,fn)};
 f.provider.register({Hooks:{on:(key,fn)=>hooks.set(key,fn)}});
 hooks.get('renderChatMessageHTML')(f.source,{querySelector:()=>null,insertAdjacentHTML(){},querySelectorAll:key=>key.startsWith('select')?[select]:[]});
 await listeners.get('change')();assert.equal(f.source.flags[ID].counterPerformance.cast.selections.a,'performance');
 assert.deepEqual(f.source.flags[TOOL],helper);assert.equal(f.rolls.length,1);
 f.game.user=f.user;assert.match(f.provider.resultHTML(f.source),/已选：表演/);assert.doesNotMatch(f.provider.resultHTML(f.source),/<select/);
 assert.doesNotMatch(f.provider.resultHTML(f.message),/已选|<li>|17|25|29/);
});

test('private or unavailable source and roll cards never expose their comparison on another card',async()=>{
 const f=fixture();await f.cast();await f.execute();f.game.user=f.user;
 const check=f.game.messages.get('performance');
 for(const field of ['visible','isContentVisible','blind','whisper']){
  const value=f.source[field];f.source[field]={visible:false,isContentVisible:false,blind:true,whisper:['gm']}[field];
  assert.doesNotMatch(f.provider.resultHTML(f.message),/data-counter-performance-message|<li>|17|25|29/);
  assert.equal(f.provider.resultHTML(f.source),'');f.source[field]=value;
 }
 f.source.flags[TOOL].targetHelper.private=true;
 assert.doesNotMatch(f.provider.resultHTML(f.message),/data-counter-performance-message|17|25|29/);
 assert.equal(f.provider.resultHTML(f.source),'');f.source.flags[TOOL].targetHelper.private=false;
 check.isContentVisible=false;
 assert.doesNotMatch(f.provider.resultHTML(f.source),/performance|17|25|29/);
 check.isContentVisible=true;
 f.message.blind=true;assert.equal(f.provider.resultHTML(f.source),'');f.message.blind=false;
 f.tokens.get(BOTH[0]).hidden=true;
 assert.doesNotMatch(f.provider.resultHTML(f.source),/原豁免 17/);
 assert.match(f.provider.resultHTML(f.source),/原豁免 29/);
 f.source.flags[TOOL].targetHelper.saveVariants.null.saves.b.private=true;
 assert.doesNotMatch(f.provider.resultHTML(f.source),/原豁免 29/);
 f.game.messages.delete(f.source.id);
 assert.doesNotMatch(f.provider.resultHTML(f.message),/data-counter-performance-message|17|25|29/);
});

test('old completed cast snapshots use the source link and historical settlements keep their recorded outcome',async()=>{
 const f=fixture();await f.cast();await f.execute();
 const record=f.source.flags[ID].counterPerformance.cast;
 delete record.settlement;
 Object.assign(f.message.flags[ID].counterPerformance,clone(record),{result:'旧版重复说明'});
 f.game.user={id:'second-gm',isGM:true};
 assert.match(f.provider.resultHTML(f.message),/查看原豁免/);
 assert.doesNotMatch(f.provider.resultHTML(f.message),/表演已完成|旧版重复说明|原豁免 17|<li>|<select/);
 assert.match(f.provider.resultHTML(f.source),/此前卡上已按 25（成功）结算/);
 record.settlement='manual';
 assert.doesNotMatch(f.provider.resultHTML(f.source),/<select/);
 f.source.isContentVisible=false;
 assert.equal(f.provider.resultHTML(f.message),'');
});
