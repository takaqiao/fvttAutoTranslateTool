import test from 'node:test';
import assert from 'node:assert/strict';
import {MODULE_ID as M,SOURCES,ATTUNEMENT_EFFECT_SOURCE,readAttunement,levelDC} from '../scripts/rules.mjs';
import {getCycleTrigger,getCycleContext,addCycleReactionButtons} from '../scripts/cycle-automation.mjs';
import {createCycleCoordinator} from '../scripts/cycle-coordinator.mjs';
import {prepareAttunementEffect,createThirdPartyDailies} from '../scripts/dailies-integration.mjs';
import {createCampaignDailies} from '../scripts/daily-feats.mjs';
import {createUsageExecutor,executeActorAction,trackCircadianNight,onFullRest} from '../scripts/runtime.mjs';

function patch(object,changes){
 for(const [path,value] of Object.entries(changes)){
  const fields=path.split('.');let target=object;
  for(const field of fields.slice(0,-1))target=target[field]??={};
  target[fields.at(-1)]=structuredClone(value);
 }
 return object;
}

for(const state of ['available','full','recovery failure'])test(`actual Breath with a native frequency receipt: ${state}`,async()=>{
 const user={id:'owner'},item={uuid:'Actor.hero.Item.feat',sourceId:SOURCES.breath,system:{frequency:{value:0,max:1}},async update(data){return patch(this,data);}};
 const actor={type:'character',uuid:'Actor.hero',items:[item],system:{resources:{focus:{value:state==='full'?2:0,max:2}}},testUserPermission:()=>true,
  async update(data){if(state==='recovery failure')throw Error('no write');return patch(this,data);}};
 const use=()=>executeActorAction(actor,'breath',{},user,{frequencyReceipt:{userId:user.id,itemUuid:item.uuid,before:1,after:0}});
 if(state==='recovery failure')await assert.rejects(use(),/no write/);else await use();
 assert.equal(item.system.frequency.value,state==='available'?0:1);assert.equal(actor.system.resources.focus.value,state==='full'?2:state==='available'?1:0);
});

test('published Cycle action reads native or legacy attunement and offers a reaction only on the pending target roll',async()=>{
 const actor={id:'a',uuid:'Actor.a',level:6,isOwner:true},token={uuid:'Scene.s.Token.t'};
 actor.items=[{actor,type:'action',sourceId:SOURCES.cycle},{actor,type:'feat',sourceId:SOURCES.attunement}];
 const item={system:{traits:{value:['earth']}}},damage={instances:[{}],total:11};
 const message={id:'roll',isDamageRoll:true,item,rolls:[damage],flags:{pf2e:{context:{target:{token:token.uuid}}}}};
 const buttons=[],root={querySelector:()=>({append:b=>buttons.push(b)}),querySelectorAll:()=>[],ownerDocument:{createElement:()=>({dataset:{},addEventListener(_name,handler){this.click=handler;}})}};
 for(const energy of [{trait:'earth',damage:'bludgeoning'},'earth']){
  actor.flags={pf2e:{cultivator:{energy}}};
  assert.deepEqual(getCycleTrigger(actor,{damage,item}),{trait:'earth',damageType:'bludgeoning',level:6});
  assert.equal(getCycleContext(actor,message,{token}).status,'ready');
 }
 const uses=[];addCycleReactionButtons(message,root,{targets:[{actor,token}],onUse:(_a,source)=>uses.push(source)});
 await buttons[0].click({preventDefault(){},stopPropagation(){}});
 assert.deepEqual(uses,[{messageId:'roll',rollIndex:0,tokenUuid:token.uuid,trait:'earth'}]);
 message.flags[M]={cycleApplications:[{actorUuid:actor.uuid,rollIndex:0,applied:true}]};
 addCycleReactionButtons(message,root,{targets:[{actor,token}],onUse:()=>assert.fail('already applied')});assert.equal(buttons.length,1);
 actor.flags.pf2e.cultivator.energy={trait:'earth',damage:'fire'};assert.equal(getCycleTrigger(actor,{damage,item}),null);
 actor.flags.pf2e.cultivator.energy={trait:'void',damage:'void'};item.system.traits.value=['vitality','void'];
 assert.deepEqual(getCycleTrigger(actor,{damage,item}).choices.map(c=>c.trait),['void','vitality']);
 actor.flags={};actor.items.push({type:'effect',flags:{[M]:{kind:'attunement',trait:'void',damageType:'void'}}});
 assert.equal(readAttunement(actor).damageType,'void');actor.items.at(-1).isExpired=true;assert.equal(readAttunement(actor),null);
});

test('daily preparation preselects the published object choice and converts only source-matched spell IDs',async()=>{
 const actor={type:'character',items:[{id:'real',type:'spell',sourceId:SOURCES.swordQiSpell},{id:'other',type:'spell',name:'Sword Qi Wave'}]};
 const choice={key:'ChoiceSet',flag:'energyAttunement',prompt:'Choose a trait.',choices:[{value:{trait:'wood',damageType:'piercing'},label:'Wood'}]};
 const effect=await prepareAttunementEffect(actor,'wood',async uuid=>{assert.equal(uuid,ATTUNEMENT_EFFECT_SOURCE);return {system:{rules:[choice]}}});
 assert.deepEqual(effect.system.rules[0].selection,choice.choices[0].value);assert.equal(effect.system.rules[0].prompt,choice.prompt);
 assert.deepEqual(effect.system.rules.filter(r=>r.key==='ActiveEffectLike').map(r=>[r.path,r.value]),[
  ['flags.pf2e.cultivator.energy.trait','{item|flags.pf2e.rulesSelections.energyAttunement.trait}'],
  ['flags.pf2e.cultivator.energy.damage','{item|flags.pf2e.rulesSelections.energyAttunement.damageType}']]);
 actor.items.push({id:'later',type:'spell',sourceId:SOURCES.swordQiSpell});
 assert.deepEqual(effect.system.rules.find(r=>r.key==='DamageAlteration').selectors,['real-damage']);assert.match(effect.system.description.value,/之后取得/);
 assert.deepEqual((await prepareAttunementEffect(actor,'fire',async()=>null)).flags[M].spellIds,['real','later']);
 assert.equal(readAttunement({}),null);
});

test('a strike-effect failure keeps the applied incoming damage receipt and never replays the reaction',async()=>{
 const gm={id:'gm',isGM:true,active:true},owner={id:'owner',active:true},actor={id:'hero',uuid:'Actor.hero',type:'character',testUserPermission:()=>true,items:new Map(),async update(changes){return patch(this,changes);}};
 const context={actorUuid:actor.uuid,messageId:'damage',rollIndex:0,tokenUuid:null};
 const pending={...context,status:'claimed',nonce:'0123456789abcdef',reactionId:'exact',timing:{combatId:'combat',combatantId:'turn',endRound:2}};
 actor.flags={[M]:{cyclePending:pending}};
 const message={id:'damage',isDamageRoll:true,rolls:[{}],flags:{},async update(changes){return patch(this,changes);}};
 const game={user:gm,users:Object.assign(new Map([[gm.id,gm],[owner.id,owner]]),{activeGM:gm}),actors:new Map([[actor.id,actor]]),messages:new Map([[message.id,message]]),combat:{id:'combat',started:true,round:1,turn:0,turns:[{id:'turn'}]}};
 let attempts=0;
 const coordinator=createCycleCoordinator({game,fromUuid:async()=>actor,onEffect:async()=>{attempts++;throw Error('response lost');}});
 await assert.rejects(coordinator.complete({context,claim:pending,applied:true},owner),/response lost/);
 assert.equal(actor.flags[M].cyclePending.incoming,'applied');assert.equal(actor.flags[M].cyclePending.strike,'uncertain');
 assert.equal(message.flags[M].cycleApplications[0].applied,true);
 await coordinator.complete({context,claim:pending,applied:true},owner);assert.equal(attempts,1);
 const review={reactionId:pending.reactionId,incoming:'applied',strike:'not-applied'};
 await assert.rejects(executeActorAction(actor,'review-cycle',review,owner),/只有 GM/);
 await assert.rejects(executeActorAction(actor,'review-cycle',{...review,reactionId:'another'},gm),/状态已改变/);
 await executeActorAction(actor,'review-cycle',review,gm);
 await coordinator.complete({context,claim:pending,applied:true},owner);assert.equal(actor.flags[M].cyclePending.status,'reviewed');assert.equal(attempts,1);
});

test('locked DC and text-only magic items cannot enter either the daily or maintenance preparation',async()=>{
 const item=(id,value)=>({id,type:'equipment',quantity:1,isMagical:true,system:{description:{value}}});
 const items=[item('locked','@Check[reflex|dc:15|immutable]'),item('text','DC 15'),item('usable','@Check[reflex|dc:15]')];
 const actor={type:'character',uuid:'Actor.a',items:new Map(items.map(i=>[i.id,i])),testUserPermission:()=>true};
 actor.items.set('feat',{id:'feat',type:'feat',sourceId:SOURCES.legend});
 const [daily]=createThirdPartyDailies();assert.deepEqual(daily.rows(actor)[0].options.map(i=>i.value),['','usable']);
 for(const itemId of ['locked','text'])await assert.rejects(executeActorAction(actor,'legend',{itemIds:[itemId]},{id:'gm',isGM:true}),/可调整/);
 let created;actor.createEmbeddedDocuments=async(_kind,docs)=>{created=docs[0];};
 await executeActorAction(actor,'legend',{itemIds:['usable']},{id:'gm',isGM:true});assert.deepEqual(created.flags[M].itemIds,['usable']);
});

test('Arcane Evolution distinguishes repertoires and usable ranks for each choice in the public Dailies rows',()=>{
 const [daily]=createCampaignDailies(),entries=['a','b'].map((id,n)=>({id,name:'Entry '+id,type:'spellcastingEntry',system:{prepared:{value:'spontaneous'},tradition:{value:'arcane'},slots:{['slot'+(n+1)]:{max:1}}}}));
 const learned='Compendium.pf2e.spells-srd.Item.learned',spell=(id,entry,level,uuid)=>({id,name:'Spell '+id,type:'spell',sourceId:uuid,system:{location:{value:entry},level:{value:level},traits:{value:[]}}});
 const actor={type:'character',items:[...entries,spell('one','a',1,learned),spell('two','b',2),spell('unavailable','b',4)],flags:{[M]:{arcaneEvolutionLearned:[{learned:true,uuid:learned,name:'Known'}]}}};
 const rows=Object.fromEntries(daily.rows(actor).map(r=>[r.slug,r]));
 assert.deepEqual(rows.signature.options.map(r=>r.label),['Spell one（Entry a）','Spell two（Entry b）']);
 assert.deepEqual(rows.learned.options.map(r=>r.label),['Known（Entry b）']);
 assert.deepEqual(rows.rank.options.map(r=>r.label),['1环（Entry a）','2环（Entry b）']);
});

test('a loaded Dailies without a registration API still clears manual preparations at native rest',async t=>{
 const old=globalThis.game;t.after(()=>globalThis.game=old);globalThis.game={time:{worldTime:42},modules:new Map([['pf2e-dailies',{active:true}]])};
 const items=[{id:'manual',type:'effect',flags:{[M]:{kind:'legend'}}},{id:'temporary',type:'effect',flags:{[M]:{kind:'attunement'},'pf2e-dailies':{temporary:true}}}];
 const actor={type:'character',uuid:'Actor.a',items,flags:{},testUserPermission:()=>true,async deleteEmbeddedDocuments(_type,ids){this.items=this.items.filter(i=>!ids.includes(i.id));}};
 await onFullRest(actor,(_id,action,body)=>executeActorAction(actor,action,body,{id:'owner'}));
 assert.deepEqual(actor.items.map(i=>i.id),['temporary']);
});

function restFixture(t,{degree=2,hp=5,max=40,drained=3}={}){
 const previous=globalThis.game;t.after(()=>{globalThis.game=previous;});
 const user={id:'player'},actor={id:'a',uuid:'Actor.a',type:'character',level:5,flags:{},items:[{sourceId:SOURCES.circadian}],testUserPermission:()=>true,
  skills:{survival:{rank:3}},system:{abilities:{con:{mod:2}},attributes:{hp:{value:hp,max}}},drained,fatigued:true,spells:0,
  async update(changes){return patch(this,changes);},hasCondition(condition){return !!this[condition];},
  getCondition(){return this.drained?{id:'drain',value:this.drained}:null;},async decreaseCondition(condition){if(condition==='drained')this.drained--;else this[condition]=false;},
  async increaseCondition(){this.drained++;}};
 const message={id:'check',actor,speaker:{actor:actor.id},author:user,rolls:[{options:{degreeOfSuccess:degree}}],flags:{pf2e:{context:{type:'skill-check',domains:['survival'],options:['action:third-party-circadian'],dc:{value:levelDC(5)}}}},async update(changes){return patch(this,changes);}};
 globalThis.game={time:{worldTime:100000},messages:new Map([[message.id,message]]),modules:new Map()};
 const partial=()=>executeActorAction(actor,'rest',{eligible:true,messageId:message.id},user);
 const finished=()=>onFullRest(actor,(_id,action,payload)=>executeActorAction(actor,action,payload,user));
 const night=()=>trackCircadianNight(async()=>{
  actor.system.attributes.hp.value=Math.min(max,actor.system.attributes.hp.value+10);
  if(actor.drained)actor.drained--;actor.fatigued=false;actor.spells++;
  await finished();
 },{actors:[actor]});
 return {actor,user,partial,night,finished};
}
for(const [degree,paid] of [[2,5],[3,10]])test(`native overnight rest restores the unpaid HP and spells after degree ${degree}, and removes drained once`,async t=>{
 const {actor,partial,night,finished}=restFixture(t,{degree});
 await partial();const receipt=actor.flags[M].partialRest;assert.equal(receipt.healed,paid);assert.equal(receipt.drainedReduced,1);assert.equal(actor.drained,2);
 await night();assert.equal(actor.system.attributes.hp.value,15);assert.equal(actor.spells,1);assert.equal(actor.drained,2);
 assert.equal(actor.flags[M].partialRest.night.hpCorrected,paid);assert.equal(actor.flags[M].partialRest.night.status,'accounted');
 await finished();assert.equal(actor.system.attributes.hp.value,15);assert.equal(actor.drained,2);
});
test('only actual overnight recovery with a matching start can change previously credited health',async t=>{
 const {actor,partial,finished}=restFixture(t,{hp:38});await partial();assert.equal(actor.flags[M].partialRest.healed,2);
 await trackCircadianNight(async()=>[],{actors:[actor]});assert.equal(actor.flags[M].lastNightAt,undefined);
 await finished();assert.equal(actor.system.attributes.hp.value,40);assert.equal(actor.flags[M].partialRest.night.status,'review');assert.equal(actor.flags[M].lastNightAt,100000);
});
test('rest already at the HP cap and a cancelled or overdue Survival verification do not consume healing',async t=>{
 const {actor,user,partial,night}=restFixture(t,{hp:38});await partial();await night();assert.equal(actor.system.attributes.hp.value,40);assert.equal(actor.flags[M].partialRest.night.hpCorrected,0);
 actor.flags={};let choices=0,rolls=0;
 const use=createUsageExecutor({choose:async({title,prompt,user:chooser})=>{choices++;assert.equal(user,chooser);assert.equal(title,'昼夜规律师');assert.match(prompt,/10分钟/);assert.match(prompt,/整夜休息记录/);return 'cancel';},runNative:async()=>{rolls++;}});
 const ctx={actor,user,item:actor.items[0],message:{},action:'rest'};
 assert.equal((await use(ctx)).status,'cancelled');assert.equal(rolls,0);
 actor.flags[M]={lastNightAt:1};await assert.rejects(use(ctx),/自动失败/);assert.equal(choices,1);
});

function publishedDrainedRest(t,{delayed=false,fail=false,degree=3,drained=2}={}){
 const f=restFixture(t,{degree,hp:2,max:50,drained}),a=f.actor;
 a.system.abilities.con.mod=0;
 const previous=globalThis.Hooks,listeners=new Map();
 globalThis.Hooks={on(name,fn){listeners.set(fn,name);return fn;},off(_name,fn){listeners.delete(fn);}};
 t.after(()=>globalThis.Hooks=previous);
 let increases=0;
 a.increaseCondition=async()=>{
  increases++;a.drained++;
  const value=Math.max(0,a.system.attributes.hp.value-5);
  const loseHP=()=>{a.system.attributes.hp.value=value;for(const [fn,name] of listeners)if(name==='updateActor')fn(a,{system:{attributes:{hp:{value}}}});};
  if(delayed)setImmediate(loseHP);else loseHP();
  if(fail)throw Error('condition reply lost');
  return {system:{rules:[{key:'LoseHitPoints'}]}};
 };
 const full=()=>trackCircadianNight(async()=>{
  a.spells++;a.system.attributes.hp.value+=5;
  if(a.drained)a.drained--;
  await f.finished();
 },{actors:a});
 return {...f,full,increases:()=>increases,listeners};
}
for(const [degree,delayed,drained] of [[3,true,2],[2,true,2],[3,false,3]])test(`PF2e restores only missing HP with native drained loss, degree ${degree}, starting drained ${drained}`,async t=>{
 const f=publishedDrainedRest(t,{degree,delayed,drained});await f.partial();await f.full();await new Promise(setImmediate);
 const summary=f.actor.flags[M].partialRest.night;
 assert.equal(f.actor.system.attributes.hp.value,7);assert.equal(f.actor.drained,drained-1);assert.equal(summary.status,'accounted');
 assert.equal(summary.nativeDrainedHPLoss,5);assert.equal(summary.drainedRestored,1);assert.equal(summary.hpCorrected,degree===3?5:2);
 await f.finished();assert.equal(f.increases(),1);assert.equal(f.actor.spells,1);assert.equal(f.listeners.size,0);
});
test('a lost native drained reply records the observed condition and leaves HP for review without replay',async t=>{
 const f=publishedDrainedRest(t,{fail:true});await f.partial();await assert.rejects(f.full(),/condition reply lost/);await f.finished();
 const summary=f.actor.flags[M].partialRest.night;
 assert.equal(summary.status,'review');assert.equal(summary.drainedRestored,1);assert.equal(summary.hpStatus,'review');assert.equal(summary.targetHP,7);
 assert.equal(f.increases(),1);assert.equal(f.actor.drained,1);assert.equal(f.listeners.size,0);
});
test('a failed final HP write preserves confirmed drained restoration and a later hook cannot repeat either step',async t=>{
 const f=publishedDrainedRest(t,{delayed:true,degree:2}),update=f.actor.update;
 f.actor.update=async function(changes){
  if(changes[`flags.${M}.partialRest.night`]?.drainedStatus==='applied'&&'system.attributes.hp.value' in changes)throw Error('HP reply lost');
  return update.call(this,changes);
 };
 await f.partial();await assert.rejects(f.full(),/HP reply lost/);await f.finished();
 const saved=f.actor.flags[M].partialRest.night;
 assert.equal(saved.drainedStatus,'applied');assert.equal(saved.hpStatus,'pending');assert.equal(saved.targetHP,7);
 assert.equal(f.actor.drained,1);assert.equal(f.actor.system.attributes.hp.value,4);assert.equal(f.increases(),1);
});
test('an ordinary native full rest still heals, decreases drained and restores spells without a partial receipt',async t=>{
 const f=publishedDrainedRest(t);await f.full();
 assert.equal(f.actor.system.attributes.hp.value,7);assert.equal(f.actor.drained,1);assert.equal(f.actor.spells,1);
 assert.equal(f.actor.flags[M].lastNightAt,100000);assert.equal(f.actor.flags[M].partialRest,undefined);assert.equal(f.increases(),0);
});
test('the native unrecoverable HP ceiling cannot produce a credited partial heal which never landed',async t=>{
 const f=restFixture(t,{hp:34,max:40}),a=f.actor; a.system.attributes.hp.unrecoverable=5;
 const update=a.update;a.update=function(changes){
  const path='system.attributes.hp.value';if(path in changes)changes={...changes,[path]:Math.min(35,changes[path])};
  return update.call(this,changes);
 };
 await f.partial();assert.equal(a.system.attributes.hp.value,35);assert.equal(a.flags[M].partialRest.healed,1);
});
test('restoring drained lowers the recoverable HP ceiling: 35 actual of 39 planned remains visible for GM review',async t=>{
 const f=restFixture(t,{hp:34,max:40,drained:1}),a=f.actor,hp=a.system.attributes.hp;
 a.flags[M]={partialRest:{status:'applied',messageId:'partial',at:100000,healed:5,drainedReduced:1,drainedId:'drain'}};
 hp.unrecoverable=5;
 a.increaseCondition=async()=>{a.drained++;hp.max=40;hp.value-=5;return {system:{rules:[{key:'LoseHitPoints'}]}};};
 await trackCircadianNight(async()=>{
  hp.max=45;hp.value=40;a.drained=0;await f.finished();
 },{actors:a});
 const s=a.flags[M].partialRest.night;
 assert.equal(hp.value,35);assert.equal(s.targetHP,39);assert.equal(s.effectiveMax,35);assert.equal(s.observedHP,35);
 assert.equal(s.hpCorrected,0);assert.equal(s.hpStatus,'review');assert.equal(s.status,'review');
});
test('overnight HP that is clamped while saving is reported from the actor rather than the planned value',async t=>{
 const f=publishedDrainedRest(t,{degree:2}),a=f.actor,update=a.update;
 a.update=function(changes){
  const path='system.attributes.hp.value';
  if(path in changes&&changes[`flags.${M}.partialRest.night`]?.drainedStatus==='applied')changes={...changes,[path]:6};
  return update.call(this,changes);
 };
 await f.partial();await f.full();const s=a.flags[M].partialRest.night;
 assert.equal(a.system.attributes.hp.value,6);assert.equal(s.targetHP,7);assert.equal(s.observedHP,6);assert.equal(s.hpStatus,'review');assert.equal(s.status,'review');
});
test('three points of real damage during a five-point partial heal cannot become three points of extra overnight healing credit',async t=>{
 const f=restFixture(t,{hp:10,degree:2,drained:0}),a=f.actor,update=a.update;
 a.update=async function(changes){
  const result=await update.call(this,changes);
  if(changes[`flags.${M}.partialRest`]?.status==='applying'&&changes['system.attributes.hp.value']===15)this.system.attributes.hp.value-=3;
  return result;
 };
 await f.partial();const saved=a.flags[M].partialRest;
 assert.equal(a.system.attributes.hp.value,12);assert.equal(saved.targetHP,15);assert.equal(saved.observedHP,12);
 assert.equal(saved.status,'review');assert.equal(saved.healed,undefined);
 await f.night();const night=a.flags[M].partialRest.night;
 assert.equal(night.status,'review');assert.equal(night.hpCorrected,0);assert.equal(night.targetHP,undefined);
});
