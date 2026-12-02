import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createKnowledgeAutomation,KNOWLEDGE_SOURCES as K} from '../scripts/knowledge-automation.mjs';
import {MODULE_ID as ID} from '../scripts/rules.mjs';

function update(changes){
 for(const [path,value] of Object.entries(changes)){
  const parts=path.split('.');let parent=this;
  for(const part of parts.slice(0,-1))parent=parent[part]??={};
  parent[parts.at(-1)]=value;
 }
 return Promise.resolve(this);
}
const state=doc=>doc.flags?.[ID]?.knowledge??{};
const card=name=>fs.readFileSync(new URL(`./fixtures/${name}`,import.meta.url),'utf8');
function fixture(){
 const gm={id:'gm',active:true,isGM:true,targets:new Set()},users=Object.assign(new Map([['gm',gm]]),{activeGM:gm});
 const scene={id:'s',tokens:new Map()},docs=new Map(),messages=new Map(),handlers=new Map(),hooks=new Map(),errors=[],choices=[];
 const game={time:{worldTime:100},user:gm,users,actors:new Map(),scenes:new Map([['s',scene]]),messages,modules:new Map()};
 function character(id,alliance='party',type='character'){
  const actor={type,id,uuid:'Actor.'+id,items:new Map(),flags:{},level:5,skills:{},update,testUserPermission:()=>true,
   alliance,isAllyOf(other){return this.alliance===other.alliance;},isEnemyOf(other){return this.alliance!==other.alliance;},
   async createEmbeddedDocuments(_type,data){return data.map(source=>{const effect={...source,id:'effect-'+this.items.size,actor:this,update};this.items.set(effect.id,effect);return effect;});},
   async deleteEmbeddedDocuments(_type,ids){for(const id of ids)this.items.delete(id);}
  };
  const token={documentName:'Token',id,name:id,uuid:'Scene.s.Token.'+id,actor,parent:scene};token.object={document:token,actor};actor.getActiveTokens=()=>[token];
  game.actors.set(id,actor);docs.set(actor.uuid,actor);docs.set(token.uuid,token);scene.tokens.set(id,token);return token;
 }
 function item(actor,kind,system={}){
  const i={id:kind,uuid:actor.uuid+'.Item.'+kind,sourceId:K[kind],type:'feat',actor,system,flags:{},update};actor.items.set(i.id,i);docs.set(i.uuid,i);return i;
 }
 const hero=character('hero'),ally=character('ally'),enemy=character('prey','enemy'),actor=hero.actor;
 const fromUuid=async id=>docs.get(id);
 function source(id,actor=hero.actor){
  const card={id,actor,author:gm,blind:true,speaker:{scene:'s',token:actor.id},flags:{[ID]:{usageInput:{targetUuids:[enemy.uuid],actualUse:true}}},update};
  messages.set(id,card);return card;
 }
 function post(id,data,target=enemy){
  const context=data.context&&{type:'skill-check',...(target&&{target:{actor:target.actor.uuid,token:target.uuid}}),options:['action:recall-knowledge','check:type:skill','secret'],...data.context};
  const message={id,actor,author:gm,blind:true,speaker:{scene:'s',token:actor.id},update,rolls:data.rolls,content:data.content,flavor:data.flavor,flags:{...data.flags,...(context&&{pf2e:{context}})}};
  messages.set(id,message);return message;
 }
 const native=(id,dos,target)=>post(id,{rolls:[{options:{degreeOfSuccess:dos}}],content:'17',context:{}},target);
 const workbench=(id,name,target)=>post(id,{rolls:[{total:12,options:{}}],content:card(name),context:{}},target);
 const hud=(id,name,target=enemy)=>post(id,{rolls:[{total:12}],flavor:card(name),flags:{'pf2e-hud':{action:'recall-knowledge'},[ID]:{knowledge:{targetUuids:[target.uuid]}}}},null);
 const pref={count:0,dc:25};
 const DialogV2={prompt:async({window})=>{if(window.title.includes('DC'))return pref.dc;pref.count++;return [];},wait:async()=>null};
 const args={game,fromUuid,globals:{foundry:{applications:{api:{DialogV2}}},Roll:{fromTerms:dice=>({total:dice[0].total})}},choose:async()=>choices.shift(),onError:e=>errors.push(e)};
 const Hooks={on(name,fn){const set=hooks.get(name)??new Set();set.add(fn);hooks.set(name,set);return fn;},off(name,fn){hooks.get(name)?.delete(fn);}};
 const socket={register(name,fn){handlers.set(name,fn);}};
 const emit=async(name,...params)=>{for(const cb of hooks.get(name)??[])await cb(...params);if(errors.length)throw errors.shift();};
 for(const [kind,slug] of [['known','known-weakness'],['devise','devise-a-stratagem']]){
  const rules=[{key:'TokenMark',slug}];
  if(kind==='known')rules.push({key:'FlatModifier',predicate:['target:mark:known-weaknesses'],removeAfterRoll:'if-enabled'});
  docs.set(K[kind+'Effect'],{toObject:()=>({type:'effect',system:{rules:structuredClone(rules)},flags:{}})});
 }
 game.combat={id:'enc',started:true,turn:0,round:1,turns:[{id:'c',actor,initiative:12}]};
 return {args,source,native,workbench,hud,pref,hero,ally,enemy,game,actor,character,item,emit,Hooks,socket,handlers,choices};
}
const known=actor=>[...actor.items.values()].filter(i=>state(i).kind==='known');
function devising(f){
 const item=f.item(f.actor,'devise',{frequency:{max:1,value:1}});f.item(f.actor,'known');
 const original=f.source('strategy'),ctx={actor:f.actor,item,message:original,user:f.game.user,action:'knowledge:devise'};
 f.args.runNative=async()=>({status:'rolled',check:{rolls:[{dice:[{total:14}]}]}});
 return {item,original,ctx,provider:createKnowledgeAutomation(f.args)};
}
const critical={
 native:f=>f.native('secret',3),
 workbench:f=>f.workbench('secret','workbench-recall-adjusted.html'),
 hud:f=>f.hud('secret','hud-recall-critical.html'),
};
const success={
 native:f=>f.native('secret',2),
 workbench:f=>f.workbench('secret','workbench-recall-single.html'),
 hud:f=>f.hud('secret','hud-recall-target.html'),
};
const label=kind=>kind==='hud'?'HUD card (minimal HUD fixture, unverified against live card)':`${kind} card`;

test('Devise resumes its original die without spending another use',async()=>{
 const f=fixture(),{item,original,ctx,provider}=devising(f);let rolls=0;f.args.runNative=async()=>{rolls++;return {status:'rolled',check:{rolls:[{dice:[{total:17}]}]}};};
 const p=createKnowledgeAutomation(f.args),release=p.register({Hooks:f.Hooks,socket:f.socket});
 f.choices.push(null);assert.equal((await p.executeUsage(ctx)).status,'waiting');assert.equal(state(original).devise.die,17);
 f.choices.push('attack');await f.handlers.get('knowledge-devise-resume').call({socketdata:{userId:'gm'}},{messageId:original.id});
 await p.executeUsage(ctx);assert.equal(item.system.frequency.value,0);assert.equal(rolls,1);
 const effect=[...f.actor.items.values()].find(i=>state(i).kind==='devise');assert.equal(effect.system.badge.value,17);assert.equal(effect.system.rules[0].uuid,f.enemy.uuid);release();
 assert.equal(provider.requiresActualUse(item,'knowledge:devise'),true);
});
test('a paid strategy card explains how to resume when the GM leaves before the click',async()=>{
 const f=fixture(),provider=createKnowledgeAutomation(f.args),errors=[];
 const release=provider.register({Hooks:f.Hooks,socket:f.socket,onError:error=>errors.push(error)});
 const player={id:'player',active:true,isGM:false};
 f.game.users.set(player.id,player);f.game.user=player;
 const card=f.source('strategy');card.flags[ID].knowledge={devise:{paid:true,die:17,userId:player.id}};
 let click;
 await f.emit('renderChatMessageHTML',card,{ownerDocument:{createElement:()=>({addEventListener:(_event,fn)=>{click=fn;}})},append(){}});
 f.game.users.activeGM=null;
 try{
  await click();
  assert.equal(errors.length,1);
  assert.equal(errors[0].name,'UserFacingError');
  assert.match(errors[0].message,/GM/);
  assert.deepEqual(state(card).devise,{paid:true,die:17,userId:player.id});
 }finally{release();}
});

test('the GM can adjust the stance DC on the same native check',async()=>{
 const f=fixture(),item=f.item(f.actor,'stance');f.actor.skills.society={label:'社群',check:{roll(){}}};let request;
 f.args.runNative=async(_ctx,req)=>{request=req;return {status:'cancelled'};};
 const p=createKnowledgeAutomation(f.args),source=f.source('stance');assert.deepEqual(p.captureUsage(item,{event:{shiftKey:true}}),{knowledgeRequestDC:true});source.flags[ID].usageInput.shiftKey=true;
 await p.executeUsage({actor:f.actor,item,message:source,user:f.game.user,action:'knowledge:stance'});
 assert.deepEqual(request.dc,{value:25,visible:true});assert.equal(state(f.actor).stanceCooldown,undefined);
});

for(const [kind,post] of Object.entries(critical))test(`Known Weaknesses from a ${label(kind)} informs every friendly PC without asking`,async()=>{
 for(const branch of ['attack','skill']){
  const f=fixture(),{original,ctx,provider:p}=devising(f);
  const pet=f.character('pet','party','npc'),scout=f.character('scout');scout.hidden=true;
  f.choices.push(null);assert.equal((await p.executeUsage(ctx)).status,'waiting');
  const secret=post(f);await p.processRecall(secret);await p.processRecall(secret);
  assert.equal(f.pref.count,0);assert.equal(known(f.ally.actor).length,1);assert.equal(known(f.actor).length,0);
  assert.equal(known(pet.actor).length,0);assert.equal(known(scout.actor).length,0);assert.equal(state(original).knownRecall,secret.id);
  f.choices.push(branch);await p.executeUsage(ctx);
  assert.equal(known(f.actor).length,branch==='attack'?1:0);
  const granted=known(f.ally.actor)[0];assert.equal(granted.system.rules[0].slug,'known-weaknesses');
  assert.deepEqual(granted.system.rules[1].predicate,['target:mark:known-weaknesses']);assert.equal(state(granted).targetUuid,f.enemy.uuid);
  assert.equal(original.flags[ID].knowledge.knownAttack,undefined);
 }
});
test('an attack strategy chosen before the critical Recall Knowledge also informs the investigator',async()=>{
 const f=fixture(),{ctx,provider:p}=devising(f);
 f.choices.push('attack');await p.executeUsage(ctx);
 await p.processRecall(f.workbench('secret','workbench-recall-adjusted.html'));
 assert.equal(known(f.actor).length,1);assert.equal(known(f.ally.actor).length,1);
});
test('only the first Recall Knowledge card after this turn\'s Devise belongs to Known Weaknesses',async()=>{
 const f=fixture(),{original,ctx,provider:p}=devising(f);
 f.choices.push('skill');await p.executeUsage(ctx);
 await p.processRecall(f.native('other-target',3,f.ally));assert.equal(state(original).knownRecall,undefined);
 await p.processRecall(f.native('first',1));assert.equal(state(original).knownRecall,'first');
 await p.processRecall(f.native('later',3));
 assert.equal(known(f.ally.actor).length,0);assert.equal(state(original).knownRecall,'first');
});
test('a Devise from an earlier turn does not bind a later critical Recall Knowledge',async()=>{
 const f=fixture(),{original,ctx,provider:p}=devising(f);
 f.choices.push('skill');await p.executeUsage(ctx);
 f.game.combat.round=2;
 await p.processRecall(f.native('secret',3));
 assert.equal(known(f.ally.actor).length,0);assert.equal(state(original).knownRecall,undefined);
});

for(const [kind,post] of Object.entries(success))test(`Strategist Stance arms an opportunity from a successful ${label(kind)}`,async()=>{
 const f=fixture();f.item(f.actor,'stance');f.item(f.actor,'stanceEffect');
 const p=createKnowledgeAutomation(f.args);await p.processRecall(post(f));
 const states=state(f.actor).strategistStates;
 assert.equal(states?.length,1);assert.equal(states[0].targetUuid,f.enemy.uuid);assert.equal(states[0].status,'pending');assert.equal(states[0].sourceTokenUuid,f.hero.uuid);
});
test('a failed or multi-target Workbench card arms nothing',async()=>{
 const f=fixture();f.item(f.actor,'stance');f.item(f.actor,'stanceEffect');
 const p=createKnowledgeAutomation(f.args),failed=f.workbench('failed','workbench-recall-unique.html'),multi=f.workbench('multi','workbench-recall-multi.html',null);
 multi.flags[ID]={knowledge:{targetUuids:[f.enemy.uuid,f.ally.uuid]}};
 await p.processRecall(failed);await p.processRecall(multi);
 assert.equal(state(f.actor).strategistStates,undefined);assert.equal(state(failed).processed,true);assert.equal(state(multi).processed,undefined);
});
test('an unreadable Workbench card is left untouched and warns once',async t=>{
 const warn=t.mock.method(console,'warn',()=>{});
 const f=fixture();f.item(f.actor,'stance');f.item(f.actor,'stanceEffect');f.game.modules.set('xdy-pf2e-workbench',{active:true,version:'7.7.5'});
 const p=createKnowledgeAutomation(f.args),broken=[1,2].map(n=>f.workbench('broken'+n,'workbench-recall-single.html'));
 for(const message of broken){message.content=message.content.replace('>Suc<','>Erfolg<');await p.processRecall(message);}
 for(const message of broken)assert.equal(message.flags[ID],undefined);
 assert.equal(state(f.actor).strategistStates,undefined);assert.equal(warn.mock.callCount(),1);assert.match(warn.mock.calls[0].arguments[1],/7\.7\.5/);
});
test('HUD cards get the creator\'s target snapshot before creation (minimal HUD fixture, unverified against live card)',async()=>{
 const f=fixture(),p=createKnowledgeAutomation(f.args),release=p.register({Hooks:f.Hooks,socket:f.socket});
 f.game.user.targets=new Set([f.enemy.object]);
 const message={flags:{'pf2e-hud':{action:'recall-knowledge'}},updateSource(changes){this.snapshot=changes;}};
 await f.emit('preCreateChatMessage',message);
 assert.deepEqual(message.snapshot,{[`flags.${ID}.knowledge.targetUuids`]:[f.enemy.uuid]});release();
});

test('a definitely cancelled strategy die returns one use while an uncertain owner reply retains payment',async()=>{
 for(const cancelled of [true,false]){
  const f=fixture(),item=f.item(f.actor,'devise',{frequency:{max:1,value:1}});f.item(f.actor,'known');
  f.args.runNative=async()=>{assert.equal(item.system.frequency.value,0);if(cancelled)return {status:'cancelled'};throw Error('reply lost');};
  await assert.rejects(createKnowledgeAutomation(f.args).executeUsage({actor:f.actor,item,message:f.source('use'),user:f.game.user,action:'knowledge:devise'}),cancelled?/已取消/:/reply lost/);
  assert.equal(item.system.frequency.value,cancelled?1:0);
 }
});
