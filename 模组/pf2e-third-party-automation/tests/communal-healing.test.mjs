import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import {createCommunalHealing} from '../scripts/communal-healing.mjs';
import {createNativeCastEvents} from '../scripts/amp-cast-events.mjs';
import {registerAvDamageSnapshot} from '../scripts/av-damage-snapshot.mjs';
import {registerWorldFeatureSettings} from '../scripts/world-gates.mjs';
import {MODULE_ID as ID} from '../scripts/rules.mjs';

const HEAL='Compendium.pf2e.spells-srd.Item.rfZpqmj0AIIdkVIs',FEAT='Compendium.pf2e.feats-srd.Item.yExxOkHN1PN37hUa';
const ROLL='CONFIG.PF2E.Item.documentClasses.spell.prototype.rollDamage',DAMAGE='CONFIG.PF2E.Item.documentClasses.spell.prototype.getDamage';
const TAG=`${ID}:communal-healing:cast:`,CHOICES='communal-healing:choices',APPLY='communal-healing:apply',OFFER='共享治疗：选第二人（+3 HP）';
const set=(doc,changes)=>{for(const[path,value]of Object.entries(changes)){let obj=doc;const keys=path.split('.');for(const k of keys.slice(0,-1))obj=obj[k]??={};obj[keys.at(-1)]=structuredClone(value);}};
const element=tag=>({tag,dataset:{},children:[],textContent:'',append(...nodes){this.children.push(...nodes);},setAttribute(name,value){this[name]=value;},addEventListener(type,fn){this[type]=fn;}});
const text=node=>typeof node==='string'?node:node.textContent+node.children.map(text).join('');
const clickEvent={preventDefault(){},stopPropagation(){}};

function fixture({choice='Scene.scene.Token.secondary',full=false,world='bob-2',preferences,avSnapshot,libWrapperFactory}={}){
 const wrappers=new Map(),hooks=new Map(),docs=new Map(),choices=[],applied=[],errors=[],matchers=[],refreshed=[],sent=[];
 const gm={id:'gm',isGM:true,active:true,targets:new Set()},player={id:'player',active:true},other={id:'other',active:true};
 const game={world:{id:world},user:gm,users:new Map([['gm',gm],['player',player],['other',other]]),actors:new Map(),messages:new Map(),scenes:new Map(),settings:{get:()=> 'public'},time:{worldTime:1}};game.users.activeGM=gm;
 if(preferences){
  const definitions=new Map();
  game.settings={settings:definitions,register:(module,key,data)=>definitions.set(module+'.'+key,data),
   get:(module,key)=>module===ID?preferences[key]??definitions.get(module+'.'+key)?.default:'public'};
  registerWorldFeatureSettings(game);
 }
 const Hooks={on:(n,fn)=>{const rows=hooks.get(n)??[];rows.push(fn);hooks.set(n,rows);return fn;},off:(n,fn)=>hooks.set(n,(hooks.get(n)??[]).filter(x=>x!==fn))};
 const emit=async(n,...args)=>{for(const fn of hooks.get(n)??[])await fn(...args);};
 const registrations=[],libWrapper=libWrapperFactory?.({wrappers,registrations})??{register:(id,path,fn)=>{if(wrappers.has(path))throw Error(`A wrapper for '${path}' has already been registered by module ${id}.`);registrations.push({id,path});wrappers.set(path,fn);},unregister:(_id,path)=>wrappers.delete(path)};
 const actor=id=>{const a={id,uuid:`Actor.${id}`,name:id,type:'character',modeOfBeing:'living',isDead:false,flags:{},items:new Map(),system:{attributes:{hp:{value:full?30:10,max:30,negativeHealing:false}},traits:{value:[]}},testUserPermission:u=>u===gm||u===player,getActiveTokens:()=>[]};a.update=async changes=>{set(a,changes);return a;};game.actors.set(id,a);docs.set(a.uuid,a);return a;};
 const caster=actor('caster'),primary=actor('primary'),secondary=actor('secondary');
 const scene={id:'scene',tokens:new Map()};game.scenes.set(scene.id,scene);game.scenes.current=scene;
 const token=a=>{const t={id:a.id,uuid:`Scene.scene.Token.${a.id}`,documentName:'Token',name:a.name,actor:a,parent:scene,hidden:false};t.object={document:t,isVisible:true};scene.tokens.set(t.id,t);docs.set(t.uuid,t);a.getActiveTokens=()=>[t.object];return t;};
 const tokens=[caster,primary,secondary].map(token);
 for(const a of [caster,primary,secondary])a.applyDamage=async params=>{applied.push({actor:a,params});a.system.attributes.hp.value=Math.min(a.system.attributes.hp.max,a.system.attributes.hp.value-params.damage);return a;};
 const entry={id:'entry',uuid:'Actor.caster.Item.entry',type:'spellcastingEntry',actor:caster,system:{prepared:{value:'spontaneous'},slots:{slot3:{value:4}}}};
 const feat={id:'feat',uuid:'Actor.caster.Item.feat',type:'feat',sourceId:FEAT,actor:caster};
 const spell={id:'heal',uuid:'Actor.caster.Item.heal',type:'spell',sourceId:HEAL,actor:caster,rank:3,spellcasting:entry,system:{location:{value:'entry'},cast:{focusPoints:0},time:{value:'2'},area:null},appliedOverlays:new Map([['override','two-actions']])};
 spell.loadVariant=()=>spell;
 for(const d of [entry,feat,spell]){caster.items.set(d.id,d);docs.set(d.uuid,d);}
 const casts=createNativeCastEvents({game,fromUuid:async uuid=>docs.get(uuid),messageTimeoutMs:50});
 const originalMatch=casts.addMatcher;casts.addMatcher=fn=>{matchers.push(fn);return originalMatch(fn);};
 const rpc=new Map(),socket={register:(name,fn)=>rpc.set(name,fn),executeAsUser:async(name,userId,payload)=>{sent.push(name);const previous=game.user;game.user=game.users.get(userId);try{return await rpc.get(name).call({socketdata:{userId:previous.id}},payload);}finally{game.user=previous;}}};casts.register({Hooks,libWrapper,socket});
 let consumes=0,sequence=0,lastCard;
 entry.consume=(item,rank,slot,cap)=>wrappers.get('CONFIG.PF2E.Item.documentClasses.spellcastingEntry.prototype.consume').call(entry,async()=>{consumes++;entry.system.slots.slot3.value--;return true;},item,rank,slot,cap);
 const card=async(item,options)=>{
  const opts={actualCast:options.consume!==false,data:{castRank:options.rank??item.rank}};
  const own=casts.captureUsage(item,{options:opts});
  const m={id:`cast${++sequence}`,uuid:`ChatMessage.cast${sequence}`,author:player,actor:caster,item,rolls:[],speaker:{actor:caster.id,token:caster.id,scene:'scene'},flags:{[ID]:own??{},pf2e:{origin:{actor:caster.uuid,uuid:item.uuid,castRank:3}}},update:async changes=>{set(m,changes);return m;}};
  game.messages.set(m.id,m);docs.set(m.uuid,m);casts.captureMessageOutcome(item,opts,{message:m,castNonce:own?.nativeCast?.id});lastCard=m;return m;
 };
 const cast=async(options={rank:3})=>{const previous=game.user;game.user=player;player.targets=new Set([tokens[1].object]);try{await wrappers.get('CONFIG.PF2E.Item.documentClasses.spellcastingEntry.prototype.cast').call(entry,async(item,opts)=>{if(opts.consume===false||await entry.consume(item,opts.rank??item.rank,opts.slotId)){if(opts.message!==false)await card(item,opts);}},spell,options);return lastCard;}finally{game.user=previous;}};
 const show=async args=>{choices.push({...args,user:game.user});return typeof choice==='function'?choice(args):choice;};
 const provider=createCommunalHealing({game,fromUuid:async uuid=>docs.get(uuid),castEvents:casts,show,refresh:message=>refreshed.push(message),onError:error=>errors.push(error)});
 let cleanupAv;if(avSnapshot==='before')cleanupAv=registerAvDamageSnapshot({game,libWrapper});
 const cleanup=provider.register({Hooks,libWrapper,socket});
 if(avSnapshot==='after')cleanupAv=registerAvDamageSnapshot({game,libWrapper});
 const result=(source,changes={})=>{const m={id:`result${++sequence}`,uuid:`ChatMessage.result${sequence}`,author:player,speaker:{actor:primary.id,token:primary.id,scene:'scene'},token:tokens[1],actor:primary,item:spell,flags:{pf2e:{origin:{uuid:spell.uuid,actor:caster.uuid,castRank:3},context:{type:'damage-taken',domains:['healing-received'],options:[TAG+source.id]},appliedDamage:full?null:{uuid:primary.uuid,isHealing:true,isReverted:false,updates:[{path:'system.attributes.hp.value',value:-12}]}}}};set(m,changes);game.messages.set(m.id,m);docs.set(m.uuid,m);return m;};
 const rollCard=source=>{const m={id:`roll${++sequence}`,uuid:`ChatMessage.roll${sequence}`,author:player,logged:true,speaker:{actor:caster.id,token:caster.id,scene:'scene'},flags:{pf2e:{context:{type:'damage-roll',options:[TAG+source.id]}}}};game.messages.set(m.id,m);docs.set(m.uuid,m);return m;};
 const as=async(user,fn)=>{const previous=game.user;game.user=user;try{return await fn();}finally{game.user=previous;}};
 const render=(message,user=player)=>{
  const previous=game.user;let block=null;game.user=user;
  const content={ownerDocument:{createElement:element},append:node=>{block=node;}};
  try{for(const fn of hooks.get('renderChatMessageHTML')??[])fn(message,{querySelector:selector=>selector==='.message-content'?content:null});}finally{game.user=previous;}
  return block;
 };
 const offerButton=(message,user=player)=>{const block=render(message,user);return block?.tag==='section'?block.children[0]:null;};
 const lines=(message,user=player)=>{const block=render(message,user);return block?.tag==='div'?block.children.map(text):null;};
 const press=(message,user=player)=>{const button=offerButton(message,user);assert.ok(button,'the offer button is rendered');return as(user,()=>button.click(clickEvent));};
 const answer=(name,userId,payload)=>rpc.get(name).call({socketdata:{userId}},payload);
 const run=async({user=player}={})=>{const source=await cast(),roll=rollCard(source),message=result(source);await emit('createChatMessage',message,{},player.id);if(offerButton(roll,user))await press(roll,user);return {source,message,roll};};
 return {game,gm,player,other,caster,primary,secondary,entry,feat,spell,tokens,scene,casts,provider,cast,card,result,rollCard,run,emit,render,offerButton,lines,press,answer,as,Hooks,wrappers,docs,choices,applied,errors,matchers,refreshed,sent,cleanup,cleanupAv,registrations,consumes:()=>consumes};
}

test('applying Heal pushes no window and offers the second recipient on the healing roll card',async()=>{
 const f=fixture(),source=await f.cast(),roll=f.rollCard(source);assert.equal(f.render(roll),null);
 await f.emit('createChatMessage',f.result(source),{},'player');
 assert.equal(f.consumes(),1);assert.equal(f.entry.system.slots.slot3.value,3);assert.equal(f.choices.length,0);assert.equal(f.applied.length,0);
 assert.equal(source.flags[ID].communalHealing.status,'ready');assert.equal(f.offerButton(roll).textContent,OFFER);
 await f.press(roll);
 assert.equal(f.choices.length,1);assert.equal(f.choices[0].user,f.player);assert.equal(f.choices[0].title,'共享治疗 · 恢复 3 HP');
 assert.equal(f.secondary.system.attributes.hp.value,13);assert.equal(f.applied[0].params.damage,-3);assert.equal(f.applied[0].params.final,true);
 assert.equal(source.flags[ID].communalHealing.status,'applied');assert.deepEqual(f.lines(roll),['共享治疗：已治疗 secondary。']);assert.deepEqual(f.errors,[]);
});
test('only owners of the caster and GMs see the offer, and the result follows recipient visibility',async()=>{
 const f=fixture(),source=await f.cast(),roll=f.rollCard(source);await f.emit('createChatMessage',f.result(source),{},'player');
 assert.equal(f.offerButton(roll,f.player).dataset.visibility,'owner');assert.ok(f.offerButton(roll,f.gm));assert.equal(f.render(roll,f.other),null);
 await f.press(roll);
 assert.deepEqual(f.lines(roll,f.other),['共享治疗：已治疗 secondary。']);assert.equal(f.offerButton(roll,f.gm),null);
 f.tokens[2].hidden=true;
 assert.equal(f.render(roll,f.other),null);
 assert.deepEqual(f.lines(roll,f.player),['共享治疗：已治疗 secondary。']);
 assert.deepEqual(f.lines(roll,f.gm),['共享治疗：已治疗 secondary。']);
});
test('a stored application in progress renders neither a status block nor a second offer',async()=>{
 const f=fixture(),source=await f.cast(),roll=f.rollCard(source);
 source.flags[ID].communalHealing={status:'applying',rank:3,targetUuid:f.tokens[2].uuid};
 for(const user of [f.player,f.gm,f.other])assert.equal(f.render(roll,user),null);
 f.tokens[2].hidden=true;
 assert.equal(f.render(roll,f.other),null);
});
test('a user who does not own the caster cannot list or settle the offer',async()=>{
 const f=fixture(),source=await f.cast();await f.emit('createChatMessage',f.result(source),{},'player');
 for(const [name,payload] of [[CHOICES,{messageId:source.id}],[APPLY,{messageId:source.id,targetUuid:f.tokens[2].uuid}]])await assert.rejects(f.answer(name,'other',payload),{name:'UserFacingError',message:'没有此角色的所有者权限。'});
 assert.equal(f.applied.length,0);assert.equal(source.flags[ID].communalHealing.status,'ready');
});
test('a double click opens one window and heals once',async()=>{
 const f=fixture(),source=await f.cast(),roll=f.rollCard(source);await f.emit('createChatMessage',f.result(source),{},'player');
 const button=f.offerButton(roll);await f.as(f.player,()=>Promise.all([button.click(clickEvent),button.click(clickEvent)]));
 assert.equal(f.choices.length,1);assert.equal(f.applied.length,1);assert.equal(f.secondary.system.attributes.hp.value,13);assert.deepEqual(f.errors,[]);
});
test('two owners answering at the same time heal only once',async()=>{
 const f=fixture(),source=await f.cast();await f.emit('createChatMessage',f.result(source),{},'player');
 const results=await Promise.allSettled([f.answer(APPLY,'player',{messageId:source.id,targetUuid:f.tokens[2].uuid}),f.answer(APPLY,'gm',{messageId:source.id,targetUuid:f.tokens[0].uuid})]);
 assert.equal(results[0].status,'fulfilled');assert.equal(results[1].reason.name,'AlreadyHandledError');
 assert.equal(f.applied.length,1);assert.equal(f.secondary.system.attributes.hp.value,13);assert.equal(f.caster.system.attributes.hp.value,10);
 await assert.rejects(f.answer(APPLY,'player',{messageId:source.id,targetUuid:f.tokens[2].uuid}),{name:'AlreadyHandledError'});assert.equal(f.applied.length,1);
});
test('the active GM chooses on its own screen without a socket round trip',async()=>{
 const f=fixture({choice:'Scene.scene.Token.caster'}),{source}=await f.run({user:f.gm});
 assert.equal(f.choices[0].user,f.gm);assert.deepEqual(f.sent.filter(name=>name.startsWith('communal-healing')),[]);
 assert.equal(f.caster.system.attributes.hp.value,13);assert.equal(source.flags[ID].communalHealing.status,'applied');
});
test('a player asks the active GM for the list and the result through the socket',async()=>{
 const f=fixture();await f.run();assert.deepEqual(f.sent.filter(name=>name.startsWith('communal-healing')),[CHOICES,APPLY]);
});
test('a full-health primary recipient still grants healing to an injured secondary',async()=>{const f=fixture({full:true});f.secondary.system.attributes.hp.value=10;await f.run();assert.equal(f.applied.length,1);});
test('injured candidates precede full-health candidates and all eligible recipients can be chosen',async()=>{
 const f=fixture();f.caster.system.attributes.hp.value=30;await f.run();
 const [prompt]=f.choices;assert.equal(prompt.mode,'communalHealing');assert.deepEqual(prompt.choices.map(c=>c.value),[f.tokens[2].uuid,f.tokens[0].uuid]);
 assert.equal(f.applied.length,1);assert.equal(f.consumes(),1);
});
for(const stage of ['before choice','during choice','before application'])test(`no extra healing or spell slot when the recipient is full: ${stage}`,async()=>{
 const hp=()=>f.secondary.system.attributes.hp,f=fixture({choice:()=>{if(stage==='during choice')hp().value=hp().max;return f.tokens[2].uuid;}});
 if(stage==='before choice')hp().value=hp().max;
 const cast=await f.cast(),update=cast.update,roll=f.rollCard(cast);
 cast.update=async changes=>{const result=await update(changes);if(stage==='before application'&&cast.flags[ID].communalHealing?.status==='applying')hp().value=hp().max;return result;};
 const message=f.result(cast);await f.emit('createChatMessage',message,{},f.player.id);await f.emit('createChatMessage',message,{},f.player.id);
 await f.press(roll);
 assert.equal(f.choices.length,1);assert.ok(f.choices[0].choices.some(c=>c.value===f.tokens[2].uuid));assert.equal(f.applied.length,0);assert.equal(f.consumes(),1);assert.equal(hp().value,30);
 assert.equal(cast.flags[ID].communalHealing.status,'full');assert.deepEqual(f.lines(roll),['共享治疗：secondary 已满血，没有恢复。']);assert.deepEqual(f.errors,[]);
});
test('a recipient already at its recoverable HP limit receives no extra application',async()=>{
 const f=fixture();Object.assign(f.secondary.system.attributes.hp,{value:24,unrecoverable:6});
 await f.run();assert.equal(f.applied.length,0);assert.equal(f.consumes(),1);assert.equal(f.errors.length,0);
});
test('hidden recipients stay private and visible unidentified recipients keep their public label',async()=>{
 const f=fixture({choice:null});f.game.pf2e={settings:{tokens:{nameVisibility:true}}};
 f.secondary.testUserPermission=user=>user===f.gm;f.tokens[2].hidden=true;await f.run();
 assert.deepEqual(f.choices[0].choices.map(c=>c.value),[f.tokens[0].uuid]);
 f.tokens[2].hidden=false;await f.run();
 assert.equal(f.choices[1].choices.find(c=>c.value===f.tokens[2].uuid).label,'目标');assert.equal(f.applied.length,0);
});
test('hostile tokens are not offered as the second recipient',async()=>{
 const f=fixture({choice:null});f.tokens[2].disposition=-1;await f.run();
 assert.deepEqual(f.choices[0].choices.map(c=>c.value),[f.tokens[0].uuid]);assert.equal(f.applied.length,0);
});
test('the result line names the recipient only as each viewer may see it',async()=>{
 const f=fixture();f.game.pf2e={settings:{tokens:{nameVisibility:true}}};f.secondary.testUserPermission=user=>user===f.gm;
 const {roll}=await f.run();assert.equal(f.secondary.system.attributes.hp.value,13);
 assert.deepEqual(f.lines(roll,f.player),['共享治疗：已治疗 目标。']);assert.deepEqual(f.lines(roll,f.gm),['共享治疗：已治疗 secondary。']);
});
test('a hidden recipient chosen by the GM cannot reveal a name or full health on the shared card',async()=>{
 const f=fixture();f.tokens[2].hidden=true;f.secondary.testUserPermission=user=>user===f.gm;f.secondary.system.attributes.hp.value=30;
 const {roll}=await f.run({user:f.gm});
 assert.deepEqual(f.lines(roll,f.gm),['共享治疗：secondary 已满血，没有恢复。']);
 assert.equal(f.render(roll,f.player),null);
});
test('a bystander cannot learn the name or health of an off-screen recipient from the roll',async()=>{
 const f=fixture(),target=f.tokens[2];
 f.secondary.testUserPermission=user=>user===f.gm;
 f.secondary.system.attributes.hp.value=30;
 target.playersCanSeeName=true;
 const {roll}=await f.run({user:f.gm});
 const full=['共享治疗：secondary 已满血，没有恢复。'];
 assert.deepEqual(f.lines(roll,f.other),full);
 target.object.isVisible=false;
 assert.equal(f.render(roll,f.other),null);
 assert.deepEqual(f.lines(roll,f.gm),full);
 target.object=null;
 assert.equal(f.render(roll,f.other),null);
 assert.deepEqual(f.lines(roll,f.gm),full);
});
test('both the casting card and the roll must be readable for an offer or receipt',async()=>{
 const f=fixture(),source=await f.cast(),roll=f.rollCard(source);
 await f.emit('createChatMessage',f.result(source),{},'player');
 for(const step of ['offer','result']){
  for(const card of [source,roll])for(const [key,value] of [['visible',false],['isContentVisible',false],['blind',true]]){
   card[key]=value;
   assert.equal(f.render(roll,f.player),null,step+' '+key);
   if(key==='blind')assert.ok(f.render(roll,f.gm));
   delete card[key];
  }
  if(step==='offer')await f.press(roll);
 }
 assert.equal(f.applied.length,1);
 assert.deepEqual(f.lines(roll),['共享治疗：已治疗 secondary。']);
});
test('the caster is identified in the list without revealing hit points or overstating a capped heal',async()=>{
 const f=fixture();f.secondary.system.attributes.hp.value=29;
 const {roll}=await f.run();assert.equal(f.secondary.system.attributes.hp.value,30);
 assert.deepEqual(f.choices[0].choices.map(c=>c.label),['caster（施法者）','secondary']);
 assert.deepEqual(f.lines(roll),['共享治疗：已治疗 secondary。']);
});
test('no eligible recipient opens no window and heals nobody',async()=>{
 const f=fixture();f.caster.isDead=true;f.secondary.modeOfBeing='undead';const {source,roll}=await f.run();
 assert.equal(f.choices.length,0);assert.equal(f.applied.length,0);assert.equal(f.consumes(),1);
 assert.equal(f.errors.length,1);assert.equal(f.errors[0].name,'UserFacingError');assert.equal(source.flags[ID].communalHealing.status,'ready');assert.ok(f.offerButton(roll));
});
test('the caster is an available recipient but the primary recipient is excluded',async()=>{
 const f=fixture({choice:'Scene.scene.Token.caster'});await f.run();
 assert.equal(f.caster.system.attributes.hp.value,13);assert.equal(f.choices[0].choices.some(c=>c.value===f.tokens[1].uuid),false);
});
test('a player character with the construct trait remains eligible when modeOfBeing is living',async()=>{const f=fixture();f.secondary.system.traits.value.push('construct');await f.run();assert.equal(f.secondary.system.attributes.hp.value,13);});
for(const change of [a=>a.modeOfBeing='undead',a=>a.modeOfBeing='construct',a=>a.system.attributes.hp.negativeHealing=true,a=>a.isDead=true])test('an ineligible secondary recipient cannot receive vitality healing',async()=>{const f=fixture();change(f.secondary);await f.run();assert.equal(f.applied.length,0);});
test('closing the window changes nothing and keeps the button',async()=>{
 const f=fixture({choice:null}),{source,message,roll}=await f.run();await f.emit('createChatMessage',message,{},'player');
 assert.equal(f.applied.length,0);assert.equal(f.consumes(),1);assert.equal(f.choices.length,1);assert.equal(source.flags[ID].communalHealing.status,'ready');assert.deepEqual(f.errors,[]);
 assert.equal(f.offerButton(roll).textContent,OFFER);await f.press(roll);assert.equal(f.choices.length,2);
});
test('duplicate result hooks and separate target results of one cast cannot heal twice',async()=>{
 const f=fixture(),source=await f.cast(),one=f.result(source),two=f.result(source,{'speaker.actor':'secondary','speaker.token':'secondary','flags.pf2e.appliedDamage.uuid':f.secondary.uuid});
 await Promise.all([f.emit('createChatMessage',one,{},'player'),f.emit('createChatMessage',two,{},'player'),f.emit('createChatMessage',one,{},'player')]);
 assert.equal(source.flags[ID].communalHealing.resultMessageId,one.id);assert.equal(f.choices.length,0);
 await f.press(f.rollCard(source));await f.emit('createChatMessage',two,{},'player');assert.equal(f.applied.length,1);assert.equal(f.choices.length,1);
});
test('two actual casts of the same Heal each grant one benefit',async()=>{const f=fixture();await f.run();await f.run();assert.equal(f.applied.length,2);assert.equal(f.consumes(),2);});
test('a second primary target cannot be selected from a multi-target result',async()=>{const f=fixture({choice:'Scene.scene.Token.primary'});await f.run();assert.equal(f.applied.length,0);});
for(const [name,alter]of [
 ['another world',f=>f.game.world.id='sog'],['missing feat',f=>f.caster.items.delete('feat')],['three-action area Heal',f=>{f.spell.system.time.value='3';f.spell.system.area={type:'emanation',value:30};}],
 ['damage instead of healing',(f,m)=>{m.flags.pf2e.context.domains=['damage-received'];m.flags.pf2e.appliedDamage.isHealing=false;}],
 ['no cast source',(f,m)=>m.flags.pf2e.context.options=[]],['display-only card',(f,m,s)=>delete s.flags[ID].nativeCast],
 ['wrong spell origin',(f,m)=>m.flags.pf2e.origin.uuid='Actor.caster.Item.other'],['wrong rank',(f,m)=>m.flags.pf2e.origin.castRank=2],['a non-GM client',f=>f.game.user=f.player],
])test(`${name} does not grant communal healing`,async()=>{
 const f=fixture(),source=await f.cast(),roll=f.rollCard(source),message=f.result(source);alter(f,message,source);await f.emit('createChatMessage',message,{},'player');
 assert.equal(f.applied.length,0);assert.equal(f.choices.length,0);assert.equal(source.flags[ID].communalHealing,undefined);assert.equal(f.offerButton(roll),null);
});
test('a claimed application is not repeated after a lost applyDamage reply',async()=>{
 const f=fixture();f.secondary.applyDamage=async params=>{f.applied.push(params);throw Error('reply lost');};
 const {source,message,roll}=await f.run();await f.emit('createChatMessage',message,{},'player');
 assert.equal(f.applied.length,1);assert.equal(f.errors.length,1);assert.equal(source.flags[ID].communalHealing.status,'uncertain');
 assert.equal(f.offerButton(roll),null);assert.deepEqual(f.lines(roll),['共享治疗：未确认是否已为 secondary 应用 3 HP 治疗。','下一步（GM）：核对治疗记录和 HP，确认未应用再手动治疗。']);
 f.tokens[2].hidden=true;
 assert.deepEqual(f.lines(roll,f.other),['共享治疗：请 GM 核对结果。']);
 await assert.rejects(f.answer(APPLY,'player',{messageId:source.id,targetUuid:f.tokens[2].uuid}),{name:'AlreadyHandledError'});assert.equal(f.applied.length,1);
});
test('changing the chosen recipient to undead while choosing stops the application',async()=>{
 const f=fixture({choice:()=>{f.secondary.modeOfBeing='undead';return f.tokens[2].uuid;}}),{source}=await f.run();
 assert.equal(f.applied.length,0);assert.equal(f.errors[0].message,'共享治疗所选受益人无效或已改变。');assert.equal(source.flags[ID].communalHealing.status,'ready');
});
test('a 0.12.2 card left choosing offers the button instead of a window',async()=>{
 const f=fixture(),source=await f.cast(),roll=f.rollCard(source),message=f.result(source);
 await f.emit('createChatMessage',message,{},'player');source.flags[ID].communalHealing.status='choosing';
 await f.emit('createChatMessage',message,{},'player');
 assert.equal(f.choices.length,0);assert.equal(source.flags[ID].communalHealing.status,'choosing');assert.equal(f.offerButton(roll).textContent,OFFER);
 await f.press(roll);assert.equal(f.secondary.system.attributes.hp.value,13);assert.equal(source.flags[ID].communalHealing.status,'applied');assert.deepEqual(f.errors,[]);
});
test('undoing the primary healing moves the open offer to the next result of the same cast',async()=>{
 const f=fixture(),source=await f.cast(),roll=f.rollCard(source),first=f.result(source);
 await f.emit('createChatMessage',first,{},'player');first.flags.pf2e.appliedDamage.isReverted=true;
 await f.press(roll);assert.equal(f.errors[0].message,'这次治疗术的治疗已撤销或改变，不能再结算共享治疗。');assert.equal(f.choices.length,0);
 const second=f.result(source);await f.emit('createChatMessage',second,{},'player');
 assert.equal(source.flags[ID].communalHealing.resultMessageId,second.id);await f.press(roll);
 assert.equal(f.applied.length,1);assert.equal(f.secondary.system.attributes.hp.value,13);assert.equal(f.errors.length,1);
});
test('a settled offer stays put when a later result of the same cast arrives',async()=>{
 const f=fixture(),{source,message}=await f.run();message.flags.pf2e.appliedDamage.isReverted=true;
 await f.emit('createChatMessage',f.result(source),{},'player');
 assert.equal(source.flags[ID].communalHealing.status,'applied');assert.equal(source.flags[ID].communalHealing.resultMessageId,message.id);assert.equal(f.applied.length,1);
});
test('an offer change re-renders only the displayed roll cards of that cast',async()=>{
 const f=fixture(),source=await f.cast(),other=await f.cast(),shown=f.rollCard(source),hidden=f.rollCard(source),unrelated=f.rollCard(other);hidden.logged=false;
 await f.emit('updateChatMessage',source,{flags:{[ID]:{communalHealing:{status:'ready'}}}});
 await f.emit('updateChatMessage',source,{content:'edited'});
 assert.deepEqual(f.refreshed,[shown]);assert.equal(unrelated.logged,true);
});
// After a reload the chat log draws its latest cards before ready, so before this provider registers.
test('roll cards drawn before the provider registers are redrawn once while their offer is open',async()=>{
 const f=fixture(),open=await f.cast(),settled=await f.cast(),legacy=await f.cast();
 const openRoll=f.rollCard(open),undrawn=f.rollCard(open),settledRoll=f.rollCard(settled),legacyRoll=f.rollCard(legacy);undrawn.logged=false;
 for(const source of [open,settled,legacy])await f.emit('createChatMessage',f.result(source),{},'player');
 await f.press(settledRoll);assert.equal(settled.flags[ID].communalHealing.status,'applied');
 legacy.flags[ID].communalHealing.status='choosing';
 const refreshed=[],later=createCommunalHealing({game:f.game,fromUuid:async uuid=>f.docs.get(uuid),castEvents:f.casts,refresh:message=>refreshed.push(message)});
 later.register({Hooks:{on:()=>{},off:()=>{}},libWrapper:{register(){},unregister(){}}});
 assert.deepEqual(refreshed,[openRoll,legacyRoll]);
});
test('a viewer who cannot see the roll card content gets neither the offer nor the result line',async()=>{
 const f=fixture(),source=await f.cast(),roll=f.rollCard(source);
 Object.defineProperty(roll,'isContentVisible',{get:()=>f.game.user===f.gm});
 await f.emit('createChatMessage',f.result(source),{},'player');
 assert.equal(f.render(roll,f.player),null);assert.ok(f.offerButton(roll,f.gm));
 await f.press(roll,f.gm);assert.equal(source.flags[ID].communalHealing.status,'applied');
 assert.equal(f.render(roll,f.player),null);assert.deepEqual(f.lines(roll,f.gm),['共享治疗：已治疗 secondary。']);
});
test('a detached or display-only healing roll cannot acquire a cast marker',async()=>{
 const f=fixture(),source=await f.cast({consume:false});
 let data;const damage=async()=>({context:{options:new Set()},template:{}});f.spell.getDamage=(...args)=>f.wrappers.get(DAMAGE).call(f.spell,damage,...args);
 await f.wrappers.get(ROLL).call(f.spell,async()=>{data=await f.spell.getDamage();},{target:{closest:()=>({dataset:{messageId:source.id}})}});
 assert.deepEqual([...data.context.options],[]);
});
for(const [name,messageId]of [['no chat-card DOM',null],['a missing chat message','missing-message']])test(`Heal with ${name} preserves the native roll`,async()=>{
 const f=fixture(),event={target:{closest:()=>messageId?{dataset:{messageId}}:null}},expected={total:17};let calls=0;
 const result=await f.wrappers.get(ROLL).call(f.spell,async(nativeEvent,map)=>{calls++;assert.equal(nativeEvent,event);assert.equal(map,2);return expected;},event,2);
 assert.equal(result,expected);assert.equal(calls,1);assert.equal(f.choices.length,0);assert.equal(f.applied.length,0);
});
test('a non-Heal roll only uses the existing AV source lookup and calls the native roll once',async()=>{
 const f=fixture(),other={...f.spell,sourceId:'Compendium.pf2e.spells-srd.Item.other'},expected={total:9};let lookups=0,calls=0;
 const event={target:{closest:()=>{lookups++;return null;}}};
 const result=await f.wrappers.get(ROLL).call(other,async()=>{calls++;return expected;},event);
 assert.equal(result,expected);assert.equal(calls,1);assert.equal(lookups,1);assert.equal(f.applied.length,0);
});
test('a healing result referring to a missing Cast card is ignored without an error',async()=>{
 const f=fixture(),source=await f.cast(),message=f.result(source,{'flags.pf2e.context.options':[TAG+'missing-message']});
 await f.emit('createChatMessage',message,{},'player');assert.equal(f.errors.length,0);assert.equal(f.choices.length,0);assert.equal(f.applied.length,0);
});
for(const avSnapshot of ['before','after'])test(`AV ${avSnapshot} communal initialization shares one package registration and keeps Heal tagging`,async()=>{
 const f=fixture({avSnapshot}),cast=await f.cast();let data,nativeCalls=0;
 f.spell.getDamage=()=>f.wrappers.get(DAMAGE).call(f.spell,async()=>({context:{options:new Set()},template:{}}));
 const result=await f.wrappers.get(ROLL).call(f.spell,async()=>{nativeCalls++;return data=await f.spell.getDamage();},{target:{closest:()=>({dataset:{messageId:cast.id}})}});
 assert.equal(result,data);assert.equal(nativeCalls,1);assert.deepEqual([...data.context.options],[TAG+cast.id]);
 assert.deepEqual(f.registrations.filter(r=>r.path===ROLL),[{id:ID,path:ROLL}]);
 f.cleanup();assert.equal(typeof f.wrappers.get(ROLL),'function');f.cleanupAv();assert.equal(f.wrappers.has(ROLL),false);
});
test('removing the AV registration keeps the communal subscriber until its own cleanup',async()=>{
 const f=fixture({avSnapshot:'before'});f.cleanupAv();assert.equal(typeof f.wrappers.get(ROLL),'function');f.cleanup();assert.equal(f.wrappers.has(ROLL),false);
});
test('the shared roll wrapper preserves AV amp snapshots and recursive native calls',async()=>{
 const f=fixture({avSnapshot:'before'}),clones=[],nativeActors=[];
 const spell={...f.spell,sourceId:'Compendium.test.psi'},actor=f.caster;
 actor._source={items:[{_id:'amp',system:{rules:[{key:'RollOption',option:'amp-spell',value:false}]}}]};actor.rollOptions={all:{'amp-spell':false}};
 const card={id:'psi-cast',speaker:{actor:actor.id},flags:{[ID]:{avCast:{psiCantrip:true,itemUuid:spell.uuid,sourceId:spell.sourceId,amped:true,alternateAmp:null}},pf2e:{origin:{uuid:spell.uuid,actor:actor.uuid,castRank:3}}}};f.game.messages.set(card.id,card);
 actor.clone=(changes,options)=>{clones.push({changes,options});const copy={...actor,rollOptions:changes.flags.pf2e.rollOptions},variant={...spell,actor:copy};copy.items=new Map([[spell.id,variant]]);variant.loadVariant=()=>variant;variant.rollDamage=(event,map)=>f.wrappers.get(ROLL).call(variant,async()=>{nativeActors.push(copy);return {total:23};},event,map);return copy;};
 const event={target:{closest:()=>({dataset:{messageId:card.id}})}};
 const result=await f.wrappers.get(ROLL).call(spell,async()=>{throw Error('live actor damage must use the captured amp clone');},event,1);
 assert.equal(result.total,23);assert.equal(clones.length,1);assert.equal(nativeActors.length,1);assert.equal(nativeActors[0].rollOptions.all['amp-spell'],true);assert.equal(actor.rollOptions.all['amp-spell'],false);assert.equal(clones[0].options.keepId,true);assert.equal(f.choices.length,0);
 f.cleanup();assert.equal(typeof f.wrappers.get(ROLL),'function');
 const after=await f.wrappers.get(ROLL).call(spell,async()=>{throw Error('AV snapshot must remain installed');},event,1);assert.equal(after.total,23);assert.equal(clones.length,2);
});
test('another world adds no communal wrappers',()=>{const f=fixture({world:'sog'});assert.equal(f.wrappers.has(ROLL),false);assert.equal(f.wrappers.has(DAMAGE),false);});
test('PF2e 8.6.1 native rollDamage carries the exact cast ID through getDamage',async()=>{
 const path=process.env.PF2E_NATIVE_861_BUNDLE;assert.ok(path,'run through run-tests.mjs for the pinned native source');
 const source=readFileSync(path,'utf8'),start=source.indexOf('\tasync rollDamage(e, t) {',source.indexOf('async getDamage(e = { skipDialog: !0 })'));
 assert.ok(start>0);const end=source.indexOf('\n\tasync rollCounteract(',start),method=source.slice(start,end);
 const f=fixture(),cast=await f.cast();f.spell.isVariant=true;let rolled;
 const native=vm.runInNewContext(`({${method}}).rollDamage`,{htmlClosest:(node,selector)=>node.closest(selector),game:f.game,eventToRollParams:()=>({}),DamagePF2e:{roll:async(template,context)=>{rolled={template,context};return rolled;}}});
 f.spell.getDamage=(...args)=>f.wrappers.get(DAMAGE).call(f.spell,async()=>({template:{formula:'3d10+24'},context:{options:new Set(['healing'])}}),...args);
 const event={target:{closest:selector=>({dataset:selector==='[data-cast-rank]'?{castRank:'3'}:{messageId:cast.id}})}};
 const result=await f.wrappers.get(ROLL).call(f.spell,native.bind(f.spell),event);
 assert.equal(result,rolled);assert.equal(rolled.template.formula,'3d10+24');assert.deepEqual([...rolled.context.options],['healing',TAG+cast.id]);assert.equal(f.applied.length,0);
});

// status null: no offer is made. A refused answer keeps the offer open.
for(const [stage,expectedPrompts,status,refused] of [['active',1,'applied',false],['before cast',0,null,false],['while queued',0,null,false],['after payment',0,null,false],['while binding the receipt',0,null,false],['after the offer',0,'ready',true],['during choice',1,'ready',true],['before application',1,'cancelled',false]])test(`Heal keeps its primary result and spell slot when checking the feat: ${stage}`,async()=>{
 const f=fixture({choice:()=>{if(stage==='during choice')f.feat.suppressed=true;return f.tokens[2].uuid;}});
 if(stage==='before cast')f.feat.suppressed=true;
 const casting=f.cast();
 if(stage==='while queued')f.feat.suppressed=true;
 const cast=await casting;
 if(stage==='after payment')f.feat.isSuppressed=true;
 if(stage==='while binding the receipt'){
  const ensurePaid=f.casts.ensurePaid;
  f.casts.ensurePaid=async context=>{const paid=await ensurePaid(context);f.feat.suppressed=true;return paid;};
 }
 const update=cast.update;
 cast.update=async changes=>{
  const result=await update(changes),current=cast.flags[ID]?.communalHealing?.status;
  if(stage==='after the offer'&&current==='ready'||stage==='before application'&&current==='applying')f.feat.system={suppressed:true};
  return result;
 };
 const event={target:{closest:()=>({dataset:{messageId:cast.id}})}};
 const roll=await f.wrappers.get(ROLL).call(f.spell,()=>f.wrappers.get(DAMAGE).call(f.spell,async()=>({context:{options:new Set()}})),event);
 await f.primary.applyDamage({damage:-12,token:f.tokens[1],item:f.spell});
 const result=f.result(cast,{'flags.pf2e.context.options':[...roll.context.options]});
 await f.emit('createChatMessage',result,{},f.player.id);
 const card=f.rollCard(cast);if(f.offerButton(card))await f.press(card);
 assert.equal(f.consumes(),1);assert.equal(f.entry.system.slots.slot3.value,3);assert.equal(f.primary.system.attributes.hp.value,22);
 assert.equal(f.secondary.system.attributes.hp.value,stage==='active'?13:10);
 assert.equal(f.choices.length,expectedPrompts);assert.equal(cast.flags[ID].communalHealing?.status??null,status);
 if(status==='cancelled'){
  assert.deepEqual(f.lines(card),['共享治疗：已取消。']);
  f.tokens[2].hidden=true;
  assert.equal(f.render(card,f.other),null);
 }
 assert.deepEqual(f.errors.map(error=>error.message),refused?['施法者现在没有可用的共享治疗专长。']:[]);
});

for(const activeFirst of [true,false])test(`only the active copy of Communal Healing grants a benefit: active copy first ${activeFirst}`,async()=>{
 const f=fixture(),copy={...f.feat,id:'copy',uuid:'Actor.caster.Item.copy'};
 f.feat.suppressed=!activeFirst;copy.suppressed=activeFirst;f.caster.items.set(copy.id,copy);
 const {message,roll}=await f.run();await f.emit('createChatMessage',message,{},f.player.id);assert.equal(f.offerButton(roll),null);
 assert.equal(f.choices.length,1);assert.equal(f.applied.length,1);assert.equal(f.applied[0].params.item,activeFirst?f.feat:copy);
 assert.equal(f.secondary.system.attributes.hp.value,13);assert.equal(f.consumes(),1);assert.deepEqual(f.errors,[]);
});

test('reactivating the feat cannot grant a benefit from a Heal cast for another provider',async()=>{
 const f=fixture();f.casts.addMatcher(item=>item===f.spell);f.feat.suppressed=true;
 const cast=await f.cast();assert.ok(cast.flags[ID].nativeCast.id);
 f.feat.suppressed=false;
 await f.emit('createChatMessage',f.result(cast),{},f.player.id);
 assert.equal(f.choices.length,0);assert.equal(f.applied.length,0);assert.equal(f.consumes(),1);assert.deepEqual(f.errors,[]);assert.equal(cast.flags[ID].communalHealing,undefined);
});

for(const stage of ['before the cast leaves the queue','after payment before publishing'])test(`reactivating the feat ${stage} preserves primary Heal without a secondary benefit`,async()=>{
 const f=fixture();f.casts.addMatcher(item=>item===f.spell);f.feat.suppressed=true;
 if(stage==='after payment before publishing'){
  const consume=f.entry.consume;
  f.entry.consume=async(...args)=>{const paid=await consume(...args);if(paid)f.feat.suppressed=false;return paid;};
 }
 const casting=f.cast();
 if(stage==='before the cast leaves the queue')f.feat.suppressed=false;
 const cast=await casting;assert.ok(cast.flags[ID].nativeCast.id);
 const event={target:{closest:()=>({dataset:{messageId:cast.id}})}};
 const roll=await f.wrappers.get(ROLL).call(f.spell,()=>f.wrappers.get(DAMAGE).call(f.spell,async()=>({context:{options:new Set()}})),event);
 await f.primary.applyDamage({damage:-12,token:f.tokens[1],item:f.spell});
 await f.emit('createChatMessage',f.result(cast,{'flags.pf2e.context.options':[...roll.context.options]}),{},f.player.id);
 assert.equal(f.primary.system.attributes.hp.value,22);assert.equal(f.consumes(),1);
 assert.equal(f.secondary.system.attributes.hp.value,10);assert.equal(f.choices.length,0);assert.deepEqual(f.errors,[]);assert.equal(cast.flags[ID].communalHealing,undefined);
});

test('a required cast input changing in the queue still stops the cast before payment',async()=>{
 const f=fixture();let choice='first';
 f.casts.addCapture('chosenCastOption',()=>choice);
 const casting=f.cast();choice='second';await assert.rejects(casting,/排队期间施法配置已改变/);
 assert.equal(f.consumes(),0);assert.equal(f.game.messages.size,0);
});

test('an older Heal card without a feat snapshot uses its paid receipt and current feat',async()=>{
 const f=fixture(),cast=await f.cast();delete cast.flags[ID].communalHealingEligible;
 await f.emit('createChatMessage',f.result(cast),{},f.player.id);await f.press(f.rollCard(cast));
 assert.equal(f.consumes(),1);assert.equal(f.secondary.system.attributes.hp.value,13);assert.equal(f.choices.length,1);
});

for(const enabled of [true,false])test(`the communal setting ${enabled} takes precedence over the opposite character-links setting`,async()=>{
 const f=fixture({world:'custom-campaign',preferences:{enableCharacterLinks:!enabled,enableCommunalHealing:enabled}});
 await f.run();
 assert.equal(f.wrappers.has(DAMAGE),enabled);assert.equal(f.choices.length,Number(enabled));assert.equal(f.secondary.system.attributes.hp.value,enabled?13:10);
 assert.equal(f.consumes(),1);assert.deepEqual(f.errors,[]);
});
test('settlement reads each PF2e message item only after the TPA cast proof is present',async()=>{
 const counted=(message,spell)=>{let reads=0;Object.defineProperty(message,'item',{get(){reads++;return spell}});return ()=>reads};
 const f=fixture(),source=await f.cast(),message=f.result(source),sourceReads=counted(source,f.spell),resultReads=counted(message,f.spell);
 await f.emit('createChatMessage',message,{},'player');
 // Each settlement check reads the result and its source card once.
 assert(sourceReads()>0);assert.equal(resultReads(),sourceReads());assert.equal(source.flags[ID].communalHealing.status,'ready');assert.deepEqual(f.errors,[]);
 const g=fixture(),plain=await g.cast();delete plain.flags[ID].nativeCast;const plainReads=counted(plain,g.spell),other=g.result(plain),otherReads=counted(other,g.spell);
 await g.emit('createChatMessage',other,{},'player');
 assert.equal(plainReads(),0);assert.equal(otherReads(),0);assert.equal(g.applied.length,0);assert.deepEqual(g.errors,[]);
});
