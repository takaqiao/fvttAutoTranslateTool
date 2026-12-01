import test from 'node:test';
import assert from 'node:assert/strict';
import {createScareToDeath} from '../scripts/scare-to-death.mjs';
import {SCARE_SOURCE,scareSensePair} from '../scripts/scare-to-death-rules.mjs';
import {createScareDeathReview} from '../scripts/scare-to-death-review.mjs';
import {MODULE_ID as ID} from '../scripts/rules.mjs';

function assign(document, changes) {
  for (const [path, value] of Object.entries(changes)) {
    const keys = path.split('.'); let current = document;
    for (const key of keys.slice(0, -1)) current = current[key] ??= {};
    current[keys.at(-1)] = structuredClone(value);
  }
}
function fixture({change, phase = 'claim', duplicates = false, degrees = [2], sense=()=>({originSensesTarget:true,targetSensesOrigin:true,targetHearsOrigin:true}), choose} = {}) {
  const gm = {id: 'gm', isGM: true, active: true}, user = {id: 'owner', active: true}, saver = {id: 'saver', active: true};
  const users = Object.assign(new Map([gm, user, saver].map(user => [user.id, user])), {activeGM: gm});
  const writes = []; let changed = false, rolls = 0;
  const actor = {id: 'source', uuid: 'Actor.source', type: 'character', flags: {}, items: new Map(), system: {details: {languages: {value: ['common']}}}, testUserPermission: owner => owner === user, getStatistic: () => ({rank: 4}), hasCondition: () => false};
  const patient = id => ({id, uuid: `Actor.${id}`, type: 'character', modeOfBeing: 'living', items: new Map(), flags: {}, system: {details: {languages: {value: ['common']}}}, frightened: 0, testUserPermission: owner => owner === saver, isImmuneTo: () => false, getCondition(name) {return name === 'frightened' && this.frightened ? {value: this.frightened} : null;}, async update(changes) {writes.push({actorUUID: this.uuid, kind: 'actor-update'}); assign(this, changes);}, async createEmbeddedDocuments(_kind, data) {writes.push({actorUUID: this.uuid, kind: 'create'}); const docs = data.map((data, index) => ({...structuredClone(data), id: `effect${index}`, actor: this})); for (const doc of docs) this.items.set(doc.id, doc); await mutate('effect'); return docs;}, async deleteEmbeddedDocuments(_kind, ids) {writes.push({actorUUID: this.uuid, kind: 'delete'}); for (const id of ids) this.items.delete(id);}, async increaseCondition(_condition, {value}) {writes.push({actorUUID: this.uuid, kind: 'frightened'}); this.frightened = value;}});
  const original = patient('original'), replacement = patient('replacement');
  const scene = {id: 'scene', tokens: new Map()};
  const origin = {id: 'source', uuid: 'Scene.scene.Token.source', documentName: 'Token', parent: scene, actor, object: {distanceTo: () => 10}};
  const target = {id: 'target', uuid: 'Scene.scene.Token.target', documentName: 'Token', parent: scene, actor: original, object: {}};
  scene.tokens.set(origin.id, origin); scene.tokens.set(target.id, target);
  actor.getActiveTokens = () => [origin]; original.getActiveTokens = () => [target]; replacement.getActiveTokens = () => [target];
  const item = {id: 'feat', uuid: `${actor.uuid}.Item.feat`, actor, type: 'feat', sourceId: SCARE_SOURCE}; actor.items.set(item.id, item);
  const game = {user: gm, users, actors: new Map([actor, original, replacement].map(actor => [actor.id, actor])), scenes: new Map([[scene.id, scene]]), messages: new Map(), time: {worldTime: 100}};
  const context = {game, actor, original, replacement, origin, target, scene, user, gm, item};
  async function mutate(at) {if (!changed && phase === at && change) {changed = true; await change(context);}}
  if (duplicates) for (const id of ['first', 'duplicate']) original.items.set(id, {id, actor: original, type: 'effect', flags: {[ID]: {nativeEffectKey: 'scare-to-death:immunity'}}, async update(data) {writes.push({actorUUID: original.uuid, kind: 'effect-update'}); Object.assign(this, structuredClone(data)); await mutate('effect');}});
  const usage = {id: 'usage', actor, author: user, speaker: {actor: actor.id, scene: scene.id, token: origin.id}, flags: {[ID]: {usageInput: {targetUuids: [target.uuid]}}}, async update(changes) {assign(this, changes); if (this.flags[ID].scare?.claim?.state === 'intimidation-ready') await mutate('claim');}};
  game.messages.set(usage.id, usage);
  const fromUuid = async uuid => uuid === target.uuid ? target : null;
  const executor = {async roll(claim) {
    rolls++;
    const save=rolls===2,degree=degrees[rolls-1],roller=save?original:actor,stage=save?'fortitude':'intimidation';
    const card = {id: save?'original-save':'original-check', author: save?saver:user, actor:roller, isCheckRoll: true, speaker: {actor: roller.id, scene: scene.id, token: save?target.id:origin.id}, rolls: [{_evaluated: true, total: 25, options: {degreeOfSuccess: degree}, toJSON: () => ({evaluated: true})}], flags: {pf2e: {origin: {actor: actor.uuid, uuid: item.uuid}, context: {origin: {actor: actor.uuid, token: origin.uuid}, target: {actor: claim.targetActorUuid, token: target.uuid}, type: save?'saving-throw':'skill-check', action: 'scare-to-death', dc: {slug: save?'intimidation':'will', value: 20}, options: [`${ID}:scare:${claim.nonce}:${stage}`, 'item:trait:incapacitation'], outcome: ['criticalFailure','failure','success','criticalSuccess'][degree]}}}};
    game.messages.set(card.id, card); return card;
  }};
  game.pf2e={settings:{iwr:true}};
  const provider = createScareToDeath({game, fromUuid, executor, sense, choose, makeEffect: data => ({...data,getRollOptions:()=>data.system.traits.value.map(trait=>'item:trait:'+trait)})});
  const run = () => provider.executeUsage({actor, item, message: usage, user, action: 'scare-to-death'});
  return {...context, usage, provider, run, writes, rolls: () => rolls};
}

test('unresolved senses go only to the GM and their hearing ruling determines the owner penalty',async()=>{
 let question;
 const f=fixture({sense:scareSensePair,choose:async request=>{question=request;return 'unheard'}});
 await f.run();
 assert.equal(question.user,f.gm);
 assert.equal(f.usage.flags[ID].scare.claim.penalty,-4);
 assert.equal(f.rolls(),1);
});

test('declining mutual perception leaves both the native check and temporary immunity unused',async()=>{
 const asked=[],f=fixture({sense:scareSensePair,choose:async request=>{asked.push([request.title,request.cancel]);return null;}});
 assert.deepEqual(await f.run(),{status:'cancelled',result:'已取消肝胆俱裂。'});
 assert.deepEqual(asked,[['肝胆俱裂','stop']]);
 assert.equal(f.rolls(),0);assert.equal(f.original.items.size,0);assert.deepEqual(f.writes,[]);assert.equal(f.usage.flags[ID]?.scare,undefined);
});
test('public sound collisions confirm hearing; blocked sound leaves the other senses undecided',()=>{
 const level={},scene={levels:new Map([['ground',level]])};
 const token=x=>({parent:scene,level:'ground',object:{center:{x,y:0},distanceTo:()=>5},actor:{emitsSound:true,hasCondition:()=>false}});
 const origin=token(0),target=token(5);
 const CONFIG={Canvas:{polygonBackends:{sound:{testCollision:(a,_b,options)=>{assert.equal(options.level,level);return a.x===5;}}}}};
 const canvas={get visibility(){assert.fail('unrelated scene visibility was read');}};
 assert.deepEqual(scareSensePair(origin,target,{canvas,CONFIG}),{originSensesTarget:true,targetSensesOrigin:null,targetHearsOrigin:false});
});

async function deathFixture(t,options={}){
 const f=fixture({degrees:[3,0]});
 f.original.attributes={immunities:options.deathImmune?[{type:'death-effects',test:opts=>opts.has('item:trait:death')}]:[]};
 f.original.isImmuneTo=()=>options.fearImmune===true;
 f.usage.whisper=options.whisper??[f.gm.id];
 const otherGM={id:'other',isGM:true,active:true};f.game.users.set(otherGM.id,otherGM);
 const privateNotes=[],changes=[],choices=[];
 f.original.statuses=new Set();
 f.original.toggleStatusEffect=async(_status,{active})=>{changes.push(['dead',active]);if(active)f.original.statuses.add('dead');else f.original.statuses.delete('dead');};
 const combat={id:'battle',combatants:new Map()};f.game.combats=new Map([[combat.id,combat]]);
 const combatant=f.target.combatant={id:'t',uuid:'Combat.battle.Combatant.t',parent:combat,token:f.target,actor:f.original,defeated:false,async update({defeated}){changes.push(['defeated',defeated]);this.defeated=defeated;}};
 combat.combatants.set(combatant.id,combatant);
 const chat=globalThis.ChatMessage;
 globalThis.ChatMessage={create:async data=>{
  const note={...structuredClone(data),id:'review',author:f.gm,async update(changes){assign(this,changes);}};
  f.game.messages.set(note.id,note);privateNotes.push(note);return note;
 }};
 t.after(()=>{globalThis.ChatMessage=chat;});
 await f.run();
 const death=createScareDeathReview({game:f.game,fromUuid:async()=>f.scene.tokens.get(f.target.id),choose:async()=>choices.shift()?.()});
 death.register(()=>{});
 const note=privateNotes[0];
 return {...f,note,death,choices,changes,combatant,edit:revision=>death.edit(f.usage,note,revision)};
}

test('a lethal save records narrow GM evidence, then allows separate and repeat-safe marker corrections',async t=>{
 const f=await deathFixture(t);
 assert.equal(f.rolls(),2);assert.deepEqual(f.changes,[]);
 assert.deepEqual(f.note.whisper,[f.gm.id]);assert.equal(f.original.items.size,1);
 for(const key of ['result','deathImmune','fortitudeDegree','checkDegree'])assert.equal(key in f.usage.flags[ID].scare.claim,false);
 const dom=()=>({dataset:{},children:[],append(child){this.children.push(child);},addEventListener(type,fn){this['on'+type]=fn;},querySelector(){return null;},ownerDocument:{createElement:()=>dom()}});
 const root=dom(); f.death.render(f.usage,root); assert.match(root.children[0].textContent,/威吓大成功.*强韧大失败/);
 assert.doesNotMatch(f.note.content,/@UUID|ChatMessage\./);
 const noteRoot=dom();f.death.render(f.note,noteRoot);
 const [link]=noteRoot.children;assert.equal(link.className,'message-buttons tpa-card-buttons');assert.equal(link.children[0].textContent,'查看专长卡');
 const scrolled=[],ui=globalThis.ui;t.after(()=>{globalThis.ui=ui;});
 globalThis.ui={chat:{rendered:true,activate(){},element:{querySelectorAll:()=>[{dataset:{messageId:f.usage.id},scrollIntoView:options=>scrolled.push(options)}]}}};
 Object.assign(f.usage,{visible:true,isContentVisible:true});
 assert.equal(await link.children[0].onclick(),true);assert.equal(scrolled.length,1);
 f.choices.push(()=>({dead:true,defeated:true}));
 await Promise.all([f.edit(0),assert.rejects(f.edit(0),/变化/)]);
 assert.deepEqual(f.changes,[['dead',true],['defeated',true]]);
 f.choices.push(()=>({dead:false,defeated:true}));await f.edit(2);
 assert.deepEqual(f.changes,[['dead',true],['defeated',true],['dead',false]]);
 await f.run();assert.equal(f.rolls(),2);assert.equal(f.original.items.size,1);
 f.game.user=f.user;const hidden=dom();f.death.render(f.usage,hidden);assert.equal(hidden.children.length,0);
});
test('GM may keep markers unchanged; relinking during correction prevents both writes',async t=>{
 const f=await deathFixture(t);
 f.choices.push(()=>({keep:true}));await f.edit(0);assert.deepEqual(f.changes,[]);
 f.choices.push(()=>{f.target.actor=f.replacement;return {dead:true,defeated:true};});
 await assert.rejects(f.edit(1),/变化/);assert.deepEqual(f.changes,[]);
});
test('a partially written death marker is read back on correction without replaying it',async t=>{
 const f=await deathFixture(t);
 const update=f.combatant.update;f.combatant.update=async()=>{throw Error('disconnected');};
 f.choices.push(()=>({dead:true,defeated:true}));await assert.rejects(f.edit(0),/disconnected/);
 assert.deepEqual(f.changes,[['dead',true]]);assert.equal(f.note.flags[ID].scare.deathReview.status,'updating');
 f.combatant.update=update;f.choices.push(()=>({dead:true,defeated:true}));await f.edit(1);
 assert.deepEqual(f.changes,[['dead',true],['defeated',true]]);
});
test('replacement encounter combatants are never marked by an earlier death result',async t=>{
 const f=await deathFixture(t);
 const combat=f.combatant.parent;
 f.target.combatant={...f.combatant,id:'replacement',uuid:'Combat.battle.Combatant.replacement'};
 combat.combatants.delete(f.combatant.id);combat.combatants.set('replacement',f.target.combatant);
 f.choices.push(()=>({dead:true}));await f.edit(0);
 assert.deepEqual(f.changes,[['dead',true]]);assert.equal(f.target.combatant.defeated,false);
});
test('a changed native roll cannot authorize later GM marker edits',async t=>{
 const f=await deathFixture(t);
 f.game.messages.get('original-save').rolls[0].total++;
 await assert.rejects(f.edit(0),/专长卡/);assert.deepEqual(f.changes,[]);
});
for(const [name,options,rolls] of [['fear immunity',{fearImmune:true},1],['death immunity',{deathImmune:true},2],['author-only origin',{whisper:['owner']},2]])test(name+' preserves immunity without creating a death review for unauthorized application',async t=>{
 const f=await deathFixture(t,options);
 assert.equal(f.rolls(),rolls);assert.equal(f.original.items.size,1);assert.equal(f.note,undefined);assert.deepEqual(f.changes,[]);
});

const changes = {
  relink: ({target, replacement}) => {target.actor = replacement;},
  deletedToken: ({scene, target}) => {scene.tokens.delete(target.id);},
  replacedToken: ({scene, target}) => {scene.tokens.set(target.id, {...target});},
  deletedScene: ({game, scene}) => {game.scenes.delete(scene.id);},
  changedGM: ({game}) => {game.users.activeGM = {id: 'new-gm', isGM: true, active: true};},
  lostOwner: ({actor}) => {actor.testUserPermission = () => false;},
  disconnectedOwner: ({user}) => {user.active = false;},
  replacedSourceItem: ({actor, item}) => {actor.items.set(item.id, {...item});},
  replacedTargetActor: ({game, original}) => {game.actors.set(original.id, {...original});},
};
for (const [name, change] of Object.entries(changes)) test(`${name} during the saved claim cannot write a target reservation or replay`, async () => {
  const f = fixture({change});
  await assert.rejects(f.run);
  assert.equal(f.writes.length, 0);
  assert.equal(f.rolls(), 0);
  assert.ok(f.usage.flags[ID].scare.claim, 'the initial claim remains persisted');
  await assert.rejects(f.run);
  assert.equal(f.writes.length, 0);
  assert.equal(f.rolls(), 0);
});
test('a legitimate native result completes on the original actor once', async () => {
  const f = fixture();
  await f.run();
  assert.equal(f.original.frightened, 2);
  assert.equal(f.replacement.frightened, 0);
  assert.ok(f.writes.every(write => write.actorUUID === f.original.uuid));
  assert.equal(f.usage.flags[ID].scare.claim.state, 'done');
  assert.equal(f.original.flags[ID].scare.pending, null);
  const writes = f.writes.length;
  await f.run();
  assert.equal(f.rolls(), 1);
  assert.equal(f.writes.length, writes);
});
test('relink during an immunity write stops the following condition writes', async () => {
  const f = fixture({change: changes.relink, phase: 'effect'});
  await assert.rejects(f.run);
  assert.equal(f.original.frightened, 0);
  assert.equal(f.replacement.frightened, 0);
  assert.equal(f.writes.some(write => write.actorUUID === f.replacement.uuid), false);
  assert.equal(f.usage.flags[ID].scare.claim.state, 'uncertain');
});
test('relink during an existing immunity update preserves its duplicate for GM review', async () => {
  const f = fixture({change: changes.relink, phase: 'effect', duplicates: true});
  await assert.rejects(f.run);
  assert.equal(f.original.items.has('duplicate'), true);
  assert.equal(f.writes.some(write => write.kind === 'delete'), false);
  assert.equal(f.writes.some(write => write.actorUUID === f.replacement.uuid), false);
});
