import test from 'node:test';
import assert from 'node:assert/strict';
import {createEldamonVoltageProvider} from '../scripts/eldamon-voltage-executor.mjs';
import {createGlimpseCompat} from '../scripts/glimpse-compat.mjs';
import {createGlimpseExpiry} from '../scripts/glimpse-expiry.mjs';
import {createReactionChecks,REACTION_CHECK_SOURCES} from '../scripts/reaction-checks.mjs';
import {registerUsageEvents} from '../scripts/usage-events.mjs';
import {createAvAutomation} from '../scripts/av-automation.mjs';
import {WAVE_SOURCE} from '../scripts/av-wave-repair.mjs';
import {createMetapowerProvider} from '../scripts/metapower/provider.mjs';
import {createPilgrimRewards} from '../scripts/sog-pilgrim-rewards.mjs';
import {createDeathsCall} from '../scripts/deaths-call.mjs';
import {createEldamonElectricityProvider} from '../scripts/eldamon-electricity-provider.mjs';
import {ELECTRICITY_SOURCES} from '../scripts/eldamon-electricity.mjs';
import {createSpiritualScarExpiry} from '../scripts/spiritual-scar-expiry.mjs';
import {createCampaignFeats} from '../scripts/campaign-feats.mjs';
import {createKnowledgeAutomation} from '../scripts/knowledge-automation.mjs';
import {createRoaringApplause} from '../scripts/roaring-applause.mjs';
import {unlinkedTokenActors,deltaOrBase} from '../scripts/actor-state-index.mjs';

const ID='pf2e-third-party-automation',FORTRESS='ujx5r8oipw7ercdr';
const values=c=>Array.from(c?.values?.()??c??[]);
const settle=()=>new Promise(resolve=>setTimeout(resolve,0));
// Token documents link back to their scenes; comparing them would make a failure message walk the whole world.
const builtIds=w=>[...w.built].map(token=>token.id);

/** A world whose unlinked Tokens behave like Foundry 14: the first read of `actor` or
 * `delta` builds the synthetic Actor from the base Actor and the stored delta. */
function world({id='plain-world',role='gm',scenes=3,perScene=20}={}){
 const built=new Set(),gm={id:'gm',name:'GM',isGM:true,active:true,targets:new Set()},player={id:'player',name:'玩家',isGM:false,active:true,targets:new Set()};
 const users=new Map([[gm.id,gm],[player.id,player]]);users.activeGM=gm;
 const actors=new Map(),sceneMap=new Map(),hooks=new Map();
 const game={world:{id},system:{id:'pf2e',version:'8.7.2'},user:role==='gm'?gm:player,users,actors,scenes:sceneMap,messages:new Map(),combats:new Map(),combat:null,
  time:{worldTime:0},settings:{get(){},settings:new Map()},modules:new Map(),pf2e:{},items:new Map()};
 game.userId=game.user.id;
 const Hooks={on(name,fn){const list=hooks.get(name)??[];list.push(fn);hooks.set(name,list);return list.length},once(){},off(){}};
 const fire=async(name,...args)=>{for(const fn of hooks.get(name)??[])await fn(...args)};
 const socket={register(){},executeAsUser:async()=>({ok:true})},libWrapper={register(){},unregister(){}};
 function document(source,{uuid,token=null}){
  const actor={id:source._id,uuid,name:source.name,type:source.type,isToken:!!token,token,flags:structuredClone(source.flags??{}),system:{},items:new Map(),_source:source,
   testUserPermission:()=>true,getActiveTokens:()=>[],hasCondition:()=>false,getRollOptions:()=>[],
   async update(changes){actor.updates.push(changes)},updates:[],deleted:[],
   async deleteEmbeddedDocuments(_type,ids){actor.deleted.push(...ids);for(const id of ids)actor.items.delete(id)},
   getDependentTokens:()=>token?[token]:values(sceneMap).flatMap(scene=>values(scene.tokens)).filter(t=>t.actorId===source._id)};
  for(const data of source.items??[]){
   if(data._tombstone)continue;
   const item={...structuredClone(data),id:data._id,uuid:`${uuid}.Item.${data._id}`,actor,parent:actor,get sourceId(){return this._stats?.duplicateSource??this._stats?.compendiumSource??null},
    async update(changes){item.updates.push(changes)},updates:[]};
   item.system??={};actor.items.set(item.id,item);
  }
  actor.itemTypes=Object.groupBy(values(actor.items),item=>item.type);actor.itemTypes.effect??=[];
  return actor;
 }
 function base(id,{type='npc',items=[],flags={}}={}){
  const actor=document({_id:id,name:id,type,items,flags},{uuid:`Actor.${id}`});
  actors.set(id,actor);return actor;
 }
 function scene(sceneId){const s={id:sceneId,uuid:`Scene.${sceneId}`,tokens:new Map()};sceneMap.set(sceneId,s);return s}
 function token(s,tokenId,baseActor,delta=null){
  let synthetic,materialized;
  const t={id:tokenId,uuid:`${s.uuid}.Token.${tokenId}`,documentName:'Token',parent:s,actorLink:false,actorId:baseActor.id,_source:{delta},hidden:false,
   get baseActor(){return actors.get(this.actorId)??null},
   get actor(){built.add(this);synthetic??=document(merge(this.baseActor._source,delta??{}),{uuid:`${this.uuid}.Actor.${this.actorId}`,token:this});return synthetic},
   get delta(){built.add(this);materialized??={_source:delta??{}};return materialized}};
  s.tokens.set(tokenId,t);return t;
 }
 function linked(s,tokenId,actor){const t={id:tokenId,uuid:`${s.uuid}.Token.${tokenId}`,documentName:'Token',parent:s,actorLink:true,actorId:actor.id,_source:{delta:null},actor,baseActor:actor};s.tokens.set(tokenId,t);return t}
 const pc=base('pc',{type:'character'}),goblin=base('goblin'),skeleton=base('skeleton');
 for(let n=0;n<scenes;n++){
  const s=scene(`scene${n}`);linked(s,`pc${n}`,pc);
  for(let i=0;i<perScene;i++)token(s,`npc${n}-${i}`,i%2?goblin:skeleton,i%3?null:{_id:`npc${n}-${i}`,system:{attributes:{hp:{value:3}}},items:[],flags:{}});
 }
 return {game,built,gm,player,pc,goblin,skeleton,base,scene,token,Hooks,fire,socket,libWrapper,unlinked:scenes*perScene};
}
function merge(base,delta){
 const ids=new Set((delta.items??[]).map(item=>item._id));
 return {...structuredClone(base),flags:mergeFlags(structuredClone(base.flags??{}),structuredClone(delta.flags??{})),items:[...structuredClone(delta.items??[]),...structuredClone(base.items??[]).filter(item=>!ids.has(item._id))]};
}
function mergeFlags(target,source){
 for(const [key,value] of Object.entries(source))target[key]=value&&typeof value==='object'&&!Array.isArray(value)&&target[key]&&typeof target[key]==='object'?mergeFlags(target[key],value):value;
 return target;
}
/** A fourth scene the client has never viewed, holding one unlinked Token with `delta`. */
function unopened(w,delta,baseActor=w.goblin){
 const s=w.scene('unopened');
 return w.token(s,'marked',baseActor,{_id:'marked',...delta});
}

test('reading a Token actor in the synthetic world builds it once, as Foundry 14 does',()=>{
 const w=world(),token=w.game.scenes.get('scene0').tokens.get('npc0-0');
 assert.equal(w.built.size,0);assert.equal(token.actor,token.actor);assert.equal(token.actor.uuid,'Scene.scene0.Token.npc0-0.Actor.skeleton');assert.equal(w.built.size,1);
});

test('the scan helper skips linked Tokens and builds only Tokens whose delta or base could match',()=>{
 const w=world(),marked=unopened(w,{flags:{[ID]:{probe:true}}});
 const probed=deltaOrBase(data=>!!data.flags?.[ID]?.probe);
 assert.deepEqual(unlinkedTokenActors(w.game,probed).map(actor=>actor.uuid),[marked.actor.uuid]);assert.equal(w.built.size,1);
 w.skeleton._source.flags[ID]={probe:true};
 assert.equal(unlinkedTokenActors(w.game,probed).length,1+w.unlinked/2);
});

for(const role of ['player','gm'])test(`voltage continuations: login and first lookup build no Token actor on the ${role}`,async()=>{
 const w=world({role}),provider=createEldamonVoltageProvider({game:w.game,fromUuid:async()=>null});
 provider.register({Hooks:w.Hooks,socket:w.socket});
 assert.deepEqual(provider.getContinuations(w.pc.uuid),[]);
 assert.equal(w.built.size,0);
});
test('voltage continuations still find an activation stored on an unlinked Token in an unopened scene',()=>{
 const w=world({role:'player'}),activation={nonce:'n1',status:'armed',messageUuid:'ChatMessage.card',originUuid:'Scene.unopened.Token.marked',channelTimestamp:0};
 const marked=unopened(w,{flags:{[ID]:{voltage:{activations:{n1:{...activation,actorUuid:'Scene.unopened.Token.marked.Actor.goblin'}}}}}});
 const provider=createEldamonVoltageProvider({game:w.game,fromUuid:async()=>null});provider.register({Hooks:w.Hooks,socket:w.socket});
 assert.deepEqual(provider.getContinuations(marked.actor.uuid).map(e=>e.nonce),['n1']);
 assert.deepEqual(builtIds(w),['marked']);
});

test('Glimpse of Redemption: GM login in a world without it builds no Token actor',async()=>{
 const w=world(),compat=createGlimpseCompat({game:w.game});compat.register({Hooks:w.Hooks});
 assert.equal(await compat.initialize({game:w.game}),false);
 assert.equal(w.built.size,0);
});
test('Glimpse of Redemption: an armed leftover effect on an unlinked Token in an unopened scene is still found',()=>{
 const w=world();unopened(w,{items:[{_id:'glimpse',type:'effect',system:{},flags:{[ID]:{glimpseExpiry:{status:'armed'}}}}]});
 assert.equal(createGlimpseExpiry({game:w.game}).hasArmedEffects(),true);
 assert.deepEqual(builtIds(w),['marked']);
});

for(const role of ['player','gm'])test(`reaction checks and Eat Fortune: registration builds no Token actor on the ${role}`,()=>{
 const w=world({role});createReactionChecks({game:w.game,fromUuid:async()=>null}).register({Hooks:w.Hooks,libWrapper:w.libWrapper,socket:w.socket});
 assert.equal(w.built.size,0);
});
test('reaction checks still expire a timed effect on an unlinked Token in an unopened scene',async()=>{
 const w=world(),marked=unopened(w,{items:[{_id:'pointed',type:'effect',system:{},flags:{[ID]:{reactionChecks:{expiresAt:-1}}}}]});
 createReactionChecks({game:w.game,fromUuid:async()=>null}).register({Hooks:w.Hooks,libWrapper:w.libWrapper,socket:w.socket});
 assert.deepEqual(builtIds(w),['marked']);
 await w.fire('updateWorldTime');await settle();
 assert.deepEqual(marked.actor.deleted,['pointed']);
});
test('Eat Fortune still tracks an NPC whose base Actor has the feat',()=>{
 const w=world();w.goblin._source.items.push({_id:'eat',type:'feat',_stats:{compendiumSource:'Compendium.pf2e.feats-srd.Item.rFmJVDdB313EibTs'},system:{}});
 createReactionChecks({game:w.game,fromUuid:async()=>null}).register({Hooks:w.Hooks,libWrapper:w.libWrapper,socket:w.socket});
 assert.equal(w.built.size,w.unlinked/2);
});

for(const [name,type,source,createProvider] of [
 ['Eat Fortune','feat',REACTION_CHECK_SOURCES.eat,createReactionChecks],
 ['Clock','feat',REACTION_CHECK_SOURCES.clock,createReactionChecks],
 ['Squawk','feat',REACTION_CHECK_SOURCES.squawk,createReactionChecks],
 ['AV wave repair','feat',WAVE_SOURCE,createAvAutomation],
 ['Eldamon Charged','condition',ELECTRICITY_SOURCES.charged,createEldamonElectricityProvider],
])test(`${name} scans copied items using the embedded PF2e source ID`,async()=>{
 const w=world({id:FORTRESS}),scene=w.scene('unopened'),other='Item.unrelated';
 const items=(_stats,flags={})=>[{_id:'copied',type,_stats,flags,system:{rules:[]}}];
 const base=w.base('original',{items:items({duplicateSource:source})});
 w.token(scene,'from-base',base);
 w.token(scene,'from-delta',w.goblin,{items:items({duplicateSource:source})});
 w.token(scene,'copied-match',w.goblin,{items:items({duplicateSource:source,compendiumSource:other})});
 w.token(scene,'copied-other',w.goblin,{items:items({duplicateSource:other,compendiumSource:source})});
 w.token(scene,'legacy',w.goblin,{items:items({},{core:{sourceId:source}})});

 const castEvents={addMatcher(){},addCapture(){},register(){return ()=>{}}};
 const provider=createProvider({game:w.game,fromUuid:async()=>null,castEvents});
 provider.register({Hooks:w.Hooks,libWrapper:w.libWrapper,socket:w.socket});
 await settle();
 assert.deepEqual(builtIds(w),['from-base','from-delta','copied-match','legacy']);
});

test('usage frequency tracking: GM login builds no Token actor',()=>{
 const w=world();registerUsageEvents({game:w.game,Hooks:w.Hooks,executeUsage:async()=>{},libWrapper:null,canvas:null,tracksFrequency:()=>true});
 assert.equal(w.built.size,0);
});
test('usage frequency tracking seeds an unlinked Token whose delta holds a tracked item',()=>{
 const w=world();unopened(w,{items:[{_id:'breath',type:'action',system:{frequency:{value:1,max:1}}}]});
 registerUsageEvents({game:w.game,Hooks:w.Hooks,executeUsage:async()=>{},libWrapper:null,canvas:null,tracksFrequency:()=>true});
 assert.deepEqual(builtIds(w),['marked']);
});

test('AV automation: GM login and the first timed pass build no Token actor',async()=>{
 const w=world(),provider=createAvAutomation({game:w.game,fromUuid:async()=>null,castEvents:{addMatcher(){},addCapture(){},register(){return ()=>{}}}});
 provider.register({Hooks:w.Hooks,socket:w.socket});await settle();
 await w.fire('updateWorldTime');await settle();
 assert.equal(w.built.size,0);
});
test('AV automation still repairs the wave feature stored on an unlinked Token in an unopened scene',async()=>{
 const w=world();unopened(w,{items:[{_id:'wave',type:'feat',_stats:{compendiumSource:WAVE_SOURCE},system:{rules:[]},flags:{}}]});
 const provider=createAvAutomation({game:w.game,fromUuid:async()=>null,castEvents:{addMatcher(){},addCapture(){},register(){return ()=>{}}}});
 provider.register({Hooks:w.Hooks,socket:w.socket});await settle();
 assert.deepEqual(builtIds(w),['marked']);
});

test('metapower: GM login builds no Token actor',async t=>{
 const previous=globalThis.CONFIG;globalThis.CONFIG={Actor:{sheetClasses:{character:{}}},Dice:{rolls:[]}};
 t.after(()=>{if(previous===undefined)delete globalThis.CONFIG;else globalThis.CONFIG=previous});
 const w=world();w.game.pf2e.actions={};
 createMetapowerProvider({game:w.game,fromUuid:async()=>null}).register({Hooks:w.Hooks,libWrapper:w.libWrapper,socket:w.socket});
 await settle();assert.equal(w.built.size,0);
});

for(const role of ['player','gm'])test(`Season of Ghosts pilgrim rewards: login builds no Token actor on the ${role}`,async()=>{
 const w=world({id:'sog-2',role}),pilgrim=await createPilgrimRewards({game:w.game,fromUuid:async()=>null,choose:async()=>null,canvas:null});
 assert.equal(pilgrim.enabled,true);pilgrim.register({Hooks:w.Hooks,socket:w.socket});await settle();
 assert.equal(w.built.size,0);
});

test(`Death's Call: GM login in bob-2 builds no Token actor`,()=>{
 const w=world({id:'bob-2'});createDeathsCall({game:w.game,fromUuid:async()=>null,nativeCasts:{}}).register({Hooks:w.Hooks});
 assert.equal(w.built.size,0);
});

test('electricity: GM login where basic settlement is on builds no Token actor',()=>{
 const w=world({id:FORTRESS});createEldamonElectricityProvider({game:w.game,fromUuid:async()=>null}).register({Hooks:w.Hooks,socket:w.socket});
 assert.equal(w.built.size,0);
});

test('electricity still indexes a charged condition stored on an unlinked Token in an unopened scene',()=>{
 const w=world({id:FORTRESS});unopened(w,{items:[{_id:'charged',type:'condition',_stats:{compendiumSource:'Compendium.battlezoo-eldamon-pf2e.conditions.Item.Bi2aHykg6CZrQCnR'},system:{badge:{value:1}}}]});
 createEldamonElectricityProvider({game:w.game,fromUuid:async()=>null}).register({Hooks:w.Hooks,socket:w.socket});
 assert.deepEqual(builtIds(w),['marked']);
});

test('Spiritual Scar expiry: GM recovery builds no Token actor',async()=>{
 const w=world({id:FORTRESS});await createSpiritualScarExpiry({game:w.game}).register({Hooks:w.Hooks});
 assert.equal(w.built.size,0);
});

test('Roaring Applause: GM registration builds no Token actor',t=>{
 const w=world({id:'bob-2'}),provider=createRoaringApplause({game:w.game,nativeCasts:{addInvocationAdapter(){}},effects:{list:()=>[]},saveEvidence:{register(){},cleanup(){}}});
 t.after(()=>provider.cleanup());
 provider.register({Hooks:w.Hooks,socket:w.socket});
 assert.equal(w.built.size,0);
});

test('campaign feats: the first turn change builds no Token actor',async()=>{
 const w=world();createCampaignFeats({game:w.game,fromUuid:async()=>null}).register({Hooks:w.Hooks,socket:w.socket,libWrapper:w.libWrapper});
 await w.fire('updateCombat',{},{turn:1});assert.equal(w.built.size,0);
});

test('knowledge automation: the first maintenance pass builds no Token actor',async()=>{
 const w=world();createKnowledgeAutomation({game:w.game,fromUuid:async()=>null}).register({Hooks:w.Hooks,socket:w.socket,libWrapper:w.libWrapper});
 await w.fire('updateCombat',{},{turn:1});await settle();assert.equal(w.built.size,0);
});
