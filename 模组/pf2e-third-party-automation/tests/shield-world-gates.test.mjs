import test from 'node:test';
import assert from 'node:assert/strict';
import {createShieldBlockEvents} from '../scripts/shield-block-events.mjs';
import {MODULE_ID as M} from '../scripts/rules.mjs';

const fortress='ujx5r8oipw7ercdr';

function blockFixture(world=fortress){
 const user={id:'gm',isGM:true},hooks=new Map(),delivered=[];
 const actor={id:'defender',uuid:'Actor.defender',type:'character',flags:{},items:[{sourceId:'Compendium.pf2e.feats-srd.Item.dSSwRyuhKTq1VubX'}],hitPoints:{value:50},attributes:{shield:{itemId:'shield',raised:true,broken:false,destroyed:false}},testUserPermission:u=>u===user,
  async update(changes){for(const [path,value]of Object.entries(changes)){const keys=path.split('.');let parent=this;for(const key of keys.slice(0,-1))parent=parent[key]??={};parent[keys.at(-1)]=structuredClone(value);}}
 };
 const token={id:'defender',uuid:'Scene.scene.Token.defender',documentName:'Token',actor,parent:{id:'scene'}};
 const source={verified:true,actorUuid:actor.uuid,tokenUuid:token.uuid,attackerActorUuid:'Actor.enemy',attackerTokenUuid:'Scene.scene.Token.enemy',attackItemUuid:'Actor.enemy.Item.weapon',weaponUuid:'Actor.enemy.Item.weapon',damageMessageId:'damage',rollIndex:0,sourceSnapshot:{proof:'exact-source'}};
 const game={world:{id:world},user,users:{activeGM:user,get:()=>user},messages:new Map(),combat:null};
 const observer=createShieldBlockEvents({game,fromUuid:async uuid=>uuid===actor.uuid?actor:uuid===token.uuid?token:null,resolveSource:async()=>source,validateSource:async({snapshot})=>snapshot?.proof==='exact-source'?source:{verified:false},onConfirmed:event=>delivered.push(event)});
 observer.register({Hooks:{on:(name,fn)=>hooks.set(name,fn),off(){}},socket:{register(){}}});
 const params={shieldBlockRequest:true,damage:12,token,rollOptions:new Set()};
 const native=async p=>{
  const message={id:'native-block',author:user,speaker:{actor:actor.id,scene:'scene',token:token.id},content:'native block',flags:{pf2e:{context:{type:'damage-taken',options:[...p.rollOptions]},appliedDamage:{shield:{id:'shield',damage:4}}}}};
  game.messages.set(message.id,message);hooks.get('createChatMessage')(message,{},user.id);return actor;
 };
 return {actor,token,game,observer,params,native,delivered,hooks};
}

test('shield event epoch follows the exact actor and token encounter while another encounter is viewed',async()=>{
 const f=blockFixture(),actual={id:'actual',started:true,round:3,turn:0,turns:[{id:'defender',actor:f.actor,token:f.token}]};
 f.game.combat={id:'viewed-other',started:true,round:10,turn:0,turns:[]};f.game.combats=new Map([[actual.id,actual]]);
 const prepared=await f.observer.beforeDamage(f.actor,f.params);
 await f.observer.wrapNativeDamage(f.actor,prepared.params,f.native);
 await f.observer.afterDamage(prepared.receipt,{applied:true,uncertain:false});
 assert.equal(f.delivered[0].epoch,'actual:3');
});

test('fortress native block dispatches one exact-weapon event after its real result card',async()=>{
 const f=blockFixture(),prepared=await f.observer.beforeDamage(f.actor,f.params);
 assert.ok(prepared?.receipt,'fortress must arm its existing block observer');
 assert.equal(f.delivered.length,0);
 await f.observer.wrapNativeDamage(f.actor,prepared.params,f.native);
 assert.equal(f.delivered.length,0);
 await f.observer.afterDamage(prepared.receipt,{applied:true,uncertain:false});
 assert.equal(f.delivered.length,1);assert.equal(f.delivered[0].weaponUuid,'Actor.enemy.Item.weapon');
 assert.equal(f.actor.flags[M].shieldBlockEvents.records[0].status,'confirmed');
 await f.observer.afterDamage(prepared.receipt,{applied:true,uncertain:false});assert.equal(f.delivered.length,1);
});

test('the fortress addition keeps unrelated worlds and same-name feats outside the observer',async()=>{
 const other=blockFixture('unreviewed-world');assert.equal(await other.observer.beforeDamage(other.actor,other.params),null);assert.deepEqual(other.actor.flags,{});
 const f=blockFixture();f.actor.items=[{name:'Disarming Block',sourceId:'Compendium.other.feats.Item.other'}];assert.equal(await f.observer.beforeDamage(f.actor,f.params),null);assert.deepEqual(f.actor.flags,{});
});

test('Reaction Checker ownership and an unreachable GM leave native damage in charge with a note on its result',async()=>{
 for(const [setup,status]of [
  [f=>{f.game.modules=new Map([['pf2e-reaction',{active:true}]]);f.game.settings={get:()=>['disarming-block']};},'upstream'],
  [f=>{f.game.users.activeGM=null;},'manual']
 ]){
  const f=blockFixture();setup(f);
  const prep=await f.observer.beforeDamage(f.actor,f.params);let result,native=0;
  await f.observer.wrapNativeDamage(f.actor,prep.params,p=>{
   native++;
   result={speaker:{actor:f.actor.id,scene:'scene',token:f.token.id},flags:{pf2e:{context:{type:'damage-taken',options:[...p.rollOptions]}}},updateSource(changes){this.notice=changes[`flags.${M}.disarmNotice`]}};
   f.hooks.get('preCreateChatMessage')(result,{}, {},'gm');
  });
  await f.observer.afterDamage(prep.receipt,{applied:true});assert.equal(native,1);assert.equal(result.notice.status,status);
  assert.deepEqual(f.delivered,[]);assert.deepEqual(f.actor.flags,{});
 }
});
