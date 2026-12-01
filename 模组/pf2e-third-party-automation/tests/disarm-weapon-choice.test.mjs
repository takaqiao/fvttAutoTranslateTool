import test from 'node:test';
import assert from 'node:assert/strict';
import {createDisarmContext} from '../scripts/disarm-context.mjs';
import {disarmWeaponOption} from '../scripts/disarming-block.mjs';
import {MODULE_ID as M} from '../scripts/rules.mjs';

function fixture(weapons=1,answer='gm'){
 const native=[],choices=[],assists=[],claims=[],results=[];
 const user={id:'user'},gm={id:'gm'},actor={uuid:'Actor.origin',type:'character',testUserPermission:()=>true},target={uuid:'Actor.enemy',type:'npc',items:[],testUserPermission:()=>false};
 const tokens=[actor,target].map((a,i)=>({uuid:`Scene.s.Token.${i}`,parent:{id:'s'},documentName:'Token',actor:a}));tokens.forEach(t=>{t.object={document:t};t.actor.getActiveTokens=()=>[t]});
 for(let i=0;i<weapons;i++)target.items.push({uuid:'Actor.enemy.Item.w'+i,type:'weapon',id:'w'+i,name:'secret '+i,system:{equipped:{carryType:'held',handsHeld:1},identification:{unidentified:{name:'外观'+i}}}});
 const first=target.items[0];target.items.push({type:'effect',flags:{[M]:{disarmingBlock:{kind:'weakened-grasp',weaponUuid:first.uuid}}}});
 class Variant {async use(params){native.push(params);return [{actor,message:{id:'check'}}]}}
 const action={toActionVariant:()=>new Variant()},other={toActionVariant:()=>new Variant()},actions=new Map([['disarm',action]]),game={user,users:{activeGM:gm},pf2e:{actions}};
 const provider=createDisarmContext({game,choose:async request=>{choices.push(request);return answer},processor:{
  assistDisarmWeapon:async p=>{assists.push(p);return first.uuid},
  prepareOrdinaryDisarm:async p=>{claims.push(p);return {nonce:'n',rollOptions:[disarmWeaponOption(p.weaponUuid),`${M}:disarming-block:n`,'skip-handling-message']}},
  settleOrdinaryDisarm:async p=>results.push(p)
 }});
 provider.register();
 return {game,actor,target,token:tokens[1],action,other,native,choices,claims,assists,results,first};
}
test('the sole or explicitly selected weapon is bound only on the native Disarm check',async()=>{
 for(const count of [1,2]){
  const f=fixture(count),params={actors:[f.actor],target:f.token,rollOptions:['retain'],difficultyClass:18};
  if(count===2)params.disarmWeaponUuid=f.first.uuid;
  await f.action.toActionVariant().use(params);
  assert.equal(f.choices.length,0);assert.deepEqual(params.rollOptions,['retain']);assert.equal(f.results.length,1);
  assert.equal(f.claims[0].weaponUuid,f.first.uuid);assert.ok(f.native[0].rollOptions.includes(disarmWeaponOption(f.first)));
  assert.deepEqual(f.native[0].difficultyClass,{value:18,slug:'reflex'});
  await f.other.toActionVariant().use(params);assert.equal(f.native[1],params);assert.equal(f.claims.length,1);
 }
});
test('closing the weapon choice rolls no Disarm and claims nothing',async()=>{
 const f=fixture(2,null),result=await f.action.toActionVariant().use({actors:[f.actor],target:f.token});
 assert.deepEqual(result,[]);assert.equal(f.native.length,0);assert.equal(f.claims.length,0);assert.equal(f.assists.length,0);
 assert.deepEqual([f.choices[0].title,f.choices[0].prompt],['卸武','选择本次要卸下的武器']);
});
test('nonowners see only appearance and may ask the GM to identify the chosen weapon',async()=>{
 const f=fixture(2);await f.action.toActionVariant().use({actors:[f.actor],target:f.token});
 const labels=f.choices[0].choices.map(o=>o.label).join(' ');
 assert.match(labels,/外观0/);assert.doesNotMatch(labels,/secret/);
 assert.equal(f.assists.length,1);assert.equal(f.claims[0].weaponUuid,f.first.uuid);
});
