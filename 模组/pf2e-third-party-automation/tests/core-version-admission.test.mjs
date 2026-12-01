import test from 'node:test';
import assert from 'node:assert/strict';
import {loadSalubriousWorkbench} from '../scripts/salubrious-message-privacy.mjs';
import {patreonChangesTreatmentMode} from '../scripts/patreon-treatment-compat.mjs';
import {battleCryInitiativeProvider} from '../scripts/patreon-initiative-compat.mjs';

const cores=['14.369','15.1','25.999',undefined];
function gameFor(version){
 return {version,...version?{release:{generation:Number(version.split('.')[0])}}:{},system:{id:'pf2e',version:'8.6.0'},modules:new Map([
  ['xdy-pf2e-workbench',{active:true,version:'installed'}],['patreon-v3',{active:true,version:'installed'}],
 ]),PF2eWorkbench:{refocus(){}},pf2e:{Check:{}}};
}
function treatmentFixture(version){
 const game=gameFor(version),settings={blindRoll:true,onlySkillBlindRoll:'',skipSkillBlindRoll:''};
 game.settings={get:(_module,key)=>settings[key]};
 return {game,settings,changes:(mode='public')=>patreonChangesTreatmentMode({game,user:{isGM:false},token:{},domains:['occultism','skill-check'],mode})};
}
function initiativeFixture(version){
 const game=gameFor(version),gm={id:'gm',active:true,isGM:true,viewedScene:'scene'},owner={id:'owner'},battleCry={sourceId:'Compendium.pf2e.feats-srd.Item.ePObIpaJDgDb9CQj'},other={sourceId:'other'};
 const actor={id:'actor',type:'character',skills:{intimidation:{rank:3}},items:[battleCry,other],testUserPermission:(user,level)=>user===owner&&level==='OWNER'};
 const scene={id:'scene',tokens:new Map()},token={id:'token',parent:scene,actor};token.object={document:token};scene.tokens.set(token.id,token);
 const message={id:'message',actor,author:owner,isAuthor:true,isCheckRoll:true,rolls:[{}],speaker:{actor:actor.id,scene:scene.id,token:token.id},flags:{pf2e:{context:{type:'initiative'}}}};
 game.user=owner;game.users=new Map([[gm.id,gm],[owner.id,owner]]);game.users.activeGM=gm;game.scenes=new Map([[scene.id,scene]]);game.messages=new Map([[message.id,message]]);
 const original=function processMessage(message){return message.actor.items.filter(()=>true)};
 const chat={id:1,hook:'createChatMessage',once:false,fn:original},custom={id:2,hook:'patreon-v3.processMessage',once:false,fn:original},Hooks={events:{createChatMessage:[chat],'patreon-v3.processMessage':[custom]}};
 return {game,actor,message,owner,battleCry,other,chat,custom,Hooks,original,provider:()=>battleCryInitiativeProvider(game)};
}

for(const core of cores){
 test(`native Refocus interface is admitted on core ${core??'without version metadata'}`,async()=>{
  const game=gameFor(core);assert.equal((await loadSalubriousWorkbench({game})).ready,true);
  delete game.PF2eWorkbench.refocus;assert.equal((await loadSalubriousWorkbench({game})).ready,false);
 });
 test(`Patreon treatment preserves the authorized audience on core ${core??'without version metadata'}`,async()=>{
  const f=treatmentFixture(core);
  assert.equal(f.changes(),true);assert.equal(f.changes('blind'),false);
  f.settings.skipSkillBlindRoll='Occultism';assert.equal(f.changes(),false);
  f.settings.onlySkillBlindRoll='skill-check';assert.equal(f.changes(),true);
 });
 test(`Patreon keeps its initiative callbacks on core ${core??'without version metadata'}`,async()=>{
  const f=initiativeFixture(core);assert.equal(f.provider(),'patreon');
  for(const entry of [f.chat,f.custom]){assert.equal(entry.fn,f.original);assert.deepEqual(entry.fn(f.message),[f.battleCry,f.other]);}
 });
}

test('native treatment stays available without Patreon or readable wrapper internals',()=>{
 const f=treatmentFixture('25.999');f.game.modules.delete('patreon-v3');
 Object.defineProperty(f.game.pf2e.Check,'roll',{get(){throw Error('private wrapper accessed')}});
 assert.equal(f.changes(),false);
});
test('disabling the upstream initiative group permits TPA on the next client load',async()=>{
 const f=initiativeFixture('future');const group={uuid:'tVpMQKZYqFRcCBBa',isActive:false};
 f.game.settings={get:(module,key)=>module==='patreon-v3'&&key==='rulesV3'?{[group.uuid]:group}:'auto'};
 assert.equal(f.provider(),'tpa');group.isActive=true;
 assert.equal(f.provider(),'tpa');assert.equal(f.chat.fn,f.original);
});
test('tables can delegate initiative even without Patreon',async()=>{
 const f=initiativeFixture('future');f.game.modules.clear();f.game.settings={get:()=>'table'};
 assert.equal(f.provider(),'table');assert.equal(f.chat.fn,f.original);
});

test('a second active Patreon initiative handler still owns its prompt',async()=>{
 const f=initiativeFixture('future');
 f.game.settings={get:(module,key)=>module==='patreon-v3'&&key==='rulesV3'?{
  tVpMQKZYqFRcCBBa:{uuid:'tVpMQKZYqFRcCBBa',isActive:false},
  custom:{isActive:true,handlerRules:[{triggerType:'initiative',value:'rollInitiative'}]}
 }:'auto'};
 assert.equal(f.provider(),'patreon');assert.equal(f.chat.fn,f.original);
});
