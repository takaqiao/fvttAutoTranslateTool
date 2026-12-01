import test from 'node:test';
import assert from 'node:assert/strict';
import {createSpellCombinationSetup,showSpellCombinationSetup,spellSwipeCapacity,validateSpellCombinationSetup} from '../scripts/spell-combination-choices.mjs';
import {criticalSpellPersistentFormula,SPELL_COMBINATION_SOURCES} from '../scripts/spell-combination.mjs';

const form={
 kind:'swipe',weapons:[{value:'sword:',label:'剑'}],fists:[],spells:[
  {value:'slot1',label:'法术 A',capacity:'single'},{value:'slot2',label:'法术 B',capacity:'multiple'},
  {value:'slot3',label:'法术 C',capacity:'uncertain'},
 ],targets:[{value:'token-a',label:'目标 1'},{value:'token-b',label:'目标 2'}],
};
const answer={weapon:'sword:',spell:'slot1',map:'0',recipient:'token-b',saves:[]};

test('Spell Swipe recognizes literal native counts and leaves conditional text to adjudication',()=>{
 for(const [target,expected] of [['1 creature','single'],['一名自愿生物','single'],['1 or 2 creatures','multiple'],['所有生物','multiple'],['1 creature per level','uncertain'],['a creature, plus an ally in the area','uncertain'],['','uncertain']]){
  assert.equal(spellSwipeCapacity({system:{target:{value:target}}}),expected,target);
 }
 assert.equal(spellSwipeCapacity({system:{area:{type:'burst'}}}),'multiple');
});

test('Spell Swipe accepts only the recipient allocation for the chosen variant',()=>{
 assert.equal(validateSpellCombinationSetup(form,answer),answer);
 for(const value of [{recipient:'both'},{recipient:'another-token'},{map:'3'},{spell:'missing'},{spell:'slot2'}]){
  assert.throws(()=>validateSpellCombinationSetup(form,{...answer,...value}),/无效/);
 }
 assert.equal(validateSpellCombinationSetup(form,{...answer,spell:'slot2',recipient:'both'}).recipient,'both');
 assert.equal(validateSpellCombinationSetup(form,{...answer,spell:'slot3',recipient:'both'}).recipient,'both');
 assert.equal(validateSpellCombinationSetup(form,null),null);
});

test('Telekinetic Maneuver is chosen before the Strike and only for its own spell',async t=>{
 const strike={...form,kind:'strike',spells:[form.spells[0],{...form.spells[1],telekineticManeuver:true}]};
 const selected={...answer,spell:'slot2',maneuver:'reposition'};
 assert.equal(validateSpellCombinationSetup(strike,selected),selected);
 for(const maneuver of [null,'attack'])assert.throws(()=>validateSpellCombinationSetup(strike,{...selected,maneuver}),/无效/);
 assert.equal(validateSpellCombinationSetup(strike,answer),answer);
 const previous=globalThis.foundry;t.after(()=>{globalThis.foundry=previous});
 let waits=0;
 globalThis.foundry={applications:{api:{DialogV2:{wait:async config=>{
  waits++;
  assert.match(config.content,/<select name="maneuver">/);
  for(const name of ['卸武','推撞','移位','摔绊'])assert.ok(config.content.includes(name));
  const row={hidden:true},spell={value:'slot1',addEventListener(type,fn){assert.equal(type,'change');this.change=fn}};
  config.render(null,{element:{querySelector:key=>key.includes('maneuver')?row:spell}});
  assert.equal(row.hidden,true);
  spell.value='slot2';spell.change();assert.equal(row.hidden,false);
  spell.value='slot1';spell.change();assert.equal(row.hidden,true);
  return selected;
 }}}}};
 assert.equal(await showSpellCombinationSetup(strike),selected);assert.equal(waits,1);
});

test('Booming Blast can strike one target and save a different subset including nobody',()=>{
 const booming={...form,kind:'booming',spells:[]};
 for(const saves of [[],['token-a'],['token-a','token-b']])assert.deepEqual(validateSpellCombinationSetup(booming,{...answer,saves}).saves,saves);
 for(const saves of [['token-c'],['token-a','token-a']])assert.throws(()=>validateSpellCombinationSetup(booming,{...answer,saves}),/无效/);
});

test('the original owner sees one setup form and changing the spell changes both target assignments',async()=>{
 const previous=globalThis.foundry;
 let waits=0,change,recipient='token-b';
 const selected={value:'slot2',addEventListener(type,fn){assert.equal(type,'change');change=fn}};
 const row={innerHTML:'',querySelector:()=>({type:row.innerHTML.includes('type="hidden"')?'hidden':'select-one',value:recipient})};
 globalThis.foundry={applications:{api:{DialogV2:{wait:async config=>{
  waits++;assert.match(config.content,/选择即确认目标在第一射程增量内/);assert.match(config.content,/<select name="map">/);
  assert.match(config.content,/type="hidden" name="weapon" value="gun:"/);assert.match(config.content,/<select name="spell">/);
  assert.match(config.content,/目标 1 承受武器与法术，目标 2 只承受武器/);assert.doesNotMatch(config.content,/<img /);
  config.render(null,{element:{querySelector:selector=>selector.includes('spell')?selected:row}});
  selected.value='slot3';change();assert.match(row.innerHTML,/value="token-b" selected/);assert.match(row.innerHTML,/GM/);
  selected.value='slot2';change();assert.match(row.innerHTML,/type="hidden" name="recipient" value="both"/);assert.doesNotMatch(row.innerHTML,/<select/);
  recipient='both';selected.value='slot1';change();assert.match(row.innerHTML,/<select name="recipient">/);assert.match(row.innerHTML,/value="token-b" selected/);assert.doesNotMatch(row.innerHTML,/value="both"/);
  return answer;
 }}}}};
 try{
  const data={...form,weapons:[{value:'gun:',label:'<img src=x>（选择即确认目标在第一射程增量内）'}]};
  assert.equal(await showSpellCombinationSetup(data),answer);assert.equal(waits,1);
 }finally{globalThis.foundry=previous}
});

test('single spell, fist and recipient rows retain their form values, while genuine decisions remain editable',async t=>{
 const previous=globalThis.foundry;t.after(()=>{globalThis.foundry=previous});
 let content;
 globalThis.foundry={applications:{api:{DialogV2:{wait:async config=>{content=config.content;config.render(null,{});return false}}}}};
 await showSpellCombinationSetup({...form,spells:[form.spells[1]]});
 assert.match(content,/type="hidden" name="spell" value="slot2"/);assert.match(content,/type="hidden" name="recipient" value="both"/);
 await showSpellCombinationSetup({...form,kind:'combination',spells:[],fists:[{value:'fist:',label:'拳头'}]});
 assert.match(content,/type="hidden" name="fist" value="fist:"/);assert.match(content,/<select name="order">/);assert.match(content,/<select name="map">/);
 await showSpellCombinationSetup({...form,kind:'booming',spells:[],targets:[form.targets[0]]});
 assert.match(content,/type="hidden" name="recipient" value="token-a"/);assert.match(content,/type="checkbox" name="save" value="token-a"/);
});

test('the attack numbers show the picked weapon’s own numbers and follow a change of weapon',async t=>{
 const previous=globalThis.foundry;t.after(()=>{globalThis.foundry=previous});
 const maps=(total,step)=>[0,1,2].map(map=>({value:String(map),label:`${map}:${total-step*map}`}));
 const weapons=[{value:'sword:',label:'剑',maps:maps(20,5)},{value:'dagger:',label:'匕首',maps:maps(21,4)}];
 const weapon={value:'sword:',addEventListener(type,fn){assert.equal(type,'change');this.change=fn}},labels=[{},{},{}];
 let content;
 globalThis.foundry={applications:{api:{DialogV2:{wait:async config=>{content=config.content;config.render(null,{element:{querySelector:selector=>selector==='select[name="weapon"]'?weapon:null,querySelectorAll:()=>labels}});return false}}}}};
 await showSpellCombinationSetup({...form,kind:'strike',spells:[form.spells[0]],weapons});
 assert.match(content,/本回合第几次攻击<select name="map"><option value="0">0:20<\/option><option value="1">1:15<\/option><option value="2">2:10<\/option>/);
 weapon.value='dagger:';weapon.change();assert.deepEqual(labels.map(l=>l.textContent),['0:21','1:17','2:13']);
 await showSpellCombinationSetup({...form,kind:'combination',spells:[],fists:[{value:'fist:',label:'拳头'}],weapons:weapons.map(({maps,...rest})=>rest)});
 assert.match(content,/第 2 次（MAP -5，灵巧 -4）/);
});

test('only the active GM can send the combination setup to the original owner',async()=>{
 const gm={id:'gm',isGM:true,active:true},owner={id:'caster',active:true};
 const users=Object.assign(new Map([[gm.id,gm],[owner.id,owner]]),{activeGM:gm});
 const actor={uuid:'Actor.pc',type:'character',testUserPermission:user=>user.id===owner.id};
 const messages=new Map([['cast',{author:owner}]]),game={user:owner,users,messages};
 let shown=0,handler;
 const setup=createSpellCombinationSetup({game,fromUuid:async()=>actor,show:async received=>{assert.deepEqual(received,form);shown++;return answer}});
 setup.register({register:(_name,fn)=>{handler=fn}});
 const payload={actorUuid:actor.uuid,messageId:'cast',form};
 await assert.rejects(handler.call({socketdata:{userId:owner.id}},payload),/主 GM/);
 await assert.rejects(handler.call({socketdata:{userId:gm.id}},{...payload,messageId:'different'}),/原操作者/);
 assert.equal(await handler.call({socketdata:{userId:gm.id}},payload),answer);assert.equal(shown,1);
});

test('Needle Darts uses the heightened rank when native damage has no persistent bleed',()=>{
 const spell={sourceId:SPELL_COMBINATION_SOURCES.needleDarts,rank:5};
 assert.equal(criticalSpellPersistentFormula(spell,{instances:[{type:'piercing',materials:new Set(['silver'])}]}),'5[persistent,bleed]');
 assert.equal(criticalSpellPersistentFormula(spell,{instances:[{type:'bleed',persistent:true}]}),null);
});

test('the native critical damage link uses the chosen spell variant’s roll data',()=>{
 const previous=globalThis.CONFIG,rank=7;
 const spell={sourceId:SPELL_COMBINATION_SOURCES.needleDarts,rank,
  system:{description:{value:'<p>目标承受双倍伤害以及@Damage[(@item.level)[bleed]]伤害。</p>'}},
  getRollData({castRank}){assert.equal(castRank,rank);return {item:{level:castRank}}}};
 class DamageRoll{
  static replaceFormulaData(formula,data){
   assert.equal(formula,'(@item.level)[bleed]');return `${data.item.level}[bleed]`;
  }
 }
 globalThis.CONFIG={Dice:{rolls:[DamageRoll]}};
 try{assert.equal(criticalSpellPersistentFormula(spell,{instances:[]}),'7[bleed]')}
 finally{globalThis.CONFIG=previous}
});
