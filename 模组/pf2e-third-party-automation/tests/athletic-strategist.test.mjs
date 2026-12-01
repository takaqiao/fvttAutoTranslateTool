import test from 'node:test';
import assert from 'node:assert/strict';
import {Predicate} from './knowledge-pf2e-861-fixture.mjs';
import {ATHLETIC_STRATEGIST,DEVISE_EFFECT,canRepositionWithWeapon,registerAthleticStrategist,registerRepositionButton,repositionWithWeapon} from '../scripts/athletic-strategist.mjs';
import {MODULE_ID} from '../scripts/rules.mjs';

const attack='devise-a-stratagem:attack',mark='target:mark:devise-a-stratagem',feat='feat:athletic-strategist';
const actions={or:['action:disarm','action:grapple','action:shove','action:trip']};
const intRule={key:'FlatModifier',ability:'int',type:'ability',selector:['athletics'],predicate:['class:investigator',mark,actions]};
const rollRule={key:'SubstituteRoll',slug:'devise-a-strategem',required:true,removeAfterRoll:'if-enabled',value:'@item.badge.value',selector:'athletics',predicate:[attack,feat,{or:['devise-a-stratagem',mark]},actions]};

function prepare(type,item,sources){
 const wrappers=new Map(),libWrapper={register:(_id,path,fn)=>wrappers.set(path,fn)};
 class Document{prepareRuleElements(){}}
 registerAthleticStrategist({classes:{feat:Document,effect:Document},libWrapper,Predicate});
 const native=()=>structuredClone(sources).map(rule=>({...rule,predicate:new Predicate(rule.predicate??[])}));
 return wrappers.get(`CONFIG.PF2E.Item.documentClasses.${type}.prototype.prepareRuleElements`).call(item,native);
}

test('Reposition uses the marked attack stratagem; weapon restrictions apply only to Intelligence',()=>{
 const [ability]=prepare('feat',{sourceId:ATHLETIC_STRATEGIST},[intRule]);
 for(const effect of [{sourceId:DEVISE_EFFECT},{flags:{[MODULE_ID]:{nativeEffectKey:'knowledge:devise'}}}]){
  const [substitute]=prepare('effect',effect,[rollRule,{key:'TokenMark',slug:'devise-a-stratagem',uuid:'Scene.s.Token.target'}]);
  assert.equal(substitute.required,true);assert.equal(substitute.removeAfterRoll,'if-enabled');assert.equal(substitute.value,'@item.badge.value');
  const base=['class:investigator',feat,'action:reposition'];
  for(const [context,useDie,useInt] of [
   [[attack,mark],true,true],
   [[attack,mark,'item:melee','item:trait:agile'],true,true],
   [[attack,mark,'item:thrown','item:trait:finesse'],true,true],
   [[attack,mark,'item:ranged'],true,true],
   [[attack,mark,'item:melee'],true,false],
   [[attack,mark,'item:thrown'],true,false],
   [[attack,'devise-a-stratagem'],false,false],
   [['devise-a-stratagem:skill',mark],false,false],
   [[mark],false,false],
  ]){
   assert.equal(substitute.predicate.test([...base,...context]),useDie,context.join(' '));
   assert.equal(ability.predicate.test([...base,...context]),useInt,context.join(' '));
  }
  const unrelatedTrip=[attack,feat,'devise-a-stratagem','action:trip'];
  assert.equal(substitute.predicate.test(unrelatedTrip),false);
  assert.equal(substitute.predicate.test([...unrelatedTrip,mark]),true);
  assert.equal(substitute.predicate.test([attack,mark,'action:reposition']),false);
 }
 assert.deepEqual(actions.or,['action:disarm','action:grapple','action:shove','action:trip']);
});
test('other items and upstream predicates with their own maneuver conditions are preserved',()=>{
 const options=[attack,feat,'class:investigator',mark,'action:reposition'];
 for(const [type,rule] of [['feat',intRule],['effect',rollRule]]){
  assert.equal(prepare(type,{sourceId:'Compendium.other'},[rule])[0].predicate.test(options),false);
 }
 const own={...intRule,predicate:['class:investigator',mark,{or:[...actions.or,{and:['action:reposition','upstream:allow']}]}]};
 assert.equal(prepare('feat',{sourceId:ATHLETIC_STRATEGIST},[own])[0].predicate.test(options),false);
 assert.equal(prepare('feat',{sourceId:ATHLETIC_STRATEGIST},[own])[0].predicate.test([...options,'upstream:allow']),true);
});
test('weapon-assisted Reposition sends only the selected held weapon and MAP through the native action',async()=>{
 const options=['item:type:weapon','item:melee','item:trait:shove'];
 const weapon={id:'maul',name:'Maul',isHeld:true,getRollOptions:prefix=>{assert.equal(prefix,'item');return options;}};
 const actor={itemTypes:{weapon:[weapon]},rollOptions:{all:{[feat]:true,[attack]:true}},testUserPermission:()=>true};
 const rolls=[],game={user:{},pf2e:{actions:new Map([['reposition',{use:input=>rolls.push(input)}]])}};
 assert.equal(canRepositionWithWeapon(actor),true);
 const Dialog={prompt:async()=>({id:weapon.id,map:-5})};
 await repositionWithWeapon({game,actor,Dialog});
 assert.deepEqual(rolls,[{actors:[actor],rollOptions:options,multipleAttackPenalty:-5}]);
 Dialog.prompt=async()=>null;await repositionWithWeapon({game,actor,Dialog});assert.equal(rolls.length,1);
 Dialog.prompt=async()=>{weapon.isHeld=false;return {id:weapon.id,map:0};};
 await assert.rejects(repositionWithWeapon({game,actor,Dialog}),/已改变/);assert.equal(rolls.length,1);
 assert.equal(canRepositionWithWeapon(actor),false);
});

test('the attack numbers for weapon-assisted Reposition follow the picked weapon’s own Strike penalties',async t=>{
 const previous=globalThis.Option;t.after(()=>{globalThis.Option=previous;});
 globalThis.Option=class{constructor(text,value){this.text=text;this.value=value;}};
 const weapon=(id,name)=>({id,name,isHeld:true,getRollOptions:()=>[]});
 const maul=weapon('maul','Maul'),dagger=weapon('dagger','Dagger'),unlisted=weapon('net','Net');
 const strike=(item,penalties)=>({item,variants:penalties.map(penalty=>({penalty}))});
 const actor={itemTypes:{weapon:[maul,dagger,unlisted]},system:{actions:[strike(maul,[0,-5,-10]),strike(dagger,[0,-4,-8])]},rollOptions:{all:{[feat]:true,[attack]:true}},testUserPermission:()=>true};
 const select={options:[],value:'',add(option){this.options.push(option);this.value||=option.value;},addEventListener(type,fn){assert.equal(type,'change');this.change=fn;}};
 const map={children:[],replaceChildren(...children){this.children=children;}};
 let config;const Dialog={prompt:async options=>{config=options;options.render(null,{element:{querySelector:selector=>selector.includes('weapon')?select:map}});return null;}};
 await repositionWithWeapon({game:{user:{},pf2e:{actions:new Map()}},actor,Dialog});
 assert.match(config.content,/本回合第几次攻击/);assert.doesNotMatch(config.content,/多重攻击减值|−/);
 const shown=()=>map.children.map(option=>[option.text,option.value]);
 assert.deepEqual(shown(),[['第 1 次（无减值）','0'],['第 2 次（MAP -5）','-5'],['第 3 次及以后（MAP -10）','-10']]);
 select.value='dagger';select.change();
 assert.deepEqual(shown(),[['第 1 次（无减值）','0'],['第 2 次（MAP -4）','-4'],['第 3 次及以后（MAP -8）','-8']]);
 select.value='net';select.change();
 assert.deepEqual(shown().map(([,value])=>value),['0','-5','-10'],'a weapon without a Strike takes PF2e’s penalties for a check without a weapon');
});

function sheetControls(){
 const tab={children:[],prepend(element){this.children.unshift(element);element.remove=()=>this.children.splice(this.children.indexOf(element),1);}};
 tab.ownerDocument={createElement(){return {children:[],append(element){this.children.push(element);},addEventListener(_event,fn){this.click=fn;}};}};
 return {tab,querySelector:selector=>selector==='section[data-tab="proficiencies"]'?tab:null};
}
test('the proficiencies tab offers weapon-assisted Reposition only to an owner with a held weapon and an attack stratagem',async()=>{
 const weapon={id:'maul',name:'Maul',isHeld:true,getRollOptions:()=>['item:type:weapon']};
 const actor={type:'character',itemTypes:{weapon:[weapon]},rollOptions:{all:{[feat]:true,[attack]:true}},testUserPermission:()=>true};
 const rolls=[],hooks=new Map(),game={user:{},pf2e:{actions:new Map([['reposition',{use:input=>rolls.push(input)}]])}};
 const globals={foundry:{applications:{api:{DialogV2:{prompt:async()=>({id:weapon.id,map:0})}}}}};
 const cleanup=registerRepositionButton({game,Hooks:{on(name,fn){hooks.set(name,fn);return name;},off(name){hooks.delete(name);}},globals,onError:error=>{throw error;}});
 const app={actor},root=sheetControls(),render=hooks.get('renderCharacterSheetPF2e');render(app,root);render(app,root);
 assert.equal(root.tab.children.length,1);
 const [button]=root.tab.children[0].children;assert.equal(button.textContent,'用武器移位');await button.click();
 assert.deepEqual(rolls,[{actors:[actor],rollOptions:['item:type:weapon'],multipleAttackPenalty:0}]);
 hooks.get('closeCharacterSheetPF2e')(app);assert.equal(root.tab.children.length,0);
 for(const other of [{...actor,testUserPermission:()=>false},{...actor,rollOptions:{all:{[feat]:true}}},{...actor,type:'npc'}]){render({actor:other},root);assert.equal(root.tab.children.length,0);}
 cleanup();assert.equal(hooks.size,0);
});

test('the rule wrapper is registered at init, before world documents are prepared',async()=>{
 const {readFile}=await import('node:fs/promises');
 const source=await readFile(new URL('../scripts/main.mjs',import.meta.url),'utf8');
 const block=name=>{const start=source.indexOf(`Hooks.once('${name}',`);assert.notEqual(start,-1,name);return source.slice(start,source.indexOf('\n});',start));};
 assert.match(block('init'),/registerAthleticStrategist\(\)/);
 assert.doesNotMatch(block('setup'),/registerAthleticStrategist/);
});
