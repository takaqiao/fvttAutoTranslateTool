import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {Predicate} from './knowledge-pf2e-861-fixture.mjs';
import {createPremonitionOfAvoidance} from '../scripts/premonition-of-avoidance.mjs';
import {choiceDialogRoot} from './bob2-check-dialog-fixture.mjs';

const input=process.env.BOB2_CURRENT_PF2E_SOURCE??process.env.PF2E_NATIVE_861_BUNDLE;
const source=input?readFileSync(input,'utf8'):null;
const OPTION='premonition-of-avoidance',SOURCE='Compendium.pf2e.feats-srd.Item.KYl1rWFOHe0e6VqJ';
function region(start,end){
 const from=source.indexOf(start),to=source.indexOf(end,from);
 assert.ok(from>=0&&to>from,'native source region: '+start);
 return source.slice(from,to);
}
function nativeFixture({choice='use',higherBonus=0,hazard=true}={}){
 const foundry={utils:{deepClone:structuredClone,mergeObject:Object.assign}},CONFIG={PF2E:{damageTypes:{}},ChatMessage:{modes:{public:0}}};
 const objectHasKey=(object,key)=>Object.hasOwn(object,key),game={world:{id:'bob-2'},system:{id:'pf2e'},user:{settings:{showCheckDialogs:false}},actors:new Map(),pf2e:{settings:{metagame:{secretChecks:false}}},settings:{get:()=> 'public'}};
 const classes=region('var jc =','function createAttributeModifier')+region('var HIGHER_BONUS =','}, Mc = class DamageDicePF2e')+'};';
 const {Modifier,StatisticModifier,CheckModifier}=new Function('foundry','Wn','_loc','sluggify','setHasElement','objectHasKey','CONFIG','j','o','v','ui',classes+'return {Modifier:Y,StatisticModifier,CheckModifier};')(
  foundry,Predicate,value=>value,value=>value,(set,value)=>set.has(value),objectHasKey,CONFIG,values=>[...new Set(values)],value=>value!=null,value=>!!value&&typeof value==='object',{notifications:{error:message=>assert.fail(message)}});
 // Execute the actual Check.roll entry through predicate recalculation and its
 // modifiers dialog. Dice, chat creation and rendering belong to runtime QA.
 const prefix=region('static async roll(e, t = {}, n = null, r) {','\n\t\tlet s = [], c =');
 const coreRoot=process.env.FOUNDRY_14369_APP_ROOT??'C:/Users/Taka/Desktop/fvtt/work/bob2-tpa-implementation-20261101/runtime/core';
 const core=readFileSync(join(coreRoot,'client/appv1/api/application-v1.mjs'),'utf8');
 const hookMethod=core.slice(core.indexOf('  _callHooks(hookName,'),core.indexOf('\n  /* ---',core.indexOf('  _callHooks(hookName,')));
 const listeners=new Map(),dialogs=[];
 const Hooks={on(name,fn){listeners.set(name,fn);return name;},off(name){listeners.delete(name);},callAll(name,...args){listeners.get(name)?.(...args);}};
 class Application{
  static _getInheritanceChain(){return [this,Application];}
  render(){
   if(this.root)return;this.root=choiceDialogRoot();
   const events={},inputs=this.check.modifiers.map((_modifier,index)=>({dataset:{modifierIndex:index},addEventListener(){}}));
   this.root.addEventListener=(name,fn)=>{events[name]=fn;};
   this.root.querySelectorAll=selector=>selector==='.modifier-container input[type=checkbox]'?inputs:[];
   this.activateListeners([this.root]);this._callHooks('render',[this.root],{});
   dialogs.push({app:this,inputs});
   if(choice==='use'||choice==='close')this.root.input?.change(true);
   if(choice==='close')this.close();else events.submit({preventDefault(){}});
  }
  close(){}
 }
 Application.prototype._callHooks=new Function('Hooks',`return ({${hookMethod}})._callHooks`)(Hooks);
 foundry.appv1={api:{Application}};
 const CheckModifiersDialog=new Function('foundry',region('var CheckModifiersDialog =','}, wa = class CheckRoll')+'};return CheckModifiersDialog;')(foundry);
 const roll=new Function('game','foundry','CONFIG','objectHasKey','CheckModifiersDialog',`return ({${prefix.replace('static async roll','async roll')}return e.totalModifier;}}).roll;`)(game,foundry,CONFIG,objectHasKey,CheckModifiersDialog);
 const item={id:'feat',uuid:'Actor.hero.Item.feat',type:'feat',sourceId:SOURCE,system:{rules:[{key:'RollOption',domain:'saving-throw',option:OPTION,toggleable:true,value:true}]}};
 const actor={id:'hero',uuid:'Actor.hero',type:'character',items:new Map([['feat',item]]),testUserPermission:()=>true,toggleRollOption:async(domain,option,id,value)=>{assert.equal(domain,'saving-throw');assert.equal(option,OPTION);assert.equal(id,'feat');item.system.rules[0].value=value}};game.actors.set(actor.id,actor);
 const modifier=new Modifier({slug:OPTION,label:'Premonition of Avoidance',modifier:2,type:'circumstance',predicate:['origin:type:hazard',OPTION]});
 const modifiers=[new Modifier({slug:'base',label:'Reflex',modifier:10,type:'untyped'}),modifier];
 if(higherBonus)modifiers.push(new Modifier({slug:'higher',label:'Other circumstance',modifier:higherBonus,type:'circumstance'}));
 const options=new Set(['saving-throw',OPTION,hazard?'origin:type:hazard':'origin:type:npc']);
 const statistic=new StatisticModifier('reflex',modifiers,options),check=new CheckModifier('reflex',statistic,[],options);
 const context={actor,type:'saving-throw',options,domains:['all','saving-throw','reflex'],skipDialog:true};
 const provider=createPremonitionOfAvoidance({game,Hooks});
 return {provider,item,actor,context,check,roll,dialogs};
}

test('Foundry renderCheckModifiersDialog reaches the native PF2e form before submit and reserves the reaction checkbox',{skip:!source},async()=>{
 const f=nativeFixture();
 assert.equal(await f.provider.interceptCheck(f.roll,f.check,f.context),12);
 assert.equal(f.dialogs.length,1);assert.equal(f.dialogs[0].app.constructor.name,'CheckModifiersDialog');
 assert.equal(f.dialogs[0].app.isResolved,true);
 const index=f.check.modifiers.findIndex(modifier=>modifier.slug===OPTION);
 assert.equal(f.dialogs[0].inputs[index].disabled,true);assert.equal(f.dialogs[0].inputs[0].disabled,undefined);
});

for(const [choice,want]of [['use',12],['decline',10],['close',null]])test('native prepared hazard modifier is recalculated after '+choice,{skip:!source},async()=>{
 const f=nativeFixture({choice});assert.equal(f.check.totalModifier,12);
 assert.equal(await f.provider.interceptCheck(f.roll,f.check,f.context),want);
 assert.equal(f.check.modifiers.find(modifier=>modifier.slug===OPTION).enabled,choice==='use');
 assert.equal(f.item.system.rules[0].value,choice!=='use');
});

test('native circumstance stacking keeps a higher +3 bonus instead of adding +2',{skip:!source},async()=>{
 const f=nativeFixture({higherBonus:3});
 assert.equal(await f.provider.interceptCheck(f.roll,f.check,f.context),13);
 assert.equal(f.check.modifiers.find(modifier=>modifier.slug===OPTION).enabled,false);
 assert.equal(f.item.system.rules[0].value,false);
});

test('native predicate does not grant the armed bonus to a non-hazard save',{skip:!source},async()=>{
 const f=nativeFixture({hazard:false});
 assert.equal(await f.provider.interceptCheck(f.roll,f.check,f.context),10);
 assert.equal(f.item.system.rules[0].value,true);
});

test('a second native check with already prepared options loses the consumed bonus',{skip:!source},async()=>{
 const f=nativeFixture(),secondContext={...f.context,options:new Set(f.context.options)};
 assert.equal(await f.provider.interceptCheck(f.roll,f.check,f.context),12);
 assert.equal(await f.provider.interceptCheck(f.roll,f.check,secondContext),10);
});

test('cancelling the native modifiers dialog after checking the bonus keeps the reaction armed',{skip:!source},async()=>{
 const f=nativeFixture({choice:'close'});f.context.skipDialog=false;
 assert.equal(await f.provider.interceptCheck(f.roll,f.check,f.context),null);
 assert.equal(f.item.system.rules[0].value,true);
});
