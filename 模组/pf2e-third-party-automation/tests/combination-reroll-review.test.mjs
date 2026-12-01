import test from 'node:test';
import assert from 'node:assert/strict';
import {createActivityResultLifecycle} from '../scripts/activity-result-lifecycle.mjs';
import {prepareVolatileSparkDamage} from '../scripts/volatile-spark-damage.mjs';
import {restrictNativePrivacy} from '../scripts/manual-native-roll.mjs';
import {MODULE_ID as ID} from '../scripts/rules.mjs';

function fixture(){
 const gm={id:'gm',isGM:true},game={user:gm,users:{activeGM:gm},messages:new Map()},events=new Map();
 function doc(data){
  const card={isContentVisible:true,...data,async update(changes){
   for(const [path,value]of Object.entries(changes)){
    let current=this;const keys=path.split('.');
    for(const key of keys.slice(0,-1))current=current[key]??={};
    current[keys.at(-1)]=value;
   }
   events.get('updateChatMessage')?.(this);
  }};
  game.messages.set(card.id,card);return card;
 }
 const activity=doc({id:'activity',author:'caster',flags:{[ID]:{usage:{status:'done'}}}});
 const target='Scene.battle.Token.first',other='Scene.battle.Token.second',source='paidSpell';
 const proof={activityMessageId:activity.id,spellMessageId:source,targetUuid:target};
 const save=doc({id:'original',author:'targetPlayer',speaker:{actor:'first',token:'first'},isCheckRoll:true,rolls:[{_evaluated:true}],
  flags:{[ID]:{spellCombinationSave:proof},pf2e:{origin:{actor:'Actor.caster',uuid:'Actor.caster.Item.spell'},context:{type:'saving-throw',options:[`${ID}:spell-combination-save:${source}`,`${ID}:target-save:owned`],outcome:'failure'}}}});
 const damage=(id,targetUuid,saves)=>doc({id,flags:{[ID]:{spellCombinationDamage:{activityMessageId:activity.id,targetUuid,...saves?{saves}:{}},usageGenerated:true}}});
 const first=damage('one',target,[{messageId:save.id}]),second=damage('two',other,[{messageId:'otherSave'}]);
 const legacy=damage('old',target),oldOther=damage('otherold',other);
 const refreshed=[];
 const lifecycle=createActivityResultLifecycle({game,refresh:message=>refreshed.push(message.id)});
 lifecycle.register({Hooks:{on:(name,fn)=>events.set(name,fn),off:name=>events.delete(name)}});
 const reroll=async (author='targetPlayer',options=save.flags.pf2e.context.options)=>{
  game.messages.delete(save.id);events.get('deleteChatMessage')(save);
  const kept=doc({id:'kept',author,speaker:save.speaker,isCheckRoll:true,rolls:[{_evaluated:true}],flags:{pf2e:{...save.flags.pf2e,context:{...save.flags.pf2e.context,options,isReroll:true,outcome:'success'}}}});
  await events.get('createChatMessage')(kept);return kept;
 };
 return {game,doc,activity,first,second,legacy,oldOther,reroll,events,damage,refreshed,lifecycle,target};
}

test('a target player rerolls their save and only supersedes that target, including old damage cards',async()=>{
 const f=fixture(),kept=await f.reroll();
 for(const card of [f.first,f.legacy])assert.equal(card.flags[ID].activityResult.keptCheckId,kept.id);
 for(const card of [f.second,f.oldOther])assert.equal(card.flags[ID].activityResult,undefined);
 assert.equal(kept.flags[ID].spellCombinationSave.targetUuid,f.target);
 assert.deepEqual(f.activity.flags[ID].activityResultChecks,{original:'kept'});
 assert.match(f.activity.flags[ID].usage.result,/重新结算法术部分/);
 assert.deepEqual(kept.flags.pf2e.context.outcome,'success');
});

test('caster cannot replace a different player’s save and copied source options cannot replace the owner nonce',async()=>{
 for(const [owner,options]of [['caster',undefined],['targetPlayer',[`${ID}:spell-combination-save:paidSpell`]]]){
  const f=fixture();await f.reroll(owner,options);assert.equal(f.first.flags[ID].activityResult,undefined);
 }
});

test('damage published after the kept save closes cannot be applied and new weapon-only damage remains usable',async()=>{
 const f=fixture();await f.reroll();const late=f.damage('late',f.target,[{messageId:'original'}]);
 const created=f.events.get('createChatMessage')(late);
 assert.throws(()=>f.lifecycle.beforeDamage(null,{rollOptions:[`${ID}:source:late:0`]}),/已失效/);
 await created;assert.equal(late.flags[ID].activityResult.status,'superseded');
 const fresh=f.damage('fresh',f.target,[]);await f.events.get('createChatMessage')(fresh);
 assert.doesNotThrow(()=>f.lifecycle.beforeDamage(null,{rollOptions:[`${ID}:source:fresh:0`]}));
});

function reviewRoot(){
 function node(tag){
  return {tag,children:[],dataset:{},append(...children){this.children.push(...children)},addEventListener(event,fn){this[event]=fn}};
 }
 return {...node('div'),ownerDocument:{createElement:node},querySelector:()=>null};
}
function buttons(root){
 return root.children.flatMap(child=>child.tag==='button'?[[child.dataset.messageId,child.textContent]]:buttons(child));
}
test('GM review follows live native receipt, undo and content visibility, and opens the original document',async()=>{
 const f=fixture(),kept=await f.reroll();f.activity.logged=true;f.first.logged=true;
 const receipt=f.doc({id:'receipt',flags:{pf2e:{appliedDamage:{isReverted:false},context:{type:'damage-taken',options:[`${ID}:source:one:0`]}}}});
 await f.events.get('createChatMessage')(receipt);
 const render=()=>{const root=reviewRoot();f.events.get('renderChatMessageHTML')(f.activity,root);return root;};
 let root=render();assert.deepEqual(buttons(root),[['kept','保留的豁免'],['one','旧伤害已应用，请先撤销'],['receipt','应用回执 · 待撤销'],['old','旧伤害已弃用']]);
 const config=globalThis.CONFIG;
 try{
  let opened;globalThis.CONFIG={ChatMessage:{popoutClass:class{constructor({message}){opened=message}render(){}}}};
  root.children[0].children[0].children[1].children[0].click();assert.equal(opened,kept);
 }finally{globalThis.CONFIG=config;}
 await receipt.update({'flags.pf2e.appliedDamage.isReverted':true});
 assert.ok(f.refreshed.includes(f.activity.id));assert.deepEqual(buttons(render()).slice(1,3),[['one','旧伤害已弃用'],['receipt','应用回执 · 已撤销']]);
 receipt.isContentVisible=false;assert.ok(!buttons(render()).some(([id])=>id==='receipt'));
 f.game.user={id:'player'};assert.deepEqual(buttons(render()),[]);
});

test('new Volatile Spark cards persist only firearm-exclusive native redirects through JSON and keep mixed component totals',()=>{
 const redirects=[{from:'piercing',to:'bludgeoning'}];
 const part=(kind,instances,bypass)=>({item:{type:kind},roll:{instances,options:{bypass}}});
 const gun=part('weapon',[{type:'piercing',total:7},{type:'fire',total:3}],{immunity:{redirect:redirects},resistance:{redirect:redirects}});
 const spell=part('spell',[{type:'fire',total:11}]),merged={options:{bypass:{resistance:{ignore:[{type:'piercing',max:2}]}}}};
 const proof=prepareVolatileSparkDamage(merged,[gun,spell]);
 assert.deepEqual(proof.mixedParts,[{type:'fire',weapon:3,spell:11}]);
 const saved=JSON.parse(JSON.stringify(merged)).options.bypass;assert.deepEqual(saved.immunity.redirect,redirects);assert.deepEqual(saved.resistance.redirect,redirects);assert.deepEqual(saved.resistance.ignore,[{type:'piercing',max:2}]);
 prepareVolatileSparkDamage(merged,[gun,spell]);assert.equal(merged.options.bypass.immunity.redirect.length,1);
 const other={options:{}},same=part('spell',[{type:'piercing',total:9}]);
 assert.deepEqual(prepareVolatileSparkDamage(other,[gun,same]).mixedParts,[{type:'piercing',weapon:7,spell:9}]);assert.equal(other.options.bypass,undefined);
});

test('missing recipients on either side of a blind roll cannot widen its audience',()=>{
 assert.throws(()=>restrictNativePrivacy({blind:true,whisper:[]},undefined,'owner'),/受众/);
 assert.throws(()=>restrictNativePrivacy({blind:true,whisper:[]},{blind:false,whisper:['gm']},'owner'),/受众/);
});
