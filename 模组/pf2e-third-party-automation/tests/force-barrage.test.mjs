import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createForceBarrageBridge,skipDamageDialogEvent} from '../scripts/force-barrage.mjs';
import {FORCE_BARRAGE_SOURCE} from '../scripts/force-barrage-rules.mjs';
import {MODULE_ID as ID} from '../scripts/rules.mjs';

const CAST='origin:action:slug:cast-a-spell',SPLIT=`flags.${ID}.forceBarrageSplit`;
function setPath(doc,changes){
 for(const [path,value] of Object.entries(changes)){const keys=path.split('.'),last=keys.pop();keys.reduce((obj,key)=>obj[key]??={},doc)[last]=structuredClone(value);}
}
function place(scene,{id,name,actor}){
 const doc={id,uuid:`Scene.${scene.id}.Token.${id}`,documentName:'Token',parent:scene,name,actor};
 doc.object={document:doc,isVisible:true};scene.tokens.set(id,doc);return doc;
}

function fixture({count=2,rank=3,showDamageDialogs=false,choose,nativeDialog=false,volley}={}){
 const player={id:'player',settings:{showDamageDialogs},targets:new Set()},stranger={id:'stranger',settings:{},targets:new Set()};
 const actor={id:'a',uuid:'Actor.a',type:'character',items:new Map(),owners:new Set([player]),testUserPermission(user,level){return level==='OWNER'&&this.owners.has(user)}};
 const entry={id:'e',type:'spellcastingEntry',actor,isSpontaneous:true,system:{prepared:{value:'spontaneous'},slots:{[`slot${rank}`]:{value:1,max:2}}}};
 const base={id:'s',uuid:'Actor.a.Item.s',type:'spell',rank:1,sourceId:FORCE_BARRAGE_SOURCE,actor,flags:{},system:{location:{value:'e',signature:true},level:{value:1},rules:[],overlays:{},traits:{value:['concentrate','force','manipulate']},time:{value:'1 to 3'},range:{value:'120 feet'},area:null,duration:{value:'',sustained:false},damage:{d0:{applyMod:false,category:null,formula:'1d4+1',kinds:['damage'],materials:[],type:'force'}}}};
 actor.items.set(base.id,base);actor.items.set(entry.id,entry);
 const scene={id:'sc',tokens:new Map()};
 const game={user:player,world:{id:'ujx5r8oipw7ercdr'},system:{id:'pf2e'},scenes:new Map([[scene.id,scene]]),messages:new Map(),modules:new Map()};
 const token=place(scene,{id:'src',name:'Caster',actor});
 const targets=Array.from({length:count},(_,i)=>place(scene,{id:`t${i}`,name:`Goblin ${i+1}`,actor:{uuid:`Actor.g${i}`,type:'npc'}}));
 for(const target of targets)player.targets.add(target.object);
 const hooks=new Map(),Hooks={on(name,fn){hooks.set(name,fn);return name},off(name){hooks.delete(name)}};
 const posted=[],rolls=[],updates=[],errors=[];
 // Mirrors Foundry: preCreate hooks see the pending document and may edit its source.
 function post(data,author=game.user){
  const message={author,...data,updateSource(changes){setPath(this,changes)}};
  if(hooks.get('preCreateChatMessage')(message)===false)return null;
  posted.push(message);return message;
 }
 const damageCard=(origin=base.uuid)=>({flags:{pf2e:{context:{type:'damage-roll',target:null},target:null,origin:{uuid:origin,actor:actor.uuid,type:'spell',castRank:rank}}}});
 const castCard=()=>({actor,token,blind:false,whisper:[],speaker:{actor:actor.id,scene:scene.id,token:token.id},
  flags:{pf2e:{origin:{uuid:base.uuid,actor:actor.uuid,type:'spell',castRank:rank,rollOptions:['origin:item:slug:force-barrage',CAST]},casting:{id:entry.id}}}});
 // ChatMessagePF2e#item rebuilds the cast from the card's rank through loadVariant.
 const spell=rank===base.rank?base:{...base,rank,original:base};
 spell.clone=function(changes,options){
  assert.equal(options?.keepId,true);
  const formula=changes.system.damage.d0.formula,rank=this.rank;
  return {async rollDamage(event){
   const index=rolls.length;rolls.push({event,formula,rank});
   if(volley)return volley({index,formula});
   post(damageCard());return {total:index+1};
  }};
 };
 const card={id:'cast',author:player,item:spell,...castCard(),async update(changes){updates.push({rolled:rolls.length,changes:structuredClone(changes)});setPath(this,changes);}};
 game.messages.set(card.id,card);
 const options={game,onError:error=>errors.push(error)};
 if(!nativeDialog)options.choose=choose??(async()=>({actions:3,allocations:targets.map((t,i)=>({targetUuid:t.uuid,count:[4,2,0][i]??0}))}));
 createForceBarrageBridge(options).register({Hooks});
 function render(message=card){
  const nodes=[],doc={createElement:tag=>{const node={tag,dataset:{},listeners:{},children:[],text:'',addEventListener(name,fn){this.listeners[name]=fn},remove(){nodes.splice(nodes.indexOf(node),1)},
   get textContent(){return this.text+this.children.map(child=>typeof child==='string'?child:child.textContent).join('')},set textContent(value){this.text=value;this.children=[]},
   setAttribute(name,value){this[name]=value},append(...children){this.children.push(...children)}};return node}};
  const content={ownerDocument:doc,append:node=>nodes.push(node),querySelector(selector){assert.equal(selector,'[data-tpa-force-barrage]');return nodes.find(node=>'tpaForceBarrage' in node.dataset)??null}};
  const damage={disabled:false,after:node=>nodes.push(node)};
  hooks.get('renderChatMessageHTML')(message,{querySelector:selector=>selector==='.message-content'?content:selector==='[data-action="spell-damage"]'?damage:null});
  return {control:content.querySelector('[data-tpa-force-barrage]'),damage};
 }
 const click=control=>control.listeners.click({preventDefault(){},stopPropagation(){}});
 return {game,player,stranger,actor,entry,base,spell,scene,token,targets,card,posted,rolls,updates,errors,post,damageCard,castCard,render,click,
  stamps:()=>posted.filter(message=>message.flags[ID]?.forceBarrageVolley)};
}
const statusLines=control=>{assert.equal(control.className,'tpa-card-status');assert.equal(control.role,'status');return control.children.map(row=>row.textContent)};
function withDialog(t,wait,values){
 const prior={foundry:globalThis.foundry,FormData:globalThis.FormData};
 t.after(()=>Object.assign(globalThis,prior));
 globalThis.foundry={applications:{api:{DialogV2:{wait}}}};
 globalThis.FormData=class{get(key){return values()[key]}};
}

test('only the caster owner who posted the cast card gets the split button',()=>{
 const f=fixture();
 const own=f.render();assert.equal(own.control.tag,'button');assert.equal(own.control.textContent,'分弹');assert.equal(own.damage.disabled,false);
 f.game.user=f.stranger;assert.equal(f.render().control,null,'a viewer who does not own the caster');
 f.actor.owners.add(f.stranger);assert.equal(f.render().control,null,'a co-owner who did not post the card cannot write its flag');
 f.game.user=f.player;f.card.whisper=['gm'];
 const hidden=f.render();assert.equal(hidden.control,null);assert.equal(hidden.damage.disabled,false,'a private cast keeps the native damage button');
});

for(const showDamageDialogs of [false,true])test(`each target gets one native rollDamage at the cast rank with a dialog-skipping event (showDamageDialogs ${showDamageDialogs})`,async()=>{
 const f=fixture({showDamageDialogs});
 await f.click(f.render().control);
 assert.deepEqual(f.errors,[]);
 assert.deepEqual(f.rolls.map(({formula,rank})=>[formula,rank]),[['4d4+4',3],['2d4+2',3]]);
 for(const {event} of f.rolls)assert.deepEqual(event,{target:null,shiftKey:showDamageDialogs,ctrlKey:false,metaKey:false});
 assert.equal(f.base.system.damage.d0.formula,'1d4+1');
 const recipients=f.targets.map(t=>({actor:t.actor.uuid,token:t.uuid}));
 assert.deepEqual(f.posted.map(m=>m.flags.pf2e.context.target),recipients);
 assert.deepEqual(f.posted.map(m=>m.flags.pf2e.target),recipients);
 assert.deepEqual(f.posted.map(m=>m.flags[ID].forceBarrageVolley),[{count:4,targetNumber:1},{count:2,targetNumber:2}]);
 const targets=[{token:f.targets[0].uuid,count:4,targetNumber:1},{token:f.targets[1].uuid,count:2,targetNumber:2}];
 assert.deepEqual(f.updates[0],{rolled:0,changes:{[SPLIT]:{actions:3,targets,completed:0,state:'rolling'}}},'the card is marked before the first roll');
 assert.deepEqual(f.card.flags[ID].forceBarrageSplit,{actions:3,targets,completed:2,state:'done'});
 assert.equal(f.entry.system.slots.slot3.value,1,'the native cast already spent the slot');
});

test('a single-rank card rolls the learned spell itself and skips zero-missile targets',async()=>{
 const f=fixture({rank:1,count:3,choose:async({targets})=>({actions:2,allocations:targets.map((t,i)=>({targetUuid:t.uuid,count:[1,0,1][i]}))})});
 assert.equal(f.card.item,f.base);
 await f.click(f.render().control);
 assert.deepEqual(f.errors,[]);
 assert.deepEqual(f.rolls.map(({formula,rank})=>[formula,rank]),[['1d4+1',1],['1d4+1',1]]);
 assert.deepEqual(f.posted.map(m=>m.flags.pf2e.context.target.token),[f.targets[0].uuid,f.targets[2].uuid]);
});

test('only the awaited roll is targeted; other cards and a roll that posts nothing leave later cards alone',async()=>{
 let f;
 f=fixture({volley:({index})=>{
  if(index>0)return null;
  f.post(f.damageCard('Actor.a.Item.other'));
  f.post(f.damageCard(),f.stranger);
  // Toolbelt's own hook may already have listed every current target.
  const own=f.damageCard();own.flags['pf2e-toolbelt']={targetHelper:{type:'damage',targets:f.targets.map(t=>t.uuid)}};f.post(own);
  return {total:5};
 }});
 f.game.modules.set('pf2e-toolbelt',{active:true});
 await f.click(f.render().control);
 const stamped=f.stamps();
 assert.equal(stamped.length,1);assert.equal(stamped[0],f.posted[2]);
 assert.deepEqual(stamped[0].flags['pf2e-toolbelt'].targetHelper,{type:'damage',targets:[f.targets[0].uuid]});
 for(const other of f.posted.slice(0,2))assert.equal(other.flags.pf2e.context.target,null);
 assert.equal(f.errors.length,1);assert.match(f.errors[0].message,/没有生成/);
 assert.deepEqual(f.card.flags[ID].forceBarrageSplit.completed,1);assert.equal(f.card.flags[ID].forceBarrageSplit.state,'stopped');
 const later=f.post(f.damageCard());
 assert.equal(later.flags.pf2e.context.target,null,'a later native roll of the same spell is not targeted');assert.equal(later.flags[ID],undefined);
 assert.deepEqual(statusLines(f.render().control),['分弹：没能自动完成，已出 1/2 张伤害卡。','分配：Goblin 1（4 枚）、Goblin 2（2 枚）。','下一步：照这个分配手动补掷没出卡的目标。']);
});

test('a split card turns its button into a status line and cannot be split again',async()=>{
 const f=fixture(),first=f.render().control;
 await f.click(first);
 const after=f.render();
 assert.deepEqual(statusLines(after.control),['分弹：已完成（3 动作）。','分配：Goblin 1（4 枚）、Goblin 2（2 枚）。']);assert.equal(after.damage.disabled,true);
 const updates=f.updates.length;
 await f.click(first);
 assert.equal(f.rolls.length,2);assert.equal(f.updates.length,updates);assert.deepEqual(f.errors,[]);
 const label=f.render(f.posted[0]).control;
 assert.deepEqual(statusLines(label),['目标：Goblin 1，4 枚飞弹。','下一步：应用伤害时只选中这个目标。']);
});

test('both receipts keep the chooser number across zero shares and resolve names for the current reader only',async t=>{
 const f=fixture({rank:1,nativeDialog:true});
 f.game.pf2e={settings:{tokens:{nameVisibility:true}}};
 const second=f.targets[1];
 second.playersCanSeeName=true;
 second.hidden=true;
 withDialog(t,async config=>{
  assert.match(config.content,/目标 1 <input.*目标 2 <input/);
  assert.doesNotMatch(config.content,/Goblin/);
  return config.buttons.find(b=>b.action==='split').callback(null,{form:{}});
 },()=>({actions:'1',target0:'0',target1:'1'}));
 await f.click(f.render().control);
 assert.deepEqual(f.errors,[]);
 assert.equal(f.stamps().length,1);
 const [volley]=f.stamps();
 assert.equal(volley.flags.pf2e.context.target.token,second.uuid);
 const check=name=>{
  assert.equal(statusLines(f.render().control)[1],'分配：'+name+'（1 枚）。');
  assert.equal(statusLines(f.render(volley).control)[0],(name.startsWith('目标')?'':'目标：')+name+'，1 枚飞弹。');
 };
 check('目标 2');
 f.game.user={id:'gm',isGM:true};
 check('Goblin 2');
 f.game.user=f.stranger;
 f.game.pf2e.settings.tokens.nameVisibility=false;
 check('目标 2');
 second.hidden=false;
 second.object={isVisible:false};
 check('目标 2');
 second.object=null;
 check('目标 2');
 second.object={isVisible:true};
 check('Goblin 2');
 f.game.pf2e.settings.tokens.nameVisibility=true;
 second.playersCanSeeName=false;
 check('目标 2');
 second.actor.testUserPermission=(user,level)=>user===f.stranger&&level==='OWNER';
 check('Goblin 2');
 second.hidden=true;
 check('目标 2');
 second.hidden=false;
 second.object.isVisible=false;
 check('目标 2');
 second.object={};
 check('目标 2');
 delete second.object;
 check('目标 2');
 f.scene.tokens.delete(second.id);
 check('目标 2');
 assert.doesNotMatch(JSON.stringify([f.updates,volley.flags]),/Goblin/);
});

test('allocation order cannot change the original target numbers or redirect a volley',async()=>{
 const f=fixture({count:3,choose:async({targets})=>({actions:2,allocations:targets.map((t,i)=>({targetUuid:t.uuid,count:[1,0,3][i]})).reverse()})});
 f.game.pf2e={settings:{tokens:{nameVisibility:true}}};
 await f.click(f.render().control);
 assert.deepEqual(f.errors,[]);
 assert.equal(statusLines(f.render().control)[1],'分配：目标 3（3 枚）、目标 1（1 枚）。');
 assert.deepEqual(f.stamps().map(m=>m.flags.pf2e.context.target.token),[f.targets[2].uuid,f.targets[0].uuid]);
 assert.deepEqual(f.stamps().map(m=>statusLines(f.render(m).control)[0]),['目标 3，3 枚飞弹。','目标 1，1 枚飞弹。']);
});

test('older receipts never guess a missing chooser number, and visible names still work',()=>{
 const f=fixture(),token=f.targets[1].uuid;
 f.card.flags[ID]={forceBarrageSplit:{actions:1,targets:[{token,count:2}],completed:1,state:'done'}};
 const volley=f.damageCard();
 volley.flags.pf2e.context.target={token};
 f.game.pf2e={settings:{tokens:{nameVisibility:true}}};
 assert.equal(statusLines(f.render().control)[1],'分配：目标（2 枚）。');
 for(const key of ['forceBarrageVolley','forceBarrage']){
  volley.flags[ID]={[key]:{count:2}};
  assert.equal(statusLines(f.render(volley).control)[0],'目标，2 枚飞弹。');
 }
 f.game.user={id:'gm',isGM:true};
 assert.equal(statusLines(f.render().control)[1],'分配：Goblin 2（2 枚）。');
 assert.equal(statusLines(f.render(volley).control)[0],'目标：Goblin 2，2 枚飞弹。');
});

test('invisible cards expose no split control, receipt or damage target',async()=>{
 const f=fixture();
 await f.click(f.render().control);
 for(const card of [f.castCard(),f.card,f.stamps()[0]]){
  for(const visibility of [{visible:false},{isContentVisible:false},{blind:true}]){
   const {control,damage}=f.render({...card,author:f.player,...visibility});
   assert.equal(control,null);
   assert.equal(damage.disabled,false);
  }
 }
});

test('a card split by the 0.11 cast flow shows as split and keeps its native damage button disabled',()=>{
 const f=fixture();f.card.flags[ID]={forceBarrageCast:{bridgeNonce:'old',fingerprint:'a'.repeat(64)}};
 const old=f.render();assert.deepEqual(statusLines(old.control),['分弹：施放时已完成，以聊天里的伤害卡为准。']);assert.equal(old.damage.disabled,true);
});

test('cancelling the split writes nothing, rolls nothing and leaves the spent slot alone',async()=>{
 const f=fixture({choose:async()=>null});
 await f.click(f.render().control);
 assert.deepEqual(f.rolls,[]);assert.deepEqual(f.updates,[]);assert.deepEqual(f.errors,[]);
 assert.equal(f.entry.system.slots.slot3.value,1);
 assert.equal(f.render().control.tag,'button','the card can still be split later');
});

test('splitting needs targets on the cast scene and the spell that was cast',async()=>{
 let asked=0;
 const f=fixture({choose:async()=>{asked++;return null}});
 f.player.targets.clear();
 await f.click(f.render().control);
 assert.equal(asked,0);assert.match(f.errors[0].message,/请选择 1 至 15 个/);
 const g=fixture();g.card.item={...g.base,rank:5};
 await g.click(g.render().control);
 assert.match(g.errors[0].message,/法术已经改变/);assert.deepEqual(g.rolls,[]);assert.deepEqual(g.updates,[]);
});

test('eligible cast cards suppress the Workbench auto damage roll when they are created',()=>{
 const f=fixture();
 assert.equal(f.post(f.castCard()).flags['xdy-pf2e-workbench']?.noAutoDamageRoll,true);
 const privateCast=f.castCard();privateCast.whisper=['gm'];
 assert.equal(f.post(privateCast).flags['xdy-pf2e-workbench'],undefined);
 const shown=f.castCard();shown.flags.pf2e.origin.rollOptions=['origin:item:slug:force-barrage'];
 assert.equal(f.post(shown).flags['xdy-pf2e-workbench'],undefined,'a description posted from the sheet is not a cast');
 assert.equal(f.post(f.damageCard()).flags['xdy-pf2e-workbench'],undefined);
});

test('one target is asked only for the action count',async t=>{
 const f=fixture({count:1,nativeDialog:true});let dialogs=0;
 withDialog(t,async config=>{
  dialogs++;
  assert.match(config.content,/全部飞弹命中 <strong>Goblin 1<\/strong>/);assert.match(config.content,/2 动作 · 4 枚/);
  assert.doesNotMatch(config.content,/type="number"|已分配/);
  return config.buttons.find(b=>b.action==='split').callback(null,{form:{}});
 },()=>({actions:'2'}));
 await f.click(f.render().control);
 assert.equal(dialogs,1);assert.deepEqual(f.errors,[]);assert.deepEqual(f.rolls.map(r=>r.formula),['4d4+4']);
});

test('several targets are dealt missiles in selection order and re-dealt when the action count changes',async t=>{
 const f=fixture({count:3,nativeDialog:true});
 f.game.pf2e={settings:{tokens:{nameVisibility:true}}};
 f.targets[0].playersCanSeeName=true;f.targets[1].playersCanSeeName=false;f.targets[2].playersCanSeeName=true;
 let form;
 withDialog(t,async config=>{
  assert.match(config.content,/Goblin 1 <input type="number" name="target0" min="0" max="6" value="1"/);
  assert.match(config.content,/目标 2 <input type="number" name="target1" min="0" max="6" value="1"/);
  assert.match(config.content,/Goblin 3 <input type="number" name="target2" min="0" max="6" value="0"/);
  assert.doesNotMatch(config.content,/Goblin 2/);assert.match(config.content,/已分配 2 \/ 2 枚/);
  const select={value:'1'},inputs=[1,1,0].map(valueAsNumber=>({valueAsNumber})),total={};
  for(const element of [select,...inputs]){element.listeners={};element.addEventListener=(name,fn)=>element.listeners[name]=fn;element.setCustomValidity=message=>element.validity=message;}
  form={elements:{namedItem:name=>name==='actions'?select:inputs[Number(name.at(-1))]},querySelector:()=>total};
  config.render({},{element:{querySelector:()=>form}});
  select.value='3';select.listeners.change();
  assert.deepEqual(inputs.map(i=>i.valueAsNumber),[2,2,2]);assert.equal(total.textContent,'已分配 6 / 6 枚');assert.equal(inputs[0].validity,'');
  inputs[2].valueAsNumber=0;inputs[2].listeners.input();
  assert.equal(total.textContent,'已分配 4 / 6 枚');assert.ok(inputs[0].validity);
  select.value='2';select.listeners.change();
  assert.deepEqual(inputs.map(i=>i.valueAsNumber),[2,1,1]);assert.equal(total.textContent,'已分配 4 / 4 枚');assert.equal(inputs[0].validity,'');
  return config.buttons.find(b=>b.action==='split').callback(null,{form:{}});
 },()=>({actions:'2',target0:'2',target1:'1',target2:'1'}));
 await f.click(f.render().control);
 assert.deepEqual(f.errors,[]);assert.deepEqual(f.rolls.map(r=>r.formula),['2d4+2','1d4+1','1d4+1']);
});

for(const close of [false,true])test(`${close?'closing the window':'the cancel button'} cancels the split`,async t=>{
 const f=fixture({nativeDialog:true});
 withDialog(t,async config=>{
  if(close)return null;
  const button=config.buttons.find(b=>b.action==='cancel');
  // Core 14 falls back to the action name only when the callback returns nullish.
  return await button.callback()??button.action;
 },()=>({}));
 await f.click(f.render().control);
 assert.deepEqual(f.rolls,[]);assert.deepEqual(f.updates,[]);assert.deepEqual(f.errors,[]);
});

// Contract with the installed PF2e bundle, located by shape rather than by
// minified local names.
test('native rollDamage reads its first argument as the click event, and the split event skips the damage window',async()=>{
 const path=process.env.PF2E_NATIVE_BUNDLE??process.env.FVTT_PF2E_BUNDLE;
 assert.ok(path,'Set PF2E_NATIVE_BUNDLE (or FVTT_PF2E_BUNDLE) to the PF2e system bundle; this contract cannot be checked without it.');
 const source=await readFile(path,'utf8');
 const method=/async rollDamage\((\w+)(?:, \w+)*\) \{\s*let \w+ = htmlClosest\(\1\.target, [`'"]\[data-cast-rank\][`'"]\)[\s\S]*?\n\t\}\n/.exec(source);
 assert.ok(method,'SpellPF2e#rollDamage no longer starts with htmlClosest(<first argument>.target, "[data-cast-rank]"). Force Barrage passes a synthetic event there; recheck the native call before relying on it.');
 const [body,event]=method;
 assert.match(body,new RegExp(`eventToRollParams\\(${event}, \\{ type: [\`'"]damage[\`'"] \\}\\)`),'rollDamage no longer reads the damage dialog choice from the same event.');
 assert.match(body,/DamagePF2e\.roll\(/,'rollDamage no longer posts through DamagePF2e.roll.');
 const start=source.indexOf('function isRelevantEvent('),end=source.indexOf('function eventToMessageMode(',start);
 assert.ok(start>=0&&end>start,'isRelevantEvent and eventToRollParams are no longer adjacent named functions; recheck the Shift mapping.');
 for(const showDamageDialogs of [false,true]){
  const game={user:{isGM:false,settings:{showDamageDialogs}}};
  const eventToRollParams=new Function('game',`${source.slice(start,end)};return eventToRollParams;`)(game);
  assert.deepEqual(eventToRollParams(skipDamageDialogEvent(game),{type:'damage'}),{skipDialog:true},`showDamageDialogs ${showDamageDialogs}`);
 }
});
