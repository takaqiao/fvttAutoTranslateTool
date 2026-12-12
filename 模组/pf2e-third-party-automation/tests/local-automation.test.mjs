import test from 'node:test';
import assert from 'node:assert/strict';
import {MODULE_ID as ID,SOURCES} from '../scripts/rules.mjs';
import {RUNE_TRANSFER_KEY,RUNE_TRANSFER_SOURCE} from '../scripts/rune-transfer.mjs';
import {USE_ACTION_OPTION} from '../scripts/usage-events.mjs';
import {hasFullAutomationEntrypoints} from '../scripts/local-automation.mjs';

class Collection extends Map {
 [Symbol.iterator](){return this.values();}
}
const set=(object,path,value)=>{
 const fields=path.split('.'),key=fields.pop();
 const target=fields.reduce((node,field)=>node[field]??={},object);
 target[key]=structuredClone(value);
};
const update=function(changes){for(const [path,value] of Object.entries(changes))set(this,path,value);return this;};
const spellSource='Compendium.pf2e-team-plus-magic.items.Item.g2xM25qb607keJxw';
const spellPath='system.overlays.np6AuFc56zRKjwBM.system.damage.XoyXJJytPkTqPW6c.formula';

async function start(t,{wrapper=false,socket=false,dailies=false,player=false,world='bob-2',damageRoll=false,beforeReady}={}){
 const errors=[],dialogs=[],dailiesRows=[],methods=new Map(),hooks=new Map(),uuids=new Map(),settings=new Map(),menus=new Map(),stored=new Map();
 const gm={id:'gm',active:true,isGM:true,targets:new Set()},owner={id:'owner',active:true,isGM:false,targets:new Set()};
 const users=new Collection([[gm.id,gm],[owner.id,owner]]);users.activeGM=gm;
 const user=player?owner:gm;
 const Hooks={
  on(event,fn){if(!hooks.has(event))hooks.set(event,new Set());hooks.get(event).add(fn);return fn;},
  once(event,fn){const once=(...args)=>{this.off(event,once);return fn(...args);};return this.on(event,once);},
  off(event,fn){hooks.get(event)?.delete(fn);},
  async call(event,...args){for(const fn of [...hooks.get(event)??[]])await fn(...args);},
 };
 class Actor {applyDamage(amount){return amount;}}
 class Character extends Actor {prepareStrike(strike){return strike;}}
 class Item {static _preCreateOperation(items){return items;}}
 const classes=Object.fromEntries(['feat','action','spell'].map(type=>[type,class extends Item{toMessage(){return card(this,{actual:false});}}]));
 class ChatDocument {setFlag(){}}
 const game={modules:new Map([[ID,{id:ID,version:'candidate'}]]),pf2e:{Check:{roll(...args){return args;}},RuleElement:class{},RuleElements:{builtin:{},custom:{}},actions:{},rollItemMacro(){}},
  userId:user.id,user,users,actors:new Collection(),scenes:new Collection(),messages:new Collection(),world:{id:world},system:{id:'pf2e'},time:{worldTime:3600},
  settings:{settings,register(namespace,key,entry){settings.set(namespace+'.'+key,entry);},
   get(namespace,key){return stored.get(namespace+'.'+key)??settings.get(namespace+'.'+key)?.default;},
   set(namespace,key,value){stored.set(namespace+'.'+key,structuredClone(value));},registerMenu(ns,key,entry){menus.set(ns+'.'+key,entry);}}};
 if(dailies){game.modules.set('pf2e-dailies',{active:true});game.dailies={api:{registerCustomDailies(rows){dailiesRows.push(...rows);}}};}
 const fromUuid=async id=>uuids.get(id);
 let serial=0;
 const actor=Object.assign(new Character(),{id:'hero',uuid:'Actor.hero',name:'Hero',type:'character',level:4,items:new Collection(),flags:{},
  system:{attributes:{hp:{value:10,max:10}},resources:{focus:{value:1,max:2}}},
  testUserPermission:(u,p)=>users.get(u.id)===u&&p==='OWNER',update,reset(){},
  toObject(){return {_id:this.id,type:this.type,items:[...this.items].map(i=>i.toObject())};},
  createEmbeddedDocuments(_type,items){return items.map(data=>add({...data,id:'effect'+ ++serial}));},
  deleteEmbeddedDocuments(_type,ids){for(const id of ids)this.items.delete(id);},
 });
 function add(data){
  const id=data.id;
  const item={...data,id,uuid:actor.uuid+'.Item.'+id,actor,update,updateSource:update,
   toObject(){return structuredClone({_id:id,type:this.type,name:this.name,system:this.system,_stats:this._stats,flags:this.flags});}};
  if(classes[data.type])Object.setPrototypeOf(item,classes[data.type].prototype);
  actor.items.set(id,item);uuids.set(item.uuid,item);return item;
 }
 uuids.set(actor.uuid,actor);game.actors.set(actor.id,actor);game.actors.party={members:[actor]};
 const spell=add({id:'warp',name:'虚能噬',type:'spell',_stats:{compendiumSource:spellSource},system:{}});
 set(spell,spellPath,'1d4');
 const breath=add({id:'breath',name:'鼓舞之息',type:'feat',sourceId:SOURCES.breath,system:{frequency:{value:1,max:1}}});
 const globals={game,Hooks,fromUuid,fromUuidSync:id=>uuids.get(id),canvas:{tokens:{controlled:[],placeables:[]}},
  CONFIG:{PF2E:{Actor:{documentClasses:{character:Character}},Item:{documentClasses:classes}},Actor:{documentClass:Actor},Item:{documentClass:Item},
   ChatMessage:{documentClass:ChatDocument},Dice:{rolls:damageRoll?[class DamageRoll{}]:[]}},
  foundry:{applications:{api:{ApplicationV2:class{},DialogV2:{wait(options){dialogs.push(options);return options;}}}}},
  ui:{notifications:{error:s=>errors.push(s),warn(){},info(){}}},
  libWrapper:wrapper?{register(_id,path,fn){
   const fields=path.split('.'),key=fields.pop(),obj=fields.reduce((at,k)=>at[k],globalThis),native=obj[key];
   assert.equal(typeof native,'function',path);obj[key]=function(...args){return fn.call(this,native.bind(this),...args);};
  }}:undefined,
  socketlib:socket?{registerModule(){return {register(name,fn){methods.set(name,fn);},executeAsUser(name,userId,...args){
   if(typeof socket!=='function')throw Error('unexpected remote request');
   return socket({game,handler:methods.get(name),name,userId,args});
  }};}}:undefined,
 };
 const previous=new Map(Object.keys(globals).map(k=>[k,Object.getOwnPropertyDescriptor(globalThis,k)]));
 Object.assign(globalThis,globals);
 t.after(()=>{for(const [key,descriptor] of previous){if(descriptor)Object.defineProperty(globalThis,key,descriptor);else delete globalThis[key];}});
 // Foundry evaluates module scripts while `game` is still a placeholder object
 // and assigns the real Game before init; record anything that reads the placeholder.
 const bootstrapReads=[];
 globalThis.game=new Proxy({view:'game'},{get(target,key){if(key!=='view')bootstrapReads.push(String(key));return target[key];}});
 await import('../scripts/main.mjs?test-local='+crypto.randomUUID());
 globalThis.game=game;
 await Hooks.call('init');
 if(socket){
  // socketlib fires during init. Foundry creates world User documents later.
  game.user=null;await Hooks.call('socketlib.ready');game.user=user;
 }
 await Hooks.call('setup');
 beforeReady?.({game,actor,add});
 game.ready=true;await Hooks.call('ready');
 function card(item,{author=user,actual=true}={}){
  const id='card'+ ++serial;
  const message={id,uuid:'ChatMessage.'+id,actor,item,author,speaker:{actor:actor.id},rolls:[],
   flags:{pf2e:{origin:{actor:actor.uuid,uuid:item.uuid,type:item.type,rollOptions:actual?[USE_ACTION_OPTION]:[]}}},
   update,updateSource:update};
  game.messages.set(id,message);return message;
 }
 return {game,gm,owner,user,Hooks,actor,breath,spell,add,card,errors,dialogs,dailiesRows,methods,menus,bootstrapReads,api:game.modules.get(ID).api};
}

test('without Dailies, socketlib or libWrapper startup repairs the party and the GM can use the displayed maintenance controls',async t=>{
 const h=await start(t);
 assert.deepEqual(h.api.capabilities.interfaces,{dailies:false,socketlib:false,libWrapper:false});
 const rest=await h.api.exploration.quick.describe();
 assert.deepEqual(rest.actors.map(actor=>actor.actorUUID),[h.actor.uuid]);
 assert.equal(rest.expectedTime,3600);
 assert.deepEqual(Object.keys(h.api.exploration).sort(),['open','quick','version']);
 assert.equal(typeof h.game.pf2e.RuleElements.custom[RUNE_TRANSFER_KEY],'function');
 assert.equal(h.spell.system.overlays.np6AuFc56zRKjwBM.system.damage.XoyXJJytPkTqPW6c.formula,'2d4');
 assert.equal(h.spell.flags[ID].repairBackup[0].before,'1d4');
 h.actor.documentName='Actor';
 const header=async(actor=h.actor)=>{
  const controls=[],buttons=[];
  await h.Hooks.call('getHeaderControlsApplicationV2',{document:actor},controls);
  await h.Hooks.call('getActorSheetHeaderButtons',{actor},buttons);
  assert.deepEqual(buttons.map(button=>button.label),controls.map(control=>control.label));
  return controls;
 };
 assert.deepEqual(await header(),[],'nothing left to fix after the startup repair');
 const party=Object.assign(h.game.actors.party,{type:'party',documentName:'Actor'});
 const restButtons=await header(party);
 assert.deepEqual(restButtons.map(c=>c.label),['快速休息']);
 assert.deepEqual(await header({...party}),[],'another party must not start a rest for the active party');
 const notices=[];
 globalThis.ui.notifications.warn=text=>notices.push(text);
 h.game.combat={started:true};
 const combatButtons=await header(party);
 assert.deepEqual(combatButtons.map(c=>c.label),['快速休息'],'an AppV1 party sheet opened in combat keeps its header after the encounter');
 await combatButtons[0].onClick();
 assert.equal(h.dialogs.length,0);
 assert.match(notices.pop(),/遭遇结束/);
 h.game.combat=null;
 h.game.user=h.owner;
 assert.deepEqual(await header(party),[]);
 h.game.user=h.gm;
 h.game.actors.party={...party};
 await restButtons[0].onClick();
 assert.equal(h.dialogs.length,0);
 assert.match(notices[0],/当前队伍/);
 h.game.actors.party=party;
 const dialog=globalThis.foundry.applications.api.DialogV2;
 const wait=dialog.wait;
 dialog.wait=async options=>wait(options);
 await combatButtons[0].onClick();
 dialog.wait=wait;
 assert.equal(h.dialogs.pop().window.title,'快速休息');
 h.actor.flags[ID]={...h.actor.flags[ID],autoRepairDisabled:true};
 const controls=await header();
 assert.deepEqual(controls.map(control=>control.label),['第三方维护']);
 const panel=await controls.find(control=>control.label==='第三方维护').onClick();
 const help=panel.content.match(/<details><summary>当前可用接口与手动结算<\/summary>([\s\S]*?)<\/details>/)[1];
 assert.match(help,/当前队伍.*快速休息/);assert.doesNotMatch(help,/详细恢复与旧记录/);
 assert.match(help,/第三方世界设置维护.*恢复旧值/);
 assert.ok(panel.content.includes(h.api.capabilities.manual[0]));
 await panel.buttons.find(button=>button.action==='breath').callback();
 assert.equal(h.actor.system.resources.focus.value,2);assert.equal(h.breath.system.frequency.value,0);
 const nativeCard=h.card(h.breath);
 await h.Hooks.call('createChatMessage',nativeCard,{},h.user.id);
 assert.equal(nativeCard.flags[ID]?.usage,undefined);
 assert.equal(h.actor.system.resources.focus.value,2);assert.equal(h.breath.system.frequency.value,0);
 assert.deepEqual(h.errors,[]);
});

test('party maintenance skips a world item and a rename but still handles owned items, membership and unknown changes',async t=>{
 const h=await start(t),party=h.game.actors.party;
 party.type='party';
 const serialize=h.actor.toObject.bind(h.actor);
 let reads=0;
 h.actor.toObject=()=>{reads++;return serialize()};
 await h.Hooks.call('createItem',{type:'feat',actor:null});
 await h.Hooks.call('updateActor',party,{_id:'party',name:'new name',_stats:{modifiedTime:1,lastModifiedBy:h.gm.id}});
 assert.equal(reads,0);
 for(const changes of [{'system.details.members':[]},{system:{details:{members:[]}}},{name:'renamed',other:true},{},undefined]){
  reads=0;await h.Hooks.call('updateActor',party,changes);assert.equal(reads,1);
 }
 reads=0;await h.Hooks.call('createItem',h.breath);assert.equal(reads,1);
 assert.deepEqual(h.errors,[]);
});

test('without socketlib a normal Strike and skill check run once and Bravery still adjusts a local frightened increase',async t=>{
 const h=await start(t,{wrapper:true});
 assert.equal(h.api.capabilities.features.weaponSurge,true);
 assert.equal(h.api.capabilities.features.bravery,true);
 let attacks=0;
 const weapon=h.add({id:'sword',type:'weapon',system:{}}),attack=()=>++attacks;
 const strike=h.actor.prepareStrike({item:weapon,variants:[{roll:attack}],attack});
 assert.equal(await strike.attack({}),1);
 const check={slug:'athletics'},context={type:'skill-check',actor:h.actor};
 assert.deepEqual((await h.game.pf2e.Check.roll(check,context)).slice(0,2),[check,context]);
 h.add({id:'bravery',type:'feat',sourceId:'Compendium.pf2e.classfeatures.Item.GJKJafDGuX4BeAeN',system:{}});
 const frightened=h.add({id:'fear',type:'condition',system:{slug:'frightened'},_source:{system:{value:{value:1}}}});
 const changes={'system.value.value':3};
 await h.Hooks.call('preUpdateItem',frightened,changes,{},h.user.id);
 assert.equal(changes['system.value.value'],2);
 assert.deepEqual(h.errors,[]);
});

test('socketlib without libWrapper registers Dailies once and uses the real rune-selection card only',async t=>{
 const h=await start(t,{dailies:true,socket:true});
 assert.deepEqual(h.api.capabilities.interfaces,{dailies:true,libWrapper:false,socketlib:true});
 assert.equal(h.dailiesRows.length,3);
 assert.equal(new Set(h.dailiesRows.map(row=>row.key)).size,3);
 assert.equal(h.game.modules.get('pf2e-dailies').api,h.game.dailies.api);
 assert.equal(h.methods.has('scare-to-death:roll'),true);
 assert.equal(h.methods.has('native-cast-pay'),false);
 const feat=h.add({id:'rune',type:'feat',sourceId:RUNE_TRANSFER_SOURCE,system:{}});
 const weapon=h.add({id:'sword',type:'weapon',name:'Sword',isMelee:true,isEquipped:true,isHeld:true,hands:'1',handsHeld:1,system:{category:'martial',runes:{property:[]}}});
 const display=h.card(feat,{actual:false});await h.Hooks.call('createChatMessage',display,{},h.user.id);
 assert.equal(display.flags[ID]?.usage,undefined);
 assert.equal([...h.actor.items].some(i=>i.flags?.[ID]?.runeTransfer),false);
 const card=h.card(feat);await h.Hooks.call('preCreateChatMessage',card,{}, {},h.user.id);
 await h.Hooks.call('createChatMessage',card,{},h.user.id);await h.Hooks.call('createChatMessage',card,{},h.user.id);
 const effects=[...h.actor.items].filter(i=>i.flags?.[ID]?.runeTransfer);
 assert.equal(effects.length,1);assert.equal(effects[0].flags[ID].runeTransfer.selectedWeaponId,weapon.id);
 assert.equal(card.flags[ID].usage.status,'done');assert.deepEqual(h.errors,[]);
});

test('a player who loses ownership during a remote rune choice gets the reason on the original usage card',async t=>{
 const calls=[];
 const h=await start(t,{socket:async({game,handler,name,userId,args})=>{
  const sender=game.user;
  calls.push([name,sender.id,userId]);game.user=game.users.get(userId);
  try{
   const result=await handler.call({socketdata:{userId:sender.id}},...structuredClone(args));
   return JSON.parse(JSON.stringify({result})).result;
  }catch{
   // socketlib sends EXCEPTION without the handler's message or class.
   throw Object.assign(Error('remote handler failed'),{name:'SocketlibRemoteException'});
  }finally{game.user=sender;}
 }});
 const feat=h.add({id:'rune',type:'feat',sourceId:RUNE_TRANSFER_SOURCE,system:{}});
 for(const id of ['sword','axe'])h.add({id,type:'weapon',name:id,isMelee:true,isEquipped:true,isHeld:true,hands:'1',handsHeld:1,system:{category:'martial',runes:{property:[]}}});
 h.actor.testUserPermission=()=>h.game.user===h.gm;
 const card=h.card(feat,{author:h.owner});
 card.update=async changes=>update.call(card,changes);
 await h.Hooks.call('createChatMessage',card,{},h.owner.id);
 const usage=card.flags[ID].usage;
 assert.deepEqual(calls,[['native-choice',h.gm.id,h.owner.id]]);
 assert.equal(usage.status,'error');
 assert.equal(usage.userFacing,true);
 assert.match(usage.error,/所有者权限/);
});

test('local item-use wrappers settle the GM’s own native Use without a third-party action marker or socket',async t=>{
 const h=await start(t,{wrapper:true}),feat=h.add({id:'rune',type:'feat',sourceId:RUNE_TRANSFER_SOURCE,system:{}});
 assert.equal(h.api.capabilities.features.nativeUseCapture,true);
 const display=await feat.toMessage(null,{create:false});
 await h.Hooks.call('createChatMessage',display,{},h.gm.id);
 assert.equal(display.flags[ID]?.usage,undefined);
 const used=await feat.toMessage(null,{create:false,actualUse:true});
 assert.equal(used.flags.pf2e.origin.rollOptions.includes(USE_ACTION_OPTION),false);
 await h.Hooks.call('createChatMessage',used,{},h.gm.id);
 assert.equal(used.flags[ID].usage.status,'done');
 const remote=h.card(feat,{author:h.owner});
 await h.Hooks.call('createChatMessage',remote,{},h.owner.id);
 assert.equal(remote.flags[ID]?.usage,undefined);assert.deepEqual(h.errors,[]);
});

for(const [missing,remove] of [
 ['checkRoll',game=>delete game.pf2e.Check.roll],
 ['prepareStrike',()=>delete CONFIG.PF2E.Actor.documentClasses.character.prototype.prepareStrike],
 ['applyDamage',()=>delete CONFIG.Actor.documentClass.prototype.applyDamage],
]){
 test('both optional libraries present, missing '+missing+' keeps daily preparation and GM actions available',async t=>{
  const h=await start(t,{wrapper:true,socket:true,dailies:true,beforeReady:({game})=>{
   assert.equal(hasFullAutomationEntrypoints(game),true);
   remove(game);assert.equal(hasFullAutomationEntrypoints(game),false);
  }});
  assert.equal(h.api.capabilities.mode,'local');
  assert.equal(h.api.capabilities.native[missing],false);
  assert.equal(Object.values(h.api.capabilities.native).filter(Boolean).length,2);
  assert.equal(h.api.capabilities.features.ownerChecks,missing!=='checkRoll');
  assert.equal(h.api.capabilities.features.weaponSurge,missing==='applyDamage');
  assert.equal(h.dailiesRows.length,3);
  const panel=await h.api.open(h.actor);
  await panel.buttons.find(button=>button.action==='breath').callback();
  assert.equal(h.actor.system.resources.focus.value,2);assert.equal(h.breath.system.frequency.value,0);
  if(missing!=='checkRoll'){
   const check={slug:'athletics'},context={actor:h.actor,type:'skill-check'};
   assert.deepEqual((await h.game.pf2e.Check.roll(check,context)).slice(0,2),[check,context]);
  }
  assert.deepEqual(h.errors,[]);
 });
}

test('Pilgrim reward controls can start with socketlib and a native DamageRoll when libWrapper is absent',async t=>{
 const h=await start(t,{world:'sog',socket:true,damageRoll:true});
 assert.equal(h.api.capabilities.features.pilgrim,true);
 assert.equal(h.api.pilgrim.enabled,true);
 assert.equal(h.methods.has('pilgrim-use'),true);assert.equal(h.methods.has('native-cast-pay'),false);
 assert.deepEqual(h.errors,[]);
});

test('a player without either module keeps ordinary checks and owned effects while local maintenance stays on the active GM',async t=>{
 const h=await start(t,{player:true});
 const controls=[];h.actor.documentName='Actor';
 await h.Hooks.call('getHeaderControlsApplicationV2',{actor:h.actor},controls);
 assert.deepEqual(controls,[]);assert.throws(()=>h.api.open(h.actor),/当前主 GM/);
 assert.equal(h.spell.flags?.[ID],undefined);
 const check={slug:'athletics'},context={type:'skill-check',actor:h.actor};
 assert.deepEqual(h.game.pf2e.Check.roll(check,context),[check,context]);
 await assert.rejects(h.api.request(h.actor.uuid,'repair',{}),/当前主 GM/);
 const effect=h.add({id:'overture',type:'effect',sourceId:'Compendium.pf2e.spell-effects.Item.ITErgFRfydm1xmnW',
  system:{rules:[{key:'AdjustDegreeOfSuccess',selector:'performance',adjustment:{success:'one-degree-better'},predicate:[{lte:['skill:performance:rank',3]}]}]}});
 await h.Hooks.call('preCreateItem',effect,{}, {},h.user.id);
 assert.deepEqual(effect.system.rules[0].adjustment,{failure:'one-degree-better'});
 assert.ok(effect.system.rules[0].predicate.includes('action:aid'));
 const daily=h.add({id:'old-attunement',type:'effect',flags:{[ID]:{kind:'attunement'}},system:{}});
 await h.Hooks.call('pf2e.restForTheNight',h.actor);
 assert.equal(h.actor.items.has(daily.id),false);assert.deepEqual(h.errors,[]);
});

test('the local settings menu restores a saved change without re-applying other campaign rules',async t=>{
 const beforeReady=({game,add})=>{
  game.modules.set('pf2e-ranged-combat',{active:true});
  game.settings.register('pf2e-ranged-combat','postActionToChat',{default:2});
  game.modules.set('pf2e-reaction',{active:true});
  game.settings.register('pf2e-reaction','builtinReactionsEnabled',{default:['disarming-block','shield-block']});
  game.settings.set(ID,'configurationAutoApply',true);
  game.settings.set(ID,'configurationBackups',[{id:'old',state:'applied',time:'2026-01-01',setting:'pf2e-ranged-combat.postActionToChat',
   changes:[{path:'postActionToChat',before:0,after:2,reason:'活动卡'}]}]);
  add({id:'hunter',type:'feat',sourceId:'Compendium.pf2e.feats-srd.Item.YTTJqRKH8QZl6al2',system:{}});
  add({id:'prey',type:'action',sourceId:'Compendium.pf2e.actionspf2e.Item.JYi4MnsdFu618hPm',system:{}});
 };
 const h=await start(t,{beforeReady});
 const Menu=h.menus.get(ID+'.worldMaintenance').type,panel=new Menu();
 const state=await panel._prepareContext(),html=await panel._renderHTML(state);
 assert.equal(h.api.capabilities.mode,'local');assert.match(html,/本地模式/);
 assert.deepEqual(state.pending,[]);assert.equal(state.history[0].status,'available');
 await panel.perform('restore',0);
 assert.equal(h.game.settings.get('pf2e-ranged-combat','postActionToChat'),0);
 assert.equal(h.game.settings.get(ID,'configurationBackups')[0].restorations.postActionToChat,'restored');
 await h.Hooks.call('updateSetting',{key:'patreon-v3.rulesV3'});
 assert.equal(h.game.settings.get('pf2e-ranged-combat','postActionToChat'),0);
 assert.deepEqual(h.game.settings.get('pf2e-reaction','builtinReactionsEnabled'),['disarming-block','shield-block']);
 assert.deepEqual(h.errors,[]);
});

test('a player’s Undo on their damage card is carried out once by the active GM with the Game Foundry assigns after loading module scripts',async t=>{
 const h=await start(t,{player:true,socket:async({game,handler,args})=>{
  const sender=game.user;game.user=game.users.activeGM;
  try{return await handler.call({socketdata:{userId:sender.id}},...structuredClone(args));}finally{game.user=sender;}
 }});
 const BUTTON='<button type="button" data-action="revertDamage"></button>',UNDO='button[data-action="revertDamage"]';
 const heals=[],writes=[],notices=[],previousParser=Object.getOwnPropertyDescriptor(globalThis,'DOMParser');
 globalThis.DOMParser=class{parseFromString(html){
  let out=html;
  return {querySelector:selector=>selector==='span.statements'?{classList:{add:name=>out=out.replace('class="statements"',`class="statements ${name}"`)}}:
   selector===UNDO&&out.includes(BUTTON)?{remove:()=>out=out.replace(BUTTON,'')}:null,body:{get innerHTML(){return out;}}};
 }};
 t.after(()=>{if(previousParser)Object.defineProperty(globalThis,'DOMParser',previousParser);else delete globalThis.DOMParser;});
 h.game.i18n={format:(key,data)=>`${key}|${data.actor}`};
 Object.assign(globalThis.ui.notifications,{info:text=>notices.push(['info',text]),warn:text=>notices.push(['warn',text])});
 h.actor.undoDamage=async applied=>{heals.push(applied);};
 const message={id:'receipt',content:`<span class="statements">Hero 受到 7 点伤害。</span>${BUTTON}`,speakerActor:h.actor,author:h.gm,whisper:[],
  flags:{pf2e:{context:{type:'damage-taken'},appliedDamage:{uuid:h.actor.uuid,isHealing:false,updates:[{path:'system.attributes.hp.value',value:3}]}}},
  canUserModify:user=>user.isGM,
  async update(changes){writes.push(changes);return update.call(this,changes);}};
 h.game.messages.set(message.id,message);
 // Built from the stored content, as the chat log redraws a card after each update.
 async function render(){
  const listeners=[],lines=[];
  let button=message.content.includes(BUTTON)?{disabled:false,closest:selector=>selector===UNDO?button:null,remove(){button=null;}}:null;
  const root={querySelector:selector=>selector===UNDO?button:null,append:node=>lines.push(node),addEventListener:(type,fn,options)=>listeners.push({type,fn,options}),
   ownerDocument:{createElement:tag=>({tag,dataset:{},textContent:'',setAttribute(){},append(){}})}};
  await h.Hooks.call('renderChatMessageHTML',message,root);
  const click=async()=>{
   const event={target:{closest:selector=>button?.closest(selector)??null},stopped:false,prevented:false,preventDefault(){this.prevented=true;},stopPropagation(){this.stopped=true;}};
   await Promise.all(listeners.filter(entry=>entry.type==='click'&&entry.options?.capture).map(entry=>entry.fn(event)));
   return event;
  };
  return {button:()=>button,listeners,lines,click};
 }
 const card=await render();
 assert.ok(card.button());assert.equal(card.listeners.length,1);
 const [first]=await Promise.all([card.click(),card.click()]);
 assert.equal(first.stopped,true);assert.equal(first.prevented,true);
 assert.equal(heals.length,1);assert.equal(writes.length,1);
 assert.equal(message.flags.pf2e.appliedDamage.isReverted,true);
 assert.equal(message.content,'<span class="statements reverted">Hero 受到 7 点伤害。</span>');
 assert.deepEqual(notices,[['info','PF2E.RevertDamage.DamageMessage|Hero']]);
 // A request from a card drawn before the revert still reaches the GM, who restores nothing.
 await card.click();
 assert.equal(heals.length,1);assert.equal(writes.length,1);
 assert.deepEqual(notices.at(-1),['info','这次伤害已经撤销。']);
 const redrawn=await render();
 assert.equal(redrawn.button(),null);assert.deepEqual(redrawn.listeners,[]);
 assert.deepEqual([...card.lines,...redrawn.lines],[]);
 assert.deepEqual(h.bootstrapReads,[]);assert.deepEqual(h.errors,[]);
});
