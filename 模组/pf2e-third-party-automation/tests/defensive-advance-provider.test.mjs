import test from 'node:test';
import assert from 'node:assert/strict';
import {MODULE_ID} from '../scripts/rules.mjs';
import {DEFENSIVE_ADVANCE_SOURCE,RAISED_SHIELD_SOURCE} from '../scripts/defensive-advance-compat.mjs';
import {USE_ACTION_OPTION} from '../scripts/usage-events.mjs';
import {createDefensiveAdvance,showDefensiveAdvanceSetup} from '../scripts/defensive-advance.mjs';

const update=function(changes){for(const[path,value]of Object.entries(changes)){const parts=path.split('.');let at=this;for(const key of parts.slice(0,-1))at=at[key]??={};at[parts.at(-1)]=structuredClone(value);}return Promise.resolve(this)};
const firstChoice=({weapons})=>({weaponKey:weapons[0].value,map:0});
function fixture({startup='ready',choose=firstChoice,shieldSyncTimeoutMs=1}={}){
 const user={id:'gm',active:true,isGM:true,settings:{showCheckDialogs:false}},game={user,users:new Map([['gm',user]]),world:{id:'ujx5r8oipw7ercdr'},modules:new Map([['patreon-v3',{active:true,version:'3.2.28'}]]),messages:new Map(),actors:new Map(),scenes:new Map(),combats:new Map()};game.users.activeGM=user;
 const actor={id:'a',uuid:'Actor.a',type:'character',flags:{},items:new Map(),canAct:true,alliance:'party',attributes:{shield:{itemId:'shield',raised:true,broken:false,destroyed:false}},system:{movement:{speeds:{land:{value:20}}},actions:[]},testUserPermission:u=>u===user,update};game.actors.set('a',actor);
 const item={id:'feat',uuid:'Actor.a.Item.feat',actor,type:'feat',sourceId:DEFENSIVE_ADVANCE_SOURCE,system:{actionType:{value:'action'},actions:{value:2},traits:{value:['flourish']}}};actor.items.set('feat',item);
 const scene={id:'s',tokens:new Map()},token={id:'t',uuid:'Scene.s.Token.t',documentName:'Token',parent:scene,actor,x:0,y:0,elevation:0};scene.tokens.set('t',token);game.scenes.set('s',scene);actor.getActiveTokens=()=>[token];
 const combat={id:'real',started:true,round:2,turn:0,turns:[{id:'c',actor,token}]};game.combats.set('real',combat);game.combat={id:'different-view'};
 const hooks=new Map(),Hooks={on(n,fn){if(!hooks.has(n))hooks.set(n,new Set());hooks.get(n).add(fn);return fn},off(n,fn){hooks.get(n)?.delete(fn)},async emit(n,...args){for(const fn of hooks.get(n)??[])await fn(...args)}};
 const documents=new Map([[actor.uuid,actor],[item.uuid,item],[token.uuid,token]]),rpc=new Map(),requests=[],movementCalls=[];
 token.object={document:token,planMovement:async()=>{movementCalls.push('plan');throw Error('Native map movement belongs to the operator.')}};
 token.startMovement=async()=>{movementCalls.push('start');throw Error('No automated movement may start.')};
 token.update=async()=>{movementCalls.push('coordinates');throw Error('No automatic coordinate changes.')};
 const provider=createDefensiveAdvance({game,fromUuid:async uuid=>documents.get(uuid),showSetup:async request=>{requests.push(request);return choose(request)},startupCompatibility:{status:startup},shieldSyncTimeoutMs,onError:()=>{}});
 const socket={register:(name,fn)=>rpc.set(name,fn)},dispose=provider.register({Hooks,socket});
 function message(id='original'){const m={id,uuid:`ChatMessage.${id}`,author:user,actor,item,speaker:{actor:'a',scene:'s',token:'t'},flags:{pf2e:{origin:{uuid:item.uuid,actor:actor.uuid,type:'feat',rollOptions:[USE_ACTION_OPTION,'origin:item:trait:flourish']}},[MODULE_ID]:{usageInput:{actualUse:true,targetUuids:Array.from(user.targets??[]).map(t=>t.document.uuid)},...provider.captureUsage(item)}},update,updateSource(changes){return update.call(this,changes)}};game.messages.set(id,m);return m;}
 const run=message=>provider.executeUsage({actor,item,message,user,action:'defensive-advance'});
 return {game,user,actor,item,token,combat,Hooks,hooks,rpc,socket,provider,message,scene,documents,requests,movementCalls,run,dispose};
}
function armEnemy(f){
 const enemy={id:'e',uuid:'Actor.e',alliance:'opposition'},target={id:'enemy',uuid:'Scene.s.Token.enemy',documentName:'Token',parent:f.scene,actor:enemy,x:200,y:0,elevation:0};target.object={document:target};f.scene.tokens.set(target.id,target);f.documents.set(target.uuid,target);f.user.targets=new Set([target.object]);
 const calls=[];
 function addWeapon(id,name){
 const weapon={id,uuid:`Actor.a.Item.${id}`,actor:f.actor,name,isMelee:true,isRanged:false};
 const strike={type:'strike',ready:true,item:weapon,totalModifier:16,variants:[0,1,2].map(map=>({penalty:[0,-5,-10][map],async roll(params){
  const nativeTarget=params.target.document;calls.push({map,target:params.target,options:[...params.options]});
  const card={id:'attack',author:f.nativeUser??f.user,speaker:{actor:'a',scene:'s',token:'t'},flavor:'<h4 class="action"><span class="action-glyph">A</span>Strike</h4>',flags:{pf2e:{origin:{actor:f.actor.uuid,uuid:weapon.uuid},context:{type:'attack-roll',action:'strike',mapIncreases:map,origin:{actor:f.actor.uuid,token:f.token.uuid},target:{actor:nativeTarget.actor.uuid,token:nativeTarget.uuid},outcome:'success',options:[...params.options]}}},rolls:[{total:21}],isCheckRoll:true,updateSource:changes=>update.call(card,changes)};
  await f.Hooks.emit('preCreateChatMessage',card);f.game.messages.set(card.id,card);await params.callback(card.rolls[0],'success',card);return card.rolls[0];
 }}))};f.actor.system.actions.push(strike);return strike;
 }
 addWeapon('w','Sword');return {target,addWeapon,calls};
}
async function original(f){const m=f.message();await f.Hooks.emit('preCreateChatMessage',m);return m}
const receipt=m=>m.flags[MODULE_ID].defensiveAdvance;
const strike=(f,m,target,user=f.user)=>f.provider.continueUsage(m,user,{nonce:receipt(m).nonce,targetUuid:target.uuid});
function checkCancelled(m){
 const r=receipt(m);
 assert.equal(r.status,'cancelled');assert.equal(r.cost,2);assert.equal(r.flourish,true);
 assert.match(r.result,/已取消.*打击.*2 个动作.*华丽/);
 assert.equal(m.flags[MODULE_ID].usage.result,r.result);
}

test('one weapon is read-only, multiple weapons share the MAP form, and closing or skipping returns no Strike',async t=>{
 const previous=globalThis.foundry;t.after(()=>{globalThis.foundry=previous});
 const sword={value:'sword',label:'剑'},axe={value:'axe',label:'<&斧>'};
 let action='map-2',config;
 globalThis.foundry={applications:{api:{DialogV2:{wait:async options=>{
  config=options;if(action==='close')return null;
  return options.buttons.find(b=>b.action===action).callback(null,{form:{elements:{namedItem:()=>({value:axe.value})}}});
 }}}}};
 const form={target:'守卫',weapons:[sword,axe]};
 assert.deepEqual(await showDefensiveAdvanceSetup(form),{weaponKey:'axe',map:2});assert.match(config.window.title,/守卫/);
 assert.match(config.content,/关闭.*略过.*打击/);
 assert.deepEqual(config.classes,['tpa-native-choice','tpa-advance-setup'],'wrap long labels within the setup row');
 assert.match(config.content,/<select name="weapon">/);assert.match(config.content,/&lt;&amp;斧&gt;/);assert.match(config.content,/触及内/);
 assert.deepEqual(config.buttons.map(b=>b.action),['map-0','map-1','map-2','skip']);
 assert.deepEqual(config.buttons.map(b=>b.label).slice(0,3),['第 1 次（无减值）','第 2 次（MAP -5，灵巧 -4）','第 3 次及以后（MAP -10，灵巧 -8）']);
 const maps=[{value:'0',label:'第 1 次（+9）'},{value:'1',label:'第 2 次（MAP -4，+5）'},{value:'2',label:'第 3 次及以后（MAP -8，+1）'}];
 await showDefensiveAdvanceSetup({...form,weapons:[{...sword,maps}]});
 assert.deepEqual(config.buttons.map(b=>b.label).slice(0,3),maps.map(m=>m.label));
 for(const end of ['skip','close']){
  action=end;assert.equal(await showDefensiveAdvanceSetup({...form,weapons:[sword]}),null);
  assert.match(config.content,/type="hidden" name="weapon" value="sword"/);assert.doesNotMatch(config.content,/<select/);
 }
});

test('only this provider exact original feature requires actual Use',()=>{
 const f=fixture();assert.equal(f.provider.requiresActualUse(f.item),true);assert.equal(f.provider.requiresActualUse({type:'feat',sourceId:'Compendium.other.Item.feature'}),false);
});

test('a preselected enemy waits on the paid card until the operator chooses a MAP and strikes',async()=>{
 const f=fixture({choose:request=>({...firstChoice(request),map:1})}),enemy=armEnemy(f),m=await original(f);
 enemy.target.name='卫兵';const pending=await f.run(m);
 assert.match(pending.result,/保留或更换预选目标/);assert.equal(receipt(m).status,'awaiting-target');assert.equal(f.requests.length,0);assert.equal(enemy.calls.length,0);
 await strike(f,m,enemy.target);
 assert.equal(f.hooks.has('moveToken'),false);assert.equal(f.hooks.has('preUpdateToken'),false);assert.deepEqual(f.movementCalls,[]);
 assert.equal(f.requests.length,1);assert.equal(f.requests[0].target,'卫兵');assert.deepEqual(f.requests[0].weapons,[{value:'Actor.a.Item.w#base',label:'Sword',maps:[{value:'0',label:'第 1 次（+16）'},{value:'1',label:'第 2 次（MAP -5，+11）'},{value:'2',label:'第 3 次及以后（MAP -10，+6）'}]}]);
 assert.equal(receipt(m).status,'done');assert.equal(receipt(m).cost,2);assert.equal(receipt(m).map,1);assert.equal(receipt(m).checkId,'attack');
 assert.equal(enemy.calls.length,1);assert.equal(enemy.calls[0].target,enemy.target.object);assert.equal(enemy.calls[0].map,1);
 const card=f.game.messages.get('attack');assert.ok(card.flags.pf2e.context.options.includes('action:free'));assert.equal(card.flags.pf2e.context.target.token,'Scene.s.Token.enemy');assert.match(card.flavor,/>F</);
 await f.run(m);assert.equal(enemy.calls.length,1);assert.equal(f.actor.flags[MODULE_ID].defensiveAdvanceUses.length,1);
 const second=f.message('second');await f.Hooks.emit('preCreateChatMessage',second);await assert.rejects(f.run(second),/华丽/);assert.equal(enemy.calls.length,1);
});

test('native map movement during the real weapon choice writes no activity receipt',async()=>{
 const answer=Promise.withResolvers(),offered=Promise.withResolvers();let f;
 f=fixture({choose:async()=>{offered.resolve();return answer.promise}});
 const enemy=armEnemy(f);enemy.addWeapon('axe','Axe');const m=await original(f);await f.run(m);
 const flow=strike(f,m,enemy.target);await Promise.race([offered.promise,flow.then(()=>assert.fail('activity ended before continuation'))]);
 assert.equal(enemy.calls.length,0);assert.equal(receipt(m).status,'ready-to-strike');const before=structuredClone(receipt(m));
 f.token.x=10000;f.token.elevation=20;await f.Hooks.emit('moveToken',f.token,{passed:{cost:1000,waypoints:[{action:'teleport'}]}},{},f.user);
 assert.deepEqual(receipt(m),before);await f.run(m);assert.equal(f.requests.length,1);assert.deepEqual(f.requests[0].weapons.map(w=>w.label),['Sword','Axe']);
 answer.resolve({weaponKey:f.requests[0].weapons[1].value,map:2});await flow;assert.equal(enemy.calls.length,1);
 assert.equal(enemy.calls[0].map,2);assert.equal(f.game.messages.get('attack').flags.pf2e.origin.uuid,'Actor.a.Item.axe');
});

test('closing the setup preserves the original two actions and never rolls twice',async()=>{
 const f=fixture({choose:async()=>null}),enemy=armEnemy(f),m=await original(f);await f.run(m);
 m.flags[MODULE_ID].usage={status:'waiting'};
 const result=await strike(f,m,enemy.target);assert.equal(result.status,'cancelled');assert.equal(receipt(m).status,'cancelled');assert.equal(receipt(m).cost,2);assert.equal(enemy.calls.length,0);
 checkCancelled(m);
 await f.run(m);assert.equal(f.requests.length,1);assert.equal(enemy.calls.length,0);assert.equal(f.actor.flags[MODULE_ID].defensiveAdvanceUses.length,1);assert.deepEqual(f.movementCalls,[]);
});

test('cancelling the native Strike keeps the action and flourish receipt',async()=>{
 const f=fixture(),enemy=armEnemy(f),m=await original(f);await f.run(m);
 m.flags[MODULE_ID].usage={status:'waiting'};
 f.actor.system.actions[0].variants[0].roll=async()=>null;
 await strike(f,m,enemy.target);
 checkCancelled(m);
 assert.equal(f.actor.flags[MODULE_ID].defensiveAdvanceUses.length,1);
});

test('the native shield executor can finish during movement before setup opens',async()=>{
 const f=fixture(),enemy=armEnemy(f),m=await original(f);f.actor.attributes.shield.raised=false;
 await f.run(m);assert.equal(f.requests.length,0);
 f.actor.attributes.shield.raised=true;await strike(f,m,enemy.target);assert.equal(enemy.calls.length,1);
});

test('missing upstream shield leaves the original card available after manual resolution',async()=>{
 const f=fixture(),enemy=armEnemy(f),m=await original(f);f.actor.attributes.shield.raised=false;
 f.actor.createEmbeddedDocuments=()=>assert.fail('native shield effect must not be replaced');
 const result=await f.run(m);assert.match(result.result,/举盾效果/);assert.equal(receipt(m).status,'awaiting-target');assert.equal(f.requests.length,0);assert.equal(enemy.calls.length,0);
 await f.run(m);const args={nonce:receipt(m).nonce,targetUuid:enemy.target.uuid};
 const pending=await f.provider.continueUsage(m,f.user,args);assert.match(pending.result,/举盾效果/);assert.equal(f.requests.length,0);f.actor.attributes.shield.raised=true;
 await f.provider.continueUsage(m,f.user,args);assert.equal(enemy.calls.length,1);assert.equal(f.actor.flags[MODULE_ID].defensiveAdvanceUses.length,1);
});

test('native shield synchronization resumes from its actor update and releases all temporary listeners',async()=>{
 const f=fixture({shieldSyncTimeoutMs:1000}),enemy=armEnemy(f),m=await original(f);f.actor.attributes.shield.raised=false;
 await f.run(m);const run=strike(f,m,enemy.target);await new Promise(resolve=>setImmediate(resolve));assert.equal(enemy.calls.length,0);assert.equal(f.requests.length,0);
 assert.equal(f.hooks.get('updateActor')?.size,1);f.actor.attributes.shield.raised=true;await f.Hooks.emit('updateActor',f.actor,{});await run;
 assert.equal(enemy.calls.length,1);for(const name of ['updateActor','createItem','updateItem'])assert.equal(f.hooks.get(name)?.size,0);
});

test('distance, walls, missing land speed and movement after Use do not change the chosen native target or MAP',async()=>{
 let f,enemy;f=fixture({choose:async request=>{
  f.actor.system.movement.speeds.land.value=0;f.token.x=10000;f.token.elevation=40;
  enemy.target.x=90000;f.game.user.targets=new Set([{document:{uuid:'Scene.s.Token.other'}}]);
  return {...firstChoice(request),map:2};
 }});
 enemy=armEnemy(f);enemy.addWeapon('axe','Axe');f.token.object.checkCollision=()=>assert.fail('wall adjudication belongs to GM');f.token.object.distanceTo=()=>assert.fail('distance adjudication belongs to GM');f.actor.getReach=()=>assert.fail('reach adjudication belongs to GM');
 const m=await original(f);f.token.x=500;f.actor.hasCondition=name=>['immobilized','restrained'].includes(name);await f.run(m);await strike(f,m,enemy.target);
 assert.equal(enemy.calls.length,1);assert.equal(enemy.calls[0].target,enemy.target.object);assert.equal(enemy.calls[0].map,2);assert.deepEqual(f.game.messages.get('attack').flags.pf2e.context.target,{actor:'Actor.e',token:'Scene.s.Token.enemy'});
});

test('relinked target actor during weapon or MAP selection cannot inherit the chosen target binding',async()=>{
 let enemy;const f=fixture({choose:async request=>{
  enemy.target.actor={id:'replacement',uuid:'Actor.replacement',alliance:'opposition'};return firstChoice(request);
 }});enemy=armEnemy(f);enemy.addWeapon('axe','Axe');const m=await original(f);await f.run(m);
 await assert.rejects(strike(f,m,enemy.target),/目标|近战打击/);assert.equal(enemy.calls.length,0);
});

test('the GM resolves only the submitted target and never scans the scene or reads GM targets',async()=>{
 const f=fixture(),enemy=armEnemy(f),m=await original(f);Object.defineProperty(f.user,'targets',{get:()=>assert.fail('do not read GM targets after Use')});f.scene.tokens.values=()=>assert.fail('do not enumerate scene targets');
 await f.run(m);await strike(f,m,enemy.target);assert.equal(enemy.calls.length,1);assert.equal(receipt(m).targetUuid,'Scene.s.Token.enemy');assert.equal(receipt(m).targetActorUuid,'Actor.e');
});

test('missing, multiple, malformed or stale original targets leave the original card waiting without borrowing GM targets',async()=>{
 for(const targets of [undefined,[],['Scene.s.Token.enemy','Scene.s.Token.other'],['invalid-target'],['Scene.s.Token.deleted']]){
  const f=fixture(),enemy=armEnemy(f),m=await original(f);m.flags[MODULE_ID].usageInput.targetUuids=targets;
  const result=await f.run(m);assert.match(result.result,/移动结束后.*T/);assert.equal(receipt(m).status,'awaiting-target');assert.equal(receipt(m).cost,2);assert.equal(enemy.calls.length,0);assert.equal(f.requests.length,0);
  await f.run(m);assert.equal(f.actor.flags[MODULE_ID].defensiveAdvanceUses.length,1);
 }
});

test('a target resolver cannot substitute another live Token for the original Use UUID',async()=>{
 const f=fixture(),enemy=armEnemy(f),m=await original(f);m.flags[MODULE_ID].usageInput.targetUuids=['Scene.s.Token.different'];f.documents.set('Scene.s.Token.different',enemy.target);
 await f.run(m);assert.equal(enemy.calls.length,0);assert.equal(f.requests.length,0);assert.equal(receipt(m).targetUuid,null);
});

test('GM migration while resolving the original target cannot write a new activity charge',async()=>{
 const f=fixture(),enemy=armEnemy(f),m=await original(f),get=f.documents.get;f.documents.get=function(uuid){const result=get.call(this,uuid);if(uuid===enemy.target.uuid)f.game.users.activeGM={id:'replacement',isGM:true};return result};
 await assert.rejects(f.run(m),/主GM/);assert.equal(f.actor.flags[MODULE_ID]?.defensiveAdvanceUses,undefined);assert.equal(receipt(m),undefined);assert.equal(enemy.calls.length,0);
});

test('the original player executes the bound native Strike and a duplicate owner RPC cannot roll twice',async()=>{
 const f=fixture({choose:()=>assert.fail('the GM must not choose the player’s MAP')}),enemy=armEnemy(f),player={id:'player',active:true,isGM:false};f.game.users.set(player.id,player);f.actor.testUserPermission=user=>user===f.user||user===player;f.nativeUser=player;
 enemy.target.name='隐藏名称';f.game.pf2e={settings:{tokens:{nameVisibility:true}}};
 const ownerGame={...f.game,user:player},ownerRpc=new Map(),ownerProvider=createDefensiveAdvance({game:ownerGame,fromUuid:async uuid=>f.documents.get(uuid),showSetup:request=>{assert.equal(request.target,'目标');return firstChoice(request)},startupCompatibility:{status:'ready'}});
 ownerProvider.register({Hooks:f.Hooks,socket:{register:(name,fn)=>ownerRpc.set(name,fn)}});
 const m=await original(f);m.author=player;const requests=[];f.socket.executeAsUser=async(name,userId,payload)=>{
  requests.push(name);assert.equal(userId,'player');const handler=ownerRpc.get(name),sender={socketdata:{userId:f.user.id}};
  const result=await handler.call(sender,payload);assert.equal(result.ok,true);
  if(name==='defensive-advance:strike'){const duplicate=await handler.call(sender,payload);assert.equal(duplicate.ok,false);assert.match(duplicate.error,/已经进入/);}
  return result;
 };
 await f.provider.executeUsage({actor:f.actor,item:f.item,message:m,user:player,action:'defensive-advance'});assert.deepEqual(requests,[]);
 await strike(f,m,enemy.target,player);assert.deepEqual(requests,['defensive-advance:setup','defensive-advance:strike']);
 assert.equal(enemy.calls.length,1);assert.equal(f.game.messages.get('attack').author,player);assert.equal(receipt(m).userId,'player');assert.equal(receipt(m).status,'done');
});

test('the setup title uses the operator’s current sight and card access, even for an owner',async()=>{
 for(const mode of ['seen','lost','owner','private','unnamed','blind','message','content','missing','gm']){
  const f=fixture({choose:()=>null}),enemy=armEnemy(f),t=enemy.target;
  const reader=mode==='gm'?f.user:{id:'player',active:true,isGM:false};
  f.game.users.set(reader.id,reader);f.game.pf2e={settings:{tokens:{nameVisibility:true}}};
  f.actor.testUserPermission=u=>u===reader||u===f.user;
  t.name=mode==='unnamed'?'':'守卫';t.playersCanSeeName=mode!=='private';
  t.actor.name='非公开角色名';t.actor.testUserPermission=u=>mode==='owner'&&u===reader;
  t.object.isVisible=true;
  const m=await original(f);m.author=reader;
  await f.provider.executeUsage({actor:f.actor,item:f.item,message:m,user:reader,action:'defensive-advance'});
  assert.equal(receipt(m).targetUuid,t.uuid);
  if(['lost','owner','gm'].includes(mode))t.object.isVisible=false;
  if(mode==='blind')m.blind=true;
  if(mode==='content')m.isContentVisible=false;
  if(mode==='message')m.visible=false;
  if(mode==='missing'){
   t.object=null;
   await assert.rejects(strike(f,m,t,reader),/敌方目标/);
   assert.equal(f.requests.length,0);
   continue;
  }
  if(!reader.isGM){
   const rpc=new Map(),provider=createDefensiveAdvance({game:{...f.game,user:reader},fromUuid:async uuid=>f.documents.get(uuid),
    showSetup:async request=>{f.requests.push(request);return null}});
   provider.register({Hooks:f.Hooks,socket:{register:(name,fn)=>rpc.set(name,fn)}});
   f.socket.executeAsUser=(name,id,payload)=>rpc.get(name).call({socketdata:{userId:f.user.id}},payload);
  }
  await strike(f,m,t,reader);
  assert.equal(f.requests[0].target,['seen','gm'].includes(mode)?'守卫':'目标',mode);
  assert.doesNotMatch(JSON.stringify(m.flags),/守卫|非公开角色名/);
  assert.equal(enemy.calls.length,0);
 }
});

test('an invisible card and a player’s blind card do not offer a continuation',async()=>{
 const f=fixture();armEnemy(f);
 const m=await original(f);await f.run(m);
 const user={id:'owner',isGM:false};f.game.user=user;receipt(m).userId=user.id;
 for(const hidden of [{visible:false},{isContentVisible:false},{blind:true}]){
  const root={ownerDocument:{createElement(){assert.fail('invisible continuation')}},querySelector(){return null},append(){}};
  await f.Hooks.emit('renderChatMessageHTML',{...m,...hidden},root);
 }
});

test('display and previous flourish cannot enter continuation',async()=>{
 for(const mode of ['display','flourish']){const f=fixture(),m=await original(f);
  if(mode==='display'){m.flags[MODULE_ID].usageInput.actualUse=false;m.flags.pf2e.origin.rollOptions=[]}
  if(mode==='flourish')f.game.messages.set('earlier',{id:'earlier',speaker:{actor:'a'},flags:{pf2e:{origin:{rollOptions:[USE_ACTION_OPTION,'origin:item:trait:flourish']}},[MODULE_ID]:{defensiveAdvanceObservedTurn:'real:2:0'}}});
  await assert.rejects(f.run(m));assert.equal(f.requests.length,0);assert.deepEqual(f.movementCalls,[]);
 }
});

test('source, owner, original Use, turn or GM changes during continuation cannot start the committed Strike',async()=>{
 for(const mode of ['source','owner','message','turn','gm']){let f;f=fixture({choose:async request=>{
   if(mode==='source')f.item.sourceId='Compendium.other.Item.changed';
   if(mode==='owner')f.actor.testUserPermission=()=>false;
   if(mode==='message')f.game.messages.set('original',{id:'original'});
   if(mode==='turn')f.combat.turn=1;
   if(mode==='gm')f.game.users.activeGM={id:'replacement',isGM:true};
  return firstChoice(request);
 }});
 const enemy=armEnemy(f);enemy.addWeapon('axe','Axe');const m=await original(f);await f.run(m);await assert.rejects(strike(f,m,enemy.target));assert.equal(enemy.calls.length,0);assert.equal(f.actor.flags[MODULE_ID].defensiveAdvanceUses.length,1);assert.equal(f.actor.flags[MODULE_ID].defensiveAdvanceUses[0].cost,2);
 }
});

test('the original card strikes the enemy selected at click time once, even with a different Use target',async()=>{
 const f=fixture(),enemy=armEnemy(f);const m=await original(f);
 const target={...enemy.target,id:'second',uuid:'Scene.s.Token.second',name:'城门守卫',actor:{uuid:'Actor.second',alliance:'opposition'}};
 target.object={document:target};f.scene.tokens.set(target.id,target);f.documents.set(target.uuid,target);
 await f.run(m);assert.equal(enemy.calls.length,0);assert.equal(f.requests.length,0);
 m.flags[MODULE_ID].usage={status:'waiting',action:'defensive-advance',userId:f.user.id};
 const node=()=>({children:[],append(child){this.children.push(child)},addEventListener(_event,callback){this.click=callback}});
 const root={...node(),ownerDocument:{createElement:node},querySelector(){return null}};
 await f.Hooks.emit('renderChatMessageHTML',m,root);
 const attack=root.children[0].children[0];assert.match(attack.textContent,/所选目标/);
 f.user.targets.clear();await attack.click();assert.equal(enemy.calls.length,0);assert.equal(f.requests.length,0);
 f.token.x=100;f.user.targets.add(target.object);await Promise.all([attack.click(),attack.click()]);
 assert.equal(f.requests[0].target,target.name);assert.equal(enemy.calls.length,1);assert.equal(enemy.calls[0].target,target.object);
 assert.equal(receipt(m).targetActorUuid,target.actor.uuid);assert.equal(receipt(m).status,'done');
 assert.equal(m.flags[MODULE_ID].usage.status,'done');assert.equal(f.actor.flags[MODULE_ID].defensiveAdvanceUses.length,1);
});

test('deferred selection rejects another owner, another turn, a copied charge, and an invalid target',async()=>{
 for(const mode of ['author','turn','nonce','target']){
  const f=fixture(),enemy=armEnemy(f);f.user.targets.clear();const m=await original(f);await f.run(m);
  const other={id:'other',active:true};f.game.users.set(other.id,other);f.actor.testUserPermission=()=>true;
  if(mode==='turn')f.combat.turn=1;
  const args={nonce:mode==='nonce'?'copied':receipt(m).nonce,targetUuid:mode==='target'?f.token.uuid:enemy.target.uuid};
  await assert.rejects(f.provider.continueUsage(m,mode==='author'?other:f.user,args));
  assert.equal(enemy.calls.length,0);assert.equal(receipt(m).status,'awaiting-target');assert.equal(f.actor.flags[MODULE_ID].defensiveAdvanceUses.length,1);
 }
});

test('the user can skip directly on a deferred card while preserving its two actions',async()=>{
 const f=fixture(),enemy=armEnemy(f);f.user.targets.clear();const m=await original(f);await f.run(m);
 m.flags[MODULE_ID].usage={status:'waiting'};
 await f.provider.continueUsage(m,f.user,{nonce:receipt(m).nonce,skip:true});
 checkCancelled(m);
 assert.equal(receipt(m).status,'cancelled');assert.equal(m.flags[MODULE_ID].usage.status,'cancelled');assert.equal(f.requests.length,0);assert.equal(enemy.calls.length,0);
 assert.equal(f.actor.flags[MODULE_ID].defensiveAdvanceUses[0].cost,2);
});

test('without Patreon the original activity raises the shield with its PF2e effect once, including when no attack was selected',async()=>{
 const f=fixture({startup:'unavailable'}),enemy=armEnemy(f);f.game.modules.delete('patreon-v3');f.user.targets.clear();f.actor.attributes.shield.raised=false;
 const m=await original(f),source={type:'effect',uuid:RAISED_SHIELD_SOURCE,toObject:()=>({_id:'packId',type:'effect',name:'Raise a Shield'})};f.documents.set(source.uuid,source);
 const created=[];f.actor.createEmbeddedDocuments=async(kind,rows)=>{assert.equal(kind,'Item');created.push(...rows);f.actor.attributes.shield.raised=true};
 await f.run(m);await f.run(m);assert.deepEqual(created,[{type:'effect',name:'Raise a Shield'}]);
 await f.provider.continueUsage(m,f.user,{nonce:receipt(m).nonce,targetUuid:enemy.target.uuid});assert.equal(created.length,1);assert.equal(enemy.calls.length,1);
});

test('an unverified optional handler can supply a real shield without replacing it or blocking the Strike',async()=>{
 const f=fixture({startup:'requires-reload'}),enemy=armEnemy(f),m=await original(f);
 f.actor.createEmbeddedDocuments=()=>assert.fail('the existing raised shield must be reused');
 await f.run(m);await strike(f,m,enemy.target);assert.equal(enemy.calls.length,1);
});

test('an unverified action tracker leaves the included attack for manual resolution and preserves the flourish',async()=>{
 const f=fixture(),enemy=armEnemy(f),m=await original(f);f.game.modules.set('pf2e-auto-action-tracker',{active:true});
 const result=await f.run(m);assert.match(result.result,/动作追踪器/);assert.equal(result.status,'waiting');assert.equal(receipt(m).status,'manual');assert.equal(enemy.calls.length,0);assert.equal(f.requests.length,0);assert.equal(f.actor.flags[MODULE_ID].defensiveAdvanceUses.length,1);
});

test('unrelated cards skip token and turn lookup when the feature is disabled, absent or irrelevant',async()=>{
 for(const mode of ['off','absent','unrelated']){
  const f=fixture(),m=f.message('other');m.flags.pf2e.origin.uuid='Compendium.pf2e.actionspf2e.Item.other';
  if(mode==='off')f.game.world.id='sog';
  if(mode==='absent')f.actor.items.delete(f.item.id);
  if(mode==='unrelated')m.flags.pf2e.origin.rollOptions=[USE_ACTION_OPTION];
  f.game.scenes.get=()=>assert.fail('no token or encounter lookup for an unrelated use');
  await f.Hooks.emit('preCreateChatMessage',m);
  assert.equal(m.flags[MODULE_ID].defensiveAdvanceObservedTurn,undefined);
 }
});

test('a character with Defensive Advance still records a different native flourish in this turn',async()=>{
 const f=fixture(),other=f.message('other');
 other.flags.pf2e.origin.uuid='Compendium.pf2e.actionspf2e.Item.other';
 await f.Hooks.emit('preCreateChatMessage',other);
 assert.equal(other.flags[MODULE_ID].defensiveAdvanceObservedTurn,'real:2:0');
 const m=await original(f);await assert.rejects(f.run(m),/华丽/);
 assert.equal(f.actor.flags[MODULE_ID]?.defensiveAdvanceUses,undefined);assert.equal(f.requests.length,0);
});
