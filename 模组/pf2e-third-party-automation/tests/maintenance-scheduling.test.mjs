import test from 'node:test';
import assert from 'node:assert/strict';
import {createPartyAutomation,guardianActive,PARTY_SOURCES} from '../scripts/party-automation.mjs';
import {WAVE_SOURCE} from '../scripts/av-wave-repair.mjs';
import {createAvAutomation,AV_SOURCES} from '../scripts/av-automation.mjs';
import {createDirtyMaintenance} from '../scripts/maintenance-events.mjs';
const ID='pf2e-third-party-automation';
const flush=()=>new Promise(resolve=>setImmediate(resolve));
test('dirty maintenance merges selected actors and lets a global request cover them',async()=>{
 const scopes=[],maintenance=createDirtyMaintenance({enabled:()=>true,run:scope=>scopes.push(scope),onError:assert.fail});
 await Promise.all([maintenance.request('first'),maintenance.request('second')]);assert.deepEqual([...scopes[0]],['first','second']);
 await Promise.all([maintenance.request('first'),maintenance.request(),maintenance.request('second')]);assert.equal(scopes[1],null);
 maintenance.dispose();
});
function fixture(t,kind){
 const previous=globalThis.canvas;t.after(()=>{globalThis.canvas=previous});globalThis.canvas={scene:{tokens:new Map()}};
 const callbacks=new Map(),Hooks={on(name,fn){const list=callbacks.get(name)??[];list.push(fn);callbacks.set(name,list);return fn},off(name,fn){callbacks.set(name,(callbacks.get(name)??[]).filter(x=>x!==fn))}};
 const emit=(name,...args)=>Promise.all((callbacks.get(name)??[]).map(fn=>fn(...args)));
 const gm={id:'gm'},users=Object.assign(new Map([['gm',gm]]),{activeGM:gm});let reads=0;
 const items=new Map([['ordinary',{id:'ordinary',type:'feat',sourceId:'custom',flags:{},system:{rules:[]}}]]),nativeValues=items.values.bind(items);items.values=()=>{reads++;return nativeValues()};
 const actor={id:'actor',uuid:'Actor.actor',type:'character',items,flags:{},getActiveTokens:()=>[]};
 const game={user:gm,users,actors:new Map([[actor.id,actor]]),scenes:new Map(),time:{worldTime:100},messages:new Map(),combat:null};
 const castEvents={addMatcher(){},addCapture(){},register(){return ()=>{}},addActorUpdateMiddleware(){return ()=>{}}};
 const docs=new Map(),provider=(kind==='party'?createPartyAutomation:createAvAutomation)({game,castEvents,fromUuid:async uuid=>docs.get(uuid),onError:assert.fail});
 const cleanup=provider.register({Hooks});t.after(cleanup);
 return {game,actor,items,emit,cleanup,callbacks,docs,provider,reads:()=>reads,async afterStartup(){await flush();reads=0}};
}
for(const kind of ['av','party']){
 test(`${kind} rechecks the bound synthetic actor after its repair is queued`,async t=>{
  const f=fixture(t,kind);await f.afterStartup();
  const scene=globalThis.canvas.scene;scene.id='s';f.game.scenes.set(scene.id,scene);
  const token={id:'t',parent:scene,actorLink:false};scene.tokens.set(token.id,token);
  const bind=()=>{
   const actor={id:'a',uuid:'Scene.s.Token.t.Actor.a',isToken:true,token,items:new Map()},item=legacyRuleItem(kind,actor);
   actor.items.set(item.id,item);token.actor=actor;return {actor,item};
  };
  const first=bind();let entered,release;const atWrite=new Promise(resolve=>entered=resolve),blocked=new Promise(resolve=>release=resolve);
  first.item.update=async()=>{entered();await blocked};
  const hold=f.emit('updateItem',first.item,{'system.rules':first.item.system.rules});await atWrite;
  const queued=f.emit('updateToken',token,{actorLink:false});await flush();
  const abandoned=legacyRuleItem(kind,first.actor);first.actor.items.set(abandoned.id,abandoned);
  const current=bind(),rebound=f.emit('updateToken',token,{actorId:'a'});release();
  await Promise.all([hold,queued,rebound]);assert.equal(abandoned.writes,0);assert.equal(current.item.writes,1);
 });
 test(`${kind} repairs imported world actors and token inventories in its own scene scope`,async t=>{
  const f=fixture(t,kind);await f.afterStartup();
  const make=(id)=>{const actor={id,uuid:'Actor.'+id,items:new Map()},item=legacyRuleItem(kind,actor);actor.items.set(item.id,item);return {actor,item}};
  const world=make('imported');f.game.actors.set(world.actor.id,world.actor);
  await f.emit('createActor',world.actor);assert.equal(world.item.writes,1);
  const restore=legacyRuleItem(kind,world.actor);world.actor.items.set(restore.id,restore);
  await f.emit('updateActor',world.actor,{items:[{_id:restore.id}]});assert.equal(restore.writes,1);
  const present=globalThis.canvas.scene;present.id='current';f.game.scenes.set(present.id,present);
  const other={id:'off',tokens:new Map()};f.game.scenes.set(other.id,other);
  for(const scene of [present,other]){
   const token={id:'t',parent:scene,actorLink:false};scene.tokens.set(token.id,token);
   const bind=()=>{const row=make('base');Object.assign(row.actor,{uuid:'Scene.'+scene.id+'.Token.t.Actor.base',isToken:true,token});token.actor=row.actor;return row};
   const expected=kind==='av'||scene===present?1:0;
   for(const [event,document,changes]of [['createToken',token],['updateToken',token,{actorId:'base',actorLink:false}],
    ['updateToken',token,{delta:{items:[{_id:'legacy'}]}}],['updateToken',token,{'delta.items':[]}],
    ['updateToken',token,{delta:null}],['createScene',scene],['updateScene',scene,{tokens:[{_id:'t',delta:{items:[]}}]}]]){
    const row=bind();await f.emit(event,document,changes);assert.equal(row.item.writes,expected,event+' '+scene.id);
   }
   const row=bind();await f.emit('updateActor',row.actor,{'items.legacy.system.rules':row.item.system.rules});assert.equal(row.item.writes,expected,'synthetic updateActor');
  }
  assert.equal(f.reads(),0,'unrelated world actor was scanned');
 });
 test(`${kind} ignores movement, appearance, hit points and compendium imports`,async t=>{
  const f=fixture(t,kind);await f.afterStartup();const scene=globalThis.canvas.scene;scene.id='s';f.game.scenes.set(scene.id,scene);
  const token={id:'t',parent:scene,get actor(){return assert.fail('read token actor for unrelated change')}};scene.tokens.set(token.id,token);
  for(const changes of [{x:25,y:50},{rotation:90},{texture:{src:'portrait.webp'}},{delta:{system:{attributes:{hp:{value:5}}}}}])await f.emit('updateToken',token,changes);
  await f.emit('updateActor',f.actor,{'system.attributes.hp.value':4});
  await f.emit('updateScene',scene,{tokens:[{_id:'t',rotation:45}]});
  const packed={id:f.actor.id,uuid:'Compendium.example.Actor.'+f.actor.id,items:f.items};
  await f.emit('createActor',packed);await f.emit('updateActor',packed,{items:[]});
  assert.equal(f.reads(),0);
 });
}
test('Party keeps a renewed clue cooldown or new GM authority during a frequency write',async t=>{
 const f=fixture(t,'party');await f.afterStartup();const actor=f.actor,flag={clueUntil:10};
 actor.flags[ID]={party:flag};let cleared=0;actor.update=async()=>cleared++;
 const clue={sourceId:PARTY_SOURCES.clue,system:{frequency:{max:1}},update:async()=>{flag.clueUntil=700}};
 actor.itemTypes={effect:[],action:[clue]};
 await f.emit('updateWorldTime');assert.equal(cleared,0);assert.equal(flag.clueUntil,700);
 flag.clueUntil=10;clue.update=async()=>{f.game.users.activeGM={id:'next'}};
 await f.emit('updateWorldTime');assert.equal(cleared,0);
});
test('Party restores a due clue on an actor with no effects',async t=>{
 const f=fixture(t,'party');await f.afterStartup();const writes=[];
 const clue={id:'clue',type:'action',sourceId:PARTY_SOURCES.clue,system:{frequency:{value:0,max:1}},update:async change=>writes.push(change)};
 f.items.set(clue.id,clue);f.actor.itemTypes={effect:[],action:[clue]};f.actor.flags[ID]={party:{clueUntil:0}};
 f.actor.update=async change=>writes.push(change);
 f.game.time.worldTime=-1;await f.emit('updateWorldTime');assert.deepEqual(writes,[]);
 f.game.time.worldTime=0;await f.emit('updateWorldTime');
 assert.deepEqual(writes,[{'system.frequency.value':1},{[`flags.${ID}.party.-=clueUntil`]:null}]);assert.equal(f.reads(),0);
});
test('Party guardian time checks the live shield, feat and adjacency of its recorded tokens',async t=>{
 const f=fixture(t,'party');await f.afterStartup();
 const scene={grid:{type:1}},feat={sourceId:PARTY_SOURCES.guardian},sourceActor={attributes:{shield:{itemId:'shield',raised:true}},itemTypes:{feat:[feat]},items:{values:()=>assert.fail('read full guardian inventory')}};
 let adjacent=true;const source={parent:scene,actor:sourceActor,object:{isAdjacentTo:()=>adjacent}},target={parent:scene,actor:f.actor,object:{}};
 f.docs.set('source',source);f.docs.set('target',target);
 const state={kind:'guardian',sourceToken:'source',targetToken:'target',shieldId:'shield'};
 let deleted=0;const effect={id:'guardian',type:'effect',flags:{[ID]:{party:state}},delete:async()=>deleted++};
 f.items.set(effect.id,effect);f.actor.itemTypes={effect:[effect]};
 await f.emit('updateWorldTime');assert.equal(deleted,0);
 adjacent=false;await f.emit('updateCombat',{},{round:2});assert.equal(deleted,1);
});
for(const kind of ['av','party']){
 test(`${kind} reads the replacement effect bucket and rule document after the actor queue`,async t=>{
  const f=fixture(t,kind);await f.afterStartup();const actor=f.actor;
  let entered,release;const atWrite=new Promise(resolve=>entered=resolve),blocked=new Promise(resolve=>release=resolve);
  const old=legacyRuleItem(kind,actor);f.items.set(old.id,old);
  old.update=async()=>{entered();await blocked};
  const first=f.emit('updateItem',old,{'system.rules':old.system.rules});await atWrite;
  const changed=f.emit('updateItem',old,{'system.rules':old.system.rules});
  actor.itemTypes={effect:[]};const tick=f.emit('updateWorldTime');await flush();
  const replacement=legacyRuleItem(kind,actor);f.items.set(old.id,replacement);
  const deletions=[],state={kind:'anoint',expiresAt:1};
  const effect={id:'late',type:'effect',flags:{[ID]:{[kind]:state}},delete:async()=>deletions.push('late')};
  f.items.set(effect.id,effect);actor.itemTypes={effect:[effect]};actor.deleteEmbeddedDocuments=async(_type,ids)=>deletions.push(...ids);
  release();await Promise.all([first,changed,tick]);assert.equal(replacement.writes,1);assert.deepEqual(deletions,['late']);
 });
}
function legacyRuleItem(kind,actor){
 const known=kind==='party';
 const rules=known?[{key:'TokenMark',slug:'known-weakness'},{key:'FlatModifier',predicate:['target:mark:known-weaknesses']}]
  :[{key:'DamageAlteration',mode:'override',property:'damage-type',slug:'base',selectors:['spell-damage'],value:'{item|flags.system.rulesSelections.conservationOfEnergy}',predicate:[{or:['arctic-rift','breathe-fire','blazing-bolt','falling-star','fireball','frostbite','frozen-fog','ice-storm','ignition','volcanic-eruption'].map(s=>'item:slug:'+s)}]}];
 return {id:'legacy',actor,type:known?'effect':'feat',_stats:{compendiumSource:known?PARTY_SOURCES.knownEffect:WAVE_SOURCE},flags:{},system:{rules},writes:0,
  async update(change){this.writes++;this.system.rules=change['system.rules']}};
}
for(const kind of ['party','av']){
 test(`${kind} repairs legacy rules at startup, handoff, item changes and explicit maintenance`,async t=>{
  const f=fixture(t,kind),actor=f.actor,add=()=>{
   const item=legacyRuleItem(kind,actor);f.items.set(item.id,item);actor.itemTypes={effect:kind==='party'?[item]:[]};return item;
  };
  const startup=add();await flush();assert.equal(startup.writes,1);
  const pending=add();await f.emit('updateWorldTime');await f.emit('updateCombat',{},{turn:1});assert.equal(pending.writes,0);
  await f.provider.maintain(actor);assert.equal(pending.writes,1);
  for(const event of ['createItem','updateItem']){
   const item=add();await f.emit(event,item,{'system.rules':item.system.rules});assert.equal(item.writes,1,event);
  }
  const handoff=add(),next={id:'next'};f.game.user=next;f.game.users.activeGM=next;await f.emit('userConnected',next,true);assert.equal(handoff.writes,1);
 });
}
test('AV time and turn inspect effects on world, inactive-scene and encounter actors',async t=>{
 const f=fixture(t,'av');await flush();
 const scene={id:'off',tokens:new Map()},token={id:'a',parent:scene,hidden:true,actorLink:false,actorId:f.actor.id};
 const actors=[f.actor,{id:'a',uuid:'Scene.off.Token.a.Actor.a',isToken:true,token},{id:'combat-only',uuid:'Actor.combat-only'}];
 token.actor=actors[1];scene.tokens.set(token.id,token);f.game.scenes.set(scene.id,scene);
 f.game.combat={combatants:[{actor:actors[2]}]};
 const expired=[];
 for(const actor of actors){
  const effect={id:'old',type:'effect',flags:{[ID]:{av:{kind:'wheel',expiresAt:1}}}};
  actor.items=new Map([[effect.id,effect]]);
  actor.itemTypes={effect:[effect]};
  actor.items.values=()=>assert.fail('read full AV inventory');
  actor.deleteEmbeddedDocuments=async(_type,ids)=>expired.push([actor.uuid,...ids]);
 }
 // The unlinked Token stores its effect in its delta, as Foundry does.
 token._source={delta:{items:[...actors[1].itemTypes.effect]}};
 for(const [event,args]of [['updateWorldTime',[]],['updateCombat',[{},{turn:1}]]]){
  expired.length=0;await f.emit(event,...args);
  assert.deepEqual(expired,actors.map(a=>[a.uuid,'old']));
 }
});
test('Party time and turn inspect world and current canvas effects only',async t=>{
 const f=fixture(t,'party');await flush();
 const sceneActor={uuid:'Scene.current.Token.a.Actor.a'},other={uuid:'Actor.other'};
 globalThis.canvas.scene.tokens.set('current',{actor:sceneActor});
 f.game.scenes.set('off',{tokens:[{actor:other}]});f.game.combat={combatants:[{actor:other}]};
 const deleted=[];
 for(const actor of [f.actor,sceneActor,other]){
  const effect={id:'old',type:'effect',flags:{[ID]:{party:{kind:'anoint',expiresAt:1}}},delete:async()=>deleted.push(actor.uuid)};
  actor.items=new Map([[effect.id,effect]]);actor.itemTypes={effect:[effect]};
  actor.items.values=()=>assert.fail('read full Party inventory');
 }
 for(const [event,args]of [['updateWorldTime',[]],['updateCombat',[{},{round:2}]]]){
  deleted.length=0;await f.emit(event,...args);assert.deepEqual(deleted,[f.actor.uuid,sceneActor.uuid]);
 }
});
test('AV checks the original caster when Unleash Psyche expires without being deleted',async t=>{
 const f=fixture(t,'av');await flush();
 const psyche={id:'old-psyche',type:'effect',slug:'effect-unleash-psyche',get isExpired(){return f.game.time.worldTime>=120}};
 const caster={uuid:'Actor.caster',items:{values:()=>assert.fail('read full caster inventory')},itemTypes:{effect:[psyche]}};
 const effect={id:'save',type:'effect',flags:{[ID]:{av:{kind:'restore-save',casterUuid:caster.uuid,psycheId:psyche.id,expiresAt:700}}}};
 f.items.set(effect.id,effect);f.actor.itemTypes={effect:[effect]};
 const removed=[];f.actor.deleteEmbeddedDocuments=async(_type,ids)=>removed.push(...ids);
 f.docs.set(caster.uuid,caster);
 await f.emit('updateWorldTime');assert.deepEqual(removed,[]);
 f.game.time.worldTime=121;await f.emit('updateWorldTime');assert.deepEqual(removed,['save']);
});
test('AV preserves a legacy claim before removing its expired dynamic shield',async t=>{
 const f=fixture(t,'av');await flush();const actor=f.actor,uuid=actor.uuid+'.Item.shield';
 const claim={actorUuid:actor.uuid,tokenUuid:'Scene.s.Token.t',effectUuid:uuid,effectId:'shield',messageId:'damage',rollIndex:0,nonce:'old-shield-claim',userId:'gm',state:'claimed'};
 const effect={id:'shield',uuid,type:'effect',flags:{[ID]:{av:{kind:'shield',claim,expiresAt:1}}}};
 f.items.set(effect.id,effect);actor.itemTypes={effect:[effect]};
 const writes=[];actor.update=async change=>writes.push(change);actor.deleteEmbeddedDocuments=async(_type,ids)=>writes.push(ids);
 await f.emit('updateWorldTime');assert.equal(writes[0][`flags.${ID}.av.shieldClaims.old-shield-claim`].state,'uncertain');
 assert.deepEqual(writes[1],['shield']);
});
test('guardian validity uses live shield state without canvas geometry',()=>{
 const source={actor:{attributes:{shield:{raised:true,broken:false,destroyed:false}}}},target={actor:{uuid:'Actor.ally'}};
 assert.equal(guardianActive(source,target),true);
 source.actor.attributes.shield.raised=false;assert.equal(guardianActive(source,target),false);
});
test('AV restore settles a recorded ally without canvas geometry',async t=>{
 const f=fixture(t,'av'),actor=f.actor;actor.level=1;actor.testUserPermission=()=>true;actor.isAllyOf=()=>true;
 actor.flags[ID]={av:{}};actor.update=async change=>{if(change[`flags.${ID}.av.receipts`])actor.flags[ID].av.receipts=change[`flags.${ID}.av.receipts`]};
 const restore={id:'restore',uuid:'Actor.actor.Item.restore',type:'action',sourceId:AV_SOURCES.restore,actor,system:{rules:[]}};
 f.items.set('psyche',{id:'psyche',type:'effect',slug:'unleash-psyche',system:{rules:[]}});f.items.set(restore.id,restore);
 let healed=0;const target={uuid:'Actor.ally',items:new Map(),async createEmbeddedDocuments(_type,data){return data.map((d,i)=>({...d,id:String(i)}))},async applyDamage({damage}){healed-=damage}};
 const token={uuid:'Scene.scene.Token.ally',actor:target},provider=createAvAutomation({game:f.game,castEvents:{addMatcher(){},addCapture(){}},fromUuid:async()=>token,choose:async()=> 'healing'});
 const message={id:'restore-message',flags:{[ID]:{usageInput:{targetUuids:[token.uuid]}}},async update(changes){this.flags[ID].avRestore=changes[`flags.${ID}.avRestore`]}};
 await provider.executeUsage({actor,item:restore,message,user:f.game.user,action:'av:restore'});
 assert.equal(healed,4);
});
test('closing the AV restore choice leaves no claim, immunity or healing',async t=>{
 const f=fixture(t,'av'),actor=f.actor;actor.level=1;actor.testUserPermission=()=>true;actor.isAllyOf=()=>true;
 actor.flags[ID]={av:{}};actor.update=async change=>{if(change[`flags.${ID}.av.receipts`])actor.flags[ID].av.receipts=change[`flags.${ID}.av.receipts`]};
 const restore={id:'restore',uuid:'Actor.actor.Item.restore',type:'action',sourceId:AV_SOURCES.restore,actor,system:{rules:[]}};
 f.items.set('psyche',{id:'psyche',type:'effect',slug:'unleash-psyche',system:{rules:[]}});f.items.set(restore.id,restore);
 let healed=0,created=0;const asked=[],target={uuid:'Actor.ally',items:new Map(),async createEmbeddedDocuments(_type,data){created+=data.length;return data.map((d,i)=>({...d,id:String(i)}))},async applyDamage({damage}){healed-=damage}};
 const token={uuid:'Scene.scene.Token.ally',actor:target},provider=createAvAutomation({game:f.game,castEvents:{addMatcher(){},addCapture(){}},fromUuid:async()=>token,choose:async request=>{asked.push([request.title,request.prompt]);return null;}});
 const message={id:'restore-message',flags:{[ID]:{usageInput:{targetUuids:[token.uuid]}}},async update(changes){this.flags[ID].avRestore=changes[`flags.${ID}.avRestore`]}};
 assert.deepEqual(await provider.executeUsage({actor,item:restore,message,user:f.game.user,action:'av:restore'}),{status:'cancelled',result:'已取消能力选择。'});
 assert.deepEqual(asked,[['心灵再造','选择给予盟友的效果']]);
 assert.equal(healed,0);assert.equal(created,0);assert.deepEqual(actor.flags[ID].av.receipts,[]);assert.equal(message.flags[ID].avRestore,undefined);
});
for(const kind of ['party','av']){
 test(`${kind} maintenance coalesces a synchronous burst`,async t=>{
  const f=fixture(t,kind);await f.afterStartup();await Promise.all(Array.from({length:8},()=>f.emit('updateWorldTime')));await flush();assert.equal(f.reads(),1);
 });
 test(`${kind} maintenance repeats once for changes arriving during a document write`,async t=>{
  const f=fixture(t,kind);await f.afterStartup();let release,reached;const atWrite=new Promise(resolve=>reached=resolve),blocked=new Promise(resolve=>release=resolve);
  const state={kind:'anoint',expiresAt:1},effect={id:'effect',type:'effect',sourceId:'custom',system:{rules:[]},flags:{[ID]:kind==='party'?{party:state}:{av:state}}};
  effect.actor=f.actor;effect.delete=async()=>{reached();await blocked;f.items.delete(effect.id)};f.items.set(effect.id,effect);
  f.actor.deleteEmbeddedDocuments=async(_type,ids)=>{reached();await blocked;for(const id of ids)f.items.delete(id)};
  const first=f.emit('updateWorldTime');await atWrite;const more=Array.from({length:5},()=>f.emit('updateWorldTime'));release();await Promise.all([first,...more]);await flush();assert.equal(f.reads(),2);
 });
 test(`${kind} cosmetic combat updates skip inventory maintenance`,async t=>{
  const f=fixture(t,kind);await f.afterStartup();await f.emit('updateCombat',{}, {name:'renamed',_stats:{modifiedTime:5}});await flush();assert.equal(f.reads(),0);
  await f.emit('updateCombat',{}, {round:2});await flush();assert.equal(f.reads(),1);
 });
 test(`${kind} queued maintenance stops on authority loss or disposal`,async t=>{
  const f=fixture(t,kind),pending=f.emit('updateWorldTime');f.game.users.activeGM={id:'other'};await pending;await flush();assert.equal(f.reads(),0);
  f.game.users.activeGM=f.game.user;const disposed=f.emit('updateWorldTime');f.cleanup();await disposed;await flush();assert.equal(f.reads(),0);
 });
}

test('AV finds imported effects on one hidden synthetic Actor, reads current effects at 59 and deletes at 60 even in combat',async t=>{
 const f=fixture(t,'av');await f.afterStartup();await f.emit('updateWorldTime');
 const scene={id:'off',tokens:new Map()},token={id:'hidden',uuid:'Scene.off.Token.hidden',actorLink:false,actorId:f.actor.id,_source:{delta:{items:[]}},hidden:true,parent:scene};
 const actor={id:'base',uuid:token.uuid+'.Actor.base',isToken:true,token,items:new Map()};
 token.actor=actor;scene.tokens.set(token.id,token);f.game.scenes.set(scene.id,scene);
 let reads=0;actor.itemTypes={get effect(){reads++;return [...actor.items].map(([,i])=>i)}};
 const add=(id,kind)=>{const item={id,type:'effect',actor,isExpired:false,flags:{[ID]:{av:{kind,expiresAt:60}}}};actor.items.set(id,item);token._source.delta.items.push(item);};
 const removed=[];actor.deleteEmbeddedDocuments=async(_type,ids)=>{removed.push(...ids);for(const id of ids)actor.items.delete(id);};
 f.game.time.worldTime=59;f.game.combat={id:'encounter',started:true,round:2,turn:0,combatants:new Map()};
 add('wheel','wheel');add('immunity','warp-immunity');await f.emit('createScene',scene);
 const noWalk=()=>assert.fail('walked unrelated Actor or Token collection after import');
 f.game.actors.values=noWalk;f.game.scenes.values=noWalk;scene.tokens.values=noWalk;
 reads=0;await f.emit('updateCombat',f.game.combat,{turn:0});assert.deepEqual(removed,[]);assert.equal(reads,1);
 reads=0;f.game.time.worldTime=60;await f.emit('updateWorldTime');assert.deepEqual(removed,['wheel','immunity']);assert.equal(reads,1);
 t.diagnostic(JSON.stringify({at59:{world:0,tokens:0,effectOwners:1,removed:0},at60:{world:0,tokens:0,effectOwners:1,removed:2}}));
 await f.emit('updateWorldTime');reads=0;await f.emit('updateWorldTime');assert.equal(reads,0);
 add('reimport','wheel');await f.emit('updateToken',token,{'delta.items':[...actor.items.keys()]});await f.emit('updateWorldTime');assert.equal(removed.at(-1),'reimport');
});
test('AV discards a queued timer after the hidden token changes actor',async t=>{
 const f=fixture(t,'av');await f.afterStartup();await f.emit('updateWorldTime');
 const scene={id:'off',tokens:new Map()},token={id:'t',uuid:'Scene.off.Token.t',actorLink:false,parent:scene};
 const actor={id:'base',uuid:token.uuid+'.Actor.base',isToken:true,token,items:new Map()};
 token.actor=actor;scene.tokens.set(token.id,token);f.game.scenes.set(scene.id,scene);
 const effect={id:'wheel',type:'effect',actor,flags:{[ID]:{av:{kind:'wheel',expiresAt:100}}}};actor.items.set(effect.id,effect);actor.itemTypes={effect:[effect]};
 await f.emit('createScene',scene);
 let signal,release;const entered=new Promise(r=>signal=r),blocked=new Promise(r=>release=r);
 const rule=legacyRuleItem('av',actor);actor.items.set(rule.id,rule);rule.update=async()=>{signal();await blocked;};
 const writes=[];actor.deleteEmbeddedDocuments=async()=>writes.push('stale');
 const repair=f.emit('updateItem',rule);await entered;const tick=f.emit('updateWorldTime');await flush();
 const next={...actor,id:'other',uuid:token.uuid+'.Actor.other',items:new Map(),itemTypes:{effect:[]}};token.actor=next;
 const rebound=f.emit('updateToken',token,{actorId:next.id});release();await Promise.all([repair,tick,rebound]);
 assert.deepEqual(writes,[]);
});
test('late applied damage cannot grow a wheel at its deadline before physical cleanup',async t=>{
 const f=fixture(t,'av');await f.afterStartup();
 const actor=f.actor;actor.testUserPermission=()=>true;
 f.game.combat={id:'fight',started:true,round:4,turn:1};
 const updates=[],wheel={id:'wheel',type:'effect',isExpired:false,system:{badge:{value:1},level:{value:4}},flags:{[ID]:{av:{kind:'wheel',expiresAt:160,step:1}}},update:async changes=>updates.push(changes)};
 actor.items.set(wheel.id,wheel);
 const source={id:'original',isDamageRoll:true,rolls:[{instances:[{type:'cold',total:5}]}]};f.game.messages.set(source.id,source);
 const card={item:{actor,type:'weapon',system:{}},actor,author:f.game.user,flags:{pf2e:{context:{type:'damage-taken',options:[ID+':source:original:0']},appliedDamage:{updates:[{path:'system.attributes.hp.value',value:5}]}}},update:async changes=>updates.push(changes)};
 f.game.time.worldTime=159;await f.provider.processMessage(card);assert.equal(updates[0]['system.badge.value'],2);
 updates.length=0;f.game.time.worldTime=160;await f.provider.processMessage(card);assert.deepEqual(updates,[]);assert.equal(actor.items.get('wheel'),wheel);
});
test('a warp reroll at the boundary can still identify its own old save while another immunity is active',async t=>{
 const f=fixture(t,'av');await f.afterStartup();const actor=f.actor;actor.testUserPermission=()=>true;
 const caster={id:'caster',uuid:'Actor.caster'},item={type:'spell',sourceId:AV_SOURCES.warp,uuid:'Actor.caster.Item.warp',actor:caster,system:{time:{value:1}}};f.docs.set(caster.uuid,caster);
 for(const [id,expiresAt,saveMessageId] of [['old',100,'original'],['other',160,'another']]){
  actor.items.set(id,{id,type:'effect',isExpired:false,flags:{[ID]:{av:{kind:'warp-immunity',expiresAt,casterUuid:caster.uuid,sourceItemUuid:item.uuid,saveMessageId}}}});
 }
 const states=[],card={id:'reroll',item,actor,author:f.game.user,isCheckRoll:true,flags:{pf2e:{origin:{actor:caster.uuid},context:{type:'saving-throw',isReroll:true,outcome:'success',options:[ID+':av-reroll:original']}}},update:async change=>states.push(change['flags.'+ID+'.avProcessed'].status)};
 await f.provider.processMessage(card);assert.deepEqual(states,['claimed','done']);assert.equal(actor.items.has('old'),true);
 states.length=0;card.flags.pf2e.context.options=[ID+':av-reroll:unrelated'];await f.provider.processMessage(card);assert.deepEqual(states,['immune']);
});
function avEffect(f,effect,removeEffects){
 f.items.set(effect.id,effect);f.actor.itemTypes={effect:[effect]};f.game.pf2e={settings:{automation:{removeEffects}}};
 const removed=[];f.actor.deleteEmbeddedDocuments=async(_type,ids)=>{removed.push(...ids);for(const id of ids)f.items.delete(id)};
 return removed;
}
// AV timed effects carry a native minute duration equal to expiresAt.
for(const removeEffects of [true,false])test(`AV time maintenance ${removeEffects?'leaves an expired timed effect to PF2e':'deletes an expired timed effect while PF2e keeps it'}`,async t=>{
 const f=fixture(t,'av');await f.afterStartup();
 const removed=avEffect(f,{id:'balm',type:'effect',isExpired:true,system:{duration:{value:1,unit:'minutes',expiry:null},start:{value:40}},flags:{[ID]:{av:{kind:'balm',expiresAt:100}}}},removeEffects);
 await f.emit('updateWorldTime');await flush();
 assert.deepEqual(removed,removeEffects?[]:['balm']);assert.equal(f.items.has('balm'),removeEffects);
});
test('AV keeps deleting a caster-turn effect PF2e only bounds by its fallback duration',async t=>{
 const f=fixture(t,'av');await f.afterStartup();
 f.game.combat={id:'fight',started:true,round:3,turn:0,turns:[{id:'caster'}]};f.game.combats=new Map([[f.game.combat.id,f.game.combat]]);
 const removed=avEffect(f,{id:'warp',type:'effect',isExpired:false,remainingDuration:{expired:false},flags:{[ID]:{av:{kind:'warp',expiresAt:3700,timing:{combatId:'fight',combatantId:'caster',round:3}}}}},true);
 await f.emit('updateCombat',f.game.combat,{round:3});await flush();
 assert.deepEqual(removed,['warp']);
});
test('AV combat deletion removes a round effect PF2e leaves on the ended encounter',async t=>{
 const f=fixture(t,'av');await f.afterStartup();f.game.combats=new Map();
 const removed=avEffect(f,{id:'shield',type:'effect',isExpired:true,flags:{[ID]:{av:{kind:'shield',timing:{combatId:'ended',combatantId:'caster',round:2}}}}},true);
 await f.emit('deleteCombat',{id:'ended'});await flush();
 assert.deepEqual(removed,['shield']);
});
