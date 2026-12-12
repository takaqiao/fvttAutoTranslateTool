import test from 'node:test';
import assert from 'node:assert/strict';
import {registerClearTheWay} from '../scripts/clear-the-way.mjs';
import {MODULE_ID} from '../scripts/rules.mjs';

const source='Compendium.pf2e.feats-srd.Item.goFxIDlbWd8GN0kj';
globalThis.foundry={utils:{randomID:()=>crypto.randomUUID()}};

function storage(){
 const saved={_id:'source',flags:{}},reads=[];
 return {saved,reads,
  async update(changes){
   for(const [path,value] of Object.entries(changes)){
    const keys=path.split('.'),last=keys.pop();
    const parent=keys.reduce((obj,key)=>obj[key]??={},saved);parent[last]=structuredClone(value);
   }
  },
  async get(cls,operation,user){
   assert.equal(cls.database,this);assert.equal(user.id,'author');
   assert.deepEqual(operation,{query:{_id:'source'},index:true,indexFields:['_id',`flags.${MODULE_ID}.clearTheWayClaims`,`flags.${MODULE_ID}.clearTheWay`]});
   reads.push(operation);return [structuredClone(saved)];
  },
 };
}

function fixture({count=2,chooseMap=()=>1,adjust=false,secret=false,outcomes=[],audience={},server=storage()}={}){
 const user={id:'author',targets:new Set()},game={user,messages:new Map(),modules:new Map(),scenes:new Map(),world:{id:'avvvvvv'}};
 const scene={id:'here',tokens:new Map()};game.scenes.set(scene.id,scene);
 const weapon={isEquipped:true,isMelee:true,handsHeld:2};
 const actor={id:'self',uuid:'Actor.self',type:'character',items:new Map(),itemTypes:{weapon:[weapon]},testUserPermission:u=>u===user};
 const feat={id:'feat',uuid:'Actor.self.Item.feat',type:'feat',sourceId:source};actor.items.set(feat.id,feat);
 function token(id,actor){
  const doc={id,uuid:'Scene.here.Token.'+id,name:id,actor};doc.object={document:doc,isVisible:true};scene.tokens.set(id,doc);
  actor.getActiveTokens=()=>[doc];return doc;
 }
 const origin=token('origin',actor),targets=[];
 for(let i=1;i<=count;i++){
  const target=token('target-'+i,{uuid:'Actor.target-'+i,isOfType:t=>t==='creature',getStatistic:s=>s==='fortitude'?{dc:{value:20}}:null});
  user.targets.add(target.object);targets.push(target);
 }
 const writes=[],rolls=[],errors=[],message={id:'source',actor,author:user,speaker:{actor:actor.id,scene:scene.id,token:origin.id},
  flags:{pf2e:{origin:{type:'feat',actor:actor.uuid,uuid:feat.uuid}}},
  async update(changes){
   await server.update(changes);
   const local=this.flags[MODULE_ID]??={};
   for(const [path,value] of Object.entries(changes)){
    const [, ,key,id]=path.split('.');
    if(id)(local[key]??={})[id]=value;
    else {local[key]=structuredClone(value);writes.push(local[key]);}
   }
  },
 };
 game.messages.set(message.id,message);game.messages.documentClass={database:server};
 const shove={toActionVariant({cost}){
  assert.equal(cost,'free');
  return {use:async args=>{
   const index=rolls.length;rolls.push(args);
   const outcome=outcomes[index]??'success';
   if(outcome==='cancelled')return [];
   if(outcome==='error')throw Error('connection lost');
   const target=args.target.document,card={id:'check-'+index,speaker:{actor:actor.id},author:user,...(Array.isArray(audience)?audience[index]:audience),
    flags:{pf2e:{context:{type:'skill-check',origin:{token:origin.uuid},target:{actor:target.actor.uuid,token:target.uuid},options:['action:shove',...args.rollOptions],
     dc:{slug:'fortitude',value:20},outcome}}}};
   game.messages.set(card.id,card);return [{actor,message:card,outcome}];
  }};
 }};
 game.pf2e={actions:new Map([['shove',shove]]),settings:{metagame:{results:true}}};
 const hooks=new Map(),Hooks={on(name,fn){hooks.set(name,fn);return fn},off(name){hooks.delete(name)}};
 const register=()=>registerClearTheWay({game,Hooks,canvas:{scene},chooseSetup:async args=>({map:await chooseMap(args),adjust,secret}),locks:null,onError:e=>errors.push(e.message)});
 register();
 const doc={createElement(tag){return {tag,dataset:{},addEventListener(name,fn){this[name]=fn}}}};
 function render(){
  const content={ownerDocument:doc,querySelector:()=>null,append(node){this.control=node}};
  hooks.get('renderChatMessageHTML')(message,{querySelector:()=>content});return content.control;
 }
 const click=control=>control.click({preventDefault(){},stopPropagation(){}});
 return {game,actor,feat,weapon,targets,scene,origin,rolls,writes,errors,hooks,message,click,render,register,server,receipt:()=>message.flags[MODULE_ID]?.clearTheWay};
}

test('the manual button sends one native Shove per confirmed target with a single starting MAP',async()=>{
 const f=fixture({count:5,chooseMap:({names})=>{assert.deepEqual(names,f.targets.map(t=>t.name));return 2}});
 assert.deepEqual([...f.hooks.keys()],['renderChatMessageHTML']);
 const button=f.render();assert.equal(button.tag,'button');assert.equal(f.rolls.length,0);assert.equal(f.writes.length,0);
 await f.click(button);
 assert.deepEqual(f.errors,[]);assert.deepEqual(f.rolls.map(x=>x.target),f.targets.map(t=>t.object));
 assert.ok(f.rolls.every(args=>args.actors[0]===f.actor&&args.multipleAttackPenalty===2));
 assert.deepEqual([...f.game.user.targets],f.targets.map(t=>t.object));
 assert.equal(f.writes[0].completed,0);assert.equal(f.receipt().state,'done');assert.equal(f.receipt().completed,5);
 assert.equal(f.server.reads.length,1);
 const done=f.render();assert.equal(done.tag,'p');
 assert.doesNotMatch(done.textContent,/已收到|已掷|5\/5|target-|第几次攻击|MAP -10/);
 assert.match(done.textContent,/推撞.*位移.*可行进至多半速.*只有被成功推撞的生物.*反应.*每次推撞尝试.*后续 MAP/);
 f.register();assert.equal(f.render().textContent,done.textContent);
 await f.click(button);assert.equal(f.rolls.length,5);
});

test('only the original feat card author with current owner permission can start it',async()=>{
 for(const invalidate of [
  f=>f.feat.sourceId='Compendium.fake.Item.goFxIDlbWd8GN0kj', f=>f.feat.suppressed=true, f=>f.feat.isSuppressed=true, f=>f.message.author={id:'other'},
  f=>f.actor.testUserPermission=()=>false, f=>f.message.isRoll=true, f=>f.message.isContentVisible=false,
  f=>f.message.flags.pf2e.origin.actor='Actor.other', f=>f.message.flags.pf2e.origin.uuid='Actor.other.Item.feat',
  f=>f.message.flags.pf2e.context={type:'skill-check'},
 ]){const f=fixture();invalidate(f);assert.equal(f.render(),undefined);}
 const f=fixture();const button=f.render();f.actor.testUserPermission=()=>false;await f.click(button);
 assert.equal(f.writes.length,0);assert.equal(f.rolls.length,0);
});

test('a new window can use a previously unopened card, and simultaneous buttons await the same first use',async()=>{
 const answer=Promise.withResolvers();let prompted=0;
 const f=fixture({chooseMap:()=>{prompted++;return answer.promise}});
 const beforeReload=f.render();assert.equal(beforeReload.tag,'button');f.register();
 const second=f.click(f.render()),third=f.click(f.render());assert.equal(prompted,1);
 answer.resolve(0);await Promise.all([second,third]);
 assert.equal(f.rolls.length,2);assert.ok(f.rolls.every(r=>r.multipleAttackPenalty===0));
});

test('eligibility and native token ambiguity stop all rolls before the original card is claimed',async()=>{
 for(const [modify,reason] of [
  [f=>f.game.user.targets.clear(),/一至五/],
  [f=>f.game.user.targets.add(f.origin.object),/其他生物/],
  [f=>f.weapon.handsHeld=1,/双手/],
  [f=>f.targets[1].actor.getActiveTokens=()=>[f.targets[0],f.targets[1]],/无法确定目标/],
  [f=>f.actor.getActiveTokens=()=>[f.origin,f.targets[0]],/无法确定发起者/],
  [f=>f.game.modules.set('pf2e-multi-target-checks',{active:true}),/Multi-Target Checks/],
  [f=>f.targets[0].actor.getStatistic=()=>null,/强韧 DC/],
 ]){const f=fixture();modify(f);await f.click(f.render());assert.equal(f.writes.length,0);assert.equal(f.rolls.length,0);assert.match(f.errors[0],reason);}
 const f=fixture({count:6});await f.click(f.render());assert.match(f.errors[0],/一至五/);
 const one=fixture({count:1});one.game.modules.set('pf2e-multi-target-checks',{active:true});await one.click(one.render());assert.equal(one.rolls.length,1);
});

test('cancelling setup or changing targets during confirmation leaves the card available',async()=>{
 const cancelled=fixture({chooseMap:()=>null});await cancelled.click(cancelled.render());assert.equal(cancelled.writes.length,0);
 const changed=fixture({chooseMap:()=>{changed.game.user.targets.clear();return 1}});await changed.click(changed.render());
 assert.match(changed.errors[0],/选敌已改变/);assert.equal(changed.writes.length,0);
});

test('a retained target can lose visibility before confirmation or a result requiring review',async()=>{
 let labels;
 const f=fixture({count:3,outcomes:['success','success','criticalFailure'],chooseMap:({names})=>{labels=names;return 1;}});
 const [a,b,c]=f.targets;
 a.hidden=true;b.object.isVisible=false;
 await f.click(f.render());
 assert.deepEqual(labels,['第 1 个目标','第 2 个目标',c.name]);
 assert.equal(f.rolls.length,3);assert.equal(f.receipt().state,'result');
 assert.match(f.render().textContent,/第 1 个目标、第 2 个目标、target-3/);
 a.hidden=false;b.object.isVisible=true;c.object.isVisible=false;
 assert.doesNotMatch(f.render().textContent,/target-/);
 c.object.isVisible=true;
 f.game.pf2e.settings.tokens={nameVisibility:true};
 assert.doesNotMatch(f.render().textContent,/target-/);
 c.playersCanSeeName=true;
 assert.match(f.render().textContent,/target-3/);
 f.scene.tokens.delete(c.id);
 assert.doesNotMatch(f.render().textContent,/target-/);
 assert.doesNotMatch(JSON.stringify(f.writes),/target-/);
});
test('unreadable Clear the Way cards do not offer a new interaction',()=>{
 const f=fixture();
 f.message.blind=true;assert.equal(f.render(),undefined);
 f.game.user.isGM=true;assert.equal(f.render().tag,'button');
 f.message.visible=false;assert.equal(f.render(),undefined);
});
test('a critical failure keeps its receipt and leaves remaining targets for manual adjudication',async()=>{
 const f=fixture({count:4,outcomes:['failure','criticalFailure','success']});await f.click(f.render());
 assert.equal(f.rolls.length,2);assert.equal(f.receipt().completed,2);assert.equal(f.receipt().state,'result');
 const text=f.render().textContent;assert.match(text,/已掷：target-1、target-2/);assert.match(text,/倒地/);assert.match(text,/target-3、target-4/);
});

test('a cancelled, missing or interrupted native result stops exactly there and never replays the batch',async()=>{
 for(const outcome of ['cancelled','error']){
  const f=fixture({count:3,outcomes:['success',outcome]});const old=f.render();await f.click(old);
  assert.equal(f.receipt().completed,1);assert.equal(f.receipt().state,'review');assert.equal(f.rolls.length,2);
  f.register();assert.match(f.render().textContent,/第 2 个目标.*是否已经掷过/);await f.click(old);assert.equal(f.rolls.length,2);
 }
});

test('a server write is required before the first native call, and an unconfirmed progress write never invites replay',async()=>{
 const first=fixture();first.message.update=async()=>{throw Error('offline')};
 await first.click(first.render());assert.deepEqual(first.errors,['offline']);assert.equal(first.rolls.length,0);
 const part=fixture(),update=part.message.update.bind(part.message);
 part.message.update=changes=>part.writes.length?Promise.reject(Error('offline')):update(changes);
 await part.click(part.render());assert.equal(part.rolls.length,1);assert.equal(part.receipt().state,'rolling');
 assert.match(part.render().textContent,/target-1.*是否已经掷过/);
});

test('fast rolls and per-target adjustment use the chosen native dialog behavior with either local preference',async()=>{
 for(const adjust of [false,true])for(const preference of [false,true]){
  const f=fixture({count:1,adjust,secret:true});f.game.user.settings={showCheckDialogs:preference};
  await f.click(f.render());
  const event=f.rolls[0].event;
  const skipDialog=event.shiftKey?preference:!preference;
  assert.equal(skipDialog,!adjust);assert.equal(event.ctrlKey,true);
 }
});

test('private rolls and hidden degrees never publish a check ID, target, DC or outcome on the source card',async()=>{
 for(const audience of [{blind:true},{whisper:['gm']},{}]){
  const descriptions=[];
  for(const outcome of ['success','criticalFailure']){
   const f=fixture({outcomes:[outcome],audience});f.game.pf2e.settings.metagame.results=Object.keys(audience).length>0;
   await f.click(f.render());assert.equal(f.rolls.length,1);
   const {runId,...fields}=f.receipt();assert.ok(runId);
   assert.deepEqual(fields,{map:1,total:2,completed:1,state:'result'});
   for(const write of f.writes)assert.deepEqual(Object.keys(write).sort(),['completed','map','runId','state','total']);
   descriptions.push(f.render().textContent);
  }
  assert.equal(descriptions[0],descriptions[1]);
 }
});

test('when the origin or next target changes after a recorded Shove, the next native call is never made',async()=>{
 for(const change of [f=>f.actor.canAct=false,f=>f.feat.suppressed=true,f=>f.scene.tokens.delete(f.targets[1].id)]){
  const f=fixture(),write=f.message.update.bind(f.message);
  f.message.update=async changes=>{await write(changes);if(f.receipt()?.completed===1)change(f)};
  await f.click(f.render());assert.equal(f.rolls.length,1);assert.equal(f.receipt().state,'stopped');
  assert.equal(f.receipt().completed,1);assert.match(f.render().textContent,/已收到 1\/2/);
 }
});

test('switching from a public check to a private check in the same batch records only the completed count',async()=>{
 const f=fixture({count:3,adjust:true,audience:[{},{whisper:['gm']}],outcomes:['success','criticalFailure']});
 const button=f.render();await f.click(button);
 assert.deepEqual(f.rolls.map(r=>r.target),f.targets.slice(0,2).map(t=>t.object));
 assert.deepEqual(f.writes.map(({completed,state})=>[completed,state]),[[0,'rolling'],[1,'rolling'],[2,'result']]);
 for(const write of f.writes)assert.deepEqual(Object.keys(write).sort(),['completed','map','runId','state','total']);
 f.register();assert.doesNotMatch(f.render().textContent,/target-|check-/);await f.click(button);assert.equal(f.rolls.length,2);
});

test('two independent clients without Web Locks persist both concurrent claims and roll nothing on conflict',async()=>{
 const server=storage(),both=Promise.withResolvers(),update=server.update.bind(server);
 server.update=async changes=>{
  await update(changes);
  if(Object.values(changes)[0]!==true)return;
  if(Object.keys(server.saved.flags[MODULE_ID].clearTheWayClaims).length===2)both.resolve();
  await both.promise;
 };
 const pages=[fixture({count:1,server}),fixture({count:1,server})],buttons=pages.map(f=>f.render());
 await Promise.all(pages.map((f,i)=>f.click(buttons[i])));
 assert.equal(server.reads.length,2);
 assert.deepEqual(Object.values(server.saved.flags[MODULE_ID].clearTheWayClaims),['review','review']);
 assert.equal(server.saved.flags[MODULE_ID].clearTheWay,undefined);
 for(const [i,f] of pages.entries()){
  assert.equal(f.rolls.length,0);assert.match(f.errors[0],/推撞请求不止一个/);
  f.register();assert.match(f.render().textContent,/手动完成/);await f.click(buttons[i]);
 }
 assert.equal(server.reads.length,2);
});

test('a late stale page cannot overwrite a previously verified run even before its first roll',async()=>{
 const server=storage(),first=fixture({server,count:1}),late=fixture({server,count:1});
 const firstWrite=first.message.update.bind(first.message),ready=Promise.withResolvers(),resume=Promise.withResolvers();
 first.message.update=async changes=>{
  if(Object.values(changes)[0]?.state==='rolling'){ready.resolve();await resume.promise;}
  return firstWrite(changes);
 };
 const firstRun=first.click(first.render());await ready.promise;
 await late.click(late.render());assert.equal(late.rolls.length,0);assert.match(late.errors[0],/手动完成/);
 resume.resolve();await firstRun;
 assert.equal(first.rolls.length,1);assert.equal(server.saved.flags[MODULE_ID].clearTheWay.state,'done');
 assert.equal(server.saved.flags[MODULE_ID].clearTheWay.completed,1);
 assert.equal(Object.keys(server.saved.flags[MODULE_ID].clearTheWayClaims).length,2);assert.equal(server.reads.length,2);
});

test('a stale page discovers an older progress-only receipt on the server and preserves it',async()=>{
 const server=storage(),prior={runId:'earlier',map:1,total:3,completed:1,state:'review'};
 server.saved.flags[MODULE_ID]={clearTheWay:prior};
 const f=fixture({server});await f.click(f.render());
 assert.equal(f.rolls.length,0);assert.deepEqual(server.saved.flags[MODULE_ID].clearTheWay,prior);
 Object.assign(f.message.flags,structuredClone(server.saved.flags));f.register();
 assert.match(f.render().textContent,/已收到 1\/3/);
});

test('an unavailable, incomplete or unreadable authoritative claim stays manual after reopening',async()=>{
 for(const get of [async()=>{throw Error('denied')},async()=>[],async()=>[{_id:'source',flags:{}}]]){
  const server=storage();server.get=get;const f=fixture({server}),button=f.render();
  await f.click(button);assert.equal(f.rolls.length,0);assert.match(f.errors[0],/手动完成/);
  assert.deepEqual(Object.values(server.saved.flags[MODULE_ID].clearTheWayClaims),['review']);
  f.register();assert.match(f.render().textContent,/手动完成/);await f.click(button);
  assert.equal(Object.keys(server.saved.flags[MODULE_ID].clearTheWayClaims).length,1);
 }
});
