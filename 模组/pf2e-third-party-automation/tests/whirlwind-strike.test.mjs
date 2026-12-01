import test from 'node:test';
import assert from 'node:assert/strict';
import {registerWhirlwindStrike} from '../scripts/whirlwind-strike.mjs';
import {MODULE_ID} from '../scripts/rules.mjs';

const featSource='Compendium.pf2e.feats-srd.Item.AGydz5DKJ2KHSO4S';
globalThis.foundry={utils:{randomID:()=>crypto.randomUUID()}};

function fixture({total=3,setup,roll,after,server={_id:'use',flags:{}},nativeDialog=false}={}){
 const game={user:{id:'fighter',targets:new Set(),settings:{showCheckDialogs:true}},world:{id:'world'},messages:new Map(),scenes:new Map(),modules:new Map()};
 const scene={id:'here',tokens:new Map()};game.scenes.set(scene.id,scene);
 const actor={id:'self',uuid:'Actor.self',type:'character',alliance:'party',items:new Map(),system:{actions:[]},testUserPermission:()=>true};
 const feat={id:'feat',uuid:actor.uuid+'.Item.feat',type:'feat',sourceId:featSource};actor.items.set(feat.id,feat);
 const makeToken=(id,owner)=>{
  const doc={id,uuid:'Scene.here.Token.'+id,name:id,parent:scene,documentName:'Token',actor:owner};
  doc.object={document:doc};scene.tokens.set(id,doc);return doc;
 };
 const origin=makeToken('fighter',actor);actor.getActiveTokens=()=>[origin];
 const targets=Array.from({length:total},(_,i)=>makeToken('enemy'+i,{uuid:'Actor.t'+i,alliance:'opposition',isOfType:t=>t==='creature'}));
 for(const target of targets)game.user.targets.add(target.object);
 const cards=[],calls=[],errors=[],writes=[],seenSetup=[];
 const item={id:'sword',uuid:actor.uuid+'.Item.sword',actor,name:'战刀',type:'weapon',isMelee:true,isRanged:false,system:{traits:{value:['sweep']}}};
 const strike={type:'strike',ready:true,item,totalModifier:18,variants:[0,1,2].map(map=>({penalty:[0,-5,-10][map],roll:async params=>{
  const index=calls.length,target=params.target.document;
  calls.push({map,params,index});
  const result={total:20+index};
  const data={author:game.user.id,flavor:'<h4>原生打击</h4>',speaker:{scene:scene.id,token:origin.id,actor:actor.id},rolls:[result],flags:{pf2e:{
   origin:{actor:actor.uuid,uuid:item.uuid,type:'weapon'},context:{type:'attack-roll',action:'strike',altUsage:item.altUsageType??null,
    mapIncreases:map,origin:{token:origin.uuid},target:{token:target.uuid,actor:target.actor.uuid},dc:{value:18+index},outcome:'success',options:[...params.options]},
  }}};
  if(roll&&await roll(index,data,params)===false)return null;
  const raw={...data,toObject:()=>structuredClone(data)};
  await params.callback(result,'success',raw);await after?.(index);return result;
 }}))};
 actor.system.actions.push(strike);
 game.messages.documentClass={
  database:{get:async()=>[structuredClone(server)]},
  create:async data=>{
   const card={...data,id:'roll'+cards.length,author:game.user,isCheckRoll:true};
   game.messages.set(card.id,card);cards.push(card);return card;
  },
 };
 const doc={createElement(tag){return {tag,dataset:{},children:[],text:'',
  get textContent(){return this.text+this.children.map(node=>typeof node==='string'?node:node.textContent).join('')},set textContent(value){this.text=value;this.children=[]},
  setAttribute(name,value){this[name]=value},append(...nodes){this.children.push(...nodes)},addEventListener(name,fn){this[name]=fn}}}};
 const hooks=new Map(),Hooks={on(name,fn){hooks.set(name,fn);return fn},off(name){hooks.delete(name)}};
 const message={id:'use',actor,author:game.user,speaker:{scene:'here',token:origin.id,actor:actor.id},flags:{pf2e:{origin:{type:'feat',actor:actor.uuid,uuid:feat.uuid}}},
  async update(changes){
   for(const [path,value] of Object.entries(changes))for(const target of [this,server]){
    const keys=path.split('.'),last=keys.pop(),parent=keys.reduce((o,k)=>o[k]??={},target);
    parent[last]=structuredClone(value);
   }
   writes.push(changes);
  },
 };
 game.messages.set(message.id,message);
 const register=()=>registerWhirlwindStrike({game,Hooks,canvas:{scene},locks:null,onError:e=>errors.push(e.message),...nativeDialog?{}:{chooseSetup:async form=>{
  seenSetup.push(form);return setup?setup(form):{weapon:form.weapons[0].value,map:1,adjust:false};
 }}});register();
 function render(){
  const content={ownerDocument:doc,querySelector:()=>null,append(node){this.control=node}};
  hooks.get('renderChatMessageHTML')(message,{querySelector:()=>content});return content.control;
 }
 // The start button sits alone in its button section.
 const click=(control=render())=>(control.tag==='section'?control.children[0]:control).click({preventDefault(){},stopPropagation(){}});
 return {game,scene,actor,feat,origin,targets,item,strike,message,cards,calls,errors,writes,seenSetup,hooks,register,render,click,receipt:()=>message.flags[MODULE_ID]?.whirlwindStrike};
}

test('one confirmation rolls a fresh native Strike at the chosen MAP against each selected enemy in order',async()=>{
 const f=fixture({total:6});f.game.modules.set('pf2e-multi-target-checks',{active:true});
 const original=f.render();assert.equal(original.className,'message-buttons tpa-card-buttons');assert.equal(original.children[0].dataset.visibility,'owner');
 await f.click(original);
 assert.deepEqual(f.errors,[]);assert.equal(f.seenSetup.length,1);
 assert.deepEqual(f.seenSetup[0].names,f.targets.map(t=>t.name));assert.equal(f.seenSetup[0].weapons.length,1);
 assert.deepEqual(f.seenSetup[0].weapons[0].maps.map(m=>m.label),['第 1 次（+18）','第 2 次（MAP -5，+13）','第 3 次及以后（MAP -10，+8）']);
 assert.deepEqual(f.calls.map(c=>c.map),[1,1,1,1,1,1]);
 assert.ok(f.calls.every(c=>c.params.createMessage===false&&c.params.event.shiftKey&&c.params.consumeAmmo===undefined));
 assert.deepEqual(f.cards.map(c=>c.flags.pf2e.context.target.token),f.targets.map(t=>t.uuid));
 assert.deepEqual(f.cards.map(c=>c.rolls[0].total),[20,21,22,23,24,25]);
 assert.ok(f.cards.every(c=>c.flags.pf2e.context.options.includes('action:whirlwind-strike')));
 assert.ok(f.cards.every(c=>!c.flags.pf2e.context.options.includes('action:free')));
 assert.deepEqual(f.cards.map(c=>c.flags.pf2e.context.options.includes('sweep-bonus')),[false,true,true,true,true,true]);
 assert.deepEqual([...f.game.user.targets],f.targets.map(t=>t.object));assert.equal(f.receipt().completed,6);assert.equal(f.receipt().state,'done');
 const [status,views]=f.render().children;
 assert.equal(status.textContent,'旋风打击：6 击都已掷（从本回合第 2 次攻击起算）。下一步：命中的在各自打击卡上点伤害。');
 assert.equal(views.className,'message-buttons tpa-card-buttons horizontal');assert.deepEqual(views.children.map(button=>button.textContent),[1,2,3,4,5,6].map(n=>`查看第 ${n} 击`));
 f.register();assert.equal(f.render().tag,'div');await f.click(original);assert.equal(f.cards.length,6);
});

test('only the feat card author with current ownership can use it; setup cancellation leaves it available',async()=>{
 for(const change of [f=>f.feat.sourceId='Compendium.other.Item.AGydz5DKJ2KHSO4S',f=>f.feat.isSuppressed=true,
  f=>f.actor.testUserPermission=()=>false,f=>f.message.author={id:'other'},f=>f.message.isRoll=true,f=>f.message.flags.pf2e.context={type:'damage-roll'}]){
  const f=fixture();change(f);assert.equal(f.render(),undefined);
 }
 const f=fixture({setup:()=>null});await f.click();assert.equal(f.calls.length,0);assert.equal(f.writes.length,0);assert.equal(f.render().tag,'section');
});

test('only usable melee modes and live selected creatures can enter; the target list must survive confirmation',async()=>{
 for(const change of [f=>f.item.isMelee=false,f=>f.strike.ready=false,f=>f.strike.canAttack=false,
  f=>f.game.user.targets.clear(),f=>f.game.user.targets.add(f.origin.object),f=>f.game.user.targets.add({document:{}}),
  f=>f.actor.getActiveTokens=()=>[],f=>f.targets[0].actor.alliance=f.actor.alliance]){
  const f=fixture();change(f);await f.click();assert.equal(f.calls.length,0);assert.equal(f.seenSetup.length,0);assert.equal(f.writes.length,0);
 }
 const f=fixture({setup:({weapons})=>{f.game.user.targets.delete(f.targets[0].object);return {weapon:weapons[0].value,map:0}}});
 await f.click();assert.equal(f.calls.length,0);assert.equal(f.writes.length,0);assert.match(f.errors[0],/目标|选敌/);
});

test('a cancelled next Strike, failed native callback or expended weapon stops with existing dice and cannot replay',async()=>{
 for(const change of ['cancel','exception','spent','last-weapon']){
  const f=fixture({roll:(index)=>{
   if(change==='spent'&&index===0)f.strike.canAttack=false;
   if(change==='last-weapon'&&index===0)f.item.quantity=0;
   if(index===1&&change==='cancel')return false;
   if(index===1&&change==='exception')throw Error('offline');
  }});
  const button=f.render();await f.click(button);
  assert.equal(f.cards.length,1);assert.equal(f.receipt().completed,1);assert.notEqual(f.receipt().state,'done');
  f.register();assert.match(f.render().textContent,/旋风打击中断：第 1 击已掷，第 2、3 击未掷。下一步：请按同样的 MAP 对剩下的敌人各打一次。/);await f.click(button);assert.equal(f.cards.length,1);
 }
});

test('a stale second client cannot reuse a saved source card',async()=>{
 const server={_id:'use',flags:{}},first=fixture({server}),second=fixture({server});
 await first.click();await second.click();assert.equal(first.cards.length,3);assert.equal(second.calls.length,0);assert.equal(server.flags[MODULE_ID].whirlwindStrike.state,'done');
});

test('while this client is still rolling, progress has no next step',async()=>{
 let during;const f=fixture({roll:index=>{if(index===1)during=f.render().children[0].textContent}});await f.click();
 assert.equal(during,'旋风打击：第 1 击已掷，第 2、3 击未掷。');assert.equal(f.receipt().state,'done');
});

test('a native card published before an interrupted after-roll resource update remains counted',async()=>{
 const f=fixture({after:()=>{throw Error('afterRoll')}});await f.click();
 assert.equal(f.cards.length,1);assert.equal(f.calls.length,1);assert.equal(f.receipt().completed,1);assert.equal(f.receipt().state,'review');
 assert.match(f.render().textContent,/旋风打击中断：第 1 击已掷.*剩下的敌人/);
});

test('each native damage button keeps its own Toolbelt target while the player still has every enemy selected',async()=>{
 const f=fixture();f.game.modules.set('pf2e-toolbelt',{active:true});f.register();await f.click();
 const check=f.cards[1],target=check.flags.pf2e.context.target;
 const pf={origin:check.flags.pf2e.origin,context:{type:'damage-roll',sourceType:'attack',target,options:[MODULE_ID+':bear-attack:'+check.id]}};
 const changes=[],damage={flags:{pf2e:pf},updateSource:change=>changes.push(change)};
 const preCreate=f.hooks.get('preCreateChatMessage');preCreate(damage);
 assert.deepEqual(changes,[{'flags.pf2e-toolbelt.targetHelper.targets':[target.token]}]);
 pf.context.target=f.cards[2].flags.pf2e.context.target;preCreate(damage);
 pf.context.target=target;pf.context.options=[];preCreate(damage);
 pf.context.options=[MODULE_ID+':bear-attack:'+check.id];check.flags.pf2e.context.options=[];preCreate(damage);
 assert.equal(changes.length,1);
});

test('duplicate linked tokens cannot turn one enemy into two attacks',async()=>{
 const f=fixture();f.targets[1].actor=f.targets[0].actor;await f.click();assert.equal(f.writes.length,0);assert.equal(f.calls.length,0);
});

test('a ranged weapon offers its prepared melee alternate, passes its usage through, and uses the native dialog preference',async()=>{
 const f=fixture({total:1,setup:({weapons})=>({weapon:weapons[0].value,map:2,adjust:true,secret:true})});
 f.item.altUsageType='melee';f.actor.system.actions=[{...f.strike,item:{...f.item,isMelee:false,isRanged:true},altUsages:[f.strike]}];
 await f.click();assert.deepEqual(f.errors,[]);assert.equal(f.seenSetup[0].weapons.length,1);assert.equal(f.calls[0].map,2);
 assert.equal(f.calls[0].params.altUsage,'melee');assert.equal(f.calls[0].params.event.shiftKey,false);assert.equal(f.calls[0].params.event.ctrlKey,true);
});

test('a late native check for another target stays in chat for review and the remaining attacks never roll',async()=>{
 const f=fixture({roll:(_i,data)=>{data.flags.pf2e.context.target={token:'Scene.here.Token.other',actor:'Actor.other'}}});
 const control=f.render();await f.click(control);
 assert.equal(f.cards.length,1);assert.equal(f.calls.length,1);assert.equal(f.receipt().completed,0);assert.equal(f.receipt().state,'review');
 await f.click(control);assert.equal(f.calls.length,1);
});

test('a native die missing its target AC or outcome stays available for manual resolution',async()=>{
 for(const missing of ['dc','outcome']){
  const f=fixture({roll:(_i,data)=>{delete data.flags.pf2e.context[missing]}});
  await f.click();assert.equal(f.cards.length,1);assert.equal(f.receipt().state,'review');assert.equal(f.receipt().completed,0);
 }
});

test('the source can be the second linked token when controlled, matching the native RollContext origin',async()=>{
 for(const controlled of [false,true]){
  const f=fixture({total:1}),other={...f.origin,id:'other',object:{controlled:false}};
  f.origin.object.controlled=controlled;
  f.actor.getActiveTokens=(linked,docs)=>{assert.equal(linked,true);assert.equal(docs,true);return [other,f.origin]};
  await f.click();assert.equal(f.calls.length,controlled?1:0);assert.equal(f.receipt()?.state,controlled?'done':undefined);
 }
});

test('private Token names stay hidden in the player confirmation and local progress',async()=>{
 const f=fixture({roll:index=>index===0});f.targets[0].hidden=true;f.targets[1].object.isVisible=false;
 f.targets[2].playersCanSeeName=false;f.game.pf2e={settings:{tokens:{nameVisibility:true}}};
 await f.click();assert.deepEqual(f.seenSetup[0].names,['目标','目标','目标']);
 assert.match(f.cards[0].flavor,/旋风打击 · 第 1 击/);
 assert.match(f.render().textContent,/第 1 击已掷，第 2、3 击未掷/);
 assert.doesNotMatch(f.render().textContent,/enemy/);
 const g=fixture();g.targets[0].hidden=true;await g.click();assert.equal(g.seenSetup[0].names[0],'目标');
});

test('the confirmation numbers each strike once: the ordered list carries the order, each row only the enemy',async t=>{
 const dialogs=[],element=tag=>({children:[],textContent:'',append(...nodes){this.children.push(...nodes)},
  get outerHTML(){return `<${tag}>${this.children.map(child=>child.outerHTML).join('')||this.textContent}</${tag}>`}});
 const previous=globalThis.document;
 globalThis.document={createElement:element};
 foundry.applications={api:{DialogV2:{wait:async options=>{dialogs.push(options);return null}}}};
 t.after(()=>{delete foundry.applications;if(previous===undefined)delete globalThis.document;else globalThis.document=previous;});
 const f=fixture({total:2,nativeDialog:true});await f.click();
 assert.equal(dialogs.length,1);assert.deepEqual(f.calls,[]);
 const list=dialogs[0].content.match(/<ol>(.*?)<\/ol>/)?.[1];
 assert.deepEqual([...list.matchAll(/<li>(.*?)<\/li>/g)].map(match=>match[1]),['enemy0','enemy1']);
 assert.match(dialogs[0].content,/本回合第几次攻击<select name="map"><option value="0">第 1 次（\+18）<\/option><option value="1">第 2 次（MAP -5，\+13）<\/option>/);
 assert.doesNotMatch(dialogs[0].content,/多重攻击减值/);
});

test('the original private card bounds the check audience and its progress contains no enemy or result',async()=>{
 const f=fixture();f.message.whisper=['gm'];f.message.blind=true;await f.click();assert.deepEqual(f.errors,[]);
 for(const card of f.cards){assert.deepEqual(card.whisper,['gm']);assert.equal(card.blind,true);assert.equal(card.flags.pf2e.context.messageMode,'blind');}
 for(const write of f.writes){
  const receipt=write['flags.'+MODULE_ID+'.whirlwindStrike'];
  if(receipt)assert.deepEqual(Object.keys(receipt).sort(),['completed','map','runId','state','total']);
 }
});

test('local mode warns the GM about the Toolbelt target picker only when that module is enabled',async()=>{
 const f=fixture({total:1});f.game.modules.set(MODULE_ID,{api:{capabilities:{mode:'local'}}});await f.click();
 assert.doesNotMatch(f.render().textContent,/Toolbelt/);
 f.game.modules.set('pf2e-toolbelt',{active:true});assert.doesNotMatch(f.render().textContent,/Toolbelt/);
 f.game.user.isGM=true;assert.match(f.render().textContent,/精简模式.*Toolbelt.*该次打击的目标/);
 f.game.modules.get(MODULE_ID).api.capabilities.mode='full';assert.doesNotMatch(f.render().textContent,/Toolbelt/);
});

test('deferred Forceful damage uses each original attack order, including prior misses',async()=>{
 const f=fixture({setup:({weapons})=>({weapon:weapons[0].value,map:0}),roll:(index,data)=>{
  if(index===0)data.flags.pf2e.context.outcome='failure';
 }});
 f.item.system.traits.value.push('forceful');await f.click();assert.deepEqual(f.errors,[]);
 const [third,second,first]=f.cards.toReversed().map(c=>c.flavor);
 assert.match(third,/本活动第 3 击.*叠劲第3\+次攻击/);assert.doesNotMatch(third,/叠劲第二次攻击/);
 assert.match(second,/本活动第 2 击.*叠劲第二次攻击.*叠劲第3\+次攻击/);assert.match(second,/Shift/);
 assert.doesNotMatch(first,/叠劲/);assert.doesNotMatch(f.render().textContent,/叠劲/,'each strike card carries its own Forceful note');
 assert.ok(f.cards.every(c=>c.flavor.startsWith('<h4>原生打击</h4>')));
});

test('starting MAP never identifies which weapon the actor used before this activity',async()=>{
 for(const map of [1,2]){
  const f=fixture({setup:({weapons})=>({weapon:weapons[0].value,map})});
  f.item.system.traits.value.push('forceful');await f.click();
  assert.match(f.cards[0].flavor,/本活动第 1 击.*此前.*这把武器.*叠劲第二次攻击.*叠劲第3\+次攻击/);
  assert.match(f.cards[1].flavor,/本活动第 2 击.*叠劲第二次攻击.*叠劲第3\+次攻击/);
  assert.deepEqual(f.calls.map(c=>c.map),[map,map,map]);
 }
 const normal=fixture();await normal.click();assert.ok(normal.cards.every(c=>!c.flavor.includes('叠劲')));assert.doesNotMatch(normal.render().textContent,/叠劲/);
});
