import test from 'node:test';
import assert from 'node:assert/strict';
import {createReactionBudget,addWaiveReactionOption} from '../scripts/reaction-budget.mjs';
import {isAlreadyHandled,isUserFacing} from '../scripts/errors.mjs';
import {MODULE_ID as M} from '../scripts/rules.mjs';

function fakeDocument(){
 return {createElement:tag=>({tag,children:[],dataset:{},listeners:{},text:'',
  get textContent(){return this.text+this.children.map(node=>typeof node==='string'?node:node.textContent).join('')},set textContent(value){this.text=value;this.children=[]},
  setAttribute(name,value){this[name]=value},append(...nodes){this.children.push(...nodes)},addEventListener(type,fn){this.listeners[type]=fn}})};
}
function chatCard(){
 const ownerDocument=fakeDocument(),content=ownerDocument.createElement('div'),root=ownerDocument.createElement('li');
 return Object.assign(root,{ownerDocument,content,querySelector:selector=>selector==='.message-content'?content:null,
  lines:()=>root.children.filter(node=>node.className==='tpa-card-status').flatMap(block=>block.children.map(row=>row.textContent)),
  buttons:()=>root.children.filter(node=>node.className?.includes('tpa-card-buttons')).flatMap(section=>section.children)});
}
const click=button=>button.listeners.click({preventDefault(){},stopPropagation(){}},button);
function tracker(f,budget=f.budget){
 const ownerDocument=fakeDocument(),panels=[],rows=[];
 const root={ownerDocument,querySelectorAll:()=>panels,
  querySelector:selector=>({after(panel){rows.push(selector);panels.push(panel);}})};
 const hooks=new Map();budget.register({Hooks:{on:(name,fn)=>hooks.set(name,fn),off(){}}});
 hooks.get('renderCombatTracker')({viewed:f.combat},root);
 return {rows,panels};
}
function patch(document,changes){
 for(const [path,value]of Object.entries(changes)){
  const keys=path.split('.');let at=document;
  for(const key of keys.slice(0,-1))at=at[key]??={};
  at[keys.at(-1)]=structuredClone(value);
 }
}

function encounter(){
 const gm={id:'gm',isGM:true},player={id:'player',isGM:false},users=new Map([[gm.id,gm],[player.id,player]]);users.activeGM=gm;
 const fighter={uuid:'Actor.fighter',id:'fighter',name:'战士',type:'character',hasPlayerOwner:true,items:[],flags:{},testUserPermission:u=>u===gm||u===player,
  system:{resources:{reactions:{max:1}}},attributes:{shield:{itemId:'shield',raised:true}},hitPoints:{value:22}};
 const token={id:'fighter',name:'战士',uuid:'Scene.map.Token.fighter',documentName:'Token',actor:fighter};
 const combatant={id:'fighter',actor:fighter,token,flags:{'pf2e-reaction':{state:true}},async update(changes){patch(this,changes)}};
 const combat={id:'encounter',started:true,round:2,turn:0,turns:[combatant]};
 const game={user:gm,users,combat,combats:new Map([[combat.id,combat]]),messages:new Map([['damage',{id:'damage',isDamageRoll:true,rolls:[{}],logged:true}]]),modules:new Map([['pf2e-reaction',{active:true}]])};
 const hooks=new Map(),errors=[],notices=[],warnings=[],documents=new Map([[fighter.uuid,fighter],[token.uuid,token]]);
 const budget=createReactionBudget({game,fromUuid:async uuid=>documents.get(uuid),getRollContext:()=>({messageId:'damage',rollIndex:0}),onError:e=>errors.push(e),notify:text=>warnings.push(text),inform:text=>notices.push(text)});
 budget.register({Hooks:{on:(name,fn)=>hooks.set(name,fn),off(){}}});
 const as=user=>{game.user=user;};
 const render=(message=game.messages.get('damage'))=>{const root=chatCard();hooks.get('renderChatMessageHTML')(message,root);return root;};
 const ledger=()=>combatant.flags[M]?.reactionBudget?.entries??[];
 function reactionCard(id,{name='反应打击',flags={}}={}){
  const item={id,actor:fighter,name,slug:'reactive-strike',system:{actionType:{value:'reaction'}}};
  const message={id,author:gm,actor:fighter,item,speaker:{actor:fighter.id,scene:'map',token:token.id},rolls:[],flavor:'',flags:{pf2e:{origin:{uuid:`Actor.fighter.Item.${id}`}},...flags},async update(changes){patch(this,changes)}};
  game.messages.set(id,message);return message;
 }
 return {gm,player,fighter,token,combatant,combat,game,hooks,errors,notices,warnings,budget,as,render,ledger,reactionCard};
}
async function uncertainBlock(f){
 // Native damage ran, but no damage-taken card arrived to prove the result.
 await f.budget.applyDamage(f.fighter,{token:f.token,damage:8,shieldBlockRequest:true},async()=>f.fighter);
 assert.equal(f.ledger()[0].shield.needsReview,true);assert.equal(f.combatant.flags['pf2e-reaction'].state,false);
}

test('the actor sheet gains nothing: no sheet hook is registered, even on a creature sheet',()=>{
 const f=encounter(),goblin={uuid:'Actor.goblin',id:'goblin',type:'npc',hasPlayerOwner:false,testUserPermission:()=>true};
 f.combat.turns.push({id:'goblin',actor:goblin,token:{uuid:'Scene.map.Token.goblin',name:'地精'},flags:{}});
 const sheet=chatCard();
 for(const [name,fn]of f.hooks)if(/Sheet/.test(name))fn({actor:goblin},sheet);
 assert.deepEqual([...f.hooks.keys()].filter(name=>/Sheet/.test(name)),[]);assert.equal(sheet.content.children.length,0);
});

test('a GM-run creature records no reaction card and its Shield Block applies like native PF2e',async()=>{
 const f=encounter(),card=f.reactionCard('reactive');
 assert.equal(await f.budget.record(card,f.gm.id),true,'a player-owned fighter records the same card');
 f.combatant.flags={'pf2e-reaction':{state:false}};delete card.flags[M];
 Object.assign(f.fighter,{hasPlayerOwner:false,name:'地精',testUserPermission:u=>u===f.gm});
 assert.equal(await f.budget.record(card,f.gm.id),false);assert.deepEqual(f.ledger(),[]);assert.equal(card.flags[M],undefined);
 const params={token:f.token,damage:8,shieldBlockRequest:true};let calls=0;
 assert.equal(f.budget.needsDamage(f.fighter,params),false);
 await f.budget.applyDamage(f.fighter,params,async next=>{calls++;assert.equal(next,params);return f.fighter});
 assert.equal(calls,1);assert.deepEqual(f.ledger(),[]);assert.equal(f.combatant.flags['pf2e-reaction'].state,false);assert.deepEqual(f.errors,[]);
});

test('an unproven block asks the current GM on the damage card; owners only see the question',async()=>{
 const f=encounter();await uncertainBlock(f);
 assert.equal(f.errors.length,1);assert.ok(isUserFacing(f.errors[0]));assert.equal(f.errors[0].message,'请 GM 在伤害卡上确认这次格挡。');
 const question=['没能确认战士这次有没有用盾牌格挡。','下一步（GM）：在本卡上确认。'];
 const gmView=f.render();assert.deepEqual(gmView.lines(),question);assert.deepEqual(gmView.buttons().map(b=>b.textContent),['算作已格挡','没格挡，退回反应']);
 f.as(f.player);const ownerView=f.render();assert.deepEqual(ownerView.lines(),question);assert.deepEqual(ownerView.buttons(),[]);
 f.as({id:'stranger',isGM:false});assert.deepEqual(f.render().children,[]);
});

test('native Undo saves the message body without GM review controls or private names',async()=>{
 const f=encounter();
 const message=await f.budget.applyDamage(f.fighter,{token:f.token,damage:8,shieldBlockRequest:true},async params=>{
  const receipt={id:'receipt',actor:f.fighter,author:f.gm,speaker:{scene:'map',token:'fighter',actor:'fighter'},
   content:'<section>受击</section>',flags:{pf2e:{context:{type:'damage-taken',options:[...params.rollOptions]},appliedDamage:{uuid:f.fighter.uuid}}}};
  f.game.messages.set(receipt.id,receipt);f.hooks.get('createChatMessage')(receipt,{},f.gm.id);
  return receipt;
 });
 const gmCard=f.render(message);assert.equal(gmCard.buttons().length,2);assert.deepEqual(f.render().buttons(),[]);
 message.flags.pf2e.appliedDamage.isReverted=true;message.content+=gmCard.content.textContent;
 assert.equal(message.content,'<section>受击</section>');
 f.as(f.player);assert.deepEqual(f.render(message).buttons(),[]);
 f.combat.round++;assert.deepEqual(f.render(message).lines(),[]);assert.equal(message.content,'<section>受击</section>');
});

test('GM handoff redraws the open review, deleting its last card reveals the initiative fallback',async t=>{
 const f=encounter();await uncertainBlock(f);
 const previous=globalThis.ui,drawn=[];let trackerRenders=0;
 t.after(()=>{globalThis.ui=previous;});
 globalThis.ui={chat:{updateMessage:message=>drawn.push(message.id)},combat:{rendered:true,render(){trackerRenders++}}};
 f.game.users.activeGM={id:'next',isGM:true};f.hooks.get('userConnected')(f.game.users.activeGM,true);
 assert.deepEqual(drawn,['damage']);assert.deepEqual(f.render().buttons(),[]);
 f.game.users.activeGM=f.gm;f.hooks.get('updateUser')(f.gm,{role:4});assert.deepEqual(drawn,['damage','damage']);
 const message=f.game.messages.get('damage');f.game.messages.clear();await f.hooks.get('deleteChatMessage')(message,{},f.gm.id);
 assert.equal(trackerRenders,1);assert.equal(f.ledger()[0].shield.state,'pending');
 const [confirm]=tracker(f).panels[0].children[1].children;await click(confirm);
 assert.equal(f.ledger()[0].shield.state,'used');assert.deepEqual(tracker(f).panels,[]);
});

test('"没格挡，退回反应" releases the ledger and Reaction Checker once, then shows the result without buttons',async()=>{
 const f=encounter();await uncertainBlock(f);f.errors.length=0;
 const [,refund]=f.render().buttons();
 await Promise.all([click(refund),click(refund)]);
 assert.deepEqual(f.ledger(),[]);assert.equal(f.combatant.flags['pf2e-reaction'].state,true);assert.equal(f.budget.available(f.fighter),true);
 const outcomes=f.combatant.flags[M].shieldReactionOutcomes;assert.equal(outcomes.length,1);assert.equal(outcomes[0].state,'released');assert.equal(outcomes[0].gmDecision,true);
 assert.equal(f.errors.length,1);assert.ok(isAlreadyHandled(f.errors[0]),'the second click is a quiet no-op');
 f.combatant.flags['pf2e-reaction'].state=false;await click(refund);assert.equal(f.combatant.flags['pf2e-reaction'].state,false,'a stale button never refunds twice');
 const after=f.render();assert.deepEqual(after.lines(),['没格挡，反应已退回。']);assert.deepEqual(after.buttons(),[]);
});

test('"算作已格挡" keeps the reaction spent and shows the result',async()=>{
 const f=encounter();await uncertainBlock(f);
 const [blocked,refund]=f.render().buttons();
 await Promise.all([click(blocked),click(refund)]);
 assert.equal(f.ledger()[0].shield.state,'used');assert.equal(f.combatant.flags['pf2e-reaction'].state,false);assert.equal(f.budget.available(f.fighter),false);
 assert.equal(f.combatant.flags[M].shieldReactionOutcomes.length,1);
 const after=f.render();assert.deepEqual(after.lines(),['已格挡，反应已用。']);assert.deepEqual(after.buttons(),[]);
});

test('once the round moves on, the open question leaves the card',async()=>{
 const f=encounter();await uncertainBlock(f);const [,refund]=f.render().buttons();f.errors.length=0;
 f.combat.round=3;const later=f.render();assert.deepEqual(later.lines(),[]);assert.deepEqual(later.buttons(),[]);
 await click(refund);assert.equal(f.errors.length,1);assert.ok(isUserFacing(f.errors[0]));assert.equal(f.combatant.flags['pf2e-reaction'].state,false);
});

for(const borrowed of [false,true])test(`a cardless ${borrowed?'borrowed':'personal'} block can be settled from its payer in initiative after reconnect`,async()=>{
 const f=encounter();f.game.messages.clear();await uncertainBlock(f);
 assert.match(f.errors[0].message,/遭遇追踪器.*持盾者/);
 // A prior session stored the ledger. The Warden effect and recipient token can already be gone.
 f.combatant.flags=structuredClone(f.combatant.flags);
 if(borrowed)f.ledger()[0].shield.warden={targetActorUuid:'Actor.ally',targetTokenId:'ally',effectId:'expired'};
 const budget=createReactionBudget({game:f.game,onError:e=>f.errors.push(e)});
 f.as(f.player);assert.deepEqual(tracker(f,budget).panels,[]);
 f.as(f.gm);const {panels,rows}=tracker(f,budget);assert.deepEqual(rows,['li.combatant[data-combatant-id="fighter"]']);
 assert.equal(panels.length,1);assert.match(panels[0].textContent,borrowed?/战士保护受击者/:/确认战士/);
 const [,refund]=panels[0].children[1].children;
 await Promise.all([click(refund),click(refund)]);
 assert.equal(f.ledger().length,0);assert.equal(f.combatant.flags['pf2e-reaction'].state,true);
 assert.equal(f.combatant.flags[M].shieldReactionOutcomes.length,1);assert.deepEqual(tracker(f,budget).panels,[]);
});

test('initiative skips reviews with a card, an expired epoch or a replaced payer token',async()=>{
 const f=encounter();await uncertainBlock(f);assert.deepEqual(tracker(f).panels,[]);
 f.game.messages.clear();const [,refund]=tracker(f).panels[0].children[1].children;
 f.combat.round++;assert.deepEqual(tracker(f).panels,[]);await click(refund);
 f.combat.round--;f.combatant.token={...f.token,uuid:'Scene.map.Token.replacement'};assert.deepEqual(tracker(f).panels,[]);
 await click(refund);assert.equal(f.ledger()[0].shield.state,'pending');assert.equal(f.combatant.flags['pf2e-reaction'].state,false);
});

test('only the current GM sees the buttons; another GM sees the question',async()=>{
 const f=encounter();await uncertainBlock(f);
 f.as({id:'assistant',isGM:true});f.fighter.testUserPermission=()=>true;
 const view=f.render();assert.equal(view.lines().length,2);assert.deepEqual(view.buttons(),[]);
});

test('deleting a recorded reaction card this round refunds it; claimed reactions stay',async()=>{
 const f=encounter(),shown=f.reactionCard('shown'),battle=f.reactionCard('battle');
 assert.equal(await f.budget.record(shown,f.gm.id),true);assert.equal(f.budget.available(f.fighter),false);
 f.game.messages.delete(shown.id);await f.hooks.get('deleteChatMessage')(shown,{},f.gm.id);
 assert.deepEqual(f.ledger(),[]);assert.equal(f.budget.available(f.fighter),true);
 f.combatant.flags[M].reactionBudget={epoch:'encounter:2',entries:[{type:'reaction',cost:1,slug:'demoralize',msgId:battle.id,claimKey:'battle:nonce'}]};
 battle.flags[M]={reactionBudget:{epoch:'encounter:2',actorUuid:f.fighter.uuid,combatantId:f.combatant.id}};
 f.game.messages.delete(battle.id);await f.hooks.get('deleteChatMessage')(battle,{},f.gm.id);
 assert.equal(f.ledger().length,1);assert.equal(f.budget.available(f.fighter),false);
});

test('deleting a card recorded in an earlier round leaves the current ledger alone',async()=>{
 const f=encounter(),old=f.reactionCard('old');
 assert.equal(await f.budget.record(old,f.gm.id),true);f.combat.round=3;
 const current={type:'reaction',cost:1,slug:'other',msgId:'old'};f.combatant.flags[M].reactionBudget={epoch:'encounter:3',entries:[current]};
 await f.hooks.get('deleteChatMessage')(old,{},f.gm.id);assert.deepEqual(f.ledger(),[current]);
});

for(const target of ['combatant','rejected message','completed message'])test(`deleting a reaction card during the ${target} update frees the reaction`,async()=>{
 const f=encounter(),shown=f.reactionCard('shown');
 const started=Promise.withResolvers(),resume=Promise.withResolvers();
 const delayed=target==='combatant'?f.combatant:shown;
 delayed.update=async function(changes){
  started.resolve();await resume.promise;
  if(target==='rejected message')throw Error('ChatMessage no longer exists');
  patch(this,changes);
 };
 const recording=f.budget.record(shown,f.gm.id);
 await started.promise;
 f.game.messages.delete(shown.id);
 const deletion=f.hooks.get('deleteChatMessage')(shown,{},f.gm.id);
 resume.resolve();await Promise.all([recording,deletion]);
 assert.deepEqual(f.ledger(),[]);assert.equal(f.budget.available(f.fighter),true);assert.deepEqual(f.errors,[]);
});

test('a delayed stamp cannot overwrite the next turn’s reaction ledger',async()=>{
 const f=encounter(),shown=f.reactionCard('shown');
 const current={type:'reaction',cost:1,slug:'other',msgId:'new'};
 shown.update=async changes=>{
  patch(shown,changes);f.combat.round++;
  f.combatant.flags[M]={reactionBudget:{epoch:'encounter:3',entries:[current]}};
 };
 assert.equal(await f.budget.record(shown,f.gm.id),false);
 assert.deepEqual(f.ledger(),[current]);
});

for(const when of ['during stamping','after recording'])test(`deleting a card ${when} cannot refund the actor named by a copied stamp`,async()=>{
 const f=encounter(),otherActor={...f.fighter,uuid:'Actor.other',id:'other'};
 const spent={type:'reaction',cost:1,slug:'reactive-strike',msgId:'shown'};
 const other={...f.combatant,id:'other',actor:otherActor,flags:{[M]:{reactionBudget:{epoch:'encounter:2',entries:[spent]}}}};
 f.combat.turns.push(other);f.combat.turn=1;
 const shown=f.reactionCard('shown',{flags:{[M]:{reactionBudget:{epoch:'encounter:2',combatantId:other.id,actorUuid:otherActor.uuid}}}});
 const remove=()=>{f.game.messages.delete(shown.id);return f.hooks.get('deleteChatMessage')(shown,{},f.gm.id)};
 if(when==='during stamping')shown.update=async()=>{await remove();throw Error('ChatMessage no longer exists')};
 await f.budget.record(shown,f.gm.id);
 if(when==='after recording')await remove();
 assert.deepEqual(f.ledger(),[]);assert.deepEqual(other.flags[M].reactionBudget.entries,[spent]);
});

test('a deletion during the ledger write keeps a reaction claim and a Shield Block payment',async()=>{
 const f=encounter(),deletions=[];
 f.combatant.update=async function(changes){
  const entry=changes[`flags.${M}.reactionBudget`].entries.at(-1),card=f.game.messages.get(entry.msgId);
  f.game.messages.delete(card.id);deletions.push(f.hooks.get('deleteChatMessage')(card,{},f.gm.id));
  patch(this,changes);
 };
 const claimed=f.reactionCard('claimed',{flags:{[M]:{reactionChecks:{kind:'reaction-use',nonce:'paid'}}}});
 const shield=f.reactionCard('payment');shield.item.slug='shield-block';
 await f.budget.record(claimed,f.gm.id);await f.budget.record(shield,f.gm.id);await Promise.all(deletions);
 assert.deepEqual(f.ledger(),[
  {type:'reaction',cost:1,slug:'reactive-strike',msgId:'claimed',claimKey:'check:paid'},
  {type:'reaction',cost:1,slug:'shield-block',msgId:'payment'},
 ]);
 assert.equal(f.budget.available(f.fighter),false);
});

test('the GM chat menu "不算反应" sets a recorded card to zero for this round only',async()=>{
 const f=encounter(),shown=f.reactionCard('shown'),entries=[];
 addWaiveReactionOption(entries,()=>f.budget);const [option]=entries,li={dataset:{messageId:shown.id}};
 assert.equal(option.label,'不算反应');assert.equal(option.visible(li),false,'an unrecorded card has no entry');
 await f.budget.record(shown,f.gm.id);assert.equal(option.visible(li),true);
 f.as(f.player);assert.equal(option.visible(li),false);f.as(f.gm);
 await option.onClick({},li);
 assert.equal(f.budget.available(f.fighter),true);assert.equal(option.visible(li),false);assert.equal(f.ledger().length,1,'the card stays on record');
 assert.match(f.notices[0],/反应打击/);assert.deepEqual(f.errors,[]);
 f.combat.round=3;assert.equal(option.visible(li),false);
});

test('"不算反应" is not offered for claimed reactions or Shield Block cards',async()=>{
 const f=encounter(),entries=[];addWaiveReactionOption(entries,()=>f.budget);const [option]=entries;
 const stamp={reactionBudget:{epoch:'encounter:2',actorUuid:f.fighter.uuid,combatantId:f.combatant.id}};
 const claimed=f.reactionCard('claimed',{flags:{[M]:stamp}}),block=f.reactionCard('block',{flags:{[M]:structuredClone(stamp)}});
 f.combatant.flags[M]={reactionBudget:{epoch:'encounter:2',entries:[{type:'reaction',cost:1,slug:'glimpse-of-redemption',msgId:claimed.id,claimKey:'glimpse:nonce'},{type:'reaction',cost:1,slug:'shield-block',msgId:block.id}]}};
 assert.equal(option.visible({dataset:{messageId:claimed.id}}),false);assert.equal(option.visible({dataset:{messageId:block.id}}),false);
});

test('a refused block warns with the card that used the reaction and how to undo it',async()=>{
 const f=encounter(),shown=f.reactionCard('shown',{name:'反应打击'});
 await f.budget.record(shown,f.gm.id);f.combatant.flags['pf2e-reaction'].state=false;
 let calls=0;
 await assert.rejects(f.budget.applyDamage(f.fighter,{token:f.token,damage:8,shieldBlockRequest:true},async()=>{calls++}),error=>{
  assert.ok(isUserFacing(error));assert.match(error.message,/战士这一轮的反应已经用在「反应打击」上/);
  assert.match(error.message,/如果那张卡只是展示，GM 删掉它或右键选「不算反应」后再应用伤害。/);assert.doesNotMatch(error.message,/shown/);return true;
 });
 assert.equal(calls,0);assert.equal(f.warnings.length,1,'PF2e does not show the rejected damage');assert.match(f.warnings[0],/「反应打击」/);
});

test('a block refused only by Reaction Checker says so and offers no card to waive',async()=>{
 const f=encounter();f.combatant.flags['pf2e-reaction'].state=false;
 await assert.rejects(f.budget.applyDamage(f.fighter,{token:f.token,damage:8,shieldBlockRequest:true},async()=>assert.fail('applied damage')),error=>{
  assert.equal(error.message,'Reaction Checker 记着战士这一轮的反应已经用掉，不能再盾牌格挡；伤害还没应用。');return true;
 });
 assert.deepEqual(f.ledger(),[]);assert.equal(f.warnings.length,1);
});
