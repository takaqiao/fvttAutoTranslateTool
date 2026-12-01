import test from 'node:test';
import assert from 'node:assert/strict';
import {createDamageUndo} from '../scripts/damage-undo.mjs';
import {renderNativeDamageReceipt} from '../scripts/shield-warden.mjs';

const SOURCE='<section class="damage-taken"><span class="statements">阿罗受到 7 点伤害。</span><button type="button" data-action="revertDamage"></button></section>';
const UNDO='button[data-action="revertDamage"]';
const tick=()=>new Promise(resolve=>setImmediate(resolve));
const element=tag=>({tag,dataset:{},children:[],text:'',
 get textContent(){return this.text+this.children.map(node=>typeof node==='string'?node:node.textContent).join('')},set textContent(value){this.text=value;this.children=[]},
 setAttribute(name,value){this[name]=value},append(...nodes){this.children.push(...nodes)},addEventListener(name,fn){this[name]=fn}});

// Records what revertedDamageContent does to the stored content instead of parsing real HTML.
function parseContent(html){
 const statements=[];let button=html.includes('data-action="revertDamage"');
 return {querySelector:selector=>selector==='span.statements'?{classList:{add:name=>statements.push(name)}}:selector===UNDO&&button?{remove(){button=false}}:null,
  body:{get innerHTML(){return JSON.stringify({source:html,statements,button})}}};
}

function fixture({gmOnline=true,socketlib=true,isHealing=false}={}){
 const gm={id:'gm',isGM:true},player={id:'player',isGM:false},partner={id:'partner',isGM:false},bystander={id:'bystander',isGM:false};
 const users=new Map([gm,player,partner,bystander].map(user=>[user.id,user]));users.activeGM=gmOnline?gm:null;
 const heals=[],writes=[],notices=[],errors=[],handlers=new Map(),writers=new Set([gm]);
 let gate=Promise.resolve(),failure=null;
 const actor={uuid:'Actor.hero',name:'阿罗',owners:[player,partner],
  testUserPermission(user,level){return level==='OWNER'&&(user.isGM||this.owners.includes(user))},
  async undoDamage(applied){heals.push(applied)}};
 const message={id:'receipt',content:SOURCE,speakerActor:actor,author:gm,visible:true,isContentVisible:true,whisper:[],
  flags:{pf2e:{context:{type:'damage-taken'},appliedDamage:{uuid:actor.uuid,isHealing,shield:null,persistent:[],updates:[{path:'system.attributes.hp.value',value:7}]}}},
  canUserModify:(user,action)=>action==='update'&&writers.has(user),
  async update(changes){
   await gate;if(failure)throw failure;
   writes.push(changes);this.flags.pf2e.appliedDamage.isReverted=changes['flags.pf2e.appliedDamage.isReverted'];this.content=changes.content;
  }};
 const messages=new Map([[message.id,message]]),i18n={format:(key,data)=>`${key}|${data.actor}`};
 const server=createDamageUndo({game:{user:gm,users,messages,i18n},fromUuidSync:uuid=>uuid===actor.uuid?actor:null,parseContent,onError:error=>errors.push(['gm',error.message])});
 server.register({socket:{register:(name,fn)=>handlers.set(name,fn)}});
 const handler=user=>handlers.get('damage-undo:revert').call({socketdata:{userId:user.id}},message.id);
 function client(user){
  const game={user,users,messages,i18n};
  const undo=createDamageUndo({game,info:text=>notices.push(['info',user.id,text]),warn:text=>notices.push(['warn',user.id,text]),onError:error=>errors.push([user.id,error.message])});
  if(socketlib)undo.register({socket:{register(){},executeAsUser:(name,userId,...args)=>{assert.equal(userId,users.activeGM?.id);return handlers.get(name).call({socketdata:{userId:user.id}},...args)}}});
  const listeners=[],lines=[];
  const button={disabled:false,removed:false,closest:selector=>selector===UNDO?button:null,remove(){this.removed=true}};
  const root={querySelector:selector=>selector===UNDO?(button.removed?null:button):selector==='[data-tpa-damage-undo]'?lines[0]??null:null,
   append:node=>lines.push(node),addEventListener:(type,fn,options)=>listeners.push({type,fn,options}),ownerDocument:{createElement:element}};
  renderNativeDamageReceipt(message,root,game,undo);
  // The target is the icon inside the button, as in a real click.
  const click=()=>{
   const event={target:{closest:selector=>button.closest(selector)},prevented:false,stopped:false,preventDefault(){this.prevented=true},stopPropagation(){this.stopped=true}};
   const done=Promise.all(listeners.filter(entry=>entry.type==='click'&&entry.options?.capture).map(entry=>entry.fn(event)));
   return {event,done};
  };
  return {button,lines,listeners,click,text:()=>lines.map(line=>line.textContent).join(' ')};
 }
 return {gm,player,partner,bystander,users,actor,message,heals,writes,notices,errors,writers,handler,client,
  holdWrites(){let release;gate=new Promise(resolve=>release=resolve);return release},failWrites(error){failure=error}};
}

for(const isHealing of [false,true])test(`an owner's ${isHealing?'healing':'damage'} Undo is carried out once by the active GM and the clicker sees the native notice`,async()=>{
 const f=fixture({isHealing}),gmCard=f.client(f.gm);
 assert.equal(gmCard.button.removed,false);assert.deepEqual(gmCard.listeners,[]);
 const card=f.client(f.player);
 assert.equal(card.button.removed,false);assert.equal(card.text(),'');
 const first=card.click(),again=card.click();
 assert.equal(first.event.stopped,true);assert.equal(first.event.prevented,true);assert.equal(card.button.disabled,true);
 await Promise.all([first.done,again.done]);
 assert.deepEqual(f.heals,[f.message.flags.pf2e.appliedDamage]);
 assert.equal(f.writes.length,1);assert.equal(f.writes[0]['flags.pf2e.appliedDamage.isReverted'],true);
 assert.deepEqual(JSON.parse(f.writes[0].content),{source:SOURCE,statements:['reverted'],button:false});
 assert.deepEqual(f.notices,[['info','player',`PF2E.RevertDamage.${isHealing?'Healing':'Damage'}Message|阿罗`]]);
 assert.deepEqual(f.errors,[]);
});

test('the GM refuses an Undo request from a user who does not own the damaged actor',async()=>{
 const f=fixture(),card=f.client(f.bystander);
 // A reader who does not own the actor loses the button without an ask-the-GM line.
 assert.equal(card.button.removed,true);assert.equal(card.text(),'');
 const result=await f.handler(f.bystander);
 assert.equal(result.ok,false);assert.match(result.error,/拥有者/);
 assert.deepEqual(f.heals,[]);assert.deepEqual(f.writes,[]);
});

test('an Undo request for a card that is already reverted restores nothing',async()=>{
 const f=fixture(),card=f.client(f.player);
 f.message.flags.pf2e.appliedDamage.isReverted=true;
 assert.deepEqual(await f.handler(f.player),{ok:true,value:{reverted:false}});
 await card.click().done;
 assert.deepEqual(f.heals,[]);assert.deepEqual(f.writes,[]);
 assert.deepEqual(f.notices,[['info','player','这次伤害已经撤销。']]);
});

test('with no active GM, a player who cannot write the card keeps the ask-the-GM line and an author keeps native Undo',async()=>{
 const f=fixture({gmOnline:false}),card=f.client(f.player);
 assert.equal(card.button.removed,true);assert.equal(card.text(),'请 GM 撤销。');
 f.writers.add(f.player);
 const author=f.client(f.player),{event,done}=author.click();await done;
 assert.equal(author.button.removed,false);assert.equal(event.stopped,false);assert.equal(event.prevented,false);
 assert.deepEqual(f.heals,[]);assert.deepEqual(f.notices,[]);
});

test('a GM who leaves after the card rendered turns the click into the ask-the-GM line',async()=>{
 const f=fixture(),card=f.client(f.player);
 f.users.activeGM=null;
 const {event,done}=card.click();await done;
 assert.equal(event.stopped,true);assert.equal(card.button.removed,true);assert.equal(card.text(),'请 GM 撤销。');
 assert.deepEqual(f.notices,[['warn','player','撤销没有完成，请 GM 在那张伤害卡上撤销。']]);assert.deepEqual(f.heals,[]);
});

test('without socketlib a player who cannot write the card keeps the ask-the-GM line',()=>{
 const f=fixture({socketlib:false}),card=f.client(f.player);
 assert.equal(card.button.removed,true);assert.equal(card.text(),'请 GM 撤销。');
 assert.deepEqual(card.listeners,[]);assert.deepEqual(f.heals,[]);
});

test('two owners clicking the same card at once restore health only once',async()=>{
 const f=fixture(),release=f.holdWrites(),mine=f.client(f.player),theirs=f.client(f.partner);
 const first=mine.click(),second=theirs.click();
 await tick();
 assert.equal(f.heals.length,1);assert.deepEqual(f.writes,[]);
 release();await Promise.all([first.done,second.done]);
 assert.equal(f.heals.length,1);assert.equal(f.writes.length,1);
 assert.deepEqual(f.notices,[['info','player','PF2E.RevertDamage.DamageMessage|阿罗'],['info','partner','这次伤害已经撤销。']]);
});

test('a card write that fails after the heal does not let a retry heal again',async()=>{
 const f=fixture(),card=f.client(f.player);
 f.failWrites(Error('write rejected'));
 await card.click().done;
 assert.equal(card.button.disabled,true);assert.deepEqual(f.notices,[['warn','player','撤销没有完成，请 GM 在那张伤害卡上撤销。']]);
 assert.deepEqual(f.errors,[['gm','write rejected'],['player','write rejected']]);
 assert.deepEqual(await f.handler(f.partner),{ok:true,value:{reverted:false}});
 assert.equal(f.heals.length,1);
});
