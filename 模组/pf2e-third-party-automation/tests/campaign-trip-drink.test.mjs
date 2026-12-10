import test from 'node:test';
import assert from 'node:assert/strict';
import {CAMPAIGN_SOURCES,createCampaignFeats,inspectKeenEye} from '../scripts/campaign-feats.mjs';
import {MODULE_ID as ID} from '../scripts/rules.mjs';

function update(changes){
 for(const [path,value] of Object.entries(changes)){
  const keys=path.split('.');let cursor=this;
  for(const key of keys.slice(0,-1))cursor=cursor[key]??={};
  cursor[keys.at(-1)]=structuredClone(value);
 }
 return this;
}
const D6='猛烈摔击：倒地＋1d6 钝击',D10='猛烈摔击：倒地＋1d10 钝击（武器骰）',ALLOW='GM 允许摔绊';
const tick=()=>new Promise(resolve=>setImmediate(resolve));
function fixture({amount=12,decision='heal',cancelDamage=false,weaponDie='d10',beforeTripDice,beforeProne,refresh,register=true}={}){
 const gm={id:'gm',isGM:true},assistant={id:'assistant',isGM:true},user={id:'player'},partner={id:'partner'},stranger={id:'stranger'};
 const docs=new Map(),game={user:gm,users:Object.assign(new Map([gm,assistant,user,partner,stranger].map(u=>[u.id,u])),{activeGM:gm}),messages:new Map(),actors:new Map(),pf2e:{DamageRoll:class {}}};
 const calls={choices:[],dice:[],prone:0,damage:0,heals:0,warnings:[]},hooks=new Map(),sockets=new Map(),errors=[];
 const actor=(id)=>({id,uuid:'Actor.'+id,type:'character',items:new Map(),flags:{},system:{attributes:{hp:{value:18,max:20}}},testUserPermission:u=>[gm,user,partner].includes(u),update});
 const pc=actor('pc'),target=actor('target');
 for(const a of [pc,target]){game.actors.set(a.id,a);docs.set(a.uuid,a);}
 const feat=(id,source,type='feat')=>{
  const item={id,uuid:pc.uuid+'.Item.'+id,actor:pc,sourceId:source,type,system:{}};
  pc.items.set(id,item);docs.set(item.uuid,item);return item;
 };
 const weapon=feat('blade','weapon','weapon');weapon.system={damage:{die:'d10'},equipped:{handsHeld:2},traits:{otherTags:['physical-ikon:barrows-edge']}};
 const crushing=feat('crashing',CAMPAIGN_SOURCES.crashing),activity=feat('slam',CAMPAIGN_SOURCES.slam);
 const origin={id:'pc',uuid:'Scene.s.Token.pc',actor:pc},token={id:'target',uuid:'Scene.s.Token.target',actor:target};
 docs.set(token.uuid,token);docs.set(origin.uuid,origin);pc.getActiveTokens=()=>[origin];
 function card(id,data={}){
  const message={id,author:user,speaker:{actor:pc.id},flags:{},update,...data};
  game.messages.set(id,message);return message;
 }
 const check=card('check',{item:weapon,blind:true,whisper:['gm']});
 const usage=card('use',{item:activity,flags:{[ID]:{
  campaignStrike:{status:'awaiting-damage',action:'slam',checkId:check.id,itemUuid:weapon.uuid,actorUuid:pc.uuid,targetUuid:target.uuid,targetTokenUuid:token.uuid,degree:2,map:1,tripWeaponDie:weaponDie},
  usage:{status:'waiting',action:'campaign:crashing-slam',userId:user.id,result:'摔击命中。',next:'在伤害卡上应用伤害，之后本卡会出现猛烈摔击按钮。'}}}});
 const damage=card('primary',{isDamageRoll:true,item:weapon,flags:{[ID]:{campaignAttackMessageId:check.id,campaignUsageId:usage.id,usageInput:{targetUuids:[token.uuid]}}}});
 const receipt=card('receipt',{author:gm,speaker:{actor:target.id},flags:{pf2e:{context:{type:'damage-taken',options:[`${ID}:source:${damage.id}:0`]},appliedDamage:{uuid:target.uuid,updates:amount?[{path:'system.attributes.hp.value',value:amount}]:[]}}}});
 target.hasCondition=()=>calls.prone>0;target.increaseCondition=async slug=>{assert.equal(slug,'prone');await beforeProne?.();calls.prone++;};
 target.applyDamage=async({item,rollOptions})=>{assert.equal(item,crushing);calls.damage++;card('trip-applied',{speaker:{actor:target.id},flags:{pf2e:{context:{type:'damage-taken',options:[...rollOptions]}}}});};
 const provider=createCampaignFeats({
  game,refresh,fromUuid:async id=>docs.get(id),choose:async({user:userDoc,prompt,choices})=>{
   calls.choices.push({user:userDoc.id,prompt,choices:choices.map(c=>c.value)});
   return decision;
  },
  runNative:async(_context,request)=>{
   calls.dice.push(request);
   await beforeTripDice?.();
   if(cancelDamage)return {status:'cancelled'};
   return {status:'rolled',privacy:request.minimumPrivacy,roll:{toMessage:async data=>card('trip-dice',{flags:data.flags})}};
  }
 });
 // A click on a player client reaches the GM handler one network hop later, as that player.
 const socket={register:(name,fn)=>sockets.set(name,fn),executeAsUser:async(name,userId,payload)=>{
  const from=game.user.id;await null;assert.equal(game.user,gm);assert.equal(userId,gm.id);
  return sockets.get(name).call({socketdata:{userId:from}},payload);
 }};
 // A client loading the world registers after the chat log has drawn its first cards.
 const registerAs=viewer=>{const before=game.user;game.user=viewer;try{provider.register({Hooks:{on:(name,fn)=>hooks.set(name,fn),off:()=>{}},socket,onError:error=>errors.push(error)})}finally{game.user=before}};
 if(register)registerAs(gm);
 const undo=async()=>{receipt.flags.pf2e.appliedDamage.isReverted=true;hooks.get('updateChatMessage')(receipt);await tick();};
 const doc={createElement:tag=>({tag,dataset:{},children:[],get childNodes(){return this.children},append(...nodes){this.children.push(...nodes)},setAttribute(){},addEventListener(type,fn){this[`on${type}`]=fn}})};
 const render=viewer=>{
  const content={children:[],append(node){this.children.push(node)}},root={ownerDocument:doc,querySelector:selector=>selector==='.message-content'?content:null};
  const before=game.user;game.user=viewer;try{hooks.get('renderChatMessageHTML')(usage,root)}finally{game.user=before}
  const buttons=[],walk=node=>{if(node?.tag==='button')buttons.push(node);for(const child of node?.children??[])walk(child)};walk(content);return buttons;
 };
 const labels=viewer=>render(viewer).map(button=>button.textContent);
 const press=(viewer,button)=>{const before=game.user;game.user=viewer;try{return button.onclick({preventDefault(){},stopPropagation(){}})}finally{game.user=before}};
 const click=(viewer,label)=>{const button=render(viewer).find(b=>b.textContent===label);assert.ok(button,`${viewer.id} sees ${label}`);return press(viewer,button)};
 const trip=(from,choice)=>sockets.get('campaign-slam-trip').call({socketdata:{userId:from.id}},{messageId:usage.id,choice});
 const state=()=>usage.flags[ID].campaignStrike,line=()=>usage.flags[ID].usage;
 return {game,gm,assistant,player:user,partner,stranger,pc,target,weapon,check,usage,receipt,calls,errors,card,feat,provider,registerAs,undo,token,render,labels,press,click,trip,state,line};
}

test('ordinary strikes inspect the campaign sources in one inventory pass',async()=>{
 const f=fixture();let scans=0;const values=f.pc.items.values.bind(f.pc.items);f.pc.items.values=()=>{scans++;return values()};
 const card=f.card('ordinary',{item:f.weapon,flags:{pf2e:{context:{type:'attack-roll',action:'strike'}}}});
 await f.provider.processCheck(card);assert.equal(scans,1);assert.equal(card.flags[ID],undefined);
});
test('unmarked damage does not resolve its item or target',async()=>{
 const f=fixture(),card=f.card('ordinary-damage',{isDamageRoll:true,flags:{pf2e:{context:{options:[]}}}});
 Object.defineProperty(card,'item',{get:()=>assert.fail('resolved an unmarked damage item')});
 await f.provider.linkDamageCard(card);
});
// strike-wrapper.mjs marks every damage roll made from an attack card, and dual
// strikes and spell combinations write the same marker.
const struck=(f,{taken})=>{
 f.feat('edge',CAMPAIGN_SOURCES.barrowsEdge);
 const target={token:f.token.uuid,actor:f.target.uuid},attack=f.card('attack',{item:f.weapon,flags:{pf2e:{context:{type:'attack-roll',action:'strike',outcome:'success',target}},...taken?{[ID]:{campaignCheck:true}}:{}}});
 return f.card('struck-damage',{isDamageRoll:true,item:f.weapon,flags:{pf2e:{context:{type:'damage-roll',target,options:[`${ID}:bear-attack:${attack.id}`]}}}});
};
test('damage marked for an attack the campaign feats did not take does not resolve its item',async()=>{
 const f=fixture(),card=struck(f,{taken:false});
 Object.defineProperty(card,'item',{get:()=>assert.fail('resolved the item of damage from an untaken attack')});
 await f.provider.linkDamageCard(card);assert.equal(card.flags[ID],undefined);
});
test('damage rolled from a taken Barrow\'s Edge attack is linked to that attack',async()=>{
 const f=fixture(),card=struck(f,{taken:true});
 await f.provider.linkDamageCard(card);assert.equal(card.flags[ID].campaignAttackMessageId,'attack');
});

const TRIP_READY={status:'waiting',result:'摔击命中，伤害已应用。',next:'想摔绊就点本卡的「猛烈摔击」按钮：目标倒地并受摔绊伤害。不摔绊就不用点。'};
const pick=(value,keys)=>Object.fromEntries(keys.map(key=>[key,value?.[key]]));
for(const [label,formula] of [[D6,'1d6[bludgeoning]'],[D10,'1d10[bludgeoning]']]){
 test(`applied Slam damage puts Crashing Slam buttons on the Slam card without a window; ${formula} knocks the target prone`,async()=>{
  const f=fixture();await f.provider.processDamageReceipt(f.receipt);await f.provider.processDamageReceipt(f.receipt);
  assert.equal(f.calls.choices.length,0);assert.deepEqual([f.calls.dice.length,f.calls.prone,f.calls.damage],[0,0,0]);
  assert.deepEqual(pick(f.state(),['status','receiptId','damageCardId','tripOptions']),{status:'trip-ready',receiptId:'receipt',damageCardId:'primary',tripOptions:['d6','d10']});
  assert.deepEqual(pick(f.line(),['status','result','next']),TRIP_READY);
  for(const viewer of [f.player,f.partner,f.gm])assert.deepEqual(f.labels(viewer),[D6,D10]);
  await f.click(f.player,label);
  assert.deepEqual(f.errors,[]);assert.equal(f.calls.dice[0].formula,formula);assert.equal(f.calls.dice[0].minimumPrivacy.blind,true);
  assert.deepEqual([f.calls.dice.length,f.calls.prone,f.calls.damage],[1,1,1]);
  assert.deepEqual(pick(f.state(),['status','trip','tripBy','tripDamageId','tripReceiptId']),{status:'done',trip:label===D6?'d6':'d10',tripBy:'player',tripDamageId:'trip-dice',tripReceiptId:'trip-applied'});
  assert.deepEqual(pick(f.line(),['status','result','next']),{status:'done',result:'目标已倒地，摔绊伤害见本卡。',next:null});
  assert.deepEqual(f.labels(f.player),[]);
  await f.undo();assert.equal(f.state().status,'reverted');assert.equal(f.calls.damage,1);
  assert.deepEqual(pick(f.line(),['status','result','next']),{status:'waiting',result:'打击伤害已撤销。',next:'GM 手动撤销摔绊伤害和倒地（摔绊伤害的记录见本卡）。'});
 });
}
test('a one-handed Slam offers only the 1d6 Crashing Slam button',async()=>{
 const f=fixture({weaponDie:null});await f.provider.processDamageReceipt(f.receipt);
 assert.deepEqual(f.state().tripOptions,['d6']);assert.deepEqual(f.labels(f.player),[D6]);
 await assert.rejects(f.trip(f.player,'d10'),/选项已失效/);assert.equal(f.calls.dice.length,0);
});
test('the trip die follows the Slam check and damage cards, not a damage-taken card kept to the GM',async()=>{
 const f=fixture();Object.assign(f.check,{blind:false,whisper:[]});f.receipt.whisper=[f.gm.id];
 await f.provider.processDamageReceipt(f.receipt);await f.click(f.player,D6);
 assert.deepEqual(f.errors,[]);assert.deepEqual(pick(f.calls.dice[0].minimumPrivacy,['blind','whisper']),{blind:false,whisper:[]});
});
test('a player who does not own the character neither sees nor can use the Crashing Slam buttons',async()=>{
 const f=fixture();await f.provider.processDamageReceipt(f.receipt);
 assert.deepEqual(f.labels(f.stranger),[]);
 await assert.rejects(f.trip(f.stranger,'d6'),/只有这个角色的玩家或 GM/);
 assert.deepEqual([f.calls.dice.length,f.calls.prone,f.calls.damage],[0,0,0]);assert.equal(f.state().status,'trip-ready');
});
test('another owner clicking while the Slam player is offline is told to wait and keeps the buttons',async()=>{
 const f=fixture();await f.provider.processDamageReceipt(f.receipt);f.player.active=false;
 await assert.rejects(f.trip(f.partner,'d6'),/发动摔击的玩家掷骰/);
 assert.deepEqual([f.calls.dice.length,f.calls.prone,f.calls.damage],[0,0,0]);assert.equal(f.state().status,'trip-ready');assert.deepEqual(f.labels(f.partner),[D6,D10]);
});
test('a zero-damage Slam shows no Trip until the GM allows it on the card',async()=>{
 const f=fixture({amount:0});await f.provider.processDamageReceipt(f.receipt);
 assert.equal(f.calls.choices.length,0);assert.equal(f.state().status,'zero-damage');
 assert.deepEqual(pick(f.line(),['status','result','next']),{status:'waiting',result:'摔击命中，但实际伤害为 0，按规则不能摔绊。',next:'GM 决定是否放行：放行就点「GM 允许摔绊」，不放行就不用点。'});
 assert.deepEqual(f.labels(f.player),[]);assert.deepEqual(f.labels(f.gm),[ALLOW]);
 await assert.rejects(f.trip(f.player,'allow'),/只有 GM/);
 await assert.rejects(f.trip(f.player,'d6'),{name:'AlreadyHandledError'});assert.equal(f.calls.dice.length,0);
 await f.click(f.gm,ALLOW);assert.deepEqual(f.errors,[]);
 assert.equal(f.state().status,'trip-ready');assert.equal(f.state().allowedBy,'gm');
 assert.deepEqual(pick(f.line(),['status','result','next']),{...TRIP_READY,result:'摔击命中，实际伤害为 0，GM 已允许摔绊。'});
 assert.deepEqual(f.labels(f.gm),[D6,D10]);
 await f.click(f.player,D6);assert.deepEqual([f.calls.dice.length,f.calls.prone,f.calls.damage],[1,1,1]);
});
test('a double click, a second owner and a stale button settle Crashing Slam once',async()=>{
 const f=fixture();await f.provider.processDamageReceipt(f.receipt);
 const [button]=f.render(f.player);await Promise.all([f.press(f.player,button),f.press(f.player,button)]);
 assert.deepEqual(f.errors,[]);assert.deepEqual([f.calls.dice.length,f.calls.prone,f.calls.damage],[1,1,1]);
 const g=fixture();await g.provider.processDamageReceipt(g.receipt);
 const results=await Promise.allSettled([g.trip(g.player,'d6'),g.trip(g.partner,'d10'),g.trip(g.gm,'d6')]);
 assert.deepEqual(results.map(r=>r.status==='fulfilled'?'settled':r.reason.name),['settled','AlreadyHandledError','AlreadyHandledError']);
 assert.deepEqual([g.calls.dice.length,g.calls.prone,g.calls.damage],[1,1,1]);assert.equal(g.state().trip,'d6');
});
const UNDONE={status:'waiting',result:'打击伤害已撤销。',next:'重新应用伤害后会再出现按钮。'};
// Applying the damage card's damage again, after an undo, makes a new receipt.
const reapply=(f,id='receipt-again')=>f.card(id,{author:f.gm,speaker:{actor:f.target.id},flags:{pf2e:{context:{type:'damage-taken',options:[`${ID}:source:primary:0`]},appliedDamage:{uuid:f.target.uuid,updates:[{path:'system.attributes.hp.value',value:12}]}}}});
for(const [name,amount,allow] of [['trip-ready',12,false],['zero-damage',0,false],['GM-allowed zero-damage',0,true]])test(`undoing the Slam damage of a ${name} card before any click waits for the damage again, and applying it again brings the buttons back`,async()=>{
 const f=fixture({amount});await f.provider.processDamageReceipt(f.receipt);
 if(allow)await f.click(f.gm,ALLOW);
 await f.undo();
 // Foundry merges flag objects, so the cleared fields must be written as null rather than left out.
 assert.deepEqual(pick(f.state(),['status','receiptId','damageCardId','tripOptions','allowedBy']),{status:'awaiting-damage',receiptId:null,damageCardId:null,tripOptions:null,allowedBy:null});
 assert.deepEqual(pick(f.line(),['status','result','next']),UNDONE);
 assert.deepEqual(f.labels(f.player),[]);assert.deepEqual(f.labels(f.gm),[]);
 await assert.rejects(f.trip(f.player,'d6'),{name:'AlreadyHandledError'});await assert.rejects(f.trip(f.gm,'allow'),{name:'AlreadyHandledError'});assert.equal(f.calls.dice.length,0);
 await f.provider.processDamageReceipt(reapply(f));
 assert.deepEqual(pick(f.state(),['status','receiptId','damageCardId','tripOptions']),{status:'trip-ready',receiptId:'receipt-again',damageCardId:'primary',tripOptions:['d6','d10']});
 assert.deepEqual(pick(f.line(),['status','result','next']),TRIP_READY);assert.deepEqual(f.labels(f.player),[D6,D10]);
 await f.click(f.player,D6);assert.deepEqual(f.errors,[]);
 assert.deepEqual([f.calls.dice.length,f.calls.prone,f.calls.damage],[1,1,1]);assert.equal(f.state().status,'done');
});
test('undoing the Slam damage while the trip die is being rolled stops before prone and damage',async()=>{
 let release;const f=fixture({beforeTripDice:()=>new Promise(resolve=>{release=resolve})});
 await f.provider.processDamageReceipt(f.receipt);
 const pending=f.trip(f.player,'d6');await tick();
 assert.equal(f.state().status,'rolling-trip');assert.deepEqual(f.labels(f.player),[]);
 await f.undo();release();await assert.rejects(pending,/没有摔绊/);await tick();
 assert.deepEqual([f.calls.dice.length,f.calls.prone,f.calls.damage],[1,0,0]);assert.equal(f.game.messages.has('trip-dice'),false);
 // The stopped roll put the card back to trip-ready before the queued undo read it.
 assert.equal(f.state().status,'awaiting-damage');assert.deepEqual(pick(f.line(),['status','result','next']),UNDONE);
});
test('an undo another GM recorded during the trip die is kept when the roll stops',async()=>{
 let release;const f=fixture({beforeTripDice:()=>new Promise(resolve=>{release=resolve})});
 await f.provider.processDamageReceipt(f.receipt);const pending=f.trip(f.player,'d6');await tick();
 f.receipt.flags.pf2e.appliedDamage.isReverted=true;f.usage.flags[ID].campaignStrike={...f.state(),status:'reverted'};
 release();await assert.rejects(pending,/没有摔绊/);
 assert.equal(f.state().status,'reverted');assert.deepEqual([f.calls.prone,f.calls.damage],[0,0]);assert.deepEqual(f.labels(f.player),[]);
});
test('cancelling the trip die brings the Crashing Slam buttons back without prone or damage',async()=>{
 const f=fixture({cancelDamage:true});await f.provider.processDamageReceipt(f.receipt);
 await f.click(f.player,D6);assert.match(f.errors[0].message,/取消/);
 assert.deepEqual([f.calls.dice.length,f.calls.prone,f.calls.damage],[1,0,0]);
 assert.equal(f.state().status,'trip-ready');assert.deepEqual(pick(f.line(),['status','result','next']),TRIP_READY);assert.deepEqual(f.labels(f.player),[D6,D10]);
});
test('a failure after the trip die is posted asks the GM to confirm and offers no second roll',async()=>{
 const f=fixture();f.target.increaseCondition=async()=>{throw new Error('connection lost')};
 await f.provider.processDamageReceipt(f.receipt);await assert.rejects(f.trip(f.player,'d6'),/connection lost/);
 assert.deepEqual(pick(f.state(),['status','tripDamageId']),{status:'applying-trip',tripDamageId:'trip-dice'});
 assert.deepEqual(pick(f.line(),['status','error','userFacing']),{status:'error',error:'摔绊伤害已掷出；目标是否倒地、摔绊伤害是否已应用待 GM 确认。',userFacing:true});
 assert.deepEqual(f.labels(f.player),[]);await assert.rejects(f.trip(f.player,'d6'),{name:'AlreadyHandledError'});assert.equal(f.calls.dice.length,1);
});
test('a Slam card from before the grip was recorded asks for a manual Crashing Slam and shows no buttons',async()=>{
 const f=fixture();delete f.usage.flags[ID].campaignStrike.tripWeaponDie;
 await f.provider.processDamageReceipt(f.receipt);
 assert.deepEqual(pick(f.state(),['status','trip']),{status:'done',trip:'manual'});
 assert.deepEqual(pick(f.line(),['status','result','next']),{status:'waiting',result:'摔击命中，伤害已应用。',next:'请按本次打击的实际握持与武器骰手动结算猛烈摔击。'});
 assert.deepEqual(f.labels(f.player),[]);assert.deepEqual(f.labels(f.gm),[]);
 assert.equal(f.calls.choices.length,0);assert.deepEqual([f.calls.prone,f.calls.damage],[0,0]);
 await f.undo();assert.deepEqual(pick(f.line(),['status','result','next']),{status:'waiting',result:'打击伤害已撤销。',next:'如果已经结算了摔绊，GM 手动撤销它。'});
});
const RESUME='摔绊中断了：重新给出按钮',UNCONFIRMED='摔绊伤害已掷出；目标是否倒地、摔绊伤害是否已应用待 GM 确认。';
// The GM client that was rolling the trip die reloaded or dropped: the card keeps the state it last wrote.
const stall=(f,changes={})=>{f.usage.flags[ID].campaignStrike={...f.state(),status:'rolling-trip',tripRun:'lost',...changes}};
test('a trip roll the GM client lost offers the elected GM a button that brings the Crashing Slam buttons back',async()=>{
 const f=fixture();await f.provider.processDamageReceipt(f.receipt);stall(f);
 assert.deepEqual(f.labels(f.gm),[RESUME]);
 for(const viewer of [f.assistant,f.player,f.partner,f.stranger])assert.deepEqual(f.labels(viewer),[]);
 await assert.rejects(f.trip(f.player,'resume'),/只有 GM/);
 await f.click(f.gm,RESUME);assert.deepEqual(f.errors,[]);
 assert.equal(f.state().status,'trip-ready');assert.deepEqual(pick(f.line(),['status','result','next']),TRIP_READY);assert.deepEqual(f.labels(f.player),[D6,D10]);
 await assert.rejects(f.trip(f.gm,'resume'),{name:'AlreadyHandledError'});
 await f.click(f.player,D6);assert.deepEqual([f.calls.dice.length,f.calls.prone,f.calls.damage],[1,1,1]);
});
test('a trip roll still running on the elected GM shows neither the recovery button nor the confirmation line',async()=>{
 let releaseDice,releaseProne;
 const f=fixture({beforeTripDice:()=>new Promise(resolve=>{releaseDice=resolve}),beforeProne:()=>new Promise(resolve=>{releaseProne=resolve})});
 await f.provider.processDamageReceipt(f.receipt);const pending=f.trip(f.player,'d6');await tick();
 assert.equal(f.state().status,'rolling-trip');assert.deepEqual(f.labels(f.gm),[]);
 releaseDice();await tick();
 assert.equal(f.state().status,'applying-trip');assert.deepEqual(f.labels(f.gm),[]);await tick();assert.deepEqual(pick(f.line(),['status','result','next']),TRIP_READY);
 releaseProne();await pending;
 assert.equal(f.state().status,'done');assert.deepEqual([f.calls.dice.length,f.calls.prone,f.calls.damage],[1,1,1]);
});
test('an older trip run that fails after a newer run took over the card leaves the newer state alone',async()=>{
 let release;const f=fixture({cancelDamage:true,beforeTripDice:()=>new Promise(resolve=>{release=resolve})});
 await f.provider.processDamageReceipt(f.receipt);const pending=f.trip(f.player,'d6');await tick();
 const newer={...f.state(),status:'rolling-trip',tripRun:'newer'};f.usage.flags[ID].campaignStrike=newer;
 release();await assert.rejects(pending,/取消/);
 assert.deepEqual(f.state(),newer);
});
for(const [name,changes] of [['the trip die was recorded',{tripDamageId:'trip-dice'}],['the trip die was posted but not yet recorded',{}]])test(`recovering a lost trip roll after ${name} is refused and asks the GM to confirm instead`,async()=>{
 const f=fixture();await f.provider.processDamageReceipt(f.receipt);
 f.card('trip-dice',{flags:{pf2e:{context:{type:'damage-roll',options:[`${ID}:trip:${f.usage.id}`]}},[ID]:{campaignUsageId:f.usage.id}}});
 stall(f,changes);
 await assert.rejects(f.trip(f.gm,'resume'),/已掷出/);
 assert.deepEqual(pick(f.state(),['status','tripDamageId']),{status:'applying-trip',tripDamageId:'trip-dice'});
 assert.deepEqual(pick(f.line(),['status','error']),{status:'error',error:UNCONFIRMED});
 assert.deepEqual(f.labels(f.gm),[]);assert.deepEqual(f.labels(f.player),[]);assert.equal(f.calls.dice.length,0);
});
test('a trip the GM client lost after the die was posted gets the confirmation line once and no buttons',async()=>{
 const f=fixture();await f.provider.processDamageReceipt(f.receipt);
 f.usage.flags[ID].campaignStrike={...f.state(),status:'applying-trip',trip:'d6',tripDamageId:'trip-dice'};
 let writes=0;const original=f.usage.update;f.usage.update=function(changes){writes++;return original.call(this,changes)};
 assert.deepEqual(f.labels(f.player),[]);assert.deepEqual(f.labels(f.assistant),[]);await tick();assert.equal(writes,0);
 assert.deepEqual(f.labels(f.gm),[]);f.labels(f.gm);await tick();
 assert.equal(writes,1);assert.equal(f.state().status,'applying-trip');assert.deepEqual(pick(f.line(),['status','error']),{status:'error',error:UNCONFIRMED});
 f.labels(f.gm);await tick();assert.equal(writes,1);
});
// After a reload the chat log draws its latest cards before ready, so before these hooks exist.
test('Slam cards drawn before the provider registers are redrawn once if they still offer this client a button',async()=>{
 for(const [viewer,expected] of [['gm',['use','zero','stalled','lost-die']],['assistant',['use','zero']],['player',['use']],['stranger',[]]]){
  const redrawn=[],f=fixture({register:false,refresh:message=>{redrawn.push(message.id)}});
  await f.provider.processDamageReceipt(f.receipt);f.usage.logged=true;
  const slam=(id,changes,{logged=true,result}={})=>f.card(id,{logged,flags:{[ID]:{campaignStrike:{...f.state(),...changes},...result?{campaignResult:result}:{}}}});
  slam('zero',{status:'zero-damage'});slam('stalled',{status:'rolling-trip',tripRun:'lost'});slam('lost-die',{status:'applying-trip',tripDamageId:'trip-dice'});
  slam('confirmed',{status:'applying-trip',tripDamageId:'trip-dice'},{result:UNCONFIRMED});slam('done',{status:'done',tripDamageId:'trip-dice'});slam('reverted',{status:'reverted'});
  slam('waiting',{status:'awaiting-damage'});slam('not-drawn',{},{logged:false});
  f.registerAs(f[viewer]);
  assert.deepEqual(redrawn,expected,viewer);
  if(viewer==='player')assert.deepEqual(f.labels(f.player),[D6,D10]);
 }
});
test('a completed legacy Slam can be reviewed after undo without applying another Trip',async()=>{
 const f=fixture();Object.assign(f.usage.flags[ID].campaignStrike,{receiptId:f.receipt.id,status:'done'});
 await f.undo();assert.equal(f.state().status,'reverted');assert.equal(f.line().next,'如果已经结算了摔绊，GM 手动撤销它。');
 await f.provider.processDamageReceipt(f.receipt);assert.equal(f.calls.dice.length,0);assert.equal(f.calls.prone,0);
});

test('ordinary damage undo visits chat once',async()=>{
 const f=fixture();
 const messages=f.game.messages,entries=messages.values.bind(messages);
 let visits=0;
 messages.values=function*(){for(const doc of entries()){visits++;yield doc}};
 await f.undo();
 assert.equal(visits,messages.size);assert.equal(f.usage.flags[ID].campaignStrike.status,'awaiting-damage');
});

test('undo finds a Drink card created while the original attack is being updated',async()=>{
 const f=fixture();
 f.check.flags[ID]={campaignDamage:[{receiptId:f.receipt.id}]};
 f.check.update=async function(changes){
  update.call(this,changes);
  f.card('new-drink',{flags:{[ID]:{campaignDrink:{receipts:[f.receipt.id]}}}});
 };
 await f.undo();
 assert.equal(f.check.flags[ID].campaignDamage[0].reverted,true);
 assert.deepEqual(f.game.messages.get('new-drink').flags[ID].campaignDrink.revertedReceipts,[f.receipt.id]);
});
test('base Slam and an unconfirmed Shatter hit leave the native Trip and conditions to the player',async()=>{
 const f=fixture({amount:0});f.pc.items.delete('crashing');assert.equal(f.provider.resolveAction(f.usage.item),null);
 f.usage.flags[ID].campaignStrike.action='shatter';await f.provider.processDamageReceipt(f.receipt);
 assert.equal(f.usage.flags[ID].campaignStrike.status,'awaiting-damage');assert.equal(f.calls.choices.length,0);assert.equal(f.calls.damage,0);
});
test('Drink of my Foes records the capped healing, the original strike and a later damage undo',async()=>{
 const f=fixture({decision:'heal'}),drink=f.feat('drink',CAMPAIGN_SOURCES.drink);
 f.feat('barrow',CAMPAIGN_SOURCES.barrowsEdge);
 f.pc.flags[ID]={campaignLastStrike:{messageId:f.check.id,activity:f.check.id,degree:2,itemUuid:f.weapon.uuid,targetUuid:f.target.uuid}};
 f.check.flags[ID]={campaignDamage:[{receiptId:f.receipt.id,amount:12,targetUuid:f.target.uuid}]};
 f.pc.applyDamage=async({damage,rollOptions})=>{
  assert.equal(damage,-6);f.calls.heals++;f.pc.system.attributes.hp.value=20;
  f.card('healed',{flags:{pf2e:{context:{type:'damage-taken',options:[...rollOptions]},appliedDamage:{isHealing:true,updates:[{path:'system.attributes.hp.value',value:-2}]}}}});
 };
 const usage=f.card('drink-use'),ctx={actor:f.pc,item:drink,message:usage,user:f.game.users.get('player'),action:'campaign:drink-foes'};
 await f.provider.executeUsage(ctx);await assert.rejects(f.provider.executeUsage(ctx),/已经结算/);
 assert.equal(usage.flags[ID].campaignDrink.actual,2);assert.equal(usage.flags[ID].campaignDrink.checkId,'check');assert.equal(usage.flags[ID].campaignDrink.healingId,'healed');
 await f.undo();assert.deepEqual(usage.flags[ID].campaignDrink.revertedReceipts,['receipt']);assert.equal(f.calls.heals,1);assert.equal(f.pc.system.attributes.hp.value,20);
});
test('Keen Eye only repairs a legacy character when the GM explicitly requests it',async()=>{
 const f=fixture(),keen=f.feat('keen',CAMPAIGN_SOURCES.keenEye);let writes=0;
 f.pc.createEmbeddedDocuments=async(_kind,[row])=>{writes++;const doc={...row,id:'patch',actor:f.pc};f.pc.items.set(doc.id,doc);return [doc];};
 f.pc.deleteEmbeddedDocuments=async(_kind,ids)=>{writes++;for(const id of ids)f.pc.items.delete(id);};
 assert.deepEqual(inspectKeenEye(f.pc),{native:false,patches:0,action:'repair'});assert.equal(writes,0);
 await f.provider.repairKeenEye(f.pc);await f.provider.repairKeenEye(f.pc);assert.equal(writes,1);
 keen.system.subfeatures={senses:{lifesense:{range:30}}};assert.equal(f.provider.inspectKeenEye(f.pc).action,'remove');
 await f.provider.repairKeenEye(f.pc);assert.deepEqual(inspectKeenEye(f.pc),{native:true,patches:0,action:'none'});assert.equal(writes,2);
});
