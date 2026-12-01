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
function fixture({amount=12,decision='d10',ruling='allow',cancelDamage=false}={}){
 const gm={id:'gm',isGM:true},user={id:'player'};
 const docs=new Map(),game={user:gm,users:Object.assign(new Map([[gm.id,gm],[user.id,user]]),{activeGM:gm}),messages:new Map(),actors:new Map(),pf2e:{DamageRoll:class {}}};
 const calls={choices:[],dice:[],prone:0,damage:0,heals:0,warnings:[]},hooks=new Map();
 const actor=(id)=>({id,uuid:'Actor.'+id,type:'character',items:new Map(),flags:{},system:{attributes:{hp:{value:18,max:20}}},testUserPermission:()=>true,update});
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
 const usage=card('use',{item:activity,flags:{[ID]:{campaignStrike:{status:'awaiting-damage',action:'slam',checkId:check.id,itemUuid:weapon.uuid,actorUuid:pc.uuid,targetUuid:target.uuid,targetTokenUuid:token.uuid,degree:2,map:1,tripWeaponDie:'d10'}}}});
 const damage=card('primary',{isDamageRoll:true,item:weapon,flags:{[ID]:{campaignAttackMessageId:check.id,campaignUsageId:usage.id,usageInput:{targetUuids:[token.uuid]}}}});
 const receipt=card('receipt',{author:gm,speaker:{actor:target.id},flags:{pf2e:{context:{type:'damage-taken',options:[`${ID}:source:${damage.id}:0`]},appliedDamage:amount?{uuid:target.uuid,updates:[{path:'system.attributes.hp.value',value:amount}]}:null}}});
 target.hasCondition=()=>calls.prone>0;target.increaseCondition=async slug=>{assert.equal(slug,'prone');calls.prone++;};
 target.applyDamage=async({item,rollOptions})=>{assert.equal(item,crushing);calls.damage++;card('trip-applied',{speaker:{actor:target.id},flags:{pf2e:{context:{type:'damage-taken',options:[...rollOptions]}}}});};
 const provider=createCampaignFeats({
  game,fromUuid:async id=>docs.get(id),choose:async({user:userDoc,prompt,choices})=>{
   calls.choices.push({user:userDoc.id,prompt,choices:choices.map(c=>c.value)});
   return prompt.includes('GM')?ruling:decision;
  },
  runNative:async(_context,request)=>{
   calls.dice.push(request);
   if(cancelDamage)return {status:'cancelled'};
   return {status:'rolled',privacy:request.minimumPrivacy,roll:{toMessage:async data=>card('trip-dice',{flags:data.flags})}};
  }
 });
 provider.register({Hooks:{on:(name,fn)=>hooks.set(name,fn),off:()=>{}}});
 const undo=async()=>{receipt.flags.pf2e.appliedDamage.isReverted=true;hooks.get('updateChatMessage')(receipt);await new Promise(resolve=>setImmediate(resolve));};
 return {game,pc,target,weapon,check,usage,receipt,calls,card,feat,provider,undo,token};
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

for(const [choice,formula] of [['d6','1d6[bludgeoning]'],['d10','1d10[bludgeoning]'],['trip',null],[null,null]]){
 test(`Slam records the original target, optional Trip and optional two-handed die (${choice})`,async()=>{
  const f=fixture({decision:choice});await f.provider.processDamageReceipt(f.receipt);await f.provider.processDamageReceipt(f.receipt);
  assert.deepEqual(f.calls.choices.map(c=>c.choices),[['trip','d6','d10']]);assert.equal(f.calls.choices[0].user,'player');
  assert.equal(f.calls.prone,formula?1:0);assert.equal(f.calls.damage,formula?1:0);
  if(formula){
   assert.equal(f.calls.dice[0].formula,formula);assert.equal(f.calls.dice[0].minimumPrivacy.blind,true);
   assert.equal(f.usage.flags[ID].campaignStrike.tripDamageId,'trip-dice');assert.equal(f.usage.flags[ID].campaignStrike.tripReceiptId,'trip-applied');
   await f.undo();assert.equal(f.usage.flags[ID].campaignStrike.status,'reverted');assert.equal(f.calls.damage,1);
  }else assert.match(f.usage.flags[ID].campaignResult,choice?/对同一目标使用摔绊/:/已取消/);
 });
}
test('a zero-damage Slam waits for a GM ruling before showing the player any Trip choice',async()=>{
 for(const ruling of ['stop',null,'allow']){
  const f=fixture({amount:0,ruling});await f.provider.processDamageReceipt(f.receipt);
  assert.deepEqual(f.calls.choices.map(c=>c.user),ruling==='allow'?['gm','player']:['gm']);
  assert.equal(f.calls.prone,ruling==='allow'?1:0);
 }
});
test('a completed legacy Slam can be reviewed after undo without applying another Trip',async()=>{
 const f=fixture();Object.assign(f.usage.flags[ID].campaignStrike,{receiptId:f.receipt.id,status:'done'});
 await f.undo();assert.equal(f.usage.flags[ID].campaignStrike.status,'reverted');assert.match(f.usage.flags[ID].campaignResult,/独立伤害和倒地/);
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
test('a pending legacy Slam offers the GM a handoff when the original two-handed grip was never recorded',async()=>{
 const f=fixture({decision:'manual'});delete f.usage.flags[ID].campaignStrike.tripWeaponDie;
 await f.provider.processDamageReceipt(f.receipt);assert.deepEqual(f.calls.choices[0].choices,['trip','d6','manual']);
 assert.equal(f.calls.prone,0);assert.equal(f.calls.damage,0);assert.match(f.usage.flags[ID].campaignResult,/实际握持/);
});
test('base Slam and an unconfirmed Shatter hit leave the native Trip and conditions to the player',async()=>{
 const f=fixture({amount:0});f.pc.items.delete('crashing');assert.equal(f.provider.resolveAction(f.usage.item),null);
 f.usage.flags[ID].campaignStrike.action='shatter';await f.provider.processDamageReceipt(f.receipt);
 assert.equal(f.usage.flags[ID].campaignStrike.status,'awaiting-damage');assert.equal(f.calls.choices.length,0);assert.equal(f.calls.damage,0);
});
test('cancelling the separate trip die leaves the original attack and prone unchanged',async()=>{
 const f=fixture({cancelDamage:true});await assert.rejects(f.provider.processDamageReceipt(f.receipt),/取消/);
 await f.provider.processDamageReceipt(f.receipt);
 assert.deepEqual([f.calls.prone,f.calls.damage,f.calls.dice.length],[0,0,1]);assert.match(f.usage.flags[ID].campaignResult,/尚未施加倒地/);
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
