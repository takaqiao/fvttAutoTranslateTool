import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createCampaignFeats,nextOwnTurnTiming} from '../scripts/campaign-feats.mjs';
import {MODULE_ID as ID} from '../scripts/rules.mjs';

const bundlePath=process.env.PF2E_NATIVE_BUNDLE??process.env.FVTT_PF2E_BUNDLE;
const enabled=!!bundlePath&&fs.existsSync(bundlePath);

// Minified names differ between PF2e builds, so each piece is found by its shape.
function block(source,start){
 let end=source.indexOf('{',start)+1,depth=1;
 for(;depth&&end<source.length;end++){if(source[end]==='{')depth++;else if(source[end]==='}')depth--;}
 return source.slice(start,end);
}
function at(source,pattern,from=0){
 const index=source.slice(from).search(pattern);assert.ok(index>=0,'PF2e bundle lacks '+pattern);return from+index;
}
function readNativeDuration(source){
 const remaining=block(source,at(source,/function calculateRemainingDuration\(/));
 const [,units]=/\* \((\w+)\[t\.unit\] \?\? 0\)/.exec(remaining)??[];assert.ok(units,'PF2e duration lacks its unit table');
 const table=at(source,new RegExp(`[\\s,]${units} = \\{\\s*rounds: 6,`));
 const unitSeconds=new Function(`return (${block(source,source.indexOf('{',table)).replace(/^[^{]*/,'')});`)();
 const origin=block(source,at(source,/get origin\(\) \{\s*let \w+ = this\.system\.context\?\.origin\.actor;/));
 const effectClass=at(source,/\bEffectPF2e = class extends \w+ \{/);
 const startRewrite=block(source,at(source,/if \(this\.isOwned\) \{\s*let \w+ = this\.origin\?\.combatant\?\.initiative/,at(source,/async _preCreate\(/,effectClass)));
 assert.match(startRewrite,/this\._source\.system\.start = \{/);
 return (game,fromUuidSync)=>({
  remaining:new Function('game',units,`${remaining}\nreturn calculateRemainingDuration;`)(game,unitSeconds),
  origin:new Function('fromUuidSync',`return function ${origin.slice('get '.length)};`)(fromUuidSync),
  preCreate:new Function('game',`return function(){${startRewrite}};`)(game),
 });
}
const nativeDuration=enabled?readNativeDuration(fs.readFileSync(bundlePath,'utf8')):null;

function update(changes){
 for(const [path,value] of Object.entries(changes)){
  const keys=path.split('.');let cursor=this;
  for(const key of keys.slice(0,-1))cursor=cursor[key]??={};
  cursor[keys.at(-1)]=structuredClone(value);
 }
 return this;
}

// The target acts first (initiative 20); the attacker (10) strikes on its own turn.
function fixture({existingFloor=false,removeEffects=true}={}){
 const gm={id:'gm',isGM:true},docs=new Map();
 const actor=id=>({id,uuid:`Actor.${id}`,type:'character',items:new Map(),flags:{},isOfType:()=>false,testUserPermission:()=>true});
 const pc=actor('pc'),target=actor('target');
 pc.combatant={id:'pc-turn',initiative:10,actor:pc};target.combatant={id:'target-turn',initiative:20,actor:target};
 const combat={id:'fight',started:true,round:1,turn:1,turns:[target.combatant,pc.combatant],get combatant(){return this.turns[this.turn]}};
 const game={user:gm,users:Object.assign(new Map([[gm.id,gm]]),{activeGM:gm}),messages:new Map(),actors:new Map([[pc.id,pc],[target.id,target]]),scenes:new Map(),time:{worldTime:100},combat,pf2e:{settings:{automation:{removeEffects}}}};
 const token={id:'target-token',uuid:'Scene.s.Token.target-token',actor:target},weapon={id:'blade',uuid:'Actor.pc.Item.blade',actor:pc,type:'weapon',system:{}};
 for(const doc of [pc,target,token,weapon])docs.set(doc.uuid,doc);
 const native=nativeDuration(game,uuid=>docs.get(uuid));
 const effect=(id,data,{created})=>{
  const doc={id,name:data.name,type:'effect',actor:target,flags:structuredClone(data.flags),system:structuredClone(data.system)};
  doc._source={system:doc.system};doc.isOwned=true;
  Object.defineProperty(doc,'origin',{get:native.origin});
  Object.defineProperty(doc,'remainingDuration',{get(){return native.remaining(this,this.system.duration)}});
  // EncounterPF2e#_onUpdate resets combatant actors before the updateCombat hook runs.
  Object.defineProperty(doc,'isExpired',{get(){return this.remainingDuration.expired}});
  if(created)native.preCreate.call(doc);
  return doc;
 };
 const created=[],updated=[],deleted=[];
 target.createEmbeddedDocuments=async(_type,rows)=>rows.map(row=>{const doc=effect(`created-${created.length}`,row,{created:true});created.push(doc);target.items.set(doc.id,doc);return doc});
 target.deleteEmbeddedDocuments=async(_type,ids)=>{deleted.push([...ids]);for(const id of ids)target.items.delete(id);return ids};
 target.hasCondition=slug=>slug==='frightened';
 if(existingFloor){
  const old=effect('old-floor',{name:'粉碎防御：惊惧下限1',flags:{[ID]:{kind:'campaign-frightened-floor',campaignKey:`shatter-floor:${pc.uuid}`}},system:{duration:{value:1,unit:'rounds',expiry:'turn-start'},start:{value:40,initiative:20}}},{created:false});
  old.update=async data=>{updated.push(structuredClone(data));Object.assign(old.system,structuredClone(data.system));old.flags=structuredClone(data.flags);return old};
  target.items.set(old.id,old);
 }
 const card=(id,data={})=>{const message={id,author:gm,speaker:{actor:pc.id},flags:{},update,...data};game.messages.set(id,message);return message};
 const timing=nextOwnTurnTiming(pc,combat,'turn-start');
 card('check',{item:weapon});
 card('use',{flags:{[ID]:{campaignStrike:{status:'awaiting-damage',action:'shatter',checkId:'check',actorUuid:pc.uuid,itemUuid:weapon.uuid,targetUuid:target.uuid,targetTokenUuid:token.uuid,degree:2,offGuardBefore:true,timing}}}});
 card('damage',{isDamageRoll:true,item:weapon,flags:{[ID]:{campaignAttackMessageId:'check',campaignUsageId:'use',usageInput:{targetUuids:[token.uuid]}}}});
 const receipt=card('receipt',{speaker:{actor:target.id},flags:{pf2e:{context:{type:'damage-taken',options:[`${ID}:source:damage:0`]},appliedDamage:{uuid:target.uuid,updates:[{path:'system.attributes.hp.value',value:12}]}}}});
 const provider=createCampaignFeats({game,fromUuid:async uuid=>docs.get(uuid)});
 const floor=()=>[...target.items.values()].find(item=>item.flags?.[ID]?.kind==='campaign-frightened-floor');
 const turn=(round,index)=>{combat.round=round;combat.turn=index;game.time.worldTime=100+(round-1)*6};
 return {game,pc,target,provider,receipt,created,updated,deleted,floor,turn,effect,timing};
}

test('a Shatter Defenses floor outlasts the target turn and ends when the attacker next turn starts',{skip:!enabled},async()=>{
 const f=fixture();await f.provider.processDamageReceipt(f.receipt);
 const floor=f.floor();
 assert.equal(floor.system.context.origin.actor,f.pc.uuid);
 assert.deepEqual(floor.system.start,{value:100,initiative:10});
 f.turn(2,0);assert.equal(floor.remainingDuration.expired,false,'the floor must last through the target turn');
 f.turn(2,1);assert.equal(floor.remainingDuration.expired,true,'the floor ends as the attacker turn starts');
 // Without an origin PF2e reads the target as the origin and takes its initiative.
 f.turn(1,1);
 const {context,...system}=floor.system,legacy=f.effect('legacy',{name:floor.name,flags:floor.flags,system},{created:true});
 assert.equal(legacy.system.start.initiative,20);
 f.turn(2,0);assert.equal(legacy.remainingDuration.expired,true);
});

test('refreshing an existing floor writes start and origin because updates skip PF2e _preCreate',{skip:!enabled},async()=>{
 const f=fixture({existingFloor:true});await f.provider.processDamageReceipt(f.receipt);
 assert.equal(f.updated.length,1);
 const [data]=f.updated;
 assert.deepEqual(data.system.start,{value:100,initiative:f.timing.initiative});assert.equal(data.system.context.origin.actor,f.pc.uuid);
 assert.equal(f.created.some(doc=>doc.flags[ID].kind==='campaign-frightened-floor'),false);
 const floor=f.floor();
 f.turn(2,0);assert.equal(floor.remainingDuration.expired,false);
 f.turn(2,1);assert.equal(floor.remainingDuration.expired,true);
});

for(const removeEffects of [true,false])test(`TPA ${removeEffects?'sends no delete for the floor PF2e removes':'deletes the floor while PF2e keeps expired effects'} at the attacker turn`,{skip:!enabled},async()=>{
 const f=fixture({removeEffects});await f.provider.processDamageReceipt(f.receipt);const floor=f.floor();
 f.turn(2,0);await f.provider.cleanEffects(f.target);assert.deepEqual(f.deleted,[]);
 f.turn(2,1);await f.provider.cleanEffects(f.target);
 assert.deepEqual(f.deleted,removeEffects?[]:[[floor.id]]);
});
