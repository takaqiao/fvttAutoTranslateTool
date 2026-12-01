import test from 'node:test';
import assert from 'node:assert/strict';
import {MODULE_ID} from '../scripts/rules.mjs';
import {createMagusAnalysis} from '../scripts/magus-analysis.mjs';
import {registerUsageEvents,usageStatusHTML} from '../scripts/usage-events.mjs';

const source='Compendium.pf2e.feats-srd.Item.0yPbPVEESwB6Bdfw';
function document(data){return {...data,writes:[],async update(changes){const serialized=JSON.parse(JSON.stringify(changes));this.writes.push(serialized);for(const[path,value]of Object.entries(serialized)){const parts=path.split('.'),key=parts.at(-1);let object=this;for(const part of parts.slice(0,-1))object=object[part]??={};if(key.startsWith('-='))delete object[key.slice(2)];else object[key]=value;}return this;}};}
const expendedEffect=messageId=>({id:`expended-${messageId}`,type:'effect',flags:{[MODULE_ID]:{nativeEffectKey:'spellstrike-expended',messageId,combatId:'c1'}}});
const expended=f=>[...f.actor.items.values()].filter(i=>i.flags?.[MODULE_ID]?.nativeEffectKey==='spellstrike-expended').map(i=>i.flags[MODULE_ID].messageId);
const spend=(f,messageId)=>{const effect=expendedEffect(messageId);f.actor.items.set(effect.id,effect);};
function fixture(){
 const gm={id:'gm',isGM:true,active:true},player={id:'player',active:true},users=Object.assign(new Map([[gm.id,gm],[player.id,player]]),{activeGM:gm});
 const actor=document({id:'hero',uuid:'Actor.hero',type:'character',flags:{[MODULE_ID]:{}},testUserPermission:user=>users.has(user.id)});
 const item={id:'analysis',uuid:actor.uuid+'.Item.analysis',type:'feat',actor,sourceId:source,system:{rules:[]}};
 actor.items=new Map([[item.id,item],['spellstrike',{id:'spellstrike',type:'action',actor,sourceId:'Compendium.pf2e.actionspf2e.Item.QDW9H8XLIjuW2fE4'}]]);
 actor.deleteEmbeddedDocuments=async(type,ids)=>{assert.equal(type,'Item');actor.writes.push({deleted:ids});for(const id of ids)actor.items.delete(id);return ids;};
 const scene={id:'scene',tokens:new Map()},targetActor=document({id:'enemy',uuid:'Actor.enemy',type:'npc',flags:{}}),token={id:'hero',uuid:'Scene.scene.Token.hero',documentName:'Token',actor,parent:scene},target={id:'enemy',uuid:'Scene.scene.Token.enemy',documentName:'Token',actor:targetActor,parent:scene};
 scene.tokens.set(token.id,token);scene.tokens.set(target.id,target);actor.getActiveTokens=()=>[token];
 const game={world:{id:'bob-2'},user:gm,users,time:{worldTime:1000},messages:new Map(),actors:new Map([[actor.id,actor],[targetActor.id,targetActor]]),scenes:new Map([[scene.id,scene]])};
 const f={game,actor,item,token,target,targetActor,player,gm};spend(f,'strike');
 f.card=(id,targetUuids=[target.uuid])=>{const message=document({id,actor,author:player,speaker:{actor:actor.id,token:token.id,scene:scene.id},flags:{pf2e:{origin:{uuid:item.uuid,actor:actor.uuid,type:'feat'}},[MODULE_ID]:{usageInput:{actualUse:true,targetUuids}}}});game.messages.set(id,message);return message;};
 f.message=f.card('use1');f.context=()=>({actor,item,message:f.message,user:player,action:'magus-analysis'});
 f.fromUuid=async uuid=>[actor,item,token,target,targetActor].find(doc=>doc.uuid===uuid);
 f.provider=()=>createMagusAnalysis({game,fromUuid:f.fromUuid});
 return f;
}

test('using Analysis recharges Spellstrike and grants one day of immunity without asking or rolling',async()=>{
 const f=fixture();assert.equal(await f.provider().executeUsage(f.context()),'法术打击已充能；目标临时免疫魔战士分析1日。');
 assert.deepEqual(expended(f),[]);
 assert.deepEqual(f.targetActor.flags[MODULE_ID].magusAnalysisImmunity,{until:87400,messageId:'use1',actorUuid:f.actor.uuid});
 assert.equal(f.message.flags[MODULE_ID].magusAnalysis.status,'done');assert.equal(f.message.flags[MODULE_ID].knowledge,undefined);
});

test('Analysis also clears a spent flag left by 0.11.x',async()=>{
 const f=fixture();f.actor.flags[MODULE_ID].spellstrike={charged:false,messageId:'strike',combatId:'c1'};
 await f.provider().executeUsage(f.context());
 assert.equal(f.actor.flags[MODULE_ID].spellstrike,undefined);assert.deepEqual(expended(f),[]);
});

test('Analysis needs exactly one target',async()=>{
 for(const targets of [[],[f=>f.target.uuid,f=>f.token.uuid]]){
  const f=fixture();f.message=f.card('use',targets.map(read=>read(f)));
  await assert.rejects(()=>f.provider().executeUsage(f.context()),/一个目标/);assert.deepEqual(expended(f),['strike']);
 }
});

test('a card saved mid-way by an earlier version finishes with its original attempt time',async()=>{
 const f=fixture();f.message.flags[MODULE_ID].magusAnalysis={status:'rolled',messageId:'use1',actorUuid:f.actor.uuid,itemUuid:f.item.uuid,userId:f.player.id,targetUuid:f.target.uuid,targetActorUuid:f.targetActor.uuid,checkMessageId:'rk',attemptedAt:900};
 f.game.time.worldTime=5000;await f.provider().executeUsage(f.context());
 assert.equal(f.targetActor.flags[MODULE_ID].magusAnalysisImmunity.until,87300);assert.equal(f.message.flags[MODULE_ID].magusAnalysis.status,'done');
});

test('a saved state from another source cannot be resumed on this card',async()=>{
 const f=fixture();f.message.flags[MODULE_ID].magusAnalysis={status:'used',actorUuid:f.actor.uuid,itemUuid:f.item.uuid,userId:'someone',targetUuid:f.target.uuid,targetActorUuid:f.targetActor.uuid,attemptedAt:900};
 await assert.rejects(()=>f.provider().executeUsage(f.context()),/匹配/);
 assert.deepEqual(expended(f),['strike']);assert.equal(f.targetActor.writes.length,0);
});

test('concurrent and reloaded processing of one Use card cannot recharge a later spent Spellstrike',async()=>{
 const f=fixture(),provider=f.provider();await Promise.all([provider.executeUsage(f.context()),provider.executeUsage(f.context())]);
 spend(f,'later-strike');
 await f.provider().executeUsage(f.context());
 assert.deepEqual(expended(f),['later-strike']);
 assert.equal(f.targetActor.writes.length,1);
});

test('a rejected charge update cannot report Analysis as completed',async()=>{
 const f=fixture();f.actor.deleteEmbeddedDocuments=async()=>[];
 await assert.rejects(()=>f.provider().executeUsage(f.context()),/充能.*未保存/);
 assert.deepEqual(expended(f),['strike']);
 assert.equal(f.message.flags[MODULE_ID].magusAnalysis.status,'used');
});

test('a rejected immunity update cannot recharge without recording target immunity',async()=>{
 const f=fixture();f.targetActor.update=async()=>undefined;
 await assert.rejects(()=>f.provider().executeUsage(f.context()),/免疫.*未保存/);
 assert.deepEqual(expended(f),['strike']);
 assert.equal(f.targetActor.flags[MODULE_ID]?.magusAnalysisImmunity,undefined);
 assert.equal(f.message.flags[MODULE_ID].magusAnalysis.status,'used');
});

test('immunity rejects a new activity through 24 hours and expires on world time',async()=>{
 const f=fixture();await f.provider().executeUsage(f.context());
 f.message=f.card('use2');f.game.time.worldTime=87399;spend(f,'strike2');
 await assert.rejects(()=>f.provider().executeUsage(f.context()),/免疫/);assert.equal(f.message.flags[MODULE_ID].magusAnalysis,undefined);assert.deepEqual(expended(f),['strike2']);
 f.game.time.worldTime=87400;await f.provider().executeUsage(f.context());
 assert.equal(f.targetActor.flags[MODULE_ID].magusAnalysisImmunity.until,173800);assert.deepEqual(expended(f),[]);
});

test('showing a feat card, unrelated sources, and other worlds do not activate Analysis',async()=>{
 const f=fixture(),provider=f.provider();assert.equal(provider.resolveAction(f.item),'magus-analysis');assert.equal(provider.requiresActualUse(f.item,'magus-analysis'),true);
 f.message.flags[MODULE_ID].usageInput.actualUse=false;await assert.rejects(()=>provider.executeUsage(f.context()),/使用/);
 assert.equal(provider.resolveAction({...f.item,sourceId:'other'}),null);
 f.game.world.id='other';assert.equal(provider.resolveAction(f.item),null);
 assert.equal(f.actor.writes.length,0);
});
test('Analysis without a target stops the real usage card with the reason shown as written',async()=>{
 const f=fixture(),provider=f.provider(),callbacks=new Map(),errors=[];
 const Hooks={on(name,fn){callbacks.set(name,[...callbacks.get(name)??[],fn]);return fn;},off(name,fn){callbacks.set(name,(callbacks.get(name)??[]).filter(other=>other!==fn));}};
 const unregister=registerUsageEvents({game:f.game,Hooks,fromUuid:f.fromUuid,libWrapper:null,canvas:null,resolveAction:provider.resolveAction,requiresActualUse:provider.requiresActualUse,executeUsage:provider.executeUsage,onError:error=>errors.push(error)});
 const message=f.card('untargeted',[]);for(const receive of callbacks.get('createChatMessage'))await receive(message,{},f.player.id);
 const usage=message.flags[MODULE_ID].usage;assert.equal(usage.status,'error');assert.equal(usage.userFacing,true);assert.equal(usage.error,'请为魔战士分析选定一个目标。');assert.ok(usageStatusHTML(usage).includes('请为魔战士分析选定一个目标。'));
 assert.equal(errors.length,1);assert.deepEqual(f.targetActor.writes,[]);assert.equal(f.targetActor.flags[MODULE_ID]?.magusAnalysisImmunity,undefined);unregister();
});
