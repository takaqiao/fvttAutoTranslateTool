import test from 'node:test';
import assert from 'node:assert/strict';
import {fixture} from '../salubrious-kiss-fixture.mjs';
import {createSalubriousExecutor} from '../../scripts/salubrious-kiss-executor.mjs';

async function treatment({mode='public',authorizeDamage}={}){
 const f=fixture(),cards=[],checks=[],evaluations=[];let manualWindows=0;
 f.game.settings={get:(namespace,key)=>namespace==='core'&&key==='messageMode'?mode:false};f.game.scenes.active=f.scene;
 f.claim.userId=f.gm.id;
 f.claim.privacy={schema:1,userId:f.gm.id,mode,whisper:mode==='public'?[]:[f.gm.id],blind:mode==='blind'};
 f.setClaim(f.claim);
 f.game.time.worldTime=700;
 class DamageRoll {
  constructor(formula){this.formula=formula;this._evaluated=false;this.options={}}
  async evaluate(options){evaluations.push(options);this._evaluated=true;this.total=38;return this}
  toJSON(){return {class:'DamageRoll',formula:this.formula,evaluated:this._evaluated,total:this.total,options:this.options}}
 }
 const check={_evaluated:true,total:26,options:{degreeOfSuccess:2},toJSON(){return {class:'CheckRoll',evaluated:true,total:this.total,options:this.options}}};
 f.actor.skills.occultism.check={async roll(options){
  checks.push(options);
  const data={author:f.gm.id,speaker:{actor:f.actor.id,scene:f.scene.id,token:f.token.id},blind:mode==='blind',whisper:mode==='public'?[]:[f.gm.id],rolls:[check.toJSON()],flags:{pf2e:{origin:{actor:f.actor.uuid,uuid:f.item.uuid,type:'feat'},context:{origin:{actor:f.actor.uuid,token:f.token.uuid},type:'skill-check',action:'treat-wounds',dc:{value:30},domains:['occultism'],options:options.extraRollOptions,outcome:'success',messageMode:mode}}}};
  await options.callback(check,'success',{toObject:()=>structuredClone(data)});return check;
 }};
 const createMessage=async data=>{
  const json=data.rolls[0],roll=json.class==='DamageRoll'?Object.assign(new DamageRoll(json.formula),{_evaluated:json.evaluated,total:json.total,options:json.options}):check;
  const message={...structuredClone({...data,rolls:[]}),id:`card${cards.length+1}`,rolls:[roll],isCheckRoll:json.class==='CheckRoll',isDamageRoll:json.class==='DamageRoll'};
  cards.push(message);f.game.messages.set(message.id,message);return message;
 };
 const handlers=new Map(),observers=new Map();let hookId=0;
 const Hooks={on:(event,callback)=>{observers.set(++hookId,{event,callback});return hookId},off:(_event,id)=>observers.delete(id),fire:(event,...args)=>{for(const entry of observers.values())if(entry.event===event)entry.callback(...args)}};
 const executor=createSalubriousExecutor({...f,Hooks,checkScope:{run:(_context,fn)=>fn()},createMessage,DamageRoll,authorizeDamage,manualDamageRoll:async({roll})=>{manualWindows++;return roll.evaluate()}});
 executor.register({socket:{register:(name,handler)=>handlers.set(name,handler)}});
 return {...f,executor,cards,checks,evaluations,handlers,Hooks,get manualWindows(){return manualWindows}};
}

test('ordinary Three Pecks still uses the upstream check and damage confirmations',async()=>{
 const f=await treatment();await f.executor.roll(f.claim);assert.equal(f.checks[0].skipDialog,false);assert.equal(f.checks[0].event,null);assert.equal(f.manualWindows,1);assert.equal(f.cards.length,2);
});
test('socket payload cannot turn an ordinary Three Pecks roll into automatic exploration',async()=>{
 const f=await treatment(),handler=f.handlers.get('salubrious-kiss:roll');
 const activity={id:f.claim.nonce,providerId:'refocus',actorUUID:f.actor.uuid,patientUUIDs:[f.patient.uuid],startedAt:100,endsAt:700,source:{type:'coordinator'},options:{threePecks:true,rank:'master'}},ctx={validate(){}};
 const result=await handler.call({socketdata:{userId:f.gm.id}},{actorUuid:f.actor.uuid,nonce:f.claim.nonce,automatic:true,exploration:{activity,ctx},activity,ctx});
 assert.equal(result.ok,true);assert.equal(f.checks[0].skipDialog,false);assert.equal(f.manualWindows,1);
});

async function application(options={}){
 const f=await treatment(options),result=await f.executor.roll(f.claim);f.claim.state='applying';f.claim.result=result;f.setClaim(f.claim);
 f.patient.flags[f.M]={salubriousKiss:{pending:{actorUuid:f.actor.uuid,nonce:f.claim.nonce}}};
 f.patient.applyDamage=async params=>{
  f.applications.push(params);
  const receipt={id:'receipt',author:f.gm,speaker:{actor:f.patient.id,scene:f.scene.id,token:f.target.id},blind:false,whisper:[],flags:{pf2e:{context:{type:'damage-taken',options:[...params.rollOptions],messageMode:'public'},appliedDamage:{uuid:f.patient.uuid}},[f.M]:{salubriousKiss:{kind:'receipt',nonce:f.claim.nonce,damageId:result.damageId,targetUuid:f.target.uuid,privacy:f.claim.privacy}}}};
  f.game.messages.set(receipt.id,receipt);f.Hooks.fire('createChatMessage',receipt);return f.patient;
 };
 return {...f,result};
}

test('ordinary native application still works without an exploration scope',async()=>{
 const f=await application({authorizeDamage:async()=>()=>{}}),receipt=await f.executor.apply(f.claim,f.result);
 assert.equal(receipt.messageId,'receipt');assert.equal(f.applications.length,1);
});
