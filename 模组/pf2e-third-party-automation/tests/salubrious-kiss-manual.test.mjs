import test from 'node:test';
import assert from 'node:assert/strict';
import {fixture} from './salubrious-kiss-fixture.mjs';
import {rollSalubriousTreatment,createSalubriousExecutor} from '../scripts/salubrious-kiss-executor.mjs';
import {createSalubriousKiss} from '../scripts/salubrious-kiss.mjs';
import {createSalubriousCheckScope} from '../scripts/salubrious-kiss-check-scope.mjs';
import {createSalubriousMessagePrivacy} from '../scripts/salubrious-message-privacy.mjs';
import {registerAvRefocusEvents} from '../scripts/av-refocus-events.mjs';
const clone=x=>structuredClone(x);
function treatment(){
 const f=fixture();f.game.user=f.user;f.game.settings={get:()=> 'public'};f.setClaim(f.claim);const cards=[],checks=[];let evaluations=0;
 class DamageRoll {constructor(formula){this.formula=formula;this._evaluated=false;this.options={}}async evaluate(){evaluations++;this._evaluated=true;this.total=38;return this}toJSON(){return {class:'DamageRoll',formula:this.formula,evaluated:this._evaluated,total:this.total,options:this.options}}}
 const check={_evaluated:true,total:26,options:{degreeOfSuccess:2},toJSON(){return {class:'CheckRoll',evaluated:true,total:this.total,options:this.options}}};
 const nativeData=options=>({author:f.user.id,speaker:{actor:f.actor.id,scene:f.scene.id,token:f.token.id},blind:options.messageMode==='blind',whisper:options.messageMode==='public'?[]:[options.messageMode==='self'?f.user.id:f.gm.id],rolls:[check.toJSON()],flags:{pf2e:{origin:{actor:f.actor.uuid,uuid:f.item.uuid,type:'feat'},context:{origin:{actor:f.actor.uuid,token:f.token.uuid},type:'skill-check',action:'treat-wounds',dc:{value:30},domains:['occultism'],options:options.extraRollOptions,outcome:'success',messageMode:options.messageMode}}}});
 f.actor.skills.occultism.check={async roll(options){checks.push(options);await options.callback(check,'success',{toObject:()=>clone(nativeData(options))});return check}};
 const createMessage=async data=>{const rollJSON=data.rolls[0],roll=rollJSON.class==='DamageRoll'?Object.assign(new DamageRoll(rollJSON.formula),{_evaluated:rollJSON.evaluated,total:rollJSON.total,options:rollJSON.options}):check,message={...clone({...data,rolls:[]}),id:'card'+(cards.length+1),rolls:[roll],isCheckRoll:rollJSON.class==='CheckRoll',isDamageRoll:rollJSON.class==='DamageRoll'};cards.push(message);f.game.messages.set(message.id,message);return message};
 const config={...f,Hooks:{on:()=>1,off(){}},claim:f.claim,checkScope:{run:(_context,fn)=>fn()},createMessage,DamageRoll,manualDamageRoll:async({roll})=>roll.evaluate()};return {...f,config,cards,checks,get evaluations(){return evaluations},run:overrides=>rollSalubriousTreatment({...config,...overrides})};
}
test('Salubrious native Occultism requires its own real acceptance with no pointer event override',async()=>{const f=treatment();await f.run();assert.equal(f.checks[0].skipDialog,false);assert.equal(f.checks[0].event,null)});
test('Salubrious damage waits for native acceptance after its one saved check',async()=>{
 const f=treatment();let accept;const pending=new Promise(resolve=>accept=resolve),run=f.run({manualDamageRoll:async({roll,messageMode})=>{assert.equal(messageMode,'public');await pending;return roll.evaluate()}});await new Promise(resolve=>setImmediate(resolve));try{assert.equal(f.cards.length,1);assert.equal(f.evaluations,0)}finally{accept();await run}assert.equal(f.cards.length,2);assert.equal(f.evaluations,1);assert.equal(f.cards[1].flags.pf2e.origin.messageId,f.cards[0].id);
});
test('closing Salubrious damage preserves the check and produces no treatment dice or application',async()=>{const f=treatment();await assert.rejects(f.run({manualDamageRoll:async()=>null}),/取消/);assert.equal(f.cards.length,1);assert.equal(f.evaluations,0);assert.equal(f.applications.length,0)});
function ownerPair({lostReply=false,checkContext,manualDamageRoll}={}){
 const f=treatment(),hooks=new Map();let sequence=0,requests=0,ownerTask;
 const Hooks={on(event,fn){const id=++sequence;hooks.set(id,{event,fn});return id},off(_event,id){hooks.delete(id)},call(event,...args){return Promise.all([...hooks.values()].filter(h=>h.event===event).map(h=>h.fn(...args)))}};
 if(checkContext){
  const scope=createSalubriousCheckScope({game:f.game,Hooks}),native=f.actor.skills.occultism.check.roll;
  f.config.checkScope=scope;
  f.actor.skills.occultism.check.roll=options=>scope.interceptCheck(()=>native(options),{slug:'occultism'},{
   ...options,actor:f.actor,options:new Set(options.extraRollOptions),type:'skill-check',domains:['occultism','skill-check'],...checkContext,
  });
 }
 if(manualDamageRoll)f.config.manualDamageRoll=manualDamageRoll;
 const update=f.actor.update.bind(f.actor);f.actor.update=async changes=>{const value=await update(changes);Hooks.call('updateActor',f.actor,changes);return value};
 const owner=createSalubriousExecutor({...f.config,Hooks,timeoutMs:10}),game={...f.game,user:f.gm},gm=createSalubriousExecutor({...f.config,game,Hooks,timeoutMs:10});
 gm.register({socket:{register(){},executeAsUser(_name,_id,payload){requests++;ownerTask=owner.ownerRoll(payload,f.gm);ownerTask.catch(()=>{});return lostReply?new Promise(()=>{}):ownerTask.then(value=>({ok:true,value}),error=>({ok:false,error:error.message}))}}});
 return {...f,Hooks,hooks,owner,gm,gmGame:game,get ownerTask(){return ownerTask},get requests(){return requests}};
}
test('the original owner may leave the native check open beyond the old RPC deadline and then complete once',async()=>{
 const f=ownerPair();let accept;const gate=new Promise(resolve=>accept=resolve),native=f.actor.skills.occultism.check.roll;f.actor.skills.occultism.check.roll=async options=>{await gate;return native(options)};let settled=false;const pending=f.gm.roll(f.claim).then(value=>{settled=true;return {value}},error=>{settled=true;return {error}});await new Promise(resolve=>setTimeout(resolve,30));try{assert.equal(settled,false);assert.equal(f.cards.length,0);assert.equal(f.requests,1)}finally{accept();await f.ownerTask}const result=await pending;if(result.error)throw result.error;assert.equal(result.value.degree,2);assert.equal(f.cards.length,2);assert.equal(f.hooks.size,0);
});
test('the exact persisted native result completes even when its socket reply is permanently lost',async()=>{
 const f=ownerPair({lostReply:true}),pending=f.gm.roll(f.claim).then(value=>({value}),error=>({error}));await new Promise(resolve=>setImmediate(resolve));await f.ownerTask;const result=await pending;if(result.error)throw result.error;assert.equal(result.value.checkId,'card1');assert.equal(result.value.damageId,'card2');assert.equal(f.requests,1);assert.equal(f.cards.length,2);assert.equal(f.hooks.size,0);
});
test('owner disconnection releases the pending native operation and leaves no dice cards or replay permission',async()=>{
 const f=ownerPair();let accept;const gate=new Promise(resolve=>accept=resolve),native=f.actor.skills.occultism.check.roll;f.actor.skills.occultism.check.roll=async options=>{await gate;return native(options)};let result;const pending=f.gm.roll(f.claim).then(value=>result={value},error=>result={error});await new Promise(resolve=>setImmediate(resolve));f.user.active=false;f.Hooks.call('userConnected',f.user,false);await new Promise(resolve=>setImmediate(resolve));try{assert.match(result?.error?.message??'',/离线|无法行动/);assert.deepEqual([...f.hooks.values()].map(h=>h.event),['renderCheckModifiersDialog'])}finally{accept();await f.ownerTask.catch(()=>{});await pending;await new Promise(resolve=>setImmediate(resolve))}assert.equal(f.hooks.size,0);assert.equal(f.cards.length,0);assert.equal(f.actor.flags[f.M].salubriousKissExecutions[0].state,'uncertain');await assert.rejects(f.owner.ownerRoll({actorUuid:f.actor.uuid,nonce:f.claim.nonce},f.gm));assert.equal(f.cards.length,0);
});
test('GM handoff releases a pending owner window and later acceptance cannot publish its stale treatment',async()=>{
 const f=ownerPair();let accept;const gate=new Promise(resolve=>accept=resolve),native=f.actor.skills.occultism.check.roll;f.actor.skills.occultism.check.roll=async options=>{await gate;return native(options)};let result;const pending=f.gm.roll(f.claim).then(value=>result={value},error=>result={error});await new Promise(resolve=>setImmediate(resolve));f.game.users.activeGM={id:'new-gm',isGM:true,active:true};f.Hooks.call('userConnected',f.gm,true);await new Promise(resolve=>setImmediate(resolve));try{assert.match(result?.error?.message??'',/主GM/);assert.deepEqual([...f.hooks.values()].map(h=>h.event),['renderCheckModifiersDialog'])}finally{accept();await f.ownerTask.catch(()=>{});await pending;await new Promise(resolve=>setImmediate(resolve))}assert.equal(f.hooks.size,0);assert.equal(f.cards.length,0);assert.equal(f.evaluations,0);
});

for(const reason of ['medical-feat','audience-setting','audience-callback','secret-context'])test(`the Refocus subscriber hands ${reason} back to the original owner before dice`,async t=>{
 const f=ownerPair({lostReply:true,checkContext:reason==='audience-callback'?{messageMode:'public'}:reason==='secret-context'?{secret:true}:{}});
 const settings={get:(module,key)=>module==='patreon-v3'?({blindRoll:reason==='audience-setting',onlySkillBlindRoll:'',skipSkillBlindRoll:''})[key]:false};
 f.game.settings=f.gmGame.settings=settings;
 if(reason==='medical-feat')f.actor.items.set('surgery',{type:'feat',name:'激进手术',slug:'risky-surgery'});
 const privacy={schema:1,userId:f.user.id,mode:'self',blind:false,whisper:[f.user.id]};
 const proof={...f.proof,privacy},note={id:'refocus-note',author:f.user,speaker:{actor:f.actor.id,scene:f.scene.id,token:f.token.id},blind:false,whisper:[f.user.id],flags:{[f.M]:{avRefocusNote:{...proof,kind:'completion'}}}};
 f.actor.flags[f.M]={avRefocusIntent:structuredClone(proof)};
 const privacyObserver=createSalubriousMessagePrivacy({game:f.gmGame,Hooks:f.Hooks,timeoutMs:50});
 const choices=[];
 const kiss=createSalubriousKiss({game:f.gmGame,fromUuid:f.fromUuid,executor:f.gm,validateRefocusNote:privacyObserver.validateRefocusNote,choose:async question=>{
  assert.equal(question.user,f.user);choices.push(question);
  return {patient:f.target.uuid,tier:'3','manual-treatment':'manual'}[question.kind];
 }});
 const errors=[];
 const off=registerAvRefocusEvents({game:f.gmGame,Hooks:f.Hooks,actorMatchers:[kiss.matchesActor],onRefocus:kiss.onRefocus,refocusPrivacy:privacyObserver,onError:e=>errors.push(e)});
 t.after(()=>{off();privacyObserver.dispose()});
 f.game.messages.set(note.id,note);await f.Hooks.call('createChatMessage',note);
 const observe=()=>f.Hooks.call('updateActor',f.actor,{[`flags.${f.M}.avRefocusIntent`]:proof,'system.resources.focus.value':proof.after},{[f.M]:{refocusReceipt:proof}},f.user.id);
 await observe();await observe();
 assert.deepEqual(errors,[]);assert.equal(f.actor.flags[f.M].refocusEvents[0].state,'done');
 const [claim]=f.actor.flags[f.M].salubriousKiss.claims;assert.equal(claim.state,'manual');assert.equal(claim.refocusNoteId,note.id);assert.deepEqual(claim.privacy,privacy);
 assert.equal(claim.targetUuid,f.target.uuid);assert.equal(f.actor.system.resources.focus.value,proof.after);assert.equal(f.game.time.worldTime,proof.startedAt);
 assert.equal(f.checks.length,0);assert.equal(f.cards.length,0);assert.equal(f.effects.length,0);assert.equal(f.applications.length,0);assert.equal(f.patient.flags[f.M]?.salubriousKiss?.pending??null,null);
 const handoffs=choices.filter(q=>q.kind==='manual-treatment');assert.equal(handoffs.length,1);
 assert.equal(handoffs[0].title,'仙露三吻');assert.match(handoffs[0].prompt,/再聚能已完成/);assert.match(handoffs[0].choices[0].label,/确认免疫.*仅自己可见.*掷神秘.*应用结果并登记免疫/);
 if(reason==='medical-feat'){assert.equal(f.requests,0);assert.match(handoffs[0].prompt,/激进手术/)}
 else{assert.equal(f.requests,1);assert.equal(f.actor.flags[f.M].salubriousKissExecutions[0].state,'manual')}
});

test('a saved check followed by canceled damage keeps its exact card and cannot return a pre-dice handoff',async()=>{
 const f=ownerPair({manualDamageRoll:async()=>null});
 await assert.rejects(f.gm.roll(f.claim));const [execution]=f.actor.flags[f.M].salubriousKissExecutions;
 assert.equal(execution.state,'uncertain');assert.deepEqual(execution.result,{checkId:'card1'});
 await assert.rejects(f.gm.roll(f.claim));assert.equal(f.cards.length,1);assert.equal(f.evaluations,0);
});

for(const settings of [null,{blindRoll:false},{blindRoll:true,onlySkillBlindRoll:'',skipSkillBlindRoll:'occultism'}])test(`ordinary native treatment keeps its check and heal with Patreon ${JSON.stringify(settings)}`,async()=>{
 const f=ownerPair({checkContext:{}});
 if(!settings)f.game.modules.delete('patreon-v3');
 f.game.settings={get:(_module,key)=>settings?.[key]};
 const result=await f.gm.roll(f.claim);assert.equal(result.degree,2);assert.equal(f.cards.length,2);
 assert.equal(f.cards[0].author,f.user.id);assert.equal(f.cards[1].flags.pf2e.origin.messageId,result.checkId);
 assert.equal(f.actor.flags[f.M].salubriousKissExecutions[0].state,'done');
});

for(const mode of ['blind','self'])test(`native treatment preserves the originating player's ${mode} audience on both dice cards`,async()=>{
 const f=ownerPair({checkContext:{}});
 f.game.settings=f.gmGame.settings={get:(module,key)=>module==='patreon-v3'&&key==='blindRoll'&&mode==='blind'};
 const privacy={schema:1,userId:f.user.id,mode,blind:mode==='blind',whisper:[mode==='self'?f.user.id:f.gmGame.user.id]};
 const claim={...f.claim,privacy};f.setClaim(claim);
 const result=await f.gm.roll(claim);assert.equal(result.degree,2);assert.equal(f.cards.length,2);
 for(const card of f.cards){assert.equal(card.author,f.user.id);assert.equal(card.blind,privacy.blind);assert.deepEqual(card.whisper,privacy.whisper)}
});
