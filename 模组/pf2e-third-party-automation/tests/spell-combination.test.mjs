import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {showDualStrikeSetup} from '../scripts/dual-strike-setup.mjs';
import {showSpellCombinationSetup} from '../scripts/spell-combination-choices.mjs';
import {createDualStrikeAutomation} from '../scripts/dual-strike-automation.mjs';
import {createNativeCastEvents} from '../scripts/amp-cast-events.mjs';
import {createBravery} from '../scripts/bravery.mjs';
import {registerUsageEvents} from '../scripts/usage-events.mjs';
import {createNativeTargetSaves,selectNativeTargetSaveOwner} from '../scripts/native-target-saves.mjs';
import {UserFacingError} from '../scripts/errors.mjs';
import {createNativeChooser} from '../scripts/native-context.mjs';
import {createActivityResultLifecycle} from '../scripts/activity-result-lifecycle.mjs';
let api={};try{api=await import('../scripts/spell-combination.mjs')}catch(e){if(e.code!=='ERR_MODULE_NOT_FOUND')throw e}
const NS='pf2e-third-party-automation',S={strike:'Compendium.pf2e.actionspf2e.Item.QDW9H8XLIjuW2fE4',swipe:'Compendium.pf2e.feats-srd.Item.Fs88vjez9px2mmrC',combination:'Compendium.pf2e.actionspf2e.Item.zUWj4zmBNWOTzeFJ'};
const set=(o,p,v)=>{const bits=p.split('.'),key=bits.at(-1);let at=o;for(const k of bits.slice(0,-1))at=at[k]??={};if(key.startsWith('-='))delete at[key.slice(2)];else at[key]=v;};
/** Embedded Item create and delete on an actor whose items are an array, as in the fixture. */
function withEmbedded(actor){
 let created=0;
 actor.items.get=id=>actor.items.find(i=>i.id===id);actor.items.has=id=>actor.items.some(i=>i.id===id);
 actor.createEmbeddedDocuments=async(type,data)=>{assert.equal(type,'Item');const docs=data.map(source=>embedded(actor,{...structuredClone(source),_id:`created${created++}`}));actor.items.push(...docs);return docs;};
 actor.deleteEmbeddedDocuments=async(type,ids)=>{assert.equal(type,'Item');const removed=actor.items.filter(i=>ids.includes(i.id));for(const item of removed)actor.items.splice(actor.items.indexOf(item),1);return removed;};
 return actor;
}
function embedded(actor,source){return {...source,id:source._id,uuid:`${actor.uuid}.Item.${source._id}`,actor,async update(changes){for(const[k,v]of Object.entries(changes))set(this,k,v);return this}};}
const expendedEffect=(actor,messageId,combatId)=>embedded(actor,{_id:`expended-${messageId}`,type:'effect',name:'法术打击已用 Spellstrike Expended',system:{duration:{value:-1,unit:'encounter'}},flags:{[NS]:{nativeEffectKey:'spellstrike-expended',messageId,combatId}}});
const expended=f=>f.actor.items.filter(i=>i.flags?.[NS]?.nativeEffectKey==='spellstrike-expended').map(i=>({messageId:i.flags[NS].messageId,combatId:i.flags[NS].combatId}));
const earlier=[{messageId:'earlier',combatId:'c1'}];
const settle=()=>new Promise(resolve=>setImmediate(resolve));
function registered(provider){const hooks=new Map(),stop=provider.register({Hooks:{on:(event,callback)=>{hooks.set(event,callback);return event},off:event=>hooks.delete(event)}});return {hooks,stop};}
function roll(total=10){return {total,instances:[],options:{},toJSON(){return {total:this.total,instances:this.instances,options:structuredClone(this.options)}},async evaluate(){return this},alter(multiplier,addend){assert.equal(addend,0);return roll(total*multiplier)},async toMessage(data){return {...data,rolls:[this]}}};}
function selectSetup(form,map=0){
 return {weapon:form.weapons[0].value,spell:form.spells[0]?.value,fist:form.fists[0]?.value,order:'weapon',map:String(map),
  maneuver:form.spells[0]?.telekineticManeuver?'disarm':null,
  recipient:form.kind==='swipe'&&form.spells[0].capacity==='multiple'?'both':form.targets[0].value,saves:form.targets.map(t=>t.value)};
}
function fixture({kind='strike',map=0,outcomes=['success','success'],save='failure',spellSave=false,basic=true,attack=!spellSave,targets=kind==='swipe'?2:1,multi=false,charged=true,overlays=false,consumeFails=false}={}){
 const calls=[],messages=[],merges=[];
 const actor={id:'pc',uuid:'Actor.pc',type:'character',flags:{[NS]:{}},level:15,testUserPermission:()=>true,items:[],system:{resources:{focus:{value:3}}},async update(changes){for(const[k,v]of Object.entries(changes))set(this,k,v)}};
 const feat={id:'feature',uuid:'Actor.pc.Item.feature',sourceId:S[kind],type:kind==='swipe'?'feat':'action',actor,system:{rules:[]},name:kind};
 const scene={id:'s',tokens:new Map()};
 const targetDocs=Array.from({length:targets},(_,i)=>({id:`target${i}`,uuid:`Scene.s.Token.target${i}`,documentName:'Token',parent:scene,actor:{id:`target${i}`,uuid:`Actor.target${i}`,type:'npc'},object:{distanceTo:()=>5}}));
 for(const target of targetDocs){target.object.document=target;target.actor.getStatistic=()=>({check:{roll:async opts=>{calls.push({kind:'save',opts,target});const raw=new Message({speaker:{actor:target.actor.uuid},flags:{pf2e:{context:{type:'saving-throw',outcome:save,options:opts.extraRollOptions}}},rolls:[roll(20)]});await opts.callback?.(roll(20),save,raw);return roll(20);}}});}
 const origin={id:'pcToken',uuid:'Scene.s.Token.pcToken',documentName:'Token',parent:scene,actor,object:{distanceTo:()=>5,checkCollision:()=>false}};actor.getActiveTokens=()=>[origin];actor.getReach=()=>5;
 for(const token of [origin,...targetDocs])scene.tokens.set(token.id,token);
 const weapons=[{id:'weapon',slug:'sword',system:{equipped:{carryType:'held',handsHeld:1},traits:{value:[]}},isUnarmed:false},{id:'fist',slug:'fist',system:{equipped:{carryType:'worn',handsHeld:0},traits:{value:['unarmed']}},isUnarmed:true}].map(w=>({...w,uuid:`Actor.pc.Item.${w.id}`,name:w.id,actor,type:'weapon',category:w.isUnarmed?'unarmed':'martial',isMelee:true,hands:'1',isEquipped:true,get isHeld(){return this.system.equipped.carryType==='held'},get handsHeld(){return this.system.equipped.handsHeld}}));
 actor.system.actions=weapons.map((item,index)=>({type:'strike',ready:true,item,variants:[0,1,2].map(tier=>({roll:async opts=>{const i=calls.filter(c=>c.kind==='attack').length;calls.push({kind:'attack',index,tier,opts});const raw=new Message({speaker:{actor:'pc'},flags:{pf2e:{origin:{uuid:item.uuid,type:'weapon',actor:actor.uuid},context:{type:'attack-roll',outcome:outcomes[i],options:[...(opts.options??[])],target:{actor:opts.target.document.actor.uuid,token:opts.target.document.uuid}}}},rolls:[roll(25)]});await opts.callback(roll(25),outcomes[i],raw);return roll(25)}})),damage:async opts=>{calls.push({kind:'weapon-damage',index,opts});return roll(10)},critical:async opts=>{calls.push({kind:'weapon-damage',index,opts});return roll(20)}}));
 const spell={id:'spell',uuid:'Actor.pc.Item.spell',sourceId:'Compendium.pf2e.spells-srd.Item.TestSpell0000000',type:'spell',name:'test spell',actor,isAttack:attack,isCantrip:true,isFocusSpell:false,rank:8,system:{time:{value:'2'},traits:{value:attack?['attack']:[]},location:{value:'entry'},cast:{focusPoints:0},damage:{damage:{formula:'2d6'}},defense:spellSave?{save:{statistic:'reflex',basic}}:null,target:{value:multi?'2 creatures':'1 creature'},area:null},overlays:overlays?new Map([['variant1',{overlayType:'override',name:'Variant 1'}],['variant2',{overlayType:'override',name:'Variant 2'}]]):new Map(),appliedOverlays:new Map(),async getDamage(opts){calls.push({kind:'spell-damage',opts,overlays:[...this.appliedOverlays.values()]});return {template:{damage:{roll:roll(16)}},context:{options:new Set(),domains:['damage','spell-damage'],traits:['arcane']}}},loadVariant({overlayIds=[],castRank=this.rank}={}){return {...this,rank:castRank,isVariant:true,appliedOverlays:new Map(overlayIds.map(id=>['override',id]))}},async toMessage(event,{create,data}={}){assert.equal(create,false);calls.push({kind:'spell-card'});return new Message({speaker:{actor:'pc'},flags:{pf2e:{origin:{uuid:this.uuid,type:'spell',actor:actor.uuid,castRank:data?.castRank??this.rank}}},content:'spell card'})}};
 const entry={id:'entry',uuid:'Actor.pc.Item.entry',type:'spellcastingEntry',actor,isPrepared:true,isFlexible:false,statistic:{getChatData:()=>({dc:{value:35}})},async getSheetData(){return {groups:[{id:'cantrips',maxRank:8,active:[{spell,castRank:8,expended:false}]}]}}};spell.spellcasting=entry;
 actor.items=[feat,...weapons,spell,entry];withEmbedded(actor);actor.spellcasting={contents:[entry],collections:[]};
 // The magus fights in started encounter c1; an uncharged Spellstrike was spent there.
 if(!charged)actor.items.push(expendedEffect(actor,'earlier','c1'));
 actor._source={items:[]};actor.clone=changes=>{calls.push({kind:'infusion-clone',changes});return actor};
 class Message{constructor(data){Object.assign(this,data);this.sourceRolls=this.rolls?.map(r=>({...r,options:structuredClone(r.options??{})}));this.isCheckRoll=!!this.rolls?.length&&this.flags?.pf2e?.context?.type!=='damage-roll';}toObject(){return {...this,rolls:this.sourceRolls,flags:structuredClone(this.flags)}}async update(changes){for(const[k,v]of Object.entries(changes))set(this,k,v);return this}static async create(data){const msg=new Message(data);msg.id=`m${messages.length}`;messages.push(msg);game.messages.set(msg.id,msg);return msg}}
 const gm={id:'gm',settings:{},isGM:true,active:true},player={id:'player',active:true},users=Object.assign(new Map([[gm.id,gm],[player.id,player]]),{activeGM:gm});
 const game={user:gm,users,actors:new Map([[actor.id,actor],...targetDocs.map(t=>[t.actor.id,t.actor])]),messages:new Map(),modules:new Map([['pf2e-toolbelt',{active:true}]]),time:{worldTime:100},toolbelt:{api:{betterChat:{mergeDamageMessages:async(a,b,opts)=>{merges.push({a,b,opts});return new Message({flags:{pf2e:{context:{options:[]}}},rolls:[roll(a.rolls[0].total+b.rolls[0].total)]})}}}}};
 game.scenes=new Map([[scene.id,scene]]);
 game.combats=new Map([['c1',{id:'c1',started:true,combatants:new Map([['c1-member',{actor}]])}]]);
 const casts={addMatcher(){},captureUsage(){},register(){return()=>{}},async payForActivity(ctx){calls.push({kind:'payment',ctx});if(consumeFails)throw Error('法术资源不足');return {id:'paid'}},async ensurePaid(ctx){calls.push({kind:'bind-payment',ctx});return{id:'paid'}},async finishActivityWithoutSpell(ctx){calls.push({kind:'finish-payment',ctx})}};
 const chooser=async({title,choices})=>title.includes('多重')?String(map):choices[0].value;
 const nativeOperations={run:async(_ctx,_request,execute,beforeRoll)=>{await beforeRoll?.();return execute();},register(){}};
 assert.equal(typeof api.createSpellCombination,'function');const provider=api.createSpellCombination({game,choose:chooser,chooseSetup:form=>selectSetup(form,map),fromUuid:async uuid=>[actor,origin,...targetDocs,...actor.items].find(d=>d.uuid===uuid),nativeCasts:casts,nativeOperations});
 const message=new Message({id:'use1',author:player,speaker:{actor:'pc'},flags:{pf2e:{origin:{uuid:feat.uuid,type:feat.type,actor:actor.uuid}},[NS]:{usageInput:{actualUse:true,targetUuids:targetDocs.map(t=>t.uuid)}}}});game.messages.set(message.id,message);
 const use=()=>provider.executeUsage({actor,item:feat,message,user:game.users.get('player'),action:provider.resolveAction(feat)});
 return {provider,actor,feat,spell,entry,origin,targetDocs,calls,messages,merges,game,casts,use,message,Message,weapons,nativeOperations};
}
async function setup(options,fn){const previous=globalThis.CONFIG;try{const f=fixture(options);globalThis.CONFIG={ChatMessage:{documentClass:f.Message},Dice:{rolls:[]},PF2E:{}};await fn(f)}finally{globalThis.CONFIG=previous}}
function runWith(f,options={}){const p=api.createSpellCombination({game:f.game,chooseSetup:selectSetup,choose:async({choices})=>choices[0].value,fromUuid:async uuid=>[f.actor,f.origin,...f.targetDocs,...f.actor.items].find(d=>d.uuid===uuid),nativeCasts:f.casts,nativeOperations:f.nativeOperations,...options});return()=>p.executeUsage({actor:f.actor,item:f.feat,message:f.message,user:f.game.users.get('player'),action:p.resolveAction(f.feat)});}
const handoff=f=>{f.game.users.activeGM={id:'new-gm'}};
test('a PC target save is dispatched to its owner and closing it never rolls on GM',()=>setup({spellSave:true},async f=>{
 f.targetDocs[0].actor.type='character';let requested=0;
 const use=runWith(f,{runTargetSave:async(context,request)=>{requested++;assert.equal(context.sourceItem.uuid,f.spell.uuid);assert.equal(context.target,f.targetDocs[0]);assert.equal(request.statistic,'reflex');return {status:'cancelled'};}});
 const card=observeUsageCard(f,{resolveAction:f.provider.resolveAction,executeUsage:use});
 await card.create();assert.equal(f.message.flags[NS].usage.status,'cancelled');assert.match(card.render(),/已取消.*手动/);assert.deepEqual(card.errors,[]);card.stop();
 assert.equal(f.message.flags[NS].spellCombinationUse.state,'cancelled');await assert.rejects(use(),/重试/);
 assert.equal(requested,1);assert.equal(f.calls.filter(c=>c.kind==='save').length,0);assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);
 assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);assert.equal(f.calls.filter(c=>c.kind==='weapon-damage').length,0);
}));
for(const choice of [null,undefined,'unknown'])test(`GM target owner selection: ${choice===null?'close':String(choice)} on a paid Spellstrike card`,()=>setup({spellSave:true},async f=>{
 const target=f.targetDocs[0].actor;target.type='character';
 for(const id of ['owner1','owner2'])f.game.users.set(id,{id,active:true});
 target.testUserPermission=user=>user.isGM||user.id.startsWith('owner');
 const choose=createNativeChooser({game:f.game,show:async()=>choice});
 const service=createNativeTargetSaves({game:f.game,scope:'spell-combination',choose});
 service.register({Hooks:{},socket:{register(){},executeAsUser(){assert.fail('no owner was selected')}}});
 const use=runWith(f,{runTargetSave:service.run}),card=observeUsageCard(f,{resolveAction:f.provider.resolveAction,executeUsage:use});
 await card.create();const usage=f.message.flags[NS].usage;
 assert.equal(usage.status,choice===null?'cancelled':'error');assert.equal(f.message.flags[NS].spellCombinationUse.state,usage.status);
 if(choice===null){assert.match(card.render(),/手动/);assert.deepEqual(card.errors,[]);}else assert.match(card.errors[0],/无效/);
 assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);
 assert.ok(f.messages.every(m=>!m.flags?.[NS]?.nativeTargetSaves));card.stop();
}));
test('closing a second Spell Swipe save preserves the first settlement and never repeats its die or either attack',()=>setup({kind:'swipe',spellSave:true,multi:true},async f=>{
 f.targetDocs[1].actor.type='character';
 const use=runWith(f,{runTargetSave:async()=>({status:'cancelled'})}),result=await use();
 assert.equal(result.status,'cancelled');assert.match(result.result,/手动/);await assert.rejects(use(),/重试/);
 assert.equal(f.calls.filter(c=>c.kind==='attack').length,2);assert.equal(f.calls.filter(c=>c.kind==='save').length,1);
 assert.equal(f.calls.filter(c=>c.kind==='weapon-damage').length,1);assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);
 assert.deepEqual(f.messages.filter(m=>m.flags?.[NS]?.spellCombinationDamage).map(m=>m.flags[NS].spellCombinationDamage.targetUuid),[f.targetDocs[0].uuid]);
}));
test('uncertain PC target saves are errors and retain the paid spell',()=>setup({spellSave:true},async f=>{
 f.targetDocs[0].actor.type='character';
 const use=runWith(f,{runTargetSave:async()=>({status:'uncertain'})});
 await assert.rejects(use(),/未确认|未完成/);assert.equal(f.message.flags[NS].spellCombinationUse.state,'error');
 assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);
}));
test('owner selection rejects a non-null value outside the offered list',async()=>{
 const game={user:{id:'gm',isGM:true},users:new Map(['a','b'].map(id=>[id,{id,active:true}]))};
 const actor={id:'pc',uuid:'Actor.pc',testUserPermission:()=>true};
 await assert.rejects(selectNativeTargetSaveOwner({game,actor,choose:async()=>'unlisted'}),/无效/);
});
test('private target-owner error details stay off both public spell activity flags',()=>setup({spellSave:true},async f=>{
 f.targetDocs[0].actor.type='character';
 const use=runWith(f,{runTargetSave:async({sourceMessage,target})=>{
  sourceMessage.flags[NS].nativeTargetSaves={request:{scope:'spell-combination',binding:{targetUuid:target.uuid},status:'uncertain'}};
  throw new UserFacingError('hidden target, degree and DC');
 }});
 const card=observeUsageCard(f,{resolveAction:f.provider.resolveAction,executeUsage:use});
 await card.create();assert.equal(f.message.flags[NS].usage.status,'error');assert.match(card.render(),/GM/);
 assert.doesNotMatch(JSON.stringify(f.message.flags[NS]),/hidden target/);assert.doesNotMatch(card.render(),/hidden target/);card.stop();
}));
for(const hidden of ['blind Strike','hidden check results'])test(`closing a target save after ${hidden} gives only a private handoff on the public card`,()=>setup({spellSave:true},async f=>{
 if(hidden==='blind Strike'){
  const create=f.Message.create;f.Message.create=data=>create(data.flags?.[NS]?.spellCombinationAttack?{...data,blind:true,whisper:['gm']}:data);
 }else f.game.pf2e={settings:{metagame:{results:false}}};
 f.targetDocs[0].actor.type='character';const use=runWith(f,{runTargetSave:async()=>({status:'cancelled'})});
 const card=observeUsageCard(f,{resolveAction:f.provider.resolveAction,executeUsage:use});
 await card.create();assert.equal(f.message.flags[NS].usage.status,'cancelled');assert.match(card.render(),/能看到掷骰的人/);
 assert.doesNotMatch(card.render(),/豁免|命中|失败|target0|伤害/);card.stop();
}));
test('an NPC native save returning null without a confirmed close remains a failure',()=>setup({spellSave:true},async f=>{
 f.targetDocs[0].actor.getStatistic=()=>({check:{roll:async()=>null}});
 await assert.rejects(f.use(),/未完成|未确认/);assert.equal(f.message.flags[NS].spellCombinationUse.state,'error');
}));
test('the GM closing the matching NPC save dialog keeps the paid Spellstrike on the original card',()=>setup({spellSave:true},async f=>{
 const events=new Map(),Hooks={on(name,fn){events.set(name,fn);return name},off(name){events.delete(name)}};
 f.targetDocs[0].actor.getStatistic=()=>({check:{async roll(opts){
  const accepted=await new Promise(resolve=>{const app={context:{options:new Set(opts.extraRollOptions)},resolve};events.get('renderCheckModifiersDialog')?.(app);app.resolve(false)});
  assert.equal(accepted,false);return null;
 }}});
 const use=runWith(f,{Hooks});assert.equal((await use()).status,'cancelled');
 assert.equal(f.message.flags[NS].spellCombinationUse.state,'cancelled');assert.equal(events.size,0);
}));
test('a PC target native degree continues the already paid spell with its selected overlay and no GM save',()=>setup({spellSave:true,overlays:true},async f=>{
 f.targetDocs[0].actor.type='character';let requested=0;
 await runWith(f,{runTargetSave:async(context,request)=>{
  requested++;assert.equal(context.sourceMessage.flags[NS].usageGenerated,true);assert.equal(context.sourceItem.actor,f.actor);assert.equal(request.rank,8);assert.deepEqual(request.overlayIds,['variant1']);assert.deepEqual(request.dc,{value:35});
  const check=await f.Message.create({author:{id:'target-player'},speaker:{actor:'target0'},flags:{pf2e:{context:{type:'saving-throw',outcome:'failure'}},[NS]:{nativeTargetSave:{saveUserId:'target-player'}}},rolls:[roll(15)]});return {status:'rolled',messageId:check.id,check};
 }})();
 assert.equal(requested,1);assert.equal(f.calls.filter(c=>c.kind==='save').length,0);assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.equal(f.calls.filter(c=>c.kind==='spell-damage').length,1);assert.equal(f.merges.length,1);
 const card=f.messages.find(m=>m.flags?.[NS]?.spellCombinationSave);assert.equal(card.author.id,'target-player');assert.equal(card.flags[NS].usageGenerated,true);
}));
function dualUse(f,{takedown=false,map=0,chooseSetup=async()=>({first:f.weapons[0].id,second:f.weapons[1].id,map})}={}){
 f.feat.type='feat';f.feat.sourceId=takedown?'Compendium.pf2e.feats-srd.Item.Gw0wGXikhAhiGoud':'Compendium.pf2e.feats-srd.Item.onde0SxLoxLBTnvm';
 f.feat.system.rules=[{key:'FlatModifier',predicate:[{or:['double-slice-second',NS+':double-slice-second']}]}];
 f.weapons[1].system.equipped={carryType:'held',handsHeld:1};
 f.game.pf2e??={Modifier:class{constructor(data){Object.assign(this,data);}}};
 const provider=createDualStrikeAutomation({game:f.game,nativeOperations:f.nativeOperations,fromUuid:async uuid=>[f.origin,...f.targetDocs].find(d=>d.uuid===uuid),chooseSetup});
 return ()=>provider.executeUsage({actor:f.actor,item:f.feat,message:f.message,user:{id:'player'},action:takedown?'dual:twin-takedown':'dual:double-slice'});
}
function twinPair(f){
 for(const item of f.weapons){item.system.traits.value=['twin'];item.system.baseItem='sawtooth-saber';}
 // The native contextual Strike owns all damage arithmetic. This boundary stub
 // distinguishes its result from the original Strike; real PF2e QA covers dice,
 // circumstance stacking and critical multiplication.
 f.actor.clone=changes=>{f.calls.push({kind:'twin-clone',changes});return {system:{actions:f.actor.system.actions.map(s=>({...s,damage:async opts=>{f.calls.push({kind:'twin-damage',opts,item:s.item});return roll(11)},critical:async opts=>{f.calls.push({kind:'twin-damage',opts,item:s.item});return roll(22)}}))}}};
}
for(const mode of ['attack','all'])test(`dual Strike rejects Patreon ${mode} flat checks before spending the activity`,()=>setup({},async f=>{
 f.game.modules.set('patreon-v3',{active:true});
 let current=mode;f.game.settings={get:(module,key)=>module==='patreon-v3'&&key==='flatCheck'?current:undefined};
 const use=dualUse(f);
 await assert.rejects(use(),/Patreon.*平检/);
 assert.equal(f.actor.flags[NS].dualStrikeUses,undefined);
 assert.equal(f.calls.filter(call=>['attack','weapon-damage'].includes(call.kind)).length,0);
 assert.equal(f.messages.length,0);
 current='no';await use();
 assert.equal(f.calls.filter(call=>call.kind==='attack').length,2);
}));
test('an inactive Patreon module does not block a dual Strike',()=>setup({},async f=>{
 f.game.modules.set('patreon-v3',{active:false});f.game.settings={get:()=> 'attack'};
 await dualUse(f)();assert.equal(f.calls.filter(call=>call.kind==='attack').length,2);
}));
test('combination native attack and damage are dispatched to the original owner',()=>setup({kind:'combination'},async f=>{
 const requests=[];
 await runWith(f,{nativeOperations:{async run(ctx,request,execute){assert.equal(ctx.user.id,'player');assert.equal(ctx.message,f.message);requests.push(request);return execute();},register(){}}})();
 assert.deepEqual(requests.map(request=>request.type),['attack','attack','damage','damage']);
 assert(requests.every(request=>request.targetUuid===f.targetDocs[0].uuid));
}));
test('dual Strikes and damage are dispatched to the original owner',()=>setup({},async f=>{
 const requests=[];f.nativeOperations.run=async(ctx,request,execute)=>{assert.equal(ctx.user.id,'player');requests.push(request);return execute();};
 await dualUse(f)();assert.deepEqual(requests.map(request=>request.type),['attack','damage','attack','damage']);
 for(const request of requests.filter(r=>r.type==='attack')){assert.equal(request.automaticFlatChecks,true);assert.equal(request.tokenUuid,f.origin.uuid);assert.equal(request.targetUuid,f.targetDocs[0].uuid);}
}));
test('cancelled first Spellstrike native window preserves its spell resource and charge',()=>setup({},async f=>{
 const use=runWith(f,{nativeOperations:{run:async()=>({status:'cancelled'}),register(){}}});
 const result=await use();await assert.rejects(use,/重试/);
 assert.equal(result.status,'cancelled');assert.equal(f.calls.filter(call=>call.kind==='payment').length,0);
 assert.deepEqual(expended(f),[]);assert.equal(f.message.flags[NS].spellCombinationUse.state,'cancelled');
}));
for(const action of ['cancel','close'])test(`native dialog ${action} leaves both weapon and spell combination activities unspent`,async t=>{
 const core=process.env.FVTT_NATIVE_APP??'C:/Program Files/Foundry Virtual Tabletop/resources/app';
 const source=readFileSync(join(core,'client/applications/api/dialog.mjs'),'utf8');
 const definition=source.slice(source.indexOf('export default class DialogV2')).replace('export default class','return class');
 class Application extends EventTarget{
  constructor(options){
   super();
   this.options={...options,buttons:Object.fromEntries(options.buttons.map(b=>[b.action,b])),form:{closeOnSubmit:true}};
   this.element={querySelector:()=>({disabled:false})};
  }
  render(){
   if(action==='close')this.close();
   else this._onSubmit({dataset:{action}},new Event('submit'));
  }
  close(){this.dispatchEvent(new Event('close'))}
 }
 const DialogV2=Function('ApplicationV2',definition)(Application);
 const previous=globalThis.foundry;t.after(()=>{globalThis.foundry=previous});
 globalThis.foundry={applications:{api:{DialogV2}}};
 assert.equal(await DialogV2.wait({buttons:[{action:'cancel',callback:()=>null}]}),action==='close'?null:'cancel');
 const cancelWith=show=>async form=>{
  const result=await show(form);assert.equal(result,null);return result;
 };
 for(const kind of ['strike','swipe','combination','booming','double-slice','twin-takedown']){
  await setup({kind:Object.hasOwn(S,kind)?kind:'strike',charged:kind!=='booming'},async f=>{
   let use;
   if(kind==='double-slice'||kind==='twin-takedown'){
    f.actor.signature='hunter';f.targetDocs[0].actor.getRollOptions=()=>['self:prey:hunter'];
    use=dualUse(f,{takedown:kind==='twin-takedown',chooseSetup:cancelWith(showDualStrikeSetup)});
   }else{
    if(kind==='booming'){
     firearm(f);f.actor.items.push({...f.feat,id:'spellstrike',uuid:'Actor.pc.Item.spellstrike'});
     Object.assign(f.feat,{type:'spell',sourceId:boomingSource,spellcasting:f.entry});
     f.feat.system={traits:{value:['focus','magus']},time:{value:'1'}};
    }
    use=runWith(f,{volatileSparkEnabled:kind==='booming',chooseSetup:cancelWith(showSpellCombinationSetup)});
   }
   const flags=structuredClone(f.actor.flags),charge=expended(f);
   assert.equal((await use()).status,'cancelled',kind);
   assert.deepEqual(f.actor.flags,flags,kind);assert.deepEqual(expended(f),charge,kind);assert.equal(f.actor.system.resources.focus.value,3,kind);
   assert.equal(f.message.flags[NS].spellCombinationUse,undefined,kind);
   assert.deepEqual(f.calls,[],kind);assert.deepEqual(f.messages,[],kind);
  });
 }
 await setup({charged:false},async f=>{
  const casts=paidBooming(f),use=runWith(f,{volatileSparkEnabled:true,nativeCasts:casts,chooseSetup:cancelWith(showSpellCombinationSetup)});
  assert.equal((await use()).status,'cancelled');await assert.rejects(use(),/重试|未完成/);
  assert.equal(f.actor.system.resources.focus.value,2);assert.deepEqual(expended(f),[]);
  assert.equal(f.actor.flags[NS].nativeCasts[0].state,'used');assert.deepEqual(f.calls,[]);
 });
});
for(const kind of ['strike','double-slice'])test(`${kind} shows the original target only in the recipient’s visible setup`,async t=>{
 const previous=globalThis.foundry;t.after(()=>{globalThis.foundry=previous;});
 let html;
 globalThis.foundry={applications:{api:{DialogV2:{wait:config=>{html=config.content;return false;}}}}};
 await setup({},async f=>{
  const target=f.targetDocs[0],user=f.message.author;
  target.name='桥卫 <甲>';target.actor.name='秘密本名';target.object.isVisible=true;target.playersCanSeeName=true;
  f.message.isContentVisible=true;
  const game={...f.game,user,pf2e:{settings:{tokens:{nameVisibility:true}}}};
  user.targets=new Set([{document:{name:'新目标'}}]);
  const chooseSetup=async form=>{
   const show=kind==='strike'?showSpellCombinationSetup:showDualStrikeSetup;
   const data=kind==='strike'?form:{twin:form.twin,weapons:form.weapons,targetUuid:form.targetUuid};
   assert.doesNotMatch(JSON.stringify(data),/桥卫|秘密本名/);
   const render=async (context={game,message:f.message})=>{
    assert.equal(await show(data,context),null);
    assert.doesNotMatch(html,/新目标|秘密本名|Scene\.s\.Token|<甲>|name="target/);
    return html;
   };
   assert.match(await render(),/原目标.*桥卫 &lt;甲&gt;/);
   target.playersCanSeeName=false;assert.doesNotMatch(await render(),/桥卫/);
   target.actor.testUserPermission=(u,p)=>u===user&&p==='OWNER';assert.match(await render(),/桥卫/);
   target.hidden=true;assert.doesNotMatch(await render(),/桥卫/);
   assert.match(await render({game:f.game,message:f.message}),/桥卫/);
   target.hidden=false;target.object.isVisible=false;assert.doesNotMatch(await render(),/桥卫/);
   target.object.isVisible=true;f.message.blind=true;assert.doesNotMatch(await render(),/桥卫/);
   f.message.blind=false;f.message.isContentVisible=false;assert.doesNotMatch(await render(),/桥卫/);
   assert.doesNotMatch(await render({game}),/桥卫/);
   return null;
  };
  const use=kind==='strike'?runWith(f,{chooseSetup}):dualUse(f,{chooseSetup});
  assert.equal((await use()).status,'cancelled');assert.deepEqual(f.calls,[]);assert.deepEqual(f.messages,[]);
  assert.doesNotMatch(JSON.stringify(f.message.flags),/桥卫|秘密本名/);
 });
});
test('Double Slice stops before spending the activity if its token changes actor during setup',()=>setup({},async f=>{
 const use=dualUse(f,{chooseSetup:()=>{
  f.targetDocs[0].actor={id:'other',uuid:'Actor.other'};
  return {first:f.weapons[0].id,second:f.weapons[1].id,map:0};
 }});
 await assert.rejects(use(),/目标角色已改变/);
 assert.equal(f.actor.flags[NS].dualStrikeUses,undefined);
 assert.deepEqual(f.calls,[]);assert.deepEqual(f.messages,[]);
}));
test('a missed paid Spellstrike keeps one native spell card for a later kept reroll',()=>setup({outcomes:['failure']},async f=>{
 await f.use();
 const cards=f.messages.filter(message=>message.flags?.[NS]?.spellCombination);
 assert.equal(cards.length,1);assert.equal(cards[0].flags[NS].usageGenerated,true);
 assert.equal(f.calls.filter(call=>call.kind==='payment').length,1);
 assert.equal(f.calls.filter(call=>call.kind==='finish-payment').length,0);
 assert.equal(f.calls.filter(call=>call.kind==='spell-damage').length,0);
}));
test('a cancelled second Spell Swipe keeps the first paid spell available on its native card',()=>setup({kind:'swipe'},async f=>{
 let attacks=0;const original=f.nativeOperations.run;
 f.nativeOperations.run=async(ctx,request,...args)=>request.type==='attack'&&++attacks===2?{status:'cancelled'}:original(ctx,request,...args);
 const result=await f.use();assert.equal(result.status,'cancelled');
 assert.equal(f.messages.filter(message=>message.flags?.[NS]?.spellCombination).length,1);
 assert.equal(f.calls.filter(call=>call.kind==='payment').length,1);
}));
for(const takedown of [false,true])for(const outcomes of [['success','success'],['failure','success'],['success','criticalSuccess']])test(`paired twin weapons use native bonus on the second Strike only (${takedown?'Takedown':'Double Slice'}, ${outcomes})`,()=>setup({outcomes},async f=>{
 twinPair(f);f.actor.signature='hunter';f.targetDocs[0].actor.getRollOptions=()=>['self:prey:hunter'];
 const use=dualUse(f,{takedown});await use();await use();
 assert.equal(f.calls.filter(c=>c.kind==='twin-clone').length,1);
 const rule=f.calls.find(c=>c.kind==='twin-clone').changes.items.at(-1).system.rules[0];
 assert.equal(rule.key,'FlatModifier');assert.equal(rule.type,'circumstance');assert.equal(rule.value,'@weapon.system.damage.dice');assert.equal(rule.selector,`${f.weapons[1].id}-damage`);
 const damage=f.calls.filter(c=>c.kind==='twin-damage');assert.equal(damage.length,1);assert.equal(damage[0].item.id,f.weapons[1].id);
 assert(rule.predicate.includes(`item:id:${f.weapons[1].id}`));assert(rule.predicate.includes('item:trait:twin'));assert(rule.predicate.some(p=>damage[0].opts.options.has(p)));
 assert.equal(damage[0].opts.target.document.uuid,f.targetDocs[0].uuid);assert.equal(damage[0].opts.checkContext.outcome,outcomes[1]);
 assert.equal(f.calls.filter(c=>c.kind==='weapon-damage').length,outcomes[0]==='success'?1:0);
 assert.equal(f.messages.at(-1).rolls[0].total,(outcomes[0]==='success'?10:0)+(outcomes[1]==='criticalSuccess'?22:11));
 assert.deepEqual(f.actor._source.items,[],'no persistent effect or turn history is written');
}));
for(const mismatch of ['different-type','first-not-twin','second-not-twin','unknown-type'])test(`unconfirmed twin pairing leaves native manual damage unchanged (${mismatch})`,()=>setup({},async f=>{
 twinPair(f);
 if(mismatch==='different-type')f.weapons[1].system.baseItem='khopesh';
 if(mismatch==='first-not-twin')f.weapons[0].system.traits.value=[];
 if(mismatch==='second-not-twin')f.weapons[1].system.traits.value=[];
 if(mismatch==='unknown-type')for(const w of f.weapons)delete w.system.baseItem;
 await dualUse(f)();assert.equal(f.calls.filter(c=>c.kind==='twin-clone').length,0);assert.equal(f.messages.at(-1).rolls[0].total,20);
}));
test('a missed second Strike does not prepare any twin damage clone',()=>setup({outcomes:['success','failure']},async f=>{twinPair(f);await dualUse(f)();assert.equal(f.calls.filter(c=>c.kind==='twin-clone').length,0);assert.equal(f.messages.at(-1).rolls[0].total,10)}));
for(const same of [false,true])test(`unknown weapon base uses exact source identity (${same?'matching':'different'})`,()=>setup({},async f=>{
 twinPair(f);for(const w of f.weapons)delete w.system.baseItem;
 f.weapons[0].sourceId='Compendium.pf2e.equipment-srd.Item.nativeTwin';f.weapons[1].sourceId=same?f.weapons[0].sourceId:'Compendium.other.Item.nativeTwin';
 await dualUse(f)();assert.equal(f.calls.filter(c=>c.kind==='twin-clone').length,same?1:0);assert.equal(f.messages.at(-1).rolls[0].total,same?21:20);
}));
for(const kind of ['dual','swipe','combination'])for(const deleted of ['source','target','scene'])test(`${kind} cannot continue after its ${deleted} is deleted between Strikes`,()=>setup({kind:kind==='dual'?'strike':kind},async f=>{
 const use=kind==='dual'?dualUse(f):f.use;
 const strike=f.actor.system.actions[0].variants[0],original=strike.roll;
 strike.roll=async opts=>{const result=await original(opts);if(deleted==='scene')f.game.scenes.clear();else{const token=deleted==='source'?f.origin:f.targetDocs.at(-1);token.parent.tokens.delete(token.id);token.object=null;}return result};
 await assert.rejects(use,/来源|目标|场景/);
 if(kind==='dual')await use();else await assert.rejects(use,/未完成|重试|确认/);
 assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);
 assert.equal(f.calls.filter(c=>c.kind==='payment').length,kind==='swipe'?1:0);
 assert.equal(f.messages.filter(m=>m.flags[NS]?.dualStrike||m.flags[NS]?.spellCombinationDamage).length,0);
}));
for(const outcomes of [['success','success'],['failure','success']])test('Dual Strike publishes the fixed recipient after one or two hits',()=>setup({outcomes},async f=>{
 f.game.user.targets=new Set([{document:{uuid:'Scene.s.Token.gm-current'}}]);
 f.feat.type='feat';f.feat.sourceId='Compendium.pf2e.feats-srd.Item.onde0SxLoxLBTnvm';
 f.feat.system.rules=[{key:'FlatModifier',predicate:[{or:['double-slice-second',NS+':double-slice-second']}]}];
 f.weapons[1].system.equipped={carryType:'held',handsHeld:1};
 f.game.pf2e??={Modifier:class{constructor(data){Object.assign(this,data);}}};
 const forbidden=()=>{throw Error('spatial probe must not run')};
 f.actor.getReach=forbidden;f.origin.object.distanceTo=forbidden;f.origin.object.checkCollision=forbidden;
 const provider=createDualStrikeAutomation({game:f.game,nativeOperations:f.nativeOperations,fromUuid:async uuid=>[f.origin,...f.targetDocs].find(d=>d.uuid===uuid),chooseSetup:async()=>({first:f.weapons[0].id,second:f.weapons[1].id,map:0})});
 await provider.executeUsage({actor:f.actor,item:f.feat,message:f.message,user:{id:'player'},action:'dual:double-slice'});
 await provider.executeUsage({actor:f.actor,item:f.feat,message:f.message,user:{id:'player'},action:'dual:double-slice'});
 assert.equal(f.calls.filter(c=>c.kind==='attack').length,2,'The original activity still cannot repeat either Strike');
 const cards=f.messages.filter(m=>m.flags[NS]?.dualStrike);
 assert.equal(cards.length,1);
 assert.deepEqual(cards[0].flags['pf2e-toolbelt']?.targetHelper?.targets,['Scene.s.Token.target0']);
 assert.equal(cards[0].flags.pf2e.context.target.token,'Scene.s.Token.target0');
}));
for(const kind of ['strike','combination','swipe'])test(`${kind} GM damage cards retain each recipient for Toolbelt instead of the GMs current target`,()=>setup({kind},async f=>{
 f.game.user.targets=new Set([{document:{uuid:'Scene.s.Token.gm-current'}}]);
 await f.use();
 const cards=f.messages.filter(m=>m.flags[NS]?.spellCombinationDamage);
 assert.deepEqual(cards.map(m=>m.flags['pf2e-toolbelt']?.targetHelper?.targets),kind==='swipe'?[['Scene.s.Token.target0'],['Scene.s.Token.target1']]:[['Scene.s.Token.target0']]);
}));
test('queued GM rest stops on handoff instead of overwriting the new GMs discharged state',()=>setup({},async f=>{
 let enter,release,onRest;const entered=new Promise(resolve=>{enter=resolve}),pending=new Promise(resolve=>{release=resolve}),errors=[];
 const provider=api.createSpellCombination({game:f.game,nativeCasts:f.casts,fromUuid:async uuid=>[f.actor,f.origin,...f.targetDocs,...f.actor.items].find(d=>d.uuid===uuid),chooseSetup:async form=>{enter();await pending;return selectSetup(form)},onError:error=>errors.push(error)});
 onRest=registered(provider).hooks.get('pf2e.restForTheNight');
 let writes=0;const update=f.actor.update,remove=f.actor.deleteEmbeddedDocuments;f.actor.update=async changes=>{writes++;return update.call(f.actor,changes)};f.actor.deleteEmbeddedDocuments=async(...args)=>{writes++;return remove(...args)};
 const use=provider.executeUsage({actor:f.actor,item:f.feat,message:f.message,user:f.game.users.get('player'),action:provider.resolveAction(f.feat)});await entered;
 onRest(f.actor);await settle();assert.equal(writes,0);
 handoff(f);f.actor.items.push(expendedEffect(f.actor,'new-gm-cast','c1'));release();
 await assert.rejects(use,/GM/);await settle();
 assert.equal(writes,0);assert.deepEqual(expended(f),[{messageId:'new-gm-cast',combatId:'c1'}]);assert.equal(errors.length,1);assert.match(errors[0].message,/GM/);
}));
test('ordinary Player OWNER rest still restores Spellstrike without becoming the active GM',()=>setup({charged:false},async f=>{
 f.game.user={id:'player',isGM:false};f.actor.testUserPermission=(user,permission)=>user.id==='player'&&permission==='OWNER';let writes=0;const errors=[],update=f.actor.update,remove=f.actor.deleteEmbeddedDocuments;
 f.actor.update=async changes=>{writes++;return update.call(f.actor,changes)};f.actor.deleteEmbeddedDocuments=async(...args)=>{writes++;return remove(...args)};
 const provider=api.createSpellCombination({game:f.game,nativeCasts:f.casts,onError:error=>errors.push(error)});
 registered(provider).hooks.get('pf2e.restForTheNight')(f.actor);await settle();
 assert.equal(writes,1);assert.deepEqual(expended(f),[]);assert.equal(errors.length,0);assert.equal(f.game.users.activeGM.id,'gm');
}));
for(const kind of ['strike','combination'])test(`${kind} stops after GM handoff during a player choice before payment, record or attack`,()=>setup({kind},async f=>{
 const use=runWith(f,{chooseSetup:async form=>{handoff(f);return selectSetup(form)}});await assert.rejects(use,/GM/);assert.equal(f.calls.filter(c=>['attack','payment'].includes(c.kind)).length,0);assert.equal(f.message.flags[NS].spellCombinationUse,undefined);assert.deepEqual(expended(f),[]);
}));
test('a queued usage rechecks GM authority before its first choice or mutation',()=>setup({kind:'combination'},async f=>{
 const promise=f.use();handoff(f);await assert.rejects(()=>promise,/GM|无权/);assert.equal(f.calls.length,0);assert.equal(f.message.flags[NS].spellCombinationUse,undefined);
}));
test('handoff after the first Combination hit stops the second hit and preserves the started receipt',()=>setup({kind:'combination'},async f=>{
 await assert.rejects(runWith(f,{afterAttack:async()=>handoff(f)}),/GM/);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);assert.equal(f.messages.length,1);assert.equal(f.message.flags[NS].spellCombinationUse.state,'started');assert.equal(f.calls.filter(c=>c.kind==='weapon-damage').length,0);
}));
test('native attack callback cannot publish a card after GM handoff during the roll',()=>setup({kind:'combination'},async f=>{
 const variant=f.actor.system.actions[0].variants[0],native=variant.roll;variant.roll=async opts=>{handoff(f);return native(opts)};
 await assert.rejects(f.use,/GM/);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);assert.equal(f.messages.length,0);assert.equal(f.message.flags[NS].spellCombinationUse.state,'started');
}));
test('GM handoff after an already-paid spell keeps the started receipt and blocks discharge writes',()=>setup({},async f=>{
 const pay=f.casts.payForActivity;f.casts.payForActivity=async ctx=>{const result=await pay(ctx);handoff(f);return result};
 await assert.rejects(f.use,/GM/);assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.equal(f.calls.filter(c=>c.kind==='attack').length,0);assert.equal(f.message.flags[NS].spellCombinationUse.state,'started');assert.deepEqual(expended(f),[]);
}));
test('a spell-card draft returning after GM handoff cannot publish or bind the canonical card',()=>setup({},async f=>{
 const toMessage=f.spell.toMessage;f.spell.toMessage=async(...args)=>{const result=await toMessage.apply(f.spell,args);handoff(f);return result};
 await assert.rejects(f.use,/GM/);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);assert.equal(f.calls.filter(c=>c.kind==='bind-payment').length,0);assert.equal(f.messages.length,1);assert.equal(f.message.flags[NS].spellCombinationUse.state,'started');assert.deepEqual(expended(f),[{messageId:f.message.id,combatId:'c1'}]);
}));
test('a completed Toolbelt merge after GM handoff cannot publish damage or mark the activity done',()=>setup({kind:'combination'},async f=>{
 const merge=f.game.toolbelt.api.betterChat.mergeDamageMessages;f.game.toolbelt.api.betterChat.mergeDamageMessages=async(...args)=>{const result=await merge(...args);handoff(f);return result};
 await assert.rejects(f.use,/GM/);assert.equal(f.calls.filter(c=>c.kind==='attack').length,2);assert.equal(f.messages.length,2);assert.equal(f.message.flags[NS].spellCombinationUse.state,'started');
}));
test('exact source routing rejects same-name and same-slug items',()=>setup({},async f=>{assert.equal(f.provider.resolveAction(f.feat),'spell-combination:strike');assert.equal(f.provider.resolveAction({type:'action',name:'Spellstrike',system:{slug:'spellstrike'}}),null)}));
test('Overwhelming Combination uses weapon and fist, successive MAP, and one merged IWR card',()=>setup({kind:'combination',map:1},async f=>{await f.use();const attacks=f.calls.filter(c=>c.kind==='attack');assert.deepEqual(attacks.map(c=>c.index),[0,1]);assert.deepEqual(attacks.map(c=>c.tier),[1,2]);assert.equal(f.merges.length,1);assert.equal(f.messages.at(-1).rolls[0].total,20);assert.equal(f.calls.filter(c=>c.kind==='payment').length,0)}));

test('Spellstrike offers each weapon’s own attack numbers; Overwhelming Combination keeps the generic ones',async()=>{
 for(const kind of ['strike','combination'])await setup({kind},async f=>{
  for(const strike of f.actor.system.actions){strike.totalModifier=19;strike.variants.forEach((variant,map)=>{variant.penalty=[0,-5,-10][map];});}
  let form;assert.equal((await runWith(f,{chooseSetup:async received=>{form=received;return null;}})()).status,'cancelled');
  if(kind==='strike')assert.deepEqual(form.weapons[0].maps.map(m=>m.label),['第 1 次（+19）','第 2 次（MAP -5，+14）','第 3 次及以后（MAP -10，+9）']);
  else assert.ok(form.weapons.every(weapon=>!('maps' in weapon)),'its first attack may be the fist');
 });
});

test('Overwhelming Combination accepts a one-handed base weapon wielded in two hands',()=>setup({kind:'combination'},async f=>{
 const weapon=f.weapons[0];weapon.hands='1';weapon.system.equipped.handsHeld=2;await f.use();assert.equal(f.calls.filter(c=>c.kind==='attack').length,2);
}));
test('a two-handed weapon held in only one hand is not a wielded Combination weapon',()=>setup({kind:'combination'},async f=>{
 const weapon=f.weapons[0];weapon.hands='2';weapon.system.equipped.handsHeld=1;weapon.system.traits.value=['finesse'];await assert.rejects(f.use());assert.equal(f.calls.filter(c=>c.kind==='attack').length,0);
}));
test('Spellstrike consumes once before attacking and combines attack spell damage at its Strike degree',()=>setup({outcomes:['criticalSuccess']},async f=>{await f.use();assert.deepEqual(f.calls.filter(c=>['payment','attack','spell-damage'].includes(c.kind)).map(c=>c.kind),['payment','attack','spell-damage']);assert.equal(f.messages.at(-1).rolls[0].total,52);assert.deepEqual(expended(f),[{messageId:f.message.id,combatId:'c1'}]);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1)}));
for(const kind of ['strike','swipe','combination'])test(`${kind} carries only each attack's witnessed off-guard into deferred native weapon damage`,()=>setup({kind},async f=>{
 const affected=kind==='strike'?0:1;
 for(const strike of f.actor.system.actions)for(const variant of strike.variants){const native=variant.roll;variant.roll=opts=>native({...opts,callback:async(roll,outcome,raw)=>{
  if(f.calls.filter(c=>c.kind==='attack').length-1===affected)raw.flags.pf2e.context.options.push('target:condition:off-guard','attack-only:must-not-carry');
  return opts.callback(roll,outcome,raw);
 }})}
 await runWith(f,{afterAttack:async message=>{message.flags.pf2e.context.options=message.flags.pf2e.context.options.filter(o=>o!=='target:condition:off-guard')}})();
 const damage=f.calls.filter(c=>c.kind==='weapon-damage');assert.equal(damage.length,kind==='strike'?1:2);
 for(const [index,call]of damage.entries()){
  assert.equal(call.opts.options.has('target:condition:off-guard'),index===affected,'later checks and consumed temporary effects must not change the original attack fact');
  assert.equal(call.opts.options.has('attack-only:must-not-carry'),false);
  assert.equal(call.opts.target.document.uuid,f.targetDocs[kind==='swipe'?index:0].uuid);
 }
}));
for(const target of [null,{token:'Scene.s.Token.someone-else'}])test(`off-guard from a missing or different attack target is not copied (${target?.token??'missing'})`,()=>setup({},async f=>{
 const variant=f.actor.system.actions[0].variants[0],native=variant.roll;variant.roll=opts=>native({...opts,callback:async(roll,outcome,raw)=>{raw.flags.pf2e.context.target=target;raw.flags.pf2e.context.options.push('target:condition:off-guard');return opts.callback(roll,outcome,raw)}});
 await f.use();assert.equal(f.calls.find(c=>c.kind==='weapon-damage').opts.options.has('target:condition:off-guard'),false);
}));

function tumbleBehind(f,{genuineOffGuard=false}={}){
 const effect={id:'tumble',type:'effect',sourceId:'Compendium.patreon-v3.effects.Item.Vh5E1Qgp34sTKfVs',actor:f.actor,system:{rules:[{key:'EphemeralEffect',selectors:['attack-roll','damage'],predicate:['self:mark:enemy-tumble-behind'],uuid:'Compendium.pf2e.conditionitems.Item.AJh5ex99aV6VTggg'},{key:'TokenMark',slug:'enemy-tumble-behind',uuid:f.targetDocs[0].uuid}],start:{value:100,initiative:15}}};
 f.actor.items.push(effect);
 const condition={id:'real-offguard',type:'condition',slug:'off-guard'};
 f.targetDocs[0].actor.items=genuineOffGuard?[condition]:[];
 f.actor.deleteEmbeddedDocuments=async(type,ids)=>{assert.equal(type,'Item');f.calls.push({kind:'consume-tumble',ids});for(const id of ids){const index=f.actor.items.findIndex(i=>i.id===id);if(index>=0)f.actor.items.splice(index,1)}};
 for(const strike of f.actor.system.actions)for(const variant of strike.variants){const native=variant.roll;variant.roll=opts=>{
  const active=f.actor.items.includes(effect),offGuard=genuineOffGuard||active&&opts.target.document.uuid===effect.system.rules[1].uuid;
  f.calls.push({kind:'tumble-at-attack',active,offGuard});
  return native({...opts,callback:async(result,outcome,raw)=>{if(active)raw.flags.pf2e.context.options.push('self:effect:off-guard-tumble-behind');if(offGuard)raw.flags.pf2e.context.options.push('target:condition:off-guard');return opts.callback(result,outcome,raw)}});
 }}
 return {effect,condition};
}
for(const kind of ['combination','swipe','dual'])for(const first of ['success','criticalSuccess','failure'])test(`${kind} consumes Tumble Behind before its next attack while preserving the first delayed damage (${first})`,()=>setup({kind:kind==='dual'?'strike':kind,outcomes:[first,'success']},async f=>{
 const {effect}=tumbleBehind(f);
 await (kind==='dual'?dualUse(f):f.use)();
 assert.deepEqual(f.calls.filter(c=>c.kind==='tumble-at-attack').map(c=>c.active),[true,false]);
 const damage=f.calls.filter(c=>c.kind==='weapon-damage');
 assert.deepEqual(damage.map(c=>c.opts.options.has('target:condition:off-guard')),first==='failure'?[false]:[true,false]);
 assert.equal(f.actor.items.includes(effect),false);
 assert.equal(f.calls.filter(c=>c.kind==='consume-tumble').length,1);
 assert.equal(f.messages.filter(m=>m.flags[NS]?.spellCombinationDamage||m.flags[NS]?.dualStrike).length,kind==='swipe'&&first!=='failure'?2:1);
 assert(f.messages.filter(m=>m.flags.pf2e?.context?.type==='damage-roll').every(m=>!m.flags.pf2e.context.options.includes('self:effect:off-guard-tumble-behind')),'delayed cards cannot delete a newly gained use through the Patreon marker');
}));
test('the next Combination attack waits for effect consumption to complete',()=>setup({kind:'combination'},async f=>{
 tumbleBehind(f);let enter,release;const entered=new Promise(resolve=>{enter=resolve}),pending=new Promise(resolve=>{release=resolve});
 const nativeDelete=f.actor.deleteEmbeddedDocuments;f.actor.deleteEmbeddedDocuments=async(...args)=>{enter();await pending;return nativeDelete(...args)};
 const use=f.use();await entered;
 assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);
 assert.equal(f.calls.filter(c=>c.kind==='weapon-damage').length,0);
 release();await use;assert.deepEqual(f.calls.filter(c=>c.kind==='tumble-at-attack').map(c=>c.active),[true,false]);
}));
for(const kind of ['combination','dual'])test(`${kind} stops before its second Strike when effect settlement fails and cannot replay the first Strike`,()=>setup({kind:kind==='dual'?'strike':kind},async f=>{
 tumbleBehind(f);f.actor.deleteEmbeddedDocuments=async()=>{throw Error('database unavailable')};const use=kind==='dual'?dualUse(f):f.use;
 await assert.rejects(use,/database unavailable/);
 if(kind==='dual')await use();else await assert.rejects(use,/未完成|重试|确认/);
 assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);
 assert.equal(f.calls.filter(c=>c.kind==='weapon-damage').length,0);
}));
test('consuming Tumble Behind does not remove genuine target off-guard or limit Combination precision to one hit',()=>setup({kind:'combination'},async f=>{
 const {condition}=tumbleBehind(f,{genuineOffGuard:true});
 for(const strike of f.actor.system.actions)strike.damage=async opts=>{
  f.calls.push({kind:'weapon-damage',opts});
  // A native result with precision on each independently off-guard hit. The
  // activity must preserve both; only Double Slice has a once-only restriction.
  const result=roll(13);result.instances=[{total:13,componentTotal:type=>type==='precision'?3:0,head:{options:{}}}];return result;
 };
 await f.use();
 assert.deepEqual(f.calls.filter(c=>c.kind==='tumble-at-attack').map(c=>c.active),[true,false]);
 assert.deepEqual(f.calls.filter(c=>c.kind==='weapon-damage').map(c=>c.opts.options.has('target:condition:off-guard')),[true,true]);
 assert.deepEqual(f.targetDocs[0].actor.items,[condition]);
 assert.equal(f.messages.at(-1).rolls[0].total,26);
}));
test('Spellstrike with a missed Strike keeps its single native save damage without Toolbelt',()=>setup({spellSave:true,outcomes:['failure']},async f=>{f.game.modules.delete('pf2e-toolbelt');await f.use();assert.equal(f.messages.at(-1).flags.pf2e.context.sourceType,'save');assert.equal(f.messages.at(-1).flags.pf2e.origin.uuid,f.spell.uuid);assert.equal(f.calls.filter(c=>c.kind==='save').length,1);assert.equal(f.messages.at(-1).rolls[0].total,16);assert.equal(f.calls.filter(c=>c.kind==='weapon-damage').length,0)}));
test('Spellstrike critical failure spends the spell but disrupts saves and spell damage',()=>setup({spellSave:true,outcomes:['criticalFailure']},async f=>{await f.use();assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.equal(f.calls.filter(c=>c.kind==='save'||c.kind==='spell-damage').length,0);assert.deepEqual(expended(f),[{messageId:f.message.id,combatId:'c1'}])}));
test('a successful basic save halves only the spell component before merging weapon damage',()=>setup({spellSave:true,save:'success'},async f=>{await f.use();assert.equal(f.messages.at(-1).rolls[0].total,18)}));
test('save failure on a critical Strike does not double the save spell',()=>setup({spellSave:true,outcomes:['criticalSuccess']},async f=>{await f.use();assert.equal(f.messages.at(-1).rolls[0].total,36)}));
test('Spell Swipe rolls the same weapon against adjacent targets at the same MAP and pays once',()=>setup({kind:'swipe',map:1,multi:true},async f=>{await f.use();assert.deepEqual(f.calls.filter(c=>c.kind==='attack').map(c=>[c.index,c.tier]),[[0,1],[0,1]]);assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.equal(f.calls.filter(c=>c.kind==='spell-damage').length,2);assert.equal(f.merges.length,2)}));
for(const first of ['failure','criticalFailure','success','criticalSuccess'])test(`Spell Swipe derives Backswing only from its own preceding miss (${first})`,()=>setup({kind:'swipe',outcomes:[first,'success']},async f=>{
 f.weapons[0].system.traits.value=['sweep','backswing'];await f.use();
 const attacks=f.calls.filter(c=>c.kind==='attack');
 assert(attacks.every(c=>c.opts.options.has('sweep-bonus')),'Spell Swipe explicitly grants Sweep on both Strikes');
 assert.equal(attacks[0].opts.options.has('backswing-bonus'),false);
 assert.equal(attacks[1].opts.options.has('backswing-bonus'),['failure','criticalFailure'].includes(first));
}));
for(const first of ['success','failure'])test(`deferred Spell Swipe damage grants Forceful only to its second Strike (${first})`,()=>setup({kind:'swipe',map:2,outcomes:[first,'criticalSuccess']},async f=>{
 f.weapons[0].system.traits.value=['forceful'];
 const nativeClone=f.actor.clone;
 f.actor.clone=changes=>{
  const rules=changes.items.at(-1).system.rules;
  if(!rules.some(r=>r.key==='FlatModifier'))return nativeClone(changes);
  f.calls.push({kind:'sequence-damage-clone',rules});
  return {system:{actions:f.actor.system.actions.map(s=>({...s,critical:async opts=>{f.calls.push({kind:'sequence-critical',opts});return roll(22)}}))}};
 };
 await f.use();
 assert.equal(f.calls.filter(c=>c.kind==='sequence-damage-clone').length,1,'only a completed prior attack proves the bonus, independently of MAP');
 const damage=f.calls.filter(c=>c.kind==='sequence-critical');assert.equal(damage.length,1);
 assert.equal(damage[0].opts.target.document.uuid,f.targetDocs[1].uuid);
 assert.equal(f.calls.filter(c=>c.kind==='weapon-damage').length,first==='success'?1:0);
 assert.deepEqual(f.actor._source.items,[]);
}));
test('Overwhelming Combination does not transfer same-weapon history from sword to fist',()=>setup({kind:'combination',outcomes:['failure','success']},async f=>{
 for(const w of f.weapons)w.system.traits.value.push('forceful','backswing','sweep');
 await f.use();const attacks=f.calls.filter(c=>c.kind==='attack');
 assert(attacks.every(c=>!c.opts.options.has('backswing-bonus')&&!c.opts.options.has('sweep-bonus')));
 assert.equal(f.calls.filter(c=>c.kind==='infusion-clone').length,0);
}));
test('an ambiguous Spell Swipe waits for GM adjudication before spending its spell',()=>setup({kind:'swipe'},async f=>{
 f.spell.system.target.value='one creature per qualifying mark';
 let reviews=0;
 const use=runWith(f,{chooseSetup:form=>({...selectSetup(form),recipient:'both'}),choose:async({user,choices})=>{
  reviews++;assert.equal(user,f.game.user);assert.match(choices[0].label,/两名命中者/);return 'cancel';
 }});
 const result=await use();assert.equal(reviews,1);assert.equal(result.status,'cancelled');
 assert.equal(f.calls.filter(c=>['payment','attack'].includes(c.kind)).length,0);assert.deepEqual(expended(f),[]);
}));
test('single-target Spell Swipe affects only the selected target with the spell',()=>setup({kind:'swipe'},async f=>{await f.use();assert.equal(f.calls.filter(c=>c.kind==='spell-damage').length,1);assert.equal(f.calls.filter(c=>c.kind==='weapon-damage').length,2);assert.equal(f.merges.length,1)}));
test('discharged Spellstrike rejects use before payment or attack',()=>setup({charged:false},async f=>{await assert.rejects(f.use,/充能/);assert.equal(f.calls.length,0);assert.deepEqual(expended(f),earlier)}));
function rechargeAction(f){
 const item={id:'recharge',uuid:'Actor.pc.Item.recharge',type:'action',actor:f.actor,system:{},flags:{[NS]:{spellstrikeRecharge:true}}};f.actor.items.push(item);
 const message=new f.Message({id:'recharge-use',author:f.game.users.get('player'),speaker:{actor:'pc'},flags:{pf2e:{origin:{uuid:item.uuid,type:'action',actor:f.actor.uuid}},[NS]:{}}});f.game.messages.set(message.id,message);
 return f.provider.executeUsage({actor:f.actor,item,message,user:f.game.users.get('player'),action:f.provider.resolveAction(item)});
}
test('Spellstrike in an encounter leaves one native encounter-length Expended effect',()=>setup({},async f=>{
 f.feat.img='icons/spellstrike.webp';await f.use();
 const effects=f.actor.items.filter(i=>i.flags?.[NS]?.nativeEffectKey==='spellstrike-expended');assert.equal(effects.length,1);
 const [effect]=effects;assert.equal(effect.type,'effect');assert.equal(effect.name,'法术打击已用 Spellstrike Expended');assert.equal(effect.img,'icons/spellstrike.webp');
 assert.deepEqual(effect.system.duration,{value:-1,unit:'encounter',expiry:null,sustained:false});assert.equal(effect.system.slug,'tpa-spellstrike-expended');assert.deepEqual(effect.system.rules,[]);
}));
test('Recharge Spellstrike removes the Expended effect so the next Strike can spend again',()=>setup({charged:false},async f=>{
 assert.equal(await rechargeAction(f),'法术打击已充能。');assert.deepEqual(expended(f),[]);
 await f.use();assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);assert.deepEqual(expended(f),[{messageId:f.message.id,combatId:'c1'}]);
}));
test('a 0.11.x spent flag still blocks in its encounter until a recharge removes it',()=>setup({},async f=>{
 f.actor.flags[NS].spellstrike={charged:false,messageId:'earlier',combatId:'c1'};
 await assert.rejects(f.use,/充能/);assert.equal(f.calls.length,0);
 assert.equal(await rechargeAction(f),'法术打击已充能。');assert.equal(f.actor.flags[NS].spellstrike,undefined);
 await f.use();assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);assert.deepEqual(expended(f),[{messageId:f.message.id,combatId:'c1'}]);
}));
test('unavailable spell resources cause no attack or discharge',()=>setup({consumeFails:true},async f=>{await assert.rejects(f.use,/资源/);assert.equal(f.calls.filter(c=>c.kind==='attack').length,0);assert.deepEqual(expended(f),[])}));
test('replaying the original activity cannot spend or attack twice',()=>setup({},async f=>{await f.use();await f.use();assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1)}));
test('a partial native attack failure cannot replay an already paid activity',()=>setup({},async f=>{f.actor.system.actions[0].variants[0].roll=async()=>{f.calls.push({kind:'attack'});throw Error('native failure')};await assert.rejects(f.use,/native failure/);await assert.rejects(f.use,/未完成|重试|确认/);assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1)}));
test('Spell Swipe leaves adjacency to the table and keeps both original targets with one payment',()=>setup({kind:'swipe'},async f=>{f.targetDocs[0].object.distanceTo=()=>{throw Error('adjacency probe must not run')};await f.use();assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.deepEqual(f.calls.filter(c=>c.kind==='attack').map(c=>c.opts.target.document.uuid),f.targetDocs.map(t=>t.uuid))}));
test('Spell Swipe cannot substitute a token from another scene',()=>setup({kind:'swipe'},async f=>{f.targetDocs[1].parent={id:'other'};await assert.rejects(f.use,/场景|目标/);assert.equal(f.calls.filter(c=>c.kind==='payment'||c.kind==='attack').length,0)}));
test('missing Toolbelt keeps each target’s evaluated damage together and privately hands off manual IWR',()=>setup({kind:'swipe'},async f=>{
 f.game.modules.delete('pf2e-toolbelt');const use=await f.use();await f.use();
 const cards=f.messages.filter(m=>m.flags[NS]?.spellCombinationDamage);
 assert.match(use,/手工合算/);assert.equal(cards.length,2);
 assert.deepEqual(cards[0].whisper,['gm']);assert.equal(cards[0].rolls,undefined);
 assert.deepEqual(cards[0].flags[NS].spellCombinationDamage.manualParts.map(p=>p.roll.total),[10,16]);
 assert.equal(cards[1].rolls[0].total,10);assert.equal(cards[1].flags.pf2e.origin.uuid,f.weapons[0].uuid);
 assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.equal(f.calls.filter(c=>c.kind==='attack').length,2);
}));
test('normal player variant selection is carried into payment and damage',()=>setup({overlays:true},async f=>{await f.use();assert.deepEqual(f.calls.find(c=>c.kind==='payment').ctx.item.appliedOverlays,new Map([['override','variant1']]));assert.deepEqual(f.calls.find(c=>c.kind==='spell-damage').overlays,['variant1'])}));
test('same-name action variants remain distinguishable and retain the selected heightened slot',()=>setup({},async f=>{
 f.spell.name='Blazing Bolt';f.spell.rank=3;f.spell.isCantrip=false;
 f.spell.system.time.value='1 to 3';
 f.spell.overlays=new Map([['two-actions',{overlayType:'override',sort:2,time:'2 or 3'}],['one-action',{overlayType:'override',sort:1,time:'1'}]]);
 const load=f.spell.loadVariant;f.spell.loadVariant=function(options={}){const variant=load.call(this,options),overlay=this.overlays.get(options.overlayIds?.[0]);return {...variant,system:{...variant.system,time:{value:overlay?.time??this.system.time.value}}}};
 f.entry.getSheetData=async()=>({groups:[{id:7,active:[null,{spell:f.spell,castRank:7,expended:false}]}]});
 let shown;
 await runWith(f,{chooseSetup:async form=>{shown=form.spells;assert.notEqual(shown[0].label,shown[1].label);assert.deepEqual(shown.map(c=>c.value.split(':').at(-1)),['one-action','two-actions']);assert.match(shown[0].label,/1 动作/);assert.match(shown[1].label,/2 或 3 动作/);return {...selectSetup(form),spell:shown[1].value}}})();
 assert(shown);const payment=f.calls.find(c=>c.kind==='payment').ctx;
 assert.equal(payment.rank,7);assert.equal(payment.slotId,1);assert.equal(payment.item.rank,7);
 assert.deepEqual([...payment.item.appliedOverlays.values()],['two-actions']);
 assert.deepEqual(f.calls.find(c=>c.kind==='spell-damage').overlays,['two-actions']);
 assert.equal(f.messages.find(m=>m.flags[NS]?.spellCombination)?.flags.pf2e.origin.castRank,7);
}));
for(const kind of ['strike','combination','swipe'])test(`${kind} settles native attacks without measuring range or collision`,()=>setup({kind},async f=>{const forbidden=()=>{throw Error('spatial probe must not run')};f.actor.getReach=forbidden;f.origin.object.distanceTo=forbidden;f.origin.object.checkCollision=forbidden;await f.use();assert.equal(f.calls.filter(c=>c.kind==='attack').length,kind==='strike'?1:2);assert.equal(f.message.flags[NS].spellCombinationUse.state,'done')}));
test('native generated attack cards suppress duplicate Workbench auto damage',()=>setup({},async f=>{await f.use();const attacks=f.messages.filter(m=>m.flags[NS]?.spellCombinationAttack);assert.equal(attacks.length,1);assert.equal(attacks[0].flags['xdy-pf2e-workbench'].noAutoDamageRoll,true)}));
test('unprepared and expended spells are never choices even if in the spellbook',()=>setup({},async f=>{f.entry.getSheetData=async()=>({groups:[{id:8,active:[{spell:f.spell,castRank:8,expended:true}]}]});await assert.rejects(f.use,/法术/);assert.equal(f.calls.length,0)}));
test('Spell Swipe enables the native sweep-bonus predicate against both targets',()=>setup({kind:'swipe'},async f=>{f.weapons[0].system.traits.value=['sweep'];await f.use();assert(f.calls.filter(c=>c.kind==='attack').every(c=>c.opts.options.has('sweep-bonus')))}));
test('Overwhelming Combination allows fist first and waits for first-hit providers before the next strike',async()=>{
 const prior=globalThis.CONFIG;try{const f=fixture({kind:'combination'});globalThis.CONFIG={ChatMessage:{documentClass:f.Message}};let after=0;
 const provider=api.createSpellCombination({game:f.game,nativeCasts:f.casts,nativeOperations:f.nativeOperations,fromUuid:async id=>f.targetDocs.find(t=>t.uuid===id),chooseSetup:form=>({...selectSetup(form),order:'fist'}),afterAttack:async()=>{after++;f.calls.push({kind:'after-attack'})}});
 await provider.executeUsage({actor:f.actor,item:f.feat,message:f.message,user:f.game.users.get('player'),action:provider.resolveAction(f.feat)});
 assert.deepEqual(f.calls.filter(c=>['attack','after-attack'].includes(c.kind)).map(c=>c.kind),['attack','after-attack','attack','after-attack']);assert.deepEqual(f.calls.filter(c=>c.kind==='attack').map(c=>c.index),[1,0]);assert.equal(after,2);
 }finally{globalThis.CONFIG=prior}
});
test('Disintegrate critical lowers the save through a transient native RuleElement, not unsupported check options',()=>setup({spellSave:true,outcomes:['criticalSuccess']},async f=>{
 f.spell.sourceId=S.disintegrate??'Compendium.pf2e.spells-srd.Item.r7ihOgKv19eJQnik';let cloned;
 const target=f.targetDocs[0].actor;target._source={items:[]};target.clone=(changes)=>{cloned=changes;return target};await f.use();
 const saveCard=f.messages.find(m=>m.flags[NS]?.spellCombinationSave),spellCard=f.messages.find(m=>m.flags[NS]?.spellCombination);
 assert.deepEqual(f.messages.at(-1).flags[NS].spellCombinationDamage.saves,[{messageId:saveCard.id,spellMessageId:spellCard.id,targetUuid:f.targetDocs[0].uuid,outcome:'failure'}]);
 assert(cloned.items.some(i=>i.system.rules.some(r=>r.key==='AdjustDegreeOfSuccess'&&r.adjustment.all==='one-degree-worse')));assert.equal(f.calls.find(c=>c.kind==='save').opts.dosAdjustments,undefined);
}));
test('Spellstrike gives the selected native Strike arcane and magical traits in an ephemeral actor only',()=>setup({},async f=>{await f.use();const data=f.calls.find(c=>c.kind==='infusion-clone')?.changes;assert(data);const rules=data.items.at(-1).system.rules;assert(rules.some(r=>r.key==='AdjustStrike'&&r.property==='traits'&&r.value==='arcane'));assert(rules.some(r=>r.property==='weapon-traits'&&r.value==='magical'));assert(rules.every(r=>r.definition.includes('item:id:weapon')));assert.equal(f.actor._source.items.length,0)}));
test('Ignition and Needle Darts critical persistent components use actual heightened rank and selected variant',()=>{
 assert.equal(api.criticalSpellPersistentFormula({sourceId:'Compendium.pf2e.spells-srd.Item.6DfLZBl8wKIV03Iq',rank:8,system:{range:{value:'touch'}}}),'8d6[persistent,fire]');
 assert.equal(api.criticalSpellPersistentFormula({sourceId:'Compendium.pf2e.spells-srd.Item.6DfLZBl8wKIV03Iq',rank:8,system:{range:{value:'30 feet'}}}),'8d4[persistent,fire]');
 assert.equal(api.criticalSpellPersistentFormula({sourceId:'Compendium.pf2e.spells-srd.Item.iYRDFxeVpJ5KIjmr',rank:8}),'8[persistent,bleed]');
 assert.equal(api.criticalSpellPersistentFormula({name:'Ignition',rank:8}),null);
});
for(const material of ['silver','cold-iron','adamantine'])test(`heightened Needle Darts retains ${material} on piercing and adds one independent bleed on a critical Strike`,()=>setup({outcomes:['criticalSuccess']},async f=>{
 f.spell.sourceId=api.SPELL_COMBINATION_SOURCES.needleDarts;
 f.spell.overlays=new Map([[material,{overlayType:'override'}]]);
 f.spell.getDamage=async function(){
  const materials=[...this.appliedOverlays.values()];
  const physical=roll(6);physical.alter=()=>{const critical=roll(12);critical.instances=[{type:'piercing',materials}];return critical};
  return {template:{damage:{roll:physical}},context:{options:[]}};
 };
 const native=f.nativeOperations.run;
 const formulas=[];
 f.nativeOperations.run=async(ctx,request,...rest)=>{
  if(request.type!=='formula-damage')return native(ctx,request,...rest);
  formulas.push(request.formula);
  const bleed=roll(0);bleed.instances=[{type:'bleed',persistent:true,formula:request.formula}];
  return {status:'rolled',roll:bleed};
 };
 await f.use();await f.use();
 assert.deepEqual(formulas,['8[persistent,bleed]']);
 assert.deepEqual(f.merges[0].b.rolls[0].instances,[{type:'piercing',materials:[material]}]);
 assert.equal(f.merges[1].b.rolls[0].instances[0].type,'bleed');
 assert.equal(f.merges[1].b.rolls[0].instances[0].persistent,true);
 assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);
}));
test('multi-target Spell Swipe save spell extends only to enemies hit, per its specific legacy wording',()=>setup({kind:'swipe',multi:true,spellSave:true,outcomes:['failure','success']},async f=>{await f.use();assert.equal(f.calls.filter(c=>c.kind==='save').length,1);assert.equal(f.calls.find(c=>c.kind==='save').target.uuid,f.targetDocs[1].uuid)}));
test('single-target Spell Swipe save keeps normal Spellstrike miss semantics for the chosen target',()=>setup({kind:'swipe',spellSave:true,outcomes:['failure','success']},async f=>{await f.use();assert.equal(f.calls.filter(c=>c.kind==='save').length,1);assert.equal(f.calls.find(c=>c.kind==='save').target.uuid,f.targetDocs[0].uuid)}));
test('critical failure keeps one paid native spell card without rolling its save or damage',()=>setup({spellSave:true,outcomes:['criticalFailure']},async f=>{await f.use();assert.equal(f.calls.filter(c=>c.kind==='finish-payment').length,0);assert.equal(f.calls.filter(c=>c.kind==='spell-card').length,1);assert.equal(f.calls.filter(c=>c.kind==='save'||c.kind==='spell-damage').length,0)}));
test('merged damage preserves native spell and weapon roll options needed by IWR',()=>setup({},async f=>{
 f.spell.getDamage=async()=>({template:{damage:{roll:roll(16)}},context:{options:new Set(['item:trait:arcane','item:type:spell','self:trait:elf']),domains:['damage','spell-damage']}});
 f.weapons[0].getRollOptions=()=>['item:type:weapon','item:trait:magical'];await f.use();const options=f.messages.at(-1).flags.pf2e.context.options;
 for(const key of ['item:trait:arcane','item:type:spell','self:trait:elf','item:type:weapon','item:trait:magical'])assert(options.includes(key),key);
}));

test('spell combination keeps unique weapon fire bypass in the final combined card',()=>setup({},async f=>{
 globalThis.CONFIG.PF2E={damageTypes:{fire:'Fire',slashing:'Slashing'}};
 const strike=f.actor.system.actions[0],original=strike.damage;strike.damage=async opts=>{const r=await original(opts);r.instances=[{type:'fire',total:10,persistent:false}];r.options.bypass={resistance:{ignore:[{type:'fire',max:Infinity}]}};return r};
 const nativeSpell=f.spell.getDamage;f.spell.getDamage=async opts=>{const data=await nativeSpell.call(f.spell,opts);data.template.damage.roll.instances=[{type:'slashing',total:16,persistent:false}];return data};
 await f.use();const message=f.messages.find(m=>m.flags?.[NS]?.spellCombinationDamage);assert.deepEqual(message.rolls[0].options.bypass?.resistance.ignore,[{type:'fire',max:Infinity}]);
}));
test('merged critical Strike damage retains native degreeOfSuccess and outcome predicate for critical-hit immunity',()=>setup({outcomes:['criticalSuccess']},async f=>{await f.use();assert.equal(f.messages.at(-1).rolls[0].options.degreeOfSuccess,3);assert(f.messages.at(-1).flags.pf2e.context.options.includes('check:outcome:critical-success'))}));
test('multi-target basic-save Spell Swipe reuses one native spell damage roll for both targets',()=>setup({kind:'swipe',multi:true,spellSave:true},async f=>{await f.use();assert.equal(f.calls.filter(c=>c.kind==='save').length,2);assert.equal(f.calls.filter(c=>c.kind==='spell-damage').length,1);assert.equal(f.messages.filter(m=>m.flags[NS]?.spellCombinationDamage).length,2)}));
test('position changes after the first Spell Swipe Strike do not interrupt its paid settlement',()=>setup({kind:'swipe',multi:true},async f=>{const original=f.actor.system.actions[0].variants[0].roll;f.actor.system.actions[0].variants[0].roll=async opts=>{const r=await original(opts);f.origin.object.distanceTo=()=>20;return r};await f.use();await f.use();assert.equal(f.calls.filter(c=>c.kind==='attack').length,2);assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.equal(f.message.flags[NS].spellCombinationUse.state,'done');assert.deepEqual(f.messages.filter(m=>m.flags[NS]?.spellCombinationDamage).map(m=>m.flags['pf2e-toolbelt'].targetHelper.targets),f.targetDocs.map(t=>[t.uuid]))}));
test('native PF2e unarmed category identifies Fist without a nonexistent isUnarmed getter',()=>setup({kind:'combination'},async f=>{for(const w of f.weapons){w.category=w.isUnarmed?'unarmed':'martial';delete w.isUnarmed}await f.use();assert.deepEqual(f.calls.filter(c=>c.kind==='attack').map(c=>c.index),[0,1])}));
test('native merge boundaries prevent deterministic simplification without replacing precision or splash flavor',()=>{assert.equal(typeof api.preserveDamagePartForMerge,'function');const roll={instances:[{head:{options:{}}},{head:{options:{flavor:'precision'}}}]};assert.equal(api.preserveDamagePartForMerge(roll),roll);assert.equal(roll.instances[0].head.options.flavor,'damage');assert.equal(roll.instances[1].head.options.flavor,'precision')});
test('Spell Swipe treats native one-or-two creature target ranges as multi-target',()=>setup({kind:'swipe',spellSave:true},async f=>{f.spell.system.target.value='1 or 2 creatures';await f.use();assert.equal(f.calls.filter(c=>c.kind==='save').length,2)}));

// Only the newly opted-in activity changes its legacy display-card behavior.
test('Combination declares exact-source actual-Use policy without changing other activities',()=>setup({kind:'combination'},async f=>{
 assert.equal(typeof f.provider.requiresActualUse,'function');
 assert.equal(f.provider.requiresActualUse(f.feat,'spell-combination:combination'),true);
 assert.equal(f.provider.requiresActualUse({...f.feat,sourceId:S.strike},'spell-combination:strike'),false);
 assert.equal(f.provider.requiresActualUse({...f.feat,sourceId:'Compendium.other.Item.fake'},'spell-combination:combination'),false);
 assert.equal(f.provider.requiresActualUse(f.feat,'other:combination'),false);
}));
for(const actualUse of [false,undefined,'true'])test(`Combination rejects display-only direct execution (${actualUse}) before choices or mutations`,()=>setup({kind:'combination'},async f=>{
 f.message.flags[NS].usageInput.actualUse=actualUse;
 let choices=0;const use=runWith(f,{chooseSetup:async form=>{choices++;return selectSetup(form)}});
 await assert.rejects(use,/实际使用|actual use/i);
 assert.equal(choices,0);assert.equal(f.calls.length,0);assert.equal(f.messages.length,0);assert.equal(f.message.flags[NS].spellCombinationUse,undefined);
}));
test('Combination accepts Toolbelt native original use-action marker without the local flag',()=>setup({kind:'combination'},async f=>{
 delete f.message.flags[NS].usageInput.actualUse;f.message.flags.pf2e.origin.rollOptions=['origin:action:slug:use-action'];
 await f.use();assert.equal(f.calls.filter(c=>c.kind==='attack').length,2);assert.equal(f.message.flags[NS].spellCombinationUse.state,'done');
}));
for(const kind of ['strike','swipe'])test(`${kind} preserves existing original-card behavior without actualUse`,()=>setup({kind},async f=>{
 delete f.message.flags[NS].usageInput.actualUse;await f.use();assert.ok(f.calls.some(c=>c.kind==='attack'));assert.equal(f.message.flags[NS].spellCombinationUse.state,'done');
}));

const volatileSource='Compendium.pf2e.classfeatures.Item.aRDNtB0mh6MMRSKf';
const boomingSource='Compendium.pf2e.spells-srd.Item.DNvfKfDSs9DstDfT';
function firearm(f,{study=true,concussive=true}={}){
 f.game.modules.set('pf2e-ranged-combat',{active:true});
 if(study)f.actor.items.push({id:'study',actor:f.actor,type:'feat',sourceId:volatileSource,system:{}});
 const weapon=f.weapons[0];weapon.isMelee=false;weapon.isRanged=true;weapon.system.group='firearm';weapon.system.traits.value=concussive?['concussive']:[];
 return weapon;
}
for(const slug of ['double-barreled-pistol','mace-multipistol'])test(`Volatile Spark uses the held ${slug} native ranged Strike and pays once`,()=>setup({},async f=>{
 firearm(f).slug=slug;let confirmed=0;
 const use=runWith(f,{volatileSparkEnabled:true,chooseSetup:async form=>{assert.match(form.weapons[0].label,/第一射程增量/);confirmed++;return selectSetup(form)}});
 await use();await use();assert.equal(confirmed,1);assert.equal(f.calls.filter(c=>c.kind==='attack')[0].index,0);assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.deepEqual(expended(f),[{messageId:f.message.id,combatId:'c1'}]);
 assert.equal(f.calls.find(c=>c.kind==='attack').opts.consumeAmmo,undefined,'Ranged Combat owns ammunition');
}));
for(const mode of ['no-study','gate-off','crossbow'])test(`ranged Spellstrike remains unavailable for ${mode}`,()=>setup({},async f=>{
 const gun=firearm(f,{study:mode!=='no-study'});if(mode==='crossbow')gun.system.group='bow';
 const seen=[];await runWith(f,{volatileSparkEnabled:mode!=='gate-off',chooseSetup:async form=>{seen.push(...form.weapons);return selectSetup(form)}})();
 assert.equal(f.calls.find(c=>c.kind==='attack').index,1);
}));
test('a Volatile Spark combination firearm retains its melee mode without a range prompt',()=>setup({},async f=>{
 firearm(f);const melee={...f.actor.system.actions[0],item:{...f.weapons[0],isMelee:true,isRanged:false,altUsageType:'melee'}};f.actor.system.actions[0].altUsages=[melee];
 await runWith(f,{volatileSparkEnabled:true,chooseSetup:async form=>{const melee=form.weapons.find(c=>c.value.endsWith(':melee'));assert.doesNotMatch(melee.label,/第一射程增量/);return {...selectSetup(form),weapon:melee.value}}})();
 assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);
}));

for(const mode of ['melee','ranged'])test(`Spellstrike labels the combination weapon ${mode} mode and dispatches that exact usage`,()=>setup({},async f=>{
 const base=f.actor.system.actions[0];firearm(f).name='同名组合武器 Combination Weapon';
 base.altUsages=[{...base,item:{...base.item,isMelee:true,isRanged:false,altUsageType:'melee'}}];
 const requests=[],native=f.nativeOperations.run;let rangePrompts=0;
 f.nativeOperations.run=async(context,request,...args)=>{requests.push(request);return native(context,request,...args);};
 await runWith(f,{volatileSparkEnabled:true,chooseSetup:async form=>{
  const ranged=form.weapons.find(choice=>choice.value==='weapon:'),melee=form.weapons.find(choice=>choice.value==='weapon:melee');
  assert.match(ranged.label,/^远程 · 同名组合武器 Combination Weapon.*第一射程增量/);
  assert.equal(melee.label,'近战 · 同名组合武器 Combination Weapon');
  const selected=mode==='melee'?melee:ranged;
  if(selected.label.includes('第一射程增量'))rangePrompts++;
  return {...selectSetup(form),weapon:selected.value};
 }})();
 const usages=requests.filter(request=>['attack','damage'].includes(request.type));
 assert.deepEqual(usages.map(({weaponId,altUsageType})=>({weaponId,altUsageType})),[{weaponId:'weapon',altUsageType:mode==='melee'?'melee':''},{weaponId:'weapon',altUsageType:mode==='melee'?'melee':''}]);
 assert.equal(rangePrompts,mode==='ranged'?1:0);
 assert.equal(f.calls.filter(call=>call.kind==='payment').length,1);
 assert.deepEqual(expended(f),[{messageId:f.message.id,combatId:'c1'}]);
}));
test('declining the first range increment leaves resources and charge intact',()=>setup({},async f=>{
 firearm(f);const result=await runWith(f,{volatileSparkEnabled:true,chooseSetup:async form=>{assert.match(form.weapons[0].label,/第一射程增量/);return null}})();
 assert.equal(result.status,'cancelled');assert.equal(f.calls.filter(c=>c.kind==='attack'||c.kind==='payment').length,0);assert.deepEqual(expended(f),[]);
}));
test('a native empty-firearm refusal does not pay for Spellstrike',()=>setup({},async f=>{
 firearm(f);const result=await runWith(f,{volatileSparkEnabled:true,nativeOperations:{run:async()=>({status:'cancelled'}),register(){}}})();
 assert.equal(result.status,'cancelled');assert.equal(f.calls.filter(c=>c.kind==='payment').length,0);assert.deepEqual(expended(f),[]);
}));
test('concussive Spellstrike keeps one native damage application with a targeted spell provenance',()=>setup({},async f=>{
 firearm(f);await runWith(f,{volatileSparkEnabled:true})();
 const damage=f.messages.filter(m=>m.flags[NS]?.spellCombinationDamage);assert.equal(damage.length,1);assert.equal(f.merges.length,1);
 assert.equal(damage[0].flags[NS].volatileSparkSpellDamage.spellUuid,f.spell.uuid);assert.equal(damage[0].flags[NS].volatileSparkSpellDamage.targetUuid,f.targetDocs[0].uuid);
 assert.equal(damage[0].rolls[0].total,26);
}));
for(const outcome of ['failure','criticalFailure','success'])test(`Booming Blast ${outcome} still rolls Will and charges exactly once`,()=>setup({outcomes:[outcome],save:'criticalFailure',charged:false},async f=>{
 firearm(f);const spellstrike={...f.feat,id:'spellstrike',uuid:'Actor.pc.Item.spellstrike'};f.actor.items.push(spellstrike);
 Object.assign(f.feat,{type:'spell',sourceId:boomingSource,spellcasting:f.entry,rank:3});f.feat.system={traits:{value:['focus','magus','mental','emotion']},time:{value:'1'}};
 const condition=nativeFrightened(f,{current:3});
 const use=runWith(f,{volatileSparkEnabled:true});await use();await use();
 assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);assert.equal(f.calls.filter(c=>c.kind==='save').length,1);assert.equal(f.calls.find(c=>c.kind==='save').opts.dc.value,35);
 assert.equal(condition.changes,0);assert.equal(condition.value,3);assert.equal(f.calls.filter(c=>c.kind==='bind-payment').length,1);assert.deepEqual(expended(f),[]);
}));
test('Booming Blast strikes the chosen token and only rolls Will for checked enemies',()=>setup({targets:3,outcomes:['failure']},async f=>{
 firearm(f);f.actor.items.push({...f.feat,id:'spellstrike',uuid:'Actor.pc.Item.spellstrike'});
 Object.assign(f.feat,{type:'spell',sourceId:boomingSource,spellcasting:f.entry,rank:3,system:{traits:{value:['focus','magus']},time:{value:'1'}}});
 for(const target of f.targetDocs){target.actor.getCondition=()=>null;target.actor.increaseCondition=async()=>{};}
 let dialogs=0;await runWith(f,{volatileSparkEnabled:true,chooseSetup:form=>{
  dialogs++;return {...selectSetup(form,2),recipient:form.targets[1].value,saves:[form.targets[0].value,form.targets[2].value]};
 }})();
 const strike=f.calls.find(c=>c.kind==='attack');assert.equal(dialogs,1);assert.equal(strike.opts.target.document,f.targetDocs[1]);assert.equal(strike.tier,2);
 assert.deepEqual(f.calls.filter(c=>c.kind==='save').map(c=>c.target),[f.targetDocs[0],f.targetDocs[2]]);
 assert.equal(f.calls.filter(c=>c.kind==='bind-payment').length,1);
}));
test('Reloading Cascade owns one reload and never recharges Spellstrike',()=>setup({charged:false},async f=>{
 firearm(f);f.feat.sourceId='Compendium.pf2e.actionspf2e.Item.tmbf6xouEnRXCnKR';let reloads=0;
 const use=runWith(f,{volatileSparkEnabled:true,volatileSparkReload:{async run(ctx){reloads++;assert.equal(ctx.weaponId,'weapon');ctx.assertLive();return {status:'done'}},register(){}}});
 await use();await use();assert.equal(reloads,1);assert.deepEqual(expended(f),earlier);assert.equal(f.calls.filter(c=>c.kind==='payment'||c.kind==='bind-payment'||c.kind==='attack').length,0);
}));
test('Reloading Cascade display card cannot reload or create a stance',()=>setup({},async f=>{
 firearm(f);f.feat.sourceId='Compendium.pf2e.actionspf2e.Item.tmbf6xouEnRXCnKR';delete f.message.flags[NS].usageInput.actualUse;
 await assert.rejects(runWith(f,{volatileSparkEnabled:true,volatileSparkReload:{run(){throw Error('unexpected reload')},register(){}}})(),/实际使用/);
}));
test('maintenance grants the original Reloading Cascade once even when Recharge already exists',()=>setup({},async f=>{
 firearm(f);f.actor.items.push({type:'action',flags:{[NS]:{spellstrikeRecharge:true}}});const created=[];
 f.actor.createEmbeddedDocuments=async(_type,items)=>{created.push(...items);f.actor.items.push(...items.map(i=>({...i,actor:f.actor,sourceId:i._stats.compendiumSource})));};
 const source='Compendium.pf2e.actionspf2e.Item.tmbf6xouEnRXCnKR',provider=api.createSpellCombination({game:f.game,volatileSparkEnabled:true,nativeCasts:f.casts,nativeOperations:f.nativeOperations,fromUuid:async uuid=>uuid===source?{toObject:()=>({_id:'native',type:'action',name:'Reloading Cascade',system:{actions:{value:1}}})}:null});
 await provider.maintain(f.actor);await provider.maintain(f.actor);assert.equal(created.length,1);assert.equal(created[0]._stats.compendiumSource,source);assert.equal(created[0]._id,undefined);
}));
test('mixed weapon and spell fire is a single card with an explicit manual resistance notice',()=>setup({},async f=>{
 firearm(f);f.actor.system.actions[0].damage=async()=>{const r=roll(10);r.instances=[{type:'fire',total:10}];return r};
 f.spell.getDamage=async()=>{const r=roll(16);r.instances=[{type:'fire',total:16}];return {template:{damage:{roll:r}},context:{options:[]}}};
 await runWith(f,{volatileSparkEnabled:true})();const cards=f.messages.filter(m=>m.flags[NS]?.spellCombinationDamage);assert.equal(cards.length,1);
 assert.deepEqual(cards[0].flags[NS].volatileSparkSpellDamage.types,[]);assert.deepEqual(cards[0].flags[NS].volatileSparkSpellDamage.mixedTypes,['fire']);assert.match(cards[0].flavor,/武器 10，法术 16/);assert.match(cards[0].flavor,/GM.*调整栏/);
}));
for(const [save,value] of [['failure',1],['criticalFailure',2],['success',0],['criticalSuccess',0]])test(`Booming Blast ${save} applies frightened ${value} without replacing the native Strike`,()=>setup({outcomes:['failure'],save,charged:false},async f=>{
 firearm(f);f.actor.items.push({...f.feat,id:'spellstrike',uuid:'Actor.pc.Item.spellstrike'});
 Object.assign(f.feat,{type:'spell',sourceId:boomingSource,spellcasting:f.entry,rank:3});f.feat.system={traits:{value:['focus','magus','mental','emotion']},time:{value:'1'}};
 const condition=nativeFrightened(f);
 await runWith(f,{volatileSparkEnabled:true})();assert.equal(condition.value,value);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);
 const opts=f.calls.find(c=>c.kind==='attack').opts.options;assert(opts.has('action:booming-blast'));assert(!opts.has('action:spellstrike'));
 assert(!opts.has('item:trait:magical'),'Booming Blast does not infuse its firearm Strike');
}));
test('cancelled Booming Blast native Strike does not spend focus or recharge',()=>setup({charged:false},async f=>{
 firearm(f);f.actor.items.push({...f.feat,id:'spellstrike',uuid:'Actor.pc.Item.spellstrike'});
 Object.assign(f.feat,{type:'spell',sourceId:boomingSource,spellcasting:f.entry});f.feat.system={traits:{value:['focus','magus']},time:{value:'1'}};
 const result=await runWith(f,{volatileSparkEnabled:true,nativeOperations:{run:async()=>({status:'cancelled'}),register(){}}})();
 assert.equal(result.status,'cancelled');assert.equal(f.calls.filter(c=>c.kind==='bind-payment'||c.kind==='save').length,0);assert.deepEqual(expended(f),earlier);
}));
test('ranged Spellstrike requires its current ammunition provider before committing resources',()=>setup({},async f=>{
 firearm(f);f.game.modules.delete('pf2e-ranged-combat');await assert.rejects(runWith(f,{volatileSparkEnabled:true})(),/Ranged Combat/);assert.equal(f.calls.filter(c=>c.kind==='payment'||c.kind==='attack').length,0);
}));
function paidBooming(f){
 firearm(f);f.actor.items.push({...f.feat,id:'spellstrike',uuid:'Actor.pc.Item.spellstrike'});
 Object.assign(f.feat,{type:'spell',sourceId:boomingSource,spellcasting:f.entry,rank:3});f.feat.system={traits:{value:['focus','magus']},time:{value:'1'},location:{value:'entry'},cast:{focusPoints:1}};
 const input={actorUuid:f.actor.uuid,itemUuid:f.feat.uuid,sourceId:boomingSource,entryUuid:f.entry.uuid,rank:3,slotId:null,focusPoints:1,overlayIds:[]};
 f.actor.flags[NS].nativeCasts=[{...input,id:'native-cast',userId:'player',state:'paid'}];f.actor.system.resources.focus.value=2;
 f.message.flags[NS].nativeCast={id:'native-cast',actorUuid:f.actor.uuid,itemUuid:f.feat.uuid,userId:'player'};f.message.flags[NS].nativeCastInput=input;
 f.message.flags.pf2e.context={type:'spell-cast'};delete f.message.flags[NS].usageInput.actualUse;
 Object.assign(f.targetDocs[0].actor,{getCondition:()=>null,increaseCondition:async()=>{}});
 return createNativeCastEvents({game:f.game,fromUuid:async uuid=>[f.actor,...f.actor.items].find(d=>d.uuid===uuid)});
}
test('the real native cast coordinator accepts a paid actualCast card without an action actualUse marker',()=>setup({outcomes:['failure'],charged:false},async f=>{
 const casts=paidBooming(f),use=runWith(f,{volatileSparkEnabled:true,nativeCasts:casts});await use();await use();
 assert.equal(f.actor.system.resources.focus.value,2);assert.equal(f.actor.flags[NS].nativeCasts[0].state,'used');assert.equal(f.actor.flags[NS].nativeCasts[0].messageId,f.message.id);
 assert.deepEqual(expended(f),[]);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);
}));
test('a paid native Cast keeps its focus payment and conflux recharge when its subsequent Strike is cancelled',()=>setup({charged:false},async f=>{
 const casts=paidBooming(f),result=await runWith(f,{volatileSparkEnabled:true,nativeCasts:casts,nativeOperations:{run:async()=>({status:'cancelled'}),register(){}}})();
 assert.equal(result.status,'cancelled');assert.match(result.result,/已用掉|已消耗/);assert.equal(f.actor.system.resources.focus.value,2);assert.equal(f.actor.flags[NS].nativeCasts[0].state,'used');assert.deepEqual(expended(f),[]);
}));
test('a paid native Cast cancelling at the firearm choice remains a single recorded conflux',()=>setup({charged:false},async f=>{
 const casts=paidBooming(f);f.actor.system.actions.push({...f.actor.system.actions[0],item:{...f.weapons[0],id:'otherGun'}});
 const use=runWith(f,{volatileSparkEnabled:true,nativeCasts:casts,chooseSetup:async()=>null});const result=await use();await assert.rejects(use(),/重试|未完成/);
 assert.equal(result.status,'cancelled');assert.equal(f.actor.system.resources.focus.value,2);assert.deepEqual(expended(f),[]);assert.equal(f.calls.filter(c=>c.kind==='attack').length,0);
}));
test('closing a later Booming Blast save keeps the shot, first frightened result, focus and recharge',()=>setup({targets:3,charged:false},async f=>{
 const casts=paidBooming(f);let frightened=0,requested=0;
 f.targetDocs[0].actor.increaseCondition=async()=>{frightened++};f.targetDocs[1].actor.type='character';
 const use=runWith(f,{volatileSparkEnabled:true,nativeCasts:casts,runTargetSave:async()=>{requested++;return {status:'cancelled'}}});
 const result=await use();assert.equal(result.status,'cancelled');assert.match(result.result,/已充能/);assert.match(result.result,/手动/);
 await assert.rejects(use(),/重试/);assert.equal(frightened,1);assert.equal(requested,1);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);
 assert.equal(f.calls.filter(c=>c.kind==='save').length,1);assert.equal(f.actor.system.resources.focus.value,2);assert.deepEqual(expended(f),[]);
 assert.equal(f.message.flags[NS].spellCombinationUse.state,'cancelled');
}));
function observeUsageCard(f,provider){
 const hooks=new Map(),errors=[];
 f.message.flags.pf2e.origin.type=f.feat.type;
 const stop=registerUsageEvents({game:f.game,Hooks:{on:(name,fn)=>(hooks.set(name,fn),name),off:name=>hooks.delete(name)},tracksFrequency:false,
  resolveAction:provider.resolveAction,executeUsage:provider.executeUsage,fromUuid:async uuid=>f.actor.items.find(item=>item.uuid===uuid),onError:error=>errors.push(error.message)});
 const create=()=>hooks.get('createChatMessage')(f.message,{},'player');
 const render=()=>{let html='';hooks.get('renderChatMessageHTML')(f.message,{insertAdjacentHTML:(_position,value)=>{html=value}});return html};
 return {create,render,errors,stop};
}
const telekineticSource='Compendium.pf2e.spells-srd.Item.mrDi3v933gsmnw25';
function maneuverCard(f,{maneuver='disarm',sourceId=telekineticSource,resource='prepared',blindStrike=false}={}){
 Object.assign(f.spell,{sourceId,name:'念动战技',isCantrip:false,atWill:resource==='atWill',rank:2});
 f.spell.system.damage={};
 f.entry.name='奥术魔战士';
 f.entry.isPrepared=resource==='prepared';
 f.entry.isInnate=resource==='innate';
 if(resource==='focus')f.spell.system.cast.focusPoints=1;
 const slot={spell:f.spell,castRank:2,expended:false},payments=[];
 f.entry.getSheetData=async()=>({groups:[{id:2,maxRank:2,active:[null,slot]}]});
 f.entry.consume=async (spell,rank,slotId)=>{
  assert.equal(spell.uuid,f.spell.uuid);
  assert.equal(rank,2);
  assert.equal(slotId,resource==='prepared'?1:undefined);
  assert.equal(slot.expended,false);slot.expended=true;payments.push({rank,slotId});return true;
 };
 f.targetDocs[0].name='桥卫';
 const create=f.Message.create.bind(f.Message);
 f.Message.create=async data=>{
  if(typeof data.author==='string')data={...data,author:f.game.users.get(data.author)};
  if(blindStrike&&data.flags?.[NS]?.spellCombinationAttack)data={...data,blind:true,whisper:['gm']};
  return create(data);
 };
 const fromUuid=async uuid=>[f.actor,f.origin,...f.targetDocs,...f.actor.items].find(doc=>doc.uuid===uuid);
 const provider=api.createSpellCombination({game:f.game,fromUuid,nativeOperations:f.nativeOperations,
  nativeCasts:createNativeCastEvents({game:f.game,fromUuid}),choose:()=>assert.fail('unexpected second dialog'),
  chooseSetup(form){return {...selectSetup(form),maneuver:form.spells[0].telekineticManeuver?maneuver:null}}});
 return {...observeUsageCard(f,provider),payments};
}
for(const [outcome,maneuver,degree,effect]of [
 ['success','disarm','成功',/握持|握力/],
 ['success','shove','成功',/5 尺/],
 ['criticalSuccess','trip','大成功',/1d6.*钝击.*武器伤害.*一起|武器伤害.*1d6.*钝击.*一起/],
 ['criticalSuccess','reposition','大成功',/10 尺/],
 ['failure','trip','失败',/没有效果|未生效/],
 ['criticalFailure','shove','大失败',/施术者.*倒地/],
 ['criticalFailure','disarm','大失败',/施术者.*措手不及/],
 ['criticalFailure','reposition','大失败',/目标.*施术者.*5 尺/],
]){
 test(`Telekinetic Maneuver uses the selected ${maneuver} and original ${outcome} on the paid activity card`,()=>setup({outcomes:[outcome]},async f=>{
  const card=maneuverCard(f,{maneuver});
  try{
   await Promise.all([card.create(),card.create()]);
   const html=card.render(),hit=['success','criticalSuccess'].includes(outcome);
   assert.deepEqual(card.errors,[]);assert.match(html,/奥术魔战士.*2 环.*第 2 位/);
   assert.match(html,/充能已消耗/);assert.match(html,/桥卫/);assert.ok(html.includes('打击'+degree));assert.match(html,effect);
   assert.ok(html.includes({disarm:'卸武',shove:'推撞',trip:'摔绊',reposition:'移位'}[maneuver]));
   if(hit){assert.match(html,/武器伤害/);assert.doesNotMatch(html,/已完成/);}
   else assert.doesNotMatch(html,/武器伤害|应用.*伤害/);
   f.game.users.get('player').targets=new Set([{name:'新目标'}]);await card.create();assert.equal(card.render(),html);
   assert.deepEqual(card.payments,[{rank:2,slotId:1}]);assert.deepEqual(expended(f),[{messageId:f.message.id,combatId:'c1'}]);
   assert.deepEqual(f.actor.flags[NS].nativeCasts.map(r=>r.state),['used']);
   assert.deepEqual(f.calls.map(c=>c.kind),['infusion-clone','attack','spell-card',...(hit?['weapon-damage']:[])]);
  }finally{card.stop()}
 }));
}
for(const [resource,fee]of [['spontaneous',/2 环法术位/],['innate',/天生.*次数/],['focus',/1 点聚能/],['atWill',/随意施放|随意施法/]]){
 test(`Telekinetic Maneuver records its ${resource} payment without a prepared slot number`,()=>setup({outcomes:['failure']},async f=>{
  const card=maneuverCard(f,{resource});try{
   await card.create();assert.deepEqual(card.errors,[]);assert.match(card.render(),fee);assert.doesNotMatch(card.render(),/第 [0-9]+ 位/);
   assert.equal(card.payments.length,resource==='atWill'?0:1);
  }finally{card.stop()}
 }));
}
for(const blindStrike of [false,true])test(`Telekinetic Maneuver keeps its paid Strike after cancelled weapon damage (blind: ${blindStrike})`,()=>setup({outcomes:['success']},async f=>{
 const card=maneuverCard(f,{maneuver:'trip',blindStrike}),native=f.nativeOperations.run;
 f.nativeOperations.run=(ctx,request,...args)=>request.type==='damage'?{status:'cancelled'}:native(ctx,request,...args);
 try{
  await card.create();assert.deepEqual(card.errors,[]);const html=card.render();
  if(blindStrike){assert.match(html,/掷骰的人/);assert.doesNotMatch(html,/伤害|成功|倒地/);}
  else{assert.match(html,/打击成功.*倒地/);assert.match(html,/武器伤害.*打击卡/);assert.doesNotMatch(html,/应用.*武器伤害/);}
  assert.equal(f.messages.filter(m=>m.flags?.[NS]?.spellCombinationDamage).length,0);
  await card.create();assert.equal(card.payments.length,1);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);
 }finally{card.stop()}
}));
test('Telekinetic Maneuver does not replay or relabel an old activity with no recorded maneuver',()=>setup({},async f=>{
 const card=maneuverCard(f);f.message.flags[NS].spellCombinationUse={kind:'strike',state:'done'};
 f.message.flags[NS].usage={action:'spell-combination:strike',status:'done',result:'原活动回执'};
 try{
  await card.create();assert.match(card.render(),/已完成.*原活动回执/);
  assert.deepEqual(card.payments,[]);assert.deepEqual(f.calls,[]);assert.deepEqual(card.errors,[]);
 }finally{card.stop()}
}));
test('Telekinetic Maneuver keeps a private damage error off the public activity card',()=>setup({outcomes:['success']},async f=>{
 const card=maneuverCard(f,{blindStrike:true}),native=f.nativeOperations.run;
 f.nativeOperations.run=(ctx,request,...args)=>{
  if(request.type==='damage')throw Error('桥卫 · 伤害中断');
  return native(ctx,request,...args);
 };
 try{
  await card.create();assert.equal(card.errors.length,1);assert.match(card.render(),/没能自动完成/);assert.match(f.message.flags[NS].usage.error,/掷骰的人/);
  assert.doesNotMatch(JSON.stringify(f.message.flags[NS]),/桥卫|伤害中断/);
  assert.equal(card.payments.length,1);
 }finally{card.stop()}
}));
async function keepManeuverReroll(f,outcome,{blind=false}={}){
 const events=new Map();
 const lifecycle=createActivityResultLifecycle({game:f.game,onError:err=>{throw err}});
 const stop=lifecycle.register({Hooks:{on:(name,fn)=>events.set(name,fn),off:name=>events.delete(name)}});
 const original=f.messages.find(m=>m.flags[NS]?.spellCombinationAttack);
 try{
  const pf=structuredClone(original.flags.pf2e);
  Object.assign(pf.context,{outcome,isReroll:true,options:[...pf.context.options,'check:reroll','check:reroll:hero-points']});
  f.game.messages.delete(original.id);events.get('deleteChatMessage')(original);
  const kept=await f.Message.create({author:original.author,speaker:original.speaker,flags:{pf2e:pf},rolls:[{_evaluated:true}],blind,whisper:blind?['gm']:[]});
  await events.get('createChatMessage')(kept);
  assert.equal(f.message.flags[NS].activityResultChecks[original.id],kept.id);
  return kept;
 }finally{stop()}
}
for(const [first,kept,maneuver,effect]of [
 ['failure','criticalSuccess','shove',/10 尺/],['failure','criticalSuccess','trip',/1d6.*武器伤害/],
 ['success','failure','shove',/没有效果/],['criticalSuccess','criticalFailure','disarm',/施术者.*措手不及/],
 ['success','success','reposition',/5 尺/],['criticalSuccess','criticalSuccess','trip',/1d6.*沿用/],
 ['criticalSuccess','failure','trip',/之前.*1d6.*撤销/],
])test(`Telekinetic Maneuver keeps ${maneuver} when the original ${first} is rerolled to ${kept}`,()=>setup({outcomes:[first]},async f=>{
 const card=maneuverCard(f,{maneuver});
 try{
  await card.create();
  const damage=f.messages.find(m=>m.flags[NS]?.spellCombinationDamage);
  if(damage)damage.flags.pf2e.appliedDamage={isReverted:false};
  const count=f.messages.length,calls=f.calls.length;
  await keepManeuverReroll(f,kept);const html=card.render();
  assert.match(html,/奥术魔战士.*2 环.*第 2 位/);assert.match(html,/充能已消耗/);
  assert.match(html,effect);assert.ok(html.includes({shove:'推撞',trip:'摔绊',disarm:'卸武',reposition:'移位'}[maneuver]));
  if(damage){assert.equal(damage.flags[NS].activityResult.status,'undo-required');assert.match(html,/撤销/);assert.match(html,/已处理|已经处理/);}
  else assert.doesNotMatch(html,/旧伤害/);
  if(['criticalSuccess','success'].includes(kept))assert.match(html,/保留的打击卡.*武器伤害/);
  else assert.doesNotMatch(html,/从保留的打击卡.*武器伤害/);
  await card.create();assert.equal(card.render(),html);
  assert.equal(card.payments.length,1);assert.equal(f.calls.length,calls);assert.equal(f.messages.length,count+1);
 }finally{card.stop()}
}));
for(const privacy of ['original','kept','metagame'])test(`Telekinetic Maneuver protects ${privacy} privacy on a kept reroll`,()=>setup({outcomes:['success']},async f=>{
 const card=maneuverCard(f,{maneuver:'trip',blindStrike:privacy==='original'});
 try{
  await card.create();
  if(privacy==='metagame')f.game.pf2e={settings:{metagame:{results:false}}};
  await keepManeuverReroll(f,'criticalSuccess',{blind:privacy==='kept'});
  const html=card.render();assert.match(html,/掷骰的人/);assert.match(html,/摔绊/);
  assert.doesNotMatch(html,/桥卫|1d6|大成功|旧伤害|倒地/);
 }finally{card.stop()}
}));
test('Telekinetic Maneuver keeps a reroll made before the old weapon damage window closes',()=>setup({outcomes:['success']},async f=>{
 const card=maneuverCard(f,{maneuver:'shove'}),native=f.nativeOperations.run;
 f.nativeOperations.run=async(ctx,request,...args)=>{
  if(request.type!=='damage')return native(ctx,request,...args);
  await keepManeuverReroll(f,'failure');
  return {status:'cancelled'};
 };
 try{
  await card.create();assert.deepEqual(card.errors,[]);
  const html=card.render();assert.match(html,/奥术魔战士.*2 环.*第 2 位/);
  assert.match(html,/检定已重骰.*打击失败.*推撞没有效果/);assert.doesNotMatch(html,/打击成功|5 尺/);
  assert.equal(card.payments.length,1);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);
 }finally{card.stop()}
}));
for(const mode of ['hidden name','blind strike','hidden results','failed flat check','blind flat check','custom spell']){
 test(`Telekinetic Maneuver activity card handles ${mode}`,()=>setup({outcomes:['criticalSuccess']},async f=>{
  const flat=mode.includes('flat check'),card=maneuverCard(f,{blindStrike:mode==='blind strike',sourceId:mode==='custom spell'?'Compendium.homebrew.spells.Item.other':telekineticSource});
  if(flat)comboFlatResults(f,['flat-check-failed'],mode==='blind flat check'?{blind:true,whisper:['gm']}:{blind:false,whisper:[]});
  if(mode==='hidden name'){f.game.pf2e={settings:{tokens:{nameVisibility:true}}};f.targetDocs[0].playersCanSeeName=false;}
  if(mode==='hidden results')f.game.pf2e={settings:{metagame:{results:false}}};
  try{
   await card.create();assert.deepEqual(card.errors,[]);const html=card.render();
   if(mode==='custom spell'){assert.match(html,/伤害卡.*一次/);assert.doesNotMatch(html,/卸武|活动已结算|已完成/);}
   else if(mode==='hidden name'){assert.doesNotMatch(html,/桥卫/);assert.match(html,/原目标/);assert.match(html,/打击大成功/);}
   else if(mode==='failed flat check'){assert.match(html,/平检未通过/);assert.doesNotMatch(html,/打击大失败|武器伤害|跌落|倒地/);}
   else{assert.match(html,/掷骰的人/);assert.doesNotMatch(html,/桥卫|大成功|伤害|掉落|平检|已完成/);}
   assert.equal(f.calls.filter(c=>c.kind==='attack').length,flat?0:1);
  }finally{card.stop()}
 }));
}
for(const scenario of ['no targets','closed choice','removed target','unavailable firearm','recharge rejected','lost recharge reply','cancelled Strike','lost Strike reply','cancelled save','hit'])test(`Booming Blast original card after a paid Cast: ${scenario}`,()=>setup({charged:false,outcomes:['success']},async f=>{
 const nativeCasts=paidBooming(f);
 if(scenario==='no targets')f.message.flags[NS].usageInput.targetUuids=[];
 if(scenario==='unavailable firearm')f.game.modules.delete('pf2e-ranged-combat');
 if(['recharge rejected','lost recharge reply'].includes(scenario)){
  // safeDeleteEffects only logs a failed delete; the recharge is judged by the effect it leaves.
  const remove=f.actor.deleteEmbeddedDocuments;
  f.actor.deleteEmbeddedDocuments=async(...args)=>{
   if(scenario==='lost recharge reply')await remove(...args);
   throw Error('充能回执中断。');
  };
 }
 const chooseSetup=form=>{
  if(scenario==='closed choice')return null;
  if(scenario==='removed target')f.origin.parent.tokens.delete(f.targetDocs[0].id);
  return selectSetup(form);
 };
 const nativeOperations={...f.nativeOperations,async run(ctx,request,execute,beforeRoll){
  if(request.type==='attack'&&scenario==='cancelled Strike')return {status:'cancelled'};
  const result=await f.nativeOperations.run(ctx,request,execute,beforeRoll);
  if(request.type==='attack'&&scenario==='lost Strike reply')throw Error('攻击回执丢失。');
  return result;
 }};
 if(scenario==='cancelled save')f.targetDocs[0].actor.getStatistic=()=>({check:{roll:async()=>null}});
 const provider=api.createSpellCombination({game:f.game,fromUuid:async uuid=>[f.origin,...f.targetDocs].find(doc=>doc.uuid===uuid),nativeCasts,nativeOperations,chooseSetup,volatileSparkEnabled:true});
 const {create,render,errors,stop}=observeUsageCard(f,provider);
 try{
  await Promise.all([create(),create()]);
  const html=render(),usage=f.message.flags[NS].usage,stored=usage.status==='error'?usage.error:html;assert.match(html,/role="status"/);
  if(usage.status==='error')assert.match(html,/没能自动完成/);
  if(['lost Strike reply','cancelled save'].includes(scenario)){
   assert.match(stored,/聚能点已用掉.*法术打击已充能.*先看已有的枪击、伤害和范围意志豁免/);
   assert.doesNotMatch(stored,/手动进行一次枪击/);
  }else if(scenario==='recharge rejected'){
   assert.match(stored,/聚能点已用掉.*法术打击充能待 GM 确认.*手动进行一次枪击.*意志豁免/);
   assert.doesNotMatch(stored,/法术打击已充能/);
  }else if(['hit','lost recharge reply'].includes(scenario))assert.match(html,/已完成.*裂胆鸣爆已完成/);
  else assert.match(stored,/聚能点已用掉.*法术打击已充能.*不用重新施法.*手动进行一次枪击.*范围内选定的敌人进行意志豁免/);
  f.game.users.get('player').targets=new Set([{document:f.targetDocs[0]}]);
  await create();assert.equal(render(),html);assert.doesNotMatch(html,/<button/);
  assert.equal(f.calls.filter(c=>c.kind==='attack').length,['lost Strike reply','cancelled save','hit','lost recharge reply'].includes(scenario)?1:0);
  assert.equal(f.calls.filter(c=>c.kind==='save').length,['hit','lost recharge reply'].includes(scenario)?1:0);
  assert.equal(f.actor.system.resources.focus.value,2);assert.deepEqual(expended(f),scenario==='recharge rejected'?earlier:[]);
  assert.equal(f.actor.flags[NS].nativeCasts[0].state,'used');
  assert.equal(errors.length,['no targets','removed target','unavailable firearm','recharge rejected','lost Strike reply','cancelled save'].includes(scenario)?1:0);
 }finally{stop()}
}));
for(const stage of ['started','binding'])for(const landed of [false,true])test(`Booming Blast original card reviews an interrupted ${stage} (write landed: ${landed})`,()=>setup({charged:false},async f=>{
 const nativeCasts=paidBooming(f);
 const provider=api.createSpellCombination({game:f.game,nativeCasts,volatileSparkEnabled:true});
 const {create,render,stop}=observeUsageCard(f,provider);
 const doc=stage==='started'?f.message:f.actor,update=doc.update.bind(doc);
 let attempts=0;
 doc.update=async changes=>{
  const matching=stage==='started'?changes[`flags.${NS}.spellCombinationUse`]?.state==='started':changes[`flags.${NS}.nativeCasts`]?.some(r=>r.messageId===f.message.id&&r.state==='used');
  if(!matching)return update(changes);
  attempts++;if(landed)await update(changes);
  throw Error('写入未获回执。');
 };
 try{
  await Promise.all([create(),create()]);const html=render(),stored=f.message.flags[NS].usage.error;
  assert.match(html,/没能自动完成/);assert.match(stored,/沿用这次施法.*GM.*先核对聚能点、法术打击充能、已有枪击和范围意志豁免记录.*再补齐/);
  assert.doesNotMatch(stored,/聚能点已用掉|法术打击已充能|手动进行一次枪击/);assert.doesNotMatch(html,/<button/);
  await create();assert.equal(render(),html);assert.equal(attempts,1);
  assert.equal(f.actor.flags[NS].nativeCasts[0].state,stage==='binding'&&landed?'used':'paid');
  assert.deepEqual(expended(f),earlier);assert.equal(f.actor.system.resources.focus.value,2);
  assert.deepEqual(f.calls,[]);assert.deepEqual(f.messages,[]);
 }finally{stop()}
}));
const missingCastInputs=['actorUuid','itemUuid','sourceId','entryUuid','rank','slotId','focusPoints','overlayIds'].map(key=>'missing input '+key);
for(const invalid of ['display card','missing receipt','other card','mismatched cast input','empty cast input',...missingCastInputs])test(`Booming Blast keeps the original rejection: ${invalid}`,()=>setup({charged:false},async f=>{
 const nativeCasts=paidBooming(f);
 if(invalid==='display card')delete f.message.flags[NS].nativeCast;
 if(invalid==='missing receipt')f.actor.flags[NS].nativeCasts=[];
 if(invalid==='other card')Object.assign(f.actor.flags[NS].nativeCasts[0],{state:'used',messageId:'original-cast'});
 if(invalid==='mismatched cast input')f.message.flags[NS].nativeCastInput.rank=7;
 if(invalid==='empty cast input')f.message.flags[NS].nativeCastInput={};
 if(invalid==='missing input slotId')f.actor.flags[NS].nativeCasts[0].slotId=1;
 if(invalid.startsWith('missing input '))delete f.message.flags[NS].nativeCastInput[invalid.slice('missing input '.length)];
 const provider=api.createSpellCombination({game:f.game,nativeCasts,volatileSparkEnabled:true});
 const {create,render,stop}=observeUsageCard(f,provider);
 try{
  await create();const stored=f.message.flags[NS].usage.error;assert.match(render(),/没能自动完成/);
  assert.match(stored,invalid==='display card'?/实际施放入口/:invalid==='other card'?/另一张消息/:/支付参数不匹配|施法消息参数与角色法术不匹配/);
  assert.doesNotMatch(stored,/沿用这次施法|不用重新施法|聚能点已用掉|法术打击已充能/);
  assert.deepEqual(expended(f),earlier);assert.deepEqual(f.calls,[]);
 }finally{stop()}
}));
for(const legacy of ['no captured input','omitted null slot'])test(`Booming Blast reviews the same legacy input as native payment: ${legacy}`,()=>setup({charged:false},async f=>{
 const nativeCasts=paidBooming(f),flags=f.message.flags[NS];
 if(legacy==='no captured input')delete flags.nativeCastInput;
 else delete flags.nativeCastInput.slotId;
 const update=f.actor.update.bind(f.actor);
 f.actor.update=async changes=>{
  await update(changes);
  if(changes[`flags.${NS}.nativeCasts`])throw Error('绑定回执中断。');
 };
 const provider=api.createSpellCombination({game:f.game,nativeCasts,volatileSparkEnabled:true});
 const {create,render,stop}=observeUsageCard(f,provider);
 try{
  await create();assert.equal(f.actor.flags[NS].nativeCasts[0].messageId,f.message.id);
  assert.match(render(),/没能自动完成/);assert.match(f.message.flags[NS].usage.error,/沿用这次施法.*先核对聚能点/);assert.doesNotMatch(f.message.flags[NS].usage.error,/聚能点已用掉/);
 }finally{stop()}
}));
test('Booming Blast preserves native immunity to its mental or emotion spell',()=>setup({outcomes:['failure'],save:'criticalFailure'},async f=>{
 const casts=paidBooming(f);let conditions=0;
 f.targetDocs[0].actor.isImmuneTo=item=>item===f.feat;f.targetDocs[0].actor.increaseCondition=async()=>{conditions++};
 await runWith(f,{volatileSparkEnabled:true,nativeCasts:casts})();assert.equal(conditions,0);
}));

function nativeFrightened(f,{current=0,bravery=false}={}){
 const source=readFileSync(process.env.PF2E_NATIVE_861_BUNDLE,'utf8');
 const section=(start,end)=>{const begin=source.indexOf(start),finish=source.indexOf(end,begin+start.length);assert(begin>=0&&finish>begin);return source.slice(begin,finish);};
 const increase=section('\n\tasync increaseCondition(','\n\tasync toggleCondition('),update=section('\n\tstatic async updateConditionValue(','\n}, zl =').replace('static ','');
 const actor=f.targetDocs[0].actor,items=new Map(),hooks=new Map(),wrappers=new Map();let changes=0;
 Object.assign(actor,{items,prototypeToken:{},isOfType:type=>type==='creature',getCondition:slug=>[...items.values()].find(item=>item.slug===slug)??null});
 Object.defineProperty(actor,'itemTypes',{get:()=>({condition:[...items.values()].filter(item=>item.type==='condition')})});
 const document=value=>({id:'frightened',type:'condition',actor,flags:{},_source:{system:{slug:'frightened',value:{value}}},get system(){return this._source.system},get slug(){return this.system.slug},get value(){return this.system.value.value},active:true,isLocked:false,isOfType:type=>type==='condition',updateSource(data){for(const[key,value]of Object.entries(data))set(this._source,key,value)},async update(data){changes++;hooks.get('preUpdateItem')?.(this,data,{},f.game.user.id);this.updateSource(data);return this},async delete(){items.delete(this.id)}});
 if(current)items.set('frightened',document(current));
 actor.createEmbeddedDocuments=async(_type,data)=>{
  changes++;const operation={};
  const documents=data.map(data=>document(data.system.value.value)).filter(item=>hooks.get('preCreateItem')?.(item,item._source,operation,f.game.user.id)!==false);
  await wrappers.get('CONFIG.Item.documentClass._preCreateOperation')?.(async()=>{},documents,operation,f.game.user);
  for(const item of documents)items.set(item.id,item);return documents;
 };
 const game={pf2e:{ConditionManager:{getCondition:()=>({toObject:()=>({type:'condition',system:{slug:'frightened',value:{value:1}}})}),...Function('tupleHasValue',`return {${update}}`)((list,item)=>list.includes(item))}}};
 Object.assign(actor,Function('game','Math',`return {${increase}}`)(game,{clamp:(value,min,max)=>Math.min(Math.max(value,min),max)}));
 if(bravery){
  actor.type='character';items.set('bravery',{type:'feat',sourceId:'Compendium.pf2e.classfeatures.Item.GJKJafDGuX4BeAeN'});
  f.game.world={id:'bob-2'};f.game.system={id:'pf2e'};
  createBravery({game:f.game}).register({Hooks:{on:(name,callback)=>hooks.set(name,callback)},libWrapper:{register:(_module,key,callback)=>wrappers.set(key,callback)}});
 }
 return {get value(){return actor.getCondition('frightened')?.value??0},get changes(){return changes}};
}
for(const [current,save,expected] of [[1,'criticalFailure',2],[3,'criticalFailure',3],[0,'failure',1],[0,'criticalFailure',2]])test(`Booming Blast uses native condition semantics: frightened ${current}, ${save} -> ${expected}`,()=>setup({outcomes:['failure'],save},async f=>{
 const casts=paidBooming(f),condition=nativeFrightened(f,{current}),use=runWith(f,{volatileSparkEnabled:true,nativeCasts:casts});
 await use();await use();assert.equal(condition.value,expected);assert.equal(condition.changes,current===3?0:1);
}));
for(const [current,save,expected] of [[0,'failure',0],[0,'criticalFailure',1],[1,'criticalFailure',1],[3,'criticalFailure',3]])test(`Booming Blast lets Bravery reduce native frightened once: ${current}, ${save} -> ${expected}`,()=>setup({outcomes:['failure'],save},async f=>{
 const casts=paidBooming(f),condition=nativeFrightened(f,{current,bravery:true});
 const use=runWith(f,{volatileSparkEnabled:true,nativeCasts:casts,runTargetSave:async()=>({status:'rolled',check:await f.Message.create({flags:{pf2e:{context:{type:'saving-throw',outcome:save}}}})})});
 await use();await use();assert.equal(condition.value,expected);assert.equal(condition.changes,current===3?0:1);
}));

function flatCheckResults(f,statuses,{onFailed=()=>{}}={}){
 const requests=[],native=f.nativeOperations.run;
 f.nativeOperations.run=async(ctx,request,...args)=>{
  requests.push(request);if(request.type!=='attack')return native(ctx,request,...args);
  const index=request.flags.dualStrikeAttack.index,status=statuses[index];
  if(status==='cancelled')return {status};
  if(status!=='flat-check-failed')return native(ctx,request,...args);
  const receipt=await f.Message.create({speaker:{actor:f.actor.id},flags:{pf2e:{origin:{uuid:`${f.actor.uuid}.Item.${request.weaponId}`},context:{type:'flat-check'}}},rolls:[]});
  await onFailed(index);return {status,messageId:receipt.id};
 };return requests;
}
for(const takedown of [false,true])for(const map of [0,1,2])test(`a failed first flat check continues ${takedown?'Twin Takedown':'Double Slice'} at MAP ${map}`,()=>setup({},async f=>{
 f.actor.signature='hunter';f.targetDocs[0].actor.getRollOptions=()=>['self:prey:hunter'];twinPair(f);
 const requests=flatCheckResults(f,['flat-check-failed','rolled']),use=dualUse(f,{takedown,map});await use();await use();
 const attacks=requests.filter(r=>r.type==='attack');assert.equal(attacks.length,2);assert.deepEqual(attacks.map(r=>r.map),[map,takedown?Math.min(map+1,2):map]);assert(attacks.every(r=>r.automaticFlatChecks===true&&r.tokenUuid===f.origin.uuid));
 assert.deepEqual(f.calls.filter(c=>c.kind==='attack').map(c=>[c.index,c.tier]),[[1,takedown?Math.min(map+1,2):map]]);assert.equal(f.calls.filter(c=>c.kind==='twin-damage').length,1);assert.equal(f.messages.filter(m=>m.flags[NS]?.dualStrike).length,1);assert.equal(f.messages.at(-1).rolls[0].total,11);assert.equal(f.merges.length,0);
 assert.equal(f.messages.filter(m=>m.flags[NS]?.dualStrikeAttack).length,1);assert.equal(f.messages.find(m=>m.flags[NS]?.dualStrikeAttack).flags[NS].dualStrikeAttack.index,1);
}));

test('two failed flat checks publish no attack or damage and cannot be retried',()=>setup({},async f=>{
 const requests=flatCheckResults(f,['flat-check-failed','flat-check-failed']),use=dualUse(f),result=await use();await use();
 assert.match(result,/两次.*平检.*失败/);assert.equal(requests.length,2);assert.equal(f.calls.filter(c=>['attack','weapon-damage'].includes(c.kind)).length,0);assert.equal(f.messages.filter(m=>m.flags[NS]?.dualStrike||m.flags[NS]?.dualStrikeAttack).length,0);assert.equal(f.merges.length,0);
}));

test('a failed second flat check keeps only the first critical damage',()=>setup({outcomes:['criticalSuccess']},async f=>{
 const requests=flatCheckResults(f,['rolled','flat-check-failed']);await dualUse(f)();assert.deepEqual(requests.map(r=>r.type),['attack','damage','attack']);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);assert.equal(f.messages.at(-1).rolls[0].total,20);assert.equal(f.messages.at(-1).rolls[0].options.degreeOfSuccess,3);assert.equal(f.merges.length,0);
}));

test('a failed first flat check followed by cancellation has no fabricated miss or damage',()=>setup({},async f=>{
 flatCheckResults(f,['flat-check-failed','cancelled']);const result=await dualUse(f)();assert.equal(result.status,'cancelled');assert.match(result.result,/平检.*失败/);assert.equal(f.calls.filter(c=>c.kind==='attack').length,0);assert.equal(f.messages.filter(m=>m.flags[NS]?.dualStrike).length,0);
}));

test('canceling the first native attack still stops before the second attempt',()=>setup({},async f=>{
 const requests=flatCheckResults(f,['cancelled','rolled']);const result=await dualUse(f)();assert.equal(result.status,'cancelled');assert.equal(requests.length,1);assert.equal(f.calls.filter(c=>c.kind==='attack').length,0);
}));

for(const handover of [false,true])test(`flat-check failure ${handover?'stops on GM handoff':'consumes only recognized next-Strike effects before the next attempt'}`,()=>setup({},async f=>{
 const effects=[{id:'tumble',type:'effect',sourceId:'Compendium.patreon-v3.effects.Item.Vh5E1Qgp34sTKfVs',system:{start:{value:100},rules:[]}},{id:'surge',type:'effect',sourceId:'Compendium.pf2e.spell-effects.Item.qlz0sJIvqc0FdUdr',flags:{system:{rulesSelections:{spellEffectWeaponSurge:'weapon'}}},system:{start:{value:100},rules:[]}},{id:'unrelated',type:'effect',sourceId:'Compendium.other.Item.nextAttack',system:{rules:[]}}];
 for(const e of effects)e.toObject=()=>({_id:e.id,type:e.type,_stats:{compendiumSource:e.sourceId},system:structuredClone(e.system),flags:structuredClone(e.flags??{})});f.actor.items.push(...effects);
 const deleted=[];f.actor.deleteEmbeddedDocuments=async(_type,ids)=>{deleted.push(...ids);f.actor.items=f.actor.items.filter(item=>!ids.includes(item.id));};
 const requests=flatCheckResults(f,['flat-check-failed','cancelled'],{onFailed:()=>{if(handover)handoff(f);}}),use=dualUse(f);
 if(handover){await assert.rejects(use(),/GM/);assert.deepEqual(deleted,[]);assert.equal(requests.length,1);}else{await use();assert.deepEqual(deleted,['tumble','surge']);assert(f.actor.items.some(item=>item.id==='unrelated'));assert.equal(requests.length,2);}
}));

function encounter(f,id,{started=true,actor=f.actor}={}){f.game.combats??=new Map();f.game.combats.set(id,{id,started,combatants:new Map([[`${id}-member`,{actor}]])});}
for(const ended of ['deleted','not started'])test(`an Expended effect left by an earlier encounter (${ended}) does not block the next encounter`,()=>setup({charged:false},async f=>{
 if(ended==='deleted')f.game.combats.delete('c1');else encounter(f,'c1',{started:false});encounter(f,'c2');
 await f.use();assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);
 assert.deepEqual(expended(f),[{messageId:f.message.id,combatId:'c2'}]);
}));
test('a Spellstrike outside a started encounter records nothing and does not block the next one',()=>setup({},async f=>{
 f.game.combats.clear();
 await f.use();delete f.message.flags[NS].spellCombinationUse;await f.use();
 assert.equal(f.calls.filter(c=>c.kind==='payment').length,2);assert.equal(f.calls.filter(c=>c.kind==='attack').length,2);
 assert.deepEqual(expended(f),[]);assert.equal(f.actor.flags[NS].spellstrike,undefined);
}));
test('a 0.11.x flag spent outside a started encounter does not block Spellstrike and is removed by the next spend',()=>setup({},async f=>{
 encounter(f,'c1',{started:false});encounter(f,'c2',{actor:{uuid:'Actor.someone-else'}});
 for(const spent of [{charged:false,messageId:'exploration',combatId:null},{charged:false,messageId:'legacy'},{charged:false,messageId:'other-fight',combatId:'c2'}]){
  f.actor.flags[NS].spellstrike=spent;delete f.message.flags[NS].spellCombinationUse;await f.use();
  assert.equal(f.actor.flags[NS].spellstrike,undefined);
 }
 assert.equal(f.calls.filter(c=>c.kind==='attack').length,3);assert.deepEqual(expended(f),[]);
}));
for(const native of [true,false])test(`deleting an encounter ${native?'leaves Expended to PF2e':'removes its Expended effects'} when PF2e effect removal is ${native?'on':'off'}`,()=>setup({charged:false},async f=>{
 f.game.pf2e={settings:{automation:{removeEffects:native}}};
 const ally=withEmbedded({id:'ally',uuid:'Actor.ally',items:[]});ally.items.push(expendedEffect(ally,'ally-strike','c2'));
 const combat=f.game.combats.get('c1');combat.combatants.set('ally',{actor:ally});
 const {hooks,stop}=registered(f.provider),gm=f.game.user;f.game.combats.delete('c1');
 f.game.user=f.game.users.get('player');hooks.get('deleteCombat')(combat);await settle();assert.deepEqual(expended(f),earlier,'only the active GM cleans up');
 f.game.user=gm;hooks.get('deleteCombat')(combat);await settle();
 assert.deepEqual(expended(f),native?earlier:[]);assert.equal(ally.items.length,1,'another encounter keeps its effect');
 stop();assert.equal(hooks.has('deleteCombat'),false);
}));
function comboFlatResults(f,statuses,flatPrivacy={blind:false,whisper:[]}){
 const requests=[],native=f.nativeOperations.run;f.game.modules.set('pf2e-flatcheck-helper',{active:true});
 f.nativeOperations.run=async(ctx,request,...args)=>{
  requests.push(request);const status=request.type==='attack'?statuses[request.flags.spellCombinationAttack.index]:null;
  if(status==='cancelled')return {status};
  if(status!=='flat-check-failed')return native(ctx,request,...args);
  const receipt=await f.Message.create({speaker:{actor:f.actor.id},blind:true,whisper:['gm'],flags:{[NS]:{dualStrikeFlatCheck:{privacy:flatPrivacy}},pf2e:{context:{type:'flat-check'}}},rolls:[]});return {status:'flat-check-failed',messageId:receipt.id};
 };return requests;
}
for(const kind of ['strike','swipe','combination'])test(`${kind} resolves flat checks from its source token before each attack`,()=>setup({kind},async f=>{
 const requests=comboFlatResults(f,[]);await f.use();
 const attacks=requests.filter(r=>r.type==='attack');assert.equal(attacks.length,kind==='strike'?1:2);
 for(const [index,request]of attacks.entries()){assert.equal(request.automaticFlatChecks,true);assert.equal(request.tokenUuid,f.origin.uuid);assert.equal(request.flags.spellCombinationAttack.index,index);}
}));
for(const spellSave of [false,true])test(`a failed Spellstrike flat check spends the ${spellSave?'save':'attack'} spell and charge but rolls nothing`,()=>setup({spellSave},async f=>{
 comboFlatResults(f,['flat-check-failed']);
 const result=await f.use();assert.match(result,/平检未通过/);
 assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.equal(f.calls.filter(c=>['attack','weapon-damage','spell-damage','save'].includes(c.kind)).length,0);
 assert.deepEqual(expended(f),[{messageId:f.message.id,combatId:'c1'}]);
 assert.equal(f.messages.filter(m=>m.flags?.[NS]?.spellCombination).length,1);assert.equal(f.messages.filter(m=>m.flags?.[NS]?.spellCombinationDamage).length,0);assert.equal(f.merges.length,0);
 assert.equal(f.message.flags[NS].spellCombinationUse.state,'done');assert.equal(await f.use(),'本次组合活动已经结算。');assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);
}));
test('Spell Swipe pays once when its first target fails the flat check and still strikes the second',()=>setup({kind:'swipe',outcomes:['success']},async f=>{
 comboFlatResults(f,['flat-check-failed','rolled']);const result=await f.use();
 assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.deepEqual(f.calls.filter(c=>c.kind==='attack').map(c=>c.opts.target.document.uuid),[f.targetDocs[1].uuid]);
 const damage=f.messages.filter(m=>m.flags?.[NS]?.spellCombinationDamage);assert.equal(damage.length,1);assert.equal(damage[0].flags[NS].spellCombinationDamage.targetUuid,f.targetDocs[1].uuid);
 assert.equal(damage[0].flags[NS].spellCombinationDamage.attacks.length,1);assert.match(result,/1 次平检未通过/);
}));
test('Overwhelming Combination keeps the hit whose flat check passed',()=>setup({kind:'combination',outcomes:['success']},async f=>{
 comboFlatResults(f,['flat-check-failed','rolled']);await f.use();
 assert.equal(f.calls.filter(c=>c.kind==='payment').length,0);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);assert.equal(f.calls.filter(c=>c.kind==='weapon-damage').length,1);
 const damage=f.messages.filter(m=>m.flags?.[NS]?.spellCombinationDamage);assert.equal(damage.length,1);assert.equal(damage[0].flags[NS].spellCombinationDamage.attacks.length,1);
}));
test('Booming Blast with a failed flat check still charges and rolls Will without weapon damage',()=>setup({outcomes:[],save:'failure',charged:false},async f=>{
 firearm(f);f.actor.items.push({...f.feat,id:'spellstrike',uuid:'Actor.pc.Item.spellstrike'});
 Object.assign(f.feat,{type:'spell',sourceId:boomingSource,spellcasting:f.entry,rank:3});f.feat.system={traits:{value:['focus','magus','mental','emotion']},time:{value:'1'}};
 const condition=nativeFrightened(f);comboFlatResults(f,['flat-check-failed']);
 const result=await runWith(f,{volatileSparkEnabled:true})();assert.match(result,/平检未通过/);
 assert.equal(f.calls.filter(c=>['attack','weapon-damage'].includes(c.kind)).length,0);assert.equal(f.calls.filter(c=>c.kind==='save').length,1);assert.equal(f.calls.filter(c=>c.kind==='bind-payment').length,1);
 assert.deepEqual(expended(f),[]);assert.equal(condition.value,1);
}));
for(const [name,arrange] of [
 ['Utility Buttons is disabled',f=>f.game.modules.delete('pf2e-flatcheck-helper')],
 ['Patreon rolls attack flat checks itself',f=>{f.game.modules.set('patreon-v3',{active:true});f.game.settings={get:(module,key)=>module==='patreon-v3'&&key==='flatCheck'?'attack':undefined};}],
 ['Utility cannot resolve a synthetic weapon',f=>{f.actor.items.splice(f.actor.items.findIndex(item=>item.id==='weapon'),1);}],
])test(`Spellstrike keeps the native attack path when ${name}`,()=>setup({},async f=>{
 const requests=comboFlatResults(f,[]);arrange(f);await f.use();
 const attack=requests.find(r=>r.type==='attack');assert.equal(attack.automaticFlatChecks,undefined);assert.equal(attack.tokenUuid,undefined);assert.equal(f.calls.filter(c=>c.kind==='attack').length,1);
}));
test('Spell Swipe cancelled after a failed first flat check reports the payment it kept',()=>setup({kind:'swipe'},async f=>{
 comboFlatResults(f,['flat-check-failed','cancelled']);const result=await f.use();
 assert.equal(result.status,'cancelled');assert.match(result.result,/已消耗法术/);assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);assert.equal(f.calls.filter(c=>c.kind==='attack').length,0);
 assert.deepEqual(expended(f),[{messageId:f.message.id,combatId:'c1'}]);assert.equal(f.messages.filter(m=>m.flags?.[NS]?.spellCombination).length,1);
}));

for(const second of ['flat-check-failed','cancelled','rolled'])test(`public Spell Swipe keeps a GM-only flat check private when the second attempt is ${second}`,()=>setup({kind:'swipe'},async f=>{
 f.message.whisper=[];f.message.blind=false;
 comboFlatResults(f,['flat-check-failed',second],{blind:true,whisper:['gm']});
 const result=await f.use(),summary=result.result??result;
 assert.match(summary,/掷骰的人/);assert.doesNotMatch(summary,/平检|通过|失败|命中|攻击掷骰/);
 assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);
 if(second==='cancelled'){assert.equal(result.status,'cancelled');await assert.rejects(f.use,/重试/);}
 else await f.use();
 const receipts=f.messages.filter(m=>m.flags[NS]?.dualStrikeFlatCheck);
 assert.equal(receipts.length,second==='flat-check-failed'?2:1);
 assert(receipts.every(m=>m.blind&&m.whisper.length===1&&m.whisper[0]==='gm'));
 assert.equal(f.calls.filter(c=>c.kind==='payment').length,1);
}));

test('a GM-only Booming Blast flat check leaves the public recharge visible',()=>setup({outcomes:[],save:'success',charged:false},async f=>{
 const casts=paidBooming(f);comboFlatResults(f,['flat-check-failed'],{blind:false,whisper:['gm']});
 const summary=await runWith(f,{volatileSparkEnabled:true,nativeCasts:casts})();
 assert.match(summary,/充能/);assert.doesNotMatch(summary,/平检|通过|失败|命中/);
 assert.equal(f.calls.filter(c=>c.kind==='save').length,1);assert.deepEqual(expended(f),[]);
}));
