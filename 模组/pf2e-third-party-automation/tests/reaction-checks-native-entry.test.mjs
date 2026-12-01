import test from 'node:test';
import assert from 'node:assert/strict';
import {createReactionChecks,REACTION_CHECK_SOURCES as sources} from '../scripts/reaction-checks.mjs';
import {MODULE_ID as ID} from '../scripts/rules.mjs';

function update(changes){
 for(const [path,value] of Object.entries(changes)){
  const keys=path.split('.');let at=this;
  for(const key of keys.slice(0,-1))at=at[key]??={};
  at[keys.at(-1)]=structuredClone(value);
 }
 return this;
}
function fixture(kind,choose,runNative){
 const gm={id:'gm',active:true,isGM:true},player={id:'p',active:true};
 const users=Object.assign(new Map([[gm.id,gm],[player.id,player]]),{activeGM:gm});
 const game={user:gm,users,actors:new Map(),scenes:new Map(),messages:new Map(),time:{worldTime:60},modules:new Map(),pf2e:{Check:{renderReroll:async r=>String(r.total)},Modifier:class{constructor(data){Object.assign(this,data)}},CheckModifier:class{constructor(slug,base,extra){this.slug=slug;this.modifiers=[...base.modifiers,...extra]}}}};
 const actor=(id,type)=>({id,uuid:'Actor.'+id,name:id,type,flags:{},items:new Map(),canAct:true,testUserPermission:()=>true,hasCondition:()=>false,isAllyOf:()=>false,system:{details:{languages:{value:[]}}},getStatistic:stat=>stat==='will'?{dc:{value:23}}:{check:{roll(){}}},update,async createEmbeddedDocuments(_kind,items){for(const data of items){const item={...data,id:'item-'+this.items.size,actor:this,update};this.items.set(item.id,item);}}});
 const hero=actor('roller','character'),npc=actor('target','npc');game.actors.set(hero.id,hero);game.actors.set(npc.id,npc);
 const scene={id:'scene',tokens:new Map()},token=(subject,id)=>({id,uuid:'Scene.scene.Token.'+id,documentName:'Token',actor:subject,parent:scene,object:{center:{x:0,y:0},checkCollision:()=>false}});
 const origin=token(hero,'origin'),target=token(npc,'target');scene.tokens.set(origin.id,origin);scene.tokens.set(target.id,target);game.scenes.set(scene.id,scene);
 const item={id:kind,uuid:hero.uuid+'.Item.'+kind,actor:hero,type:kind==='pointed'?'action':'feat',sourceId:sources[kind],flags:{},system:{frequency:{value:1,max:1}},update,async toMessage(){const card={id:'paid',flags:{},speaker:{actor:hero.id},update};game.messages.set(card.id,card);return card;}};
 hero.items.set(item.id,item);
 const docs=new Map([hero,npc,item,origin,target].map(d=>[d.uuid,d]));
 docs.set(sources.pointedEffect,{toObject:()=>({type:'effect',system:{rules:[{key:'TokenMark',slug:'pointed-question'},{key:'FlatModifier',predicate:['action:lie','origin:mark:pointed-question']},{key:'EphemeralEffect'},{key:'ChoiceSet',flag:'pointedQuestion'}]}})});
 const calls=[],hooks=new Map(),Hooks={on(name,fn){const list=hooks.get(name)??[];list.push(fn);hooks.set(name,list);return fn;},off(name,fn){hooks.set(name,(hooks.get(name)??[]).filter(v=>v!==fn));}};
 const api=createReactionChecks({game,choose:async request=>{calls.push(request);return choose(request);},fromUuid:async id=>docs.get(id),runNative});
 let wrapped;api.register({Hooks,libWrapper:{register(_id,path,fn){if(path==='game.pf2e.Check.roll')wrapped=fn;},unregister(){}}});
 return {game,gm,player,hero,npc,item,origin,target,api,calls,wrapped,emit:(name,...args)=>Promise.all((hooks.get(name)??[]).map(fn=>fn(...args)))};
}

for(const witnesses of ['none','visible'])test('the GM can include or exclude a sole Squawk witness: '+witnesses,async()=>{
 const f=fixture('squawk',r=>r.choices.some(c=>c.value==='squawk')?'squawk':witnesses);
 const selected=await f.api.decideCheckReaction({actorUuid:f.hero.uuid,tokenUuid:f.origin.uuid,targetUuid:f.target.uuid,nonce:'squawk-witness',type:'skill-check',degree:0,domains:['diplomacy']},f.player);
 assert.equal(selected,'squawk');assert.equal(f.calls.length,2);assert.equal(f.calls[1].user,f.gm);
 assert.equal(f.npc.items.size,witnesses==='none'?0:1);
 if(witnesses==='visible')assert.equal([...f.npc.items.values()][0].flags[ID].reactionChecks.expiresAt,86460);
});

for(const accept of [true,false])test('off-map Pointed Question with temporary communication, GM confirmation '+accept,async t=>{
 const rolls=[],summaries=[];
 const f=fixture('pointed',r=>r.prompt?.includes('选择交谈')?'Actor.target':accept?'yes':'no',async(ctx,request)=>{rolls.push({ctx,request});return {status:'rolled',check:{id:'question',rolls:[{total:31,options:{degreeOfSuccess:2}}]}};});
 const old=globalThis.ChatMessage;globalThis.ChatMessage={getSpeaker:()=>({actor:f.hero.id}),create:async data=>summaries.push(data)};t.after(()=>globalThis.ChatMessage=old);
 const message={id:'use',speaker:{actor:f.hero.id},flags:{[ID]:{usageInput:{targetUuids:[]}}}};
 const ctx={actor:f.hero,item:f.item,message,user:f.player,action:f.api.resolveAction(f.item)};
 const result=await f.api.executeUsage(ctx);
 if(!accept){assert.equal(result.status,'cancelled');assert.match(result.result,/取消/);assert.equal(rolls.length,0);assert.equal(f.npc.items.size,0);return;}
 assert.match(result,/完成/);assert.equal(rolls.length,1);assert.deepEqual(rolls[0].request.dc,{value:23,visible:false});
 assert.equal(rolls[0].ctx.user,f.player);assert.equal(rolls[0].request.targetUuid,undefined);assert.equal(rolls[0].request.tokenUuid,undefined);
 assert.deepEqual(summaries[0].whisper,['gm']);assert.equal(f.npc.items.size,1);
 const immunity=[...f.npc.items.values()][0],benefit=[...f.hero.items.values()].find(i=>i.type==='effect');
 assert.equal(immunity.flags[ID].reactionChecks.expiresAt,3660);
 const option=immunity.system.rules[0].option.replace('self:','');
 assert.ok(benefit.system.rules.find(r=>r.key==='FlatModifier').predicate.includes('origin:'+option));
 assert.ok(benefit.system.rules.find(r=>r.key==='EphemeralEffect').predicate.includes('target:'+option));
 assert.equal(benefit.flags.system.rulesSelections.pointedQuestion,2);assert.equal(benefit.system.context.target.token,null);
 assert.match(await f.api.executeUsage(ctx),/已处理/);assert.equal(rolls.length,1);
});

for(const accept of [true,false])test('Clock charges on native submit and returns one final result, submit '+accept,async t=>{
 const f=fixture('clock',()=> 'clock'),callbacks=[],published=[];
 const old=globalThis.ChatMessage;globalThis.ChatMessage={create:async data=>{published.push(data);return {id:'final',...data}}};t.after(()=>globalThis.ChatMessage=old);
 const roll=(total,degree)=>({total,isRerollable:true,options:{degreeOfSuccess:degree},toJSON(){return {total,options:this.options}}});
 const first=roll(5,1),second=roll(3,0);let dice=0;
 const native=async(check,ctx,event,callback)=>{
  if(ctx.isReroll){
   assert.equal(f.item.system.frequency.value,1);assert.equal(f.hero.flags[ID],undefined);
   const approved=new Promise(resolve=>{const dialog={context:ctx,resolve,close(){}};f.emit('renderCheckModifiersDialog',dialog).then(()=>dialog.resolve(accept));});
   if(!await approved)return null;
   assert.equal(f.item.system.frequency.value,0);assert.equal(check.modifiers.at(-1).modifier,1);
  }
  dice++;
  const r=ctx.isReroll?second:first,outcome=ctx.isReroll?'criticalFailure':'failure';
  const data={user:f.gm.id,speaker:{actor:f.hero.id},rolls:[r.toJSON()],flags:{pf2e:{context:{type:ctx.type,outcome,options:[...ctx.options],isReroll:!!ctx.isReroll}}}};
  await callback(r,outcome,{toObject:()=>structuredClone(data),flags:data.flags},event);return r;
 };
 const result=await f.wrapped(native,{slug:'will',modifiers:[]},{actor:f.hero,type:'saving-throw',domains:['will'],options:new Set()},null,(...args)=>callbacks.push(args));
 assert.equal(result,accept?second:first);assert.equal(callbacks.length,1);assert.equal(callbacks[0][0],result);assert.equal(published.length,1);
 assert.equal(dice,accept?2:1);assert.equal(f.item.system.frequency.value,accept?0:1);assert.equal(f.game.messages.has('paid'),accept);
 assert.equal(published[0].flags[ID]?.reactionChecks?.reaction,accept?'clock':undefined);
 assert.match(f.calls[0].choices[0].label,/提交.*消耗/);
});

for(const stop of ['flat','diplomacy'])test('Pointed Question cancellation at '+stop+' only records a submitted hearing check',async()=>{
 const requests=[];
 const f=fixture('pointed',r=>r.prompt?.includes('选择交谈')?'Actor.target':'yes',async(_ctx,request,_native,commit)=>{
  requests.push(request.type);
  if(request.type==='flat'&&stop==='diplomacy'){await commit();return {status:'rolled',check:{rolls:[{total:9}]}};}
  return {status:'cancelled'};
 });
 f.hero.hasCondition=slug=>slug==='deafened';
 const ctx={actor:f.hero,item:f.item,message:{id:'question-use',speaker:{actor:f.hero.id},flags:{}},user:f.player,action:f.api.resolveAction(f.item)};
 assert.equal(f.api.requiresActualUse(f.item),true);
 assert.equal((await f.api.executeUsage(ctx)).status,'cancelled');assert.equal(f.npc.items.size,0);
 if(stop==='flat'){assert.deepEqual(requests,['flat']);assert.equal(f.hero.flags[ID],undefined);}
 else{assert.deepEqual(requests,['flat','check']);assert.match(await f.api.executeUsage(ctx),/已处理/);assert.deepEqual(requests,['flat','check']);}
});
