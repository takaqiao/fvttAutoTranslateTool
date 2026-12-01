import test from 'node:test';
import assert from 'node:assert/strict';
import {createEatFortune,EAT_FORTUNE_SOURCES as S,withEatStrikeFrame} from '../scripts/eat-fortune.mjs';
import {createReactionChecks} from '../scripts/reaction-checks.mjs';
const M='pf2e-third-party-automation';
const patch=async function(changes){for(const[path,value]of Object.entries(changes)){let at=this;const keys=path.split('.');for(const key of keys.slice(0,-1))at=at[key]??={};at[keys.at(-1)]=value;}return this;};
function fixture({feet=60,hidden=false,accept=()=> 'eat'}={}){
 const gm={id:'gm',isGM:true,active:true},player={id:'player',active:true},users=new Map([[gm.id,gm],[player.id,player]]);users.activeGM=gm;
 const actor={id:'reactor',uuid:'Actor.reactor',items:new Map(),flags:{},canAct:true,testUserPermission:u=>u===player||u===gm,update:patch};
 const source={id:'source',uuid:'Actor.source',name:'Secret actor',items:new Map(),testUserPermission:u=>u===gm,flags:{[M]:{reactionChecks:{reactions:[{kind:'clock',nonce:'paid-clock',state:'claimed',checkId:'clock-card'}]}}}};
 const item={id:'eat',uuid:`${actor.uuid}.Item.eat`,actor,type:'feat',sourceId:S.eat,system:{frequency:{value:1}},update:patch,toMessage:async()=>{const card={id:'eat-card',flags:{},update:patch};game.messages.set(card.id,card);return card}};actor.items.set(item.id,item);
 const clock={id:'clock',uuid:`${source.uuid}.Item.clock`,actor:source,type:'feat',sourceId:S.clock};source.items.set(clock.id,clock);
 const scene={id:'scene',tokens:new Map()},make=a=>({id:a.id,uuid:`Scene.scene.Token.${a.id}`,documentName:'Token',actor:a,parent:scene,name:'Secret monster',playersCanSeeName:false,object:{distanceTo:()=>feet}});
 const origin=make(source),reactor=make(actor);scene.tokens.set(origin.id,origin);scene.tokens.set(reactor.id,reactor);
 origin.hidden=hidden;
 const game={user:gm,users,actors:new Map([[actor.id,actor],[source.id,source]]),scenes:new Map([[scene.id,scene]]),messages:new Map([['clock-card',{id:'clock-card',item:clock,flags:{[M]:{reactionChecks:{kind:'reaction-use',nonce:'paid-clock'}}}}]]),time:{worldTime:100},pf2e:{settings:{tokens:{nameVisibility:true}}}};
 const docs=new Map([actor,source,item,clock,origin,reactor].map(d=>[d.uuid,d])),prompts=[];
 const hooks=new Map(),provider=createEatFortune({game,fromUuid:async uuid=>docs.get(uuid),choose:async request=>{prompts.push(request);return accept(origin)}});provider.register({Hooks:{on:(name,fn)=>hooks.set(name,fn),off(){}}});
 const payload={nonce:'reaction-one',kind:'clock',clockNonce:'paid-clock',sourceItemUuid:clock.uuid,sourceActorUuid:source.uuid,sourceTokenUuid:origin.uuid,rollerActorUuid:source.uuid,rollerTokenUuid:origin.uuid,effectType:'fortune',type:'saving-throw',options:[]};
 return {actor,item,source,clock,origin,reactor,player,prompts,game,hooks,provider,docs,run:(overrides={})=>provider.decide({...payload,...overrides},gm)};
}
test('Eat Fortune includes 60 feet and conceals a protected token name from the reactor',async()=>{
 const {actor,item,player,prompts,run}=fixture(),result=await run();
 assert.equal(result.reactorActorUuid,actor.uuid);assert.equal(item.system.frequency.value,0);assert.equal(prompts.length,1);assert.equal(prompts[0].user,player);assert.equal(prompts[0].title,'吞噬福祸');assert.doesNotMatch(prompts[0].prompt,/Secret/);assert.equal(prompts[0].choices.at(-1).value,'decline');
});
for(const [label,config,overrides] of [
 ['beyond 60 feet',{feet:65}],['unknown distance',{feet:NaN}],['hidden source',{hidden:true}],
 ['missing source token',{}, {sourceTokenUuid:null}],['missing roller token',{}, {rollerTokenUuid:'removed'}],['secret check',{}, {options:['secret']}],
])test(`Eat Fortune hides its prompt for ${label} and leaves resources intact`,async()=>{
 const f=fixture(config);assert.equal(await f.run(overrides),null);assert.equal(f.prompts.length,0);assert.equal(f.item.system.frequency.value,1);assert.deepEqual(f.actor.flags,{});
});
test('closing the Eat Fortune offer spends nothing and leaves no claim',async()=>{
 const f=fixture({accept:()=>null});
 assert.equal(await f.run(),null);assert.equal(f.prompts.length,1);assert.equal(f.prompts[0].cancel,'decline');assert.equal(f.item.system.frequency.value,1);assert.deepEqual(f.actor.flags,{});
});
test('movement after choosing Eat Fortune cancels payment and its durable claim',async()=>{
 const f=fixture({accept:origin=>{origin.object.distanceTo=()=>65;return 'eat';}});
 assert.equal(await f.run(),null);assert.equal(f.prompts.length,1);assert.equal(f.item.system.frequency.value,1);assert.deepEqual(f.actor.flags,{});
});
test('a linked reactor with two tokens gets one choice from its in-range token',async()=>{
 const f=fixture(),scene=f.origin.parent,far=scene.tokens.get(f.actor.id),near={...far,id:'near',uuid:'Scene.scene.Token.near',object:{}};
 scene.tokens.set(near.id,near);f.origin.object.distanceTo=target=>target===near.object?60:65;
 const proof=await f.run();assert.equal(proof.reactorTokenUuid,near.uuid);assert.equal(f.prompts.length,1);assert.equal(f.item.system.frequency.value,0);
});
for(const modifiers of [{ctrlKey:true},{metaKey:true}])test(`a private fast roll (${Object.keys(modifiers)[0]}) never announces Assurance`,async()=>{
 const f=fixture();f.clock.sourceId=S.assurance;
 const rule={item:f.clock,key:'SubstituteRoll',selector:'saving-throw',slug:'assurance',value:10,effectType:'fortune',required:true,resolveInjectedProperties:value=>value,resolveValue:value=>value};f.source.rules=[rule];
 const context={actor:f.source,token:f.origin,type:'saving-throw',options:new Set(),domains:['saving-throw'],substitutions:[{slug:'assurance',value:10,effectType:'fortune',required:true,selected:true}]};
 const event={ctrlKey:false,metaKey:false,shiftKey:false,...modifiers};
 assert.equal(await f.provider.interceptCheck(()=>17,{modifiers:[]},context,event),17);assert.equal(f.prompts.length,0);assert.equal(f.item.system.frequency.value,1);
});
test('two native rules matching one substitution leave the original check to the GM without asking either owner',async()=>{
 const f=fixture(),first=f.clock,second={...first,id:'second',uuid:f.source.uuid+'.Item.second'};
 first.sourceId=second.sourceId=S.assurance;f.source.items.set(second.id,second);
 const rule=item=>({item,key:'SubstituteRoll',selector:'saving-throw',slug:'assurance',value:10,effectType:'fortune',required:true,resolveInjectedProperties:v=>v,resolveValue:v=>v});
 f.source.rules=[rule(first),rule(second)];
 const context={actor:f.source,token:f.origin,type:'saving-throw',options:new Set(),domains:['saving-throw'],substitutions:[{slug:'assurance',value:10,effectType:'fortune',required:true,selected:true}]};
 assert.equal(await f.provider.interceptCheck(()=>20,{modifiers:[]},context),20);assert.equal(f.prompts.length,0);assert.equal(f.item.system.frequency.value,1);
});
test('only the GM receives the manual ruling on a fortune card; opening the actor sheet cannot pay',()=>{
 const f=fixture(),nodes=[],doc={createElement(tag){const node={tag,dataset:{},append(){},addEventListener(_name,fn){this.click=fn;}};nodes.push(node);return node;}},content={ownerDocument:doc,append(){}};
 const root={querySelector:selector=>selector==='.message-content'?content:null},card={isCheckRoll:true,flags:{pf2e:{context:{type:'skill-check',options:['fortune']}}}};
 const render=f.hooks.get('renderChatMessageHTML');let opened=0;f.actor.sheet={render:()=>opened++};
 render(card,root);assert.equal(nodes[0].tag,'details');nodes.find(n=>n.tag==='button').click();assert.equal(opened,1);assert.equal(f.item.system.frequency.value,1);assert.deepEqual(f.actor.flags,{});
 nodes.length=0;f.game.user=f.player;render(card,root);assert.deepEqual(nodes,[]);
});

test('a disrupted Devise attack consumes its source once and rebuilds the unpublished strike without rolling its probe',async()=>{
 const f=fixture(),{source,clock:devise,origin,reactor,game}=f;
 Object.assign(devise,{sourceId:S.devise,type:'effect',system:{context:{origin:{actor:source.uuid,token:origin.uuid}}}});
 const rule={item:devise,key:'SubstituteRoll',selector:'strike-attack-roll',slug:'devise',value:12,effectType:'fortune',required:true,resolveInjectedProperties:v=>v,resolveValue:v=>v};
 source.rules=[rule];source._source={items:[{_id:devise.id}]};
 let deleted=0,probes=0,rolls=0,prompts=0,wrapped;
 const weapon={id:'weapon',isMelee:true,isThrown:false},context={actor:source,token:origin,target:{actor:reactor.actor,token:reactor},item:weapon,type:'attack-roll',action:'strike',domains:['strike-attack-roll'],substitutions:[{slug:'devise',value:12,effectType:'fortune',required:true,selected:true}]};
 const provider=createReactionChecks({game,choose:async()=>{prompts++;return 'eat';},fromUuid:async uuid=>f.docs.get(uuid)});
 provider.register({Hooks:{on(){},off(){}},libWrapper:{register(_id,_name,fn){wrapped=fn;},unregister(){}}});
 const check={modifiers:[],calculateTotal(){}},variant={},strike={item:weapon,variants:[variant]};
 source.deleteEmbeddedDocuments=async(_type,ids)=>{assert.deepEqual(ids,[devise.id]);source.items.delete(devise.id);deleted++;return [devise];};
 source.clone=({items})=>{
  assert.deepEqual(items,[]);
  const clone={uuid:source.uuid,id:source.id,system:{actions:[{item:weapon,variants:[{roll:params=>{
   probes++;assert.equal(params.createMessage,false);
   return wrapped(()=>assert.fail('an internal preparation probe must never throw a die'),check,{...context,actor:clone,createMessage:false,options:params.options});
  }}]}]}};
  return clone;
 };
 const options=new Set(['target:mark:devise-a-stratagem','devise-a-stratagem:attack']);
 await withEatStrikeFrame({actor:source,strike,variant,params:{options}},params=>wrapped((_check,ctx)=>{
  rolls++;assert.equal(ctx.options.has('fortune'),true);assert.equal(ctx.options.has('misfortune'),true);assert.equal(ctx.options.has('devise-a-stratagem:attack'),false);
 },check,{...context,options:params.options}));
 assert.equal(probes,1);assert.equal(rolls,1);assert.equal(prompts,1);assert.equal(deleted,1);assert.equal(f.item.system.frequency.value,0);
});
