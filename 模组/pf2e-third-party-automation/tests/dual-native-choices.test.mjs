import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createDualStrikeAutomation} from '../scripts/dual-strike-automation.mjs';
import {DOUBLE_SLICE,TWIN_TAKEDOWN,dualStrikeRollParameters,prepareDualStrikeRoller} from '../scripts/dual-strike-roll.mjs';
import {showDualStrikeSetup} from '../scripts/dual-strike-setup.mjs';

const ID='pf2e-third-party-automation';
const sourceRule={key:'RollOption',option:'double-slice-second',value:true,toggleable:true};
const weapon=id=>({id,uuid:`Actor.pc.Item.${id}`,name:id,type:'weapon',isMelee:true,system:{traits:{value:[]},equipped:{carryType:'held',handsHeld:1}}});
const assign=(doc,changes)=>{for(const [key,value]of Object.entries(changes)){const path=key.split('.');let at=doc;for(const p of path.slice(0,-1))at=at[p]??={};at[path.at(-1)]=value;}return doc;};

test('the manual sheet toggle stays on while an activity gets one native modifier on its non-agile second Strike',()=>{
 const feat={id:'feat',sourceId:DOUBLE_SLICE,system:{rules:[sourceRule]}},raw={_id:'feat',system:{rules:[sourceRule]}};
 const actor={items:[feat],_source:{items:[raw]},clone:(data,opts)=>({...data,opts})};
 const request={type:'attack',dualStrikeMode:'double-slice',flags:{dualStrikeAttack:{index:0}}},strike={type:'strike',item:weapon('sword')};
 class Modifier{constructor(data){Object.assign(this,data);}}
 const game={pf2e:{Modifier}};
 assert.deepEqual(prepareDualStrikeRoller(actor,request).items[0].system.rules,[{...sourceRule,value:false}]);
 assert.equal(raw.system.rules[0].value,true);assert.equal(prepareDualStrikeRoller(actor,{}),actor);
 assert.deepEqual(dualStrikeRollParameters(game,strike,request),{});
 request.flags.dualStrikeAttack.index=1;
 const [penalty]=dualStrikeRollParameters(game,strike,request).modifiers;assert(penalty instanceof Modifier);assert.equal(penalty.modifier,-2);assert.equal(penalty.type,'untyped');
 strike.item.system.traits.value=['agile'];assert.deepEqual(dualStrikeRollParameters(game,strike,request),{});
 strike.item.system.traits.value=[];request.dualStrikeMode='twin-takedown';
 assert.deepEqual(dualStrikeRollParameters(game,strike,request),{});assert.equal(prepareDualStrikeRoller(actor,request),actor);
});

test('the published PF2e CheckModifier applies the per-use penalty and tests contextual agile normally',()=>{
 const bundle=readFileSync(process.env.PF2E_NATIVE_861_BUNDLE??'C:/Users/Taka/Desktop/fvtt/work/bob2-tpa-gap-research-20261101/snapshot/system/pf2e.mjs','utf8');
 const section=(start,end)=>{const a=bundle.indexOf(start),b=bundle.indexOf(end,a);assert(a>=0&&b>a);return bundle.slice(a,b);};
 const pred=section('Wn = class Predicate',', AutomaticBonusProgression$1 =');
 const classes=section('var jc =','function createAttributeModifier')+section('var HIGHER_BONUS =',', Mc = class DamageDicePF2e');
 const {Modifier,CheckModifier}=Function('M','_loc','sluggify','setHasElement','foundry','j','objectHasKey','CONFIG','o',
  `let ${pred};${classes};return {Modifier:Y,CheckModifier}`)(x=>!!x&&typeof x==='object'&&!Array.isArray(x),s=>s,s=>s,(s,x)=>s.has(x),{utils:{deepClone:structuredClone}},v=>[...new Set(v)],Object.hasOwn,{PF2E:{damageTypes:{}}},v=>v!=null);
 const request={type:'attack',dualStrikeMode:'double-slice',flags:{dualStrikeAttack:{index:1}}};
 const {modifiers}=dualStrikeRollParameters({pf2e:{Modifier}},{type:'strike',item:weapon('sword')},request);
 const check=new CheckModifier('strike',{modifiers:[]},modifiers);
 check.calculateTotal(new Set(['action:double-slice']));assert.equal(check.totalModifier,-2);
 check.calculateTotal(new Set(['action:double-slice','item:trait:agile']));assert.equal(check.totalModifier,0);
});

test('the setup dialog collects both weapons and the starting MAP in one submission',async t=>{
 const previous=globalThis.foundry;t.after(()=>{globalThis.foundry=previous;});
 let dialog;globalThis.foundry={applications:{api:{DialogV2:{wait:opts=>(dialog=opts,'opened')}}}};
 assert.equal(await showDualStrikeSetup({twin:true,weapons:[{value:'a',label:'<a>'},{value:'b',label:'B'}]}),'opened');
 assert.match(dialog.content,/&lt;a&gt;/);assert.match(dialog.content,/name="first"/);assert.match(dialog.content,/name="second"/);assert.match(dialog.content,/name="map"/);
 assert.match(dialog.content,/本回合第几次攻击<select name="map"><option value="0">第 1 次（无减值）<\/option><option value="1">第 2 次（MAP -5，灵巧 -4）<\/option><option value="2">第 3 次及以后（MAP -10，灵巧 -8）<\/option><\/select>/);
 const form={elements:{first:{value:'b'},second:{value:'a'},map:{value:'2'}}};
 assert.deepEqual(dialog.buttons[0].callback(null,{form}),{first:'b',second:'a',map:2});
});

class DamageRoll{
 static fromData(data){const roll=new DamageRoll();roll.data=structuredClone(data);return roll;}
 static withPrecision(base,precision){
  const term=(number,flavor)=>({class:'NumericTerm',number,evaluated:true,options:flavor?{flavor}:{}});
  const total=base+precision;
  return this.fromData({total,options:{},terms:[{class:'InstancePool',rolls:[{total,terms:[{class:'ArithmeticExpression',options:{},operands:[term(base),term(precision,'precision')]}]}],results:[{result:total}]}]});
 }
 get total(){return this.data.total;}
 get instances(){return this.data.terms[0].rolls.map(instance=>({head:instance.terms[0],total:instance.total,type:'slashing',componentTotal:key=>instance.terms[0].operands.filter(term=>term.options.flavor===key).reduce((n,t)=>n+t.number,0)}));}
 get options(){return this.data.options;}
 toJSON(){return structuredClone(this.data);}
 toMessage(data){return {...data,rolls:[this.toJSON()]};}
}
function fixture(t,{outcomes=['success','success'],twin=false,choice=()=>null,afterDamage=()=>{},setup:select=()=>({first:'a',second:'b',map:1})}={}){
 const previous=globalThis.CONFIG;t.after(()=>{globalThis.CONFIG=previous;});
 const gm={id:'gm',isGM:true},user={id:'owner'},outsider={id:'other'};
 const users=new Map([gm,user,outsider].map(u=>[u.id,u]));users.activeGM=gm;
 const game={user:gm,users,system:{id:'pf2e'},messages:new Map(),scenes:new Map(),modules:new Map([['pf2e-toolbelt',{active:true}]]),settings:{get:()=>undefined}};
 const actor={id:'pc',uuid:'Actor.pc',signature:'hunter',flags:{},items:[],testUserPermission:u=>u===gm||u===user,update:async changes=>assign(actor,changes),system:{actions:[]}};
 const item={id:'feat',uuid:'Actor.pc.Item.feat',actor,type:'feat',sourceId:twin?TWIN_TAKEDOWN:DOUBLE_SLICE,system:{rules:[]}};actor.items.push(item);
 const weapons=['a','b'].map(weapon);actor.system.actions=weapons.map(item=>({type:'strike',item}));actor.items.push(...weapons);
 const scene={id:'s',tokens:new Map()},prey={uuid:'Actor.target',getRollOptions:()=>['self:prey:hunter']};
 const token=(id,actor)=>{const doc={id,actor,parent:scene,documentName:'Token',uuid:`Scene.s.Token.${id}`,object:{}};scene.tokens.set(id,doc);return doc;};
 const origin=token('source',actor),target=token('target',prey);game.scenes.set('s',scene);actor.getActiveTokens=()=>[origin];
 let count=0;const calls=[];
 class Message{
  constructor(data){Object.assign(this,data);this.rolls=(data.rolls??[]).map(r=>r instanceof DamageRoll?r:DamageRoll.fromData(r));}
  toObject(){return {...this,rolls:this.rolls.map(r=>r.toJSON()),flags:structuredClone(this.flags)};}
  update(changes){return assign(this,changes);}
  static async create(data){const doc=new Message({author:gm.id,...data,id:`message-${++count}`});game.messages.set(doc.id,doc);return doc;}
 }
 globalThis.CONFIG={Dice:{rolls:[DamageRoll]},ChatMessage:{documentClass:Message}};
 game.toolbelt={api:{betterChat:{mergeDamageMessages:async(a,b)=>new Message({flags:{},rolls:[DamageRoll.withPrecision(a.rolls[0].total+b.rolls[0].total,0)]})}}};
 const message=new Message({id:'use',author:user,speaker:{actor:'pc'},flags:{[ID]:{usageInput:{targetUuids:[target.uuid]},usage:{status:'pending'}}}});game.messages.set(message.id,message);
 const docs=[actor,item,origin,target],fromUuid=async uuid=>docs.find(doc=>doc.uuid===uuid);
 const nativeOperations={register(){},async run(ctx,req){
  calls.push({type:req.type,weapon:req.weaponId,map:req.map,preflight:req.automaticFlatChecks});
  if(req.type==='attack'){
   const check=await Message.create({author:user.id,speaker:{actor:'pc'},flags:{[ID]:req.flags,pf2e:{origin:{actor:actor.uuid,uuid:weapons.find(w=>w.id===req.weaponId).uuid},context:{type:'attack-roll',outcome:outcomes[req.flags.dualStrikeAttack.index],options:req.options}}}});
   return {status:'rolled',messageId:check.id};
  }
  afterDamage({weapons,prey,request:req});
  return {status:'rolled',nativeRoll:DamageRoll.withPrecision(10,req.weaponId==='a'?3:5),privacy:{blind:true,whisper:['gm'],messageMode:'blind'},context:{options:[]}};
 }};
 const create=()=>createDualStrikeAutomation({game,fromUuid,nativeOperations,chooseSetup:select,choose:choice});
 const provider=create(),use=()=>provider.executeUsage({actor,item,message,user,action:provider.resolveAction(item)});
 const damage=()=>Array.from(game.messages.values()).filter(m=>m.flags?.[ID]?.dualStrike);
 return {use,create,game,user,gm,outsider,actor,item,message,damage,calls,weapons};
}

test('closing precision after both hits saves the private rolls; original card resumes once across a reload',async t=>{
 let keep=false;const f=fixture(t,{choice:({choices})=>keep?choices[1].value:null});
 const waiting=await f.use();assert.equal(waiting.status,'waiting');assert.deepEqual(f.calls.map(c=>[c.type,c.map]),[['attack',1],['damage',1],['attack',1],['damage',1]]);
 assert.equal(f.damage().length,0);
 const pointer=f.message.flags[ID].dualStrikePrecision;assert.deepEqual(Object.keys(pointer).sort(),['receiptId','status']);
 const receipt=f.game.messages.get(pointer.receiptId);assert(receipt.blind);assert.deepEqual(receipt.whisper,['gm']);assert.deepEqual(receipt.rolls,[]);
 const reopened=f.create();await assert.rejects(reopened.resumePrecision(f.message.id,f.outsider),/原操作者/);
 keep=true;await Promise.all([reopened.resumePrecision(f.message.id,f.user),reopened.resumePrecision(f.message.id,f.gm)]);
 assert.equal(f.calls.length,4);assert.equal(f.damage().length,1);
 const [card]=f.damage();assert.equal(card.rolls[0].total,25);assert.equal(card.blind,true);assert.deepEqual(card.whisper,['gm']);
 assert.equal(card.flags.pf2e.context.target.token,'Scene.s.Token.target');assert.equal(f.message.flags[ID].dualStrikePrecision.status,'done');
 assert.deepEqual(receipt.flags[ID].dualStrikePrecisionSnapshot.hits.map(h=>h.roll.total),[13,15]);
});

test('a kept reroll blocks the old precision merge without rolling or publishing',async t=>{
 const f=fixture(t);await f.use();
 const receipt=f.game.messages.get(f.message.flags[ID].dualStrikePrecision.receiptId),oldId=receipt.flags[ID].dualStrikePrecisionSnapshot.hits[1].attackId;
 f.message.flags[ID].activityResultChecks={[oldId]:'replacement'};
 await assert.rejects(f.create().resumePrecision(f.message.id,f.gm),/检定已改变/);
 assert.equal(f.calls.length,4);assert.equal(f.damage().length,0);
});

test('unwielding between Strikes or losing your hunted prey prevents the second attack',async t=>{
 for(const losePrey of [false,true]){
  const f=fixture(t,{twin:losePrey,afterDamage:({weapons,prey})=>{if(losePrey)prey.getRollOptions=()=>['self:prey:someone-else'];else weapons[1].system.equipped.carryType='stowed';}});
  await assert.rejects(f.use(),/猎杀目标|单手持用/);assert.deepEqual(f.calls.map(c=>c.type),['attack','damage']);
 }
});

test('invalid or cancelled setup spends no attack',async t=>{
 for(const answer of [false,{first:'a',second:'a',map:1},{first:'c',second:'b',map:1},{first:'a',second:'b',map:3}]){
  const f=fixture(t,{setup:()=>answer});if(!answer)assert.equal((await f.use()).status,'cancelled');else await assert.rejects(f.use(),/无效/);
  assert.equal(f.calls.length,0);assert.equal(f.actor.flags[ID]?.dualStrikeUses,undefined);
 }
});
test('one hit publishes its native damage without Toolbelt',async t=>{
 const f=fixture(t,{outcomes:['failure','success']});f.game.modules.delete('pf2e-toolbelt');await f.use();
 const [card]=f.damage();assert.equal(card.rolls[0].total,15);assert.equal(card.flags.pf2e.origin.uuid,f.weapons[1].uuid);
 assert.equal(card.flags[ID].dualStrike.manualParts,undefined);
});
for(const unavailable of ['absent','merge failed'])test(`two hits retain one private GM settlement with precision applied once when Toolbelt is ${unavailable}`,async t=>{
 const f=fixture(t,{choice:({choices})=>choices[0].value});
 if(unavailable==='absent')f.game.modules.delete('pf2e-toolbelt');else f.game.toolbelt.api.betterChat.mergeDamageMessages=async()=>{throw Error('merge failed');};
 const result=await f.use();assert.equal(result.status,'waiting');assert.equal(f.damage().length,1);
 const [card]=f.damage();assert.deepEqual(card.rolls,[]);assert.deepEqual(card.whisper,['gm']);assert.equal(card.blind,true);
 assert.deepEqual(card.flags[ID].dualStrike.manualParts.map(p=>[p.weaponUuid,p.roll.total]),[[f.weapons[0].uuid,13],[f.weapons[1].uuid,10]]);
 await f.create().resumePrecision(f.message.id,f.gm);assert.equal(f.damage().length,1);assert.equal(f.calls.length,4);
});
