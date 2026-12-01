import test from 'node:test';
import assert from 'node:assert/strict';
import {createAvShieldSettlement} from '../scripts/av-shield-settlement.mjs';
import {SerialActions} from '../scripts/runtime.mjs';
import {MODULE_ID as ID} from '../scripts/rules.mjs';

function fixture(){
 const gm={id:'gm',isGM:true},player={id:'owner'},stranger={id:'other'};
 const users=Object.assign(new Map([gm,player,stranger].map(u=>[u.id,u])),{activeGM:gm});
 const game={users,user:gm,time:{worldTime:100},messages:new Map(),i18n:{localize:k=>({
  'PF2E.Actor.ApplyDamage.DamagedForN':'{actor} takes {hpDamage} damage.',
  'PF2E.Actor.ApplyDamage.ShieldAbsorbsAll':'{actor} blocks all {absorbedDamage} damage.'
 }[k]??k)}};
 let created=0,lostCreate=false,failDelete=false;
 const actor={id:'pc',uuid:'Actor.pc',name:'护盾持有者',items:new Map(),flags:{},attributes:{shield:{itemId:'shield',raised:true}},
  testUserPermission:user=>user===gm||user===player,
  async update(changes){
   for(const [path,value]of Object.entries(changes)){const keys=path.split('.');let node=this;
    for(const key of keys.slice(0,-1))node=node[key]??={};if(keys.at(-1).startsWith('-='))delete node[keys.at(-1).slice(2)];else node[keys.at(-1)]=value;}
  },
  async createEmbeddedDocuments(_type,[data]){
   created++;const item={...data,id:'immunity'+created};item.system.start.value=game.time.worldTime;this.items.set(item.id,item);
   if(lostCreate){lostCreate=false;throw Error('creation reply lost');}return [item];
  },
  async deleteEmbeddedDocuments(_type,ids){
   if(failDelete){failDelete=false;throw Error('delete failed');}
   for(const id of ids)this.items.delete(id);
  },
  applyDamage(){throw Error('settlement must never apply damage');}
 };
 const token={id:'t',documentName:'Token',name:'PC',uuid:'Scene.s.Token.t',actor},effect={id:'shield',uuid:actor.uuid+'.Item.shield',flags:{[ID]:{av:{kind:'shield',castMessageId:'cast'}}}};
 game.actors=new Map([[actor.id,actor]]);game.scenes=new Map([['s',{tokens:new Map([[token.id,token]])}]]);
 actor.items.set(effect.id,effect);
 const damage={formula:'2d8',total:11,instances:[{type:'slashing',total:11}]};
 const source={id:'damage',isDamageRoll:true,isContentVisible:true,whisper:[],blind:false,author:gm,rolls:[damage],flags:{pf2e:{context:{type:'damage-roll',target:{actor:actor.uuid,token:token.uuid}}}}};
 game.messages.set(source.id,source);
 const docs=new Map([actor,token,effect].map(d=>[d.uuid,d])),params={damage,token,shieldBlockRequest:true,rollOptions:new Set([ID+':source:damage:0'])};
 const hooks=new Map(),rpc=new Map(),errors=[];let remoteLive,uuidReads=0;
 function build(){
  const p=createAvShieldSettlement({game,fromUuid:async id=>{uuidReads++;return docs.get(id);},queue:new SerialActions(),loadEffect:async()=>({system:{},type:'effect'}),immunitySource:'Compendium.shield.immunity',timingExpired:()=>false});
  p.register({Hooks:{on:(k,fn)=>hooks.set(k,fn),off:()=>{}},socket:{register:(k,fn)=>rpc.set(k,fn),executeAsUser:()=>remoteLive},onError:error=>errors.push(error)});return p;
 }
 const api=build(),begin=()=>api.beforeDamage(actor,params);
 const send=(name,data,user)=>rpc.get('av-shield-'+name).call({socketdata:{userId:user.id}},data);
 function result(prepared,{kind='block',user=gm}={}){
  const pf={context:{type:'damage-taken',options:[...prepared.params.rollOptions]},appliedDamage:kind==='absorb'?null:{uuid:actor.uuid,updates:[{path:'system.attributes.hp.value',value:5},{path:'system.attributes.hp.temp',value:1}],shield:kind==='block'?{id:effect.id,damage:6}:null}};
  const text=kind==='absorb'?'PC blocks all 11 damage.':kind==='no-block'?'PC takes 6 damage.':'unknown';
  const message={id:'result'+game.messages.size,author:user,speaker:{scene:'s',token:'t',actor:'pc'},flags:{pf2e:pf},content:'<section class="damage-taken"><span class="statements">'+text+'</span></section>',
   updateSource(changes){const time=changes['flags.'+ID+'.avShieldWorldTime'];this.flags[ID]={avShieldWorldTime:time};}};
  hooks.get('preCreateChatMessage')(message);
  game.messages.set(message.id,message);return message;
 }
 const record=nonce=>actor.flags[ID]?.av?.shieldClaims?.[nonce];
 const review=(p,r,action,remaining)=>p.review(source,actor.uuid,r.nonce,action,remaining);
 function render(){
  const doc={createElement:type=>({type,children:[],dataset:{},append(...nodes){this.children.push(...nodes)},addEventListener(type,fn){this[type]=fn;}})};
  const root={...doc.createElement('article'),querySelector:()=>null,ownerDocument:doc};
  return hooks.get('renderChatMessageHTML')(source,root).then(()=>root.children.flatMap(panel=>panel.children));
 }
 return {gm,player,stranger,game,actor,token,effect,damage,params,source,api,build,begin,result,record,review,send,render,errors,created:()=>created,loseCreate:()=>lostCreate=true,failDelete:()=>failDelete=true,setRemoteLive:value=>remoteLive=value,uuidReads:()=>uuidReads};
}

test('only a matching native block consumes the original shield and starts immunity at the block',async()=>{
 const f=fixture(),p=await f.begin();f.game.time.worldTime=104;f.result(p);
 f.game.time.worldTime=112;await f.api.afterDamage(p.receipt,{applied:true});
 assert.equal(f.record(p.receipt.nonce).state,'done');assert.equal(f.actor.items.has('shield'),false);assert.equal(f.created(),1);
 const immunity=f.actor.items.get('immunity1');assert.equal(immunity.system.start.value+60*immunity.system.duration.value,704);assert.equal(immunity.flags[ID].av.expiresAt,704);
 await f.api.afterDamage(p.receipt,{applied:true});assert.equal(f.created(),1);
});
test('native full absorption counts without an HP delta and a proven non-block releases the same shield',async()=>{
 for(const kind of ['absorb','no-block']){
  const f=fixture(),p=await f.begin();f.result(p,{kind});await f.api.afterDamage(p.receipt,{applied:true});
  assert.equal(f.record(p.receipt.nonce).state,kind==='absorb'?'done':'no-block');assert.equal(f.created(),kind==='absorb'?1:0);
  if(kind==='no-block')assert.ok((await f.begin()).receipt);
 }
});
test('ordinary damage completion, a lost result, duplicate cards and a reverted result all need review',async()=>{
 for(const kind of ['missing','unknown','multiple','reverted','wrong-token','wrong-roll','wrong-user','wrong-nonce','hidden-result','replacement']){
  const f=fixture(),p=await f.begin();
  if(kind!=='missing'){
   const card=f.result(p,{kind:kind==='unknown'?'unknown':kind==='replacement'?'absorb':'block',user:kind==='wrong-user'?f.player:f.gm});
   if(kind==='multiple')f.result(p);
   if(kind==='reverted')card.flags.pf2e.appliedDamage.isReverted=true;
   if(kind==='wrong-token')card.speaker.token='unrelated';
   if(kind==='wrong-roll')card.flags.pf2e.context.options[0]=ID+':source:damage:1';
   if(kind==='wrong-nonce')card.flags.pf2e.context.options.pop();
   if(kind==='hidden-result')card.isContentVisible=false;
   if(kind==='replacement')f.actor.attributes.shield.itemId='another';
  }
  await f.api.afterDamage(p.receipt,{applied:true});
  assert.equal(f.record(p.receipt.nonce).state,'uncertain',kind);assert.equal(f.created(),0,kind);assert.ok(f.actor.items.has('shield'),kind);
 }
});
test('GM sees actual native losses only on the original card and can release after a disconnect',async()=>{
 const f=fixture(),p=await f.begin();f.result(p,{kind:'unknown'});
 await assert.rejects(f.begin(),/待 GM 在伤害卡上确认/);
 assert.match((await f.render())[0].textContent,/合计损失：6/);
 f.game.user=f.player;assert.deepEqual(await f.render(),[]);await assert.rejects(f.review(f.api,p.receipt,'no-block'),/主 GM/);f.game.user=f.gm;
 f.source.isContentVisible=false;assert.deepEqual(await f.render(),[]);f.source.isContentVisible=true;
 const other={...f.source,id:'other'};f.game.messages.set(other.id,other);
 await assert.rejects(f.api.review(other,f.actor.uuid,p.receipt.nonce,'blocked'),/进行|伤害卡或目标/);
 await f.review(f.build(),p.receipt,'no-block');assert.equal(f.record(p.receipt.nonce).state,'no-block');assert.ok(f.actor.items.has('shield'));
 assert.equal(f.source.flags[ID],undefined);assert.equal(f.created(),0);
});
test('manual completion after natural expiry keeps a newer shield and uses only the original immunity window',async()=>{
 for(const elapsed of [120,680]){
  const f=fixture(),p=await f.begin();f.actor.items.delete(f.effect.id);
  f.actor.items.set('new-shield',{id:'new-shield',uuid:'Actor.pc.Item.new-shield',flags:{[ID]:{av:{kind:'shield',castMessageId:'new-cast'}}}});
  f.game.time.worldTime+=elapsed;
  await f.review(f.build(),p.receipt,'blocked',Math.max(0,600-elapsed));assert.ok(f.actor.items.has('new-shield'));assert.equal(f.record(p.receipt.nonce).state,'done');
  assert.equal(f.created(),elapsed<600?1:0);if(elapsed<600){
   const immunity=f.actor.items.get('immunity1');assert.equal(immunity.flags[ID].av.expiresAt,700);assert.equal(immunity.system.start.value+60*immunity.system.duration.value,700);
  }
 }
});
test('an acknowledged block resumes after each partial write without recreating immunity or replaying damage',async()=>{
 for(const failure of ['loseCreate','failDelete']){
  const f=fixture(),p=await f.begin();f.result(p);f[failure]();
  await assert.rejects(f.api.afterDamage(p.receipt,{applied:true}),/reply lost|delete failed/);
  assert.equal(f.record(p.receipt.nonce).state,'blocked');assert.equal(f.created(),1);
  assert.throws(()=>f.api.assertCanCast(f.actor),/已经格挡/);
  await Promise.all([f.review(f.api,p.receipt,'finish'),f.review(f.api,p.receipt,'finish')]);
  assert.equal(f.record(p.receipt.nonce).state,'done');assert.equal(f.created(),1);assert.equal(f.actor.items.has('shield'),false);
 }
});
test('an old effect claim survives expiry and its pre-set done flag still needs GM confirmation and remaining time',async()=>{
 const f=fixture(),legacy={nonce:'legacy-nonce',actorUuid:f.actor.uuid,tokenUuid:f.token.uuid,effectUuid:f.effect.uuid,effectId:f.effect.id,messageId:f.source.id,rollIndex:0,userId:f.gm.id,state:'done'};
 f.effect.flags[ID].av.claim=legacy;await f.api.preserveLegacyClaim(f.actor,f.effect);f.actor.items.delete(f.effect.id);
 f.actor.items.set('old-immunity',{id:'old-immunity',flags:{[ID]:{av:{kind:'shield-immunity',expiresAt:400}}},system:{}});
 assert.match((await f.render())[0].textContent,/免疫已生效（剩余 300 秒）/);
 await assert.rejects(f.review(f.api,legacy,'blocked'),/还剩几秒/);assert.equal(f.record(legacy.nonce).state,'uncertain');
 await f.review(f.api,legacy,'blocked',300);assert.equal(f.record(legacy.nonce).state,'done');assert.equal(f.created(),0);
});
test('claim and completion authenticate the original roll, target, originating owner and roll privacy',async()=>{
 const f=fixture();
 await assert.rejects(f.api.beforeDamage(f.actor,{...f.params,damage:{...f.damage}}),/与原卡不匹配/);
 const payload={actorUuid:f.actor.uuid,tokenUuid:f.token.uuid,effectUuid:f.effect.uuid,effectId:f.effect.id,messageId:f.source.id,rollIndex:0};
 assert.equal((await f.send('claim',payload,f.stranger)).ok,false);
 f.source.whisper=[f.gm.id];f.source.blind=true;assert.equal((await f.send('claim',payload,f.player)).ok,false);
 f.source.whisper=[];f.source.blind=false;
 f.source.flags.pf2e.context.target.token='Scene.s.Token.other';assert.equal((await f.send('claim',payload,f.player)).ok,false);
 f.source.flags.pf2e.context.target.token=f.token.uuid;
 const p=await f.begin();f.result(p);await f.send('complete',{receipt:p.receipt,result:{applied:true}},f.player);assert.equal(f.record(p.receipt.nonce).state,'pending');
 f.damage.total=24;await f.api.afterDamage(p.receipt,{applied:true});assert.equal(f.record(p.receipt.nonce).state,'uncertain');
 await assert.rejects(f.review(f.api,p.receipt,'blocked'),/已经改变/);assert.equal(f.created(),0);
});
test('GM takeover waits for the local or remote native call and permits a disconnected or reloaded claimant',async()=>{
 const f=fixture(),p=await f.begin();
 await assert.rejects(f.review(f.api,p.receipt,'no-block'),/客户端进行/);
 await f.api.afterDamage(p.receipt,{applied:false,uncertain:true});await f.review(f.api,p.receipt,'no-block');
 for(const disconnected of [false,true]){
  const payload={actorUuid:f.actor.uuid,tokenUuid:f.token.uuid,effectUuid:f.effect.uuid,effectId:f.effect.id,messageId:f.source.id,rollIndex:0};
  const {value:receipt}=await f.send('claim',payload,f.player);
  f.player.active=true;f.setRemoteLive(true);await assert.rejects(f.review(f.api,receipt,'no-block'),/仍在结算/);
  f.setRemoteLive(undefined);await assert.rejects(f.review(f.api,receipt,'no-block'),/无法确认/);
  if(disconnected)f.player.active=false;else f.setRemoteLive(false);
  await f.review(f.api,receipt,'no-block');assert.equal(f.record(receipt.nonce).state,'no-block');
 }
});
test('ordinary cards and pre-migration shield claims render from loaded target documents without UUID lookups',async()=>{
 const f=fixture();assert.deepEqual(await f.render(),[]);assert.equal(f.uuidReads(),0);
 f.effect.flags[ID].av.claim={actorUuid:f.actor.uuid,tokenUuid:f.token.uuid,effectId:f.effect.id,effectUuid:f.effect.uuid,messageId:f.source.id,rollIndex:0,nonce:'old-shield-claim',userId:f.gm.id,state:'claimed'};
 assert.match((await f.render())[0].textContent,/格挡待 GM 确认/);assert.equal(f.uuidReads(),0);
});
