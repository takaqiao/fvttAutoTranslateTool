import test from 'node:test';
import assert from 'node:assert/strict';
import {AV_SOURCES,buildAvCastSnapshot,buildAvPatreonRepairs,createAvAutomation} from '../scripts/av-automation.mjs';
import {WAVE_SOURCE,WAVE_SPELL_SOURCES} from '../scripts/av-wave-repair.mjs';
import {registerAvDamageSnapshot} from '../scripts/av-damage-snapshot.mjs';
import {MODULE_ID as ID} from '../scripts/rules.mjs';

function document(data){
 return {...data,async update(changes){
  for(const [path,value]of Object.entries(changes)){
   const parts=path.split('.');let target=this;
   for(const key of parts.slice(0,-1))target=target[key]??={};
   target[parts.at(-1)]=structuredClone(value);
  }
 }};
}
function actor(id){
 return document({id,uuid:'Actor.'+id,items:new Map(),flags:{},level:3,testUserPermission:()=>true,isAllyOf:()=>true,
  async createEmbeddedDocuments(_type,data){return data.map(source=>{const id='effect'+this.items.size,item=document({...source,id});this.items.set(id,item);return item;});},
  async deleteEmbeddedDocuments(_type,ids){for(const id of ids)this.items.delete(id);}
 });
}
function fixture(t){
 const pc=actor('pc'),ally=actor('ally'),token={uuid:'Scene.s.Token.t',actor:ally};
 const gm={id:'gm',isGM:true},player={id:'player',isGM:false},users=new Map([[gm.id,gm],[player.id,player]]);users.activeGM=gm;
 const game={user:gm,users,actors:new Map([[pc.id,pc],[ally.id,ally]]),messages:new Map(),combat:{id:'combat',started:true,round:1,turn:0,turns:[{id:'caster',actor:pc}]},time:{worldTime:100}};
 game.combats=new Map([[game.combat.id,game.combat]]);
 const docs=new Map([pc,ally,token].map(doc=>[doc.uuid,doc])),hooks=new Map(),errors=[],prompts=[],payments=[];
 const Hooks={on(name,cb){const group=hooks.get(name)??[];group.push(cb);hooks.set(name,group);return cb;},off(){}};
 let selected='healing';
 const castEvents={addMatcher(){},addCapture(){},register(){return ()=>{}},ensurePaid:async input=>payments.push(input.message.id)};
 const provider=createAvAutomation({game,castEvents,fromUuid:async id=>docs.get(id),choose:async input=>{prompts.push(input);return selected;},onError:error=>errors.push(error)});
 const unregister=provider.register({Hooks});t.after(unregister);
 function item(id,sourceId,type='action',system={}){
  const d={id,uuid:pc.uuid+'.Item.'+id,type,sourceId,system,actor:pc};pc.items.set(id,d);docs.set(d.uuid,d);return d;
 }
 function card(id,item,extra={}){
  const m=document({id,item,actor:pc,author:player,speaker:{actor:pc.id},flags:{[ID]:{usageInput:{targetUuids:[token.uuid]}},pf2e:{origin:{actor:pc.uuid,uuid:item.uuid,castRank:3}}},...extra});
  game.messages.set(id,m);return m;
 }
 function render(message){
  const elements=[],damage={disabled:false};
  const doc={createElement(tag){return {tag,childElementCount:0,append(el){elements.push(el);this.childElementCount++;},addEventListener(_name,fn){this.click=()=>fn({preventDefault(){},stopPropagation(){}});}};}};
  const root={ownerDocument:doc,querySelector:()=>null,querySelectorAll:s=>s.includes('spell-damage')?[damage]:[],append(){}};
  for(const render of hooks.get('renderChatMessageHTML')??[])render(message,root);
  return {damage,labels:elements.map(el=>el.textContent),click:part=>elements.find(el=>el.tag==='button'&&el.textContent.includes(part))?.click()};
 }
 const use=(item,message)=>provider.executeUsage({actor:pc,item,message,user:player,action:provider.resolveAction(item)});
 return {pc,ally,gm,player,token,game,provider,item,card,render,use,errors,payments,prompts,docs,hooks,choose:value=>selected=value};
}
test('wave card shows the original amp, rank and action variant and only enables ready damage',async t=>{
 const f=fixture(t),feature=f.item('feature',WAVE_SOURCE,'feat');let energy='none';
 f.pc.getRollOptions=()=>['conservation-of-energy:'+energy];f.pc.toggleRollOption=async(_domain,_key,id,_state,next)=>{assert.equal(id,feature.id);energy=next;};
 const spell=f.item('bolt',WAVE_SPELL_SOURCES[1],'spell',{time:{value:'2'},traits:{otherTags:['psi-cantrip','amped']}});
 const old=f.card('old',spell);Object.assign(old.flags[ID],{avCast:{itemUuid:spell.uuid,sourceId:spell.sourceId,combatId:'combat',wave:true,psiCantrip:true,amped:true,alternateAmp:null,actions:'2'}});
 assert.equal(f.render(old).damage.disabled,true);
 f.choose('cold');await f.use(spell,old);
 const next=f.card('next',spell);next.flags[ID].avCast=old.flags[ID].avCast;await f.use(spell,next);
 assert.equal(energy,'fire');assert.equal(f.prompts.length,1);assert.deepEqual(f.payments,['old','next']);
 assert.match(f.render(old).labels.join(' '),/寒冷.*3环.*2动作.*通常增幅.*可掷伤害/);assert.equal(f.render(old).damage.disabled,false);
 old.blind=true;f.game.user=f.player;assert.deepEqual(f.render(old).labels,[]);
});
test('old wave damage uses its saved energy and overlay in the native roll, and pending rolls return immediately',async t=>{
 const f=fixture(t),feature=f.item('wave',WAVE_SOURCE,'feat',{rules:[{key:'RollOption',option:'conservation-of-energy'}]});
 const spell=f.item('spell',WAVE_SPELL_SOURCES[1],'spell',{time:{value:'1'},traits:{value:['fire']},damage:{base:{type:'fire'}}});
 const card=f.card('cast',spell);Object.assign(card.flags[ID],{avCast:{wave:true,itemUuid:spell.uuid,sourceId:spell.sourceId,psiCantrip:false,amped:false}});
 const overlay=['two-actions'];card.flags.pf2e.origin.variant={overlays:overlay};
 const event={target:{closest:()=>({dataset:{messageId:card.id}})}};
 let wrapper,received;
 t.after(registerAvDamageSnapshot({game:f.game,libWrapper:{register(_id,_path,fn){wrapper=fn;},unregister(){}}}));
 f.pc._source={items:[feature,spell].map(i=>({_id:i.id,type:i.type,sourceId:i.sourceId,system:i.system}))};
 f.pc.clone=(changes)=>{
  const clone={items:new Map()},variant={...spell,actor:clone,loadVariant:opts=>{received={changes,opts};return variant;},rollDamage:(event,map)=>wrapper.call(variant,async()=>42,event,map)};
  clone.items.set(spell.id,variant);return clone;
 };
 await assert.rejects(wrapper.call(spell,assert.fail,event),/尚未就绪/);
 card.flags[ID].avWave={energy:'cold',actorUuid:f.pc.uuid,itemUuid:spell.uuid,sourceId:spell.sourceId};
 assert.equal(await wrapper.call(spell,assert.fail,event),42);assert.deepEqual(received.opts,{castRank:3,overlayIds:overlay});
 assert.equal(received.changes.items[0].system.rules[0].selection,'cold');assert.deepEqual(received.changes.items[1].system.traits.value,['cold']);
});
for(const [name,id,actions,psi]of [
 ['燃烧之息','y6rAdMK6EFlV6U0t',2],['灼热火矢','ZxHC7V7HtjUsB8zH',1],['火球术','sxQZ6yqTn0czJxVd',2],['冰风暴','kHyjQbibRGPNCixx',3],
 ['狂风暴雪','xxWhyl81w3ckslAU',3],['寒霜迷雾','nOVSmPZsCm1C1sI3',2],['火山爆发','O7ZEqWjwdKyo2CUv',2],['极地裂隙','C2GYCH3TtUFqPfdX',2],
 ['坠星爆','jrBa9deU2ULFWvSl',2],['冻伤术','IxhGEKl63R4QBvkj',2,true],['引火术','6DfLZBl8wKIV03Iq',2,true]
])test(`wave cast card keeps its own selection for ${name}`,async t=>{
 const f=fixture(t);f.item('feature',WAVE_SOURCE,'feat');
 let energy='none';f.pc.toggleRollOption=async(_d,_key,_id,_state,value)=>{energy=value;};f.pc.getRollOptions=()=>['conservation-of-energy:'+energy];
 const spell=f.item('spell','Compendium.pf2e.spells-srd.Item.'+id,'spell',{time:{value:String(actions)},traits:{otherTags:psi?['psi-cantrip','amped']:[]}});
 const message=f.card('cast',spell);message.flags[ID].avCast=buildAvCastSnapshot(spell,f.game);
 f.choose('cold');await f.use(spell,message);energy='fire';
 const text=f.render(message).labels.join(' ');assert.match(text,new RegExp(`寒冷.*${actions}动作.*可掷伤害`));if(psi)assert.match(text,/通常增幅/);
});
test('cancelling the wave energy leaves no claim, payment or energy behind',async t=>{
 const f=fixture(t);f.item('feature',WAVE_SOURCE,'feat');
 let energy='none';f.pc.toggleRollOption=async(_d,_key,_id,_state,value)=>{energy=value;};f.pc.getRollOptions=()=>['conservation-of-energy:'+energy];
 const spell=f.item('spell',WAVE_SPELL_SOURCES[1],'spell',{time:{value:'2'}});
 const message=f.card('cast',spell);message.flags[ID].avCast=buildAvCastSnapshot(spell,f.game);
 f.choose(null);
 assert.deepEqual(await f.use(spell,message),{status:'cancelled',result:'已取消能力选择。'});
 assert.equal(f.prompts[0].title,'热流谐摆');assert.equal(energy,'none');assert.deepEqual(f.payments,[]);
 assert.deepEqual(f.pc.flags[ID].av.receipts,[]);assert.equal(message.flags[ID].avWave,undefined);
 f.choose('cold');await f.use(spell,message);assert.equal(energy,'cold');assert.deepEqual(f.payments,['cast']);
});
test('Frostbite alternative amp keeps the usual temporary HP handler excluded on repeated repairs',()=>{
 const original={frost:{source:['Compendium.pf2e.spells-srd.Item.IxhGEKl63R4QBvkj'],handlerRules:[{value:'frostbiteAmped',triggerType:'damage-taken',predicate:['item:slug:frostbite','item:tag:amped','feature:the-oscillating-wave']}]}};
 const {rules,changes}=buildAvPatreonRepairs(original);assert.equal(changes.length,1);
 assert.deepEqual(rules.frost.handlerRules[0].predicate.at(-1),{not:'alternate-amp'});assert.deepEqual(buildAvPatreonRepairs(rules).changes,[]);
});
test('GM settles mixed energy on its recorded turn only once, preserving amp step and rank cap',async t=>{
 const f=fixture(t),spell=f.item('spell','custom','spell',{traits:{value:['fire']}});
 const wheel=document({id:'wheel',type:'effect',system:{level:{value:4},badge:{value:1}},flags:{[ID]:{av:{kind:'wheel',expiresAt:160,castMessageId:'wheel-cast',lastTurn:'combat:1:0',countedTurns:['combat:1:0'],step:2}}}});f.pc.items.set(wheel.id,wheel);
 f.game.combat.turn=1;
 const roll=f.card('rolled',spell,{isDamageRoll:true,rolls:[{instances:[{total:4,type:'fire'},{total:3,type:'bludgeoning'}]}]});
 const receipt=id=>f.card(id,spell,{flags:{pf2e:{context:{type:'damage-taken',options:[ID+':source:'+roll.id+':0']},appliedDamage:{updates:[{path:'system.attributes.hp.value',value:5}]}}}});
 const one=receipt('one'),two=receipt('two');await f.provider.processMessage(one);await f.provider.processMessage(two);
 assert.equal(wheel.system.badge.value,1);f.game.user=f.player;assert.deepEqual(f.render(one).labels,[]);f.game.user=f.gm;
 f.game.combat.round=2;await f.render(one).click('计入原回合');await f.render(two).click('计入原回合');assert.equal(wheel.system.badge.value,3);assert.match(f.render(two).labels.join(' '),/已计数/);
 const later=receipt('later');await f.provider.processMessage(later);await f.render(later).click('计入原回合');assert.equal(wheel.system.badge.value,4);assert.deepEqual(f.errors,[]);
 const reverted=receipt('reverted');await f.provider.processMessage(reverted);reverted.flags.pf2e.appliedDamage.isReverted=true;assert.equal(f.render(reverted).click('计入原回合'),undefined);
});
test('Restore the Mind resumes a missing immunity or confirms a completed heal without healing twice',async t=>{
 const f=fixture(t);f.pc.items.set('psyche',{type:'effect',id:'psyche',slug:'unleash-psyche'});
 const item=f.item('restore',AV_SOURCES.restore),card=f.card('restore-card',item);
 let heals=0,failImmunity=true,failHeal=true;
 const create=f.ally.createEmbeddedDocuments.bind(f.ally);f.ally.createEmbeddedDocuments=async(...args)=>{if(failImmunity){failImmunity=false;throw Error('immunity write');}return create(...args);};
 f.ally.applyDamage=async({damage})=>{heals-=damage;if(failHeal){failHeal=false;throw Error('lost native reply');}};
 await assert.rejects(f.use(item,card),/immunity write/);assert.equal(heals,0);
 await f.render(card).click('补齐');assert.equal(heals,8);assert.equal(f.ally.items.size,1);assert.equal(card.flags[ID].avRestore.benefit,'started');
 await f.use(item,card);assert.equal(heals,8);
 await f.render(card).click('治疗完成');assert.equal(heals,8);assert.equal(card.flags[ID].avRestore.benefit,'done');assert.match(f.render(card).labels.join(' '),/已结算.*免疫已登记/);
});
test('a retired Unleash Psyche cannot receive a missing Restore save bonus from an earlier use',async t=>{
 const f=fixture(t);f.pc.items.set('psyche',{type:'effect',id:'first',slug:'unleash-psyche'});f.choose('save');
 const item=f.item('restore',AV_SOURCES.restore),card=f.card('retired',item);
 const create=f.ally.createEmbeddedDocuments.bind(f.ally);f.ally.createEmbeddedDocuments=async(type,data)=>{if(data[0].flags[ID].av.kind==='restore-save')throw Error('save write');return create(type,data);};
 await assert.rejects(f.use(item,card),/save write/);
 f.pc.items.set('psyche',{type:'effect',id:'second',slug:'unleash-psyche'});
 await f.render(card).click('补齐');assert.equal(card.flags[ID].avRestore.benefit,'expired');assert.equal(f.ally.items.size,1);assert.match(f.render(card).labels.join(' '),/本次心力解放已结束/);
});
test('a GM cannot queue a second Restore healing while the original native application is still running',async t=>{
 const f=fixture(t);f.pc.items.set('psyche',{type:'effect',id:'psyche',slug:'unleash-psyche'});
 const item=f.item('restore',AV_SOURCES.restore),card=f.card('in-flight',item);
 let started,release,calls=0;const running=new Promise(resolve=>started=resolve),hold=new Promise(resolve=>release=resolve);
 f.ally.applyDamage=async()=>{calls++;started();await hold;throw Error('lost reply');};
 const operation=f.use(item,card);await running;
 await f.render(card).click('补发治疗');assert.match(f.errors[0].message,/仍在结算/);
 release();await assert.rejects(operation,/lost reply/);assert.equal(calls,1);
});
test('Shake It Off reports absent frightened and caps the result at the actual source value',async t=>{
 const f=fixture(t),item=f.item('shake',AV_SOURCES.shake),message=f.card('shake',item);
 f.pc.items.set('rage',{type:'effect',slug:'rage'});const sick={id:'sick',value:1,system:{context:{roll:{dc:{value:20}}}}};f.pc.items.set(sick.id,sick);
 f.pc.getCondition=name=>name==='sickened'?f.pc.items.get(sick.id):null;
 f.pc.decreaseCondition=async condition=>f.pc.items.delete(condition.id);
 f.pc.saves={fortitude:{roll:({callback})=>callback({},'criticalSuccess',{})}};
 const result=await f.use(item,message);assert.match(result,/没有惊惧/);assert.match(result,/恶心 1 → 0/);
});
test('AV message processing never rebuilds the PF2e item for a message that cannot settle anything',async t=>{
 const f=fixture(t),spell=f.item('spell','custom','spell',{traits:{value:['fire']}});let reads=0;
 const message=(id,pf2e,extra={})=>{const m=f.card(id,spell,{flags:{pf2e},...extra});Object.defineProperty(m,'item',{get(){reads++;return spell}});return m};
 await f.provider.processMessage(message('attack',{context:{type:'attack-roll',options:[]}},{isCheckRoll:true,rolls:[{}]}));
 await f.provider.processMessage(message('damage',{context:{type:'damage-roll',options:[]},origin:{uuid:spell.uuid,rollOptions:[]}},{isDamageRoll:true,rolls:[{}]}));
 await f.provider.processMessage(message('chat',{}));
 assert.equal(reads,0);
 await f.provider.processMessage(message('receipt',{context:{type:'damage-taken',options:[]},appliedDamage:{updates:[]}}));assert.equal(reads,1);
 await f.provider.processMessage(message('use',{origin:{uuid:spell.uuid,rollOptions:['origin:action:slug:cast-a-spell']}}));assert.equal(reads,2);assert.deepEqual(f.errors,[]);
});
test('AV cast snapshots read the PF2e item only when the message has an origin or an embedded casting',async t=>{
 const f=fixture(t);f.item('feature',WAVE_SOURCE,'feat');const spell=f.item('bolt',WAVE_SPELL_SOURCES[1],'spell',{time:{value:'2'},traits:{otherTags:['psi-cantrip']}});let reads=0;
 const preCreate=flags=>{const updates=[];const message={flags,updateSource:changes=>updates.push(changes),get item(){reads++;return spell}};for(const fn of f.hooks.get('preCreateChatMessage'))fn(message);return updates};
 assert.deepEqual(preCreate({}),[]);assert.deepEqual(preCreate({pf2e:{context:{type:'attack-roll'}}}),[]);assert.deepEqual(preCreate({[ID]:{avCast:{}},pf2e:{origin:{uuid:spell.uuid}}}),[]);assert.equal(reads,0);
 const [saved]=preCreate({pf2e:{origin:{uuid:spell.uuid,rollOptions:['origin:item:tag:psi-cantrip']}}});assert.equal(reads,1);
 assert.equal(saved[`flags.${ID}.avCast`].itemUuid,spell.uuid);assert.equal(saved[`flags.${ID}.avCast`].psiCantrip,true);
});
