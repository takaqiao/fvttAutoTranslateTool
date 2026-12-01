import test from 'node:test';
import assert from 'node:assert/strict';
import {createShieldDamageAdapter} from '../scripts/shield-damage-adapter.mjs';
import {createDestructiveBlock} from '../scripts/destructive-block.mjs';
import {isUnappliedDamageError} from '../scripts/native-context.mjs';
import {createReactionBudget} from '../scripts/reaction-budget.mjs';
import {MODULE_ID} from '../scripts/rules.mjs';
import {notifyNativeIWRStatus} from '../scripts/native-iwr-status.mjs';

const AAT='pf2e-auto-action-tracker';

test('ordinary damage enters native before yielding, overlaps alone wait and read current HP',async()=>{
 const adapter=createShieldDamageAdapter({game:{},getNativeBridge:()=>assert.fail('Unrelated hit looked up the IWR bridge')});
 adapter.addNativeInterceptor(()=>assert.fail(),{matches:()=>false});adapter.addNativeObserver(()=>assert.fail(),{matches:()=>false});
 const live={uuid:'Actor.one',type:'character',_source:{system:{attributes:{hp:{value:30}}}},get hitPoints(){return this._source.system.attributes.hp}};
 const clone=()=>Object.assign(Object.create(live),{_source:structuredClone(live._source),updateSource(changes){this._source.system.attributes.hp.value=changes['system.attributes.hp.value']}});
 const token={actor:live},first=clone(),second=clone(),hp=[],other={...live,uuid:'Actor.two'};let release;
 const pending=adapter.applyDamage(first,{token,damage:3},async()=>{hp.push(first.hitPoints.value);await new Promise(resolve=>release=resolve);live.hitPoints.value=27});
 const overlap=adapter.applyDamage(second,{token,damage:5},async()=>{hp.push(second.hitPoints.value);live.hitPoints.value=second.hitPoints.value-5});
 assert.deepEqual(hp,[30]);
 assert.equal(await adapter.applyDamage(other,{damage:1},async()=>42),42);
 release();await Promise.all([pending,overlap]);assert.deepEqual(hp,[30,27]);assert.equal(live.hitPoints.value,22);
});

test('a queued Shield Block cannot apply a stale contextual shield after the first hit breaks it',async()=>{
 const adapter=createShieldDamageAdapter({game:{}}),shield=value=>({id:'shield',_source:{system:{hp:{value}}}});
 const live={uuid:'Actor.one',type:'character',hitPoints:{value:20},heldShield:shield(10),attributes:{shield:{raised:true,broken:false}}};
 const clone={...live,heldShield:shield(10),attributes:structuredClone(live.attributes)},token={actor:live};let release;
 const first=adapter.applyDamage(live,{token,damage:12,shieldBlockRequest:true},async()=>{await new Promise(resolve=>release=resolve);live.heldShield=shield(2);live.attributes.shield.broken=true});
 const next=adapter.applyDamage(clone,{token,damage:8,shieldBlockRequest:true},()=>assert.fail('Used stale shield HP'));
 release();await first;await assert.rejects(next,isUnappliedDamageError);
});

function encounter(){
 const user={id:'gm',isGM:true},actor={uuid:'Actor.hero',id:'hero',type:'character',items:[],testUserPermission:u=>u===user,
  system:{resources:{reactions:{max:2}}},attributes:{shield:{itemId:'shield',raised:true}},hitPoints:{value:22}};
 const token={id:'token',uuid:'Scene.map.Token.token',documentName:'Token',actor},combatant={id:'fighter',actor,token,flags:{},
  async update(changes){for(const [path,value] of Object.entries(changes)){const [,module,field]=path.split('.');(this.flags[module]??={})[field]=structuredClone(value);}}};
 const combat={id:'encounter',started:true,round:2,turn:0,turns:[combatant]};
 const game={user,users:{activeGM:user,get:()=>user},combat,messages:new Map(),modules:new Map()};
 const budget=createReactionBudget({game,fromUuid:async uuid=>uuid===actor.uuid?actor:token,getRollContext:()=>({messageId:'damage',rollIndex:0}),onError(){}});
 return {game,budget,actor,token,combatant,combat,user};
}
test('GM corrects one estimated tracker entry without changing the tracker, another claim or a later round',async()=>{
 const {game,budget,actor,token,combatant,combat}=encounter();
 const original={type:'reaction',slug:'force-barrage',rank:3,msgId:'cast'};combatant.flags[AAT]={log:[original]};
 game.modules.set(AAT,{active:true});
 const review=budget.reviewRows(actor,token);assert.equal(review.audit[0].estimated,true);assert.equal(review.audit[0].cost,2);
 assert.equal(budget.available(actor),false);await budget.correct(actor,token,review.epoch,review.audit[0],1);
 assert.equal(budget.available(actor),true);assert.deepEqual(combatant.flags[AAT].log,[original]);
 await assert.rejects(budget.correct(actor,token,review.epoch,review.audit[0],0),/改变/);
 combat.round++;assert.equal(budget.available(actor),false);
 game.user={id:'other',isGM:true};assert.throws(()=>budget.reviewRows(actor,token),/主 GM/);
});
test('GM can release an uncertain block without replaying damage or overwriting a later checker refresh',async()=>{
 const {game,budget,actor,token,combatant}=encounter(),hooks=new Map();let calls=0;
 game.modules.set('pf2e-reaction',{active:true});combatant.flags['pf2e-reaction']={state:true};
 game.messages.set('damage',{id:'damage',isDamageRoll:true,rolls:[{}]});
 budget.register({Hooks:{on:(name,fn)=>hooks.set(name,fn),off(){}}});
 await budget.applyDamage(actor,{token,damage:8,shieldBlockRequest:true},async()=>{calls++;return actor});
 const review=budget.reviewRows(actor,token),claim=review.audit[0].shield;
 assert.equal(claim.damageMessageId,'damage');assert.equal(claim.needsReview,true);assert.equal(combatant.flags['pf2e-reaction'].state,false);
 combatant.flags['pf2e-reaction'].state=true;
 await budget.correct(actor,token,review.epoch,review.audit[0],0);
 assert.equal(calls,1);assert.equal(combatant.flags['pf2e-reaction'].state,true);
 assert.equal(combatant.flags[MODULE_ID].shieldReactionOutcomes.at(-1).state,'released');
 const lines=[],root={ownerDocument:{createElement:()=>({})},querySelector(){},append:line=>lines.push(line.textContent)};
 hooks.get('renderChatMessageHTML')(game.messages.get('damage'),root);
 assert.match(lines[0],/普通反应.*已释放/);
 game.user={id:'other',isGM:false};hooks.get('renderChatMessageHTML')(game.messages.get('damage'),root);assert.equal(lines.length,1);
});
test('the GM bridge notice names the actual native damage consumer in a new world',()=>{
 const {game,actor}=encounter();game.world={id:'new-world'};game.actors=[actor];
 actor.items=[{type:'feat',sourceId:'Compendium.pf2e.feats-srd.Item.WglDQlEtHnZ2eFhW'}];
 let notice;assert.equal(notifyNativeIWRStatus({game,diagnostic:{ready:false},warn:s=>notice=s}),true);assert.match(notice,/靖涛定风剑/);assert.doesNotMatch(notice,/电击追踪/);
});

test('Destructive Block explains ordinary, destructive and closing choices on an eligible damage card',async()=>{
 const {game,actor,token}=encounter(),hooks=new Map(),notes=[];game.world={id:'custom'};game.user.getActiveTokens=()=>[token];
 const feat={id:'feat',sourceId:'Compendium.pf2e.feats-srd.Item.dY0jhJOEj6DHc0ud'};
 actor.items=new Map([[feat.id,feat]]);actor.heldShield={id:'shield',_source:{system:{hp:{value:30}}}};actor.attributes.shield.hardness=5;
 const provider=createDestructiveBlock({game,fromUuid:async uuid=>uuid===actor.uuid?actor:token,choose:async request=>{
  assert.equal(request.title,'破坏性格挡');assert.match(request.prompt,/关闭.*普通/);assert.equal(request.cancel,'normal');assert.deepEqual(request.choices.map(c=>c.value),['normal','destructive']);
  assert.match(request.choices[1].label,/双倍来袭伤害再减一次硬度/);return null;
 }});
 provider.register({Hooks:{on:(key,fn)=>hooks.set(key,fn),off(){}}});
 const button={closest:()=>({after:node=>notes.push(node)}),addEventListener(){}};
 hooks.get('renderChatMessageHTML')({isDamageRoll:true},{querySelector(){},querySelectorAll:()=>[button],ownerDocument:{createElement:()=>({})}});
 assert.equal(notes.length,1);assert.match(notes[0].textContent,/关闭选择窗使用普通格挡/);
 const params={token,damage:17,shieldBlockRequest:true};
 assert.equal(provider.needsDamage(actor,params),true);assert.equal(await provider.beforeDamage(actor,params),null);
});
test('Destructive Block changes both losses on the original native undo receipt after IWR',async()=>{
 const {game,actor,token}=encounter(),wrappers=new Map(),messages=[];
 const feat={id:'feat',sourceId:'Compendium.pf2e.feats-srd.Item.dY0jhJOEj6DHc0ud'},shield={id:'shield',system:{hp:{max:40}},_source:{system:{hp:{value:40}}},async update(data){this._source.system.hp.value=data['system.hp.value']}};
 actor.items=new Map([[feat.id,feat],[shield.id,shield]]);actor.heldShield=shield;actor.hardness=0;Object.assign(actor.attributes.shield,{hardness:5,brokenThreshold:20});token.parent={id:'map'};
 const adapter=createShieldDamageAdapter({game,onError:error=>assert.fail(error.message),renderContent:()=>'<section></section>'});
 adapter.register({libWrapper:{register:(_module,path,fn)=>wrappers.set(path,fn)}});
 const nativeDelta=wrappers.get('CONFIG.Actor.documentClass.prototype.calculateHealthDelta');
 const plan={nonce:'destructive123',shieldId:'shield',featId:'feat',epoch:'encounter:2'};
 const params={token,damage:25,shieldBlockRequest:true,rollOptions:new Set()};
 await adapter.applyDamage(actor,params,async native=>{
  assert.equal(native.shieldBlockRequest,false);
  const delta=nativeDelta.call(actor,calculation=>calculation.delta,{delta:12});
  assert.equal(delta,2);
  await wrappers.get('ChatMessage.create')(data=>messages.push(data),{speaker:{actor:actor.id,scene:'map',token:token.id},flags:{pf2e:{context:{type:'damage-taken',options:[...native.rollOptions]},appliedDamage:{uuid:actor.uuid,updates:[{path:'system.attributes.hp.value',value:-2}],persistent:[]}}}});
 },plan);
 assert.equal(messages.length,1);const result=messages[0].flags;assert.equal(result[MODULE_ID].shieldBlock.incoming,12);
 assert.equal(result[MODULE_ID].shieldBlock.actorDamage,2);assert.deepEqual(result.pf2e.appliedDamage.shield,{id:'shield',damage:19});
 assert.equal(shield._source.system.hp.value,21);assert.equal(result.pf2e.appliedDamage.updates.length,1);
});

test('the world preference disables Destructive Block on a qualified shield and can enable it in a formerly excluded world',async()=>{
 const {game,actor,token}=encounter();game.world={id:'bob-2'};let enabled=false,choices=0;
 game.settings={settings:new Set([MODULE_ID+'.enableDestructiveBlock']),get:()=>enabled};
 actor.items=[{id:'feat',sourceId:'Compendium.pf2e.feats-srd.Item.dY0jhJOEj6DHc0ud'}];
 actor.heldShield={id:'shield',_source:{system:{hp:{value:30}}}};actor.attributes.shield.hardness=5;
 const feature=createDestructiveBlock({game,fromUuid:async uuid=>uuid===actor.uuid?actor:token,choose:async()=>{choices++;return 'normal'}});
 const params={token,damage:17,shieldBlockRequest:true};
 assert.equal(feature.needsDamage(actor,params),false);await feature.beforeDamage(actor,params);assert.equal(choices,0);
 enabled=true;assert.equal(feature.needsDamage(actor,params),true);await feature.beforeDamage(actor,params);assert.equal(choices,1);
});
test('the IWR startup preference suppresses the startup notice while retaining an actual-use warning',()=>{
 const {game,actor}=encounter();let enabled=false;
 game.world={id:'bob-2'};game.actors=[actor];actor.items=[{type:'feat',sourceId:'Compendium.pf2e.feats-srd.Item.WglDQlEtHnZ2eFhW'}];
 game.settings={settings:new Set([MODULE_ID+'.enableNativeIwrStatus']),get:()=>enabled};
 const warnings=[],options={game,diagnostic:{ready:false,reason:'missing-native-iwr-bridge'},warn:m=>warnings.push(m)};
 assert.equal(notifyNativeIWRStatus(options),false);assert.deepEqual(warnings,[]);
 assert.equal(notifyNativeIWRStatus({...options,atUse:true}),true);
 enabled=true;assert.equal(notifyNativeIWRStatus(options),true);assert.equal(warnings.length,2);
});
