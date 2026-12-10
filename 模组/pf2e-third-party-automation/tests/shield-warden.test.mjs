import test from 'node:test';
import assert from 'node:assert/strict';
import {createReactionBudget} from '../scripts/reaction-budget.mjs';
import {renderNativeDamageReceipt} from '../scripts/shield-warden.mjs';
import {MODULE_ID as M} from '../scripts/rules.mjs';

function fixture(){
 const gm={id:'gm',isGM:true},player={id:'player'},bystander={id:'other'};
 const users=new Map([gm,player,bystander].map(u=>[u.id,u]));users.activeGM=gm;
 const scene={id:'scene',tokens:new Map()};
 const setupActor=(id,name)=>{
  const items=new Map(),actor={uuid:'Actor.'+id,id,type:'character',hasPlayerOwner:true,name,items,hitPoints:{value:71},
   attributes:{shield:{itemId:'shield',hardness:6,hp:{value:24},raised:true,broken:false,destroyed:false}},system:{},owners:[gm],
   testUserPermission(user){return this.owners.includes(user)}};
  const token={id,name,actor,documentName:'Token',uuid:'Scene.scene.Token.'+id,parent:scene,playersCanSeeName:true};
  scene.tokens.set(id,token);
  const combatant={id,actor,token,flags:{}};
  token.combatant=combatant;
  combatant.update=async changes=>{for(const [path,value] of Object.entries(changes)){const [,scope,key]=path.split('.');(combatant.flags[scope]??={})[key]=structuredClone(value)}};
  return {actor,token,combatant};
 };
 const target=setupActor('target','罗格斯'),holder=setupActor('holder','武罗'),shield={id:'shield',uuid:'Actor.holder.Item.shield',type:'shield',actor:holder.actor,name:'护法盾',
  canUserModify:user=>holder.actor.testUserPermission(user,'OWNER')};
 target.actor.owners.push(player);holder.actor.heldShield=shield;holder.actor.items.set(shield.id,shield);
 const feat={id:'feat',type:'feat',sourceId:'Compendium.pf2e.feats-srd.Item.5vXc2s2siR1ihpBT'};holder.actor.items.set(feat.id,feat);
 const effect={id:'effect',uuid:'Actor.target.Item.effect',type:'effect',slug:'effect-shield-warden',actor:target.actor,system:{context:{origin:{actor:holder.actor.uuid,token:holder.token.uuid,item:shield.uuid}},
  duration:{value:0,unit:'rounds',expiry:'turn-end'},rules:[{key:'ActiveEffectLike',mode:'override',path:'system.attributes.shield',value:{...holder.actor.attributes.shield}}]}};
 target.actor.items.set(effect.id,effect);
 const hooks=new Map(),rpc=new Map(),errors=[],notices=[],documents=new Map([target.actor,target.token,holder.actor,holder.token,shield,effect].map(d=>[d.uuid,d]));
 const combat={id:'combat',started:true,round:2,turn:1,turns:[target.combatant,holder.combatant]};
 const game={user:gm,users,scenes:new Map([[scene.id,scene]]),world:{id:'sog'},modules:new Map([['patreon-v3',{active:true}]]),messages:new Map(),combat,combats:[combat],
  i18n:{localize:k=>k.endsWith('ShieldAbsorbsAll')?'{actor}的盾牌吸收了所有{absorbedDamage}点伤害。':k}};
 const setup={fromUuid:async id=>documents.get(id),getRollContext:()=>({messageId:'roll',rollIndex:0}),onError:e=>errors.push(e),notify:msg=>notices.push(msg)};
 const budget=createReactionBudget({game,...setup});
 budget.register({Hooks:{on:(name,fn)=>hooks.set(name,fn),off(){}}});
 const server=createReactionBudget({game:{...game},...setup});
 server.register({Hooks:{on(){},off(){}},socket:{register:(name,fn)=>rpc.set(name,fn)}});
 const remote=(name,payload,user)=>rpc.get('reaction-budget:shield-'+name).call({socketdata:{userId:user.id}},payload);
 const connectPlayer=()=>{
  game.user=player;
  budget.register({Hooks:{on:(name,fn)=>hooks.set(name,fn),off(){}},socket:{register(){},executeAsUser:(name,_gm,payload)=>rpc.get(name).call({socketdata:{userId:player.id}},payload)}});
 };
 const params={damage:17,token:target.token,shieldBlockRequest:true,rollOptions:new Set()};
 let calls=0;
 const apply=async(p,{damage=11,removeEffect=true,content}={})=>{
  calls++;
  const message={id:'card',author:game.user,actor:target.actor,speaker:{scene:scene.id,token:target.token.id,actor:target.actor.id},visible:true,isContentVisible:true,
   content:content??(damage?'native shield block':'<section class="damage-taken"><span class="statements">罗格斯的盾牌吸收了所有3点伤害。</span></section>'),
   flags:{pf2e:{context:{type:'damage-taken',options:[...p.rollOptions]},appliedDamage:damage?{uuid:target.actor.uuid,shield:{id:shield.id,damage},updates:[{path:'system.attributes.hp.value',value:11}]}:null}},
   canUserModify(user,action){return action==='update'&&(user.isGM||user.id===this.author.id)},
   updateSource(data){for(const [k,v] of Object.entries(data))(this.flags[M]??={})[k.split('.').at(-1)]=v;}};
  hooks.get('preCreateChatMessage')?.(message,{}, {},game.user.id);game.messages.set(message.id,message);
  if(removeEffect)target.actor.items.delete(effect.id);
  hooks.get('createChatMessage')(message,{},game.user.id);return message;
 };
 const render=message=>{
  const children=[],container=[];
  let undo=!!message.flags.pf2e.appliedDamage&&!message.flags.pf2e.appliedDamage.isReverted;
  const root={querySelector:s=>{
   if(s==='.message-content')return {append:p=>container.push(p)};
   if(s.includes('revertDamage')&&undo)return {remove:()=>{undo=false}};
   return null;
  },append:p=>children.push(p),ownerDocument:{createElement:tag=>({tag,dataset:{},children:[],text:'',
   get textContent(){return this.text+this.children.map(node=>typeof node==='string'?node:node.textContent).join('')},set textContent(value){this.text=value;this.children=[]},
   setAttribute(name,value){this[name]=value},append(...nodes){this.children.push(...nodes)},addEventListener(name,fn){this[name]=fn}})}};
  renderNativeDamageReceipt(message,root,game);
  hooks.get('renderChatMessageHTML')(message,root);
  return {text:children.map(n=>n.textContent).join(' '),saved:container.map(n=>n.textContent).join(' '),undo,nodes:children,
   buttons:children.filter(n=>n.className?.includes('tpa-card-buttons')).flatMap(n=>n.children)};
 };
 const entries=who=>who.combatant.flags[M]?.reactionBudget?.entries??[];
 return {target,holder,effect,feat,shield,game,gm,player,bystander,budget,params,apply,errors,notices,render,entries,remote,connectPlayer,calls:()=>calls};
}

const click=button=>button.click({preventDefault(){},stopPropagation(){}});
for(const blocked of [true,false])test(`GM resolves an unproven borrowed shield on the victim's receipt (blocked=${blocked})`,async()=>{
 const f=fixture(),roll={id:'roll',isDamageRoll:true,flags:{pf2e:{}},rolls:[{}]};f.game.messages.set(roll.id,roll);
 f.game.modules.set('pf2e-reaction',{active:true});for(const who of [f.holder,f.target])who.combatant.flags['pf2e-reaction']={state:true};
 const message=await f.budget.applyDamage(f.target.actor,f.params,p=>f.apply(p,{damage:0,content:'unknown damage statement'}));
 assert.equal(message.flags[M]?.shieldWarden,undefined);assert.equal(f.entries(f.holder)[0].shield.needsReview,true);
 assert.deepEqual(f.render(roll).buttons,[]);
 const gmView=f.render(message);assert.match(gmView.text,/武罗.*罗格斯/);assert.equal(gmView.saved,'');assert.equal(gmView.buttons.length,2);
 const otherGM={id:'replacement',isGM:true};for(const who of [f.holder,f.target])who.actor.owners.push(otherGM);
 f.game.user=otherGM;assert.equal(f.render(message).buttons.length,0);
 f.game.users.activeGM=otherGM;f.game.user=f.gm;await click(gmView.buttons[1]);assert.equal(f.entries(f.holder)[0].shield.state,'pending');
 f.game.user=otherGM;const button=f.render(message).buttons[blocked?0:1];await Promise.all([click(button),click(button)]);
 assert.equal(f.holder.combatant.flags[M].shieldReactionOutcomes.length,1);
 assert.equal(f.entries(f.holder).length,blocked?1:0);assert.equal(f.holder.combatant.flags['pf2e-reaction'].state,!blocked);
 assert.deepEqual(f.entries(f.target),[]);assert.equal(f.target.combatant.flags['pf2e-reaction'].state,true);
 assert.match(f.render(message).text,blocked?/已格挡.*反应已用/:/没格挡.*反应已退回/);assert.equal(f.render(message).buttons.length,0);
});

test('a borrowed shield review on the original roll respects both token and card visibility',async()=>{
 const f=fixture(),roll={id:'roll',isDamageRoll:true,flags:{pf2e:{}},rolls:[{}]};f.game.messages.set(roll.id,roll);
 await f.budget.applyDamage(f.target.actor,f.params,async()=>f.target.actor);
 const gm=f.render(roll);assert.equal(gm.buttons.length,2);assert.equal(gm.saved,'');
 f.game.user=f.player;f.holder.token.object={isVisible:true};assert.equal(f.render(roll).text,'');
 f.holder.actor.owners.push(f.player);assert.match(f.render(roll).text,/武罗.*罗格斯/);assert.equal(f.render(roll).buttons.length,0);
 for(const token of [f.holder.token,f.target.token]){token.hidden=true;assert.equal(f.render(roll).text,'');token.hidden=false;}
 roll.whisper=[f.gm.id];assert.equal(f.render(roll).text,'');delete roll.whisper;
 roll.blind=true;assert.equal(f.render(roll).text,'');delete roll.blind;
 f.game.user=f.gm;f.game.combat.turn=0;assert.equal(f.render(roll).text,'');await click(gm.buttons[1]);
 assert.equal(f.entries(f.holder)[0].shield.state,'pending');assert.equal(f.entries(f.target).length,0);
});

test('a private Warden receipt stays off the public roll for the payer, then GM falls back when the receipt is deleted',async()=>{
 const f=fixture(),roll={id:'roll',isDamageRoll:true,flags:{pf2e:{}},rolls:[{}]};f.game.messages.set(roll.id,roll);
 const message=await f.budget.applyDamage(f.target.actor,f.params,p=>f.apply(p,{damage:0,content:'unknown damage statement'}));
 message.whisper=[f.gm.id];f.holder.actor.owners.push(f.player);f.game.user=f.player;
 assert.equal(f.render(message).text,'');assert.equal(f.render(roll).text,'');
 f.game.user=f.gm;f.game.messages.delete(message.id);
 const gm=f.render(roll);assert.equal(gm.buttons.length,2);await click(gm.buttons[1]);
 assert.match(f.render(roll).text,/武罗.*罗格斯.*反应已退回/);
});

test('a historical boolean Warden outcome leaves the native receipt as the only status',async()=>{
 const f=fixture(),message=await f.budget.applyDamage(f.target.actor,f.params,f.apply);
 const flags=f.holder.combatant.flags[M];flags.reactionBudget.entries=[];
 const [outcome]=flags.shieldReactionOutcomes;assert.equal(outcome.warden,true);outcome.gmDecision=true;
 const view=f.render(message);assert.equal(view.nodes.length,1);assert.match(view.text,/格挡反应已用/);assert.deepEqual(view.buttons,[]);
});

for(const damage of [11,0])test(`borrowed shield with ${damage} receipt damage spends the holder reaction once and preserves the native target`,async()=>{
 const f=fixture(),message=await f.budget.applyDamage({...f.target.actor},f.params,p=>f.apply(p,{damage}));
 assert.deepEqual(f.entries(f.target),[]);
 assert.equal(f.entries(f.holder).length,1);assert.equal(f.entries(f.holder)[0].shield.state,'used');
 assert.equal(f.entries(f.holder)[0].shield.messageId,message.id);
 assert.match(f.render(message).text,new RegExp(`罗格斯.*武罗.*${damage}`));
 assert.equal(f.render(message).saved,'');assert.deepEqual(f.errors,[]);
});

test('a GM-run recipient covered by a player Shield Warden still spends the holder reaction',async()=>{
 const f=fixture();f.target.actor.hasPlayerOwner=false;
 assert.equal(f.budget.needsDamage(f.target.actor,f.params),true);
 await f.budget.applyDamage(f.target.actor,f.params,f.apply);
 assert.equal(f.entries(f.holder).length,1);assert.equal(f.entries(f.holder)[0].shield.state,'used');assert.deepEqual(f.errors,[]);
});
test('a GM-run Shield Warden holder keeps the borrowed-shield receipt without a reaction ledger',async()=>{
 const f=fixture();f.holder.actor.hasPlayerOwner=false;
 const message=await f.budget.applyDamage(f.target.actor,f.params,f.apply);
 assert.deepEqual(f.entries(f.holder),[]);assert.equal(message.flags[M].shieldWarden.holderActorId,f.holder.actor.id);
 assert.match(f.render(message).text,/罗格斯.*武罗/);assert.deepEqual(f.errors,[]);
});

test('a recipient-only player hands the original damage back to the GM before health or reactions change',async()=>{
 const f=fixture();f.game.user=f.player;
 await assert.rejects(f.budget.applyDamage(f.target.actor,f.params,f.apply),/请 GM.*伤害卡.*本次尚未扣血/);
 assert.equal(f.calls(),0);assert.equal(f.notices.length,1);
 assert.deepEqual(f.entries(f.holder),[]);assert.deepEqual(f.entries(f.target),[]);
});

test('native Undo shows the check on the original card after the effect is gone, without saving private names to its content',async()=>{
 const f=fixture(),message=await f.budget.applyDamage(f.target.actor,f.params,f.apply);
 message.flags.pf2e.appliedDamage.isReverted=true;
 assert.match(f.render(message).text,/罗格斯.*11.*HP.*武罗.*盾牌生命值待 GM 确认.*反应已用/);
 assert.match(f.render(message).text,/确认.*实际.*扣/);assert.equal(f.render(message).saved,'');
 f.shield.sheet={opened:0,render(){this.opened++}};f.shield.testUserPermission=user=>user.isGM;
 const [status,buttons]=f.render(message).nodes[0].children;
 assert.equal(status.className,'tpa-card-status');assert.equal(buttons.className,'message-buttons tpa-card-buttons');
 assert.equal(buttons.children[0].textContent,'查看盾牌');assert.equal(buttons.children[0].dataset.visibility,'owner');
 buttons.children[0].click({});assert.equal(f.shield.sheet.opened,1);delete f.shield.sheet;
 f.game.user=f.bystander;assert.equal(f.render(message).text,'');
 f.game.user=f.player;message.blind=true;assert.equal(f.render(message).text,'');
 message.blind=false;f.holder.token.hidden=true;assert.equal(f.render(message).text,'');
 assert.equal(f.entries(f.holder).length,1);assert.equal(f.entries(f.target).length,0);
});

for(const input of ['expired','ambiguous','replaced-shield','wrong-source','wrong-shield','wrong-token'])test(`unresolved Shield Warden override (${input}) stops before damage or payment`,async()=>{
 const f=fixture();f.connectPlayer();
 if(input==='expired')f.effect.isExpired=true;
 if(input==='ambiguous')f.target.actor.items.set('other',{...f.effect,id:'other'});
 if(input==='replaced-shield')f.holder.actor.heldShield={id:'other',uuid:'Actor.holder.Item.other',type:'shield'};
 if(input==='wrong-source')f.feat.sourceId='Compendium.other.feats.Item.imitation';
 if(input==='wrong-shield')f.effect.system.context.origin.item='Actor.other.Item.shield';
 if(input==='wrong-token')f.effect.system.context.origin.token=f.target.token.uuid;
 await assert.rejects(f.budget.applyDamage(f.target.actor,f.params,f.apply),/待 GM 确认.*本次尚未扣血/);
 assert.equal(f.calls(),0);assert.equal(f.game.messages.size,0);assert.equal(f.notices.length,1);
 assert.deepEqual(f.entries(f.holder),[]);assert.deepEqual(f.entries(f.target),[]);
});

test('a matching effect name without the active prepared shield override leaves other shield automation alone',async()=>{
 const f=fixture();f.effect.system.rules[0].key='RollOption';
 await f.budget.applyDamage(f.target.actor,f.params,f.apply);
 assert.equal(f.calls(),1);assert.equal(f.notices.length,0);
 assert.equal(f.entries(f.target).length,1);assert.equal(f.entries(f.holder).length,0);
});

test('a proven block with no recorded shield damage does not claim that hardness absorbed everything',async()=>{
 const f=fixture();f.game.i18n.localize=k=>k.endsWith('DamagedForNShield')?'{actor}受到{hpDamage}点伤害，盾吸收{absorbedDamage}点。':k;
 const message=await f.budget.applyDamage(f.target.actor,f.params,p=>f.apply(p,{damage:0,content:'<section class="damage-taken"><span class="statements">罗格斯受到11点伤害，盾吸收6点。</span></section>'}));
 assert.equal(f.entries(f.holder)[0].shield.state,'used');assert.match(f.render(message).text,/未列出盾伤/);assert.doesNotMatch(f.render(message).text,/盾伤 0/);
});

for(const mode of ['external-tracker','outside-encounter'])test(`verified receipt with ${mode} keeps native accounting`,async()=>{
 const f=fixture();if(mode==='external-tracker')f.game.modules.set('pf2e-auto-action-tracker',{active:true});else f.game.combat.started=false;
 const message=await f.budget.applyDamage(f.target.actor,f.params,f.apply);
 assert.deepEqual(f.entries(f.holder),[]);assert.deepEqual(f.entries(f.target),[]);assert.match(f.render(message).text,/罗格斯.*武罗.*11/);
});

test('the owner of both actors can use the GM budget with their own prepaid Shield Block',async()=>{
 const f=fixture();f.holder.actor.owners.push(f.player);f.connectPlayer();
 const {actor,token,combatant}=f.holder;
 const item={id:'block',uuid:actor.uuid+'.Item.block',actor,type:'feat',sourceId:'Compendium.pf2e.feats-srd.Item.jM72TjJ965jocBV8',system:{actionType:{value:'reaction'}}};
 actor.items.set(item.id,item);
 const card={id:'payment',author:f.player,actor,item,speaker:{scene:'scene',token:token.id,actor:actor.id},flags:{pf2e:{origin:{uuid:item.uuid,actor:actor.uuid,type:'feat'}},[M]:{reactionBudget:{epoch:'combat:2',actorUuid:actor.uuid,combatantId:combatant.id}}}};
 f.game.messages.set(card.id,card);combatant.flags[M]={reactionBudget:{epoch:'combat:2',entries:[{type:'reaction',slug:'shield-block',cost:1,msgId:card.id}]}};
 const result=await f.budget.applyDamage(f.target.actor,f.params,p=>f.apply(p));
 assert.deepEqual(f.entries(f.target),[]);assert.equal(f.entries(f.holder).length,1);
 const [entry]=f.entries(f.holder);assert.equal(entry.msgId,card.id);assert.equal(entry.shield.messageId,result.id);assert.equal(entry.shield.state,'used');assert.deepEqual(f.errors,[]);
});

test('the GM independently rejects a recipient claim for a borrowed shield and a request without permission on both actors',async()=>{
 const f=fixture(),{actor,token}=f.target;
 const payload={nonce:'native-warden-rpc',epoch:'combat:2',actorUuid:actor.uuid,tokenUuid:token.uuid,shieldId:f.shield.id,combatId:'combat',combatantId:f.target.combatant.id};
 assert.equal((await f.remote('begin',payload,f.player)).ok,false);
 const correct={...payload,actorUuid:f.holder.actor.uuid,tokenUuid:f.holder.token.uuid,combatantId:f.holder.combatant.id,warden:{targetTokenId:token.id,targetActorUuid:actor.uuid,effectId:f.effect.id}};
 assert.equal((await f.remote('begin',correct,f.player)).ok,false);
 assert.deepEqual(f.entries(f.holder),[]);assert.deepEqual(f.entries(f.target),[]);
});

test('private text renders for an involved owner only when both tokens and their names are visible',async()=>{
 const f=fixture(),message=await f.budget.applyDamage(f.target.actor,f.params,f.apply);
 f.game.user=f.player;f.holder.token.object={isVisible:true};assert.match(f.render(message).text,/武罗/);
 f.game.pf2e={settings:{tokens:{nameVisibility:true}}};f.holder.token.playersCanSeeName=false;assert.doesNotMatch(f.render(message).text,/武罗/);
 f.holder.token.playersCanSeeName=true;f.holder.token.object.isVisible=false;assert.doesNotMatch(f.render(message).text,/武罗/);
 message.whisper=[f.gm.id];f.holder.token.object.isVisible=true;assert.equal(f.render(message).text,'');
});

test('a recipient who cannot update the GM receipt gets no native Undo, including after a rerender with a hidden holder',async()=>{
 const f=fixture(),message=await f.budget.applyDamage(f.target.actor,f.params,f.apply);
 message.canUserModify=(user,action)=>user===f.gm&&action==='update';
 f.game.user=f.player;f.holder.token.object={isVisible:true};
 const result=f.render(message);assert.equal(result.undo,false);assert.match(result.text,/请 GM 撤销/);assert.equal(result.saved,'');
 f.holder.token.hidden=true;
 const hidden=f.render(message);assert.equal(hidden.undo,false);assert.doesNotMatch(hidden.text,/罗格斯|武罗/);
});

test('GM and recipient-owned chat keep Undo, ordinary GM damage also requires a writable message',async()=>{
 const f=fixture(),message=await f.budget.applyDamage(f.target.actor,f.params,f.apply);
 message.canUserModify=(_user,action)=>action==='update';
 assert.equal(f.render(message).undo,true);f.game.user=f.player;f.holder.token.object={isVisible:true};
 assert.equal(f.render(message).undo,true);assert.doesNotMatch(f.render(message).text,/请 GM 撤销/);
 delete message.flags[M].shieldWarden;message.canUserModify=()=>false;
 assert.equal(f.render(message).undo,false);assert.match(f.render(message).text,/请 GM 撤销/);
});

test('a historical borrowed shield receipt without a combatant outcome still explains what Undo restores',async()=>{
 const f=fixture(),message=await f.budget.applyDamage(f.target.actor,f.params,f.apply);
 f.holder.token.combatant=null;message.flags.pf2e.appliedDamage.isReverted=true;
 const {text}=f.render(message);
 assert.match(text,/11.*HP/);assert.match(text,/武罗.*盾牌生命值待 GM 确认/);
 assert.match(text,/撤销伤害不会返还.*反应/);assert.doesNotMatch(text,/反应已用/);
 message.flags.pf2e.appliedDamage.updates=[{path:'system.attributes.hp.temp',value:3}];
 assert.match(f.render(message).text,/3.*临时 HP/);assert.doesNotMatch(f.render(message).text,/恢复了? 11/);
});

for(const kind of ['伤害','治疗','自盾','持续伤害'])test(`ordinary ${kind} receipts require both the recipient and the original message permission`,async()=>{
 const f=fixture(),message=await f.budget.applyDamage(f.target.actor,f.params,f.apply),applied=message.flags.pf2e.appliedDamage;
 delete message.flags[M].shieldWarden;
 applied.isHealing=kind==='治疗';if(kind!=='自盾')applied.shield=null;
 if(kind==='持续伤害'){applied.persistent=['condition'];applied.updates=[];}
 f.game.user=f.player;message.canUserModify=()=>false;
 assert.equal(f.render(message).undo,false);assert.match(f.render(message).text,/请 GM 撤销/);
 message.canUserModify=()=>true;assert.equal(f.render(message).undo,true);
 f.game.user=f.bystander;assert.equal(f.render(message).undo,false);
 f.game.user=f.player;applied.uuid='Actor.other';assert.equal(f.render(message).undo,false);
 message.blind=true;assert.equal(f.render(message).text,'');
 message.blind=false;message.whisper=[f.gm.id];assert.equal(f.render(message).text,'');
});

test('an unrelated same-name effect leaves an actual personal shield on its ordinary native budget',async()=>{
 const f=fixture(),actor=f.target.actor;
 actor.heldShield={id:'personal',uuid:actor.uuid+'.Item.personal',actor};actor.items.set('personal',actor.heldShield);
 actor.attributes.shield.itemId='personal';
 await f.budget.applyDamage(actor,f.params,p=>f.apply(p,{damage:0}));
 assert.equal(f.entries(f.holder).length,0);assert.equal(f.entries(f.target)[0].shield.state,'used');
});
