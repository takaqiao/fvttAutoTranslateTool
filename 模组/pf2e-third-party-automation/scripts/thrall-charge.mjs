import {MODULE_ID,hasSource} from './rules.mjs';
import {SerialActions,requireOwner} from './runtime.mjs';
import {isActiveGM,publicTargetName,upsertOwnedEffect} from './native-context.mjs';
import {ownedLivingThrall,inRange} from './thrall-automation.mjs';
import {UserFacingError,failedReply,replyError} from './errors.mjs';

export const THRALL_CHARGE_SPELL='Compendium.pf2e.spells-srd.Item.NWDTNTpfPEc821pu';
export const THRALL_CHARGE_EFFECT='Compendium.pf2e.spell-effects.Item.Wd1fYphfUNpZlgcH';
// Summons Assistant 2.20.6 adds this to the caster's first target once its
// setting lookup works; it must never stack with the native effect.
export const SUMMONS_THRALL_CHARGE_EFFECT='Compendium.pf2e-summons-assistant.pf2e-summons-assistant-items.Item.zFyeEWPXwfeQgYku';
const KEY='thrall-charge',PATH=`flags.${MODULE_ID}.thrallCharge`;
const DESTROY_OPTION='thrall-charge:destroy-thrall',CAST_OPTION='origin:action:slug:cast-a-spell';
const CHARGE_SLUGS=new Set(['spell-effect-thrall-charge','effect-thrall-charge']);
const values=collection=>Array.from(collection?.values?.()??collection??[]);
const authorId=message=>message?.author?.id??message?.user?.id??message?.user;
const marker=document=>document?.flags?.[MODULE_ID]?.thrallCharge;
const chargeEffect=item=>item?.type==='effect'&&(hasSource(item,THRALL_CHARGE_EFFECT)||hasSource(item,SUMMONS_THRALL_CHARGE_EFFECT)||CHARGE_SLUGS.has(item.system?.slug));
const ownEffect=actor=>values(actor?.items).find(item=>item.type==='effect'&&item.flags?.[MODULE_ID]?.nativeEffectKey===KEY&&marker(item));
const extraDice=rank=>rank>=10?4:rank>=6?3:rank>=2?2:1;
const damageOption=castId=>`${MODULE_ID}:thrall-charge:${castId}`;
const attackOption=id=>`${MODULE_ID}:bear-attack:${id}`;

// 2.20.6 registers the setting but reads a different key in its chat hook.
// Only yield to the handler that actually applies the effect to its first target.
function summonsHandlesCharge(game,Hooks){
 const id='pf2e-summons-assistant';
 if(!game.modules?.get(id)?.active)return false;
 const callbacks=Hooks?.events?.preCreateChatMessage??[];
 return callbacks.some(({fn})=>{
  if(typeof fn!=='function')return false;
  const source=Function.prototype.toString.call(fn);
  return /message\?\.item\?\.slug\s*===\s*"thrall-charge"\s*&&\s*game\.settings\.get\(MODULE_ID,\s*"necromancer\.thrall\.handle-thrall-charge"\s*\)/.test(source)
   &&source.includes('game.user.targets.first()')&&source.includes('EFFECTS.NECROMANCER.THRALL_CHARGE')
   &&source.includes('target.actor.createEmbeddedDocuments("Item", [effect])');
 })&&game.settings.get(id,'necromancer.thrall.handle-thrall-charge')===true;
}

function strikeRoll(message){
 const context=message?.flags?.pf2e?.context;
 if(context?.type==='attack-roll'&&context.action==='strike'&&context.domains?.includes('strike-attack-roll'))return 'attack';
 if(context?.type==='damage-roll'&&context.sourceType==='attack'&&context.domains?.includes('strike-damage'))return 'damage';
 return null;
}

/**
 * Thrall Charge: the active GM puts the native spell effect on one of the
 * caster's thralls and ends it after that thrall's next Strike. The Step is
 * left to the player.
 */
export function createThrallCharge({game,fromUuid=globalThis.fromUuid,choose,query=(...args)=>globalThis.foundry.applications.api.DialogV2.query(...args),onError=console.error}={}){
 const queue=new SerialActions(),handled=new Set(),wrapped=new WeakSet();let socket,hooks;

 // Only a native cast pushes the cast-a-spell option; posting the spell to
 // chat also records `casting` whenever the spell has a spellcasting entry.
 async function castContext(message){
  const pf2e=message.flags?.pf2e,origin=pf2e?.origin;
  if(origin?.type!=='spell'||!pf2e.casting||!origin.rollOptions?.includes(CAST_OPTION))return null;
  const spell=await fromUuid(origin.uuid),caster=spell?.actor;
  if(spell?.type!=='spell'||!hasSource(spell,THRALL_CHARGE_SPELL)||!caster||caster.uuid!==origin.actor)return null;
  const user=game.users.get(authorId(message));
  if(!user||!caster.testUserPermission(user,'OWNER'))return null;
  return {caster,user,rank:origin.castRank};
 }

 async function chooseCharge({caster,user,source,candidates,rank}){
  requireOwner(caster,user);
  const dice=`${extraDice(rank)}d6`;
  const targeted=values(user.targets).map(target=>target?.document??target).filter(token=>candidates.includes(token));
  const token=targeted.length===1?targeted[0]:candidates.length===1?candidates[0]:null;
  if(token){
   const mode=await choose({actor:caster,user,title:'奴仆冲锋',prompt:'是否在这次打击中摧毁奴仆',choices:[
    {value:'keep',label:`不摧毁：打击额外 ${dice} 伤害`},
    {value:'destroy',label:`摧毁：打击额外 ${dice} 伤害，伤害 +${rank} 状态加值，打击后移除奴仆`},
   ]});
   return {token,mode};
  }
  const options=candidates.map((candidate,i)=>{
   const name=publicTargetName(candidate,{game,user});
   const label=name==='目标'?`奴仆 ${i+1}`:name.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
   return `<option value="${i}">${label} · ${Math.round(source.object.distanceTo(candidate.object))} 尺</option>`;
  }).join('');
  const answer=await query(user,'input',{
   classes:['tpa-native-choice'],window:{title:'奴仆冲锋'},ok:{label:'确认冲锋'},
   content:`<label>冲锋的奴仆 <select name="thrall">${options}</select></label><p>打击额外造成 ${dice} 伤害。</p><label><input type="checkbox" name="destroy"> 打击后摧毁奴仆，伤害获得 +${rank} 状态加值</label>`,
   buttons:[{action:'cancel',type:'button',label:'取消'}],rejectClose:false,
  });
  if(answer==null||answer==='cancel')return {};
  const selected=candidates.find((_,i)=>String(i)===answer.thrall);
  if(!selected||typeof answer.destroy!=='boolean')throw Error('奴仆冲锋：所选奴仆或摧毁选项无效。');
  return {token:selected,mode:answer.destroy?'destroy':'keep'};
 }

 async function applyCharge(message,{caster,user,rank}){
  if(!Number.isInteger(rank)||rank<1||rank>10)throw Error('奴仆冲锋：施法卡没有记录有效的施放环级。');
  const scene=game.scenes.get(message.speaker?.scene),source=scene?.tokens.get(message.speaker?.token);
  if(source?.actor?.uuid!==caster.uuid)throw new UserFacingError('奴仆冲锋：施法卡没有记录施法者在场景中的指示物。');
  if(!source.object)throw new UserFacingError('奴仆冲锋：主GM当前没有打开施法者所在的场景，无法测量30尺内的奴仆。');
  const candidates=values(scene.tokens).filter(token=>ownedLivingThrall(token,caster)&&inRange(source,token));
  if(!candidates.length)throw new UserFacingError('奴仆冲锋：施法者30尺内没有属于自己的存活奴仆（奴仆需由 PF2e Summons Assistant 召出）。');
  const data=(await fromUuid(THRALL_CHARGE_EFFECT))?.toObject();
  const choiceSet=data?.system?.rules?.find(rule=>rule.key==='ChoiceSet'&&rule.rollOption===DESTROY_OPTION);
  if(!choiceSet)throw new UserFacingError('奴仆冲锋：找不到 PF2e 的奴仆冲锋法术效果或其中摧毁奴仆的选择。');

  const {token,mode}=await chooseCharge({caster,user,source,candidates,rank});
  if(!mode)return {status:'cancelled',rank,...(token?{thrallUuid:token.uuid}:{})};
  if(!isActiveGM(game)||game.users.get(user.id)!==user||!caster.testUserPermission(user,'OWNER'))throw Error('奴仆冲锋：施法者权限或主 GM 已改变。');
  if(scene.tokens.get(source.id)!==source||scene.tokens.get(token.id)!==token||!ownedLivingThrall(token,caster)||!inRange(source,token))throw new UserFacingError('奴仆冲锋：所选奴仆已离开范围或已被摧毁。');

  const destroy=mode==='destroy',thrall=token.actor;
  data.system.level={...data.system.level,value:rank};
  // A preset selection keeps PF2e from prompting on the GM client.
  choiceSet.selection=destroy?'yes':'no';
  for(const rule of data.system.rules)if(['DamageDice','FlatModifier'].includes(rule.key)&&rule.selector==='strike-damage')rule.predicate=[...(rule.predicate??[]),damageOption(message.id)];
  data._stats={...data._stats,compendiumSource:THRALL_CHARGE_EFFECT};
  data.flags={...data.flags,[MODULE_ID]:{...data.flags?.[MODULE_ID],thrallCharge:{messageId:message.id,casterUuid:caster.uuid,destroy,rank}}};
  // An earlier effect of ours is recreated too, so PF2e restarts its duration.
  const stale=values(thrall.items).filter(chargeEffect).map(item=>item.id);
  if(stale.length)await thrall.deleteEmbeddedDocuments('Item',stale);
  const effect=await upsertOwnedEffect(thrall,KEY,data);
  return {status:'applied',rank,destroy,thrallUuid:token.uuid,effectId:effect.id};
 }

 async function cast(message){
  if(marker(message)||handled.has(message.id))return;
  const context=await castContext(message);
  if(!context||marker(message)||handled.has(message.id)||summonsHandlesCharge(game,hooks))return;
  handled.add(message.id);
  return queue.run(context.caster.uuid,async()=>{
   let result;
   try{result=await applyCharge(message,context);}
   catch(error){await message.update({[PATH]:{status:'failed',rank:context.rank,error:error.message}}).catch(onError);throw error;}
   await message.update({[PATH]:result});
  });
 }

 async function finish(cast,token,effect){
  const charge=marker(effect),result=marker(cast);
  if(!isActiveGM(game)||result?.status!=='applied'||result.thrallUuid!==token.uuid||effect.id!==result.effectId||charge.messageId!==cast.id||charge.destroy!==result.destroy)return;
  await cast.update({[PATH]:{...result,status:'settling'}});
  if(!isActiveGM(game)||token.parent.tokens.get(token.id)!==token||ownEffect(token.actor)!==effect)throw new UserFacingError('奴仆冲锋：奴仆或主 GM 已改变，请看施法卡。');
  await effect.delete();
  if(charge.destroy){
   if(!isActiveGM(game)||token.parent.tokens.get(token.id)!==token)throw new UserFacingError('奴仆冲锋：效果已结束，指示物待 GM 确认。');
   await token.delete();
  }
  await cast.update({[PATH]:{...result,status:'done'}});
 }
 async function strike(message,kind){
  const token=game.scenes.get(message.speaker?.scene)?.tokens.get(message.speaker?.token),thrall=token?.actor;
  if(!ownEffect(thrall))return;
  return queue.run(thrall.uuid,async()=>{
   const effect=ownEffect(thrall),charge=marker(effect),cast=game.messages.get(charge?.messageId);
   if(!effect||!cast||marker(cast)?.status!=='applied'||marker(cast).thrallUuid!==token.uuid||marker(cast).effectId!==effect.id)return;
   const ctx=message.flags.pf2e.context,user=game.users.get(authorId(message)),caster=game.scenes.get(cast.speaker?.scene)?.tokens.get(cast.speaker?.token)?.actor;
   if(game.messages.get(message.id)!==message||message.speaker?.actor!==thrall.id||!caster?.testUserPermission(user,'OWNER')||!ownedLivingThrall(token,caster))return;
   if(kind==='attack'){
    if(!message.isCheckRoll)return;
    if(charge.attack||ctx.isReroll)return;
    await effect.update({[`${PATH}.attack`]:{messageId:message.id,outcome:ctx.outcome??null}});
    if(!['failure','criticalFailure'].includes(ctx.outcome))return;
   }else{
    const ids=(ctx.options??[]).filter(option=>typeof option==='string'&&option.startsWith(`${MODULE_ID}:bear-attack:`));
    const attack=game.messages.get(charge.attack?.messageId),weapon=attack?.item?.uuid??attack?.flags?.pf2e?.origin?.uuid,attackTarget=attack?.flags?.pf2e?.context?.target?.token;
    if(!message.isDamageRoll||!attack||!weapon||weapon!==(message.item?.uuid??message.flags.pf2e.origin?.uuid)||attackTarget!==ctx.target?.token||ids.length!==1||ids[0]!==attackOption(attack.id)||!ctx.options.includes(damageOption(cast.id)))return;
   }
   return finish(cast,token,effect);
  });
 }
 // PF2e sends the original attack context when damage is rolled from its card.
 // NPC strikes are rebuilt when their effects change; bind the current actions
 // in the click's capture phase, before PF2e reads them.
 function bindDamage(attack){
  const actor=attack.actor,token=game.scenes.get(attack.speaker?.scene)?.tokens.get(attack.speaker?.token);
  if(!actor||token?.actor!==actor||!ownEffect(actor))return;
  for(const strike of values(actor.system?.actions))for(const method of ['damage','critical']){
   const native=strike[method];if(typeof native!=='function'||wrapped.has(native))continue;
   const wrapper=function(params={},...rest){
    const charge=marker(ownEffect(actor)),original=game.messages.get(charge?.attack?.messageId);
    const weapon=original?.item?.uuid??original?.flags?.pf2e?.origin?.uuid;
    if(!original||!weapon||strike.item?.uuid!==weapon||params.checkContext!==original.flags?.pf2e?.context||original.speaker?.scene!==token.parent.id||original.speaker?.token!==token.id)return native.call(this,params,...rest);
    const options=new Set(params.options??[]);options.add(attackOption(original.id));options.add(damageOption(charge.messageId));
    return native.call(this,{...params,options},...rest);
   };
   wrapped.add(wrapper);strike[method]=wrapper;
  }
 }
 async function confirm(id,user){
  const cast=game.messages.get(id),context=cast&&await castContext(cast),result=marker(cast);
  if(!isActiveGM(game)||!context||!user||!user.isGM&&context.user.id!==user.id||!context.caster.testUserPermission(user,'OWNER')||result?.status!=='applied')return;
  const token=await fromUuid(result.thrallUuid);
  if(!token||token.parent?.tokens?.get(token.id)!==token||!ownedLivingThrall(token,context.caster))return;
  return queue.run(token.actor.uuid,async()=>{
   const effect=ownEffect(token.actor);
   if(effect&&marker(effect)?.messageId===id)await finish(cast,token,effect);
  });
 }
 function render(message,html){
  const root=html?.[0]??html;
  if(strikeRoll(message)==='attack'&&root?.addEventListener){
   bindDamage(message);root.addEventListener('click',()=>bindDamage(message),true);return;
  }
  const charge=marker(message);
  if(!charge||!root?.ownerDocument)return;
  const content=root.querySelector('.message-content')??root;
  if(charge.status==='settling'){const info=root.ownerDocument.createElement('p');info.textContent='奴仆冲锋正在结算。如已中断，效果与指示物待 GM 确认。';content.append(info);return;}
  if(charge.status!=='applied'||!game.user.isGM&&authorId(message)!==game.user.id)return;
  const help=root.ownerDocument.createElement('p');
  help.textContent=`移动奴仆并打击。从该攻击卡投伤害可加入 ${extraDice(charge.rank)}d6${charge.destroy?` 和 +${charge.rank} 状态加值`:''}。若手动掷伤害，请先加上加伤再在此确认。`;
  content.append(help);
  const button=root.ownerDocument.createElement('button');button.type='button';
  button.textContent=charge.destroy?'确认冲锋打击已结算并摧毁奴仆':'确认冲锋打击已结算，结束效果';
  button.addEventListener('click',async()=>{
   const yes=await globalThis.foundry.applications.api.DialogV2.confirm({window:{title:'奴仆冲锋'},content:'<p>请确认本次冲锋的打击及伤害已处理完毕。</p>',defaultYes:false});
   if(!yes)return;
   try{
    if(isActiveGM(game))await confirm(message.id,game.user);
    else {const result=await socket.executeAsUser('thrall-charge:finish',game.users.activeGM.id,message.id);if(!result.ok)throw replyError(result);}
   }catch(error){onError(error);}
  });
  content.append(button);
 }

 async function handleMessage(message){
  if(!isActiveGM(game))return;
  const kind=strikeRoll(message);
  if(kind)return strike(message,kind);
  if(message?.flags?.pf2e?.origin?.type==='spell')return cast(message);
 }

 // preCreateItem runs on the creating client, which may be a player's.
 function blockDuplicate(item){
  if(chargeEffect(item)&&!marker(item)&&ownEffect(item.parent))return false;
 }

 function register({Hooks,socket:channel}={}){
  hooks=Hooks;
  socket=channel;
  socket?.register('thrall-charge:finish',async function(id){
   try{await confirm(id,game.users.get(this.socketdata.userId));return {ok:true};}catch(error){return failedReply(error);}
  });
  const listeners=[
   ['renderChatMessageHTML',Hooks.on('renderChatMessageHTML',render)],
   ['createChatMessage',Hooks.on('createChatMessage',message=>handleMessage(message).catch(onError))],
   ['preCreateItem',Hooks.on('preCreateItem',blockDuplicate)],
  ];
  return()=>{for(const [name,id] of listeners)Hooks.off(name,id);};
 }

 return {register,handleMessage};
}
