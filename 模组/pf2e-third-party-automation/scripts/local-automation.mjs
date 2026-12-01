import {MODULE_ID} from './rules.mjs';
import {BOB2_AUTOMATION_WORLDS, SOG_PILGRIM_WORLDS} from './world-gates.mjs';
import {createPanel, createUsageExecutor, executeActorAction, onFullRest} from './runtime.mjs';
import {createMaintenance} from './maintenance.mjs';
import {createDirtyMaintenance} from './maintenance-events.mjs';
import {createRuneTransfer, RUNE_TRANSFER_KEY} from './rune-transfer.mjs';
import {createFortressRuleCompatibility} from './fortress-rule-compat.mjs';
import {createEldamonDataRepair} from './eldamon-data-repair.mjs';
import {createCampaignFeats} from './campaign-feats.mjs';
import {buildAvWaveRepair} from './av-wave-repair.mjs';
import {buildKnownWeaknessRepair} from './party-automation.mjs';
import {createNativeChooser, isActiveGM} from './native-context.mjs';
import {createNativeOwnerOperations} from './native-owner-operations.mjs';
import {defaultUsageAction, isActualUseMessage, registerUsageEvents, reportError, USE_ACTION_OPTION} from './usage-events.mjs';
import {createActivityResultLifecycle} from './activity-result-lifecycle.mjs';
import {createCounterPerformance} from './counter-performance.mjs';
import {createDeathsCall} from './deaths-call.mjs';
import {createBravery} from './bravery.mjs';
import {createPremonitionOfAvoidance} from './premonition-of-avoidance.mjs';
import {createBob2SwashbucklerProvider} from './bob2-swashbuckler.mjs';
import {bolsterMindCheckContext} from './bob2-rule-links.mjs';
import {createBardFamiliarProvider} from './bard-familiar.mjs';
import {createWeaponSurgeAutomation} from './weapon-surge.mjs';
import {createDeflectionRepair} from './transcendent-deflection-repair.mjs';
import {createThrallCharge} from './thrall-charge.mjs';
import {createScareToDeath} from './scare-to-death.mjs';
import {createSocialAutomation} from './social-automation.mjs';
import {createPilgrimRewards} from './sog-pilgrim-rewards.mjs';
import {createSunlitDawnAndShroud} from './sunlit-dawn-and-shroud.mjs';
import {UserFacingError} from './errors.mjs';

const values=collection=>Array.from(collection?.values?.()??collection??[]);
const nativeUse=message=>message?.flags?.pf2e?.origin?.rollOptions?.includes(USE_ACTION_OPTION)===true;

function nativeEntrypoints(game){
 const config=globalThis.CONFIG;
 return {
  checkRoll:typeof game.pf2e?.Check?.roll==='function',
  prepareStrike:typeof config?.PF2E?.Actor?.documentClasses?.character?.prototype?.prepareStrike==='function',
  applyDamage:typeof config?.Actor?.documentClass?.prototype?.applyDamage==='function',
 };
}

export function hasFullAutomationEntrypoints(game){
 const {checkRoll,prepareStrike,applyDamage}=nativeEntrypoints(game);
 return checkRoll&&prepareStrike&&applyDamage;
}

/** Start only the document, chat and local roll paths available on this client. */
export function startLocalAutomation({game,Hooks,fromUuid,libWrapper,socket,onError=reportError}){
 const config=globalThis.CONFIG;
 const native=nativeEntrypoints(game);
 const transport=typeof socket?.register==='function'&&typeof socket.executeAsUser==='function';
 const wrapper=typeof libWrapper?.register==='function';
 const check=wrapper&&native.checkRoll;
 const strikes=check&&native.prepareStrike;
 const useWrappers=wrapper&&typeof game.pf2e?.rollItemMacro==='function'&&typeof config?.ChatMessage?.documentClass?.prototype?.setFlag==='function'
  &&['feat','action','spell'].every(type=>typeof config?.PF2E?.Item?.documentClasses?.[type]?.prototype?.toMessage==='function');
 const runeRule=!!game.pf2e?.RuleElements?.custom?.[RUNE_TRANSFER_KEY];
 const dailies=game.modules.get('pf2e-dailies')?.active===true&&typeof game.dailies?.api?.registerCustomDailies==='function';
 const choose=createNativeChooser({game,send:(id,options)=>{
  if(!transport)throw new UserFacingError('请由使用者在角色卡上选择，结果待 GM 确认。');
  return socket.executeAsUser('native-choice',id,options);
 }});
 const deps={game,fromUuid,choose,onError};
 const registration={Hooks,socket:transport?socket:null};
 const rune=createRuneTransfer(deps);
 const campaign=createCampaignFeats(deps);
 const fortress=createFortressRuleCompatibility(deps);
 const eldamon=createEldamonDataRepair(deps);
 const legacy=createMaintenance({game,repair:actor=>executeActorAction(actor,'repair',{},game.user,{automatic:true})});
 const dirty=createDirtyMaintenance({enabled:()=>isActiveGM(game),onError,run:async scope=>{
  for(const actor of values(game.actors?.party?.members)){
   if(!isActiveGM(game))return;
   if(actor.type!=='character'||actor.flags?.[MODULE_ID]?.autoRepairDisabled||scope&&!scope.has(actor.uuid))continue;
   await legacy(actor);
   if(runeRule)await rune.maintain(actor);
   await eldamon.maintain(actor);
   await fortress.maintain(actor);
   for(const item of values(actor.items)){
    if(!isActiveGM(game)||actor.flags?.[MODULE_ID]?.autoRepairDisabled)break;
    const wave=buildAvWaveRepair(item);
    if(wave)await item.update(wave);
    const rules=buildKnownWeaknessRepair(item);
    if(rules)await item.update({[`flags.${MODULE_ID}.knownWeaknessBefore`]:structuredClone(item.system.rules),'system.rules':rules});
   }
  }
 }});
 fortress.register(registration);
 if(runeRule)rune.register(registration);
 const activityResults=createActivityResultLifecycle(deps);
 activityResults.register(registration);
 createDeathsCall(deps).register(registration);
 createCounterPerformance({...deps,damageReceiptsFor:activityResults.damageReceiptsFor}).register(registration);
 // Contingent Shroud needs no transport; Sunlit Dawn does nothing without socketlib.
 createSunlitDawnAndShroud(deps).register(registration);

 const checkLinks=check&&BOB2_AUTOMATION_WORLDS.has(game.world?.id);
 const bravery=wrapper&&BOB2_AUTOMATION_WORLDS.has(game.world?.id)&&typeof config?.Item?.documentClass?._preCreateOperation==='function';
 if(bravery)createBravery(deps).register({Hooks,libWrapper});
 if(check){
  const premonition=createPremonitionOfAvoidance({...deps,Hooks});
  const swashbuckler=createBob2SwashbucklerProvider(deps);
  const familiar=createBardFamiliarProvider(deps);
  const surge=createWeaponSurgeAutomation(deps);
  swashbuckler.register(registration);
  libWrapper.register(MODULE_ID,'game.pf2e.Check.roll',function(wrapped,...args){
   const withSurge=(...roll)=>surge.interceptCheck(wrapped,...roll);
   const withFamiliar=(modifier,context={},...rest)=>familiar.interceptCheck(withSurge,modifier,checkLinks?bolsterMindCheckContext(context):context,...rest);
   if(!checkLinks)return withFamiliar(...args);
   const withPanache=(...roll)=>game.users.activeGM?swashbuckler.interceptCheck(withFamiliar,...roll):withFamiliar(...roll);
   return premonition.interceptCheck(withPanache,...args);
  },'WRAPPER');
  if(strikes){
   // Local damage has no composite activity to link to a previous attack card.
   libWrapper.register(MODULE_ID,'CONFIG.PF2E.Actor.documentClasses.character.prototype.prepareStrike',function(wrapped,...args){
    const strike=wrapped(...args),first=strike?.variants?.[0]?.roll;
    surge.wrapStrike(strike,this);
    if(typeof first==='function')for(const alias of ['attack','roll'])if(strike[alias]===first)strike[alias]=strike.variants[0].roll;
    return strike;
   },'WRAPPER');
   for(const actor of values(game.actors))if(actor.type==='character')actor.reset();
  }
 }

 const restRoll=createNativeOwnerOperations({...deps,scope:'rest'});
 restRoll.register(registration);
 const rest=createUsageExecutor({choose,runNative:restRoll.run});
 const ownerChecks=transport&&native.checkRoll;
 const socialRoll=ownerChecks?createNativeOwnerOperations({...deps,scope:'social'}):null;
 const social=socialRoll&&createSocialAutomation({...deps,runNative:socialRoll.run});
 const scare=ownerChecks?createScareToDeath(deps):null;
 const repairWeapon=ownerChecks&&typeof game.pf2e?.actions?.repair==='function';
 if(ownerChecks){
  socialRoll.register(registration);
  scare.register(registration);
  if(repairWeapon)createDeflectionRepair(deps).register(registration);
 }
 if(transport)createThrallCharge(deps).register(registration);
 const actions=[];
 if(runeRule)actions.push(rune);
 if(ownerChecks)actions.push(social,scare);
 function resolveAction(item,message){
  if(!game.users.activeGM)return;
  if(!transport&&(!isActiveGM(game)||message&&message.author?.id!==game.user.id))return;
  // Without the toMessage wrapper, a display card can't prove an actual Use.
  if(message&&!(useWrappers?isActualUseMessage(message):nativeUse(message)))return;
  if(native.checkRoll&&defaultUsageAction(item)==='rest')return 'rest';
  for(const provider of actions){
   const route=provider.resolveAction(item);
   if(route)return route;
  }
 }
 Hooks.on('preCreateChatMessage',message=>{
  const item=message.item;
  if(!nativeUse(message)||!item||!resolveAction(item)||message.flags?.[MODULE_ID]?.usageInput)return;
  const targetUuids=values(game.user.targets).map(t=>(t.document??t).uuid).filter(Boolean);
  message.updateSource({[`flags.${MODULE_ID}.usageInput`]:{actualUse:true,targetUuids}});
 });
 // Paid actions keep their original PF2e frequency and spell consumption.
 registerUsageEvents({game,Hooks,fromUuid,libWrapper:useWrappers?libWrapper:null,resolveAction,requiresActualUse:()=>true,tracksFrequency:null,
  executeUsage:ctx=>ctx.action==='rest'?rest(ctx):actions.find(p=>p.resolveAction(ctx.item)===ctx.action).executeUsage(ctx)});

 const pilgrimWorld=SOG_PILGRIM_WORLDS.has(game.world?.id);
 const pilgrimCards=transport&&pilgrimWorld&&values(config?.Dice?.rolls).some(cls=>cls.name==='DamageRoll');
 const panelActions={inspectKeenEye:campaign.inspectKeenEye,repairKeenEye:campaign.repairKeenEye};
 const ready=pilgrimCards?createPilgrimRewards(deps).then(pilgrim=>{
  pilgrim.register(registration);return {...panelActions,pilgrim};
 }):Promise.resolve(panelActions);
 const manual=[
  '组合施法、消耗次数的活动和伤害反应请从动作或伤害卡继续。先看卡上已扣的次数、法术位、反应和已应用的伤害，再处理附加效果。',
  '使用断天剑·碎地拳时，带实际使用标记的动作卡可用于选定武器。',
 ];
 if(!native.checkRoll)manual.push('PF2e 的 Check.roll 接口不可用。昼夜规律师、肝胆俱裂和无需惊慌的检定请手动掷骰，结果待 GM 确认。');
 else if(ownerChecks)manual.push('昼夜规律师、肝胆俱裂和无需惊慌可从实际使用卡发起，由原操作者投骰。');
 else manual.push('肝胆俱裂、无需惊慌等跨拥有者的掷骰和选择请各自在角色卡完成，结果待 GM 确认。主 GM 可在维护面板进行昼夜规律师的部分休息检定。');
 if(!strikes)manual.push('请在打击前手动调整本次修正，激发武器在该次打击后处理。');
 if(!native.applyDamage)manual.push('PF2e 的 applyDamage 接口不可用。请按已有伤害结果手动结算抗力与生命值。');
 manual.push(dailies?'持有相应专长时，可从 Dailies 的「每日准备」选择魔法物品传奇或能量调谐。':'每日准备可由 GM 在第三方维护中选择魔法物品传奇和能量调谐。奥术演化请手动准备。');
 if(pilgrimWorld&&!pilgrimCards)manual.push('巡礼奖励的次数、效果和伤害请在物品卡上手动处理。');
 const capabilities={
  mode:'local',
  interfaces:{dailies,libWrapper:wrapper,socketlib:transport},
  native,
  features:{nativeActions:true,partyMaintenance:true,runeRule,dailies,nativeUseCapture:useWrappers,weaponSurge:strikes,
   accompanist:check,checkChoices:!!checkLinks,bravery,ownerChecks,deflectionRepair:repairWeapon,pilgrim:pilgrimCards},
  manual,
 };
 const request=async(actorUuid,action,payload)=>{
  const user=game.user;
  const actor=await fromUuid(actorUuid);
  if(!isActiveGM(game)||game.user!==user||actor?.uuid!==actorUuid)throw new UserFacingError('请由当前主 GM 打开这张角色卡的第三方维护。');
  return executeActorAction(actor,action,payload,user);
 };
 const panel=createPanel(request);
 return {capabilities,ready,request,maintenance:actor=>dirty.request(actor?.uuid??null),
  open:actor=>{
   if(!isActiveGM(game))throw new UserFacingError('请由当前主 GM 打开角色卡的第三方维护。');
   return panel(actor);
  },
  onLocalFullRest:async actor=>{
   // PF2e emits this hook only on the client that actually completed the rest.
   if(actor?.type!=='character'||!actor.testUserPermission?.(game.user,'OWNER'))return;
   return onFullRest(actor,(_uuid,action,payload)=>executeActorAction(actor,action,payload,game.user));
  },
 };
}
