import {createDualStrikeCriticalCompatibility,registerDualStrikeCriticalSettings} from './dual-strike-critical-compat.mjs';
import {createBob2SwashbucklerProvider,buildBob2SwashbucklerPatreonRepairs} from './bob2-swashbuckler.mjs';
import {createBob2RuleLinks,buildBob2RuleLinkRepairs} from './bob2-rule-links.mjs';
import {createMagusAnalysis} from './magus-analysis.mjs';
import {createCommunalHealing} from './communal-healing.mjs';
import {createCounterPerformance} from './counter-performance.mjs';
import {createDeathsCall} from './deaths-call.mjs';
import {createPremonitionOfAvoidance} from './premonition-of-avoidance.mjs';
import {createBravery} from './bravery.mjs';
import {createSalubriousMessagePrivacy,loadSalubriousWorkbench} from './salubrious-message-privacy.mjs';
import {createPilgrimRewards} from './sog-pilgrim-rewards.mjs';
import {activationOf} from './sog-pilgrim-rules.mjs';
import {createHpPools} from './exploration/hp-pool.mjs';
import {createQuickExploration} from './exploration/quick-entry.mjs';
import {registerClearTheWay} from './clear-the-way.mjs';
import {registerWhirlwindStrike} from './whirlwind-strike.mjs';
import {registerItemSourceCorrections} from './item-source-corrections.mjs';
import {registerAthleticStrategist,registerRepositionButton} from './athletic-strategist.mjs';
import {renderNativeDamageReceipt} from './shield-warden.mjs';
import {createDamageUndo} from './damage-undo.mjs';
import {createSunlitDawnAndShroud} from './sunlit-dawn-and-shroud.mjs';
import {resolveProviderAction} from './runtime.mjs';
import {renderSalubriousCard,filterSalubriousDamageContext} from './salubrious-kiss-chat.mjs';
import {registerQuietChat} from './quiet-chat.mjs';
import {MODULE_ID,findFeature} from './rules.mjs';
import {installDailiesCompatibility} from './dailies-compat.mjs';
import {registerThirdPartyDailies} from './dailies-integration.mjs';
import {registerCampaignDailies} from './daily-feats.mjs';
import {registerUsageEvents,defaultUsageAction,reportError} from './usage-events.mjs';
import {createNativeChooser,showNativeChoice,runDamagePipeline} from './native-context.mjs';
import {registerStrikeWrapper} from './strike-wrapper.mjs';
import {createDualStrikeAutomation} from './dual-strike-automation.mjs';
import {createCampaignFeats} from './campaign-feats.mjs';
import {createKnowledgeAutomation,buildKnowledgePatreonRepairs,buildHuntPreyPatreonRepairs} from './knowledge-automation.mjs';
import {createSocialAutomation} from './social-automation.mjs';
import {createThrallAutomation} from './thrall-automation.mjs';
import {createThrallCharge} from './thrall-charge.mjs';
import {createReactionChecks} from './reaction-checks.mjs';
import {createFearAutomation} from './fear-automation.mjs';
import {battleCryInitiativeProvider,registerBattleCrySetting} from './patreon-initiative-compat.mjs';
import {createScareToDeath} from './scare-to-death.mjs';
import {createSalubriousCheckScope} from './salubrious-kiss-check-scope.mjs';
import {createSalubriousExecutor} from './salubrious-kiss-executor.mjs';
import {createSalubriousKiss} from './salubrious-kiss.mjs';
import {createSalubriousDamageGuard} from './salubrious-kiss-damage-guard.mjs';
import {createTranscendentDeflection} from './transcendent-deflection.mjs';
import {createDeflectionRepair} from './transcendent-deflection-repair.mjs';
import {createReactionBudget,addWaiveReactionOption} from './reaction-budget.mjs';
import {createGlimpseCompat} from './glimpse-compat.mjs';
import {createGlimpseProvider} from './glimpse-of-redemption.mjs';
import {createSpiritualScarProvider,createSpiritualScarReceiptGuard} from './spiritual-scar.mjs';
import {createSpiritualScarFollowup} from './spiritual-scar-followup.mjs';
import {getNativeCastEvents} from './amp-cast-events.mjs';
import {createDestructiveBlock} from './destructive-block.mjs';
import {createDisarmingBlock} from './disarming-block.mjs';
import {createShieldBlockEvents} from './shield-block-events.mjs';
import {resolveShieldBlockSource,validateShieldBlockSource} from './shield-block-source.mjs';
import {createDisarmContext} from './disarm-context.mjs';
import {createDisarmRegrip} from './disarm-regrip.mjs';
import {createShieldDamageAdapter} from './shield-damage-adapter.mjs';
import {notifyNativeIWRStatus} from './native-iwr-status.mjs';
import {createNativeIWRLoader} from './native-iwr-loader.mjs';
import {createRuneTransfer,registerRuneTransferRuleElement} from './rune-transfer.mjs';
import {preserveDamageBypassOnAlter} from './native-damage-components.mjs';
import {createMetapowerProvider,preserveMetapowerOnAlter} from './metapower/provider.mjs';
import {createEldamonElectricityProvider,preserveElectricityOnAlter} from './eldamon-electricity-provider.mjs';
import {createEldamonBasicSettlement} from './eldamon-basic-settlement.mjs';
import {createFortressRuleCompatibility,buildFortressPatreonRepairs} from './fortress-rule-compat.mjs';
import {createEldamonDataRepair} from './eldamon-data-repair.mjs';
import {createMedicActions} from './medic-actions.mjs';
import {createBardFamiliarProvider} from './bard-familiar.mjs';
import {createDesperatePrayerProvider,hasOutstandingPrayerCredit} from './desperate-prayer.mjs';
import {createForceBarrageBridge} from './force-barrage.mjs';
import {createRoaringEffects} from './roaring-effects.mjs';
import {createRoaringApplause} from './roaring-applause.mjs';
import {createRoaringSustain} from './roaring-sustain.mjs';
import {createDefensiveAdvance} from './defensive-advance.mjs';
import {buildDefensiveAdvancePatreonRepairs,defensiveAdvanceStartupCompatibility} from './defensive-advance-compat.mjs';
import {createEldamonVoltageProvider} from './eldamon-voltage-executor.mjs';
import {createSpellCombination} from './spell-combination.mjs';
import {createNativeTargetSaves} from './native-target-saves.mjs';
import {createAvAutomation,buildAvPatreonRepairs} from './av-automation.mjs';
import {createPartyAutomation,buildPartyPatreonRepairs,PARTY_SOURCES} from './party-automation.mjs';
import {createConfigurationMaintenance} from './config-maintenance.mjs';
import {createMaintenance} from './maintenance.mjs';
import {createDirtyMaintenance,isUnrelatedMaintenanceUpdate,COSMETIC_USER_FIELDS} from './maintenance-events.mjs';
import {createActivityResultLifecycle} from './activity-result-lifecycle.mjs';
import {createWeaponSurgeAutomation} from './weapon-surge.mjs';
import {createNativeOwnerOperations} from './native-owner-operations.mjs';
import {createCycleCoordinator} from './cycle-coordinator.mjs';
import {createCycleAutomation,addCycleReactionButtons} from './cycle-automation.mjs';
import {createPanel,createUsageExecutor,executeActorAction,onFullRest,trackCircadianNight,expireCycles,requireOwner,SerialActions} from './runtime.mjs';
import {BOB2_AUTOMATION_WORLDS,DEFENSIVE_ADVANCE_WORLDS,DESPERATE_PRAYER_WORLDS,FORCE_BARRAGE_WORLDS,ROARING_APPLAUSE_WORLDS,SOG_PILGRIM_WORLDS,SPIRITUAL_SCAR_WORLDS} from './world-gates.mjs';
import {registerWorldAutomationSettings} from './world-automation-settings.mjs';
import {hasMaintenanceGap} from './maintenance-gap.mjs';
import {startLocalAutomation,hasFullAutomationEntrypoints} from './local-automation.mjs';
import {UserFacingError,createModuleSocket,failedReply,replyError} from './errors.mjs';
let socket,coordinator,cycle,maintenance,configuration,reactionBudget,providers=[];
let localAutomation,cycleRollAvailable=false;
const report=error=>reportError(error);
const onRulesChanged=()=>{
 if(game.modules.get('patreon-v3')?.active)ui.notifications.warn('Patreon 世界规则已更新。请在线客户端刷新以读取新规则。',{permanent:true});
};
const glimpseCompat=createGlimpseCompat({game,fromUuid});
glimpseCompat.register({Hooks});
registerQuietChat({Hooks});
// Built on first use: module scripts load while `game` is Foundry's placeholder,
// and socketlib.ready can fire inside socketlib's init before ours.
let damageUndo;
const undo=()=>damageUndo??=createDamageUndo({game});
Hooks.once('init',()=>{
 registerItemSourceCorrections({game});
 registerWorldAutomationSettings({game,getMaintenance:()=>configuration});
 registerDualStrikeCriticalSettings(game);
 registerBattleCrySetting(game);
 // World documents are prepared before setup; wrap rule preparation first.
 registerAthleticStrategist();
});
Hooks.once('setup',()=>{
 installDailiesCompatibility(game);
 registerThirdPartyDailies(game);
 registerCampaignDailies(game);
 registerRuneTransferRuleElement(game);
});
Hooks.once('socketlib.ready',()=>{
 if(typeof globalThis.socketlib?.registerModule!=='function')return;
 const connection=globalThis.socketlib.registerModule(MODULE_ID);
 if(typeof connection?.register!=='function'||typeof connection.executeAsUser!=='function')return;
 socket=createModuleSocket(connection,game.userId);
 undo().register({socket});
 socket.register('native-choice',async function(payload){
  if(this.socketdata.userId!==game.users.activeGM?.id)throw Error('只有当前主GM可以请求规则选择。');
  const actor=await fromUuid(payload.actorUuid);requireOwner(actor,game.user);
  return showNativeChoice({title:payload.title,prompt:payload.prompt,choices:payload.choices,cancel:payload.cancel});
 });
 socket.register('action',async function(actorUuid,action,payload){
  try{
   if(game.user!==game.users.activeGM)throw Error('操作必须由当前主GM执行。');
   const actor=await fromUuid(actorUuid),user=game.users.get(this.socketdata.userId);
   return {ok:true,value:await executeActorAction(actor,action,payload,user)};
  }catch(error){return failedReply(error);}
 });
 for(const method of ['claim','complete'])socket.register(`cycle-${method}`,async function(payload){
  try{
   if(game.user!==game.users.activeGM)throw Error('操作必须由当前主GM执行。');
   return {ok:true,value:await coordinator[method](payload,game.users.get(this.socketdata.userId))};
  }catch(error){return failedReply(error);}
 });
 socket.register('cycle-trait',async function(actorUuid,choices){
  if(!game.users.get(this.socketdata.userId)?.isGM)throw Error('只有执行GM可以请求反应特征选择。');
  const actor=await fromUuid(actorUuid);requireOwner(actor,game.user);
  return showNativeChoice({title:'循环能量',prompt:`${actor.name}：触发效果同时具有命能和虚能，请选择循环的能量。`,choices:choices.filter(c=>['void','vitality'].includes(c.trait)).map(c=>({value:c.trait,label:c.trait==='void'?'虚能':'命能'}))});
 });
});
const rpc=async(method,...args)=>{
 if(!socket||!game.users.activeGM)throw new UserFacingError('需要在线GM与socketlib才能自动结算。');
 const result=await socket.executeAsUser(method,game.users.activeGM.id,...args);
 if(!result.ok)throw replyError(result);return result.value;
};
const request=async(actorUuid,action,payload)=>{
 return rpc('action',actorUuid,action,payload);
};
const panel=createPanel(request);
const open=actor=>{if(!game.user.isGM)throw new UserFacingError('维护面板仅供GM排错；请直接使用技能或每日准备。');return panel(actor);};
async function useCycleFromCard(actor,source){
 requireOwner(actor,game.user);
 const item=findFeature(actor,'cycle');if(!item)throw new UserFacingError('没有循环能量。');
 const message=await item.toMessage(null,{create:false,actualUse:true});
 message.updateSource({[`flags.${MODULE_ID}.cycleDamage`]:source});
 return ChatMessage.create(message.toObject());
}
Hooks.once('ready',async()=>{
 registerClearTheWay({game,Hooks});
 registerWhirlwindStrike({game,Hooks});
 if(typeof globalThis.libWrapper?.register==='function'&&typeof game.pf2e?.actions?.restForTheNight==='function'){
  libWrapper.register(MODULE_ID,'game.pf2e.actions.restForTheNight',trackCircadianNight,'WRAPPER');
 }
 if(!socket||typeof globalThis.libWrapper?.register!=='function'||!hasFullAutomationEntrypoints(game)){
  configuration=createConfigurationMaintenance({game,onRulesChanged});
  localAutomation=startLocalAutomation({game,Hooks,fromUuid,libWrapper:globalThis.libWrapper,socket,onError:report});
  const module=game.modules.get(MODULE_ID);
  maintenance=localAutomation.maintenance;
  module.api={open:localAutomation.open,request:localAutomation.request,repairActiveParty:()=>maintenance(),
   exploration:createQuickExploration({game,Hooks,fromUuid,onError:report}).api,capabilities:localAutomation.capabilities,version:module.version};
  Object.assign(module.api,await localAutomation.ready);
  await maintenance().catch(report);
  return;
 }
 const choose=createNativeChooser({game,send:(userId,payload)=>socket.executeAsUser('native-choice',userId,payload)});
 const ownerRolls=Object.fromEntries(['campaign','av','knowledge','social','reaction','rest','bob2-rules','counter-performance'].map(scope=>[scope,createNativeOwnerOperations({game,fromUuid,scope})]));
 const targetSaves=Object.fromEntries(['spell-combination','spiritual-scar'].map(scope=>[scope,createNativeTargetSaves({game,fromUuid,choose,scope})]));
 const activityResults=createActivityResultLifecycle({game,getRollContext:roll=>cycle?.getRollContext(roll),onError:report});
 const weaponSurge=createWeaponSurgeAutomation({game});
 const patreonRulesAvailable=game.modules.get('patreon-v3')?.active&&
  (!game.settings.settings||game.settings.settings.has('patreon-v3.rulesV3'));
 const advanceStartup=defensiveAdvanceStartupCompatibility({game,rules:patreonRulesAvailable?game.settings.get('patreon-v3','rulesV3'):null});
 const defensiveAdvance=createDefensiveAdvance({game,fromUuid,choose,startupCompatibility:advanceStartup,onError:report});
 let glimpse,roaring;
 const reactionRestriction=ROARING_APPLAUSE_WORLDS.has(game.world?.id)&&game.system?.id==='pf2e'?actor=>roaring?.reactionRestriction(actor)??{status:'manual',sources:[{sourceNonce:null,status:'manual',reason:'provider-initializing'}]}:undefined;
 reactionBudget=createReactionBudget({game,fromUuid,reactionRestriction,getRollContext:roll=>cycle?.getRollContext(roll),onError:report,handlesGlimpse:actor=>glimpse?.handlesActor(actor)??false});
 await glimpseCompat.initialize({game}).catch(report);
 glimpse=createGlimpseProvider({game,fromUuid,reactionRestriction,compat:glimpseCompat,getRollContext:roll=>cycle?.getRollContext(roll),onError:report});
 const nativeCasts=getNativeCastEvents({game,fromUuid});
 const destructiveBlock=createDestructiveBlock({game,fromUuid,choose});
 let shieldEvents;
 const disarmingBlock=createDisarmingBlock({game,fromUuid,choose,validateConfirmed:event=>shieldEvents.validateConfirmed(event),onError:report});
 shieldEvents=createShieldBlockEvents({game,fromUuid,resolveSource:resolveShieldBlockSource,validateSource:validateShieldBlockSource,onConfirmed:event=>disarmingBlock.handleConfirmed(event),onError:report});
 const disarmContext=createDisarmContext({game,processor:disarmingBlock});
 const disarmRegrip=createDisarmRegrip({game,fromUuid,processor:disarmingBlock,chooseOwner:choose,onError:report});
 const salubriousMessagePrivacy=createSalubriousMessagePrivacy({game,Hooks});
 const workbenchPrivacy=await loadSalubriousWorkbench({game});
 if(workbenchPrivacy.ready)salubriousMessagePrivacy.enableWorkbench(workbenchPrivacy);
 const iwrLoader=createNativeIWRLoader({game,Hooks,getRollContext:roll=>cycle?.getRollContext(roll),
  onResult:(diagnostic,{atUse=false}={})=>notifyNativeIWRStatus({game,diagnostic,atUse,warn:message=>ui.notifications.warn(message)})});
 const shieldAdapter=createShieldDamageAdapter({game,getNativeBridgeVerification:()=>iwrLoader.proof,onError:report,createMessageMiddleware:salubriousMessagePrivacy.createMessageMiddleware});
 iwrLoader.start()?.catch(report);
 const scar=SPIRITUAL_SCAR_WORLDS.has(game.world?.id)&&game.system?.id==='pf2e'?createSpiritualScarProvider({game,fromUuid,nativeAdapter:shieldAdapter,reactionRestriction,getRollContext:roll=>cycle?.getRollContext(roll),followup:createSpiritualScarFollowup({game,fromUuid,Hooks,runTargetSave:targetSaves['spiritual-scar'].run,onError:report}),onError:report}):null;
 const deflection=createTranscendentDeflection({game,fromUuid,choose,reactionRestriction,getRollContext:roll=>cycle?.getRollContext(roll),nativeBridgeAvailable:shieldAdapter.nativeBridgeAvailable,onError:report});
 shieldAdapter.addNativeInterceptor(deflection.interceptNative,{matches:deflection.hasNativePlan});
 const deflectionRepair=createDeflectionRepair({game,fromUuid,onError:report});
 const hpPools=createHpPools({game,actorUpdateEvents:nativeCasts});
 const exploration=createQuickExploration({game,Hooks,fromUuid,hpPools,onError:report});
 const salubriousCheckScope=createSalubriousCheckScope({game});
 const salubriousDamage=createSalubriousDamageGuard({game,messagePrivacy:salubriousMessagePrivacy,getRollContext:roll=>cycle?.getRollContext(roll)});
 const salubriousExecutor=createSalubriousExecutor({game,fromUuid,Hooks,checkScope:salubriousCheckScope,authorizeDamage:salubriousDamage.authorize,hpPools});
 const salubriousKiss=createSalubriousKiss({game,fromUuid,choose,executor:salubriousExecutor,validateRefocusNote:salubriousMessagePrivacy.validateRefocusNote});
 let treatmentDiagnostic=Object.freeze({ready:false,installed:false,reason:'initializing',dependency:null});
 const treatmentRefocus={matchesActor:actor=>treatmentDiagnostic.ready&&salubriousKiss.matchesActor(actor),
  onRefocus:async event=>{if(!treatmentDiagnostic.ready)throw Error('仙露三吻的原生检定兼容尚未就绪。');return salubriousKiss.onRefocus(event)}};
 const runeTransfer=createRuneTransfer({game,fromUuid,choose,onError:report});
 const campaign=createCampaignFeats({game,fromUuid,choose,runNative:ownerRolls.campaign.run,onError:report});
 const fear=createFearAutomation({game,fromUuid,choose,reactionRestriction,onError:report});
 const familiar=createBardFamiliarProvider({game,fromUuid,onError:report});
 const swashbuckler=createBob2SwashbucklerProvider({game,fromUuid,reactionRestriction,onError:report});
 const premonition=createPremonitionOfAvoidance({game,Hooks,reactionRestriction,onError:report});
 const ruleLinks=createBob2RuleLinks({game,fromUuid,choose,reactionRestriction,runNative:ownerRolls['bob2-rules'].run,castEvents:nativeCasts});
 const knowledge=createKnowledgeAutomation({game,fromUuid,choose,runNative:ownerRolls.knowledge.run,onError:report});
 const magusAnalysis=createMagusAnalysis({game,fromUuid});
 const communalHealing=createCommunalHealing({game,fromUuid,onError:report,castEvents:nativeCasts});
 const counterPerformance=createCounterPerformance({game,fromUuid,nativeCasts,runNative:ownerRolls['counter-performance'].run,damageReceiptsFor:activityResults.damageReceiptsFor});
 nativeCasts.addMatcher(counterPerformance.matchCast);
 nativeCasts.addCapture('counterPerformanceInput',counterPerformance.captureCast);
 nativeCasts.addCastMiddleware(counterPerformance.interceptCast);
 const deathsCall=createDeathsCall({game,fromUuid,nativeCasts,onError:report});
 nativeCasts.addMatcher(deathsCall.matches);
 nativeCasts.addCapture('deathsCallInput',deathsCall.captureCast);
 nativeCasts.addCastMiddleware(deathsCall.interceptCast);
 const combinations=createSpellCombination({game,fromUuid,choose,runTargetSave:targetSaves['spell-combination'].run,onError:report,afterAttack:message=>campaign.processCheck(message),volatileSparkEnabled:BOB2_AUTOMATION_WORLDS.has(game.world?.id),getRollContext:roll=>cycle?.getRollContext(roll)});
 const prayerEnabled=DESPERATE_PRAYER_WORLDS.has(game.world?.id);
 const prayer=prayerEnabled||hasOutstandingPrayerCredit(game)
  ?createDesperatePrayerProvider({game,fromUuid,choose,onError:report,castEvents:nativeCasts,enabled:prayerEnabled}):null;
 const forceBarrage=FORCE_BARRAGE_WORLDS.has(game.world?.id)&&game.system?.id==='pf2e'?createForceBarrageBridge({game,onError:report}):null;
 roaring=ROARING_APPLAUSE_WORLDS.has(game.world?.id)&&game.system?.id==='pf2e'?createRoaringApplause({game,fromUuid,nativeCasts,effects:createRoaringEffects({game,fromUuid,onError:report}),onError:report,onManual:()=>ui.notifications.warn('本次全场喝彩的结果或时长待 GM 确认，请看施法卡。')}):null;
 const roaringSustain=roaring?createRoaringSustain({game,fromUuid,provider:roaring,reactionCompatibility:()=>({owned:true,checker:false}),onError:report}):null;
 if(roaring)nativeCasts.addCastMiddleware(roaring.interceptCast);
 if(prayer){nativeCasts.addActorMatcher(prayer.isManagedActor);nativeCasts.addConsumePolicy(prayer.consumePolicy);}
 const interceptFeatureCheck=(native,...args)=>premonition.interceptCheck((...saved)=>swashbuckler.interceptCheck((...selected)=>ruleLinks.interceptCheck(native,...selected),...saved),...args);
 let metapower,electricity;
 const voltage=createEldamonVoltageProvider({game,fromUuid,onError:report,getRollContext:roll=>cycle?.getRollContext(roll),observe:(...args)=>metapower.observe(...args),onRefresh:context=>electricity.onRefresh(context)});
 electricity=createEldamonElectricityProvider({game,fromUuid,reactionRestriction,nativeBridgeAvailable:shieldAdapter.nativeBridgeAvailable,
  onError:report,refreshOutsideEncounter:voltage.refreshOutsideEncounter,useOwnedAction:(item,event)=>{
   const actionable=game.toolbelt?.api?.actionable;
   if(typeof actionable?.useAction==='function')return metapower.observe({actor:item.actor,item},()=>actionable.useAction(event,item));
   if(typeof game.pf2e?.rollItemMacro==='function')return game.pf2e.rollItemMacro(item.uuid,event);
   ui.notifications.warn('请从角色动作页使用反应电链。');
  }});
 metapower=createMetapowerProvider({game,fromUuid,onError:report,supportsOriginalUse:item=>providers.some(p=>p.resolveAction?.(item)?.startsWith('medic:')||['glimpse:use','defensive-advance'].includes(p.resolveAction?.(item))),beforeChannel:electricity.beforeChannel,validateSelection:electricity.validateSelection,interceptDamageMessage:electricity.interceptDamageMessage,onCommittedChannel:async context=>{await voltage.onCommittedChannel(context);await electricity.onCommittedChannel(context)}});
 nativeCasts.addCastMiddleware(({item,options},native)=>options.consume===false||options.message===false?native():metapower.observe({actor:item.actor,entry:'spell'},native));
 providers=[
  createDualStrikeAutomation({game,fromUuid,choose,onError:report}),
  runeTransfer,
  campaign,
  knowledge,
  createAvAutomation({game,fromUuid,choose,runNative:ownerRolls.av.run,getRollContext:roll=>cycle?.getRollContext(roll),onError:report,refocusSubscribers:[treatmentRefocus],refocusPrivacy:salubriousMessagePrivacy}),
  createPartyAutomation({game,fromUuid,choose,onError:report}),
  createSocialAutomation({game,fromUuid,choose,runNative:ownerRolls.social.run,onError:report}),
  createThrallAutomation({game,fromUuid,choose,onError:report}),
  createThrallCharge({game,fromUuid,choose,onError:report}),
  createReactionChecks({game,fromUuid,choose,runNative:ownerRolls.reaction.run,nativeInvocation:ownerRolls.reaction.getInvocation,reactionRestriction,onError:report,nativeCheckMiddleware:(wrapped,...args)=>interceptFeatureCheck((...checked)=>familiar.interceptCheck((...accompanied)=>electricity.interceptCheck((...electric)=>metapower.interceptCheck((...next)=>weaponSurge.interceptCheck((...surged)=>salubriousCheckScope.interceptCheck(wrapped,...surged),...next),...electric),...accompanied),...checked),...args)}),
  fear,
  createScareToDeath({game,fromUuid,choose,onError:report}),
  combinations,
  deflection,
  destructiveBlock,
  disarmingBlock,
  disarmRegrip,
  shieldEvents,
  salubriousKiss
 ];
 await createDualStrikeCriticalCompatibility({game}).initialize().catch(report);
 configuration=createConfigurationMaintenance({game,onRulesChanged,repairs:[
  buildAvPatreonRepairs,buildPartyPatreonRepairs,buildKnowledgePatreonRepairs,
  rules=>buildHuntPreyPatreonRepairs(rules,{game}),rules=>buildFortressPatreonRepairs(rules,{game}),
  (rules,{manual})=>buildBob2SwashbucklerPatreonRepairs(rules,{game,includeParry:manual}),rules=>buildBob2RuleLinkRepairs(rules,{game}),
  rules=>DEFENSIVE_ADVANCE_WORLDS.has(game.world?.id)?buildDefensiveAdvancePatreonRepairs(rules):{rules,changes:[]},
 ]});
 await configuration().catch(report);
 const scarReceipts=scar??createSpiritualScarReceiptGuard({game,getRollContext:roll=>cycle?.getRollContext(roll)});
 providers.unshift(iwrLoader,activityResults,weaponSurge,glimpse,scarReceipts,voltage,electricity);
 providers.push(metapower,createEldamonDataRepair({game}),createMedicActions({game,fromUuid,choose,onError:report}),familiar,defensiveAdvance,...prayer?[prayer]:[]);
 const electricityBasic=createEldamonBasicSettlement({game,fromUuid,basicUse:electricity.basicUse,apply:payload=>electricity.confirmedAction(payload),onError:report});
 providers.push(createFortressRuleCompatibility({game}),electricityBasic,swashbuckler,ruleLinks,magusAnalysis,communalHealing,counterPerformance,deathsCall,createBravery({game,onError:report}));
 if(forceBarrage)providers.push(forceBarrage);
 // Prayer subscribes first so a genuine Sustain still closes its action window.
 if(roaring)providers.push(roaring,roaringSustain);
 providers.push(createSunlitDawnAndShroud({game,fromUuid,onError:report}));
 coordinator=createCycleCoordinator({game,
  chooseTrait:(actor,user,choices)=>socket.executeAsUser('cycle-trait',user.id,actor.uuid,choices),
  onEffect:(actor,claim,user)=>executeActorAction(actor,'cycle',{damageType:claim.damageType,triggerConfirmed:true},user,{cycleTiming:claim.timing,cycleReactionId:claim.reactionId}),
 });
 cycle=createCycleAutomation({
  iwrEnabled:()=>cycleRollAvailable&&game.pf2e?.settings?.iwr!==false,
  onClaim:context=>rpc('cycle-claim',context),
  onComplete:result=>{
   const actor=fromUuidSync(result.context.actorUuid);
   if(actor?.type==='character'&&findFeature(actor,'cycle'))return rpc('cycle-complete',result);
  },onError:report,
 });
 libWrapper.register(MODULE_ID,'CONFIG.Actor.documentClass.prototype.applyDamage',function(wrapped,params){
  const applyNative=next=>activityResults.applyNativeDamage(this,next,checked=>combinations.applyDamage(this,checked,wrapped));
  // Consume the exact private params grant before any normalization or spread.
  return salubriousDamage.applyDamage(this,params,(approved,assertSalubrious)=>{
   const source=cycle.getRollContext(approved.damage);
   const actual=source?{...approved,rollOptions:[...new Set([...(approved.rollOptions??[]),`${MODULE_ID}:source:${source.messageId}:${source.rollIndex}`])]}:approved;
   const applyReactions=checked=>{
    assertSalubrious(this,checked);
    return glimpse.wrapNativeDamage(this,checked,next=>scar?scar.wrapNativeDamage(this,next,applyNative):applyNative(next));
   };
   const applyCycle=next=>cycle.applyDamage(this,final=>shieldAdapter.withNativeFrame(this,final,applyReactions),next);
   const applyShield=next=>shieldAdapter.applyDamage(this,next,final=>shieldEvents.wrapNativeDamage(this,final,applyCycle),destructiveBlock.planFor(next));
   return runDamagePipeline({actor:this,params:actual,providers,onError:report,
    apply:next=>reactionBudget.needsDamage?.(this,next)===false?applyShield(next):reactionBudget.applyDamage(this,next,applyShield)});
  });
 },'WRAPPER');
 const rollIndex=CONFIG.Dice?.rolls?.findIndex(cls=>cls?.name==='DamageRoll'&&typeof cls.prototype?.alter==='function')??-1;
 if(rollIndex>=0){
  libWrapper.register(MODULE_ID,`CONFIG.Dice.rolls.${rollIndex}.prototype.alter`,function(wrapped,...args){return preserveElectricityOnAlter(this,preserveMetapowerOnAlter(this,preserveDamageBypassOnAlter(this,cycle.alterDamageRoll(this,wrapped,...args),{multiplier:args[0]??1,addend:args[1]??0})))},'WRAPPER');
  cycleRollAvailable=true;
 }else if(game.user.isGM){
  ui.notifications.warn('读不到 PF2e 的伤害骰调整。循环能量和调整过的伤害来源请手动结算。');
 }
 for(const message of game.messages)cycle.recordDamageMessage(message);
 const legacyUsage=createUsageExecutor({cycleUse:(actor,message,user)=>coordinator.use(actor,message,user),runNative:ownerRolls.rest.run,choose}),usageQueue=new SerialActions();
 const resolveAction=(item,message)=>{
  const usage=defaultUsageAction(item);
  if(usage==='cycle'&&!cycleRollAvailable)return null;
  return usage??resolveProviderAction(providers,item,message);
 };
 reactionBudget.register({Hooks,socket});
 salubriousExecutor.register({socket});
 shieldAdapter.register({libWrapper});
 deflectionRepair.register({Hooks,socket});
 for(const owner of Object.values(ownerRolls))owner.register({Hooks,socket});
 for(const owner of Object.values(targetSaves))owner.register({Hooks,socket});
 registerStrikeWrapper({game,libWrapper,wrapStrike:(strike,actor)=>providers.reduce((s,p)=>p.wrapStrike?.(s,actor)??s,strike)});
 for(const p of providers)p.register?.({Hooks,libWrapper,socket,onError:report});
 if(roaring)await roaring.reconcile().catch(report);
 disarmContext.register();
 registerRepositionButton({game,Hooks,onError:report});
 // Strike objects are prepared before ready. Rebuild them once so wrappers also
 // cover actors that needed no persistent data repair on this login.
 for(const actor of game.actors)if(actor.type==='character')actor.reset();
 registerUsageEvents({
  game,
  Hooks,
  resolveAction,
  observeOnly:item=>SOG_PILGRIM_WORLDS.has(game.world?.id)&&!!activationOf(item),
  requiresActualUse:(item,action)=>providers.some(p=>p.requiresActualUse?.(item,action)),
  observeItemUse:async(item,native,{entry}={})=>{if(prayer?.resolveAction(item))prayer.beforeUse(item);familiar.beforeUse(item);scar?.beforeUse(item);return entry!=='native-sheet'&&["feat","action"].includes(item.type)?metapower.observe({actor:item.actor,item},native):native()},
  captureUsage:(item,context)=>Object.assign({},nativeCasts.captureUsage(item,context),...providers.map(p=>p.captureUsage?.(item,context))),
  onMessageOutcome:(item,options,outcome)=>nativeCasts.captureMessageOutcome(item,options,outcome),
  tracksFrequency:item=>defaultUsageAction(item)==='breath'||item.sourceId===PARTY_SOURCES.clue||resolveAction(item)==='knowledge:devise'||providers.some(p=>p.tracksFrequency?.(item)),
  executeUsage:ctx=>usageQueue.run(ctx.actor.uuid,async()=>{const provider=providers.find(p=>p.resolveAction?.(ctx.item,ctx.message)===ctx.action);return provider?provider.executeUsage(ctx):legacyUsage(ctx)})});
 const legacyMaintenance=createMaintenance({game,repair:actor=>executeActorAction(actor,'repair',{},game.user,{automatic:true})}),maintainQueue=new SerialActions();
 const maintenanceEvents=createDirtyMaintenance({enabled:()=>game.user?.id===game.users.activeGM?.id,onError:report,run:async scope=>{
  if(game.user?.id!==game.users.activeGM?.id)return;
  const party=Array.from(game.actors.party?.members??[]).filter(a=>a.type==='character'&&!a.flags?.[MODULE_ID]?.autoRepairDisabled);
  const targets=scope?party.filter(a=>scope.has(a.uuid)):party;
  for(const target of targets)await maintainQueue.run(target.uuid,async()=>{await legacyMaintenance(target);for(const p of providers)await p.maintain?.(target)});
 }});
 maintenance=actor=>maintenanceEvents.request(actor?.uuid??null);
 let patreonInitiativeCompatibility;
 // Older API callers still read this record; it only names the Battle Cry provider.
 const registerPatreonCompatibility=async()=>patreonInitiativeCompatibility={status:'native',provider:battleCryInitiativeProvider(game),dispose(){}};
 await registerPatreonCompatibility();
 const pf2e=game.system?.id==='pf2e';
 treatmentDiagnostic=Object.freeze({ready:workbenchPrivacy.ready&&pf2e,workbench:workbenchPrivacy.ready?workbenchPrivacy.profile:null,installed:false,reason:workbenchPrivacy.ready?(pf2e?null:'unknown-system-interface'):workbenchPrivacy.reason,dependency:null});
 game.modules.get(MODULE_ID).api={open,request,version:game.modules.get(MODULE_ID).version,repairActiveParty:()=>maintenance(),
  inspectKeenEye:actor=>campaign.inspectKeenEye(actor),
  repairKeenEye:actor=>{if(game.user!==game.users.activeGM)throw new UserFacingError('请由当前主 GM 修复。');return campaign.repairKeenEye(actor)},
  capabilities:{mode:'full',get cycle(){return cycleRollAvailable},get dailies(){return game.modules.get('pf2e-dailies')?.active===true&&typeof game.dailies?.api?.registerCustomDailies==='function'}},
  eldamon:{getContinuations:voltage.getContinuations,continueActivity:voltage.continueActivity,useRefresh:voltage.useRefresh,continueChain:electricity.continueChain,declareShieldTrigger:electricityBasic.declareShieldTrigger,clearMetapower:async(actorOrUuid,options)=>metapower.clearArmed(typeof actorOrUuid==='string'?await fromUuid(actorOrUuid):actorOrUuid,options)},nativeDamageIWR:(...args)=>{
  const handled=shieldAdapter.nativeDamageIWR(...args);
  if(handled&&typeof handled.then==='function')return handled.then(value=>{electricity.observeNativeIWR(...args,value);return value});
  electricity.observeNativeIWR(...args,handled);
  return handled;
 },
  get nativeIWRCompatibility(){return shieldAdapter.nativeBridgeDiagnostic()},
  get patreonInitiativeCompatibility(){return patreonInitiativeCompatibility},
  registerPatreonInitiativeCompatibility:registerPatreonCompatibility,
  get salubriousKiss(){return treatmentDiagnostic},
  get defensiveAdvance(){return defensiveAdvance.diagnostic},
  get glimpseOfRedemption(){return {ready:glimpse.ready()}}
 };
 game.modules.get(MODULE_ID).api.exploration=exploration.api;
 const pilgrim=await createPilgrimRewards({game,fromUuid,choose,onError:error=>console.error(MODULE_ID,'pilgrim',error)});
 if(pilgrim.enabled){pilgrim.register({Hooks,socket});game.modules.get(MODULE_ID).api.pilgrim=pilgrim;}
 await maintenance().catch(report);
});
// AppV1 keeps its header when combat ends or the active party changes.
// Evaluate those conditions again when the button is clicked.
function sheetControl(actor){
 if(!game.user.isGM||actor?.documentName!=='Actor')return;
 const api=game.modules.get(MODULE_ID)?.api;
 if(!api)return;
 if(actor.type==='party'&&actor===game.actors.party&&api.exploration?.open){
  return {label:'快速休息',icon:'fa-solid fa-clock',action:'explorationRecovery',class:'exploration-recovery',onClick:()=>{
   if(!game.user.isGM)return;
   if(actor!==game.actors.party)return ui.notifications.warn('当前队伍已切换，请从新的队伍卡打开快速休息。');
   if(game.combat?.started)return ui.notifications.warn('请等遭遇结束后再快速休息。');
   return api.exploration.open();
  }};
 }
 if(actor.type==='character'&&hasMaintenanceGap(actor,api)){
  return {label:'第三方维护',icon:'fa-solid fa-wand-magic-sparkles',action:'thirdPartyAutomation',class:'third-party-automation',onClick:()=>api.open(actor)};
 }
}
Hooks.on('getHeaderControlsApplicationV2',(app,controls)=>{
 const control=sheetControl(app.actor??app.document);
 if(!control)return;
 const {label,icon,action,onClick}=control;
 controls.push({label,icon,action,onClick});
});
Hooks.on('getActorSheetHeaderButtons',(app,buttons)=>{
 const control=sheetControl(app.actor);
 if(control)buttons.unshift({label:control.label,icon:control.icon,class:control.class,onclick:control.onClick});
});
Hooks.on('pf2e.restForTheNight',actor=>(localAutomation?localAutomation.onLocalFullRest(actor):onFullRest(actor,request)).catch(report));
Hooks.on('updateCombat',(combat,changes={})=>{if('round'in changes||'turn'in changes)expireCycles(combat).catch(e=>console.error(MODULE_ID,e));});
Hooks.on('deleteCombat',combat=>expireCycles(combat,true).catch(e=>console.error(MODULE_ID,e)));
Hooks.on('createItem',item=>{const actor=item.actor;if(actor)return maintenance?.(actor).catch(report);});
Hooks.on('updateActor',(actor,changes)=>{
 if(actor.type!=='party')return;
 if(typeof changes?.name==='string'&&isUnrelatedMaintenanceUpdate(changes,['name','_id','_stats.modifiedTime','_stats.lastModifiedBy']))return;
 return maintenance?.().catch(report);
});
Hooks.on('updateSetting',setting=>{if(setting.key==='pf2e.activeParty')maintenance?.().catch(report);});
// After ready, Patreon writes its bundled rules (rulesV3, then ruleVersion3) and
// overwrites its forceIds groups; repeat the repairs. A pass after our own write finds nothing to change.
for(const hook of ['createSetting','updateSetting'])Hooks.on(hook,setting=>{if(['patreon-v3.rulesV3','patreon-v3.ruleVersion3'].includes(setting.key))configuration?.().catch(report);});
Hooks.on('updateUser',(_user,changes={})=>{if(!isUnrelatedMaintenanceUpdate(changes,COSMETIC_USER_FIELDS))maintenance?.().catch(report);});
Hooks.on('createChatMessage',message=>cycle?.recordDamageMessage(message));
Hooks.on('updateChatMessage',message=>{
 cycle?.recordDamageMessage(message);
 if(game.user===game.users.activeGM&&message.flags?.pf2e?.appliedDamage?.isReverted)coordinator?.undo(message,game.user).catch(report);
});
Hooks.on('getChatMessageContextOptions',(_app,entries)=>{filterSalubriousDamageContext(game,entries);addWaiveReactionOption(entries,()=>reactionBudget);});
Hooks.on('renderChatMessageHTML',(message,html)=>{
 renderNativeDamageReceipt(message,html,game,undo());
 renderSalubriousCard(message,html);
 cycle?.recordDamageMessage(message);
 if(!cycleRollAvailable||!message.isDamageRoll)return;
 const targets=canvas.tokens?.placeables?.filter(token=>token.actor?.type==='character').map(token=>({actor:token.actor,token:token.document}))??[];
 addCycleReactionButtons(message,html,{targets,onUse:useCycleFromCard,onError:report});
});
