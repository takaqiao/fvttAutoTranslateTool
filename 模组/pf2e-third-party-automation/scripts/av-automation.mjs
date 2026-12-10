import {MODULE_ID,getSourceId as source} from './rules.mjs';
import {SerialActions,nativeRemovesExpired,safeDeleteEffects} from './runtime.mjs';
import {createActorStateIndex,unlinkedTokenActors,deltaOrBase} from './actor-state-index.mjs';
import {getNativeCastEvents} from './amp-cast-events.mjs';
import {registerAvDamageSnapshot} from './av-damage-snapshot.mjs';
import {registerAvRefocusEvents} from './av-refocus-events.mjs';
import {createAvRestore} from './av-restore.mjs';
import {createAvShieldSettlement} from './av-shield-settlement.mjs';
import {renderAvCard} from './av-card.mjs';
import {buildAvWaveRepair,WAVE_SOURCE,WAVE_SPELL_SLUGS,WAVE_SPELL_SOURCES,isAvWaveSpell,getAvWaveFeature,hasAvWaveEnergy} from './av-wave-repair.mjs';
import {ChoiceCancelled,cancelledUsage,publicTargetName} from './native-context.mjs';
import {createDirtyMaintenance,createInventoryRepairs,isUnrelatedMaintenanceUpdate,COSMETIC_UPDATE_FIELDS} from './maintenance-events.mjs';
import {UserFacingError} from './errors.mjs';

export const AV_SOURCES=Object.freeze({
 shield:'Compendium.pf2e-team-plus-magic.items.Item.u8BuGKcF9VYk9TZi',
 warp:'Compendium.pf2e-team-plus-magic.items.Item.g2xM25qb607keJxw',
 coreWarp:'Compendium.pf2e.spells-srd.Item.mAMEt4FFbdqoRnkN',
 balm:'Compendium.pf2e.feats-srd.Item.pEFcWRYiWLSjxvkW',
 balmEffect:'Compendium.pf2e.feat-effects.Item.tcdIBJTHuexSKJ6S',
 restore:'Compendium.pf2e.actionspf2e.Item.XkrN7gxdRXTYYBkX',
 shake:'Compendium.pf2e.feats-srd.Item.auv1lss6LxM0q3gz',
 wheel:'Compendium.pf2e.spells-srd.Item.X4T5RlQBrdpmA35n',
 wheelEffect:'Compendium.pf2e.spell-effects.Item.znwjWUvGOFQ6VYaE',
 shieldImmunity:'Compendium.pf2e.spell-effects.Item.QF6RDlCoTvkVHRo4',
 enfeebled:'Compendium.pf2e.conditionitems.Item.MIRkyAjyBeXivMa7',
});
const SHIELDS=['6wSXeRgBrodYOOyR','eS7pZNCRasZ4DsQy','P73ulk5252swrJEB'].map(id=>'Compendium.pf2e-team-plus-magic.misc.Item.'+id);
const WARP_VARIANTS={Vjb7qHfjiCoqypoj:1,np6AuFc56zRKjwBM:2,g2KuA9pYf6agLoe6:3};
const OUTCOMES=['criticalFailure','failure','success','criticalSuccess'];
const values=c=>Array.from(c?.values?.()??c??[]);
const own=i=>i?.flags?.[MODULE_ID]?.av;
const clone=x=>globalThis.foundry?.utils?.deepClone?.(x)??structuredClone(x);
const slug=i=>i?.slug??i?.system?.slug;
const isGM=game=>!!game.user?.id&&game.user.id===game.users.activeGM?.id;
const effectSlug=i=>(slug(i)??'').replace(/^(?:spell-)?effect-/,'');
const hasEffect=(actor,name)=>values(actor.items).some(i=>i.type==='effect'&&(slug(i)===name||effectSlug(i)===name)&&!i.isExpired);
const effectsOf=actor=>actor.itemTypes?.effect??values(actor.items);
const psyche=actor=>effectsOf(actor).find(i=>i.type==='effect'&&effectSlug(i)==='unleash-psyche'&&!i.isExpired);
const degreeOf=m=>Number.isInteger(m?.flags?.pf2e?.context?.degreeOfSuccess)?m.flags.pf2e.context.degreeOfSuccess:OUTCOMES.indexOf(m?.flags?.pf2e?.context?.outcome);
const author=m=>m?.author?.id??m?.user?.id??m?.user;
const hasBalm=actor=>values(actor?.items).some(i=>source(i)===AV_SOURCES.balm);
const psi=item=>item?.type==='spell'&&item.system?.traits?.otherTags?.includes('psi-cantrip');
const LEGACY_WAVE=['breathe-fire','heat-metal','fireball','fire-shield','cone-of-cold','flame-vortex','fiery-body','polar-ray','falling-stars','produce-flame','ray-of-frost','ignition','frostbite'].map(s=>'item:slug:'+s);
const EARLY_WAVE=['arctic-rift','blazing-bolt','breathe-fire','falling-star','fireball','fire-shield','frostbite','frozen-fog','ice-storm','ignition','volcanic-eruption'].map(s=>'item:slug:'+s);
const CURRENT_WAVE=WAVE_SPELL_SLUGS.map(s=>'item:slug:'+s);

// Native Item.getOriginData only copies actor self:* and item:* options. The
// alternate-amp toggle is neither; preserve it on the creating client.
export function buildAvCastSnapshot(item,game=globalThis.game){
 const options=item?.actor?.getRollOptions?.(['all'])??[];
 const alternates=options.filter(o=>o.startsWith('alternate-amp:')).map(o=>o.slice('alternate-amp:'.length));
 const current=game?.combat,combatId=current?.started&&current.turns?.some(c=>c.actor?.uuid===item.actor?.uuid)?current.id:null;
 return {itemUuid:item.uuid,sourceId:source(item),combatId,wave:isAvWaveSpell(item),actions:item.system.time?.value??null,psiCantrip:!!psi(item),amped:item.system.traits?.otherTags?.includes('amped')??false,
  alternateAmp:alternates.length===1?alternates[0]:options.includes('alternate-amp')||alternates.length?'unknown':null};
}
function castState(item,message){
 const saved=message.flags?.[MODULE_ID]?.avCast;
 if(saved?.itemUuid===item.uuid&&saved.sourceId===source(item))return saved;
 const options=message.flags?.pf2e?.origin?.rollOptions;
 return {psiCantrip:Array.isArray(options)?options.includes('origin:item:tag:psi-cantrip'):!!psi(item),
  amped:Array.isArray(options)?options.includes('origin:item:tag:amped'):item.system.traits?.otherTags?.includes('amped'),
  alternateAmp:options?.find(o=>o.startsWith('alternate-amp:'))?.slice('alternate-amp:'.length)??(options?.includes('alternate-amp')?'unknown':null)};
}

/** Only narrow, known handler predicates change. Root owns the settings write/backup queue. */
export function buildAvPatreonRepairs(original){
 const rules=clone(original),changes=[];
 for(const[id,group]of Object.entries(rules??{}))for(const[index,rule]of (group.handlerRules??[]).entries()){
  if(group.source?.includes('Compendium.pf2e.spells-srd.Item.IxhGEKl63R4QBvkj')&&rule.value==='frostbiteAmped'&&rule.triggerType==='damage-taken'&&Array.isArray(rule.predicate)&&['item:slug:frostbite','item:tag:amped','feature:the-oscillating-wave'].every(p=>rule.predicate.includes(p))){
   if(!rule.predicate.some(p=>p?.not==='alternate-amp')){const before=clone(rule.predicate);rule.predicate.push({not:'alternate-amp'});changes.push({path:`${id}.handlerRules.${index}.predicate`,before,after:clone(rule.predicate),reason:'替代增幅不能同时获得冻伤术原增幅临时生命'});}
   continue;
  }
  if(rule.value==='theOscillatingWave'&&rule.triggerType==='spell-cast'&&Array.isArray(rule.predicate)&&rule.predicate.includes('feature:the-oscillating-wave')&&rule.predicate.includes('conservation-of-energy')){
   const before=clone(rule.predicate);
   const at=rule.predicate.findIndex(p=>Array.isArray(p?.or)&&[LEGACY_WAVE,EARLY_WAVE].some(list=>p.or.length===list.length&&list.every(s=>p.or.includes(s))));
   if(at>=0)rule.predicate[at].or=[...CURRENT_WAVE];
   const recognized=rule.predicate.some(p=>p?.or?.length===CURRENT_WAVE.length&&CURRENT_WAVE.every(s=>p.or.includes(s)));
   const exclusion={not:{or:WAVE_SPELL_SOURCES.map(s=>'origin:item:sourceId:'+s)}};
   if(recognized&&!rule.predicate.some(p=>JSON.stringify(p)===JSON.stringify(exclusion)))rule.predicate.push(exclusion);
   if(JSON.stringify(before)!==JSON.stringify(rule.predicate))changes.push({path:`${id}.handlerRules.${index}.predicate`,before,after:clone(rule.predicate),reason:'正确授予名单；精确来源交AV单次切换并冻结本次能量'});
   continue;
  }
  if(rule.value==='deleteShieldEffect'&&Array.isArray(rule.predicate)&&rule.predicate.includes('shield:block')){
   const exclusion={not:MODULE_ID+':av-dynamic-shield'};
   if(!rule.predicate.some(p=>JSON.stringify(p)===JSON.stringify(exclusion))){const before=clone(rule.predicate);rule.predicate.push(exclusion);changes.push({path:`${id}.handlerRules.${index}.predicate`,before,after:clone(rule.predicate),reason:'动态护盾格挡免疫由已认领的伤害结果统一处理'});}
   continue;
  }
  const entry=rule.value==='addShieldEffect'?['shield','origin:item:shield']:rule.value==='entropicWheel'?['wheel','origin:item:entropic-wheel']:null;
  if(!entry||!Array.isArray(rule.predicate)||!rule.predicate.includes(entry[1]))continue;
  const exclusion={not:'origin:item:sourceId:'+AV_SOURCES[entry[0]]};
  if(rule.predicate.some(p=>JSON.stringify(p)===JSON.stringify(exclusion)))continue;
  const before=clone(rule.predicate);rule.predicate.push(exclusion);
  changes.push({path:`${id}.handlerRules.${index}.predicate`,before,after:clone(rule.predicate),reason:entry[0]==='shield'?'动态护盾使用 PF2e 的动作数效果':'熵能轮由AV适配统一计数和到期'});
 }
 return {rules,changes};
}
export function getShieldPlan(actions,rank){
 if(![1,2,3].includes(actions)||!Number.isInteger(rank)||rank<1||rank>10)throw Error('动态护盾动作数或施法环级无效。');
 return {actions,rank,ac:[1,2,4][actions-1],hardness:[3,7,9][actions-1]*Math.ceil(rank/2),source:SHIELDS[actions-1]};
}
export function getWarpOutcome(actions,degree){
 if(![1,2,3].includes(actions)||!Number.isInteger(degree)||degree<0||degree>3)throw Error('虚能噬需要确定的动作版本和真实豁免结果。');
 return {enfeebled:actions===1?(degree<2?1:0):actions===2?(degree===0?1:0):degree===0?2:degree===1?1:0,immunity:actions===1};
}
function timedEffect(name,kind,now,{seconds=60,rules=[],...metadata}={}){
 return {name,type:'effect',img:'icons/svg/aura.svg',system:{slug:'third-party-av-'+kind,description:{value:''},level:{value:1},traits:{value:[]},rules,
  duration:{value:seconds/60,unit:'minutes',expiry:null,sustained:false},start:{value:now,initiative:null},tokenIcon:{show:true}},flags:{[MODULE_ID]:{av:{kind,expiresAt:now+seconds,...metadata}}}};
}
function nextTurn(game,actor){
 const combat=game.combat,index=combat?.turns?.findIndex(c=>c.actor?.uuid===actor.uuid);
 if(!combat?.started||index==null||index<0)throw new UserFacingError('此效果需要已开始的遭遇及施法者先攻，才能准确在其下回合开始结束。');
 return {combatId:combat.id,combatantId:combat.turns[index].id,round:combat.round+(index>combat.turn?0:1)};
}
function timingExpired(game,timing){
 if(!timing)return false;const c=game.combats?.get(timing.combatId);
 if(!c?.started)return true;
 const index=c.turns.findIndex(t=>t.id===timing.combatantId);
 return index<0||c.round>timing.round||(c.round===timing.round&&c.turn>=index);
}
const turnKey=game=>game.combat?.started?`${game.combat.id}:${game.combat.round}:${game.combat.turn}`:null;
const conditionValue=condition=>Number(condition?.value??condition?.system?.value?.value??(condition?1:0));

export function createAvAutomation({game,fromUuid=globalThis.fromUuid,choose,runNative,getRollContext,onError=console.error,castEvents=getNativeCastEvents({game,fromUuid}),refocusSubscribers=[],refocusPrivacy}={}){
 const queue=new SerialActions(),targetQueue=new SerialActions();
 const now=()=>game.time.worldTime;
 const gm=()=>{if(!isGM(game))throw Error('AV能力必须由当前主GM统一结算。');};
 const requireOwner=(actor,user)=>{gm();if(!actor||!user||!actor.testUserPermission(user,'OWNER'))throw new UserFacingError('没有此能力所属角色的所有者权限。');};
 const saveState=(actor,key,value)=>actor.update({[`flags.${MODULE_ID}.av.${key}`]:value});
 const findKind=(actor,kind)=>values(actor.items).find(i=>own(i)?.kind===kind&&!i.isExpired&&(!own(i).expiresAt||own(i).expiresAt>now()));
 const loadEffect=async uuid=>{const document=await fromUuid(uuid);if(!document?.toObject)throw Error('未找到此能力的原生效果。');const data=document.toObject();delete data._id;return data;};
 async function replace(actor,key,data){
  const old=values(actor.items).filter(i=>own(i)?.key===key);
  data.flags??={};data.flags[MODULE_ID]??={};data.flags[MODULE_ID].av={...data.flags[MODULE_ID].av,key};
  if(old.length)await actor.deleteEmbeddedDocuments('Item',old.map(i=>i.id));
  return (await actor.createEmbeddedDocuments('Item',[data]))[0];
 }
 async function targetFor(actor,message){
  const pf=message.flags?.pf2e??{},ids=message.flags?.[MODULE_ID]?.usageInput?.targetUuids??[pf.context?.target?.token].filter(Boolean);
  if(ids.length!==1)throw new UserFacingError('请在使用能力时指定一个目标。');
  const token=await fromUuid(ids[0]),target=token?.actor;
  if(!target||target.uuid===actor.uuid||!actor.isAllyOf?.(target))throw new UserFacingError('此能力需要一个其他盟友目标。');
  return token;
 }
 async function choice(actor,user,title,prompt,choices){
  const answer=choices.length===1?choices[0].value:await choose?.({actor,user,title,prompt,choices});
  if(answer==null)throw new ChoiceCancelled('已取消能力选择。');
  if(!choices.some(c=>c.value===answer))throw new UserFacingError('已取消能力选择。');return answer;
 }
 const restore=createAvRestore({game,fromUuid,targetQueue,choice,targetFor,now,gm,findKind,timedEffect,replace,psyche,restoreSource:AV_SOURCES.restore});
 const shieldSettlement=createAvShieldSettlement({game,fromUuid,getRollContext,queue,loadEffect,immunitySource:AV_SOURCES.shieldImmunity,timingExpired});
 async function once(actor,message,operation){
  const key=message.id;if(!key)throw Error('缺少原始能力消息。');
  const prior=actor.flags?.[MODULE_ID]?.av?.receipts??[];
  if(prior.some(r=>r.id===key))return '此能力消息已结算或已认领，不会重复应用。';
  // Claim persists before any HP/condition write; uncertain failures are never automatically replayed.
  const history=prior.slice(-99);
  for(const r of prior.slice(0,-99)){
   const restore=r.restore&&game.messages?.get(r.id)?.flags?.[MODULE_ID]?.avRestore;
   if(restore&&['pending','started'].includes(restore.benefit))history.push(r);
  }
  await saveState(actor,'receipts',[...history,{id:key,state:'claimed',at:now(),...(source(message.item)===AV_SOURCES.restore?{restore:true}:{})}]);
  let result;
  try{result=await operation();}
  catch(error){
   // Every choice comes before the first write, so a cancelled one leaves nothing for the claim to guard.
   if(!(error instanceof ChoiceCancelled))throw error;
   await saveState(actor,'receipts',(actor.flags?.[MODULE_ID]?.av?.receipts??[]).filter(r=>r.id!==key));
   return cancelledUsage(error);
  }
  const current=actor.flags?.[MODULE_ID]?.av?.receipts??[];
  await saveState(actor,'receipts',current.map(r=>r.id===key?{...r,state:'done'}:r));return result;
 }
 const resolveAction=item=>{
  for(const key of ['shield','restore','shake','wheel'])if(source(item)===AV_SOURCES[key]&&(['shield','wheel'].includes(key)?item.type==='spell':['feat','action'].includes(item.type)))return 'av:'+key;
  if(isAvWaveSpell(item))return 'av:wave';
  if(psi(item)&&hasBalm(item.actor))return 'av:balm';
  return null;
 };
 castEvents.addMatcher(item=>item?.type==='spell'&&(source(item)===AV_SOURCES.wheel||isAvWaveSpell(item)||psi(item)&&hasBalm(item.actor)));
 castEvents.addCapture('avCast',item=>item?.type==='spell'&&resolveAction(item)?buildAvCastSnapshot(item,game):undefined);
 const captureUsage=(item,context)=>item?.type==='spell'&&resolveAction(item)?{avCast:buildAvCastSnapshot(item,game),...castEvents.captureUsage(item,context)}:null;
 async function prepareBalm(actor,item,message,user){
  const cast=castState(item,message);
  if(!hasBalm(actor)||!cast.psiCantrip||!cast.amped||cast.alternateAmp!=='mental-balm')return null;
  const uuids=message.flags?.[MODULE_ID]?.usageInput?.targetUuids??[];
  const targets=await Promise.all(uuids.map(uuid=>fromUuid(uuid)));
  if(source(item)!==AV_SOURCES.wheel){
   if(!targets.length)throw new UserFacingError('心灵疗愈需要本次心能戏法的实际目标。');
   if(targets.some(t=>!t?.actor||t.actor.uuid!==actor.uuid&&!actor.isAllyOf?.(t.actor)))throw new UserFacingError('心灵疗愈只能用于影响自身或盟友、且不影响敌人的心能戏法。');
  }
  const active=values(actor.getActiveTokens?.(true,true)).map(t=>t.document??t);
  const origin=active.find(t=>t.id===message.speaker?.token&&t.parent?.id===message.speaker?.scene)??(active.length===1?active[0]:null);
  const available=new Map([[actor.uuid,actor]]),availableTokens=new Map();
  for(const token of values(origin?.parent?.tokens)){
   const target=token.actor;if(!target||token.hidden&&!user.isGM||target.uuid===actor.uuid||!actor.isAllyOf?.(target))continue;
   available.set(target.uuid,target);availableTokens.set(target.uuid,token);
  }
  const selected=await choice(actor,user,'心灵疗愈','选择自己或盟友',[...available.values()].map(a=>({value:a.uuid,label:a.uuid===actor.uuid?actor.name:publicTargetName(availableTokens.get(a.uuid),{game,user})})));
  const target=available.get(selected);
  if(target.uuid!==actor.uuid&&!values(origin?.parent?.tokens).some(t=>t.actor?.uuid===target.uuid&&(!t.hidden||user.isGM)&&actor.isAllyOf?.(t.actor)))throw new UserFacingError('所选盟友已不在可用目标列表，没有消耗施法资源。');
  if(targets.some(t=>!t?.actor||t.actor.uuid!==actor.uuid&&!actor.isAllyOf?.(t.actor)))throw new UserFacingError('心灵疗愈原法术目标已不符合盟友条件。');
  const data=await loadEffect(AV_SOURCES.balmEffect);
  return ()=>targetQueue.run(target.uuid,async()=>{
   data.system.level={value:message.flags?.pf2e?.origin?.castRank??item.rank??1};
   data.system.duration={value:1,unit:'minutes',expiry:null,sustained:false};data.system.start={value:now(),initiative:null};
   data.system.context={origin:{actor:actor.uuid,item:item.uuid,token:origin?.uuid??null,rollOptions:message.flags?.pf2e?.origin?.rollOptions??[]},target:null,roll:null};
   data.flags??={};data.flags[MODULE_ID]={av:{kind:'balm',casterUuid:actor.uuid,castMessageId:message.id,expiresAt:now()+60}};
   await replace(target,'balm:'+actor.uuid,data);
   return '已应用心灵疗愈：对情绪效果的意志豁免+2状态加值，持续1分钟。';
  });
 }
 async function executeUsage({actor,item,message,user,action}){
  requireOwner(actor,user);if(resolveAction(item)!==action)throw Error('能力来源与自动化入口不匹配。');
  return queue.run(actor.uuid,()=>once(actor,message,async()=>{
   const applyBalm=await prepareBalm(actor,item,message,user);
   let waveEnergy=null,waveEncounterId=null;
   if(isAvWaveSpell(item)){
    const captured=game.combats?.get(castState(item,message).combatId);
    waveEncounterId=captured?.started&&captured.turns?.some(c=>c.actor?.uuid===actor.uuid)?captured.id:null;
    const first=waveEncounterId&&actor.flags?.[MODULE_ID]?.av?.waveEncounterId!==waveEncounterId;
    const options=actor.getRollOptions?.(['all'])??[],last=first?null:options.includes('conservation-of-energy:fire')?'fire':options.includes('conservation-of-energy:cold')?'cold':null;
    waveEnergy=last?(last==='fire'?'cold':'fire'):await choice(actor,user,'热流谐摆','选择本次能量',[{value:'fire',label:'添加能量：火焰'},{value:'cold',label:'移除能量：寒冷'}]);
   }
   if(action==='av:wheel'){
    if(!turnKey(game))throw new UserFacingError('熵能轮需要遭遇回合来限制每回合微子增长。');
    const rank=message.flags?.pf2e?.origin?.castRank??item.rank??item.system.level?.value;if(!Number.isInteger(rank)||rank<1||rank>10)throw Error('缺少熵能轮实际施法环级。');
   }
   let shield;
   if(action==='av:shield'){
    for(const old of values(actor.items))if(own(old)?.kind==='shield'&&own(old).claim)await shieldSettlement.preserveLegacyClaim(actor,old);
    shieldSettlement.assertCanCast(actor);
    if(hasEffect(actor,'effect-shield-immunity')||values(actor.items).some(i=>source(i)===AV_SOURCES.shieldImmunity&&!i.isExpired&&(!own(i)?.expiresAt||own(i).expiresAt>now())))throw new UserFacingError('护盾术仍在10分钟免疫期内。');
    const current=message.item??item;let actions=Number(current.system?.time?.value);
    if(![1,2,3].includes(actions))actions=Number(await choice(actor,user,'动态护盾','施放动作数',[1,2,3].map(n=>({value:String(n),label:`${n}动作`}))));
    const rank=message.flags?.pf2e?.origin?.castRank??current.rank??item.rank??item.system.level?.value,plan=getShieldPlan(actions,rank);
    shield={plan,timing:nextTurn(game,actor),effect:await loadEffect(plan.source)};
   }
   if(item.type==='spell'&&(action==='av:wheel'||waveEnergy||castState(item,message).amped))await castEvents.ensurePaid({actor,item,message,user});
   if(waveEnergy){
    await actor.toggleRollOption('all','conservation-of-energy',getAvWaveFeature(actor).id,true,waveEnergy);
    if(!hasAvWaveEnergy(actor,waveEnergy))throw Error('未能保存本次热流谐摆能量，未重复应用能力。');
    await message.update({[`flags.${MODULE_ID}.avWave`]:{actorUuid:actor.uuid,itemUuid:item.uuid,sourceId:source(item),energy:waveEnergy,actions:message.item?.system?.time?.value??castState(item,message).actions??item.system?.time?.value??null}});
    if(waveEncounterId)await saveState(actor,'waveEncounterId',waveEncounterId);
   }
   const result=await (async()=>{
   if(action==='av:shield'){
    const {effect,plan,timing}=shield;
    effect.system.level={value:plan.rank};effect.system.start={value:now(),initiative:actor.combatant?.initiative??null};
    effect.flags??={};effect.flags[MODULE_ID]={av:{kind:'shield',casterUuid:actor.uuid,actions:plan.actions,rank:plan.rank,timing,castMessageId:message.id}};
    await replace(actor,'shield',effect);return `动态护盾已生效：AC +${plan.ac}，硬度${plan.hardness}。`;
   }
   if(action==='av:restore')return restore.begin({actor,item,message,user});
   if(action==='av:shake'){
    if(!hasEffect(actor,'rage'))throw new UserFacingError('摆脱困境只能在狂暴中使用。');
    const frightened=actor.getCondition('frightened'),before=conditionValue(frightened);
    if(frightened)await actor.decreaseCondition('frightened');
    const frightenedResult=frightened?`惊惧 ${before} → ${conditionValue(actor.getCondition('frightened'))}。`:'使用时没有惊惧。';
    const sickened=actor.getCondition('sickened');if(!sickened)return frightenedResult+'没有恶心状态。';
    const dc=sickened.flags?.['patreon-v3']?.dc??sickened.system?.context?.roll?.dc?.value;
    if(!Number.isFinite(dc)||dc<=0)return frightenedResult+'恶心未记录来源 DC，请补入原状态的 DC 后使用干呕。';
    let reduction=null;const settle=async(_roll,outcome,rollMessage)=>{
     requireOwner(actor,user);
     const degree=OUTCOMES.indexOf(outcome)>=0?OUTCOMES.indexOf(outcome):degreeOf(rollMessage);
     if(degree<0||degree>3)return;
     const before=conditionValue(actor.items.get(sickened.id));
     // Operate on the same source condition, never walk down unrelated independent sources.
     for(let k=0;k<degree&&actor.items.has(sickened.id);k++)await actor.decreaseCondition(sickened);
     reduction=`本来源恶心 ${before} → ${conditionValue(actor.items.get(sickened.id))}。`;
    };
    if(typeof runNative==='function'){
     const result=await runNative({actor,message,user},{type:'check',statistic:'fortitude',checkMethod:'roll',itemUuid:item.uuid,dc:{value:dc},action:'shake-it-off',options:['action:shake-it-off']});
     if(result?.status==='rolled'){
      const check=result.check??game.messages.get(result.messageId);
      if(!check?.rolls?.[0])throw new UserFacingError('摆脱困境的豁免卡尚未同步，不能重复掷骰。');
      await settle(check.rolls[0],check.flags?.pf2e?.context?.outcome,check);
     }
    }else await actor.saves.fortitude.roll({dc:{value:dc},skipDialog:false,event:null,item,extraRollOptions:['action:shake-it-off'],callback:settle});
    return frightenedResult+(reduction??'恶心豁免尚未完成。');
   }
   if(action==='av:wheel'){
    const turn=turnKey(game);if(!turn)throw new UserFacingError('熵能轮需要遭遇回合来限制每回合微子增长。');
    const rank=message.flags?.pf2e?.origin?.castRank??item.rank??item.system.level?.value;if(!Number.isInteger(rank)||rank<1||rank>10)throw Error('缺少熵能轮实际施法环级。');
    const cast=castState(item,message),amped=cast.amped&&!cast.alternateAmp;
    const effect=await loadEffect(AV_SOURCES.wheelEffect);effect.system.level={value:rank};effect.system.badge={...effect.system.badge,value:Math.min(rank,amped?2:1),max:rank};
    effect.system.duration={value:1,unit:'minutes',expiry:null,sustained:false};effect.system.start={value:now(),initiative:null};
    effect.flags??={};effect.flags[MODULE_ID]={av:{kind:'wheel',casterUuid:actor.uuid,expiresAt:now()+60,lastTurn:turn,countedTurns:[turn],step:amped?2:1,castMessageId:message.id}};
    const oldNative=values(actor.items).filter(i=>source(i)===AV_SOURCES.wheelEffect&&!own(i));
    if(oldNative.length)await actor.deleteEmbeddedDocuments('Item',oldNative.map(i=>i.id));
    await replace(actor,'wheel',effect);return '熵能轮已开始：微子按回合自动累积，一分钟后结束。';
   }
   })();
   const balm=applyBalm?await applyBalm():'';
   return [result,balm,waveEnergy?`本次热流谐摆使用${waveEnergy==='fire'?'火焰':'寒冷'}能量，卡上的伤害已固定。`:''].filter(Boolean).join(' ')||'本次施法未采用心灵疗愈增幅。';
  }));
 }
 async function processMessage(message){
  const eventTurn=turnKey(game);
  if(!isGM(game)||message.flags?.[MODULE_ID]?.avProcessed||message.flags?.pf2e?.appliedDamage?.isReverted)return;
  const pf=message.flags?.pf2e??{},type=pf.context?.type,options=[...pf.origin?.rollOptions??[],...pf.context?.options??[]];
  // Only a warp save, a use card or a damage receipt can settle anything here; ChatMessagePF2e#item
  // rebuilds the item on every read, so other messages never reach it.
  const used=!message.isRoll&&!message.isCheckRoll&&!message.rolls?.length&&options.some(o=>o==='origin:action:slug:cast-a-spell'||o==='origin:action:slug:use-action');
  if(!(message.isCheckRoll&&type==='saving-throw')&&!used&&type!=='damage-taken')return;
  const item=message.item??(pf.origin?.uuid?await fromUuid(pf.origin.uuid):null);
  if(!item)return;
  const roller=message.actor??game.actors.get?.(message.speaker?.actor),user=game.users.get(author(message));
  if(!user||!roller?.testUserPermission?.(user,'OWNER'))return;
  if(message.isCheckRoll&&type==='saving-throw'&&[AV_SOURCES.warp,AV_SOURCES.coreWarp].includes(source(item))){
   if(roller.modeOfBeing&&roller.modeOfBeing!=='living')return;
   const core=source(item)===AV_SOURCES.coreWarp,degree=degreeOf(message),overlay=pf.origin?.variant?.overlays?.find(id=>WARP_VARIANTS[id]),actions=core?2:WARP_VARIANTS[overlay]??Number(item.system?.time?.value);
   if(degree<0||degree>3)return;
   const outcome=core?{enfeebled:degree===0?1:0,immunity:false}:getWarpOutcome(actions,degree),caster=await fromUuid(pf.origin?.actor??item.actor?.uuid);if(!caster||!roller)return;
   return queue.run(roller.uuid,async()=>{
    if(message.flags?.[MODULE_ID]?.avProcessed)return;
    const previousId=pf.context.isReroll?pf.context.options?.find(o=>o.startsWith(MODULE_ID+':av-reroll:'))?.slice((MODULE_ID+':av-reroll:').length):null;
    const previousSources=previousId?values(roller.items).filter(i=>own(i)?.saveMessageId===previousId&&own(i).casterUuid===caster.uuid&&own(i).sourceItemUuid===item.uuid):[];
    const previous=previousSources.filter(i=>['warp','core-warp'].includes(own(i).kind));
    if(actions===1&&findKind(roller,'warp-immunity')&&!previousSources.length)return message.update({[`flags.${MODULE_ID}.avProcessed`]:{status:'immune'}});
    const timing=outcome.enfeebled?(previous.find(i=>own(i).timing)?own(previous.find(i=>own(i).timing)).timing:nextTurn(game,caster)):null;
    await message.update({[`flags.${MODULE_ID}.avProcessed`]:{status:'claimed'}});
    if(previous.length)await roller.deleteEmbeddedDocuments('Item',previous.map(i=>i.id));
    if(outcome.enfeebled)await replace(roller,previousId?'warp-reroll:'+message.id:(core?'core-warp:':'warp:')+caster.uuid,timedEffect(core?'虚能噬：虚弱':'动态虚能噬：虚弱',core?'core-warp':'warp',now(),{seconds:3600,casterUuid:caster.uuid,timing,sourceItemUuid:item.uuid,saveMessageId:message.id,
     rules:[{key:'GrantItem',uuid:AV_SOURCES.enfeebled,allowDuplicate:true,onDeleteActions:{grantee:'cascade'},alterations:[{mode:'override',property:'badge-value',value:outcome.enfeebled}]}]}));
    if(outcome.immunity&&!previousId)await replace(roller,'warp-immunity',timedEffect('动态虚能噬：一动作版暂时免疫','warp-immunity',now(),{seconds:60,sourceItemUuid:item.uuid,saveMessageId:message.id,casterUuid:caster.uuid}));
    await message.update({[`flags.${MODULE_ID}.avProcessed`]:{status:'done'}});
   });
  }
  const caster=item.actor;
  if(!caster||source(item)===AV_SOURCES.wheel)return;
  const coldFire=(item.system?.traits?.value??[]).some(t=>t==='fire'||t==='cold')||options.some(o=>/^(?:origin:)?item:(?:trait|damage:type):(cold|fire)$/.test(o));
  const cast=used&&(item.type==='spell'&&options.includes('origin:action:slug:cast-a-spell')||['action','feat'].includes(item.type)&&options.includes('origin:action:slug:use-action'));
  // A condition/effect belongs to the damaged actor, not necessarily its creator.
  // Native persistent conditions do not retain a reliable damage-dealer UUID.
  const dealt=type==='damage-taken'&&['weapon','spell','feat','action'].includes(item.type)&&(pf.appliedDamage?.updates??[]).some(u=>u.value>0&&u.path.startsWith('system.attributes.hp.'));
  let damageQualifies=false,ambiguous=false;
  if(dealt){
   const marker=options.find(o=>o.startsWith(MODULE_ID+':source:'));
   const [messageId,index]=marker?.slice((MODULE_ID+':source:').length).split(':')??[];
   const original=game.messages.get(messageId),roll=original?.isDamageRoll&&original.rolls?.[Number(index)];
   const instances=values(roll?.instances).filter(i=>i.total>0&&(!i.persistent||i.options?.evaluatePersistent));
   // HP/temp-HP changes prove net damage, but not which component of a mixed
   // roll survived IWR and hardness. Never infer that from the weapon's tags.
   const energy=instances.filter(i=>['cold','fire'].includes(i.type));
   damageQualifies=energy.length>0&&energy.length===instances.length;
   ambiguous=energy.length>0&&!damageQualifies;
  }
  if(!(cast&&coldFire)&&!damageQualifies&&!ambiguous)return;
  return queue.run(caster.uuid,async()=>{
   if(message.flags?.[MODULE_ID]?.avProcessed)return;
   const effect=findKind(caster,'wheel'),turn=eventTurn;if(!effect||!turn)return;
   if(ambiguous&&!(cast&&coldFire))return message.update({[`flags.${MODULE_ID}.avProcessed`]:{status:'wheel-uncertain',actorUuid:caster.uuid,effectId:effect.id,castMessageId:own(effect).castMessageId,turn,reason:'混合伤害只记录了总生命变化。本次寒冷或火焰部分是否实际造成伤害待 GM 确认。'}});
   await growWheel(effect,turn);
   await message.update({[`flags.${MODULE_ID}.avProcessed`]:{status:'wheel'}});
  });
 }
 async function growWheel(effect,turn){
  const data=own(effect),turns=data.countedTurns??[data.lastTurn].filter(Boolean);
  if(turns.includes(turn))return '该回合已计数。';
  const previous=effect.system.badge.value,next=Math.min(effect.system.level.value,previous+data.step);
  await effect.update({'system.badge.value':next,[`flags.${MODULE_ID}.av.countedTurns`]:[...turns,turn],[`flags.${MODULE_ID}.av.lastTurn`]:turn});
  return `微子 ${previous} → ${next}。`;
 }
 async function reviewWheel(message,qualifies){
  gm();const record=message.flags?.[MODULE_ID]?.avProcessed;
  if(record?.status!=='wheel-uncertain'||!record.actorUuid)return;
  return queue.run(record.actorUuid,async()=>{
   gm();if(game.messages.get(message.id)!==message||message.flags[MODULE_ID].avProcessed.status!=='wheel-uncertain')return;
   const actor=await fromUuid(record.actorUuid),effect=actor&&findKind(actor,'wheel');
   let result='本次未造成寒冷或火焰伤害。';
   if(qualifies){
    if(!effect||effect.id!==record.effectId||own(effect).castMessageId!==record.castMessageId)throw new UserFacingError('此次施法的熵之轮转已经结束。');
    if(message.flags?.pf2e?.appliedDamage?.isReverted)throw new UserFacingError('该次伤害已撤销。');
    result=await growWheel(effect,record.turn);
   }
   await message.update({[`flags.${MODULE_ID}.avProcessed`]:{...record,status:'wheel-reviewed',result}});
  });
 }
 async function maintain(actor,{repairRules=true,checkEffects=true,itemId,current,observe}={}){
  if(!isGM(game)||!actor)return;
  return queue.run(actor.uuid,async()=>{
   if(!isGM(game))return;
   if(current&&!current(actor)){observe?.(actor,false);return;}
   const remove=[];let related=false;
   let items;
   if(itemId)items=[actor.items.get?actor.items.get(itemId):values(actor.items).find(i=>i.id===itemId)];
   else items=repairRules?values(actor.items):effectsOf(actor);
   for(const item of items){
    if(!isGM(game))return;
    if(!item)continue;
    if(repairRules){
     const repair=buildAvWaveRepair(item);if(repair){await item.update(repair);if(current&&!current(actor))return;}
    }
    if(!checkEffects)continue;
    const data=own(item);if(!data)continue;related=true;
    if(data.kind==='shield'&&data.claim){await shieldSettlement.preserveLegacyClaim(actor,item);if(current&&!current(actor))return;}
    let expired=Number.isFinite(data.expiresAt)&&data.expiresAt<=now()||timingExpired(game,data.timing);
    if(data.kind==='restore-save'){const caster=await fromUuid(data.casterUuid),unleashed=caster&&psyche(caster);expired||=!unleashed||!!data.psycheId&&unleashed.id!==data.psycheId;}
    // Timed effects carry a native minute duration equal to expiresAt, so PF2e
    // deletes them itself. It does not delete round effects when their encounter ends.
    const encounterEnded=!!data.timing&&!game.combats?.get(data.timing.combatId)?.started;
    if(expired&&(encounterEnded||!nativeRemovesExpired(item,game)))remove.push(item.id);
   }
   if(remove.length&&isGM(game)&&(!current||current(actor)))await safeDeleteEffects(actor,remove);
   if(!related)observe?.(actor,false);
  });
 }
 function register({Hooks,libWrapper,socket:socketApi,onError:report=onError}={}){
  const subscriptions=[];
  const unregisterShield=shieldSettlement.register({Hooks,socket:socketApi,onError:report});
  const unregisterCast=castEvents.register({libWrapper,socket:socketApi});
  const unregisterDamageSnapshot=registerAvDamageSnapshot({game,libWrapper});
  const unregisterRefocus=registerAvRefocusEvents({game,Hooks,libWrapper,registerActorUpdate:fn=>castEvents.addActorUpdateMiddleware(fn),refocusPrivacy,onError:report,runExclusive:(actor,fn)=>queue.run(actor.uuid,fn),
   actorMatchers:refocusSubscribers.map(subscriber=>subscriber.matchesActor),
   onRefocus:refocusSubscribers.length?async event=>{for(const subscriber of refocusSubscribers)if(subscriber.matchesActor(event.actor))await subscriber.onRefocus(event)}:undefined});
  const on=(name,fn)=>subscriptions.push([name,Hooks.on(name,fn)]);
  on('renderChatMessageHTML',(message,html)=>renderAvCard({game,message,html,reviewWheel,reviewRestore:restore.review,onError:report}));
  on('preCreateChatMessage',message=>{
   // A spell reaches ChatMessagePF2e#item only through its origin or an embedded casting.
   if(message.flags?.[MODULE_ID]?.avCast||!message.flags?.pf2e?.origin&&!message.flags?.pf2e?.casting?.embeddedSpell)return;
   const item=message.item;if(item?.type==='spell'&&resolveAction(item)){
    // Legacy drafts may have no creator snapshot. Origin tags take precedence
    // over a live reconstructed item; missing alternate choice is not invented.
    const saved=message.flags?.pf2e?.origin?.rollOptions?{itemUuid:item.uuid,sourceId:source(item),wave:isAvWaveSpell(item),actions:item.system?.time?.value??null,...castState(item,message)}:buildAvCastSnapshot(item,game);
    message.updateSource({[`flags.${MODULE_ID}.avCast`]:saved});
   }
  });
  const rerollPath='game.pf2e.Check.rerollFromMessage';
  if(libWrapper)libWrapper.register(MODULE_ID,rerollPath,async function(wrapped,message,options={}){
   const pf=message?.flags?.pf2e;
   if(!message?.isCheckRoll||pf?.context?.type!=='saving-throw'||![AV_SOURCES.warp,AV_SOURCES.coreWarp].includes(source(message.item)))return wrapped(message,options);
   const original=[...pf.context.options??[]],marker=MODULE_ID+':av-reroll:';
   // PF2e reroll clones only core/pf2e flags. A scoped roll option survives that
   // reconstruction and binds the replacement save to this exact original.
   message.updateSource({'flags.pf2e.context.options':[...original.filter(o=>!o.startsWith(marker)),marker+message.id]});
   try{return await wrapped(message,options);}finally{message.updateSource({'flags.pf2e.context.options':original});}
  },'WRAPPER');
  on('createChatMessage',message=>processMessage(message).catch(report));
  on('updateChatMessage',message=>processMessage(message).catch(report));
  // Token Actors are built only where stored items hold our effect or a wave feature to repair.
  const mayNeedMaintenance=deltaOrBase(data=>values(data.items).some(item=>!!own(item)||source(item)===WAVE_SOURCE));
  const actorsInScope=()=>{
   const actors=new Map(values(game.actors).map(a=>[a.uuid,a]));
   for(const actor of unlinkedTokenActors(game,mayNeedMaintenance))actors.set(actor.uuid,actor);
   for(const combatant of values(game.combat?.combatants))if(combatant.actor)actors.set(combatant.actor.uuid,combatant.actor);
   return [...actors.values()];
  };
  const enabled=()=>isGM(game);
  const index=createActorStateIndex({game,observedRecovery:true,matches:actor=>effectsOf(actor).some(item=>!!own(item)),mayMatch:deltaOrBase(data=>values(data.items).some(item=>!!own(item)))});
  let recovered=false,observedCombat,epoch=0;
  const registered=actor=>{
   if(!actor.isToken)return game.actors?.get?.(actor.id);
   const token=actor.token;
   return game.scenes?.get?.(token?.parent?.id)?.tokens?.get?.(token.id)?.actor;
  };
  const current=actor=>{
   const live=registered(actor);
   return live?live===actor:values(game.combat?.combatants).some(c=>c.actor===actor);
  };
  const inventoryChanged=changes=>Object.keys(changes??{}).some(k=>k==='items'||k==='-=items'||k.startsWith('items.')||k==='type');
  const tokenInventory=changes=>changes.delta===null||'-=delta' in changes||inventoryChanged(changes.delta)||Object.keys(changes).some(k=>k.startsWith('delta.')&&inventoryChanged({[k.slice(6)]:true}));
  index.register({on(name,listener){
   on(name,(doc,changes={},options)=>{
    if(!enabled()||!recovered||doc?.pack)return;
    if(name==='updateActor'&&options?.diff!==false&&!inventoryChanged(changes))return;
    if(name.endsWith('Item')&&doc.type!=='effect'&&!own(doc))return;
    if(name==='updateToken'&&(options?.diff===false||tokenInventory(changes)))return listener(doc,{actorId:doc.actorId});
    return listener(doc,changes);
   });
  }},{recover:false});
  on('updateScene',(scene,changes={},options)=>{
   if(!enabled()||!recovered)return;
   if(options?.diff===false||Object.keys(changes).some(k=>k.startsWith('tokens.'))){
    for(const token of values(scene.tokens))index.refresh(token.actor);
   }else if(Array.isArray(changes.tokens)){
    for(const row of changes.tokens)if('actorId' in row||'actorLink' in row||tokenInventory(row))index.refresh(scene.tokens.get(row._id)?.actor);
   }
  });
  const maintenance=createDirtyMaintenance({enabled,run:()=>{
   // The first timed pass observes the original cohort inside each Actor's queue.
   // Later passes read only owners whose effects still need a time or turn check.
   const generation=epoch;
   if(!recovered){index.initialize(actorsInScope());recovered=true;observedCombat=game.combat;}
   else if(observedCombat!==game.combat){
    observedCombat=game.combat;for(const c of values(observedCombat?.combatants))rememberCombatant(c);
   }
   const stillCurrent=actor=>generation===epoch&&current(actor);
   const observe=(actor,related)=>{if(generation===epoch)index.observe(actor,related);};
   return Promise.all(index.values().map(actor=>maintain(actor,{repairRules:false,current:stillCurrent,observe})));
  },onError:report}),all=()=>maintenance.request();
  function rememberCombatant(combatant){
   const actor=combatant.actor;if(actor&&!registered(actor))index.refresh(actor);
  }
  on('createCombatant',combatant=>{if(enabled()&&recovered&&combatant.parent===game.combat)rememberCombatant(combatant);});
  on('updateCombatant',(combatant,changes={},options)=>{
   if(enabled()&&recovered&&combatant.parent===game.combat&&(options?.diff===false||['actorId','tokenId','sceneId'].some(key=>key in changes)))rememberCombatant(combatant);
  });
  const repairs=createInventoryRepairs({on,game,enabled,actors:actorsInScope,inScene:scene=>!!scene&&game.scenes?.get?.(scene.id)===scene,
   repair:(actor,current)=>maintain(actor,{checkEffects:false,current}),onError:report});
  const repairChanged=item=>{
   if(enabled()&&item.actor&&source(item)===WAVE_SOURCE)return maintain(item.actor,{checkEffects:false,itemId:item.id}).catch(report);
  };
  on('createItem',repairChanged);on('updateItem',repairChanged);
  let electedGM=game.users.activeGM?.id;
  const authorityChanged=()=>{const current=game.users.activeGM?.id;if(current===electedGM)return;electedGM=current;epoch++;index.invalidate();recovered=false;return repairs.request()};
  on('userConnected',authorityChanged);on('updateUser',authorityChanged);
  repairs.request();
  on('updateCombat',(combat,changes={})=>{if(combat===game.combat&&Object.keys(changes).some(k=>k==='combatants'||k.startsWith('combatants.')))observedCombat=undefined;if(!isUnrelatedMaintenanceUpdate(changes,COSMETIC_UPDATE_FIELDS))return all()});on('deleteCombat',all);on('updateWorldTime',all);on('deleteItem',item=>{if(effectSlug(item)==='unleash-psyche')return all()});
  return ()=>{epoch++;maintenance.dispose();repairs.dispose();for(const[name,id]of subscriptions)Hooks.off(name,id);unregisterShield();unregisterCast();unregisterDamageSnapshot();unregisterRefocus();if(libWrapper)libWrapper.unregister(MODULE_ID,rerollPath);};
 }
 return {resolveAction,captureUsage,executeUsage,processMessage,maintain,register,beforeDamage:shieldSettlement.beforeDamage,afterDamage:shieldSettlement.afterDamage};
}
