import { MODULE_ID, hasSource } from './rules.mjs';
import {withDamageMessageTarget} from './damage-message-targets.mjs';
import {selectedRuneWeaponId,isCuttingWeapon} from './rune-transfer.mjs';
import {manualDamageRoll as rollManualDamage,manualDamagePrivacy,nativeRollEvent,restrictNativePrivacy} from './manual-native-roll.mjs';
import {nativeRemovesExpired,safeDeleteEffects} from './runtime.mjs';
import {ChoiceCancelled,cancelledUsage} from './native-context.mjs';
import {cardButtons,showChatMessage} from './card-markup.mjs';
import {attackNumberLabel,strikeAttackMaps} from './strike-choice-fields.mjs';
import {AlreadyHandledError,UserFacingError} from './errors.mjs';
import {unlinkedTokenActors,deltaOrBase} from './actor-state-index.mjs';

export const CAMPAIGN_SOURCES=Object.freeze({
 keenEye:'Compendium.pf2e.feats-srd.Item.X9UprPmeU3ovOgwb',
 walls:'Compendium.pf2e.actionspf2e.Item.IBEbFlMmDbGsrN4G',
 paragon:'Compendium.pf2e.feats-srd.Item.xOMwuKCf02aFzyp3',
 battleMedicine:'Compendium.pf2e.feats-srd.Item.wYerMk6F1RZb0Fwt',
 cutting:'Compendium.pf2e.feats-srd.Item.pe8a7WDz0MIY45uO',
 drink:'Compendium.pf2e.actionspf2e.Item.vZwa0PZLQvm3X5ME',
 barrowsEdge:'Compendium.pf2e.classfeatures.Item.LfgeEJgJdA8WAKV8',
 shatter:'Compendium.pf2e.feats-srd.Item.zbxqYhmn7KbqR2Sb',
 slam:'Compendium.pf2e.feats-srd.Item.39CqlOzlHjEhh0E4',
 crashing:'Compendium.pf2e.feats-srd.Item.yTh9QwAf0hadP91j',
 godless:'Compendium.pf2e.feats-srd.Item.tnzZvaJ97t0N9g6y',
 mortal:'Compendium.pf2e.feats-srd.Item.mEk2POFNU1Q0TQg2',
 medic:'Compendium.pf2e.feats-srd.Item.MJg24e9fJd7OASvF',
 robust:'Compendium.pf2e.feats-srd.Item.yTLGclKtWVFZLKIz',
});
const OFF_GUARD='Compendium.pf2e.conditionitems.Item.AJh5ex99aV6VTggg';
const FRIGHTENED='Compendium.pf2e.conditionitems.Item.TBSHQspnbcqxsmjL';
const WALLS_EFFECT='Compendium.pf2e.feat-effects.Item.dn7P5RzMZugxiWri';
const BM_IMMUNITY='Compendium.pf2e.feat-effects.Item.2XEYQNZTCGpdkyR6';
const values=value=>Array.from(value?.values?.()??value?.contents??value??[]);
const feature=(actor,...keys)=>values(actor?.items).find(item=>!item.suppressed&&!item.isSuppressed&&!item.system?.suppressed&&keys.some(key=>hasSource(item,CAMPAIGN_SOURCES[key])));
const own=item=>item?.flags?.[MODULE_ID]??{};
const opts=message=>message?.flags?.pf2e?.context?.options??[];
const degree=message=>message?.rolls?.[0]?.options?.degreeOfSuccess??({criticalFailure:0,failure:1,success:2,criticalSuccess:3}[message?.flags?.pf2e?.context?.outcome]);
const tokenDoc=token=>token?.document??token;
const actorTokens=actor=>values(actor?.getActiveTokens?.(true,true)).map(tokenDoc);
const isFist=item=>item?.system?.baseItem==='fist'||item?.baseType==='fist'||item?.slug==='fist';
const traits=item=>new Set(item?.traits??item?.system?.traits?.value??[]);
const melee=item=>item?.isMelee===true||item?.system?.range===null;
const eligibleWeapon=isCuttingWeapon;
const activeGM=game=>Boolean(game?.user?.isGM&&game.user.id===game.users?.activeGM?.id);
const parentCondition=c=>c.isLocked||c.inMemoryOnly||c.system?.references?.parent?.id||c.flags?.pf2e?.grantedBy;
const conditionValue=c=>c.value??c.system?.value?.value??0;
const labels={sickened:'恶心',enfeebled:'力竭',clumsy:'笨拙',frightened:'惊惧',stunned:'震慑',stupefied:'呆滞',drained:'流失'};
const randomId=()=>globalThis.foundry?.utils?.randomID?.()??globalThis.crypto.randomUUID().replaceAll('-','').slice(0,16);
const TRIP_NEXT='想摔绊就点本卡的「猛烈摔击」按钮：目标倒地并受摔绊伤害。不摔绊就不用点。';
const TRIP_UNCONFIRMED='摔绊伤害已掷出；目标是否倒地、摔绊伤害是否已应用待 GM 确认。';
const tripLabel=die=>die==='d6'?'猛烈摔击：倒地＋1d6 钝击':`猛烈摔击：倒地＋1${die} 钝击（武器骰）`;

export function inspectKeenEye(actor){
 const items=values(actor?.items),old=items.filter(i=>own(i).campaignKey==='keen-eye');
 const native=items.some(i=>own(i).campaignKey!=='keen-eye'&&!i.suppressed&&!i.isSuppressed&&(i.system?.rules?.some(r=>r.key==='Sense'&&r.selector==='lifesense'&&Number(r.range)>=30)||Number(i.system?.subfeatures?.senses?.lifesense?.range)>=30));
 const needed=!!feature(actor,'keenEye')&&!native,rule=old[0]?.system?.rules;
 const ready=old.length===1&&rule?.length===1&&rule[0].key==='Sense'&&rule[0].selector==='lifesense'&&rule[0].acuity==='imprecise'&&rule[0].range===30;
 return {native,patches:old.length,action:needed?(ready?'none':'repair'):old.length?'remove':'none'};
}

export function paragonConditionChoices(actor,target){
 const allowed=new Set(['sickened','enfeebled','clumsy']);
 if((actor.skills?.medicine?.rank??actor.system?.skills?.med?.rank??0)>=4){allowed.add('frightened');allowed.add('stunned')}
 if(feature(actor,'godless')){allowed.add('stupefied');allowed.add('drained')}
 return values(target.conditions).filter(c=>allowed.has(c.slug)&&conditionValue(c)>0&&!parentCondition(c))
  .map(c=>({value:c.id,label:`${labels[c.slug]} ${conditionValue(c)} → ${Math.max(0,conditionValue(c)-1)}`}));
}

export function nextOwnTurnTiming(actor,combat,expiry='turn-end'){
 if(!combat?.started)return null;
 const index=combat.turns?.findIndex(c=>c.actor?.uuid===actor.uuid)??-1;
 if(index<0||combat.turns[index].initiative==null)return null;
 const rounds=index>combat.turn?0:1;
 return {combatId:combat.id,combatantId:combat.turns[index].id,endRound:combat.round+rounds,rounds,initiative:combat.turns[index].initiative,expiry};
}

function baseEffect(name,kind,rules=[],duration={value:-1,unit:'unlimited',expiry:null,sustained:false}){
 return {name,type:'effect',img:'icons/svg/aura.svg',system:{description:{value:''},level:{value:1},traits:{value:[],rarity:'common'},duration,start:{value:0,initiative:null},tokenIcon:{show:true},rules},flags:{[MODULE_ID]:{kind}}};
}

export function buildCuttingEffect({targetSignature,targetUuid,next,weaponIds=[],sourceMessageId,worldTime,initiative,rounds=1}){
 if(!targetSignature||!targetUuid||!['fist','weapon'].includes(next))throw new UserFacingError('断天剑，碎地拳需要明确目标及下一次攻击类型。');
 const predicate=[`target:signature:${targetSignature}`,...next==='fist'?['item:base:fist']:['item:type:weapon','item:melee',{not:'item:category:unarmed'},{or:['item:usage:hands:1','item:trait:agile','item:trait:finesse']}]];
 const data=baseEffect('断天剑，碎地拳：下一次攻击','campaign-cutting',[{key:'EphemeralEffect',selectors:['strike-attack-roll'],uuid:OFF_GUARD,predicate}],{value:rounds,unit:'rounds',expiry:'turn-end',sustained:false});
 data.system.start={value:worldTime,initiative};Object.assign(data.flags[MODULE_ID],{targetUuid,next,sourceMessageId});return data;
}

export function parseCampaignStrike(message){
 const context=message?.flags?.pf2e?.context;
 if(context?.type!=='attack-roll'||context.action!=='strike')return null;
 const prefix=`${MODULE_ID}:campaign:`;
 const marker=opts(message).find(o=>typeof o==='string'&&o.startsWith(prefix));
 if(!marker)return null;
 const [action,usageId,...rest]=marker.slice(prefix.length).split(':');
 return ['shatter','slam'].includes(action)&&/^[A-Za-z0-9_-]+$/.test(usageId??'')&&!rest.length?{action,usageId}:null;
}

export function appliedDamageAmount(receipt){
 if(!receipt||receipt.isHealing||receipt.isReverted)return 0;
 return (receipt.updates??[]).filter(u=>['system.attributes.hp.value','system.attributes.hp.temp','system.attributes.hp.sp.value'].includes(u.path))
  .reduce((sum,u)=>sum+(Number.isFinite(u.value)&&u.value>0?u.value:0),0);
}

function captureTokenActor(token,game){
 const actor=token?.actor,baseActor=token?.baseActor,actorId=token?.actorId,actorLink=token?.actorLink,synthetic=actor?.isToken===true;
 return {actor,current:()=>{
  if(!actor||!token||token.actor!==actor||token.baseActor!==baseActor||token.actorId!==actorId||token.actorLink!==actorLink||(actor.isToken===true)!==synthetic)return false;
  if(synthetic)return token.documentName==='Token'&&actor.token===token&&actor.parent===token&&actorLink===false&&!!baseActor&&actorId===baseActor.id&&actor.id===baseActor.id&&game.actors.get(actorId)===baseActor;
  return baseActor===undefined||baseActor===actor&&actorId===actor.id&&actorLink===true&&game.actors.get(actorId)===baseActor;
 }};
}

/** Normal-use provider. All document mutations run on the elected GM. */
export function createCampaignFeats({game,fromUuid=globalThis.fromUuid,choose,runNative,manualDamageRoll=rollManualDamage,refresh=message=>globalThis.ui?.chat?.updateMessage?.(message,{notify:false}),onError=error=>console.error(MODULE_ID,error)}={}){
 const queues=new Map(),hooks=[];
 const serial=(key,callback)=>{const pending=(queues.get(key)??Promise.resolve()).catch(()=>{}).then(callback);queues.set(key,pending);pending.finally(()=>{if(queues.get(key)===pending)queues.delete(key)}).catch(()=>{});return pending};
 const gm=()=>{if(!activeGM(game))throw Error('此能力必须由当前主GM统一结算。')};
 const owner=(actor,user)=>{gm();if(actor?.type!=='character'||!user||!actor.testUserPermission?.(user,'OWNER'))throw new UserFacingError('没有此角色的所有者权限。')};
 const pick=async(actor,user,title,prompt,choices)=>{if(!choices.length)throw new UserFacingError(`${title}：没有合法选项。`);const value=choices.length===1?choices[0].value:await choose?.({actor,user,title,prompt,choices});if(value==null)throw new ChoiceCancelled('已取消选择。');if(!choices.some(c=>c.value===value))throw new UserFacingError('已取消选择。');return value};
 const saveFlag=(doc,key,value)=>doc.update({[`flags.${MODULE_ID}.${key}`]:value});
  const upsert=async(actor,key,data,guard)=>{
   const guarded=typeof guard==='function';guard??=()=>{};
   guard();
  const found=values(actor.items).filter(i=>own(i).campaignKey===key);
   if(!data){if(found.length){await actor.deleteEmbeddedDocuments('Item',found.map(i=>i.id));guard();}return}
  data.flags??={};data.flags[MODULE_ID]={...data.flags[MODULE_ID],campaignKey:key};
   const embedded=item=>item?.type==='effect'&&item.actor===actor&&(!item.parent||item.parent===actor)&&actor.items.get(item.id)===item;
   const saved=item=>embedded(item)&&Object.entries(data.flags[MODULE_ID]).every(([field,value])=>own(item)[field]===value);
   const original=()=>{if(guarded&&found.some(item=>!embedded(item)))throw Error('竖起盾墙的原始效果文档已改变；保留已有的效果。');};
   if(found.length){guard();original();await found[0].update(data);guard();if(guarded&&!saved(found[0]))throw Error('竖起盾墙的效果更新未能确认。');if(found.length>1){original();await actor.deleteEmbeddedDocuments('Item',found.slice(1).map(i=>i.id));guard();if(guarded&&found.slice(1).some(item=>actor.items.get(item.id)))throw Error('竖起盾墙的重复效果清理尚未确认。');}if(guarded&&!saved(found[0]))throw Error('竖起盾墙的原始效果已改变。');return found[0]}
   guard();const result=await actor.createEmbeddedDocuments('Item',[data]);guard();if(guarded&&(!Array.isArray(result)||result.length!==1||!saved(result[0])))throw Error('竖起盾墙的效果创建未能确认；保留待结算回执。');return result[0];
 };
 const targets=async message=>{
  const uuids=[...own(message).usageInput?.targetUuids??[]];
  const context=message?.flags?.pf2e?.context;
  if(!uuids.length){const target=context?.target?.token??context?.target?.uuid??message?.target?.token?.uuid;if(target)uuids.push(target)}
  return (await Promise.all([...new Set(uuids)].map(async uuid=>typeof uuid==='string'?fromUuid(uuid):tokenDoc(uuid)))).filter(t=>t?.actor).map(tokenDoc);
 };
 const oneTarget=async(actor,message,user,title,prompt,filter=()=>true)=>{
  const all=(await targets(message)).filter(filter);const id=await pick(actor,user,title,prompt,all.map(t=>({value:t.uuid,label:t.name??t.actor.name})));return all.find(t=>t.uuid===id);
 };
 const distance=(actor,target)=>{
  const source=actorTokens(actor)[0],a=source?.object,b=target?.object;
  return a&&b&&typeof a.distanceTo==='function'?a.distanceTo(b):null;
 };
 const requireMeleeTarget=(actor,target,item)=>{
  const d=distance(actor,target),reach=actor.getReach?.({action:'attack',weapon:item})??item?.reach??actor.system?.attributes?.reach?.general??5;
  if(d===null||d>reach)throw new UserFacingError('目标不在这次近战打击触及范围内。');
 };
 const nativeEffect=async uuid=>{const item=await fromUuid(uuid);if(!item?.toObject)throw Error('无法读取原生能力效果。');const data=item.toObject();delete data._id;return data};
 const userFor=message=>message.author??game.users?.get?.(message.user?.id??message.user);
 const messageItem=async message=>message.item??(message.flags?.pf2e?.origin?.uuid?await fromUuid(message.flags.pf2e.origin.uuid):null);
 const recordResult=(message,text)=>message.update({[`flags.${MODULE_ID}.campaignResult`]:text,...own(message).usage?{[`flags.${MODULE_ID}.usage`]:{...own(message).usage,result:text}}:{}});
 // One write for the Slam state and, when given, the card's status line; `next` shows only while waiting.
 const saveSlam=(usage,strike,{status='waiting',result,next=null}={})=>usage.update({[`flags.${MODULE_ID}.campaignStrike`]:strike,...result?{
  [`flags.${MODULE_ID}.campaignResult`]:result,
  ...own(usage).usage?{[`flags.${MODULE_ID}.usage`]:{...own(usage).usage,status,result,next,...status==='error'?{error:result,userFacing:true}:{}}}:{}}:{}});
 const damageRollClass=()=>game.pf2e?.DamageRoll??globalThis.CONFIG?.Dice?.rolls?.find(c=>c.name==='DamageRoll');
 async function postDamage({actor,item,target,formula,options=[],checkId=null,usageId=null,outcome='success',minimumPrivacy,validate}){
  const requester=game.user,targetActor=target.actor,sources=[...new Set([checkId,usageId,minimumPrivacy?.id].filter(Boolean))].map(id=>game.messages.get(id));
  const assertLive=async()=>{
   gm();if(game.user!==requester||requester.active===false)throw Error('投骰窗口期间主GM已改变，尚未继续伤害。');
   const [sourceActor,sourceItem,currentTarget]=await Promise.all([fromUuid(actor.uuid),fromUuid(item?.uuid),fromUuid(target.uuid)]);
   gm();if(game.user!==requester||sourceActor!==actor||sourceItem!==item||currentTarget!==target||target.actor!==targetActor||sources.some(source=>!source||game.messages.get(source.id)!==source))throw new UserFacingError('投骰窗口期间原来源或目标已改变，尚未继续伤害。');
   validate?.();
  };
  await assertLive();
  const Roll=damageRollClass();if(!Roll)throw Error('当前系统缺少原生DamageRoll。');
  let roll,privacy;
  if(typeof runNative==='function'){
   const usage=game.messages.get(usageId),user=userFor(usage);
   if(!usage||!user)throw new UserFacingError('本次伤害的原使用者或活动卡已失效。');
   const activityItem=await messageItem(usage)??item;
   if(activityItem.actor?.uuid!==actor.uuid)throw new UserFacingError('本次伤害的原活动能力已失效。');
   const result=await runNative({actor,message:usage,user},{type:'formula-damage',itemUuid:activityItem.uuid,targetUuid:target.uuid,formula,options,minimumPrivacy:{blind:minimumPrivacy?.blind===true,whisper:[...minimumPrivacy?.whisper??[]]}});
   if(result?.status==='rolled'){roll=result.roll;privacy=result.privacy;}
  }else{
   roll=await manualDamageRoll({game,roll:new Roll(formula)});privacy=roll?manualDamagePrivacy(roll,minimumPrivacy):null;
  }
  if(!roll)throw new UserFacingError('已取消本次伤害投骰，尚未发布或应用伤害。');
  await assertLive();
  const message=await roll.toMessage(withDamageMessageTarget({speaker:globalThis.ChatMessage?.getSpeaker?.({actor,token:actorTokens(actor)[0]})??{actor:actor.id},...privacy?{blind:privacy.blind,whisper:privacy.whisper}:{},flags:{
   pf2e:{origin:item.getOriginData?.()??{uuid:item.uuid,type:item.type,actor:actor.uuid},context:{type:'damage-roll',sourceType:'attack',domains:['damage','strike-damage'],options:[...options],outcome,target:{actor:target.actor.uuid,token:target.uuid}}},
   [MODULE_ID]:{usageGenerated:true,campaignAttackMessageId:checkId,campaignUsageId:usageId,usageInput:{targetUuids:[target.uuid]}}
   }},target.uuid),privacy?{messageMode:privacy.messageMode}:{});
  return {roll,message,assertLive};
 }

 async function maintain(actor){
  gm();if(actor?.type!=='character')throw new UserFacingError('请选择需要检查灵识的角色。');
  return serial(`keen-eye:${actor.uuid}`,async()=>{
   gm();const {action}=inspectKeenEye(actor);if(action==='none')return inspectKeenEye(actor);
   const data=action==='repair'?baseEffect('灵识：生命感知','campaign-keen-eye',[{key:'Sense',selector:'lifesense',acuity:'imprecise',range:30}]):null;
   if(data)data.system.tokenIcon.show=false;
   await upsert(actor,'keen-eye',data);return inspectKeenEye(actor);
  });
 }

 async function walls(ctx){
   const {actor,item,message,user}=ctx,originalGM=game.user,sourceOrigin=structuredClone(message.flags?.pf2e?.origin??{}),speaker=structuredClone(message.speaker??{}),input=structuredClone(own(message).usageInput??{});
   const source=speaker.scene&&speaker.token?game.scenes.get(speaker.scene)?.tokens.get(speaker.token):actorTokens(actor)[0],scene=source?.parent;
   const targetActors=new Map(values(scene?.tokens).map(token=>[token,token.actor]));
   const sourceBinding=captureTokenActor(source,game),targetBindings=new Map([...targetActors.keys()].map(token=>[token,captureTokenActor(token,game)]));
   const assertSource=()=>{
    owner(actor,user);
    if(sourceBinding.actor!==actor||!sourceBinding.current())throw Error('竖起盾墙的原始Token与基础Actor已改变。');
    if(game.user!==originalGM||game.users.activeGM!==originalGM||game.users.get(originalGM.id)!==originalGM)throw Error('竖起盾墙的原始主GM文档已改变。');
    if(game.users.get(user.id)!==user||actor.items.get(item.id)!==item||item.actor!==actor||!hasSource(item,CAMPAIGN_SOURCES.walls)||item.suppressed===true||item.isSuppressed||item.system?.suppressed||game.messages.get(message.id)!==message||(message.author?.id??message.author??message.user?.id??message.user)!==user.id||message.flags?.pf2e?.origin?.uuid!==item.uuid||message.flags.pf2e.origin.actor!==actor.uuid||JSON.stringify(message.flags.pf2e.origin)!==JSON.stringify(sourceOrigin)||JSON.stringify(message.speaker)!==JSON.stringify(speaker)||JSON.stringify(own(message).usageInput??{})!==JSON.stringify(input)||!source||!scene||game.scenes.get(scene.id)!==scene||scene.tokens.get(source.id)!==source||source.actor!==actor||!actor.isToken&&game.actors.get(actor.id)!==actor||!source.object)throw new UserFacingError('竖起盾墙的原始来源、权限或指示物已改变。');
   };
   assertSource();
   return serial(`walls:${actor.uuid}`,async()=>{
    assertSource();if(own(message).campaignWalls)throw new AlreadyHandledError('本条竖起盾墙已经进入结算，不会重复施加效果。');
    const target=await oneTarget(actor,message,user,'竖起盾墙','选择15尺内盟友',t=>t.actor.uuid!==actor.uuid&&(actor.isAllyOf?.(t.actor)??t.actor.type==='character')&&distance(actor,t)!==null&&distance(actor,t)<=15);
    const targetActor=targetActors.get(target);let receipt=null;
    const assertLive=()=>{
     assertSource();const range=source.object.distanceTo?.(target.object);
     if(!targetBindings.get(target)?.current())throw Error('竖起盾墙的原始盟友Token与基础Actor已改变。');
     if(receipt&&JSON.stringify(own(message).campaignWalls)!==JSON.stringify(receipt))throw Error('竖起盾墙的待结算回执已改变；不会重复施加效果。');
     if(!targetActor||target.parent!==scene||scene.tokens.get(target.id)!==target||target.actor!==targetActor||!targetActor.isToken&&game.actors.get(targetActor.id)!==targetActor||targetActor.uuid===actor.uuid||!(actor.isAllyOf?.(targetActor)??targetActor.type==='character')||!Number.isFinite(range)||range<0||range>15)throw new UserFacingError('竖起盾墙的原始盟友或15尺范围已改变；保留已有的效果。');
    };
    assertLive();const data=await nativeEffect(WALLS_EFFECT);assertLive();
    data.system.duration={value:1,unit:'minutes',expiry:'turn-start',sustained:false};data.system.start={value:game.time.worldTime,initiative:actor.combatant?.initiative??null};
    data.flags={...data.flags,[MODULE_ID]:{kind:'campaign-walls',sourceActorUuid:actor.uuid,sourceMessageId:message.id}};
    receipt={status:'applying',actorUuid:actor.uuid,itemUuid:item.uuid,targetUuid:target.uuid,targetActorUuid:targetActor.uuid};
    await saveFlag(message,'campaignWalls',receipt);assertLive();
    await upsert(actor,`walls:${actor.uuid}`,structuredClone(data),assertLive);
    await upsert(targetActor,`walls:${actor.uuid}`,structuredClone(data),assertLive);
    assertLive();receipt={...receipt,status:'done'};await saveFlag(message,'campaignWalls',receipt);assertLive();
    return `已为${actor.name}与${targetActor.name}施加竖起盾墙，持续1分钟。`;
   });
 }

 async function applyParagon(actor,target,user,message,guard=()=>{}){
  owner(actor,user);
  if(!feature(actor,'paragon'))return '';
  const choices=paragonConditionChoices(actor,target);if(!choices.length)return '没有可降低的独立条件。';
  const originals=new Map(values(target.conditions).map(condition=>[condition.id,condition]));
  if(feature(actor,'mortal'))choices.push({value:'gm',label:'交给 GM：按过去 24 小时的治疗史处理全部适用状态'});
  const id=choices.length===1?choices[0].value:await choose({actor,user,title:'典范战地医疗',prompt:'选择降低的状态',choices});
  owner(actor,user);guard();
  if(!id)return '已保留患者状态，可按本次医疗结果手动结算典范。';
  if(id==='gm'&&feature(actor,'mortal'))return '典范状态待 GM 确认：患者过去 24 小时的治疗史符合时，全部适用状态减 1，检定大成功则减 2。';
  const condition=values(target.conditions).find(c=>c.id===id);
  if(!condition||originals.get(id)!==condition||parentCondition(condition)||!paragonConditionChoices(actor,target).some(c=>c.value===id))throw new UserFacingError('所选条件已变化，未降低条件。');
  await target.decreaseCondition(condition);
  const text=`${target.name}的${labels[condition.slug]}降低1。`;if(message)await recordResult(message,text);return text;
 }

 async function battleMedicine({actor,item,message,user}){
  if(own(message).campaignMedicine)throw new UserFacingError('这次战地医疗已经掷过检定，请看卡上的进度。');
  const target=await oneTarget(actor,message,user,'战地医疗','选择触及内目标',t=>distance(actor,t)!==null&&distance(actor,t)<=5);
  const patient=target.actor,scene=target.parent,baseActor=target.baseActor;
  const stat=actor.skills?.medicine??actor.getStatistic?.('medicine');
  if(!stat?.check?.roll||stat.rank<1)throw new UserFacingError('战地医疗需要医疗受训。');
  const immunities=()=>values(patient.items).filter(i=>hasSource(i,BM_IMMUNITY)&&i.isExpired!==true);
  const healer=i=>own(i).healerUuid??i.system?.context?.origin?.actor;
  const immunity=immunities().find(i=>healer(i)===actor.uuid);
  if(immunity&&feature(actor,'medic'))return {status:'waiting',result:`患者仍免疫你的战地医疗。医师入门的${stat.rank>=3?'每小时':'每日'}一次例外能否使用待 GM 确认；能用时请手动记录次数并对该患者施治。`};
  if(immunity)throw new UserFacingError('目标仍然免疫你的战地医疗。');
  if(immunities().some(i=>!healer(i)))return {status:'waiting',result:'患者有未标明治疗者的战地医疗免疫，治疗者和医师例外待 GM 确认后再施治。'};
  const rank=Number(await pick(actor,user,'战地医疗','选择DC',[15,20,30,40].slice(0,stat.rank).map((dc,index)=>({value:String(index+1),label:`DC ${dc} · ${['受训','专家','大师','传奇'][index]}`}))));
  let resultText='';
  const settle=async(roll,outcome,check)=>{
    const marker=`${MODULE_ID}:battle-medicine:${message.id}`,context=check?.flags?.pf2e?.context;
    const guard=()=>{
     owner(actor,user);
     if(target.actor!==patient||target.baseActor!==baseActor||target.parent!==scene||game.scenes.get(scene?.id)?.tokens.get(target.id)!==target||actor.items.get(item.id)!==item||game.messages.get(message.id)!==message||game.messages.get(check?.id)!==check||context?.type!=='skill-check'||context.isReroll||!context.options?.includes(marker)||context.target?.actor!==patient.uuid||context.target.token!==target.uuid||!feature(actor,'paragon'))throw new UserFacingError('医疗结果、患者或治疗者已改变，本次医疗待 GM 确认。');
    };guard();
    const dos=roll.options?.degreeOfSuccess??({criticalFailure:0,failure:1,success:2,criticalSuccess:3}[outcome]);
    if(![0,1,2,3].includes(dos))throw Error('原生战地医疗没有可核对的成败。');
    if(own(message).campaignMedicine||immunities().some(i=>!healer(i)||healer(i)===actor.uuid))throw new UserFacingError('患者免疫或卡上进度已改变，本次检定待 GM 确认。');
    const immunity=await nativeEffect(BM_IMMUNITY);
    guard();const robust=feature(patient,'robust'),short=(robust||feature(patient,'godless'))&&(patient===actor||patient.isAllyOf?.(actor));
    const progress={checkId:check.id,patientUuid:patient.uuid,targetUuid:target.uuid,degree:dos,stage:'immunity-pending'};
    const stage=async value=>{progress.stage=value;await saveFlag(message,'campaignMedicine',{...progress});guard();};
    await stage('immunity-pending');
    immunity._stats={...immunity._stats,compendiumSource:BM_IMMUNITY};
    immunity.system.duration={value:1,unit:short?'hours':'days',expiry:'turn-start',sustained:false};immunity.system.start={value:game.time.worldTime,initiative:null};
    immunity.system.context={...immunity.system.context,origin:{actor:actor.uuid,item:item.uuid}};
    immunity.flags={...immunity.flags,[MODULE_ID]:{kind:'campaign-battle-medicine-immunity',healerUuid:actor.uuid,sourceMessageId:message.id}};
    await upsert(target.actor,`battle-medicine:${actor.uuid}`,immunity);
    await stage('immune');
    if(dos===1){await stage('done');resultText='战地医疗失败，未恢复生命值；已记录免疫。';return}
    // PF2e applies the patient's healing-received rules to negative damage.
    const robustBonus=robust?.system?.rules?.some(r=>r.key==='FlatModifier'&&r.type==='circumstance'&&r.selector==='healing-received'&&r.value==='@actor.level')?patient.level:0;
    const medicBonus=feature(actor,'medic')?(rank-1)*5:0;
    const bonus=[0,10,30,50][rank-1]+Math.max(0,medicBonus-robustBonus);
    const formula=dos===0?'1d8':`(${dos===3?'4d8':'2d8'}${bonus?`+${bonus}`:''})[healing]`;
    try{
    const {roll:damage,assertLive}=await postDamage({actor,item,target,formula,options:['action:battle-medicine'],usageId:message.id,minimumPrivacy:check,validate:guard});
    // PF2e's native healing button passes a negative number: DamageRoll.alter
    // retains damage instances which IWR can reinterpret as positive damage.
    await assertLive();await stage('hp-pending');await target.actor.applyDamage({damage:dos>=2?-damage.total:damage,token:target,item,outcome:['criticalFailure','failure','success','criticalSuccess'][dos],rollOptions:new Set(['action:battle-medicine'])});
    await stage('hp-applied');
    const paragon=dos>=2?await applyParagon(actor,target.actor,user,check,guard):'';
    await stage('done');
    resultText=dos>=2?`战地医疗已恢复生命值并记录免疫。${paragon}`:'战地医疗大失败，已结算1d8伤害并记录免疫。';
    }catch(error){
     const detail=progress.stage==='immune'?'已记录本治疗者的免疫，尚未应用 HP':progress.stage==='hp-pending'?'已记录免疫，HP 是否写入请核对原生结果':'已记录免疫并应用 HP，典范状态请按原检定核对';
     throw Error(`${detail}。${error.message}`);
    }
  };
  let checkRoll;
  if(typeof runNative==='function'){
   const result=await runNative({actor,message,user},{type:'check',statistic:'medicine',itemUuid:item.uuid,targetUuid:target.uuid,dc:{value:[15,20,30,40][rank-1],visible:true},action:'battle-medicine',options:['action:battle-medicine',`${MODULE_ID}:battle-medicine:${message.id}`]});
   if(result?.status==='rolled'){
    const check=result.check??game.messages.get(result.messageId);checkRoll=check?.rolls?.[0];
    if(!checkRoll)throw Error('战地医疗的原生检定卡尚未同步，不能重复投骰。');
    await settle(checkRoll,check.flags?.pf2e?.context?.outcome,check);
   }
  }else checkRoll=await stat.check.roll({dc:{value:[15,20,30,40][rank-1],visible:true},target:target.actor,skipDialog:false,event:null,extraRollOptions:['action:battle-medicine',`${MODULE_ID}:battle-medicine:${message.id}`],callback:settle});
  if(!checkRoll)throw new UserFacingError('已取消战地医疗。');return resultText;
 }

 async function processCheck(message){
  if(!activeGM(game)||message.flags?.pf2e?.context?.type!=='attack-roll'||message.flags?.pf2e?.context?.action!=='strike')return;
  return serial('campaign-checks',async()=>{
   if(own(message).campaignCheck)return;
   const item=await messageItem(message),actor=item?.actor??message.actor,user=userFor(message);
   if(typeof item?.uuid!=='string'||!item.uuid||!actor||!user||!actor.testUserPermission?.(user,'OWNER'))return;
   if(!feature(actor,'cutting','barrowsEdge'))return;
   const [target]=await targets(message);if(!target)return;
   await saveFlag(message,'campaignCheck',true);
   const type=isFist(item)?'fist':eligibleWeapon(item)?'weapon':null;
   const consume=values(actor.items).filter(i=>own(i).kind==='campaign-cutting'&&own(i).targetUuid===target.actor.uuid&&own(i).next===type);
   if(consume.length)await safeDeleteEffects(actor,consume.map(i=>i.id));
   if(feature(actor,'barrowsEdge'))await saveFlag(actor,'campaignLastStrike',{messageId:message.id,itemUuid:item.uuid,targetUuid:target.actor.uuid,degree:degree(message),activity:message.id,combatId:game.combat?.id??null,round:game.combat?.round??null,turn:game.combat?.turn??null});
   if(!feature(actor,'cutting')||degree(message)<2||!type)return;
   const selectedOptions=opts(message).filter(o=>typeof o==='string'&&o.startsWith(`${MODULE_ID}:cutting-weapon:`));
   const selected=selectedOptions.length===1?selectedOptions[0].slice(`${MODULE_ID}:cutting-weapon:`.length):selectedOptions.length?null:selectedRuneWeaponId(actor);
   if(type==='weapon'&&item.id!==selected)return;
   const timing=nextOwnTurnTiming(actor,game.combat);if(!timing)return;
   const weaponIds=values(actor.system?.actions).filter(s=>eligibleWeapon(s.item)).map(s=>s.item.id);
   const next=type==='weapon'?'fist':'weapon';
   const effect=buildCuttingEffect({targetSignature:target.actor.signature??target.actor.id,targetUuid:target.actor.uuid,next,weaponIds,sourceMessageId:message.id,worldTime:game.time.worldTime,initiative:timing.initiative,rounds:timing.rounds});
   Object.assign(effect.flags[MODULE_ID],{timing});await upsert(actor,`cutting:${target.actor.uuid}:${next}`,effect);
  });
 }

 async function drinkFoes({actor,item,message,user}){
  return serial(`drink:${actor.uuid}`,async()=>{
   const last=own(actor).campaignLastStrike;
   if(!feature(actor,'barrowsEdge')||!last||last.degree<2||last.activity!==last.messageId||last.consumed)throw new UserFacingError('上一动作不是尚未使用的荒冢神锋成功打击，或已经结算。');
   if(last.combatId&&(last.combatId!==game.combat?.id||last.round!==game.combat?.round||last.turn!==game.combat?.turn))throw new UserFacingError('荒冢神锋打击已不是本次回合的上一动作。');
   const weapon=values(actor.items).find(i=>i.uuid===last.itemUuid);
   const tags=weapon?.system?.traits?.otherTags??[];
   const edge=feature(actor,'barrowsEdge'),selected=edge?.flags?.system?.rulesSelections?.existingIkon??edge?.system?.rules?.find(r=>r.key==='ChoiceSet'&&r.flag==='existingIkon')?.selection;
   if(!weapon||!tags.includes('physical-ikon:barrows-edge')&&selected!==weapon.id)throw new UserFacingError('上次武器不是绑定的荒冢神锋。');
   const attack=game.messages.get(last.messageId),receipts=own(attack).campaignDamage??[];
   const valid=receipts.filter(r=>r.targetUuid===last.targetUuid&&!r.reverted&&r.amount>0);
   if(!valid.length)throw new UserFacingError('这次打击的伤害还没应用；请先在伤害卡上应用伤害。');
   const snapshot=JSON.stringify(last),receiptSnapshot=JSON.stringify(valid);
   const stillCurrent=()=>{
    owner(actor,user);
    const current=(own(attack).campaignDamage??[]).filter(r=>r.targetUuid===last.targetUuid&&!r.reverted&&r.amount>0);
    const bound=weapon.system?.traits?.otherTags?.includes('physical-ikon:barrows-edge')||(edge.flags?.system?.rulesSelections?.existingIkon??edge.system?.rules?.find(r=>r.key==='ChoiceSet'&&r.flag==='existingIkon')?.selection)===weapon.id;
    if(!bound||game.messages.get(attack.id)!==attack||game.messages.get(message.id)!==message||actor.items.get(weapon.id)!==weapon||actor.items.get(item.id)!==item||feature(actor,'barrowsEdge')!==edge||JSON.stringify(own(actor).campaignLastStrike)!==snapshot||JSON.stringify(current)!==receiptSnapshot||last.combatId&&(last.combatId!==game.combat?.id||last.round!==game.combat.round||last.turn!==game.combat.turn))throw new UserFacingError('原打击、回合或实际伤害已改变。');
   };
   const confirmed=await choose({actor,user,title:'渴饮吾敌之血',prompt:'确认上一动作',choices:[{value:'heal',label:'确认荒冢神锋打击后没有使用其他动作，恢复生命值'},{value:'cancel',label:'取消'}]});
   if(confirmed!=='heal')return {status:'cancelled',result:'已取消治疗。'};
   stillCurrent();
   const amount=Math.floor(valid.reduce((sum,r)=>sum+r.amount,0)/2);
   const healing={checkId:attack.id,receipts:valid.map(r=>r.receiptId),amount,actual:null};
   await saveFlag(message,'campaignDrink',healing);stillCurrent();
   await saveFlag(actor,'campaignLastStrike',{...last,consumed:message.id});
   const hp=()=>actor.system.attributes?.hp?.value,before=hp(),token=actorTokens(actor)[0],marker=`${MODULE_ID}:drink:${message.id}`;
   if(amount>0){
    if(actor.applyDamage&&token)await actor.applyDamage({damage:-amount,token,item,final:true,rollOptions:new Set([marker])});
    else await actor.update({'system.attributes.hp.value':Math.min(actor.system.attributes.hp.max,actor.system.attributes.hp.value+amount)});
   }
   const result=values(game.messages).find(m=>m.flags?.pf2e?.context?.type==='damage-taken'&&m.speaker?.actor===actor.id&&opts(m).includes(marker));
   const receipt=result?.flags.pf2e.appliedDamage;
   const actual=receipt?.isHealing?-(receipt.updates??[]).filter(u=>u.path==='system.attributes.hp.value').reduce((sum,u)=>sum+u.value,0):result||!amount?0:Number.isFinite(before)&&Number.isFinite(hp())?Math.max(0,hp()-before):null;
   await saveFlag(message,'campaignDrink',{...own(message).campaignDrink,actual,healingId:result?.id??null});
   return '已使用渴饮吾敌之血。原打击与实际恢复量见本卡。';
  });
 }

 async function compositeStrike(ctx){
  const {actor,item,message,user}=ctx,action=ctx.action==='campaign:shatter-defenses'?'shatter':'slam';
  const title=action==='shatter'?'粉碎防御':'摔击';
  const target=await oneTarget(actor,message,user,title,'选择本次近战打击目标',t=>action!=='shatter'||t.actor.hasCondition?.('frightened'));
  const strikes=values(actor.system?.actions).filter(s=>s.ready!==false&&s.item?.isMelee===true&&s.variants?.length);
  const choices=strikes.flatMap((strike,index)=>strikeAttackMaps(strike).map(({value,label})=>({value:`${index}:${value}`,label,group:{key:String(index),label:strike.label??strike.item.name}})));
  const selection=await pick(actor,user,title,`${attackNumberLabel}？`,choices);
  const [index,map]=selection.split(':').map(Number),strike=strikes[index];requireMeleeTarget(actor,target,strike.item);
  const requester=game.user,targetActor=target.actor,originalWeapon=actor.items?.get?.(strike.item.id);
  const assertLive=async check=>{
   owner(actor,user);
   const [currentActor,currentTarget]=await Promise.all([fromUuid(actor.uuid),fromUuid(target.uuid)]);
   owner(actor,user);
   if(game.user!==requester||requester.active===false||currentActor!==actor||currentTarget!==target||target.actor!==targetActor||actor.items.get(strike.item.id)!==originalWeapon||actor.items.get(item.id)!==item||game.messages.get(message.id)!==message||check&&game.messages.get(check.id)!==check)throw new UserFacingError('本次打击的原来源、目标或主GM已改变，尚未继续伤害。');
  };
  const timing=nextOwnTurnTiming(actor,game.combat,'turn-start');
  if(action==='shatter'&&!timing)throw new UserFacingError('粉碎防御需要当前遭遇先攻，以追踪惊惧下限到期。');
  const marker=`${MODULE_ID}:campaign:${action}:${message.id}`;
  let state={action,actorUuid:actor.uuid,itemUuid:strike.item.uuid,targetUuid:target.actor.uuid,targetTokenUuid:target.uuid,map,checkId:null,degree:null,offGuardBefore:target.actor.hasCondition?.('off-guard')??false,timing,status:'rolling'};
  if(action==='slam')state.tripWeaponDie=strike.item.system?.equipped?.handsHeld===2?strike.item.system?.damage?.die??null:null;
  await saveFlag(message,'campaignStrike',state);
  const settle=async(result,outcome,check)=>{
   owner(actor,user);
   const degreeValue=result.options?.degreeOfSuccess??({criticalFailure:0,failure:1,success:2,criticalSuccess:3}[outcome]);
   state={...state,checkId:check.id,degree:degreeValue,offGuardBefore:state.offGuardBefore||opts(check).includes('target:condition:off-guard'),status:degreeValue>=2?'awaiting-damage':'miss'};
   await saveFlag(message,'campaignStrike',state);
   await saveFlag(check,'campaignUsageId',message.id);
   if(degreeValue<2)return;
   const method=degreeValue===3?'critical':'damage';
   let damage;
   const options=[marker,`${MODULE_ID}:campaign-damage:${message.id}:${check.id}`];
   if(typeof runNative==='function'){
    const result=await runNative({actor,message,user},{type:'damage',weaponId:strike.item.id,altUsageType:strike.item.altUsageType,map,critical:degreeValue===3,targetUuid:target.uuid,options,checkContext:check.flags?.pf2e?.context,minimumPrivacy:{blind:check.blind===true,whisper:[...check.whisper??[]]}});
    owner(actor,user);
    if(result?.status==='rolled'){
     await assertLive(check);
     const Roll=damageRollClass();damage=result.roll instanceof Roll?result.roll:Roll.fromJSON(typeof result.roll==='string'?result.roll:JSON.stringify(result.roll));
     const privacy=result.privacy?{...result.privacy,messageMode:result.privacy.messageMode==='self'&&user.id!==game.user.id?'gm':result.privacy.messageMode}:null,nativeContext=result.context??{},damageOptions=[...new Set([...opts(check),...strike.item.getRollOptions?.('item')??[],...actor.getRollOptions?.(['damage','strike-damage'])??[],...nativeContext.options??[],...options])];
     await damage.toMessage(withDamageMessageTarget({speaker:globalThis.ChatMessage?.getSpeaker?.({actor,token:actorTokens(actor)[0]})??{actor:actor.id},...privacy?{blind:privacy.blind,whisper:privacy.whisper}:{},flags:{pf2e:{origin:strike.item.getOriginData?.()??{uuid:strike.item.uuid,type:strike.item.type,actor:actor.uuid},context:{type:'damage-roll',sourceType:'attack',domains:nativeContext.domains??['damage','strike-damage'],options:damageOptions,traits:nativeContext.traits??[],outcome,mapIncreases:map,target:{actor:target.actor.uuid,token:target.uuid}}},[MODULE_ID]:{usageGenerated:true,campaignAttackMessageId:check.id,campaignUsageId:message.id,usageInput:{targetUuids:[target.uuid]}}}},target.uuid),privacy?{messageMode:privacy.messageMode}:{});
    }
   }else damage=await strike[method]({target:target.object,options,checkContext:check.flags?.pf2e?.context,mapIncreases:map,createMessage:true,event:nativeRollEvent(game,'damage')});
   if(!damage)throw Error('原生伤害掷骰未完成。');
  };
  let roll;
  if(typeof runNative==='function'){
   const result=await runNative({actor,message,user},{type:'attack',weaponId:strike.item.id,altUsageType:strike.item.altUsageType,map,targetUuid:target.uuid,options:[marker]});
   if(result?.status==='rolled'){
    const check=result.check??game.messages.get(result.messageId);roll=check?.rolls?.[0];
    if(!roll)throw Error('本次打击的原生检定卡尚未同步，不能重复投骰。');
    await assertLive(check);
    await settle(roll,check.flags?.pf2e?.context?.outcome,check);
   }
  }else roll=await strike.variants[map].roll({target:target.object,options:[marker],event:nativeRollEvent(game),callback:settle});
  if(!roll)throw new UserFacingError('已取消本次打击。');
  if(state.degree<2)return '本次打击未命中，没有附加效果。';
  return action==='shatter'?'粉碎防御已命中；在伤害卡上应用伤害时结算附加效果。':{status:'waiting',result:'摔击命中。',next:'在伤害卡上应用伤害，之后本卡会出现猛烈摔击按钮。'};
 }

 async function linkDamageCard(message){
  if(!activeGM(game)||!message.isDamageRoll||own(message).campaignAttackMessageId)return;
  // The shared native prepareStrike wrapper stamps this on every damage roll made
  // from an attack card, only when checkContext is the actual saved check's context
  // object; dual strikes and spell combinations write it too. Time/order/name
  // similarity is insufficient.
  const prefix=`${MODULE_ID}:bear-attack:`;
  const ids=[...new Set(opts(message).filter(o=>typeof o==='string'&&o.startsWith(prefix)).map(o=>o.slice(prefix.length)))];
  // Only an attack processCheck took for a cutting or Barrow's Edge actor carries
  // campaignCheck. processDamageReceipt links again once that flag is saved.
  if(ids.length!==1||!own(game.messages.get(ids[0])).campaignCheck)return;
  const item=await messageItem(message),actor=item?.actor??message.actor;
  // Native ChatMessage.item can be null for an expired temporary infusion.
  // A speaker and exact check marker do not establish that missing item source.
  if(typeof item?.uuid!=='string'||!item.uuid||!actor||!feature(actor,'barrowsEdge'))return;
  const [target]=await targets(message);if(!target)return;
  const check=game.messages.get(ids[0]);
  if(check?.flags?.pf2e?.context?.type!=='attack-roll'||check.flags.pf2e.context.action!=='strike'||![2,3].includes(degree(check)))return;
  const checkItem=await messageItem(check),[checkTarget]=await targets(check);
  if(checkItem?.uuid!==item.uuid||checkTarget?.uuid!==target.uuid||(checkItem.actor??check.actor)?.uuid!==actor.uuid)return;
  await saveFlag(message,'campaignAttackMessageId',check.id);
 }

 async function processDamageReceipt(message){
  if(!activeGM(game)||message.flags?.pf2e?.context?.type!=='damage-taken')return;
  return serial(`receipt:${message.id}`,async()=>{
   if(own(message).campaignReceipt||message.flags.pf2e.appliedDamage?.isHealing)return;
   const sourceOption=opts(message).find(o=>typeof o==='string'&&o.startsWith(`${MODULE_ID}:source:`));
   if(!sourceOption)return;
   const [sourceId]=sourceOption.slice(`${MODULE_ID}:source:`.length).split(':'),source=game.messages.get(sourceId);
   if(!source?.isDamageRoll)return;
   await linkDamageCard(source);
   const checkId=own(source).campaignAttackMessageId;if(!checkId)return;
   const check=game.messages.get(checkId);if(!check)return;
   const sourceItem=await messageItem(source),actor=sourceItem?.actor??source.actor;
   if(typeof sourceItem?.uuid!=='string'||!sourceItem.uuid||!actor)return;
   const [target]=await targets(source);if(!target)return;
   const author=userFor(message);
   if(!author||!author.isGM&&!target.actor.testUserPermission?.(author,'OWNER'))return;
   const receipt=message.flags.pf2e.appliedDamage;
   if(receipt?.uuid&&receipt.uuid!==target.actor.uuid)return;
   if(message.speaker?.actor&&message.speaker.actor!==target.actor.id)return;
   await saveFlag(message,'campaignReceipt',true);
   const amount=appliedDamageAmount(receipt);
   await serial(`damage:${check.id}`,async()=>{
    const old=own(check).campaignDamage??[];
    if(!old.some(r=>r.receiptId===message.id))await saveFlag(check,'campaignDamage',[...old,{receiptId:message.id,amount,targetUuid:target.actor.uuid,reverted:!!message.flags.pf2e.appliedDamage?.isReverted}]);
   });
   const usageId=own(source).campaignUsageId,usage=usageId?game.messages.get(usageId):null,state=own(usage).campaignStrike;
   if(!state||state.status!=='awaiting-damage'||state.checkId!==check.id||state.actorUuid!==actor.uuid||state.itemUuid!==sourceItem.uuid||state.targetUuid!==target.actor.uuid||state.degree<2)return;
   if(receipt?.isReverted||receipt?.isHealing||state.action==='shatter'&&amount<=0)return;
   if(state.action==='slam')return serial(`slam:${usage.id}`,()=>settleSlam({usage,actor,target,damageCard:source,message,amount,state}));
   await saveFlag(usage,'campaignStrike',{...state,status:'done',receiptId:message.id});
   if(state.action==='shatter'){
    const effect=baseEffect('粉碎防御：措手不及','campaign-shatter',[{key:'GrantItem',uuid:OFF_GUARD,inMemoryOnly:true,predicate:['self:condition:frightened']}]);
    effect.flags[MODULE_ID]={kind:'campaign-shatter',sourceActorUuid:actor.uuid,sourceMessageId:usage.id};
    await upsert(target.actor,`shatter:${actor.uuid}`,effect);
    if(state.offGuardBefore||opts(message).includes(`${MODULE_ID}:offguard-before-damage`)){
     const timing=state.timing,data=baseEffect('粉碎防御：惊惧下限1','campaign-frightened-floor',[{key:'GrantItem',uuid:FRIGHTENED,inMemoryOnly:true}],{value:timing.rounds,unit:'rounds',expiry:'turn-start',sustained:false});
     // The floor lasts until the attacker's next turn starts. Without an origin PF2e
     // treats the target as the origin and its _preCreate takes the target's
     // initiative. The update path skips _preCreate, so start is written here too.
     data.system.context={origin:{actor:actor.uuid,token:null,item:null,rollOptions:[]},target:{actor:target.actor.uuid,token:target.uuid},roll:null};
     data.system.start={value:game.time.worldTime,initiative:timing.initiative};data.flags[MODULE_ID]={kind:'campaign-frightened-floor',timing,sourceActorUuid:actor.uuid,sourceMessageId:usage.id};
     await upsert(target.actor,`shatter-floor:${actor.uuid}`,data);
    }
    await recordResult(usage,'粉碎防御已使目标措手不及，持续至惊惧结束。');
   }
  });
 }

 // Applying the Strike damage only offers Crashing Slam on the Slam card; nothing rolls until someone clicks.
 async function settleSlam({usage,actor,target,damageCard,message,amount,state}){
  if(own(usage).campaignStrike.status!=='awaiting-damage'||!feature(actor,'crashing')||state.targetTokenUuid!==target.uuid)return;
  const settled={...state,receiptId:message.id,damageCardId:damageCard.id};
  // Cards saved before the grip was recorded cannot tell a two-handed Strike apart.
  if(!Object.hasOwn(state,'tripWeaponDie'))return saveSlam(usage,{...settled,status:'done',trip:'manual'},{result:'摔击命中，伤害已应用。',next:'请按本次打击的实际握持与武器骰手动结算猛烈摔击。'});
  settled.tripOptions=['d6',.../^d(?:4|8|10|12)$/.test(state.tripWeaponDie)?[state.tripWeaponDie]:[]];
  // Slam trips only a creature the Strike damaged; the GM may still allow it.
  if(amount===0)return saveSlam(usage,{...settled,status:'zero-damage'},{result:'摔击命中，但实际伤害为 0，按规则不能摔绊。',next:'GM 决定是否放行：放行就点「GM 允许摔绊」，不放行就不用点。'});
  return saveSlam(usage,{...settled,status:'trip-ready'},{result:'摔击命中，伤害已应用。',next:TRIP_NEXT});
 }

 // A trip run lives in this client's slam queue; a GM reload or drop leaves its last state on the card.
 const tripRunning=usage=>queues.has(`slam:${usage.id}`);
 const tripLost=(usage,strike)=>strike?.action==='slam'&&strike.status==='applying-trip'&&activeGM(game)&&!tripRunning(usage)&&own(usage).campaignResult!==TRIP_UNCONFIRMED;
 const markTripUnconfirmed=usage=>serial(`slam:${usage.id}`,async()=>{
  gm();const state=own(usage).campaignStrike;
  if(state?.status!=='applying-trip'||own(usage).campaignResult===TRIP_UNCONFIRMED)return;
  await saveSlam(usage,state,{status:'error',result:TRIP_UNCONFIRMED});
 });

 /** A Slam card button, run on the elected GM. `choice` is 'allow', 'resume' or one of the saved trip dice. */
 async function tripSlam(usage,choice,clicker){
  gm();
  await serial(`slam:${usage.id}`,async()=>{
   gm();const state=own(usage).campaignStrike,marker=`${MODULE_ID}:trip:${usage.id}`;
   if(game.messages.get(usage.id)!==usage||state?.action!=='slam')throw new UserFacingError('这张摔击卡已失效。');
   const actor=await fromUuid(state.actorUuid);gm();
   if(!clicker||game.users.get(clicker.id)!==clicker||!clicker.isGM&&!actor?.testUserPermission?.(clicker,'OWNER'))throw new UserFacingError('只有这个角色的玩家或 GM 能结算这次猛烈摔击。');
   if(choice==='allow'){
    if(!clicker.isGM)throw new UserFacingError('只有 GM 能允许摔绊。');
    if(state.status!=='zero-damage')throw new AlreadyHandledError('这次摔击已经放行或结束。');
    await saveSlam(usage,{...state,status:'trip-ready',allowedBy:clicker.id},{result:'摔击命中，实际伤害为 0，GM 已允许摔绊。',next:TRIP_NEXT});return;
   }
   // Earlier runs on this client finished before this queue entry, so a rolling-trip seen here was lost.
   if(choice==='resume'){
    if(!clicker.isGM)throw new UserFacingError('只有 GM 能重新给出摔绊按钮。');
    if(state.status!=='rolling-trip')throw new AlreadyHandledError('这次猛烈摔击没有中断。');
    // The die may have been posted just before its id was saved.
    const rolled=state.tripDamageId??values(game.messages).find(m=>own(m).campaignUsageId===usage.id&&opts(m).includes(marker))?.id;
    if(rolled){
     await saveSlam(usage,{...state,status:'applying-trip',tripDamageId:rolled},{status:'error',result:TRIP_UNCONFIRMED});
     throw new UserFacingError('摔绊伤害已掷出，没有重新给出按钮；请核对目标是否倒地、摔绊伤害是否已应用。');
    }
    await saveSlam(usage,{...state,status:'trip-ready'});return;
   }
   if(state.status!=='trip-ready')throw new AlreadyHandledError('这张摔击卡现在没有可结算的猛烈摔击。');
   if(!state.tripOptions?.includes(choice))throw new UserFacingError('这个摔绊选项已失效。');
   const user=userFor(usage),check=game.messages.get(state.checkId),damageCard=game.messages.get(state.damageCardId),receipt=game.messages.get(state.receiptId);
   // The trip die is the Slam player's roll, whoever clicked.
   if(!user||user.active===false)throw new UserFacingError('摔绊伤害由发动摔击的玩家掷骰，等这位玩家在线再点。');
   const target=await fromUuid(state.targetTokenUuid),patient=target?.actor,crashing=feature(actor,'crashing');
   const guard=()=>{
    owner(actor,user);
    if(!crashing||!check||!damageCard||!receipt||patient?.uuid!==state.targetUuid||game.messages.get(usage.id)!==usage||game.messages.get(check.id)!==check||game.messages.get(damageCard.id)!==damageCard||game.messages.get(receipt.id)!==receipt||receipt.flags?.pf2e?.appliedDamage?.isReverted||target.actor!==patient||feature(actor,'crashing')!==crashing||own(usage).campaignStrike?.status==='reverted')throw new UserFacingError('原打击、目标或伤害已改变，没有摔绊。');
   };
   guard();
   let progress={...state,status:'rolling-trip',tripRun:randomId()};
   await saveSlam(usage,progress);
   try{
    guard();
    // The trip die is shown like the Slam's own damage roll. PF2e may keep the target's damage-taken card to the GM;
    // that card stays linked only for those who can see it.
    const minimumPrivacy=[check,damageCard].reduce((privacy,card)=>restrictNativePrivacy(privacy,card,user.id),null);
    const {roll,message:damage,assertLive}=await postDamage({actor,item:crashing,target,formula:`1${choice}[bludgeoning]`,options:[marker],usageId:usage.id,minimumPrivacy,validate:guard});
    await assertLive();guard();progress={...progress,status:'applying-trip',trip:choice,tripBy:clicker.id,tripDamageId:damage.id};await saveSlam(usage,progress);guard();
    if(!patient.hasCondition?.('prone'))await patient.increaseCondition('prone');
    guard();await patient.applyDamage({damage:roll,token:target,item:crashing,rollOptions:new Set(['item:trait:attack',marker])});
    const tripReceipt=values(game.messages).find(m=>m.flags?.pf2e?.context?.type==='damage-taken'&&m.speaker?.actor===patient.id&&opts(m).includes(marker));
    await saveSlam(usage,{...progress,status:'done',tripReceiptId:tripReceipt?.id??null},{status:'done',result:'目标已倒地，摔绊伤害见本卡。'});
   }catch(error){
    // Until the trip die is posted nothing has changed, so the buttons come back.
    // An undo another GM recorded, or a run a newer GM started after recovering this one, stays as written.
    const current=own(usage).campaignStrike;
    if(current?.status!=='reverted'&&current?.tripRun===progress.tripRun){
     if(progress.tripDamageId)await saveSlam(usage,progress,{status:'error',result:TRIP_UNCONFIRMED});
     else await saveSlam(usage,state);
    }
    throw error;
   }
  });
 }

 async function revertSlam(usage,receiptId){
  const state=own(usage).campaignStrike;
  if(state?.receiptId!==receiptId||state.status==='reverted')return;
  // Nothing was tripped yet, so the card waits for the damage to be applied again.
  // Flag updates merge into the stored object: the undone receipt is cleared with null, not left out.
  if(['trip-ready','zero-damage'].includes(state.status))return saveSlam(usage,{...state,status:'awaiting-damage',receiptId:null,damageCardId:null,tripOptions:null,allowedBy:null},{result:'打击伤害已撤销。',next:'重新应用伤害后会再出现按钮。'});
  const reverted={...state,status:'reverted'};
  return saveSlam(usage,reverted,{result:'打击伤害已撤销。',next:state.tripDamageId?'GM 手动撤销摔绊伤害和倒地（摔绊伤害的记录见本卡）。':'如果已经结算了摔绊，GM 手动撤销它。'});
 }

 async function beforeDamage(actor,params){
  if(!actor.hasCondition?.('off-guard'))return null;
  return {params:{...params,rollOptions:new Set([...params.rollOptions??[],`${MODULE_ID}:offguard-before-damage`])}};
 }

 async function cleanEffects(actor){
  if(!activeGM(game)||!actor?.items)return;
  return serial(`clean:${actor.uuid}`,async()=>{
  const combat=game.combat,shatter=[];
  const effects=actor.itemTypes?.effect;
  const expired=(effects??values(actor.items)).filter(item=>{
   const data=own(item),timing=data.timing;
   if(data.kind==='campaign-shatter')shatter.push(item);
   if(!timing||!['campaign-cutting','campaign-frightened-floor'].includes(data.kind))return false;
   // PF2e does not delete round effects when their encounter ends.
   if(!combat?.started||combat.id!==timing.combatId)return true;
   const index=combat.turns?.findIndex(c=>c.id===timing.combatantId)??-1;
   return (index<0||combat.round>timing.endRound||(combat.round===timing.endRound&&(timing.expiry==='turn-start'?combat.turn>=index:combat.turn>index)))&&!nativeRemovesExpired(item,game);
  });
  if(effects&&!expired.length&&!shatter.length)return;
  if(expired.length)await safeDeleteEffects(actor,expired.map(i=>i.id));
  if(!actor.hasCondition?.('frightened')){
   const remove=expired.length?(actor.itemTypes?.effect??values(actor.items)).filter(i=>own(i).kind==='campaign-shatter'):shatter;
   if(remove.length)await safeDeleteEffects(actor,remove.map(i=>i.id));
  }
  });
 }

 async function recordOtherAction(message){
  if(!activeGM(game)||message.isRoll||message.rolls?.length||own(message).usageGenerated)return;
  const item=await messageItem(message),actor=item?.actor;
  if(!actor||!feature(actor,'barrowsEdge')||hasSource(item,CAMPAIGN_SOURCES.drink)||!['feat','action','spell'].includes(item.type))return;
  const last=own(actor).campaignLastStrike;
  if(last&&last.activity===last.messageId)await saveFlag(actor,'campaignLastStrike',{...last,activity:message.id});
 }

 async function undoReceipt(message){
  if(!activeGM(game)||!message.flags?.pf2e?.appliedDamage?.isReverted)return;
  let hasRelatedCard=false;
  for(const check of values(game.messages)){
   const flags=own(check);
   if(flags.campaignStrike?.receiptId===message.id||flags.campaignDrink?.receipts?.includes(message.id))hasRelatedCard=true;
   if(!flags.campaignDamage?.some(r=>r.receiptId===message.id&&!r.reverted))continue;
   hasRelatedCard=true;
   await serial(`damage:${check.id}`,()=>saveFlag(check,'campaignDamage',own(check).campaignDamage.map(r=>r.receiptId===message.id?{...r,reverted:true}:r)));
  }
  if(!hasRelatedCard)return;
  for(const usage of values(game.messages)){
   const drink=own(usage).campaignDrink;
   if(drink?.receipts?.includes(message.id)&&!drink.revertedReceipts?.includes(message.id)){
    await saveFlag(usage,'campaignDrink.revertedReceipts',[...drink.revertedReceipts??[],message.id]);
    globalThis.ui?.notifications?.warn?.('渴饮吾敌之血的那次伤害已撤销，已恢复的 HP 请对照解放卡手动调整。');
   }
   const state=own(usage).campaignStrike;if(state?.receiptId!==message.id||state.status==='reverted')continue;
   // Waits for a Crashing Slam click in progress, which stops itself once it sees the undo.
   if(state.action==='slam'){await serial(`slam:${usage.id}`,()=>revertSlam(usage,message.id));continue;}
   const target=await fromUuid(state.targetTokenUuid);
   const effects=values(target?.actor?.items).filter(i=>own(i).sourceMessageId===usage.id&&['campaign-shatter','campaign-frightened-floor'].includes(own(i).kind));
   if(effects.length)await safeDeleteEffects(target.actor,effects.map(i=>i.id));
   await saveFlag(usage,'campaignStrike',{...state,status:'reverted'});
   await recordResult(usage,'打击伤害已撤销，粉碎防御的附加效果已清理。');
  }
 }

 function resolveAction(item){
  if(hasSource(item,CAMPAIGN_SOURCES.walls))return 'campaign:raise-walls';
  if(hasSource(item,CAMPAIGN_SOURCES.drink))return 'campaign:drink-foes';
  if(hasSource(item,CAMPAIGN_SOURCES.shatter))return 'campaign:shatter-defenses';
  if(hasSource(item,CAMPAIGN_SOURCES.slam)&&feature(item.actor,'crashing'))return 'campaign:crashing-slam';
  if(hasSource(item,CAMPAIGN_SOURCES.battleMedicine)&&feature(item.actor,'paragon'))return 'campaign:battle-medicine';
  return null;
 }

 async function executeUsage(ctx){
  owner(ctx.actor,ctx.user);
  if(resolveAction(ctx.item)!==ctx.action)throw Error('技能来源与自动化路由不符。');
  if(ctx.action==='campaign:raise-walls')return walls(ctx).catch(cancelledUsage);
  if(ctx.action==='campaign:drink-foes')return drinkFoes(ctx);
  if(['campaign:shatter-defenses','campaign:crashing-slam'].includes(ctx.action))return compositeStrike(ctx).catch(cancelledUsage);
  if(ctx.action==='campaign:battle-medicine')return battleMedicine(ctx).catch(cancelledUsage);
  throw Error('此能力的自动结算尚未就绪。');
 }
 function register({Hooks,socket,onError:report=onError}={}){
  const on=(name,callback)=>hooks.push([name,Hooks.on(name,callback)]);
  const safe=callback=>(...args)=>{try{Promise.resolve(callback(...args)).catch(report)}catch(e){report(e)}};
  on('createChatMessage',safe(async message=>{await recordOtherAction(message);await processCheck(message);await linkDamageCard(message);await processDamageReceipt(message)}));
  on('updateChatMessage',safe(undoReceipt));
  socket?.register('campaign-slam-trip',async function({messageId,choice}={}){
   const usage=game.messages.get(messageId),clicker=game.users.get(this.socketdata.userId);
   if(!usage||!clicker)throw new UserFacingError('这张摔击卡已失效。');
   await tripSlam(usage,choice,clicker);
  });
  const pressing=new Set();
  const slamButton=(message,label,choice)=>({label,owner:choice!=='allow',onClick:async(event,button)=>{
   event?.preventDefault?.();if(pressing.has(message.id))return;
   pressing.add(message.id);button.disabled=true;
   try{
    if(activeGM(game))await tripSlam(message,choice,game.user);
    else{
     const elected=game.users.activeGM;
     if(!socket||!elected)throw new UserFacingError('主 GM 在线时才能结算猛烈摔击。');
     await socket.executeAsUser('campaign-slam-trip',elected.id,{messageId:message.id,choice});
    }
   }catch(error){report(error)}
   finally{pressing.delete(message.id);button.disabled=false}
  }});
  // PF2e's owner visibility does not reach feat cards, so only owners and GMs get these buttons.
  const slamButtons=(message,strike)=>{
   if(strike?.action!=='slam')return [];
   if(strike.status==='zero-damage')return game.user.isGM?[slamButton(message,'GM 允许摔绊','allow')]:[];
   // Only the elected GM can tell a trip run its client lost from one still in progress.
   if(strike.status==='rolling-trip')return activeGM(game)&&!tripRunning(message)?[slamButton(message,'摔绊中断了：重新给出按钮','resume')]:[];
   const actor=message.actor??game.actors?.get?.(message.speaker?.actor);
   if(strike.status!=='trip-ready'||!game.user.isGM&&!actor?.testUserPermission?.(game.user,'OWNER'))return [];
   return (strike.tripOptions??[]).map(die=>slamButton(message,tripLabel(die),die));
  };
  on('renderChatMessageHTML',(message,html)=>{
   const {campaignDrink:drink,campaignStrike:strike,campaignMedicine:medicine}=own(message);
   if(tripLost(message,strike))markTripUnconfirmed(message).catch(report);
   if(!drink&&!strike?.tripDamageId&&!medicine&&!['trip-ready','zero-damage','rolling-trip'].includes(strike?.status))return;
   const root=html?.[0]??html;
   if(!root?.ownerDocument||message.visible===false||message.isContentVisible===false)return;
   root.querySelector('.tpa-campaign-receipts')?.remove();
   const details=root.ownerDocument.createElement('div');details.className='tpa-campaign-receipts';
   const visible=id=>{const card=game.messages.get(id);return card?.visible===true&&card.isContentVisible===true;};
   const link=(id,label)=>{
    if(!id||!visible(id))return;
    const button=root.ownerDocument.createElement('button');button.type='button';button.textContent=label;
    button.addEventListener('click',safe(()=>showChatMessage(id,{game})));details.append(button);
   };
   if(drink){
    if(game.user.isGM||visible(drink.checkId)&&drink.receipts?.every(visible)&&(!drink.healingId||visible(drink.healingId))){
     const note=root.ownerDocument.createElement('p');note.textContent=drink.actual==null?'实际恢复量待 GM 确认。':`实际恢复 ${drink.actual} HP。`;
     if(drink.revertedReceipts?.length)note.textContent+=' 那次伤害已撤销，本次治疗待 GM 确认。';
     details.append(note);
    }
    link(drink.checkId,'原荒冢神锋打击');link(drink.healingId,'治疗应用记录');
   }
   if(strike){
    link(strike.tripDamageId,'摔绊伤害骰');link(strike.tripReceiptId,'摔绊伤害应用／撤销');
    const buttons=slamButtons(message,strike);if(buttons.length)details.append(cardButtons(root.ownerDocument,buttons));
   }
   if(medicine)link(medicine.checkId,'原战地医疗检定');
   if(details.childNodes.length)(root.querySelector('.message-content')??root).append(details);
  });
  // The chat log draws its latest cards before ready, without the hook above. Redraw only those still
  // waiting on this client: a Slam button, or the elected GM's check of a lost trip roll.
  for(const message of values(game.messages)){
   const strike=own(message).campaignStrike;
   if(message.logged&&(slamButtons(message,strike).length||tripLost(message,strike)))Promise.resolve(refresh(message)).catch(report);
  }
  on('preCreateChatMessage',message=>{
   if(parseCampaignStrike(message))message.updateSource({'flags.xdy-pf2e-workbench.noAutoDamageRoll':true});
   const prefix=`${MODULE_ID}:campaign-damage:`,markers=opts(message).filter(o=>typeof o==='string'&&o.startsWith(prefix));
   if(message.flags?.pf2e?.context?.type!=='damage-roll'||markers.length!==1)return;
   const[usageId,checkId,...extra]=markers[0].slice(prefix.length).split(':'),usage=game.messages.get(usageId),state=own(usage).campaignStrike;
   if(extra.length||state?.checkId!==checkId||state.itemUuid!==message.flags?.pf2e?.origin?.uuid||state.actorUuid!==message.actor?.uuid)return;
   const target=message.flags.pf2e.context.target;
   if(!state.targetTokenUuid||target?.token!==state.targetTokenUuid||target?.actor!==state.targetUuid)return;
   const bound=withDamageMessageTarget({flags:message.flags},state.targetTokenUuid);
   message.updateSource({[`flags.${MODULE_ID}.usageGenerated`]:true,[`flags.${MODULE_ID}.campaignAttackMessageId`]:checkId,[`flags.${MODULE_ID}.campaignUsageId`]:usageId,'flags.pf2e-toolbelt.targetHelper.targets':bound.flags['pf2e-toolbelt'].targetHelper.targets});
  });
  const maintenance=safe(async item=>{if(activeGM(game)&&item?.actor)await cleanEffects(item.actor)});
  on('createItem',maintenance);on('updateItem',maintenance);on('deleteItem',maintenance);
  const cleaned=deltaOrBase(data=>values(data.items).some(item=>['campaign-cutting','campaign-frightened-floor','campaign-shatter'].includes(own(item).kind)));
  const allActors=()=>[...values(game.actors),...unlinkedTokenActors(game,cleaned)];
  // Round effects expire with the turn order or the active encounter; frightened ending reaches shatter through the item hooks.
  on('updateCombat',safe(async(_combat,changes={})=>{if(!activeGM(game)||!['round','turn','active'].some(key=>Object.hasOwn(changes,key)))return;for(const actor of new Map(allActors().map(a=>[a.uuid,a])).values())await cleanEffects(actor)}));
  on('deleteCombat',safe(async()=>{if(!activeGM(game))return;for(const actor of new Map(allActors().map(a=>[a.uuid,a])).values())await cleanEffects(actor)}));
  return ()=>{for(const [name,id]of hooks.splice(0))Hooks.off(name,id)};
 }
 return {resolveAction,executeUsage,register,inspectKeenEye,repairKeenEye:maintain,processCheck,applyParagon,processDamageReceipt,beforeDamage,cleanEffects,linkDamageCard};
}
