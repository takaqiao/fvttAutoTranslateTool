import {MODULE_ID} from './rules.mjs';

export const SCARE_SOURCE='Compendium.pf2e.feats-srd.Item.mZttsiWl1ql5NvrH';
export const SCARE_OUTCOMES=Object.freeze(['criticalFailure','failure','success','criticalSuccess']);
export const SCARE_TRAITS=Object.freeze(['emotion','fear','mental','incapacitation']);
const values=c=>Array.from(c?.values?.()??c??[]);
const degree=n=>Number.isInteger(n)&&n>=0&&n<=3;
export const scareState=doc=>doc?.flags?.[MODULE_ID]?.scare??{};

/** Degrees are already final native degrees, including incapacitation. */
export function scareResult({check,fortitude,effectImmune=false,deathImmune=false}){
 if(!degree(check)||fortitude!==undefined&&!degree(fortitude))throw Error('肝胆俱裂的原生成功度无效。');
 const empty={frightened:0,fleeing:false,death:false,save:false};
 if(effectImmune)return empty;
 if(check<3)return {...empty,frightened:check===2?2:check===1?1:0};
 if(fortitude===undefined)return {...empty,save:true};
 return fortitude===0?{...empty,death:!deathImmune}:{...empty,frightened:2,fleeing:true};
}
export function scareLanguagePenalty({heard,understood}){
 if(typeof heard!=='boolean'||typeof understood!=='boolean')throw Error('缺少实际听觉或语言事实。');
 return heard&&understood?0:-4;
}
export const scareImmunityExpired=(item,now)=>typeof item?.remainingDuration?.expired==='boolean'?item.remainingDuration.expired:scareState(item).expiresAt<=now;
export const scareTemporarilyImmune=(actor,now)=>values(actor?.items).some(i=>scareState(i).kind==='immunity'&&!scareImmunityExpired(i,now));

export function scareEffectData({kind,item,origin,now,usageId,checkId}){
 if(!['fleeing','immunity','death','test'].includes(kind)||!Number.isFinite(now)||!item?.uuid||!origin?.actor?.uuid)throw Error('肝胆俱裂派生效果来源无效。');
 const immunity=kind==='immunity';
 return {name:`肝胆俱裂：${({fleeing:'逃跑',immunity:'暂时免疫',death:'死亡',test:'恐惧'})[kind]}`,type:'effect',img:item.img??'icons/svg/terror.svg',
  system:{slug:`scare-to-death-${kind}`,traits:{value:immunity?[]:[...SCARE_TRAITS,...kind==='death'?['death']:[]]},
   duration:{value:1,unit:immunity?'minutes':'rounds',expiry:'turn-start',sustained:false},start:{value:now,initiative:origin.actor.combatant?.initiative??null},
   context:{origin:{actor:origin.actor.uuid,item:item.uuid,token:origin.uuid}},tokenIcon:{show:!immunity},
   rules:kind==='fleeing'?[{key:'GrantItem',uuid:'Compendium.pf2e.conditionitems.Item.sDPxOjQ9kx2RZE8D',onDeleteActions:{granter:'cascade'}}]:[]},
  flags:{[MODULE_ID]:{scare:{kind,...usageId?{usageId}:{},...checkId?{checkId}:{},...immunity?{expiresAt:now+60}:{}}}}};
}

/** PF2e 8.5's death-effects predicate deliberately has no generic item match.
 * Add its missing base selector only for an actual death effect; let the real
 * native predicate continue to decide all exception clauses. */
export function scareDeathImmune(actor,rollOptions,iwrEnabled){
 const options=new Set(rollOptions);
 if(!options.has('item:trait:death'))throw Error('只有实际死亡分支可以检查死亡免疫。');
 if(!iwrEnabled)return false;
 options.add('unhandled:death-effects');
 return values(actor?.attributes?.immunities).some(i=>{
  if(i.type!=='death-effects')return false;
  if(typeof i.test!=='function')throw Error('缺少死亡免疫的原生例外谓词。');
  return i.test(options);
 });
}

/** StatisticCheck chooses the first active origin for saves and first active
 * target for skills. Reject a different linked token before it can roll. */
export function assertScareTokens(origin,target){
 const nativeToken=t=>t?.document??t;
 if(!origin?.object||!target?.object||origin.parent!==target.parent||origin.parent?.tokens?.get(origin.id)!==origin||target.parent?.tokens?.get(target.id)!==target||
  nativeToken(origin.actor?.getActiveTokens?.(true,true)?.[0])?.uuid!==origin.uuid||nativeToken(target.actor?.getActiveTokens?.(true,true)?.[0])?.uuid!==target.uuid)throw Error('肝胆俱裂的原生来源或目标 Token 不匹配。');
}

/** Positive hearing establishes perception. Walls, hidden subjects and special
 * senses do not establish lack of perception for this particular observer. */
export function scareSensePair(origin,target,{CONFIG=globalThis.CONFIG}={}){
 function detect(observer,subject){
  if(observer.actor?.isDead||observer.actor?.hasCondition?.('unconscious'))return {senses:false,hears:false};
  if(observer.actor?.hasCondition?.('deafened'))return {senses:null,hears:false};
  const object=observer.object,scene=observer.parent;
  if(!object||!subject.object||subject.parent!==scene||subject.hidden||subject.actor?.hasCondition?.('undetected','unnoticed'))return {senses:null,hears:null};
  const distance=object.distanceTo?.(subject.object),range=scene.flags?.pf2e?.hearingRange??Infinity;
  if(!Number.isFinite(distance)||typeof subject.actor?.emitsSound!=='boolean')return {senses:null,hears:null};
  if(distance>range||!subject.actor.emitsSound)return {senses:null,hears:false};
  const sound=CONFIG?.Canvas?.polygonBackends?.sound,level=scene.levels?.get(observer.level?.id??observer.level);
  if(!sound?.testCollision||!level)return {senses:null,hears:null};
  let blocked;
  try{blocked=sound.testCollision({...object.center,elevation:observer.elevation??0},{...subject.object.center,elevation:subject.elevation??0},{type:'sound',mode:'any',level});}
  catch{return {senses:null,hears:null};}
  if(typeof blocked!=='boolean')return {senses:null,hears:null};
  return {senses:blocked?null:true,hears:!blocked};
 }
 const forward=detect(origin,target),reverse=detect(target,origin);
 return {originSensesTarget:forward.senses,targetSensesOrigin:reverse.senses,targetHearsOrigin:reverse.hears};
}
