import {MODULE_ID,hasSource,levelDC} from './rules.mjs';
import {SerialActions,requireOwner,nativeRemovesExpired,safeDeleteEffects} from './runtime.mjs';
import {isActiveGM,resolveMessageTargets,upsertOwnedEffect} from './native-context.mjs';
import {withEatStrikeFrame,isEatFortuneProbe} from './eat-fortune.mjs';
import {DEVISE_EFFECT} from './athletic-strategist.mjs';
import {createRecallCardReader,isRecallCard} from './recall-cards.mjs';
import {getNativeOwnerTransientActor} from './native-owner-operations.mjs';
import {createDirtyMaintenance,isUnrelatedMaintenanceUpdate,COSMETIC_UPDATE_FIELDS} from './maintenance-events.mjs';
import {UserFacingError,failedReply,replyError} from './errors.mjs';
import {unlinkedTokenActors,deltaOrBase} from './actor-state-index.mjs';

export const KNOWLEDGE_SOURCES=Object.freeze({
 known:'Compendium.pf2e.feats-srd.Item.iWvpq3uDZcXvBJj8',stance:'Compendium.pf2e.feats-srd.Item.fJwsZM6WXwP8EStV',
 hunt:'Compendium.pf2e.actionspf2e.Item.JYi4MnsdFu618hPm',devise:'Compendium.pf2e.actionspf2e.Item.m0f2B7G9eaaTmhFL',
 knownEffect:'Compendium.pf2e.feat-effects.Item.DvyyA11a63FBwV7x',stanceEffect:'Compendium.pf2e.feat-effects.Item.z6oLNlBs724PCcR6',deviseEffect:DEVISE_EFFECT,
});
const values=x=>Array.from(x?.values?.()??x?.contents??x??[]),own=x=>x?.flags?.[MODULE_ID]?.knowledge??{};
const has=(a,k)=>values(a?.items).some(i=>hasSource(i,KNOWLEDGE_SOURCES[k])),feature=(a,k)=>values(a.items).find(i=>hasSource(i,KNOWLEDGE_SOURCES[k]));
const option=`${MODULE_ID}:knowledge`,clone=structuredClone,tokenDoc=t=>t?.document??t;
const degree=m=>m?.rolls?.[0]?.options?.degreeOfSuccess??({criticalFailure:0,failure:1,success:2,criticalSuccess:3}[m?.flags?.pf2e?.context?.outcome]);
const options=m=>values(m?.flags?.pf2e?.context?.options);
const random=()=>globalThis.foundry?.utils?.randomID?.()??globalThis.crypto.randomUUID().replaceAll('-','').slice(0,16);

/** Preserve all unrelated/custom rules. Negate the exact already-required predicate. */
export function buildKnowledgePatreonRepairs(original){
 const rules=clone(original),changes=[];
 for(const[id,group]of Object.entries(rules??{}))for(const list of ['baseRules','handlerRules'])for(const[index,rule]of(group[list]??[]).entries()){
  if(!Array.isArray(rule.predicate))continue;let gate;
  if(group.source?.length===0&&rule.triggerType==='self-effect'&&rule.value==='applySelfEffect'){
   const exclusion={not:{and:[`origin:item:sourceId:${KNOWLEDGE_SOURCES.devise}`,'feat:known-weaknesses']}};
   if(!rule.predicate.some(p=>JSON.stringify(p)===JSON.stringify(exclusion))){const before=clone(rule.predicate);rule.predicate.push(exclusion);changes.push({path:`${id}.${list}.${index}.predicate`,before,after:clone(rule.predicate),reason:'精确Devise统一结算后不再自动建立第二份自效与d20'});}
   continue;
  }
  if(group.source?.includes(KNOWLEDGE_SOURCES.known)&&rule.triggerType==='skill-check'&&rule.value===KNOWLEDGE_SOURCES.knownEffect&&rule.predicate.includes('feat:known-weaknesses'))gate='feat:known-weaknesses';
  if(group.source?.includes(KNOWLEDGE_SOURCES.known)&&rule.triggerType==='postInfo'&&rule.value==='knownWeaknesses'&&rule.predicate.includes('origin:item:known-weaknesses'))gate='origin:item:known-weaknesses';
  if(!gate||rule.predicate.some(p=>p?.not===gate))continue;const before=clone(rule.predicate);rule.predicate.push({not:gate});
  changes.push({path:`${id}.${list}.${index}.predicate`,before,after:clone(rule.predicate),reason:'以精确检定来源、目标及受益者替代重复知识联动'});
 }
 return {rules,changes};
}

/** Patreon rules 212 also run huntPrey on postInfo cards. Ranged Combat intercepts
 * every Hunt Prey card and, at chat level 2, re-posts
 * it with toMessage after creating its own Hunted Prey effect; that card is postInfo. */
export function buildHuntPreyPatreonRepairs(original,{game}={}){
 const rules=clone(original),changes=[],gate='origin:item:hunt-prey';
 if(game?.modules?.get('pf2e-ranged-combat')?.active!==true||game.settings.get('pf2e-ranged-combat','postActionToChat')!==2)return {rules,changes};
 for(const[id,group]of Object.entries(rules??{}))for(const[index,rule]of(group.handlerRules??[]).entries()){
  if(group.source?.length!==0||rule.triggerType!=='postInfo'||rule.value!=='huntPrey'||!Array.isArray(rule.predicate)||!rule.predicate.includes(gate)||rule.predicate.some(p=>p?.not===gate))continue;
  const before=clone(rule.predicate);rule.predicate.push({not:gate});
  changes.push({path:`${id}.handlerRules.${index}.predicate`,before,after:clone(rule.predicate),reason:'Ranged Combat 已为重发的完整猎杀目标卡建立猎物效果，Patreon 不再按这张卡另建一套。'});
 }
 return {rules,changes};
}

export function buildStrategistAttackEffect({targetUuid,claim,sourceActor}){
 if(!/^Scene\.[^.]+\.Token\.[^.]+$/.test(targetUuid)||!claim)throw Error('军师架势需要明确Token及攻击回执。');
 return {type:'effect',name:'军师架势：下一次攻击',img:'icons/sundries/gaming/chess-knight-white-glass.webp',system:{description:{value:''},level:{value:1},traits:{value:[]},duration:{unit:'unlimited',value:-1,expiry:null,sustained:false},tokenIcon:{show:false},rules:[
  {key:'TokenMark',slug:`strategist-${claim.toLowerCase()}`,uuid:targetUuid},
  // PF2e evaluates effects on the target clone with that token's marks as self:mark.
  {key:'EphemeralEffect',selectors:['strike-attack-roll','spell-attack-roll'],uuid:'Compendium.pf2e.conditionitems.Item.AJh5ex99aV6VTggg',predicate:[`self:mark:strategist-${claim.toLowerCase()}`,`${option}:claim:${claim}`]},
 ]},flags:{[MODULE_ID]:{knowledge:{kind:'strategist-claim',claim,sourceActor,targetUuid}}}};
}

/** Confirm through PF2e's native window, then retain Devise's unmodified d20. */
export async function rollKnowledgeD20({game,actor,token,item,globals=globalThis}){
 const Check=game.pf2e?.Check,CheckModifier=game.pf2e?.CheckModifier;
 if(!Check?.roll||!CheckModifier||!globals.Roll?.fromTerms)throw Error('原生掷骰API不可用。');
 const rolled=await Check.roll(new CheckModifier('devise-a-stratagem',{modifiers:[]}),{actor,token,item,type:'check',title:item?.name??'出谋划策',domains:['check'],options:new Set(['action:devise-a-stratagem']),skipDialog:false,createMessage:false,rollTwice:false,substitutions:[]},null);
 if(!rolled)return null;
 const roll=globals.Roll.fromTerms(rolled.dice);
 if(!Number.isInteger(roll.total)||roll.total<1||roll.total>20)throw Error('出谋划策未保留可验证的原生d20点数；不会再次投骰。');
 return roll;
}

export function createKnowledgeAutomation({game,fromUuid=globalThis.fromUuid,choose,runNative,strikeMiddleware=null,spellAttackMiddleware=null,globals=globalThis,onError=console.error}={}){
 const queue=new SerialActions();let socket,registered=false;
 const attackFrameKey=Symbol('knowledgeNativeAttack'),attackFrames=new WeakMap();
 const strikeUsage=strike=>{const item=strike?.item;return [item?.id,item?.uuid,item?._source?.name??item?.name,item?.altUsageType??null,item?.isMelee,item?.isThrown];};
 const readRecall=createRecallCardReader({game});
 const gm=()=>{if(!isActiveGM(game))throw Error('知识联动必须由当前主GM结算。')};
 // Only Actors holding strategist states or timed effects take part in a world pass.
 const knowledgeSource=deltaOrBase(data=>!!(own(data).strategistStates||own(data).strategist)||values(data.items).some(item=>own(item).timing));
 const actors=()=>[...new Map([...values(game.actors),...unlinkedTokenActors(game,knowledgeSource)].map(a=>[a.uuid,a])).values()];
 const save=(doc,key,data)=>doc.update({[`flags.${MODULE_ID}.knowledge.${key}`]:data});
 const now=()=>game.time.worldTime??0,turn=()=>game.combat?.started?`${game.combat.id}:${game.combat.round}:${game.combat.turn}`:null;
 const states=actor=>own(actor).strategistStates??(own(actor).strategist?[own(actor).strategist]:[]);
 const saveStates=(actor,list)=>{gm();return actor.update({[`flags.${MODULE_ID}.knowledge.strategistStates`]:list,[`flags.${MODULE_ID}.knowledge.strategist`]:list.at(-1)??null});};
 const saveState=(actor,state)=>saveStates(actor,states(actor).map(s=>s.id===state.id?state:s));
 const pick=async(actor,user,title,prompt,choices)=>{const selected=choices.length===1?choices[0].value:await choose({actor,user,title,prompt,choices});if(selected!=null&&!choices.some(c=>c.value===selected))throw Error('无效的规则选择。');return selected};
 const userFor=m=>m.author??game.users.get(m.user?.id??m.user);
 const sourceToken=(actor,message)=>{
  const ts=values(actor.getActiveTokens?.(true,true)).map(tokenDoc),id=message?.speaker?.token,scene=message?.speaker?.scene;
  return ts.find(t=>t.id===id&&t.parent?.id===scene)??(ts.length===1?ts[0]:null);
 };
 const load=async uuid=>{const item=await fromUuid(uuid);if(!item?.toObject)throw Error('知识联动的原生效果不可用。');const data=item.toObject();delete data._id;return data};
 const resolveAction=item=>hasSource(item,KNOWLEDGE_SOURCES.stance)?'knowledge:stance':hasSource(item,KNOWLEDGE_SOURCES.devise)&&has(item.actor,'known')?'knowledge:devise':null;
 function timing(actor){const c=game.combat,index=c?.turns?.findIndex(t=>t.actor?.uuid===actor.uuid)??-1;if(!c?.started||index<0)return null;return {combatId:c.id,combatantId:c.turns[index].id,round:c.round+(index<=c.turn?1:0),initiative:c.turns[index].initiative,rounds:index<=c.turn?1:0};}
 function expired(t){if(!t)return false;const c=game.combat,i=c?.turns?.findIndex(x=>x.id===t.combatantId)??-1;return !c?.started||c.id!==t.combatId||i<0||c.round>t.round||c.round===t.round&&c.turn>=i;}
 // PF2e does not delete round effects when their encounter ends.
 function encounterEnded(t){const c=game.combat;return !c?.started||c.id!==t.combatId;}
 function origin(data,actor,item,target,t=null){
  data.system.context={origin:{actor:actor.uuid,item:item?.uuid??null,token:sourceToken(actor)?.uuid??null,rollOptions:item?.getOriginData?.().rollOptions??[]},target:{actor:target.actor.uuid,token:target.uuid},roll:null};
  data.system.start={value:now(),initiative:t?.initiative??null};if(t)data.system.duration={value:t.rounds,unit:'rounds',expiry:'turn-start',sustained:false};return data;
 }
 // Known Weaknesses informs each ally: every friendly PC present on the scene.
 function informedAllies(actor,message){
  const tokens=values(sourceToken(actor,message)?.parent?.tokens).filter(t=>t.actor?.type==='character'&&t.actor.uuid!==actor.uuid&&!t.hidden&&t.actor.isAllyOf?.(actor));
  return [...new Map(tokens.map(t=>[t.actor.uuid,t.actor])).values()];
 }
 async function deliverKnown(actor,recipient,target,message){
  const key=`known:${recipient.uuid}`,claims=own(message).grants??[];
  if(claims.includes(key))return;
  const t=own(message).benefitPlan?.timing??timing(actor);
  if(!t||expired(t))return;
  const data=origin(await load(KNOWLEDGE_SOURCES.knownEffect),actor,feature(actor,'known'),target,t);
  for(const rule of data.system.rules){
   if(rule.key==='TokenMark'){rule.uuid=target.uuid;rule.slug='known-weaknesses';}
   if(rule.key==='FlatModifier'){rule.predicate=['target:mark:known-weaknesses'];rule.selector='attack-roll';}
  }
  data.flags??={};data.flags[MODULE_ID]={...data.flags[MODULE_ID],knowledge:{kind:'known',sourceActor:actor.uuid,targetUuid:target.uuid,sourceMessageId:message.id,timing:t}};
  gm();await save(message,'grants',[...claims,key]);
  await upsertOwnedEffect(recipient,`knowledge:known:${actor.uuid}:${target.uuid}`,data);
  await save(message,'delivered',[...(own(message).delivered??[]),key]);
 }
 async function completeGrants(message){
  const plan=own(message).benefitPlan,actor=message.actor;
  if(!plan||plan.done)return;
  gm();
  const target=await fromUuid(plan.targetUuid);
  if(target?.actor?.uuid!==plan.targetActorUuid)throw new UserFacingError('保存的知识收益目标已改变。');
  for(const grant of plan.grants){
   if(expired(plan.timing))continue;
   const recipient=grant.actor===actor.uuid?actor:await fromUuid(grant.actor);
   if(!recipient?.items)throw new UserFacingError('保存的知识收益受益人已不存在。');
   await deliverKnown(actor,recipient,target,message);
  }
  gm();const uncertain=(own(message).grants??[]).filter(key=>!(own(message).delivered??[]).includes(key));
  await save(message,'benefitPlan',{...plan,done:true,uncertain});
 }
 // Known Weaknesses rides on the Devise action itself: the first Recall
 // Knowledge card this turn against that Devise's target belongs to it.
 function boundDevise(actor,target,message){
  const current=turn();if(!current)return null;
  return values(game.messages).findLast(card=>{
   const state=own(card).devise,claimed=own(card).knownRecall;
   return card.id!==message.id&&state?.paid&&state.actorUuid===actor.uuid&&state.targetUuid===target.uuid&&state.turn===current&&!expired(state.timing)&&(!claimed||claimed===message.id);
  })??null;
 }
 async function recallTargets(message){
  const native=await resolveMessageTargets(message,{fromUuid});if(native.length)return native;
  const uuids=own(message).targetUuids??[];
  if(uuids.length!==1||!/^Scene\.[^.]+\.Token\.[^.]+$/.test(uuids[0]))return [];
  const token=await fromUuid(uuids[0]);return token?.documentName==='Token'&&token.actor?[token]:[];
 }
 async function processRecall(message){
  if(!isActiveGM(game))return;
  const dos=readRecall(message)?.degree;if(!Number.isInteger(dos))return;
  return queue.run('recall',async()=>{
   if(own(message).processed)return;
   const actor=message.actor,author=userFor(message);if(!actor||!author||!actor.testUserPermission?.(author,'OWNER')||!['known','stance'].some(k=>has(actor,k)))return;
   const targets=await recallTargets(message);if(targets.length!==1||targets[0].actor.uuid===actor.uuid)return;const target=targets[0];
   const devise=has(actor,'known')?boundDevise(actor,target,message):null;
   const patch={[`flags.${MODULE_ID}.knowledge.processed`]:true};
   if(devise){
    gm();await save(devise,'knownRecall',message.id);
    if(dos===3){
     const grants=informedAllies(actor,message).map(ally=>({actor:ally.uuid,kind:'known'}));
     if(own(devise).devise.branch==='attack')grants.push({actor:actor.uuid,kind:'known'});
     patch[`flags.${MODULE_ID}.knowledge.knownAttack`]=turn();
     if(grants.length)patch[`flags.${MODULE_ID}.knowledge.benefitPlan`]={targetUuid:target.uuid,targetActorUuid:target.actor.uuid,turn:turn(),timing:timing(actor),grants};
    }
   }
   await message.update(patch);
   await completeGrants(message);
   if(dos>=2&&has(actor,'stance')&&turn()&&stance(actor)&&target.actor.isEnemyOf?.(actor)!==false){
    await queue.run('strategist-claims',async()=>{
     if(own(actor).strategistTurn===turn())return;
     const token=sourceToken(actor,message);if(!token)return;
     const pending=states(actor).filter(s=>['pending','claimed'].includes(s.status)&&s.combatId===game.combat.id);
     await save(actor,'strategistTurn',turn());
     if(!pending.some(s=>s.targetUuid===target.uuid))pending.push({id:message.id,status:'pending',targetUuid:target.uuid,sourceTokenUuid:token.uuid,combatId:game.combat.id});
     await saveStates(actor,pending);
    });
   }
   // No public footer or changes to content, blind, whisper, DC or actual knowledge.
  });
 }
 function stance(actor){return values(actor.items).find(i=>hasSource(i,KNOWLEDGE_SOURCES.stanceEffect)&&!i.isExpired);}
 async function claimAttack(payload,user){
  gm();const actor=await fromUuid(payload?.actorUuid);requireOwner(actor,user);
  return queue.run('strategist-claims',async()=>{
   const attacker=await fromUuid(payload.sourceTokenUuid),target=await fromUuid(payload.targetUuid),claims=[],id=random();
   if(attacker?.documentName!=='Token'||target?.documentName!=='Token'||attacker.actor?.uuid!==actor.uuid||attacker.parent?.id!==target.parent?.id)return {id,actorUuid:actor.uuid,claims};
   const eligible=[];
   for(const source of actors())for(const state of states(source)){
    if(!['pending','claimed'].includes(state?.status)||state.targetUuid!==target.uuid||state.combatId!==game.combat?.id||!game.combat?.started||!stance(source)||!has(source,'stance'))continue;
    const token=await fromUuid(state.sourceTokenUuid),slug=stance(source).system?.rules?.find(r=>r.key==='Aura')?.slug,aura=slug?token?.auras?.get?.(slug):null;
    // Native coverage includes walls, active aura squares, elevation and hidden tokens.
    if(token?.parent?.id!==attacker.parent?.id||(source.uuid!==actor.uuid&&(!actor.isAllyOf?.(source)||!aura?.containsToken?.(attacker))))continue;
    if(state.status==='claimed')return {id,actorUuid:actor.uuid,claims:[],busy:true};
    eligible.push([source,state]);
   }
   for(const[source,state]of eligible){
    await saveState(source,{...state,status:'claimed',claim:id,actorUuid:actor.uuid,userId:user.id,attackerTokenUuid:attacker.uuid});
    claims.push({sourceActor:source.uuid,stateId:state.id});
   }
   try{if(claims.length)await upsertOwnedEffect(actor,`strategist:${id}`,buildStrategistAttackEffect({targetUuid:target.uuid,claim:id,sourceActor:claims.map(c=>c.sourceActor).join(',')}));}
   catch(error){for(const c of claims){const source=await fromUuid(c.sourceActor),state=states(source).find(s=>s.id===c.stateId);if(state?.claim===id)await saveState(source,{...state,status:'pending',claim:null,actorUuid:null,userId:null});}throw error;}
   return {id,actorUuid:actor.uuid,claims};
  });
 }
 async function completeAttack(receipt,{rolled},user){
  gm();const actor=await fromUuid(receipt?.actorUuid);requireOwner(actor,user);
  return queue.run('strategist-claims',async()=>{
   for(const claim of receipt.claims??[]){const source=await fromUuid(claim.sourceActor),state=states(source).find(s=>s.id===claim.stateId);if(state?.claim!==receipt.id||state.actorUuid!==actor.uuid||state.userId!==user.id||state.id!==claim.stateId||state.status!=='claimed')continue;
    await saveState(source,{...state,status:rolled?'consumed':'pending',settledClaim:rolled?{id:receipt.id,actorUuid:actor.uuid}:null,cleanupDone:false,claim:null,actorUuid:null,userId:null});
   }
   gm();const ids=values(actor.items).filter(i=>own(i).kind==='strategist-claim'&&own(i).claim===receipt.id).map(i=>i.id);if(ids.length)await actor.deleteEmbeddedDocuments('Item',ids);
   for(const claim of receipt.claims??[]){const source=await fromUuid(claim.sourceActor),state=states(source).find(s=>s.id===claim.stateId);if(state?.status==='consumed'&&state.settledClaim?.id===receipt.id)await saveState(source,{...state,cleanupDone:true});}
  });
 }
 function claimProof(message){
  if(game.messages.get(message?.id)!==message||!message.isCheckRoll||message.flags?.pf2e?.context?.type!=='attack-roll'||![0,1,2,3].includes(degree(message))||!Number.isFinite(message.rolls?.[0]?.total))return null;
  const prefix=`${option}:claim:`,ids=options(message).filter(o=>typeof o==='string'&&o.startsWith(prefix)).map(o=>o.slice(prefix.length));
  const actor=message.actor,user=userFor(message),target=message.flags.pf2e.context.target?.token;
  if(ids.length!==1||!actor||!user||!actor.testUserPermission?.(user,'OWNER')||typeof target!=='string')return null;
  return {claim:ids[0],actor,user,target};
 }
 async function settleClaimProof(message,proof,isCurrent=()=>true){
  if(!isCurrent(proof.actor))return;gm();const matched=[];
  for(const source of actors())for(const state of states(source)){
   if(!isCurrent(source)||!isCurrent(proof.actor))return;
   if(state.status==='consumed'&&state.settledClaim?.id===proof.claim&&state.settledClaim.actorUuid===proof.actor.uuid&&state.attackMessageId===message.id){if(!state.cleanupDone)matched.push([source,state.id]);continue;}
   if(state.status!=='claimed'||state.claim!==proof.claim||state.actorUuid!==proof.actor.uuid||state.targetUuid!==proof.target)continue;
   // Native composite activities may be rolled by the GM on behalf of the
   // original owner. Either author must still own the exact attacking actor.
   if(state.userId!==proof.user.id&&!proof.user.isGM&&!game.users.get(state.userId)?.isGM)continue;
   if(state.attackerTokenUuid&&message.speaker?.token&&state.attackerTokenUuid!==`Scene.${message.speaker.scene}.Token.${message.speaker.token}`)continue;
   await saveState(source,{...state,status:'consumed',attackMessageId:message.id,settledClaim:{id:proof.claim,actorUuid:proof.actor.uuid},cleanupDone:false,claim:null,actorUuid:null,userId:null});matched.push([source,state.id]);
  }
  if(matched.length){
   if(!isCurrent(proof.actor)||matched.some(([source])=>!isCurrent(source)))return;
   gm();const ids=values(proof.actor.items).filter(i=>own(i).kind==='strategist-claim'&&own(i).claim===proof.claim).map(i=>i.id);if(ids.length)await proof.actor.deleteEmbeddedDocuments('Item',ids);
   for(const [source,id]of matched){if(!isCurrent(source)||!isCurrent(proof.actor))return;const state=states(source).find(s=>s.id===id);if(state?.settledClaim?.id===proof.claim)await saveState(source,{...state,cleanupDone:true});}
  }
 }
 async function processClaimCheck(message){
  if(!isActiveGM(game))return;const proof=claimProof(message);if(!proof)return;
  return queue.run('strategist-claims',()=>settleClaimProof(message,proof));
 }
 const rpc=async(method,payload)=>{if(isActiveGM(game))return method==='claim'?claimAttack(payload,game.user):completeAttack(payload.receipt,payload.result,game.user);if(!socket||!game.users.activeGM)throw new UserFacingError('需要在线GM处理军师架势的共享攻击机会。');const r=await socket.executeAsUser(`knowledge-${method}`,game.users.activeGM.id,payload);if(!r.ok)throw replyError(r);return r.value;};
 async function withAttack(actor,params,roll,beforeNative,spellAttack=false,usage=null){
  const invoke=next=>{beforeNative?.(next);return roll(next);};
  if(isEatFortuneProbe(params))return invoke(params);
  // Preparing an actor rebuilds its outer Strike handlers. Let their native
  // rebind carry this claim once; the original invocation still settles it.
  if(Object.hasOwn(params,attackFrameKey)){
   const frame=attackFrames.get(params[attackFrameKey]);
   try{
    if(!frame||frame.used||frame.actor!==actor||!usage)throw Error('军师架势原生攻击的承接身份已失效。');
    frame.assert(params,usage);frame.used=true;
    try{await frame.confirm(params);frame.assert(params,usage);}catch(error){frame.rejected=true;throw error;}
    return invoke(params);
   }catch(error){if(frame&&!frame.used)frame.rejected=true;throw error;}
  }
  // Spell.rollAttack forwards a TokenDocument; StatisticCheck.roll falls back
  // to the first active token. Strike uses a different native origin selection.
  const spellSource=next=>next.token??values(actor.getActiveTokens?.(true,true))[0]??null;
  const target=tokenDoc(params.target?.getActiveTokens?.(true,true)?.[0]??params.target)??tokenDoc(values(game.user.targets)[0]),token=spellAttack?spellSource(params):sourceToken(actor);if(!target?.uuid||!token)return invoke(params);
  // Do not add an RPC to actors/scenes with no armed marshal.
  if(!actors().some(a=>states(a).some(s=>['pending','claimed'].includes(s.status)&&s.targetUuid===target.uuid)))return invoke(params);
  const transient=!spellAttack&&getNativeOwnerTransientActor(game,actor),sourceActor=transient?.actor??actor;
  const sourceUuid=token.uuid,sourceScene=token.parent,user=game.user;
  const assertSource=(next=params)=>{
   transient?.assertLive();
   if(game.user!==user||game.users.get(user?.id)!==user||!sourceActor.testUserPermission?.(user,'OWNER')||!actor.testUserPermission?.(user,'OWNER')||token.documentName!=='Token'||token.actor!==sourceActor||token.uuid!==sourceUuid||token.parent!==sourceScene||values(game.scenes).find(scene=>scene.id===sourceScene?.id)!==sourceScene||values(sourceScene?.tokens).find(current=>current.id===token.id)!==token||spellAttack&&(spellSource(params)!==token||spellSource(next)!==token)||transient&&(transient.user!==user||transient.target!==target||actor===sourceActor||actor.uuid!==sourceActor.uuid||actor._source===sourceActor._source))throw Error(`军师架势${spellAttack?'法术':''}攻击的原始来源 Token 或角色身份已经变化。`);
  };
  const confirmSource=async(next=params)=>{
   assertSource(next);const [liveActor,liveToken]=await Promise.all([fromUuid(sourceActor.uuid),fromUuid(sourceUuid)]);assertSource(next);
   if(liveActor!==sourceActor||liveToken!==token)throw Error(`军师架势${spellAttack?'法术':''}攻击的来源 Token 文档已经替换。`);
  };
  await confirmSource();
  const input={actorUuid:sourceActor.uuid,targetUuid:target.uuid,sourceTokenUuid:token.uuid},start=Date.now();let receipt;
  do{receipt=await rpc('claim',input);if(receipt.busy){assertSource();if(Date.now()-start>60000)throw new UserFacingError('另一次攻击尚未结束，本次攻击未投骰。');await new Promise(r=>setTimeout(r,100));assertSource();}}while(receipt.busy);
  if(!receipt.claims.length){await confirmSource();return invoke(params);}
  let rolled=false,enteredNative=false,returned=false,guardRejected=false,cloneEffectId,frameId,frame;try{
   if(receipt.actorUuid!==sourceActor.uuid)throw Error('军师架势攻击回执的角色不匹配。');
   const claimEffect=()=>values(sourceActor.items).find(i=>i.type==='effect'&&own(i).kind==='strategist-claim'&&own(i).claim===receipt.id&&own(i).targetUuid===target.uuid&&own(i).sourceActor===receipt.claims.map(c=>c.sourceActor).join(',')&&i.flags?.[MODULE_ID]?.nativeEffectKey===`strategist:${receipt.id}`);
   const started=Date.now();let effect;while(!(effect=claimEffect())){assertSource();if(Date.now()-started>5000)throw Error('军师架势效果尚未同步；本次攻击未投骰。');await new Promise(r=>setTimeout(r,20));}
   if(transient){
    assertSource();if(actor._source.items.some(i=>i._id===effect.id))throw Error('军师架势临时效果的文档身份冲突。');cloneEffectId=effect.id;
    const selectors=['strike-attack-roll','spell-attack-roll'],ephemeralCounts=selectors.map(selector=>actor.synthetics?.ephemeralEffects?.[selector]?.target?.length??0);
    // PF2e's existing Strike closure resolves a fresh contextual clone from
    // this source. updateSource prepares its rules without touching the live actor.
    actor.updateSource({items:[...clone(actor._source.items),effect.toObject()]});
    const rules=values(actor.rules).filter(r=>r.item?.id===effect.id&&!r.ignored),mark=`strategist-${receipt.id.toLowerCase()}`;
    if(!actor.synthetics?.tokenMarks?.get(target.uuid)?.includes(mark)||!rules.some(r=>r.key==='TokenMark'&&r.uuid===target.uuid&&r.slug===mark)||!rules.some(r=>r.key==='EphemeralEffect'&&selectors.every(selector=>r.selectors?.includes(selector)))||selectors.some((selector,index)=>actor.synthetics?.ephemeralEffects?.[selector]?.target?.length!==ephemeralCounts[index]+1))throw Error('军师架势临时攻击规则未准备完成；本次攻击未投骰。');
   }
   const next={...params,options:new Set([...params.options??[],`${option}:claim:${receipt.id}`]),extraRollOptions:[...params.extraRollOptions??[],`${option}:claim:${receipt.id}`],callback:(...args)=>{rolled=!!args[0];return params.callback?.(...args)}};
   if(usage){
    const identity=strikeUsage(usage.strike),targetActor=target.actor,marker=`${option}:claim:${receipt.id}`;
    frameId=Object.freeze({});frame={actor,used:false,rejected:false,assert(next,current){
     assertSource(next);
     const currentTarget=tokenDoc(next.target?.getActiveTokens?.(true,true)?.[0]??next.target)??tokenDoc(values(game.user.targets)[0]);
     if(attackFrames.get(frameId)!==frame||next[attackFrameKey]!==frameId||user.active===false||getNativeOwnerTransientActor(game,actor)!==(transient||null)||currentTarget!==target||target.actor!==targetActor||target.parent!==sourceScene||values(sourceScene?.tokens).find(current=>current.id===target.id)!==target||sourceToken(actor)!==token||current.index!==usage.index||current.strike.variants?.[current.index]!==current.variant||!values(actor.system?.actions).flatMap(strike=>[strike,...strike.altUsages??[]]).includes(current.strike)||current.strike.item?.actor!==actor||strikeUsage(current.strike).some((value,index)=>value!==identity[index])||next.callback!==frame.callback||!values(next.options).includes(marker)||!values(next.extraRollOptions).includes(marker)||!claimEffect()||transient&&!values(actor.items).some(item=>item.id===cloneEffectId&&own(item).claim===receipt.id))throw Error('军师架势原生攻击的来源、目标或多重攻击档位已经变化。');
    },async confirm(next){await confirmSource(next);if(await fromUuid(target.uuid)!==target)throw Error('军师架势原生攻击的目标 Token 文档已经替换。');},callback:next.callback};
    attackFrames.set(frameId,frame);next[attackFrameKey]=frameId;
   }
   // The owner guard runs after claim/effect synchronization, before either
   // automation records native entry. A veto therefore returns the unrolled claim.
   try{await confirmSource(next);beforeNative?.(next);assertSource(next);}catch(error){guardRejected=true;throw error;}
   let native=roll;
   if(usage&&actor.system?.actions){
    const identity=strikeUsage(usage.strike);
    const prepared=values(actor.system.actions).flatMap(strike=>[strike,...strike.altUsages??[]])
     .find(strike=>strikeUsage(strike).every((value,index)=>value===identity[index]));
    if(prepared!==usage.strike){
     const variant=prepared?.variants?.[usage.index];
     if(typeof variant?.roll!=='function'){frame.rejected=true;throw new UserFacingError('军师架势原打击的武器或档位已改变。');}
     native=params=>variant.roll(params);
    }
   }
   enteredNative=true;const result=await native(next);returned=true;rolled||=!!result;return result;
  }finally{
   if(frameId)attackFrames.delete(frameId);
   try{if(cloneEffectId&&actor._source.items.some(i=>i._id===cloneEffectId&&own(i).claim===receipt.id))actor.updateSource({items:clone(actor._source.items.filter(i=>i._id!==cloneEffectId||own(i).claim!==receipt.id))});}
   finally{if(!enteredNative||returned||rolled||frame?.rejected)try{await rpc('complete',{receipt,result:{rolled}});}catch(error){if(!guardRejected)throw error;try{Promise.resolve(onError(error)).catch(()=>{});}catch{}}}
  }
 }
 function wrapStrike(strike,actor){for(const [index,variant]of (strike?.variants??[]).entries()){const native=variant.roll;if(typeof native!=='function'||native.knowledgeWrapped)continue;const wrapped=async(params={})=>{
   const target=tokenDoc(params.target)??tokenDoc(values(game.user.targets)[0]);
   if(values(actor.items).some(i=>own(i).kind==='devise'&&own(i).branch==='skill'&&!i.isExpired&&!expired(own(i).timing)&&own(i).targetUuid===target?.uuid))throw new UserFacingError('技能策略期间不能打击该生物；可选择其他目标。');
   const invoke=next=>withAttack(actor,next,claimed=>withEatStrikeFrame({actor,strike,variant,params:claimed},framed=>native.call(variant,framed)),undefined,false,{strike,variant,index});
   return strikeMiddleware?strikeMiddleware({actor,strike,variant,params,probe:isEatFortuneProbe(params)},invoke):invoke(params);
  };wrapped.knowledgeWrapped=true;variant.roll=wrapped;}return strike;}
 async function executeUsage(ctx){
  gm();const {actor,item,message,user,action,frequencyReceipt}=ctx;requireOwner(actor,user);if(item.actor?.uuid!==actor.uuid||resolveAction(item)!==action)throw Error('知识能力来源不匹配。');
  return queue.run(`usage:${actor.uuid}`,async()=>{
   if(action==='knowledge:devise'&&own(message).devise)return finishDevise(message,user);
   if(action==='knowledge:stance'){
    if(!game.combat?.started)throw new UserFacingError('军师架势只能在遭遇中使用。');const cooldown=own(actor).stanceCooldown;if(Number.isFinite(cooldown)&&cooldown>now())throw new UserFacingError('军师架势仍处于1分钟冷却。');
    const warfare=actor.skills?.['warfare-lore'];
    const choices=[{value:'society',label:actor.skills?.society?.label??'society'},...(warfare?.lore?[{value:'warfare-lore',label:warfare.label}]:[])];
    const selected=await pick(actor,user,'军师架势','选择检定',choices);if(!selected)return {status:'cancelled',result:'已取消进入架势。'};
    const stat=actor.getStatistic?.(selected)??actor.skills?.[selected];if(!stat?.check?.roll)throw Error('找不到所选技能的原生检定。');
    const standard=levelDC(actor.level),Dialog=globals.foundry?.applications?.api?.DialogV2;
    const input=message.flags?.[MODULE_ID],adjust=input?.knowledgeRequestDC===true||input?.usageInput?.shiftKey===true;
    if(adjust&&!Dialog)throw Error('无法打开军师架势的 GM 难度窗口。');
    const dc=adjust?await Dialog.prompt({window:{title:'军师架势 · GM 确认本次 DC'},content:`<label>本次 DC <input type="number" required step="1" name="dc" value="${standard}"></label>`,ok:{callback:(_event,button)=>button.form.elements.dc.valueAsNumber},rejectClose:false}):standard;
    if(!Number.isInteger(dc))return {status:'cancelled',result:'已取消进入架势。'};
    let result='未进入军师架势。';const settle=async(roll,outcome)=>{
     const dos=roll.options?.degreeOfSuccess??({criticalFailure:0,failure:1,success:2,criticalSuccess:3}[outcome]);
     if(dos===0){await save(actor,'stanceCooldown',now()+60);result='未进入架势，1分钟后可再次尝试。';}
     if(dos>=2){const data=await load(KNOWLEDGE_SOURCES.stanceEffect),r=dos===3?20:15;for(const rule of data.system.rules)if(rule.key==='ChoiceSet'&&rule.flag==='auraRadius')rule.selection=r;
      data.flags??={};data.flags.system={...data.flags.system,rulesSelections:{...data.flags.system?.rulesSelections,auraRadius:r}};data.flags[MODULE_ID]={knowledge:{kind:'stance'}};data._stats={...data._stats,compendiumSource:KNOWLEDGE_SOURCES.stanceEffect};await upsertOwnedEffect(actor,'knowledge:stance',data);result=`已进入军师架势，灵光${r}尺。`;
     }
    };
    if(runNative){
     const native=await runNative(ctx,{type:'check',statistic:selected,itemUuid:item.uuid,tokenUuid:sourceToken(actor,message)?.uuid,dc:{value:dc,visible:true},action:'strategist-stance',options:['action:strategist-stance']});
     if(native.status==='rolled')await settle(native.check.rolls[0],native.check.flags.pf2e.context.outcome);
    }else await stat.check.roll({dc:{value:dc,visible:true},skipDialog:false,event:null,extraRollOptions:['action:strategist-stance'],callback:settle});return result;
   }
   let allocated=!!frequencyReceipt,safeRefund=true;try{
   const targets=await resolveMessageTargets(message,{fromUuid});if(targets.length!==1||!targets[0].object||targets[0].actor.uuid===actor.uuid)throw new UserFacingError('请为本次动作选中一个可见的生物指示物。');const target=targets[0];
   if(!game.combat?.started||!timing(actor))throw new UserFacingError('出谋划策需要角色已加入遭遇。');
    const uses=item.system.frequency?.value??item.system.frequency?.max??1;if(!frequencyReceipt&&uses<1)throw new UserFacingError('出谋划策本轮次数已用尽。');
    if(!allocated&&item.system.frequency){
     await item.update({'system.frequency.value':uses-1},{[MODULE_ID]:{usageInternal:true}});
     allocated=true;
    }
    safeRefund=false;
    let roll;
    if(runNative){
     const native=await runNative(ctx,{type:'d20',itemUuid:item.uuid,tokenUuid:sourceToken(actor,message)?.uuid,title:item.name??'出谋划策',action:'devise-a-stratagem',options:['action:devise-a-stratagem']});
     if(native.status==='rolled')roll=globals.Roll.fromTerms(native.check.rolls[0].dice);
     else if(native.status!=='cancelled')throw new UserFacingError('策略骰状态未确认，请看掷骰卡。');
    }else{
     roll=await rollKnowledgeD20({game,actor,item,token:sourceToken(actor,message),globals});
     if(roll)await roll.toMessage({speaker:globalThis.ChatMessage.getSpeaker({actor,token:sourceToken(actor,message)}),flavor:'出谋划策',flags:{[MODULE_ID]:{usageGenerated:true}}});
    }
    if(!roll){safeRefund=true;throw new UserFacingError('出谋划策的掷骰已取消。');}
    const state={die:roll.total,targetUuid:target.uuid,targetActorUuid:target.actor.uuid,actorUuid:actor.uuid,userId:user.id,itemId:item.id,turn:turn(),timing:timing(actor)};
    await save(message,'devise',{...state,paid:true});
    return finishDevise(message,user);
   }catch(error){if(action==='knowledge:devise'&&allocated&&safeRefund&&item.system.frequency)await item.update({'system.frequency.value':Math.min(item.system.frequency.max,(item.system.frequency.value??0)+1)},{[MODULE_ID]:{usageInternal:true}});throw error;}
  });
 }
 async function finishDevise(message,user){
  gm();const state=own(message).devise,actor=message.actor,item=actor.items.get(state.itemId);
  if(user?.id!==state.userId||game.users.get(user.id)!==user||message.author?.id!==user.id||actor.uuid!==state.actorUuid||resolveAction(item)!=='knowledge:devise')throw Error('出谋划策的原始记录不匹配。');
  requireOwner(actor,user);
  if(expired(state.timing))throw new UserFacingError('本次策略的有效回合已结束。');
  if(state.applied)return '本次策略已生效。';
  if(!state.paid)throw new UserFacingError('策略骰已保存，本轮的次数扣除待 GM 确认。');
  if(state.effectClaimed&&!state.effectApplied)throw new UserFacingError('策略效果结算中断，已保存的策略和效果待 GM 确认。');
  const target=await fromUuid(state.targetUuid);
  if(target?.actor?.uuid!==state.targetActorUuid)throw new UserFacingError('出谋划策的目标已经改变。');
  const branch=state.branch??await pick(actor,user,'出谋划策',`策略骰 d20=${state.die}：选择策略`,[{value:'attack',label:'攻击策略'},{value:'skill',label:'技能策略'}]);
  if(!branch)return {status:'waiting',result:'策略骰已保留，可在本卡继续选择。'};
  gm();if(expired(state.timing))throw new UserFacingError('本次策略的有效回合已结束。');
  if(!state.effectApplied){
    const data=origin(await load(KNOWLEDGE_SOURCES.deviseEffect),actor,item,target,state.timing);data.system.badge={type:'counter',value:state.die,min:1,max:20};
    data.system.rules=data.system.rules.flatMap(r=>r.key==='TokenMark'?[{...r,uuid:target.uuid}]:r.key==='RollOption'&&r.option==='devise-a-stratagem'?[{key:'RollOption',domain:'all',option:'devise-a-stratagem'},{key:'RollOption',domain:'all',option:`devise-a-stratagem:${branch}`}]:[r]);
    if(branch==='skill')for(const rule of data.system.rules)if(['FlatModifier','AdjustModifier'].includes(rule.key)&&rule.predicate?.includes('devise-a-stratagem:skill'))rule.predicate.push('target:mark:devise-a-stratagem');
    data.flags??={};data.flags[MODULE_ID]={knowledge:{kind:'devise',branch,targetUuid:target.uuid,timing:state.timing}};
    await save(message,'devise',{...state,branch,effectClaimed:true});
    await upsertOwnedEffect(actor,'knowledge:devise',data);
    await save(message,'devise',{...state,branch,effectApplied:true});
  }
  const check=game.messages.get(own(message).knownRecall);
  if(branch==='attack'&&own(check).knownAttack===state.turn)await queue.run('recall',()=>deliverKnown(actor,actor,target,check));
  await save(message,'devise',{...state,branch,applied:true});
  return `已采用${branch==='attack'?'攻击':'技能'}策略，至下回合开始。`;
 }
 // Supplied checks must confirm current GM authority on every call. Resolves
 // whether the actor still carries timed knowledge effects or marshal states;
 // undefined when authority or the document changed midway.
 async function maintain(actor,isCurrent=()=>isActiveGM(game)){
  if(!isCurrent(actor)||!actor?.items)return;
  // Knowledge timing is written only by upsertOwnedEffect, which accepts effects only.
  const iterator=actor.itemTypes?.effect??actor.items.values?.(),remove=[];let timed=0;
  for(const item of iterator??values(actor.items))if(own(item).timing){timed++;const t=own(item).timing;if(expired(t)&&(encounterEnded(t)||!nativeRemovesExpired(item,game)))remove.push(item.id)}
  if(remove.length){
   if(!isCurrent(actor))return;
   await safeDeleteEffects(actor,remove);
  }
  if(!isCurrent(actor))return;
  // A failed delete leaves the effect in place, so the actor stays relevant.
  const timedLeft=()=>timed-remove.filter(id=>!actor.items.get?.(id)).length>0;
  if(!states(actor).length)return timedLeft();
  await queue.run('strategist-claims',async()=>{
 if(!isCurrent(actor))return;
 const interrupted=new Set(states(actor).flatMap(s=>s.status==='claimed'?[s.claim]:s.settledClaim&&!s.cleanupDone?[s.settledClaim.id]:[]));
  if(interrupted.size)for(const message of values(game.messages)){if(!isCurrent(actor))return;const proof=claimProof(message);if(proof&&interrupted.has(proof.claim))await settleClaimProof(message,proof,isCurrent);}
  for(const state of states(actor).filter(s=>s.status==='consumed'&&s.settledClaim&&!s.cleanupDone)){
   if(!isCurrent(actor))return;const recipient=await fromUuid(state.settledClaim.actorUuid);if(!isCurrent(actor)||!recipient?.items||!isCurrent(recipient))return;
   gm();const ids=values(recipient.items).filter(i=>own(i).kind==='strategist-claim'&&own(i).claim===state.settledClaim.id).map(i=>i.id);if(ids.length)await recipient.deleteEmbeddedDocuments('Item',ids);
   if(!isCurrent(actor)||!isCurrent(recipient))return;
   await saveState(actor,{...state,cleanupDone:true});
  }
  if(!isCurrent(actor))return;
  const existing=states(actor),keep=existing.filter(s=>s.status==='claimed'||s.status==='consumed'&&s.settledClaim&&!s.cleanupDone||has(actor,'stance')&&stance(actor)&&game.combat?.started&&s.combatId===game.combat.id);if(keep.length!==existing.length)await saveStates(actor,keep);
 });
  return isCurrent(actor)?timedLeft()||states(actor).length>0:undefined;
 }
 function register({Hooks,libWrapper,socket:socketApi,onError:report=onError}={}){
  if(registered)return()=>{};registered=true;socket=socketApi;const registrations=[],on=(name,fn)=>registrations.push([name,Hooks.on(name,(...args)=>Promise.resolve().then(()=>fn(...args)).catch(report))]);
  // tracked: actors that carried knowledge state after the last world pass; null
  // until one completes under the current authority. touched: documents changed
  // since the last turn batch, inspected only when that batch runs.
  let installed=true,maintenance,epoch=0,tracked=null;
  const touched={actors:new Set(),tokens:new Set(),scenes:new Set()};
  const invalidate=()=>{epoch++;tracked=null};
  const maintenanceEnabled=()=>{if(!installed||!registered)return false;if(isActiveGM(game))return true;invalidate();return false};
  const connection=game.socket,disconnected=()=>{if(installed)invalidate()};connection?.on?.('disconnect',disconnected);
  const current=actor=>{if(!actor.isToken)return game.actors?.get?.(actor.id)===actor;const token=actor.token;return token?.actor===actor&&game.scenes?.get?.(token.parent?.id)===token.parent&&token.parent?.tokens?.get?.(token.id)===token};
  const valid=actor=>installed&&registered&&isActiveGM(game)&&current(actor);
  const buildMaintenance=()=>{
   const added=[];
   try{
    const authorityChanged=()=>{maintenanceEnabled()};for(const name of ['updateUser','userConnected'])added.push([name,Hooks.on(name,authorityChanged)]);
    const touch=(kind,doc)=>{if(doc&&maintenanceEnabled())touched[kind].add(doc)};
    const rebound=changes=>Object.keys(changes).some(key=>['actorId','actorLink','delta','-=delta'].includes(key)||key.startsWith('delta.'));
    for(const [name,fn]of [['createActor',actor=>touch('actors',actor)],['updateActor',actor=>touch('actors',actor)],['createItem',item=>touch('actors',item.actor)],['updateItem',item=>touch('actors',item.actor)],
     ['createToken',token=>touch('tokens',token)],['updateToken',(token,changes={})=>{if(rebound(changes))touch('tokens',token)}],['createScene',scene=>touch('scenes',scene)],['updateScene',(scene,changes={})=>{if(Array.isArray(changes.tokens))touch('scenes',scene)}]])added.push([name,Hooks.on(name,fn)]);
    // A base Actor change reaches its unlinked Tokens; an imported Scene brings Tokens without createToken.
    // Each identity resolves to its current document, which may have replaced the recorded one.
    const latest=actor=>{if(!actor?.isToken)return game.actors?.get?.(actor?.id)??actor;const token=actor.token;return game.scenes?.get?.(token?.parent?.id)?.tokens?.get?.(token?.id)?.actor??actor};
    const changedSince=()=>{
     const cohort=new Map(),add=doc=>{const actor=latest(doc);if(actor?.uuid)cohort.set(actor.uuid,actor)};
     for(const actor of tracked.values())add(actor);
     for(const actor of touched.actors){add(actor);if(!actor.isToken)for(const token of actor.getDependentTokens?.({concreteOnly:true})??[])if(token.actor!==actor)add(token.actor)}
     for(const token of touched.tokens)add(token.actor);
     for(const scene of touched.scenes)for(const token of values(scene.tokens))add(token.actor);
     return [...cohort.values()];
    };
    maintenance=createDirtyMaintenance({enabled:maintenanceEnabled,run:async scope=>{
     const batchEpoch=epoch,sameBatch=()=>epoch===batchEpoch&&installed&&registered&&isActiveGM(game),full=!scope&&!tracked,cohort=scope?[...scope]:full?actors():changedSince();
     if(!scope)for(const docs of Object.values(touched))docs.clear();
     // An abandoned batch leaves cleared touches unvisited.
     if(!sameBatch()){tracked=null;return}
     const next=full?new Map():tracked;let unknown=false;
     try{
      for(const actor of cohort){
       if(!sameBatch()){tracked=null;return}
       // An Actor named by an event may already be gone; enumerated ones are current.
       if(!full&&!valid(actor)){next?.delete(actor.uuid);continue}
       const relevant=await maintain(actor,doc=>epoch===batchEpoch&&valid(actor)&&(doc===actor||valid(doc)));
       // A document replaced midway sends the next batch back to the whole world.
       if(relevant===undefined)unknown=true;else if(relevant)next?.set(actor.uuid,actor);else next?.delete(actor.uuid);
      }
     }catch(error){tracked=null;throw error}
     if(unknown)tracked=null;else if(full&&sameBatch())tracked=next;
    },onError:report});
    registrations.push(...added);
   }catch(error){for(const[name,id]of added)Hooks.off(name,id);maintenance=undefined;throw error}
  };
  // An Actor limits the batch to that inventory; no Actor maintains the whole world.
  const requestMaintenance=(actor=null)=>{if(!maintenanceEnabled())return;if(!maintenance)buildMaintenance();return maintenance.request(actor)};
  if(socket){
   socket.register('knowledge-devise-resume',async function({messageId}){
    const message=game.messages.get(messageId),user=game.users.get(this.socketdata.userId);
    if(!registered||!message||own(message).devise?.userId!==user?.id)throw Error('出谋划策的原使用卡无效。');
    return resumeDevise(message,user);
   });
  }
  async function resumeDevise(message,user){
   return queue.run(`usage:${message.actor.uuid}`,async()=>{
    const result=await finishDevise(message,user);
    if(own(message).devise.applied)await message.update({[`flags.${MODULE_ID}.usage`]:{...message.flags[MODULE_ID].usage,status:'done',result}});
    return result;
   });
  }
  on('renderChatMessageHTML',(message,html)=>{
   const state=own(message).devise,root=html?.[0]??html;
   const plan=own(message).benefitPlan;
   if(isActiveGM(game)&&plan&&root?.ownerDocument){
    if(!plan.done){
     const resume=root.ownerDocument.createElement('button');resume.type='button';resume.textContent='继续发放其余知识收益';
     resume.addEventListener('click',()=>queue.run('recall',()=>completeGrants(message)).catch(report));
     (root.querySelector?.('.message-content')??root).append(resume);
    }else if(plan.uncertain?.length){
     const note=root.ownerDocument.createElement('p');note.textContent=`中断时的收益待 GM 确认：${plan.uncertain.join('、')}`;
     (root.querySelector?.('.message-content')??root).append(note);
    }
   }
   if(!state?.paid||state.applied||state.userId!==game.user.id||expired(state.timing)||!root?.ownerDocument)return;
   const button=root.ownerDocument.createElement('button');button.type='button';button.textContent=`继续选择策略（d20 = ${state.die}）`;
   button.addEventListener('click',async()=>{
    try{
     if(isActiveGM(game))await resumeDevise(message,game.user);
     else{
      const gm=game.users.activeGM;
      if(!gm||!socket)throw new UserFacingError('策略骰已保留，请等主 GM 上线后再继续选择。');
      await socket.executeAsUser('knowledge-devise-resume',gm.id,{messageId:message.id});
     }
    }catch(error){report(error);}
   });
   (root.querySelector?.('.message-content')??root).append(button);
  });
  if(socket)for(const method of ['claim','complete'])socket.register(`knowledge-${method}`,async function(payload){try{const user=game.users.get(this.socketdata.userId);return {ok:true,value:method==='claim'?await claimAttack(payload,user):await completeAttack(payload.receipt,payload.result,user)}}catch(e){return failedReply(e)}});
  // Numeric-DC skill checks omit context.target in PF2e, and HUD cards carry no
  // context at all. Snapshot on the creator, never from the executing GM's
  // selection, and never replace native context.
  const pre=Hooks.on('preCreateChatMessage',message=>{
   if(isRecallCard(message))message.updateSource({[`flags.${MODULE_ID}.knowledge.targetUuids`]:values(game.user.targets).map(t=>tokenDoc(t).uuid)});
  });registrations.push(['preCreateChatMessage',pre]);
  on('createChatMessage',processRecall);on('updateChatMessage',processRecall);
  on('createChatMessage',processClaimCheck);on('updateChatMessage',processClaimCheck);
  on('updateCombat',(_combat,changes={})=>isUnrelatedMaintenanceUpdate(changes,COSMETIC_UPDATE_FIELDS)?undefined:requestMaintenance());on('deleteCombat',()=>requestMaintenance());on('deleteItem',i=>i.actor&&requestMaintenance(i.actor));
  const path='CONFIG.PF2E.Item.documentClasses.spell.prototype.rollAttack';
  if(libWrapper)libWrapper.register(MODULE_ID,path,function(wrapped,event,attackNumber=1,params={}){
   const spell=this,invoke=(next,beforeNative)=>withAttack(spell.actor,next,claimed=>wrapped(event,attackNumber,claimed),beforeNative,true);
   return spellAttackMiddleware?spellAttackMiddleware({spell,event,attackNumber,params,nativeBoundary:true},invoke):invoke(params);
  },'WRAPPER');
  const effectPath='CONFIG.PF2E.Item.documentClasses.effect.prototype._preCreate';
  if(libWrapper)libWrapper.register(MODULE_ID,effectPath,function(wrapped,...args){
   const source=values(this.actor?.items).find(i=>i.uuid===this.system?.context?.origin?.item);
   // HUD/Toolbelt apply their self-effect before posting the original Use card.
   // Stop only this redundant native effect before its badge rolls another d20.
   if(own(this).kind!=='devise'&&hasSource(this,KNOWLEDGE_SOURCES.deviseEffect)&&source&&resolveAction(source)==='knowledge:devise')return false;
   return wrapped(...args);
  },'MIXED');
  return()=>{if(!installed)return;installed=false;invalidate();connection?.off?.('disconnect',disconnected);maintenance?.dispose();for(const[name,id]of registrations)Hooks.off(name,id);if(libWrapper){libWrapper.unregister(MODULE_ID,path);libWrapper.unregister(MODULE_ID,effectPath);}registered=false;};
 }
 const captureUsage=(item,{event}={})=>hasSource(item,KNOWLEDGE_SOURCES.stance)&&event?.shiftKey?{knowledgeRequestDC:true}:null;
 return {resolveAction,captureUsage,requiresActualUse:(_item,action)=>action==='knowledge:devise',executeUsage,register,maintain:actor=>maintain(actor),processRecall,claimAttack,completeAttack,processClaimCheck,wrapStrike};
}
