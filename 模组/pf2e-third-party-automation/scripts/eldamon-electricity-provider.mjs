import {ELECTRICITY_MODULE_ID as ID,ELECTRICITY_SOURCES as S,ELECTRICITY_APPLY_PREFIX as APPLY,ELECTRICITY_SOURCE_PREFIX as SOURCE,
 classifyElectricityDamage,createElectricityLedger,electricityState,electricityEffects,electricityActorMembership,mayHoldElectricity,activeElectricityEffect,shockedAttackNote,receiptMatches,electricityEncounter,electricityPowerCheck} from './eldamon-electricity.mjs';
import {sourceUuid} from './metapower/rules.mjs';
import {showNativeChoice,publicTargetName} from './native-context.mjs';
import {watchActorDocuments,deltaOrBase} from './actor-state-index.mjs';
import {createElectricityReceiptIndex} from './eldamon-electricity-receipts.mjs';
import {showChatMessage} from './card-markup.mjs';
import {UserFacingError,failedReply,replyError} from './errors.mjs';
import {ELECTRICITY_SETTLEMENT_WORLDS,worldFeatureEnabled} from './world-gates.mjs';
const values=c=>Array.from(c?.values?.()??c??[]),random=()=>globalThis.foundry?.utils?.randomID?.(24)??globalThis.crypto.randomUUID();
const tokenUuid=s=>s?.scene&&s?.token?`Scene.${s.scene}.Token.${s.token}`:null;
const currentToken=t=>t?.actor&&t.parent?.tokens?.get(t.id)===t;
export function preserveElectricityOnAlter(original,result){
 const proof=original?.options?.[ID]?.electricitySource;
 if(proof&&result?.options)result.options[ID]={...result.options[ID],electricitySource:structuredClone(proof)};
 return result;
}

/** Small adapter around native publication and application. It never rolls or
 * applies replacement damage, and never treats a rolled total as damage taken. */
export function createEldamonElectricityProvider({game,reactionRestriction,fromUuid,nativeBridgeAvailable=()=>false,onError=console.error,selectChoice=showNativeChoice,useOwnedAction,notify=message=>globalThis.ui?.notifications?.warn(message),refreshOutsideEncounter=async()=>{}}={}){
 const receipts=createElectricityReceiptIndex({game,prefix:APPLY}),ledger=createElectricityLedger({game,reactionRestriction,fromUuid,receiptMessages:receipts.values}),scopes=new Map(),sourceKeys=new WeakMap(),chainScopes=new Map();let socket,sourceCards;
 function forgetSource(message){
  const key=sourceKeys.get(message),bucket=sourceCards?.get(key);if(!bucket)return;
  bucket.delete(message);if(!bucket.size)sourceCards.delete(key);sourceKeys.delete(message);
 }
 function rememberSource(message){
  if(!sourceCards)return;forgetSource(message);const nonce=message.flags?.[ID]?.electricitySource?.nonce;
  if(typeof nonce!=='string'||!nonce)return;const bucket=sourceCards.get(nonce)??new Set();bucket.add(message);sourceCards.set(nonce,bucket);sourceKeys.set(message,nonce);
 }
 function sourceMessages(nonce){
  if(!sourceCards){sourceCards=new Map();for(const message of values(game.messages))rememberSource(message)}
  return [...sourceCards.get(nonce)??[]].filter(message=>game.messages.get(message.id)===message&&message.flags?.[ID]?.electricitySource?.nonce===nonce);
 }
 const activeActors=new Map(),sourceActors=new Set();
 const actorDocuments=watchActorDocuments({game,memberships:[activeActors,sourceActors],mayMatch:deltaOrBase(mayHoldElectricity),remember(actor){
  if(!actor?.uuid)return;
  const {cleanup,sourceAvailable}=electricityActorMembership(actor);
  if(cleanup)activeActors.set(actor.uuid,actor);else activeActors.delete(actor.uuid);
  if(sourceAvailable)sourceActors.add(actor.uuid);else sourceActors.delete(actor.uuid);
 }});
 let actorsSeeded=false;
 function seedActors(){activeActors.clear();sourceActors.clear();actorDocuments.scan();actorsSeeded=true}
 function hasSourceActors(){if(!actorsSeeded)seedActors();return sourceActors.size>0}
 function cleanupActors(){if(!actorsSeeded)seedActors();return [...activeActors.values()]}
 function needsRecord(actor,target,source){
  if(electricityEffects(actor,S.shocked).some(activeElectricityEffect)||electricityEffects(actor,S.charged).some(item=>activeElectricityEffect(item)&&item.system.badge?.value>0))return true;
  if(source?.shockAfterCheck&&(source.targetMode==='area'||source.targetUuids?.includes(target.uuid)))return true;
  if(Object.values(actor.flags?.[ID]?.electricity?.pendingShocks??{}).some(p=>p.effectKey===source?.effectKey&&p.context?.target?.token===target.uuid))return true;
  const combat=electricityEncounter(game,actor.uuid,target.uuid);
  return !!combat&&values(combat.combatants??combat.turns).some(c=>{
   const chain=values(c.actor?.items).find(item=>sourceUuid(item)===S.chain&&activeElectricityEffect(item)&&(!item.system?.frequency||item.system.frequency.value>0));
   return !!chain&&(!c.actor.getRollOptions||c.actor.getRollOptions(['all']).some(option=>/^active-power-reactive(?:-two)?:/.test(option)&&option.endsWith(':reactive-chain')));
  });
 }
 const active=()=>!!game.users.activeGM&&game.user?.id===game.users.activeGM.id;
 async function dispatch(method,payload,user){
  const result=await ledger[method](payload,user);
  if(['finishDamage','confirmMixed','confirmShell'].includes(method)&&result?.receiptUuid){
   const m=await fromUuid(result.receiptUuid),status=result.shellReview&&!result.lifecycleDone?'shell-review':result.lifecycleDone?'done':result.status;
   if(m?.flags?.[ID]?.electricityReview!==status)await m?.update?.({[`flags.${ID}.electricityReview`]:status});
  }
  return result;
 }
 async function rpc(method,payload){
  if(active())return dispatch(method,payload,game.user);
  if(!socket||!game.users.activeGM)throw new UserFacingError('电击元素结算需要当前主 GM 在线。');
  const result=await socket.executeAsUser(`electricity:${method}`,game.users.activeGM.id,payload);
  if(!result?.ok){const error=replyError(result,'主 GM 尚未返回电元素结算结果，请核对原操作，勿重复使用。');if(method==='confirmedAction'&&result?.electricityNotApplied===true)error.electricityNotApplied=true;throw error}return result.value;
 }
 async function interceptDamageMessage(roll,data={},options={},native){
  if(classifyElectricityDamage(roll)==='none')return native(data,options);
  const opts=data.flags?.pf2e?.context?.options??[],markers=opts.filter(o=>o.startsWith(`${ID}:metapower:`));
  if(!markers.length&&!hasSourceActors())return native(data,options);
  const nonce=random(),nativeTargets=data.flags?.['pf2e-toolbelt']?.targetHelper?.targets;
  let effectKey=`damage:${nonce}`,targetUuids=Array.isArray(nativeTargets)?nativeTargets:values(game.user.targets).map(t=>(t.document??t).uuid),channel=false,area=false,shockAfterCheck=false;
  if(markers.length===1){
   const [cardId,channelNonce]=markers[0].slice(`${ID}:metapower:`.length).split(':'),card=game.messages.get(cardId),actor=await fromUuid(card?.flags?.[ID]?.metapowerUse?.actorUuid);
   const receipt=actor?.flags?.[ID]?.metapower?.receipts?.[channelNonce];
   if(receipt?.status==='committed'&&receipt.messageUuid===card?.uuid&&receipt.itemUuid===data.flags?.pf2e?.origin?.uuid){
    effectKey=`channel:${actor.uuid}:${channelNonce}`;channel=true;area=!!receipt.snapshot?.area;shockAfterCheck=!receipt.snapshot?.siphon?.applies&&[S.static,S.anvil,S.retributive].includes(receipt.sourceUuid);
    // Area recipients are selected by the native template after Use. Single
    // target powers retain their admitted recipient across the damage click.
    if(!receipt.snapshot?.area)targetUuids=receipt.selection?.targetUuids??targetUuids;
    else if(!Array.isArray(nativeTargets)){
     const owner=game.users.get(receipt.userId);
     targetUuids=owner?.active&&actor.testUserPermission?.(owner,'OWNER')?values(owner.targets).map(t=>(t.document??t).uuid).filter(uuid=>uuid?.startsWith(`Scene.${card.speaker?.scene}.Token.`)):[];
    }
   }
  }
  const source={nonce,effectKey,targetUuids:[...new Set(targetUuids)],...(channel?{targetMode:area?'area':'single',shockAfterCheck}:{})};
  roll.options??={};roll.options[ID]={...roll.options[ID],electricitySource:{nonce}};
  const next={...data,flags:{...data.flags,[ID]:{...data.flags?.[ID],electricitySource:source},pf2e:{...data.flags?.pf2e,context:{...data.flags?.pf2e?.context,options:[...opts.filter(o=>!o.startsWith(SOURCE)),SOURCE+nonce]}}}};
  if(channel)next.flags['pf2e-toolbelt']={...data.flags?.['pf2e-toolbelt'],targetHelper:{...data.flags?.['pf2e-toolbelt']?.targetHelper,targets:source.targetUuids}};
  return native(next,options);
 }
 async function beforeDamage(actor,params){
  const kind=classifyElectricityDamage(params.damage);if(kind==='none'||params.final)return null;
  const target=params.token?.document??params.token;if(!currentToken(target)||target.actor.uuid!==actor.uuid||!target.actor.testUserPermission?.(game.user,'OWNER'))return null;
  const sourceNonce=params.damage?.options?.[ID]?.electricitySource?.nonce,matches=sourceNonce?sourceMessages(sourceNonce):[];
  if(!sourceNonce&&!hasSourceActors()&&!Object.keys(actor.flags?.[ID]?.electricity?.pendingShocks??{}).length)return null;
  const message=matches.length===1?matches[0]:null,source=message?.flags?.[ID]?.electricitySource;
  if(!needsRecord(actor,target,source))return null;
  const rollIndex=message?.rolls?.findIndex(r=>r.options?.[ID]?.electricitySource?.nonce===sourceNonce)??-1;
  if(!source||rollIndex<0||classifyElectricityDamage(message.rolls[rollIndex])!==kind||!active()&&(!socket||!game.users.activeGM)){
   notify('本次伤害按 PF2e 原样结算。非持续电击实伤、已有的带电或蓄电、新带电和反应电链目标请手动处理。');return null;
  }
  let record;
  try{record=await rpc('beginDamage',{nonce:random(),actorUuid:actor.uuid,tokenUuid:target.uuid,sourceMessageUuid:message.uuid,sourceNonce,rollIndex,
   sourceItemUuid:params.item?.uuid??null,effectKey:source.effectKey,kind});}
  catch(error){notify(`伤害照常结算；本次电击实伤和状态请手动处理。记录未确认：${error.message}`);return null;}
  scopes.set(record.nonce,{record,actor,amount:null,messageId:null});
  return {params:{...params,rollOptions:new Set([...params.rollOptions??[],APPLY+record.nonce])},receipt:{actorUuid:actor.uuid,nonce:record.nonce}};
 }
 // The patched PF2e 8.5 IWR seam runs after immunity/resistance/weakness,
 // shield hardness and actor hardness. The existing adapter's decision is
 // awaited by main before observing; a suppressed application is exactly zero.
 function observeNativeIWR(actor,params,_iwr,options,context,handled){
  if(!scopes.size)return;
  const tags=values(options).filter(o=>typeof o==='string'&&o.startsWith(APPLY));if(tags.length!==1)return;
  const scope=scopes.get(tags[0].slice(APPLY.length));
  if(!scope||actor.uuid!==scope.record.actorUuid||params.token?.uuid!==scope.record.tokenUuid||classifyElectricityDamage(params.damage)!==scope.record.kind)return;
  scope.amount=null;
  if(nativeBridgeAvailable()!==true)return;
  const amount=handled===true?0:context?.actorDamage;
  if(Number.isFinite(amount)&&amount>=0&&actor.hitPoints?.max>0)scope.amount=amount;
 }
 function decorateReceipt(document,data,_options,userId){
  if(userId!==game.user.id)return;
  const source=document.flags?.[ID]?.electricitySource;
  // PF2e returns a toMessage(create:false) draft before its later native create.
  // Toolbelt's upstream preCreate handoff runs first. Finalize the two target
  // manifests here, in that same creation, with no draft-lifetime listener.
  if(data.flags?.pf2e?.context?.type==='damage-roll'&&['area','single'].includes(source?.targetMode)&&Array.isArray(source.targetUuids)){
   const current=document.flags?.['pf2e-toolbelt']?.targetHelper?.targets;
   const targets=source.targetMode==='area'&&Array.isArray(current)&&current.length?current:source.targetUuids;
   document.updateSource({[`flags.${ID}.electricitySource.targetUuids`]:targets,'flags.pf2e-toolbelt.targetHelper.targets':targets});
   return;
  }
  if(data.flags?.pf2e?.context?.type!=='damage-taken')return;
  const options=data.flags.pf2e.context.options??[],tags=options.filter(o=>o.startsWith(APPLY));if(tags.length!==1)return;
  const scope=scopes.get(tags[0].slice(APPLY.length));if(!scope||scope.amount===null||tokenUuid(data.speaker)!==scope.record.tokenUuid)return;
  let amount=scope.amount;
  const prefix=`${ID}:destructive-block:`,blocks=options.filter(o=>typeof o==='string'&&o.startsWith(prefix)),proof=data.flags?.[ID]?.shieldBlock;
  if(blocks.length||proof?.kind==='destructive-block'){
   // Destructive Block's health-delta adapter runs after the ordinary IWR seam.
   // Its exact native receipt is the final amount; an uncertain block cannot
   // fall back to the earlier amount, even if that amount was positive.
   const applied=data.flags.pf2e.appliedDamage;
   if(blocks.length!==1||proof?.kind!=='destructive-block'||proof.uncertain||typeof proof.nonce!=='string'||!proof.nonce||blocks[0]!==prefix+proof.nonce||
    data.speaker?.actor!==scope.actor.id||(data.flags.pf2e.origin?.uuid??null)!==scope.record.sourceItemUuid||applied&&(applied.uuid!==scope.record.actorUuid||applied.isHealing||applied.isReverted)||
    typeof proof.shieldId!=='string'||!proof.shieldId||applied?.shield&&applied.shield.id!==proof.shieldId||!Number.isFinite(proof.incoming)||proof.incoming<0||
    !Number.isFinite(proof.actorDamage)||proof.actorDamage<0||proof.actorDamage>proof.incoming||proof.actorDamage>scope.amount)return;
   amount=proof.actorDamage;
  }
  document.updateSource({[`flags.${ID}.electricityApplied`]:{nonce:scope.record.nonce,amount}});
 }
 function capture(message,_options,creator){
  if(creator!==game.user.id)return;
  const tags=(message.flags?.pf2e?.context?.options??[]).filter(o=>o.startsWith(APPLY));if(tags.length!==1)return;
  const scope=scopes.get(tags[0].slice(APPLY.length));if(scope&&receiptMatches(message,scope.record)&&!scope.messageId)scope.messageId=message.id;
 }
 async function afterDamage(receipt,{applied,uncertain}){
  const scope=scopes.get(receipt?.nonce);if(!scope)return;
  try{
   if((applied||uncertain)&&scope.messageId){const message=game.messages.get(scope.messageId);await rpc('finishDamage',{...receipt,receiptUuid:message.uuid});}
  }finally{scopes.delete(receipt.nonce);}
 }
 async function beforeChannel({item,selection,kind}){
  if(sourceUuid(item)!==S.chain)return selection;
  if(selection.targetUuids?.length!==1)throw new UserFacingError('先选定一个反应电链目标，再使用威能。');
  const tokens=values(globalThis.canvas?.tokens?.controlled).map(t=>t.document).filter(t=>t.actor?.uuid===item.actor.uuid);
  const source=tokens.length===1?tokens[0]:item.actor.getActiveTokens?.(true,true)?.[0];
  if(!currentToken(source))throw new UserFacingError('反应电链需要场景中的施法者图标。');
  const receiptUuid=chainScopes.get(item.uuid)?.receiptUuid;
  const candidates=await rpc('candidates',{actorUuid:item.actor.uuid,sourceTokenUuid:source.uuid,selection,kind,...(receiptUuid?{receiptUuid}:{})});
  if(!candidates.length)throw new UserFacingError('反应电链需要本回合受伤者扣除抗免与硬度后的实际电伤，以及 30 尺内未被同一效果电伤的敌人。旧卡缺少来源时请 GM 手动结算；混合伤害由主 GM 在伤害结果上确认电击分量。');
  const choice=candidates.length===1?'0':await selectChoice({title:'反应电链',prompt:'选择实际电伤来源',choices:candidates.map((c,i)=>({value:String(i),label:c.label}))});
  if(choice===null||choice===undefined)return null;
  const chosen=candidates[Number(choice)];
  if(!chosen)return null;
  return {...selection,triggerConfirmed:true,eligibleTargetConfirmed:true,triggerDamage:chosen.amount,electricityEvidence:chosen.evidence};
 }
 async function continueChain({message,actor,event}={}){
  if(!actor?.testUserPermission(game.user,'OWNER'))throw new UserFacingError('需要当前反应电链角色的拥有者权限。');
  const item=values(actor.items).find(i=>sourceUuid(i)===S.chain);
  if(!item||item.flags?.['pf2e-toolbelt']?.actionable?.linked)throw new UserFacingError('需要角色拥有的原反应电链威能。');
  if(chainScopes.has(item.uuid))return null;
  const tags=(message?.flags?.pf2e?.context?.options??[]).filter(o=>typeof o==='string'&&o.startsWith(APPLY));
  if(game.messages.get(message?.id)!==message||message.isContentVisible===false||message.flags?.pf2e?.context?.type!=='damage-taken'||tags.length!==1)throw Error('需要当前可查看的实际伤害应用回执。');
  if(typeof useOwnedAction!=='function')throw new UserFacingError('威能的使用按钮还没准备好，请从角色动作页使用反应电链。');
  const scope={receiptUuid:message.uuid};chainScopes.set(item.uuid,scope);
  try{return await useOwnedAction(item,event)}finally{if(chainScopes.get(item.uuid)===scope)chainScopes.delete(item.uuid)}
 }
 async function interceptCheck(native,check,context={},...args){
  if(context.type!=='attack-roll'||!Number.isFinite(context.dc?.value))return native(check,context,...args);
  const target=context.target?.actor,item=context.item;
  if(!target||!electricityEffects(target,S.shocked).some(activeElectricityEffect))return native(check,context,...args);
  let electric=item?.type==='weapon'&&item.system?.damage?.damageType==='electricity';
  if(item?.type==='weapon'&&item.system?.runes?.property?.some(r=>['shock','greaterShock'].includes(r)))electric=true;
  const markers=values(context.options).filter(o=>o.startsWith(`${ID}:metapower:`));
  if(markers.length===1){
   const [id,nonce]=markers[0].slice(`${ID}:metapower:`.length).split(':'),card=game.messages.get(id),actor=await fromUuid(card?.flags?.[ID]?.metapowerUse?.actorUuid),r=actor?.flags?.[ID]?.metapower?.receipts?.[nonce];
   if(r?.status==='committed'&&r.messageUuid===card?.uuid&&r.itemUuid===item?.uuid&&[S.static,S.shot].includes(r.sourceUuid))electric=!r.snapshot?.siphon?.applies;
  }
  if(!electric)return native(check,context,...args);
  // Use the contextual AC modifiers that native already evaluated; circumstance
  // penalties do not stack. The status option follows this exact attack only.
  const modifiers=context.target?.statistic?.modifiers??target.attributes?.ac?.modifiers??[];
  const current=Math.min(0,...modifiers.filter(m=>m.enabled!==false&&!m.ignored&&m.type==='circumstance').map(m=>Number(m.modifier)||0));
  const already=values(context.options).includes('target:condition:off-guard')||target.hasCondition?.('off-guard');
  const delta=already?0:Math.min(0,-2-current),options=new Set([...values(context.options),'target:condition:off-guard']);
  return native(check,{...context,options,dc:{...context.dc,value:context.dc.value+delta}},...args);
 }
 async function onCommittedChannel({receipt,message,user=game.users.get(receipt?.userId)}){
  if(!receipt?.powerId)return;
  const payload={actorUuid:receipt.actorUuid,nonce:receipt.nonce,messageUuid:message.uuid};
  if(active())return ledger.channel(payload,user);
  return rpc('channel',payload);
 }
 async function onRefresh({actor,nonce}){if(active())return ledger.refresh({actor,nonce});}
 async function encounterEnded(combat){
  if(!active())return;
  const participants=[...new Map(values(combat.combatants).map(c=>c.actor).filter(Boolean).map(a=>[a.uuid,a])).values()];
  await ledger.expire({combat,ended:true,actors:cleanupActors()});
  for(const actor of participants){
   if(!values(actor.items).some(i=>sourceUuid(i)==='Compendium.battlezoo-eldamon-pf2e.eldamon-features.Item.naawsnBug9EOpzfN'))continue;
   await refreshOutsideEncounter({actor,nonce:`encounter:${combat.id}`});
  }
  await discardSpentRecords();
 }
 function addButton(container,label,execute){
  const button=container.ownerDocument.createElement('button');button.type='button';button.textContent=label;
  button.addEventListener('click',async event=>{event.preventDefault();button.disabled=true;try{await execute(event)}catch(error){onError(error)}finally{button.disabled=false}});
  container.append(button);
 }
 async function renderPowerCheck(message,root){
  if(!message?.isCheckRoll||message.isContentVisible===false||!root?.querySelector||root.querySelector('[data-electricity-check]'))return;
  const check=await electricityPowerCheck(game,message,fromUuid);if(!check||check.card.isContentVisible===false||check.r.sourceUuid===S.anvil)return;
  const {target,outcome,r,key,effectKey}=check,state=target.actor.flags?.[ID]?.electricity,div=root.ownerDocument.createElement('div');
  div.dataset.electricityCheck='';
  if(r.sourceUuid===S.retributive){
   if(!['success','failure','criticalFailure'].includes(outcome))return;
   const text=outcome==='success'?'带电至施放者下回合结束（无伤害）':'带电一分钟（先结算本次伤害）';
   div.textContent=text;
   if(state?.operations?.[`shock:${key}`]?.status==='done')div.append('。已结算；如果豁免重骰了，请手动调整带电效果。');
   else if(target.actor.testUserPermission(game.user,'OWNER')){
    if(state?.pendingShocks?.[key])div.append('。已登记，等伤害应用后结算。');
    else addButton(div,'按保留的豁免施加带电',async()=>{
     const note=await rpc('applyRetributive',{checkUuid:message.uuid,outcome});if(note)globalThis.ui?.notifications?.info(note);
    });
    if(active())addButton(div,'GM 已手工结算带电',async()=>{
     const note=await rpc('applyRetributive',{checkUuid:message.uuid,outcome,manual:true});if(note)globalThis.ui?.notifications?.info(note);
    });
   }
  }else{
   if(!game.user.isGM||!message.flags.pf2e.context.isReroll||!message.flags.pf2e.context.options?.includes('check:reroll'))return;
   const damage=Object.values(state?.damage??{}).filter(d=>d.effectKey===effectKey&&d.tokenUuid===target.uuid&&d.receiptUuid);
   const op=state?.operations?.[`shock:${key}`],effect=electricityEffects(target.actor,S.shocked).find(i=>i.flags?.[ID]?.electricityShock?.key===key);
   if(!damage.length&&!op)return;
   const rounds=op?.rounds??effect?.flags?.[ID]?.electricityShock?.rounds;
   div.textContent=`静电冲击重骰 · ${publicTargetName(target,{game})}。之前的带电${op?(rounds?` ${rounds} 轮`:'已施加，时长请看带电效果'):'未记录为已施加'}；保留结果应为${outcome==='criticalFailure'?'无伤且不带电':outcome==='criticalSuccess'?'双倍伤害并带电两轮':'按攻击档位结算并带电至来源下回合结束'}。请看下面的伤害结果，需要时撤销旧伤害并更正效果。`;
   for(const d of damage){const receipt=game.messages.get(d.receiptUuid.split('.').at(-1));if(receipt&&receipt.isContentVisible!==false)addButton(div,`查看旧伤害（实际电击 ${d.electricityAmount??'待 GM 确认'}）`,()=>showChatMessage(receipt.id,{game,warn:notify}));}
   if(effect)addButton(div,'查看带电效果',()=>effect.sheet?.render(true));
  }
  if(!root.querySelector('[data-electricity-check]'))(root.querySelector('.message-content')??root).append(div);
 }
 async function renderReceipt(message,html){
  const root=html?.[0]??html;if(!root?.querySelector||message.isContentVisible===false)return;
  if(message.flags?.pf2e?.context?.type!=='damage-taken')return renderPowerCheck(message,root);
  if(root.querySelector('[data-electricity-receipt]'))return;
  const tags=(message.flags.pf2e.context.options??[]).filter(o=>typeof o==='string'&&o.startsWith(APPLY));
  const assigned=game.user.character,controlled=values(globalThis.canvas?.tokens?.controlled).map(t=>t.actor??t.document?.actor);
  const actors=[...new Map([...controlled,assigned].filter(a=>a?.testUserPermission(game.user,'OWNER')&&values(a.items).some(i=>sourceUuid(i)===S.chain)).map(a=>[a.uuid,a])).values()];
  if(tags.length!==1){
   const electric=message.flags.pf2e.context.options?.some(o=>typeof o==='string'&&o.includes('electricity'));
   if(!actors.length||!electric)return;
  }
  const proof=message.flags?.[ID]?.electricityApplied,nonce=tags[0]?.slice(APPLY.length);
  const target=nonce?await fromUuid(tokenUuid(message.speaker)):null;
  const record=target?.actor?.flags?.[ID]?.electricity?.damage?.[nonce],bound=!!record&&record.receiptUuid===message.uuid&&receiptMatches(message,record);
  const block=root.ownerDocument.createElement('div');block.dataset.electricityReceipt=nonce??'manual';
  if(actors.length&&bound&&proof&&record.electricityAmount>0&&record.status==='confirmed'){
   for(const actor of actors)addButton(block,actors.length===1?'以此实伤使用反应电链':`${actor.name??'当前角色'}：使用反应电链`,event=>continueChain({message,actor,event}));
  }else if(actors.length&&(!bound||!proof)){
   block.textContent='反应电链请手动结算：按受伤者扣除抗免和硬度后的非持续电伤的一半，对一个未被同一效果电伤的敌人造成伤害。';
  }
  if(active()&&bound&&proof?.nonce===nonce){
   if(record.kind==='mixed'&&record.status==='needs-attribution')addButton(block,'确认混合伤害中的实际电击分量',async()=>{
    const total=proof.amount;
    const amount=await globalThis.foundry.applications.api.DialogV2.wait({
     window:{title:'伤害结果 · 实际电击分量'},content:`<p>抗免及硬度后的总伤害为 ${Number(total)}。输入其中非持续电击的实际伤害。</p><input name="amount" required type="number" min="0" max="${Number(total)}" step="1">`,
     buttons:[
      {action:'confirm',label:'确认电击分量',callback:(_event,button)=>button.form.elements.namedItem('amount').valueAsNumber},
      {action:'cancel',label:'取消',type:'button',callback:()=>false}
     ],rejectClose:false
    });
    if(Number.isInteger(amount)&&amount>=0&&amount<=total)await rpc('confirmMixed',{actorUuid:target.actor.uuid,nonce,receiptUuid:message.uuid,amount,confirmed:true});
   });
   if(record.shellReview&&!record.lifecycleDone&&!record.shellDecision){
    const {total,ownCount}=record.shellReview;
    addButton(block,`确认甲壳蓄电（共 ${total} 层，已确认自身威能 ${ownCount} 层）`,async()=>{
     const value=await selectChoice({title:'甲壳蓄电',prompt:'此次电击消除几层蓄电？',choices:[{value:'0',label:'保留蓄电，清除独立带电'},{value:'1',label:'消除一层非自身威能蓄电'}]});
     if(value==='0'||value==='1')await rpc('confirmShell',{actorUuid:target.actor.uuid,nonce,receiptUuid:message.uuid,loss:Number(value)});
    });
   }
  }
  if(bound&&!proof)block.textContent='读不到扣除抗免和硬度后的实际伤害。电击实伤、目标之前的状态和本次新增带电请手动处理。';
  if((block.childElementCount||block.textContent)&&!root.querySelector('[data-electricity-receipt]'))(root.querySelector('.message-content')??root).append(block);
 }
 // On GM world entry and after each encounter ends. A token's source data is read first: asking an
 // unlinked token for its actor builds a synthetic one, which is only wanted
 // where the token carries records of its own.
 async function discardSpentRecords(){
  const recorded=flags=>Object.keys(flags?.[ID]?.electricity?.damage??{}).length>0;
  const actors=values(game.actors).filter(actor=>recorded(actor.flags));
  for(const scene of values(game.scenes))for(const token of values(scene.tokens))if(!token.actorLink&&recorded(token._source?.delta?.flags))actors.push(token.actor);
  for(const actor of actors)if(actor)await ledger.prune(actor).catch(onError);
 }
 function register({Hooks,socket:api}={}){
  // Building the index creates every unlinked Token's Actor, so only the active GM of a world with basic
  // settlement builds it at ready; elsewhere the first electricity damage or GM turn change does.
  // An index read before these hooks existed may be stale.
  socket=api;actorsSeeded=false;actorDocuments.register(Hooks,active()&&worldFeatureEnabled(game,ELECTRICITY_SETTLEMENT_WORLDS)?seedActors:null);receipts.seed();
  for(const method of ['channel','beginDamage','finishDamage','confirmMixed','confirmShell','applyRetributive','candidates','interact','confirmedAction','basicUse'])socket?.register(`electricity:${method}`,async function(payload){try{return {ok:true,value:await dispatch(method,payload,game.users.get(this.socketdata.userId))}}catch(error){return {...failedReply(error),...(method==='confirmedAction'&&error.electricityNotApplied===true?{electricityNotApplied:true}:{})}}});
  Hooks.on('preCreateChatMessage',decorateReceipt);
  Hooks.on('createChatMessage',(message,options,userId)=>{receipts.remember(message);rememberSource(message);capture(message,options,userId);if(active())ledger.check(message).catch(onError)});
  Hooks.on('updateChatMessage',message=>{receipts.remember(message);rememberSource(message)});Hooks.on('deleteChatMessage',message=>{receipts.forget(message);forgetSource(message)});
  Hooks.on('renderChatMessageHTML',(m,html)=>renderReceipt(m,html).catch(onError));
  for(const hook of ['renderItemSheetPF2e','renderEffectSheetPF2e','renderItemSheetV2'])Hooks.on(hook,(app,html)=>{
   const item=app.item??app.document,root=html?.[0]??html;
   if(sourceUuid(item)?.replace('.conditions.Item.','.conditions.')!==S.shocked.replace('.conditions.Item.','.conditions.')||!root?.querySelector||root.querySelector('[data-electricity-shocked]'))return;
   if(item.system?.description?.value?.includes(shockedAttackNote))return;
   const note=root.ownerDocument.createElement('p');note.dataset.electricityShocked='';note.textContent=shockedAttackNote;
   (root.querySelector('[data-tab="description"] .editor, [data-tab="description"]')??root).append(note);
  });
  for(const phase of ['start','end'])Hooks.on(`pf2e.${phase}Turn`,(combatant,combat)=>{if(active())return ledger.expire({combat,combatant,phase,actors:cleanupActors()}).catch(onError)});
  Hooks.on('deleteCombat',combat=>encounterEnded(combat).catch(onError));
  Hooks.on('updateCombat',(combat,changes)=>{if((changes.round===0||changes.round===null)&&!combat.started)encounterEnded(combat).catch(onError)});
  if(active())discardSpentRecords().catch(onError);
 }
 // Startup recovery can settle only the unique current native receipt. There is
 // no retry of applyDamage and no reconstruction from a generic HP update.
 async function maintain(actor){
  if(!active()||!actor)return;
  for(const record of Object.values(electricityState(actor).damage).filter(r=>r.status==='pending'||r.status==='confirmed'&&!r.lifecycleDone)){
   const matches=receipts.values(record.nonce).filter(m=>receiptMatches(m,record));if(matches.length!==1)continue;
   const user=game.users.get(record.userId);if(user&&actor.testUserPermission?.(user,'OWNER'))await ledger.finishDamage({actorUuid:actor.uuid,nonce:record.nonce,receiptUuid:matches[0].uuid},user);
  }
 }
 return {register,maintain,beforeDamage,afterDamage,observeNativeIWR,interceptDamageMessage,interceptCheck,beforeChannel,continueChain,onCommittedChannel,onRefresh,basicUse:(payload,user)=>active()?ledger.basicUse(payload,user??game.user):rpc('basicUse',payload),
  validateSelection:context=>ledger.validateSelection(context),confirmMixed:payload=>rpc('confirmMixed',payload),interact:payload=>rpc('interact',payload),confirmedAction:payload=>rpc('confirmedAction',payload),
  diagnostic:{nativeElectricity:'source-bound native IWR and damage-taken receipt',mixedDamage:'active-GM exact attribution',unsupported:['preexisting untagged damage cards','arbitrary custom attack damage components','unrecorded touches/actions']}};
}
