import {MODULE_ID} from './rules.mjs';
import {getSourceId,isActiveGM} from './native-context.mjs';
import {classifyNativeShieldBlock} from './reaction-budget.mjs';
import {UserFacingError,failedReply,replyError} from './errors.mjs';

const sourcePrefix=MODULE_ID+':source:',claimPrefix=MODULE_ID+':av-shield-claim:',dynamic=MODULE_ID+':av-dynamic-shield';
const values=collection=>Array.from(collection?.values?.()??collection??[]);
const av=document=>document?.flags?.[MODULE_ID]?.av;
const records=actor=>av(actor)?.shieldClaims??{};
const author=message=>message?.author?.id??message?.user?.id??message?.user;
const receiptFields=['actorUuid','tokenUuid','effectUuid','effectId','messageId','rollIndex','nonce'];
const receiptOf=r=>Object.fromEntries(receiptFields.map(k=>[k,r[k]]));
const newNonce=()=>globalThis.foundry?.utils?.randomID?.(24)??crypto.randomUUID();
const closed=r=>r.state==='done'||r.state==='no-block';
const optionsOf=message=>message?.flags?.pf2e?.context?.options??[];
const markers=(options,prefix)=>Array.from(options).filter(o=>typeof o==='string'&&o.startsWith(prefix));
const canRead=(message,user)=>!!message&&!!user&&(user.isGM||!message.blind&&(!message.whisper?.length||message.whisper.includes(user.id)||author(message)===user.id));

function targetsOf(message){
 const pf=message?.flags?.pf2e,targets=[pf?.context?.target,pf?.target].filter(Boolean);
 return {targets,tokens:message?.flags?.['pf2e-toolbelt']?.targetHelper?.targets??[]};
}
function sceneToken(game,uuid){
 const match=typeof uuid==='string'&&/^Scene\.([^.]+)\.Token\.([^.]+)(?:\.Actor\.[^.]+)?$/.exec(uuid);
 return match?game.scenes?.get(match[1])?.tokens?.get(match[2]):null;
}
function boundSource(message,r){
 const roll=message?.rolls?.[r.rollIndex];
 if(!message?.isDamageRoll||message.id!==r.messageId||!Number.isInteger(r.rollIndex)||!Number.isFinite(roll?.total)||roll.total<=0)return false;
 const {targets,tokens}=targetsOf(message);
 if(targets.some(t=>t.actor&&t.actor!==r.actorUuid||t.token&&t.token!==r.tokenUuid)||tokens.length&&!tokens.includes(r.tokenUuid))return false;
 return targets.some(t=>t.actor===r.actorUuid||t.token===r.tokenUuid)||tokens.includes(r.tokenUuid);
}
async function sourceSignature(message,index){
 const roll=message.rolls[index],pf=message.flags?.pf2e;
 const data=JSON.stringify([author(message),message.speaker,pf?.origin,pf?.strike,pf?.context?.type,targetsOf(message),roll.toJSON?.()??[roll.total,roll.formula,roll.instances?.map(i=>[i.type,i.total])]]);
 const bytes=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(data));
 return Array.from(new Uint8Array(bytes),x=>x.toString(16).padStart(2,'0')).join('');
}
function originalShield(actor,r){
 const effect=actor.items.get(r.effectId),data=av(effect);
 return effect?.uuid===r.effectUuid&&data?.kind==='shield'&&(!r.castMessageId||data.castMessageId===r.castMessageId)?effect:null;
}
function legacyRecord(actor,effect){
 const data=av(effect),r=data?.claim;
 if(data?.kind!=='shield'||!r||!['claimed','uncertain','done'].includes(r.state)||!/^[\w-]{8,80}$/.test(r.nonce)||r.actorUuid!==actor.uuid||r.effectUuid!==effect.uuid||r.effectId!==effect.id||!r.messageId||!r.userId||!Number.isInteger(r.rollIndex))return null;
 // The old "done" flag preceded both immunity creation and shield removal.
 return {...receiptOf(r),userId:r.userId,castMessageId:data.castMessageId??null,startedAt:null,legacy:true,state:'uncertain'};
}
function immunityEnd(item){
 const data=av(item),start=item.system?.start?.value,duration=item.system?.duration;
 if(Number.isFinite(data?.expiresAt))return data.expiresAt;
 if(Number.isFinite(start)&&duration?.unit==='minutes'&&Number.isFinite(duration.value))return start+duration.value*60;
 return null;
}

export function createAvShieldSettlement({game,fromUuid,queue,loadEffect,immunitySource,timingExpired,getRollContext}){
 const inFlight=new Set();
 let socket,report=console.error;
 const now=()=>game.time.worldTime;
 const gm=()=>{if(!isActiveGM(game))throw Error('动态护盾需要当前主 GM 结算。')};
 const owner=(actor,user)=>{gm();if(!user||!actor?.testUserPermission?.(user,'OWNER'))throw new UserFacingError('没有此护盾所属角色的所有者权限。')};
 function refresh(id){
  const source=game.messages.get(id);
  if(isActiveGM(game)&&source&&source.isContentVisible!==false)Promise.resolve(globalThis.ui?.chat?.updateMessage?.(source,{notify:false})).catch(report);
 }
 async function save(actor,r){
  gm();
  const update={[`flags.${MODULE_ID}.av.shieldClaims.${r.nonce}`]:r};
  if(!records(actor)[r.nonce]){
   for(const old of Object.values(records(actor)).filter(closed).slice(0,-24))update[`flags.${MODULE_ID}.av.shieldClaims.-=${old.nonce}`]=null;
  }
  await actor.update(update);
  refresh(r.messageId);
  return r;
 }
 async function preserveLegacyClaim(actor,effect){
  const r=legacyRecord(actor,effect);
  if(r&&!records(actor)[r.nonce])await save(actor,r);
 }
 function assertCanCast(actor){
  if(Object.values(records(actor)).some(r=>r.state==='blocked'&&r.startedAt+600>now()))throw new UserFacingError('动态护盾已经格挡，10 分钟内无法再施放。');
 }
 async function claimShield(payload,user){
  gm();const actor=await fromUuid(payload.actorUuid);owner(actor,user);
  return queue.run(actor.uuid,async()=>{
   const token=await fromUuid(payload.tokenUuid),source=game.messages.get(payload.messageId),effect=originalShield(actor,payload);
   owner(actor,user);
   if(token?.documentName!=='Token'||token.actor?.uuid!==actor.uuid||!canRead(source,user)||!boundSource(source,payload))throw Error('动态护盾的原伤害卡、掷骰或目标 Token 不匹配。');
   const shield=actor.attributes?.shield;
   if(!effect||effect.isExpired||timingExpired(game,av(effect).timing)||shield?.itemId!==effect.id||!shield.raised||shield.broken||shield.destroyed)throw new UserFacingError('这面动态护盾已经失效，本次格挡待 GM 确认。');
   await preserveLegacyClaim(actor,effect);
   if(Object.values(records(actor)).some(r=>!closed(r)&&r.effectUuid===effect.uuid))throw new UserFacingError('这面动态护盾已经用于格挡，待 GM 在伤害卡上确认。');
   const signature=await sourceSignature(source,payload.rollIndex),nonce=payload.nonce??newNonce();
   if(!/^[A-Za-z0-9-]{8,80}$/.test(nonce)||records(actor)[nonce])throw Error('动态护盾认领编号无效或已使用。');
   const r={...receiptOf({...payload,nonce}),userId:user.id,castMessageId:av(effect).castMessageId??null,claimedAt:now(),startedAt:null,signature,state:'pending'};
   await save(actor,r);return receiptOf(r);
  });
 }
 function evidence(actor,r,token){
  const sourceOption=sourcePrefix+r.messageId+':'+r.rollIndex;
  const matches=values(game.messages).filter(message=>{
   const pf=message.flags?.pf2e,opts=optionsOf(message);
   if(message.isContentVisible===false||pf?.context?.type!=='damage-taken'||!Array.isArray(opts)||author(message)!==r.userId||message.speaker?.actor!==actor.id||
      `Scene.${message.speaker?.scene}.Token.${message.speaker?.token}`!==r.tokenUuid||pf.appliedDamage?.uuid&&pf.appliedDamage.uuid!==actor.uuid)return false;
   const claims=markers(opts,claimPrefix),sources=markers(opts,sourcePrefix);
   return opts.includes(dynamic)&&sources.length===1&&sources[0]===sourceOption&&(r.legacy?!claims.length:claims.length===1&&claims[0]===claimPrefix+r.nonce);
  });
  if(matches.length!==1)return {blocked:null,damage:null,ambiguous:matches.length>1};
  const [message]=matches,pf=message.flags.pf2e,applied=pf.appliedDamage,budget=markers(optionsOf(message),MODULE_ID+':native-shield:');
  let blocked=token&&budget.length<=1?classifyNativeShieldBlock(message,{game,token,shieldId:r.effectId,nativeBlockNonce:budget[0]?.slice((MODULE_ID+':native-shield:').length)??null}):null;
  // Full absorption has no shield id in PF2e. Once the original shield has gone,
  // its localized result is a useful clue, but cannot distinguish a replacement.
  if(blocked===true&&!applied?.shield&&!message.flags?.[MODULE_ID]?.shieldBlock&&actor.attributes?.shield?.itemId!==r.effectId)blocked=null;
  const changes=applied?.updates?.filter(u=>['system.attributes.hp.value','system.attributes.hp.temp','system.attributes.hp.sp.value'].includes(u.path));
  const damage=changes?.every(u=>Number.isFinite(u.value))?changes.reduce((sum,u)=>sum+u.value,0):!applied&&blocked!==null?0:null;
  const time=message.flags?.[MODULE_ID]?.avShieldWorldTime;
  const blockedAt=!r.legacy&&Number.isFinite(time)&&time>=r.claimedAt&&time<=now()?time:null;
  return {blocked:applied?.isReverted?null:blocked,damage,blockedAt,reverted:applied?.isReverted===true};
 }
 function currentImmunities(actor){
  return values(actor.items).filter(i=>!i.isExpired&&(av(i)?.kind==='shield-immunity'||getSourceId(i)===immunitySource)&&
   (immunityEnd(i)===null||immunityEnd(i)>now()));
 }
 function immunityFor(actor,r){
  return currentImmunities(actor).find(i=>av(i)?.shieldClaim===r.nonce||Number.isFinite(r.startedAt)&&immunityEnd(i)>=r.startedAt+600);
 }
 async function settleBlocked(actor,r){
  const expiresAt=r.startedAt+600;
  if(!r.immunityDone){
   if(expiresAt>now()&&!immunityFor(actor,r)){
    const data=await loadEffect(immunitySource);gm();
    const start=now();
    if(expiresAt>start){
     // PF2e resets an owned effect's start in _preCreate, including on a late GM recovery.
     data.system.duration={value:(expiresAt-start)/60,unit:'minutes',expiry:null,sustained:false};data.system.start={value:start,initiative:null};
     data.flags={...data.flags,[MODULE_ID]:{...data.flags?.[MODULE_ID],av:{kind:'shield-immunity',key:'shield-immunity',expiresAt,shieldClaim:r.nonce}}};
     const [item]=await actor.createEmbeddedDocuments('Item',[data]);if(!item)throw new UserFacingError('未创建动态护盾免疫，待 GM 在伤害卡上确认。');
    }
   }
   r=await save(actor,{...r,immunityDone:true});
  }
  const effect=originalShield(actor,r);
  if(effect){gm();await actor.deleteEmbeddedDocuments('Item',[effect.id]);if(originalShield(actor,r))throw new UserFacingError('动态护盾仍在，待 GM 在伤害卡上确认。');}
  await save(actor,{...r,state:'done'});
 }
 async function unchanged(source,r){
  return boundSource(source,r)&&(!r.signature||await sourceSignature(source,r.rollIndex)===r.signature);
 }
 async function completeShield({receipt},user){
  gm();const actor=await fromUuid(receipt.actorUuid);owner(actor,user);
  await queue.run(actor.uuid,async()=>{
   owner(actor,user);
   const r=records(actor)[receipt.nonce];
   if(!r||closed(r)||r.userId!==user.id||!receiptFields.every(k=>r[k]===receipt[k]))return;
   const source=game.messages.get(r.messageId),token=await fromUuid(r.tokenUuid);
   if(r.state==='blocked')return settleBlocked(actor,r);
   if(!token||token.actor?.uuid!==actor.uuid||!canRead(source,user)||!await unchanged(source,r))return save(actor,{...r,state:'uncertain'});
   const proof=evidence(actor,r,token);
   if(!r.legacy&&proof.blocked===true&&Number.isFinite(proof.blockedAt))return settleBlocked(actor,await save(actor,{...r,state:'blocked',startedAt:proof.blockedAt}));
   await save(actor,{...r,state:!r.legacy&&proof.blocked===false?'no-block':'uncertain'});
  });
 }
 async function rpc(method,payload){
  if(isActiveGM(game))return (method==='av-shield-claim'?claimShield:completeShield)(payload,game.user);
  if(!socket||!game.users.activeGM)throw new UserFacingError('动态护盾格挡需要在线主 GM。');
  const response=await socket.executeAsUser(method,game.users.activeGM.id,payload);
  if(!response?.ok)throw replyError(response,'动态护盾格挡未完成。');
  return response.value;
 }
 async function beforeDamage(actor,params){
  const effect=actor.items?.get(actor.attributes?.shield?.itemId);
  if(av(effect)?.kind!=='shield'||!params.shieldBlockRequest||params.final)return {params};
  const {damage}=params,options=Array.from(params.rollOptions??[]),sources=markers(options,sourcePrefix),token=params.token?.document??params.token;
  const match=sources.length===1&&/^([^:]+):(0|[1-9]\d*)$/.exec(sources[0].slice(sourcePrefix.length));
  if(!match||!token?.uuid||!Number.isFinite(damage?.total)||damage.total<=0||markers(options,claimPrefix).length)throw new UserFacingError('动态护盾需要伤害卡与目标 Token。');
  const [,messageId,index]=match,rollIndex=Number(index),tracked=getRollContext?.(damage);
  if(tracked?tracked.messageId!==messageId||tracked.rollIndex!==rollIndex:game.messages.get(messageId)?.rolls?.[rollIndex]!==damage)throw Error('动态护盾的伤害掷骰与原卡不匹配。');
  const physical=damage.instances?.length&&damage.instances.every(i=>['bludgeoning','piercing','slashing','bleed'].includes(i.type));
  if(!physical&&!params.item?.isMagical&&!options.some(o=>/^(?:(?:origin:)?item:)?(?:trait:)?(?:magical|arcane|divine|occult|primal)$/.test(o)))throw new UserFacingError('动态护盾只可格挡物理伤害或魔法效果。');
  const nonce=newNonce();inFlight.add(nonce);
  try{
   const receipt=await rpc('av-shield-claim',{actorUuid:actor.uuid,tokenUuid:token.uuid,effectUuid:effect.uuid,effectId:effect.id,messageId,rollIndex,nonce});
   return {params:{...params,rollOptions:new Set([...options,dynamic,claimPrefix+receipt.nonce])},receipt};
  }catch(error){inFlight.delete(nonce);throw error;}
 }
 async function afterDamage(receipt){
  if(receipt){inFlight.delete(receipt.nonce);await rpc('av-shield-complete',{receipt});}
 }

 async function requireStopped(r){
  if(r.state!=='pending')return;
  const user=game.users.get(r.userId);
  if(!user||user.active===false)return;
  if(user.id===game.user.id){
   if(inFlight.has(r.nonce))throw new UserFacingError('格挡仍在此客户端进行，请等本次操作结束。');
   return;
  }
  let live,timer;
  try{
   live=await Promise.race([socket?.executeAsUser('av-shield-in-flight',user.id,r.nonce),new Promise(resolve=>{timer=setTimeout(resolve,3000);})]);
  }catch{/* An unreachable online client cannot attest that its native call has ended. */}
  finally{clearTimeout(timer);}
  if(live!==false)throw new UserFacingError(live===true?'原操作者仍在结算本次格挡，请待其完成。':'无法确认之前的操作是否结束，请等操作的人结束操作或断线后再试。');
 }

 async function review(source,actorUuid,nonce,action,remaining){
  gm();const actor=await fromUuid(actorUuid);if(!actor)throw new UserFacingError('找不到原动态护盾的角色。');
  return queue.run(actor.uuid,async()=>{
   gm();let r=records(actor)[nonce];
   if(!r){
    const legacy=values(actor.items).map(i=>legacyRecord(actor,i)).find(entry=>entry?.nonce===nonce);
    if(legacy&&legacy.messageId===source.id)r=await save(actor,legacy);
   }
   if(!r||closed(r))return;
   if(game.messages.get(source.id)!==source||source.id!==r.messageId||source.isContentVisible===false)throw new UserFacingError('伤害卡或目标已经改变，待 GM 确认。');
   await requireStopped(r);gm();
   if(game.messages.get(source.id)!==source||source.isContentVisible===false||!await unchanged(source,r))throw new UserFacingError('伤害卡或目标已经改变，待 GM 确认。');
   if(r.state==='blocked'){if(action==='finish')return settleBlocked(actor,r);return;}
   const token=await fromUuid(r.tokenUuid),proof=evidence(actor,r,token?.actor?.uuid===actor.uuid?token:null);
   if(action==='no-block'){
    if(proof.blocked===true)throw new UserFacingError('伤害结果显示已格挡。');
    return save(actor,{...r,state:'no-block'});
   }
   if(action!=='blocked'||proof.blocked===false)throw new UserFacingError('实际是否格挡待 GM 确认。');
   let startedAt=r.startedAt??proof.blockedAt;
   if(!Number.isFinite(startedAt)){
    if(!Number.isInteger(remaining)||remaining<0||remaining>600)throw new UserFacingError('请填写原 10 分钟免疫还剩几秒（0 至 600）。');
    startedAt=now()+remaining-600;
   }
   return settleBlocked(actor,await save(actor,{...r,state:'blocked',startedAt}));
  });
 }
 async function render(source,html){
  const root=html?.[0]??html;
  if(!isActiveGM(game)||!source?.isDamageRoll||source.isContentVisible===false||!root?.ownerDocument)return;
  const {targets,tokens}=targetsOf(source),actors=new Map();
  for(const uuid of [...targets.flatMap(t=>[t.actor,t.token]),...tokens]){
   if(typeof uuid!=='string')continue;
   const actor=uuid.startsWith('Actor.')?game.actors?.get(uuid.slice(6)):sceneToken(game,uuid)?.actor;
   if(actor)actors.set(actor.uuid,actor);
  }
  for(const actor of actors.values()){
   const entries={...records(actor)},legacy=legacyRecord(actor,actor.items.get(actor.attributes?.shield?.itemId));
   if(legacy&&!entries[legacy.nonce])entries[legacy.nonce]=legacy;
   for(const r of Object.values(entries).filter(r=>r.messageId===source.id)){
    const token=sceneToken(game,r.tokenUuid);
    if(!isActiveGM(game)||source.isContentVisible===false||root.querySelector(`[data-av-shield-claim="${r.nonce}"]`))continue;
    const doc=root.ownerDocument,panel=doc.createElement('section');panel.dataset.avShieldClaim=r.nonce;
    const proof=evidence(actor,r,token?.actor?.uuid===actor.uuid?token:null),effect=originalShield(actor,r);
    const immune=currentImmunities(actor),immunity=immune.length?'已生效'+(Number.isFinite(immunityEnd(immune[0]))?'（剩余 '+Math.ceil(immunityEnd(immune[0])-now())+' 秒）':''):Number.isFinite(r.startedAt)&&now()>=r.startedAt+600?'原期限已过':'未生效';
    const state=r.state==='no-block'?'未格挡':r.state==='done'?'格挡已结清':r.state==='blocked'?'格挡已确认，后续待补齐':r.state==='pending'?'处理中，操作结束后待 GM 确认':proof.blocked===true?'伤害结果显示已格挡':proof.blocked===false?'伤害结果显示未格挡':'格挡待 GM 确认';
    const hp=proof.ambiguous?'有多张匹配结果':proof.damage===null?'未取得确定数值':String(proof.damage)+(proof.reverted?'（已撤销）':'');
    const summary=doc.createElement('p');summary.textContent=`动态护盾 · ${actor.name} · 第 ${r.rollIndex+1} 次掷骰：${state}。实际生命、临时生命及耐力合计损失：${hp}。原盾${effect?(effect.isExpired?'已到期':'仍在'):'已离场'}；免疫${immunity}。`;panel.append(summary);
    (root.querySelector('.message-content')??root).append(panel);
    if(!closed(r)&&await unchanged(source,r)){
     let input;
     if(!Number.isFinite(r.startedAt??proof.blockedAt)&&proof.blocked!==false){
      const label=doc.createElement('label');label.textContent='若已格挡，原免疫还剩几秒（已过期填 0）';
      input=doc.createElement('input');input.type='number';input.min='0';input.max='600';input.step='1';label.append(input);panel.append(label);
     }
     const add=(action,label)=>{
      const button=doc.createElement('button');button.type='button';button.textContent=label;
      button.addEventListener('click',async event=>{
       event.preventDefault();button.disabled=true;
       try{await review(source,actor.uuid,r.nonce,action,input?.valueAsNumber);}catch(error){report(error);}finally{button.disabled=false;refresh(source.id);}
      });panel.append(button);
     };
     if(r.state==='blocked')add('finish','补齐免疫并收回原盾');
     else{
      if(proof.blocked!==false)add('blocked','确认原操作已结束且确实格挡，结清护盾');
      if(proof.blocked!==true)add('no-block','确认原操作已结束且未格挡，释放认领');
     }
    }
   }
  }
 }
 function register({Hooks,socket:api,onError=console.error}){
  socket=api;report=onError;
  for(const [method,fn]of [['av-shield-claim',claimShield],['av-shield-complete',completeShield]])socket?.register(method,async function(payload){
   try{return {ok:true,value:await fn(payload,game.users.get(this.socketdata.userId))};}catch(error){return failedReply(error);}
  });
  socket?.register('av-shield-in-flight',function(nonce){
   if(this.socketdata.userId!==game.users.activeGM?.id)throw Error('仅当前主 GM 可核对在途的格挡。');
   return inFlight.has(nonce);
  });
  function stamp(message){
   const opts=optionsOf(message),claims=markers(opts,claimPrefix);
   if(message.flags?.pf2e?.context?.type==='damage-taken'&&claims.length===1&&inFlight.has(claims[0].slice(claimPrefix.length)))
    message.updateSource({[`flags.${MODULE_ID}.avShieldWorldTime`]:now()});
  }
  const redraw=message=>{
   if(!isActiveGM(game)||message.flags?.pf2e?.context?.type!=='damage-taken')return;
   const opts=optionsOf(message),sources=markers(opts,sourcePrefix);
   if(opts.includes(dynamic)&&sources.length===1)refresh(sources[0].slice(sourcePrefix.length).split(':')[0]);
  };
  const hooks=[['renderChatMessageHTML',(m,h)=>render(m,h).catch(report)],['preCreateChatMessage',stamp],['createChatMessage',redraw],['updateChatMessage',redraw],['deleteChatMessage',redraw]];
  const ids=hooks.map(([name,fn])=>[name,Hooks.on(name,fn)]);return ()=>{for(const [name,id]of ids)Hooks.off(name,id);};
 }
 return {beforeDamage,afterDamage,register,review,preserveLegacyClaim,assertCanCast};
}
