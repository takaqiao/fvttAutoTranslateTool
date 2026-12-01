import {MODULE_ID} from './schema.mjs';
import {TREAT_WOUNDS_IMMUNITY,sourceId,values} from '../salubrious-kiss-rules.mjs';
import {canonicalItemSource} from './source-ids.mjs';
import {immunityExpiry,isSuppressedItem} from './capabilities.mjs';
import {UserFacingError} from '../errors.mjs';

const hpOf=actor=>actor?.system?.attributes?.hp;
const focusOf=actor=>actor?.system?.resources?.focus;

function treatmentImmunities(actor){
 return values(actor.items).filter(item=>!isSuppressedItem(item)&&(
  item.flags?.[MODULE_ID]?.salubriousKiss?.kind==='immunity'||canonicalItemSource(sourceId(item))===TREAT_WOUNDS_IMMUNITY));
}

export function currentResults(rows,documents,hpPools,notes) {
 return rows.map(row=>{
  const actor=documents.get(row.actorUUID);
  let hp;
  try{
   const pool=hpPools.discover(actor);
   if(pool.ready&&pool.poolUUID===row.poolUUID){
    const current=hpOf(documents.get(row.poolUUID));
    if(Number.isFinite(current?.value)&&Number.isFinite(current.max)&&Number.isFinite(current.unrecoverable??0))hp=current;
   }
  }catch(error){notes.push(`${row.name} 的生命池读回失败：${error.message??error}。`)}
  const focus=focusOf(actor);
  return {actorUUID:row.actorUUID,name:row.name,poolUUID:row.poolUUID,
   hpBefore:row.poolReady?row.hp.value:null,hpAfter:hp?.value??null,hpMax:hp?.max??row.hp.max,
   hpLimit:hp?Math.max(0,hp.max-(hp.unrecoverable??0)):null,
   focusBefore:row.focus.value,focusAfter:focus?(Number.isFinite(focus.value)&&Number.isFinite(focus.max)?focus.value:null):(row.focus.max?null:0),
   focusMax:focus?.max??row.focus.max};
 });
}

function immunityData(source,immunity,startTime,restId) {
 const data=source.toObject();
 delete data._id;
 data._stats={...data._stats,compendiumSource:TREAT_WOUNDS_IMMUNITY};
 // PF2e sets the start to the current clock when it creates an effect. The
 // native advance will deduct the entire rest from this initial duration.
 data.system.start={value:startTime,initiative:null};
 data.system.duration={value:(immunity.expiresAt-startTime)/60,unit:'minutes',expiry:'turn-start',sustained:false};
 data.system.context={origin:{actor:immunity.healerUUID,token:null,item:null,rollOptions:[]},target:{actor:immunity.actorUUID,token:null},roll:null};
 data.flags={...data.flags,[MODULE_ID]:{...data.flags?.[MODULE_ID],
  salubriousKiss:{kind:'immunity',nonce:restId,startedAt:immunity.startsAt,expiresAt:immunity.expiresAt}}};
 return data;
}

function checkWrite({actor,method,label,args},user) {
 if(actor.isOwner===false||actor.canUserModify?.(user,'update',method==='update'?args[0]:{})===false)throw new UserFacingError(`没有${actor.name}的更新权限。`);
 const send=actor[method];
 if(typeof send!=='function')throw Error(`无法更新${label}。`);
 return send;
}

function independentWorldActor(actor,game,hpPools) {
 if(!['character','npc'].includes(actor.type)||actor.isToken||actor.parent||actor.pack||
    actor.uuid!==`Actor.${actor.id}`||game.actors.get(actor.id)!==actor)return false;
 const pool=hpPools.discover(actor);
 if(!pool.ready||pool.provider!=='native'||pool.poolUUID!==actor.uuid)return false;
 // Toolbelt can forward focus separately from HP in its native _preUpdate hook.
 const share=game.toolbelt?.api?.shareData;
 return !actor.flags?.['pf2e-toolbelt']?.shareData?.data?.master&&
  !share?.getMasterInMemory?.(actor)&&!share?.getSlavesInMemory?.(actor)?.size;
}

async function applyActorBatch(Actor,writes) {
 const updates=writes.map(({actor,args})=>({_id:actor.id,...args[0]}));
 for(const write of writes)write.status='unconfirmed';
 const saved=await Actor.updateDocuments(updates,{render:false});
 const receipts=new Map();
 for(const doc of Array.isArray(saved)?saved:[]){
  receipts.set(doc?.uuid,receipts.has(doc?.uuid)?null:doc);
 }
 // A preUpdateActor hook may refuse one actor while the rest are saved.
 let failure;
 for(const write of writes){
  try{
   write.confirm(receipts.get(write.actor.uuid));
   write.status='confirmed';
  }catch(error){failure??=error}
 }
 if(failure)throw failure;
 if(saved.length!==writes.length)throw new UserFacingError('批量更新返回了计划外的角色，请看一眼角色卡。');
}

export async function applyQuickDocuments({game,plan,rows,documents,hpPools,fromUuid,guard,restId,writes}) {
 const updates=new Map();
 const change=(uuid,path,value)=>{
  const fields=updates.get(uuid)??{};
  if(path in fields&&fields[path]!==value)throw Error('共享生命池的结算结果不一致。');
  fields[path]=value;
  updates.set(uuid,fields);
 };
 const source=plan.immunities.length?await fromUuid(TREAT_WOUNDS_IMMUNITY):null;
 if(plan.immunities.length&&source?.type!=='effect')throw Error('找不到系统的治疗伤势免疫效果。');
 for(const after of plan.actors){
  if(after.hpBefore!==after.hpAfter)change(after.poolUUID,'system.attributes.hp.value',after.hpAfter);
  if(after.focusBefore!==after.focusAfter)change(after.actorUUID,'system.resources.focus.value',after.focusAfter);
 }

 for(const [uuid,changes] of updates){
  const actor=documents.get(uuid);
  if(!actor)throw Error('找不到需要更新的角色。');
  const hp=changes['system.attributes.hp.value'],focus=changes['system.resources.focus.value'];
  const patients=hp===undefined?[]:rows.filter(row=>row.poolUUID===uuid);
  const oldFocus=focus===undefined?null:rows.find(row=>row.actorUUID===uuid).focus;
  const fields=[hp!==undefined&&`HP → ${hp}`,focus!==undefined&&`聚能 → ${focus}`].filter(Boolean);
  writes.push({actor,method:'update',args:[changes,{render:false}],label:`${actor.name} 的${fields.join('、')}`,
   before(){
    // Absolute updates must not overwrite a change made to the same field while Foundry was saving.
    if(patients.length){
     const was=patients[0].hp,now=hpOf(actor);
     if(now?.value!==was.value||now.max!==was.max||(now.unrecoverable??0)!==was.unrecoverable)throw new UserFacingError(`${actor.name} 的 HP 或可恢复上限已变动。`);
     for(const patient of patients){
      const pool=hpPools.discover(documents.get(patient.actorUUID));
      if(!pool.ready||pool.poolUUID!==uuid)throw new UserFacingError(`${patient.name} 的共享生命池已变动。`);
     }
    }
    if(oldFocus){
     const now=focusOf(actor);
     if(now?.value!==oldFocus.value||now.max!==oldFocus.max)throw new UserFacingError(`${actor.name} 的聚能点已变动。`);
    }
   },
   observe:()=>[hp!==undefined&&`当前 HP ${hpOf(actor)?.value??'未知'}`,focus!==undefined&&`当前聚能 ${focusOf(actor)?.value??'未知'}`].filter(Boolean).join('、'),
   confirm(saved){
    if(saved?.uuid!==uuid||(hp!==undefined&&hpOf(saved)?.value!==hp)||(focus!==undefined&&focusOf(saved)?.value!==focus)){
     throw Error(`${actor.name} 的 HP 或聚能更新未得到确认。`);
    }
   }});
 }
 const actorWrites=writes.slice();
 for(const immunity of plan.immunities){
  const actor=documents.get(immunity.actorUUID);
  const data=immunityData(source,immunity,plan.startTime,restId);
  const fromThisRest=item=>item?.flags?.[MODULE_ID]?.salubriousKiss?.nonce===restId;
  writes.push({actor,method:'createEmbeddedDocuments',args:['Item',[data],{render:false}],label:`${actor.name} 的治疗伤势免疫`,
   observe(now){
    const effects=treatmentImmunities(actor),own=effects.find(fromThisRest);
    const active=item=>{
     const expiry=immunityExpiry(item,now);
     return expiry!==null&&expiry>now;
    };
    const state=own?`已见本次免疫${active(own)?'':'，现已过期'}`:'未见本次免疫';
    return effects.some(item=>!fromThisRest(item)&&active(item))?`${state}，角色另有治疗伤势免疫`:state;
   },
   confirm(items){if(items?.length!==1||!fromThisRest(items[0]))throw Error('治疗伤势免疫的写入未得到确认。')}});
 }
 for(const uuid of plan.woundedCleared){
  const actor=documents.get(uuid);
  writes.push({actor,method:'decreaseCondition',args:['wounded',{forceRemove:true}],label:`移除${actor.name}的受伤状态`,
   observe:()=>actor.hasCondition('wounded')?'当前仍受伤':'当前无受伤',
   confirm(){
    if(actor.hasCondition('wounded'))throw new UserFacingError(`${actor.name} 的受伤状态仍在。`);
   }});
 }
 guard();
 for(const write of writes)checkWrite(write,game.user);
 const Actor=game.actors?.documentClass;
 if(actorWrites.length>=2&&typeof Actor?.updateDocuments==='function'&&
    actorWrites.every(({actor})=>independentWorldActor(actor,game,hpPools))){
  for(const write of actorWrites)write.before();
  await applyActorBatch(Actor,actorWrites);
 }
 for(const write of writes){
  if(write.status==='confirmed')continue;
  guard();
  write.before?.();
  const {actor,args}=write;
  const send=checkWrite(write,game.user);
  write.status='unconfirmed';
  const response=await send.apply(actor,args);
  write.confirm(response);
  write.status='confirmed';
 }
}
