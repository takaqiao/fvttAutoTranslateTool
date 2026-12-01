import {MODULE_ID} from './rules.mjs';
import {SerialActions,requireOwner} from './runtime.mjs';
import {getSourceId,isActiveGM,resolveMessageTargets} from './native-context.mjs';
import {isActualUseMessage} from './usage-events.mjs';
import {BOB2_AUTOMATION_WORLDS} from './world-gates.mjs';
import {recharge,rechargeRecorded} from './spellstrike-charge.mjs';
import {UserFacingError} from './errors.mjs';

export const MAGUS_ANALYSIS_SOURCE='Compendium.pf2e.feats-srd.Item.0yPbPVEESwB6Bdfw';
const spellstrikeSource='Compendium.pf2e.actionspf2e.Item.QDW9H8XLIjuW2fE4';
const values=value=>Array.from(value?.values?.()??value??[]),own=document=>document?.flags?.[MODULE_ID]??{};
const active=item=>item&&!item.suppressed&&!item.isSuppressed&&!item.system?.suppressed;
const summary='法术打击已充能；目标临时免疫魔战士分析1日。';

// The Recall Knowledge check itself is rolled with Workbench or PF2e HUD; using
// the action is enough to recharge Spellstrike and start the target's immunity.
export function createMagusAnalysis({game,fromUuid=globalThis.fromUuid}={}){
 const queue=new SerialActions();
 const resolveAction=item=>BOB2_AUTOMATION_WORLDS.has(game.world?.id)&&active(item)&&item.type==='feat'&&getSourceId(item)===MAGUS_ANALYSIS_SOURCE?'magus-analysis':null;
 const save=(message,state)=>message.update({[`flags.${MODULE_ID}.magusAnalysis`]:state});
 function authorize({actor,item,message,user,action}){
  if(!isActiveGM(game))throw Error('魔战士分析必须由当前主GM结算。');
  requireOwner(actor,user);
  if(game.users.get(user.id)!==user||game.messages.get(message.id)!==message||message.author?.id!==user.id||message.actor?.uuid!==actor.uuid||item.actor!==actor||actor.items.get(item.id)!==item||resolveAction(item)!==action)throw Error('魔战士分析的原始使用来源不匹配。');
  if(!isActualUseMessage(message))throw new UserFacingError('请使用魔战士分析；展示聊天卡不会触发联动。');
  if(!values(actor.items).some(feature=>active(feature)&&feature.type==='action'&&getSourceId(feature)===spellstrikeSource))throw new UserFacingError('魔战士分析需要法术打击。');
 }
 async function executeUsage(ctx){
  authorize(ctx);
  const {actor,item,message,user}=ctx;
  if(own(message).magusAnalysis?.status==='done')return summary;
  const targets=await resolveMessageTargets(message,{fromUuid});
  if(targets.length!==1)throw new UserFacingError('请为魔战士分析选定一个目标。');
  const target=targets[0],targetActor=target.actor;
  return queue.run(targetActor.uuid,async()=>{
   authorize(ctx);
   if(own(message).magusAnalysis?.status==='done')return summary;
   const assertLive=async()=>{
    authorize(ctx);
    if(await fromUuid(target.uuid)!==target||target.actor!==targetActor)throw new UserFacingError('魔战士分析的目标已经改变。');
   };
   await assertLive();
   const saved=own(message).magusAnalysis;
   if(saved&&(saved.actorUuid!==actor.uuid||saved.itemUuid!==item.uuid||saved.userId!==user.id||saved.targetUuid!==target.uuid||saved.targetActorUuid!==targetActor.uuid))throw Error('魔战士分析保存的使用来源不匹配。');
   if(!saved&&own(targetActor).magusAnalysisImmunity?.until>game.time.worldTime)throw new UserFacingError('该目标仍临时免疫魔战士分析。');
   const state={status:'used',messageId:message.id,actorUuid:actor.uuid,itemUuid:item.uuid,userId:user.id,targetUuid:target.uuid,targetActorUuid:targetActor.uuid,attemptedAt:saved?.attemptedAt??game.time.worldTime};
   if(saved?.attemptedAt!==state.attemptedAt)await save(message,state);
   const immunity=own(targetActor).magusAnalysisImmunity;
   if(immunity?.messageId!==message.id)await targetActor.update({[`flags.${MODULE_ID}.magusAnalysisImmunity`]:{until:state.attemptedAt+86400,messageId:message.id,actorUuid:actor.uuid}});
   await assertLive();
   const savedImmunity=own(targetActor).magusAnalysisImmunity;
   if(savedImmunity?.messageId!==message.id||savedImmunity.actorUuid!==actor.uuid||savedImmunity.until!==state.attemptedAt+86400)throw new UserFacingError('魔战士分析的目标免疫未保存，请重新使用本卡。');
   await recharge(actor);
   await assertLive();
   if(!rechargeRecorded(actor))throw new UserFacingError('魔战士分析的法术打击充能未保存，请重新使用本卡。');
   await save(message,{...state,status:'done'});
   return summary;
  });
 }
 return {resolveAction,requiresActualUse:(_item,action)=>action==='magus-analysis',executeUsage};
}
