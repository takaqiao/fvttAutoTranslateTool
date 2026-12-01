import {MODULE_ID} from './rules.mjs';
import {getSourceId,isCurrentSceneToken,publicTargetName} from './native-context.mjs';
import {isSuppressedItem} from './exploration/capabilities.mjs';
import {UserFacingError} from './errors.mjs';

export function originalFeatCardActor(game,message,source,progressKey){
 const pf=message.flags?.pf2e,origin=pf?.origin;
 if(origin?.type!=='feat'||pf.context||message.isRoll||message.isContentVisible===false||message.author?.id!==game.user.id)return null;
 const actor=message.actor;
 if(actor?.type!=='character'||origin.actor!==actor.uuid||message.speaker?.actor!==actor.id||typeof origin.uuid!=='string')return null;
 const feat=actor.items.get(origin.uuid.split('.').at(-1));
 if(feat?.type!=='feat'||feat.uuid!==origin.uuid||getSourceId(feat)!==source||!actor.testUserPermission(game.user,'OWNER'))return null;
 if(!isSuppressedItem(feat))return actor;
 const flags=message.flags?.[MODULE_ID];
 return progressKey&&(flags?.[progressKey]||Object.keys(flags?.[progressKey+'Claims']??{}).length)?actor:null;
}

export function selectedTargetList(names){
 const list=document.createElement('ol');
 for(const name of names){const li=document.createElement('li');li.textContent=name;list.append(li);}
 return list.outerHTML;
}

export const selectedEnemyName=(game,token)=>!game.user.isGM&&(token.hidden||token.object?.isVisible===false)?'目标':publicTargetName(token,{game});

export function readyMeleeStrikes(actor){
 const strikes=new Map();
 for(const base of actor.system.actions){
  for(const strike of [base,...base.altUsages??[]]){
   const item=strike.item;
   if(strike.type==='strike'&&strike.ready&&strike.canAttack!==false&&item?.type==='weapon'&&item.actor?.uuid===actor.uuid&&item.quantity!==0&&item.isMelee&&!item.isRanged&&typeof strike.variants?.[0]?.roll==='function')strikes.set(`${item.uuid}#${item.altUsageType??'base'}`,strike);
  }
 }
 return strikes;
}

export function checkMeleeTargets({game,canvas,message,actor,origin},targets,source,ability){
 if(game.messages.get(message.id)!==message||originalFeatCardActor(game,message,source)!==actor||actor.canAct===false||actor.isDead)throw new UserFacingError('专长卡、角色所有权或行动能力已改变。');
 // Character Strike passes only its actor to PF2e RollContext, which prefers the first controlled linked token.
 const linked=actor.getActiveTokens(true,true),nativeOrigin=linked.find(t=>t.object?.controlled)??linked[0];
 if(!isCurrentSceneToken(origin,game)||origin.parent!==canvas?.scene||origin.parent.id!==message.speaker.scene||origin.actor!==actor||nativeOrigin!==origin)throw new UserFacingError(`请控制专长卡上发起者的 Token，再使用${ability}。`);
 if(!targets.length)throw new UserFacingError('请用 T 选定所选武器触及内的敌人。');
 for(const {token,defender} of targets){
  if(!isCurrentSceneToken(token,game)||token.parent!==origin.parent||token.actor!==defender||!defender.isOfType('creature')||
   defender===actor||defender.isDead||actor.alliance&&actor.alliance===defender.alliance)throw new UserFacingError('每个目标都必须是同场景内的敌人。');
 }
}

// Each requester appends its own field. A stale window must see earlier claims even before the first roll is saved.
export async function claimFeatCard(game,message,key,runId,manual){
 const flag=`flags.${MODULE_ID}.${key}`,claimKey=key+'Claims',claimFlag=`flags.${MODULE_ID}.${claimKey}`,ownClaim=`${claimFlag}.${runId}`;
 await message.update({[ownClaim]:true});
 try{
  const cls=game.messages.documentClass;
  const rows=await cls.database.get(cls,{query:{_id:message.id},index:true,indexFields:['_id',claimFlag,flag]},game.user);
  const saved=rows[0],flags=saved?.flags?.[MODULE_ID],claims=flags?.[claimKey]??{};
  if(rows.length!==1||saved._id!==message.id||flags?.[key]||Object.keys(claims).length!==1||claims[runId]!==true)throw new UserFacingError(manual);
 }catch(error){
  await message.update({[ownClaim]:'review'});
  throw new UserFacingError(manual,{cause:error});
 }
}
