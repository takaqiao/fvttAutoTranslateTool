import {MODULE_ID as ID} from './rules.mjs';
import {getSourceId} from './native-context.mjs';
import {restrictNativePrivacy} from './manual-native-roll.mjs';
import {UserFacingError} from './errors.mjs';

export const FLAT_CHECK_HELPER='pf2e-flatcheck-helper';
const SURE_STRIKE='Compendium.pf2e.spell-effects.Item.fpGDAz2v5PG0zUSl';
const BLIND_FIGHT='Compendium.pf2e.feats-srd.Item.y2XeMe1F18lIyo59';
const values=collection=>Array.from(collection?.values?.()??collection??[]);
const author=message=>message.author?.id??message.author??message.user?.id??message.user;
const clone=data=>structuredClone(data);
const dieTotal=value=>Number.isInteger(value)&&value>=1&&value<=20;

const patreonAttackFlatChecks=game=>!!game.modules?.get('patreon-v3')?.active&&['attack','all'].includes(game.settings.get('patreon-v3','flatCheck'));
export function assertDualStrikeFlatCheckCompatibility(game){
 if(patreonAttackFlatChecks(game))throw new UserFacingError('Patreon 的攻击平检会重复投骰；本次双击尚未开始，请GM先处理此平检设置冲突。');
}

const BASIC_UNARMED=['xxxxxxFISTxxxxxx','xxPF2ExUNARMEDxx'];
/** Whether an activity outside dual Strikes can resolve this Strike's flat
 * checks first. Utility Buttons evaluates the intent card only when PF2e can
 * resolve its item, and Patreon's own attack flat checks keep the native path. */
export function canPreflightFlatChecks(game,actor,item){
 if(game.modules?.get(FLAT_CHECK_HELPER)?.active!==true||patreonAttackFlatChecks(game))return false;
 return !!item?.id&&(actor.items?.get?.(item.id)!=null||actor.type==='character'&&BASIC_UNARMED.includes(item.id));
}

function nativeExceptions(actor,options,checks){
 const target=checks.target;if(!target||!['concealed','hidden'].includes(target.type))return;
 const items=values(actor.items);
 const sureStrike=items.some(item=>item.type==='effect'&&getSourceId(item)===SURE_STRIKE&&!item.isExpired&&item.rules?.some(rule=>rule.key==='RollTwice'&&!rule.ignored&&rule.keep==='higher'&&rule.selector.includes('attack-roll')&&rule.test(options)));
 const blindFight=items.some(item=>item.type==='feat'&&getSourceId(item)===BLIND_FIGHT)||options.has('feat:blind-fight');
 if(sureStrike||blindFight&&target.type==='concealed'){delete checks.target;return;}
 if(!blindFight)return;
 // Utility's rendered adjustment list loses override/upgrade/downgrade mode.
 // Only signed additions can be replayed against Blind-Fight's lower base DC.
 const adjustments=target.dcAdjustments??[];
 if(adjustments.some(entry=>typeof entry.value!=='string'||!/^[-+]\d+(?:\.\d+)?$/.test(entry.value)))throw new UserFacingError('盲斗的平检 DC 覆盖需要GM裁定；尚未攻击，不能重复投骰。');
 target.baseDc=5;target.finalDc=adjustments.reduce((dc,entry)=>dc+Number(entry.value),5);
}

function passedChecks(checks){
 const required=Object.values(checks);
 if(required.some(check=>!Number.isFinite(check.finalDc)))throw new UserFacingError('平检 DC 尚未确认，需要GM裁定；不能重复投骰。');
 if(required.some(check=>check.finalDc>=21))return false;
 return required.every(check=>{
  if(check.finalDc<=1)return true;
  if(!dieTotal(check.roll))throw new UserFacingError('平检结果尚未保存；不能重复投骰。');
  let total=check.roll;
  if(check.reroll?.keep==='low'||check.reroll?.keep==='high'){
   if(!dieTotal(check.reroll.oldRoll))throw Error('原平检重投记录无效；不能重复投骰。');
   total=check.reroll.keep==='low'?Math.min(total,check.reroll.oldRoll):Math.max(total,check.reroll.oldRoll);
  }
  return total>=check.finalDc;
 });
}

const ATTEMPT_FLAGS={'dual-strike':['dualStrikeAttack','usageMessageId'],'spell-combination':['spellCombinationAttack','activityMessageId']};
/** The attempt index of an activity attack allowed to resolve flat checks first, else null. */
export function automaticFlatCheckIndex(scope,request,messageId){
 const [flag,usage]=ATTEMPT_FLAGS[scope]??[],tag=flag?request?.flags?.[flag]:null;
 return request?.type==='attack'&&!!messageId&&tag?.[usage]===messageId&&[0,1].includes(tag.index)?tag.index:null;
}

const binding=({message,operation,actor,request})=>({activityMessageId:message.id,nonce:operation.nonce,scope:operation.scope,actorUuid:actor.uuid,userId:operation.userId,tokenUuid:request.tokenUuid,targetUuid:request.targetUuid,targetActorUuid:request.targetActorUuid,weaponId:request.weaponId,altUsageType:request.altUsageType??'',map:request.map,index:automaticFlatCheckIndex(operation.scope,request,message.id)});

/** The GM accepts only the saved result of this owner's exact Strike attempt. */
export function verifyDualStrikeFlatCheck({game,receipt,message,operation,actor,request,status}){
 const proof=receipt?.flags?.[ID]?.dualStrikeFlatCheck,expected=binding({message,operation,actor,request}),context=receipt?.flags?.pf2e?.context,checks=receipt?.flags?.[FLAT_CHECK_HELPER]?.flatchecks;
 if(!receipt?.id||game.messages.get(receipt.id)!==receipt||author(receipt)!==operation.userId||receipt.speaker?.actor!==actor.id||proof?.status!==status||Object.entries(expected).some(([key,value])=>proof[key]!==value)||context?.target?.token!==request.targetUuid||context?.target?.actor!==request.targetActorUuid||receipt.flags.pf2e.origin?.actor!==actor.uuid||receipt.blind!==true||!receipt.whisper?.length||values(receipt.whisper).some(id=>!game.users.get(id)?.isGM)||!checks||Array.isArray(checks))throw Error('攻击前平检凭据与本次操作者、来源或目标不符。');
 if(status==='review'){
  if(proof.reason!=='secret-audience'||!Object.values(checks).some(check=>check.secret))throw Error('待裁定平检缺少原始秘密检定来源。');
  return {messageId:receipt.id};
 }
 if(passedChecks(checks)!==(status==='passed'))throw Error('攻击前平检凭据的判定与原结果不符。');
 if(proof.nativeMessageId){
  const native=game.messages.get(proof.nativeMessageId),flat=native?.flags?.[ID]?.dualStrikeFlatCheckRoll,total=native?.rolls?.[0]?.total;
  if(!native||author(native)!==operation.userId||native.flags.pf2e?.context?.type!=='flat-check'||flat?.receiptId!==receipt.id||flat.nonce!==operation.nonce||native.rolls.length!==1||!dieTotal(total)||Object.values(checks).some(check=>check.finalDc>1&&check.finalDc<21&&check.roll!==total))throw Error('攻击前平检的原生投骰凭据无效，不能重复投骰。');
 }
 return {flatchecks:clone(checks),privacy:clone(proof.privacy),messageId:receipt.id};
}

const escape=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function reviewText(proof,checks){
 const rows=Object.entries(checks).map(([key,check])=>{
  const original=dieTotal(check.reroll?.oldRoll)?`，原骰 ${check.reroll.oldRoll}（${check.reroll.keep==='low'?'取低':'取高'}）`:'';
  const roll=dieTotal(check.roll)?`已掷 ${check.roll}${original}`:'没有已保存的骰值';
  return `<li>${escape(check.label??check.type??key)} · DC ${escape(check.finalDc)} · ${roll}</li>`;
 }).join('');
 return `<p>第${proof.index+1}击的秘密平检与活动的受众不相容。请 GM 沿用下列已有骰值，手动裁定此击及后续攻击。</p><ul>${rows}</ul>`;
}

export function canReviewFlatCheck(game,receipt){
 const proof=receipt?.flags?.[ID]?.dualStrikeFlatCheck;
 return !!(game.user?.isGM&&receipt&&game.messages.get(receipt.id)===receipt&&receipt.isContentVisible!==false&&receipt.blind&&receipt.whisper?.includes(game.user.id)&&receipt.whisper.every(id=>game.users.get(id)?.isGM)&&proof?.status==='review'&&proof.reason==='secret-audience'&&Object.hasOwn(ATTEMPT_FLAGS,proof.scope)&&proof.nonce&&proof.activityMessageId&&[0,1].includes(proof.index)&&proof.userId===author(receipt)&&receipt.flags?.[FLAT_CHECK_HELPER]?.flatchecks);
}

function reviewActions(game,receipt){
 const attacker=()=>receipt.actor?.uuid===receipt.flags[ID].dualStrikeFlatCheck.actorUuid?receipt.actor:null;
 const actions=[];
 if(attacker()?.sheet)actions.push({action:'sheet',label:'查看攻击者',callback:()=>{
  if(canReviewFlatCheck(game,receipt))return attacker()?.sheet?.render({force:true});
 }});
 if(receipt.flags[ID].flatCheckManuallySettled!==true)actions.push({action:'settle',label:'标记已手动结清',callback:()=>{
  if(canReviewFlatCheck(game,receipt)&&receipt.flags[ID].flatCheckManuallySettled!==true)return receipt.update({[`flags.${ID}.flatCheckManuallySettled`]:true});
 }});
 return actions;
}

function appendReviewButton(content,{action,label,callback}){
 const button=content.ownerDocument.createElement('button');
 button.type='button';button.dataset.tpaFlatReview=action;button.textContent=label;
 button.addEventListener('click',callback);
 content.append(button);
}

export function addFlatCheckReviewButtons({game,message,root}){
 for(const button of root?.querySelectorAll?.('[data-tpa-flat-review]')??[])button.remove();
 if(!game.user?.isGM||message.isContentVisible===false)return;
 const content=root?.querySelector?.('.message-content');if(!content)return;
 if(canReviewFlatCheck(game,message)){
  for(const action of reviewActions(game,message))appendReviewButton(content,action);
  if(message.flags[ID].flatCheckManuallySettled===true){
   const status=content.ownerDocument.createElement('span');status.dataset.tpaFlatReview='settled';
   status.textContent=`第${message.flags[ID].dualStrikeFlatCheck.index+1}击已手动结清`;content.append(status);
  }
  return;
 }
 for(const op of Object.values(message.flags?.[ID]?.nativeOwnerOperations??{})){
  const receipt=op.result?.status==='resolved'?game.messages.get(op.result.messageId):null;
  if(!canReviewFlatCheck(game,receipt))continue;
  const proof=receipt.flags[ID].dualStrikeFlatCheck;
  if(proof.nonce!==op.nonce||proof.scope!==op.scope||proof.activityMessageId!==message.id||proof.userId!==author(message))continue;
  const label=receipt.flags[ID].flatCheckManuallySettled===true?`第${proof.index+1}击已手动结清 · 查看平检`:`手动接手第${proof.index+1}击平检`;
  appendReviewButton(content,{action:'review',label,callback:()=>{
   if(message.isContentVisible===false||!canReviewFlatCheck(game,receipt))return;
   const buttons=[...reviewActions(game,receipt),{action:'close',label:'关闭',default:true}];
   return globalThis.foundry.applications.api.DialogV2.wait({window:{title:'GM 手动接手平检'},content:reviewText(proof,receipt.flags[FLAT_CHECK_HELPER].flatchecks),buttons,rejectClose:false});
  }});
 }
}

/** Use a real non-roll weapon card so Utility Buttons computes its own checks.
 * All checks preventing this Strike share one native flat die at the highest DC. */
export async function prepareDualStrikeFlatChecks({game,Message,message,operation,actor,strike,token,target,request,options,guard}){
 if(!game.modules?.get(FLAT_CHECK_HELPER)?.active)return null;
 const item=strike.item;
 if(item.type!=='weapon'||typeof item.toMessage!=='function')throw Error('攻击前平检缺少原生武器意图接口，尚未投骰。');
 const raw=await item.toMessage(null,{create:false});guard();
 if(!raw||raw.rolls?.length)throw Error('攻击前平检没有取得无骰武器意图，尚未投骰。');
 const data=raw.toObject(),basePrivacy={messageMode:game.settings?.get?.('core','messageMode')??'public',blind:data.blind===true,whisper:[...data.whisper??[]]};delete data._id;
 // Utility Buttons can auto-roll during Message.create. Resolve the already
 // known audiences before handing it the no-roll weapon card.
 const fixedMode=Message.applyMode({author:game.user.id},basePrivacy.messageMode);
 let minimum;
 try{
  const fixed=restrictNativePrivacy({messageMode:basePrivacy.messageMode,blind:fixedMode.blind===true,whisper:[...fixedMode.whisper??[]]},basePrivacy,game.user.id);
  minimum=restrictNativePrivacy(fixed,request.minimumPrivacy,game.user.id);
 }catch(error){throw Object.assign(error,{code:'DUAL_STRIKE_PREFLIGHT_AUDIENCE'});}
 const rollOptions=new Set([...actor.getRollOptions(strike.domains),...item.getRollOptions('item'),...target.actor.getSelfRollOptions('target'),...strike.options??[],...options,`map:increases:${request.map}`]);
 const distance=token.object.distanceTo(target.object);if(Number.isInteger(distance))rollOptions.add(`target:distance:${distance}`);rollOptions.add('target');
 const proof={...binding({message,operation,actor,request}),status:'pending',privacy:minimum,nativeMessageId:null};
 const title=`第${proof.index+1}击：平检`;
 const whisper=values(game.users).filter(user=>user.isGM).map(user=>user.id);if(!whisper.length)throw Error('没有GM可保存攻击前平检凭据。');
 Object.assign(data,{author:game.user.id,speaker:{...data.speaker,actor:actor.id,scene:token.parent.id,token:token.id},blind:true,whisper,content:`<p>${title}</p>`});
 data.flags={...data.flags,pf2e:{...data.flags?.pf2e,context:{target:{token:target.uuid,actor:target.actor.uuid},options:[...rollOptions]}},[ID]:{usageGenerated:true,dualStrikeFlatCheck:proof},'xdy-pf2e-workbench':{noAutoDamageRoll:true}};
 const receipt=await Message.create(data,{notify:false,scroll:false});guard();
 if(!receipt?.id||game.messages.get(receipt.id)!==receipt)throw Error('攻击前平检凭据没有保存，尚未攻击，不能重复投骰。');
 const checks=clone(receipt.flags?.[FLAT_CHECK_HELPER]?.flatchecks??{});nativeExceptions(actor,rollOptions,checks);
 const required=Object.values(checks);
 if(required.some(check=>!Number.isFinite(check.finalDc)))throw new UserFacingError('平检 DC 尚未确认，需要GM裁定；尚未攻击。');
 const secret=required.some(check=>check.secret),mode=secret?(game.user.isGM?'gm':'blind'):basePrivacy.messageMode;
 const privacyData=Message.applyMode({author:game.user.id},mode);
 try{proof.privacy=restrictNativePrivacy({messageMode:mode,blind:privacyData.blind===true,whisper:[...privacyData.whisper??[]]},minimum,game.user.id);}
 catch(error){
  if(!secret)throw error;
  // Utility may have rolled before revealing this check is secret. Retain its
  // actual results on the GM receipt; no second flat die or Strike is issued.
  proof.status='review';proof.reason='secret-audience';
  const flatchecks={...checks};if(receipt.flags[FLAT_CHECK_HELPER]?.flatchecks?.target&&!Object.hasOwn(checks,'target'))flatchecks['-=target']=null;
  await receipt.update({[`flags.${ID}.dualStrikeFlatCheck`]:proof,[`flags.${FLAT_CHECK_HELPER}.flatchecks`]:flatchecks,content:reviewText(proof,checks)});guard();
  verifyDualStrikeFlatCheck({game,receipt,message,operation,actor,request,status:'review'});
  return {status:'flat-check-review',messageId:receipt.id};
 }
 const needsRoll=required.filter(check=>check.finalDc>1&&check.finalDc<21).sort((a,b)=>b.finalDc-a.finalDc);
 if(!required.some(check=>check.finalDc>=21)&&needsRoll.some(check=>check.roll==null)){
  const existing=needsRoll.find(check=>dieTotal(check.roll));let total=existing?.roll;
  if(existing?.reroll?.keep==='low')total=Math.min(total,existing.reroll.oldRoll);else if(existing?.reroll?.keep==='high')total=Math.max(total,existing.reroll.oldRoll);
  if(total==null){
   if(!game.pf2e?.Check?.roll||!game.pf2e?.CheckModifier)throw Error('攻击前平检缺少原生平检接口，尚未攻击。');
   const dc=needsRoll[0].finalDc,flatOptions=new Set([`${ID}:native-operation:${operation.nonce}`,`${ID}:dual-strike-flat-check:${receipt.id}`,...secret?['secret']:[]]);
   let saved;
   const roll=await game.pf2e.Check.roll(new game.pf2e.CheckModifier('dual-strike-flat-check',{modifiers:[]}),{actor,token,type:'flat-check',title,domains:['flat-check'],options:flatOptions,dc:{value:dc,visible:!secret},target:{actor:target.actor,token:target},skipDialog:true,createMessage:false,messageMode:mode,rollTwice:false,substitutions:[]},null,async(evaluated,_outcome,native)=>{
    guard();if(saved||evaluated?._evaluated!==true||!dieTotal(evaluated.total))throw Error('攻击前平检结果不唯一或无效，不能重复投骰。');
    const flatData=native.toObject();delete flatData._id;flatData.author=game.user.id;
    const privacy=restrictNativePrivacy({messageMode:flatData.flags?.pf2e?.context?.messageMode,blind:flatData.blind===true,whisper:[...flatData.whisper??[]]},proof.privacy,game.user.id);
    flatData.blind=privacy.blind;flatData.whisper=privacy.whisper;flatData.flags.pf2e.context.messageMode=privacy.messageMode;
    flatData.flags={...flatData.flags,[ID]:{usageGenerated:true,dualStrikeFlatCheckRoll:{receiptId:receipt.id,nonce:operation.nonce}}};
    saved=await Message.create(flatData,{notify:false,scroll:false});guard();
    if(!saved?.id||game.messages.get(saved.id)!==saved)throw Error('攻击前的原生平检没有保存，不能重复投骰。');
   });guard();
   if(!roll&&!saved){await receipt.update({[`flags.${ID}.dualStrikeFlatCheck.status`]:'cancelled',content:`<p>${title}已取消</p>`});guard();return {status:'cancelled'};}
   if(!saved||!dieTotal(roll?.total))throw Error('攻击前的原生平检结果未确认，不能重复投骰。');
   total=roll.total;proof.nativeMessageId=saved.id;
   proof.privacy={messageMode:saved.flags.pf2e.context.messageMode,blind:saved.blind===true,whisper:[...saved.whisper??[]]};
  }
  for(const check of needsRoll)if(check.roll==null)check.roll=total;
 }
 const passed=passedChecks(checks);proof.status=passed?'passed':'failed';guard();
 const flatchecks={...checks};
 // Foundry merges flag objects; an omitted target would keep the old check.
 if(receipt.flags[FLAT_CHECK_HELPER]?.flatchecks?.target&&!Object.hasOwn(checks,'target'))flatchecks['-=target']=null;
 await receipt.update({[`flags.${ID}.dualStrikeFlatCheck`]:proof,[`flags.${FLAT_CHECK_HELPER}.flatchecks`]:flatchecks,[`flags.${FLAT_CHECK_HELPER}.revealed`]:true,content:`<p>第${proof.index+1}击：平检${passed?'通过':'未通过'}</p>`});guard();
 const result=verifyDualStrikeFlatCheck({game,receipt,message,operation,actor,request,status:proof.status});
 return {...result,status:passed?'passed':'flat-check-failed'};
}
