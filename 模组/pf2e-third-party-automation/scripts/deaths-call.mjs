import {MODULE_ID as ID} from './rules.mjs';
import {getSourceId,isActiveGM,showNativeChoice} from './native-context.mjs';
import {SerialActions} from './runtime.mjs';
import {BOB2_AUTOMATION_WORLDS} from './world-gates.mjs';
import {UserFacingError} from './errors.mjs';
import {unlinkedTokenActors,deltaOrBase} from './actor-state-index.mjs';

export const DEATHS_CALL_SOURCE='Compendium.pf2e.spells-srd.Item.HG4afO9EOGEU9bZN';
const KEY='deathsCall',INPUT='deathsCallInput';
const values=collection=>Array.from(collection?.values?.()??collection??[]);
const copy=value=>structuredClone(value);
const author=message=>message?.author?.id??message?.user?.id??message?.user;
const demand=(condition,text)=>{if(!condition)throw new UserFacingError(`斩杀号令：${text}`);};
const eligible=actor=>['character','npc','familiar'].includes(actor?.type)&&['living','undead'].includes(actor.modeOfBeing);
const hpSource=actor=>actor.system.attributes.hp.tempSource??actor.system.attributes.hp.tempsource;

/** Selection precedes native Cast. Only its paid message can create the effect. */
export function createDeathsCall({game,fromUuid=globalThis.fromUuid,nativeCasts,chooseCast=showNativeChoice,onError=console.error}={}){
 const scopes=new Map(),queue=new SerialActions(),trackedActors=new Map();
 const enabled=()=>BOB2_AUTOMATION_WORLDS.has(game.world?.id)&&game.system?.id==='pf2e';
 const matches=item=>enabled()&&item?.type==='spell'&&getSourceId(item)===DEATHS_CALL_SOURCE;
 const ownEffects=actor=>values(actor.items).filter(effect=>{
  const marker=effect.flags?.[ID]?.[KEY];
  return effect.type==='effect'&&marker?.sourceId===DEATHS_CALL_SOURCE&&marker.actorUuid===actor.uuid&&typeof marker.messageId==='string'&&typeof marker.paymentId==='string'&&effect.system?.context?.origin?.actor===actor.uuid;
 });
 const track=actor=>{if(ownEffects(actor).length)trackedActors.set(actor.uuid,actor);else trackedActors.delete(actor.uuid);};
 function assertGM(ctx){
  const original=ctx.item.original??ctx.item;
  demand(isActiveGM(game)&&game.messages.get(ctx.message.id)===ctx.message&&author(ctx.message)===ctx.user.id&&ctx.actor.testUserPermission(ctx.user,'OWNER')&&matches(ctx.item)&&ctx.actor.items.get(original.id)===original,'施法来源、所有者或主GM已改变。');
 }
 function candidates(){
  return values(game.scenes?.current?.tokens).filter(token=>eligible(token.actor)&&(game.user.isGM||token.hidden!==true&&token.object?.isVisible===true));
 }
 function targetLabel(token,index){
  const visible=!game.pf2e?.settings?.tokens?.nameVisibility||token.playersCanSeeName===true||game.user.isGM||token.actor.testUserPermission?.(game.user,'OWNER');
  return visible?token.name??token.actor.name:`目标 ${index+1}`;
 }
 async function inspect(item,input){
  const token=await fromUuid(input?.triggerTokenUuid),entry=item.spellcasting;
  demand(input?.confirmed===true&&token?.documentName==='Token'&&token.actor?.uuid===input.triggerActorUuid&&eligible(token.actor),'触发生物来源已改变。');
  demand(entry?.uuid===input.entryUuid&&entry.actor===item.actor&&item.actor.items.get(entry.id)===entry,'施法条目已改变。');
  const level=token.actor.level,modifier=entry.statistic?.attributeModifier?.value;
  demand(Number.isInteger(level)&&Number.isInteger(modifier),'生物等级或施法属性调整值不可用。');
  return {amount:Math.max(0,(level+modifier)*(token.actor.modeOfBeing==='undead'?2:1))};
 }
 async function interceptCast({item,options={}},native){
  if(!matches(item)||options.consume===false||options.message===false)return native();
  demand(item.actor?.testUserPermission(game.user,'OWNER')&&game.users.activeGM?.id,'需要原施法者与在线主GM。');
  demand(!scopes.has(item.uuid),'本次施法选择尚未完成。');
  scopes.set(item.uuid,null);
  try{
   const available=candidates();demand(available.length,'没有可选的可见触发生物。');
   const selected=await chooseCast({title:'斩杀号令',prompt:'选择 20 尺内刚刚死亡的活物或刚被摧毁的不死生物，即确认触发并使用反应施法。',
    choices:[...available.map((token,index)=>({value:token.uuid,label:targetLabel(token,index)})),{value:'cancel',label:'取消施法'}]});
   const token=available.find(token=>token.uuid===selected);if(!token)return;
   demand(candidates().includes(token),'所选触发生物已不可见或离开了当前场景。');
   const input={triggerTokenUuid:token.uuid,triggerActorUuid:token.actor.uuid,entryUuid:item.spellcasting?.uuid,confirmed:true};
   await inspect(item,input);scopes.set(item.uuid,input);
   return await native();
  }finally{scopes.delete(item.uuid);}
 }
 const captureCast=item=>matches(item)&&scopes.get(item.uuid)?copy(scopes.get(item.uuid)):undefined;
 async function executeUsage(ctx){
  const {actor,item,message}=ctx,input=message.flags?.[ID]?.[INPUT],proof=message.flags?.[ID]?.nativeCast;
  if(!matches(item)||!proof||!input)return {status:'cancelled',result:'展示卡未绑定实际斩杀号令施法。'};
  return queue.run(actor.uuid,async()=>{
   assertGM(ctx);const prior=message.flags?.[ID]?.[KEY];
   if(prior)return {status:prior.status==='done'?'done':'waiting',result:prior.result??'本次施法已开始结算，请看卡上的结果；不会重复授予临时生命值。'};
   const {amount}=await inspect(item,input);assertGM(ctx);
   const receipt=await nativeCasts.ensurePaid(ctx);assertGM(ctx);
   demand(receipt?.id===proof.id&&receipt.state==='used'&&receipt.messageId===message.id,'施法消耗记录没有对应到这张卡。');
   await message.update({[`flags.${ID}.${KEY}`]:{status:'creating',paymentId:receipt.id}});
   try{
    assertGM(ctx);
    const [effect]=await actor.createEmbeddedDocuments('Item',[{
     name:'斩杀号令',type:'effect',img:item.img,
     flags:{[ID]:{[KEY]:{sourceId:DEATHS_CALL_SOURCE,actorUuid:actor.uuid,messageId:message.id,paymentId:receipt.id}}},
     system:{slug:'tpa-deaths-call',level:{value:item.rank},description:{value:'<p>本次斩杀号令的临时生命值；耗尽或到期后结束。</p>'},duration:{value:1,unit:'minutes',expiry:'turn-start',sustained:false},start:{value:game.time.worldTime,initiative:game.combat?.combatant?.initiative??null},context:{origin:{actor:actor.uuid,item:item.uuid}},rules:[{key:'TempHP',value:amount}]}
    }]);
    assertGM(ctx);demand(effect&&actor.items.get(effect.id)===effect,'没能确认临时生命值效果是否已创建。');track(actor);
    // Native Item._onCreate starts its Actor update without awaiting it.
    const result=`已创建数值为 ${amount} 的临时生命值效果，持续1分钟。临时生命值按规则取较高值；本次临时生命值耗尽时效果结束。`;
    await message.update({[`flags.${ID}.${KEY}`]:{status:'done',paymentId:receipt.id,effectId:effect.id,amount,startTime:effect.system.start.value,result}});
    return {status:'done',result};
   }catch(error){if(isActiveGM(game))await message.update({[`flags.${ID}.${KEY}`]:{...message.flags[ID][KEY],status:'uncertain',result:`${error.message} 本次效果待 GM 确认，不会自动重新创建。`}});throw error;}
  });
 }
 async function cleanup(actor){
  if(!enabled()||!isActiveGM(game))return;
  return queue.run(actor.uuid,async()=>{
   if(!enabled()||!isActiveGM(game))return;
   const expired=ownEffects(actor).filter(effect=>{
    const hasExpired=effect.isExpired||effect.remainingDuration?.expired;
    // PF2e's effect tracker owns expired effects while automatic removal is enabled.
    if(hasExpired&&game.pf2e?.settings?.automation?.removeEffects)return false;
    return hasExpired||hpSource(actor)!==effect.id||actor.system.attributes.hp.temp<=0;
   });
   // Native TempHP.onDelete clears HP only while this exact effect owns it.
   if(expired.length)await actor.deleteEmbeddedDocuments('Item',expired.map(effect=>effect.id));
   track(actor);
  });
 }
 function register({Hooks}={}){
  if(!enabled())return()=>{};
  if(game.user.isGM){
   const marked=deltaOrBase(data=>values(data.items).some(item=>item?.flags?.[ID]?.[KEY]));
   for(const actor of [...values(game.actors),...unlinkedTokenActors(game,marked)])track(actor);
  }
  const run=actor=>cleanup(actor).catch(onError),listeners=[];
  const on=(name,fn)=>listeners.push([name,Hooks.on(name,fn)]);
  on('renderChatMessageHTML',(message,html)=>{
   const flags=message.flags?.[ID],input=flags?.[INPUT],cast=flags?.[KEY];
   if(cast?.status!=='done'||typeof input?.triggerTokenUuid!=='string'||message.isContentVisible===false)return;
   const [,sceneId,,tokenId]=input.triggerTokenUuid.split('.');
   const token=game.scenes?.get?.(sceneId)?.tokens.get(tokenId),gm=game.user.isGM;
   const visible=token?.actor&&token.actor.uuid===input.triggerActorUuid&&(gm||!token.hidden&&token.object?.isVisible===true);
   const name=visible&&(gm||!game.pf2e?.settings?.tokens?.nameVisibility||token.playersCanSeeName||token.actor.testUserPermission?.(game.user,'OWNER'))?token.name:null;
   const root=html?.[0]??html,content=root?.querySelector?.('.message-content');if(!content)return;
   content.querySelector('.tpa-deaths-call-source')?.remove();
   const line=content.ownerDocument.createElement('p');line.className='tpa-deaths-call-source';
   line.textContent=`触发来源：${name??(gm?'已不在场景中的生物':'未公开名称的生物')}`;
   if(gm&&Number.isFinite(cast.startTime)&&game.time.calendar?.format)line.textContent+=`。施法时间：${game.time.calendar.format(cast.startTime)}`;
   content.append(line);
  });
  on('createItem',item=>{if(game.user.isGM&&item.actor&&item.flags?.[ID]?.[KEY]?.sourceId===DEATHS_CALL_SOURCE)track(item.actor);});
  on('deleteItem',item=>{if(item.actor&&trackedActors.has(item.actor.uuid))track(item.actor);});
  on('updateActor',(actor,changes)=>{
   if(!isActiveGM(game)||!trackedActors.has(actor.uuid))return;
   if(changes.system?.attributes?.hp||Object.keys(changes).some(key=>key.startsWith('system.attributes.hp.')))return run(actor);
  });
  for(const event of ['updateWorldTime','updateCombat'])on(event,()=>isActiveGM(game)?Promise.all([...trackedActors.values()].map(run)):undefined);
  return()=>{for(const[name,id]of listeners)Hooks.off(name,id);trackedActors.clear();};
 }
 function resolveAction(item,message){
  if(!matches(item))return null;
  const flags=message?.flags?.[ID];
  if(message&&(!flags?.nativeCast?.id||flags?.[INPUT]?.confirmed!==true))return null;
  return 'deaths-call';
 }
 return {matches,captureCast,interceptCast,resolveAction,executeUsage,register};
}
