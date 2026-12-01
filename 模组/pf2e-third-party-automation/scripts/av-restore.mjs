import {MODULE_ID} from './rules.mjs';
import {UserFacingError} from './errors.mjs';

const key=`flags.${MODULE_ID}.avRestore`;
const state=message=>message.flags?.[MODULE_ID]?.avRestore;
const av=item=>item?.flags?.[MODULE_ID]?.av;
const hasSource=(target,kind,message)=>Array.from(target.items.values()).some(item=>av(item)?.kind===kind&&av(item).castMessageId===message.id);
const settled=record=>['done','expired'].includes(record.benefit);

export function createAvRestore({game,fromUuid,targetQueue,choice,targetFor,now,gm,findKind,timedEffect,replace,psyche,restoreSource}){
 const inFlight=new Set();
 async function settleTarget(message,targetUuid,operation){
  if(inFlight.has(message.id))throw new UserFacingError('这张心灵再造卡仍在结算，请等待原操作结束。');
  inFlight.add(message.id);
  try{return await targetQueue.run(targetUuid,operation);}finally{inFlight.delete(message.id);}
 }
 async function finish({actor,item,token,message},decision){
  const target=token.actor;
  let record=state(message);
  const write=async changes=>{
   gm();record={...record,...changes};await message.update({[key]:record});
  };
  if(record.immunity==='pending'){
   const present=hasSource(target,'restore-immunity',message),elapsed=now()>=record.start+600;
   if(!present&&!elapsed){
    if(findKind(target,'restore-immunity'))throw new UserFacingError('目标已有另一张卡的心灵再造免疫，待 GM 确认。');
    await replace(target,'restore-immunity',timedEffect('心灵再造：暂时免疫','restore-immunity',record.start,{seconds:600,casterUuid:actor.uuid,castMessageId:message.id}));
   }
   await write({immunity:elapsed&&!present?'elapsed':'done'});
  }
  if(settled(record))return;
  if(record.choice==='save'){
   if(!hasSource(target,'restore-save',message)){
    if(psyche(actor)?.id!==record.psycheId||now()>=record.start+600){await write({benefit:'expired'});return;}
    await replace(target,'restore-save:'+actor.uuid,timedEffect('心灵再造：心灵豁免','restore-save',record.start,{casterUuid:actor.uuid,castMessageId:message.id,psycheId:record.psycheId,seconds:600,rules:[{key:'FlatModifier',selector:'saving-throw',type:'status',value:1,predicate:['item:trait:mental']}]}));
   }
  }else if(record.benefit!=='started'||decision==='apply-healing'){
   await write({benefit:'started'});
   await target.applyDamage({damage:-record.amount,token,item,rollOptions:new Set([...(item.getRollOptions?.('item')??[]),`${MODULE_ID}:restore:${message.id}`])});
  }else if(decision!=='confirm-healing'){
   throw new UserFacingError('治疗已开始，请先看目标的治疗记录。');
  }
  await write({benefit:'done'});
 }
 async function begin({actor,item,message,user}){
  const unleashed=psyche(actor);
  if(!unleashed)throw new UserFacingError('心灵再造需要心力解放正在生效。');
  const token=await targetFor(actor,message),target=token.actor;
  return settleTarget(message,target.uuid,async()=>{
   if(findKind(target,'restore-immunity'))throw new UserFacingError('该盟友对心灵再造仍处于10分钟暂时免疫。');
   const amount=2+2*actor.level;
   const selected=await choice(actor,user,'心灵再造','选择给予盟友的效果',[{value:'healing',label:`恢复${amount}生命值`},{value:'save',label:'对心灵效果豁免+1状态加值'}]);
   gm();if(psyche(actor)?.id!==unleashed.id||(await targetFor(actor,message)).actor.uuid!==target.uuid)throw new UserFacingError('心力解放或原盟友目标已改变。');
   await message.update({[key]:{actorUuid:actor.uuid,itemUuid:item.uuid,targetUuid:target.uuid,tokenUuid:token.uuid,psycheId:unleashed.id,start:now(),choice:selected,amount,immunity:'pending',benefit:'pending'}});
   await finish({actor,item,token,message});
   if(state(message).benefit==='expired')return '本次心力解放已结束，盟友的心灵豁免加值已到期。';
   return selected==='healing'?'已结算治疗并登记10分钟免疫。':'盟友已获得心灵豁免加值，随本次心力解放结束。已登记10分钟免疫。';
  });
 }
 async function review(message,decision){
  gm();const record=state(message);
  if(!record)return;
  return settleTarget(message,record.targetUuid,async()=>{
   gm();const current=state(message);
   if(game.messages.get(message.id)!==message||settled(current))return;
   const token=await fromUuid(current.tokenUuid),item=await fromUuid(current.itemUuid),actor=item?.actor;
   const source=item?.sourceId??item?._stats?.compendiumSource??item?.flags?.core?.sourceId;
   if(source!==restoreSource||actor?.uuid!==current.actorUuid||token?.actor?.uuid!==current.targetUuid||!actor.flags?.[MODULE_ID]?.av?.receipts?.some(receipt=>receipt.id===message.id))throw new UserFacingError('这张卡、施法者或目标已经改变。请按记录手动结算。');
   if(decision!=='resume'&&current.benefit!=='started')return;
   await finish({actor,item,token,message},decision);
   const usage=message.flags?.[MODULE_ID]?.usage;
   if(usage?.action==='av:restore')await message.update({[`flags.${MODULE_ID}.usage`]:{...usage,status:'done',error:null,result:'GM 已确认本次心灵再造的收益与免疫。'}});
  });
 }
 return {begin,review};
}
