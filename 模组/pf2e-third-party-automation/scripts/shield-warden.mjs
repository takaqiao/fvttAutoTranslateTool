import {MODULE_ID,hasSource} from './rules.mjs';
import {askGMToRevert} from './damage-undo.mjs';
import {cardButtons,cardStatusElement} from './card-markup.mjs';

const featSource='Compendium.pf2e.feats-srd.Item.5vXc2s2siR1ihpBT';
const ready=shield=>shield?.raised&&!shield.broken&&!shield.destroyed;
const items=actor=>Array.from(actor?.items?.values?.()??[]);

// null leaves ordinary shields alone. false is a foreign override with no reliable payer.
export function shieldWardenSource(target,game){
 const recipient=target?.actor,prepared=recipient?.attributes?.shield;
 if(!prepared?.itemId||recipient.items?.get?.(prepared.itemId)||!game.modules?.get('patreon-v3')?.active)return null;
 const effects=(recipient.itemTypes?.effect??items(recipient)).filter(e=>e.type==='effect'&&e.slug==='effect-shield-warden');
 const matches=r=>r.key==='ActiveEffectLike'&&r.mode==='override'&&r.path==='system.attributes.shield'&&!r.ignored&&r.value?.itemId===prepared.itemId;
 const effect=effects.find(e=>e.system?.rules?.some(matches));
 if(!effect)return null;
 const rules=effect.system.rules.filter(matches);
 if(effects.length!==1||rules.length!==1||!ready(rules[0].value)||!ready(prepared)||effect.isExpired||effect.remainingDuration?.expired||effect.isSuppressed||effect.system?.expired)return false;
 const origin=effect.system.context?.origin,token=target.parent?.tokens?.get(origin?.token?.split('.').at(-1)),actor=token?.actor,shield=actor?.heldShield;
 if(!actor||token.uuid!==origin.token||actor.uuid!==origin.actor||actor.uuid===recipient.uuid||!shield||shield.type!=='shield'||shield.uuid!==origin.item||shield.id!==prepared.itemId||actor.items.get(shield.id)!==shield)return false;
 if(actor.attributes.shield?.itemId!==shield.id||!ready(actor.attributes.shield)||!items(actor).some(item=>item.type==='feat'&&hasSource(item,featSource)))return false;
 return {actor,token,shield,effect};
}

export function canApplyWarden(source,target,user){
 return !!(target.actor.testUserPermission?.(user,'OWNER')&&source.shield.canUserModify?.(user,'update'));
}

export function wardenReceipt(message,target,source,absorbedAll){
 const applied=message.flags?.pf2e?.appliedDamage;
 if(applied&&(applied.uuid!==target.actor.uuid||applied.isHealing||applied.shield&&(applied.shield.id!==source.shield.id||!Number.isSafeInteger(applied.shield.damage)||applied.shield.damage<0)))return null;
 return {holderTokenId:source.token.id,holderActorId:source.actor.id,shieldId:source.shield.id,...absorbedAll?{absorbedAll:true}:{}};
}

export function visibleWardenPair(target,holder,game){
 const {user}=game;
 if(!target?.actor||!holder?.actor||target.actor.uuid===holder.actor.uuid)return null;
 if(!user.isGM){
  if(target.hidden||holder.hidden)return null;
  const owner=t=>t.actor.testUserPermission?.(user,'OWNER');
  if(!owner(target)&&!owner(holder))return null;
  for(const token of [target,holder])if(!owner(token)){
   if(!token.actor.testUserPermission?.(user,'OBSERVER')&&!token.object?.isVisible)return null;
   if(game.pf2e?.settings?.tokens?.nameVisibility&&!token.playersCanSeeName)return null;
  }
 }
 return {target,holder};
}

function visibleTokens(message,game,receipt){
 const scene=game.scenes?.get(message.speaker?.scene),target=scene?.tokens.get(message.speaker?.token),holder=scene?.tokens.get(receipt.holderTokenId);
 if(target?.actor?.id!==message.speaker?.actor||holder?.actor?.id!==receipt.holderActorId)return null;
 return visibleWardenPair(target,holder,game);
}

export function canReadReceipt(message,user){
 const whispers=message.whisper??[];
 return message.visible!==false&&message.isContentVisible!==false&&(user.isGM||!message.blind&&(!whispers.length||message.author?.id===user.id||whispers.some(id=>(id.id??id)===user.id)));
}

function wardenHealth(applied){
 const changes=[];
 for(const [path,unit] of [['system.attributes.hp.value','HP'],['system.attributes.hp.temp','临时 HP']]){
  const delta=applied?.updates?.find(row=>row.path===path)?.value;
  if(Number.isFinite(delta)&&delta>0)changes.push(`${delta} 点 ${unit}`);
 }
 if(changes.length)return `${applied.isReverted?'已恢复':'损失'} ${changes.join('、')}`;
 return applied?.isReverted?'本次受击已撤销（回执无 HP 变动）':'受击（回执无 HP 变动）';
}

function wardenReaction(holder,message,game){
 if(game.user.isGM||holder.actor.testUserPermission?.(game.user,'OWNER')){
  const outcomes=holder.combatant?.flags?.[MODULE_ID]?.shieldReactionOutcomes;
  const row=outcomes?.findLast(entry=>entry.warden&&entry.messageId===message.id);
  if(row?.state==='used')return '本次格挡反应已用。';
  if(row?.state==='released')return '本次格挡的反应预留已释放。';
  if(row?.state==='prepaid')return '格挡用的反应已在专长卡上用掉。';
 }
 return message.flags.pf2e.appliedDamage?.isReverted?'撤销伤害不会返还格挡反应。':'格挡反应由持盾者承担。';
}

function renderShieldWarden(message,root,game){
 const receipt=message.flags?.[MODULE_ID]?.shieldWarden,applied=message.flags?.pf2e?.appliedDamage;
 if(!receipt||root.querySelector('[data-tpa-shield-warden]'))return;
 const actors=visibleTokens(message,game,receipt);
 if(!actors||applied&&(applied.uuid!==actors.target.actor.uuid||applied.isHealing||applied.shield?.id&&applied.shield.id!==receipt.shieldId))return;
 const damage=applied?.shield?.damage??(receipt.absorbedAll===true?0:null);
 if(damage!==null&&(!Number.isSafeInteger(damage)||damage<0))return;
 const doc=root.ownerDocument,block=doc.createElement('div');
 block.dataset.tpaShieldWarden='';
 const shieldDamage=damage===null?'回执未列出盾伤':`回执盾伤 ${damage}`;
 const shieldNote=applied?.isReverted&&damage!==0?`${actors.holder.name}的盾牌生命值待 GM 确认（${shieldDamage}），仅加回实际扣除的盾牌生命值。`:`${actors.holder.name}的盾：${shieldDamage}。`;
 block.append(cardStatusElement(doc,[{label:'盾牌戒卫',text:`${actors.target.name}${wardenHealth(applied)}。${shieldNote}${wardenReaction(actors.holder,message,game)}`}]));
 if(applied?.isReverted&&damage!==0){
  const shield=actors.holder.actor.items.get(receipt.shieldId);
  if(shield?.sheet&&shield.testUserPermission?.(game.user,'OWNER')){
   block.append(cardButtons(doc,[{label:'查看盾牌',owner:true,onClick:()=>{if(canReadReceipt(message,game.user)&&visibleTokens(message,game,receipt)?.holder.actor.items.get(receipt.shieldId)===shield&&shield.testUserPermission(game.user,'OWNER'))shield.sheet.render(true)}}]));
  }
 }
 // PF2e saves .message-content.innerHTML to the document when Undo is clicked.
 root.append(block);
}

/** `undo` is the GM relay from createDamageUndo; without it players keep the ask-the-GM line. */
export function renderNativeDamageReceipt(message,html,game,undo){
 const pf=message.flags?.pf2e;
 if(pf?.context?.type!=='damage-taken')return;
 const root=html?.[0]??html;
 if(!root?.querySelector)return;
 const user=game.user,canRead=canReadReceipt(message,user);
 const applied=pf.appliedDamage;
 if(applied){
  const button=root.querySelector('button[data-action="revertDamage"]');
  if(button&&(!canRead||applied.isReverted))button.remove();
  else if(button&&!user.isGM){
   // PF2e changes the actor before it marks the message as reverted.
   const actor=message.speakerActor??message.actor;
   const owner=actor?.testUserPermission?.(user,'OWNER')&&actor.uuid===applied.uuid;
   if(owner&&(undo?.available()||message.canUserModify?.(user,'update')))undo?.bind(message,root);
   // Only the owner could have undone this; other readers lose the button silently, as natively.
   else{button.remove();if(owner)askGMToRevert(root);}
  }
 }
 if(canRead)renderShieldWarden(message,root,game);
}
