import {hasSource} from './rules.mjs';
import {DESTRUCTIVE_BLOCK_WORLDS,worldFeatureEnabled} from './world-gates.mjs';
import {isActiveGM} from './native-context.mjs';
import {shieldEncounter} from './reaction-budget.mjs';
import {DESTRUCTIVE_BLOCK_SOURCE} from './shield-damage-adapter.mjs';
import {UserFacingError,failedReply,replyError} from './errors.mjs';

const INDESTRUCTIBLE='Compendium.pf2e.equipment-srd.Item.SUbYk6B1iPoGyyjh';
const values=c=>Array.from(c?.values?.()??c??[]);
export function createDestructiveBlock({game,fromUuid=globalThis.fromUuid,choose}={}){
 const planKey=Symbol('destructive-block-plan');let socket;
 const feat=actor=>values(actor?.items).find(i=>hasSource(i,DESTRUCTIVE_BLOCK_SOURCE));
 const epoch=(actor,token)=>shieldEncounter(actor,token,game)?.epoch??null;
 const supported=()=>worldFeatureEnabled(game,DESTRUCTIVE_BLOCK_WORLDS)&&!game.modules?.get('pf2e-auto-action-tracker')?.active;
 const eligible=actor=>{const shield=actor?.heldShield,s=actor?.attributes?.shield;return supported()&&actor?.type==='character'&&feat(actor)&&shield&&shield.id===s?.itemId&&s.raised&&!s.broken&&!s.destroyed&&shield._source?.system?.hp?.value>0&&!hasSource(shield,INDESTRUCTIBLE)};
 function validate(actor,token,payload,user){
  if(!isActiveGM(game)||!user||!actor?.testUserPermission?.(user,'OWNER'))throw Error('破坏性格挡需要当前主GM验证本次操作者。');
  if(token?.documentName!=='Token'||token.actor?.uuid!==actor.uuid||!eligible(actor)||feat(actor).id!==payload.featId||actor.heldShield.id!==payload.shieldId||actor.heldShield._source.system.hp.value!==payload.shieldHP||actor.attributes.shield.hardness!==payload.shieldHardness||epoch(actor,token)!==payload.epoch)throw new UserFacingError('选择期间角色、盾牌或回合已经改变，本次伤害尚未结算。');
 }
 async function select(payload,user){
  const actor=await fromUuid(payload.actorUuid),token=await fromUuid(payload.tokenUuid);validate(actor,token,payload,user);
  const selected=await choose({actor,user,title:'破坏性格挡',prompt:'选择格挡方式（关闭窗口将使用普通格挡）',cancel:'normal',choices:[{value:'normal',label:'普通格挡（你和盾各承受来袭伤害减一次硬度）'},{value:'destructive',label:'破坏性格挡（你减双倍硬度，盾承受双倍来袭伤害再减一次硬度）'}]});
  validate(actor,token,payload,user);if(selected===null||selected===undefined||selected==='normal')return null;
  if(selected!=='destructive')throw Error('破坏性格挡选择无效。');
  return {nonce:globalThis.foundry?.utils?.randomID?.(24)??globalThis.crypto.randomUUID(),shieldId:payload.shieldId,featId:payload.featId,epoch:payload.epoch};
 }
 async function beforeDamage(actor,params){
  const damage=typeof params.damage==='number'?params.damage:params.damage?.total;
  if(!params.shieldBlockRequest||params.final||!Number.isFinite(damage)||damage<=0||!eligible(actor))return null;
  const token=params.token?.document??params.token;
  if(!actor.testUserPermission?.(game.user,'OWNER')||token?.actor?.uuid!==actor.uuid)throw new UserFacingError('无权使用这个角色的破坏性格挡。');
  const payload={actorUuid:actor.uuid,tokenUuid:token.uuid,featId:feat(actor).id,shieldId:actor.heldShield.id,shieldHP:actor.heldShield._source.system.hp.value,shieldHardness:actor.attributes.shield.hardness,epoch:epoch(actor,token)};
  let plan;
  if(isActiveGM(game))plan=await select(payload,game.user);
  else{
   if(!socket||!game.users.activeGM)throw new UserFacingError('破坏性格挡需要在线主GM。');
   const result=await socket.executeAsUser('destructive-block:choose',game.users.activeGM.id,payload);
   if(!result?.ok)throw replyError(result,'破坏性格挡规则选择失败。');plan=result.value;
  }
  if(!plan)return null;
  if(!eligible(actor)||epoch(actor,token)!==payload.epoch||actor.heldShield.id!==plan.shieldId)throw new UserFacingError('选择结果到达时盾牌或回合已经改变，本次伤害尚未结算。');
  return {params:{...params,[planKey]:plan}};
 }
 function explainChoice(message,html){
  const root=html?.[0]??html;if(!message.isDamageRoll||message.isContentVisible===false||!root?.querySelector)return;
  for(const button of root.querySelectorAll('button[data-action="shieldBlock"]')){
   let note;
   const refresh=()=>{
    const targets=root.dataset?.actorIsTarget&&message.token?[message.token]:game.user.getActiveTokens?.()??[];
    const applies=targets.some(token=>eligible(token.actor)&&token.actor.testUserPermission?.(game.user,'OWNER'));
    if(applies&&!note){
     note=root.ownerDocument.createElement('small');note.textContent='应用伤害时可选普通或破坏性格挡。破坏性格挡让你减双倍硬度，盾承受双倍来袭伤害再减一次硬度。关闭选择窗使用普通格挡。';
     (button.closest('.damage-application')??button.parentElement).after(note);
    }
    if(note)note.hidden=!applies;
   };
   refresh();button.addEventListener('focus',refresh);button.addEventListener('pointerenter',refresh);button.addEventListener('click',refresh);
  }
 }
 function register({socket:api,Hooks}={}){
  socket=api;socket?.register('destructive-block:choose',async function(payload){
   try{if(typeof payload?.actorUuid!=='string'||typeof payload.tokenUuid!=='string')throw Error('破坏性格挡来源无效。');return {ok:true,value:await select(payload,game.users.get(this.socketdata.userId))}}catch(error){return failedReply(error)}
  });
  const hook=Hooks?.on('renderChatMessageHTML',explainChoice);
  return ()=>{if(hook!==undefined)Hooks.off('renderChatMessageHTML',hook)};
 }
 return {beforeDamage,needsDamage:(actor,params)=>params?.shieldBlockRequest===true&&!params.final&&!!eligible(actor),planFor:params=>params[planKey]??null,register};
}
