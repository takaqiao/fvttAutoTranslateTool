import {getSourceId,isActiveGM,publicTargetName} from './native-context.mjs';
import {MODULE_ID} from './rules.mjs';
import {SerialActions,requireOwner} from './runtime.mjs';
import {BOB2_AUTOMATION_WORLDS} from './world-gates.mjs';
import {isActualUseMessage} from './usage-events.mjs';
import {requireReactionPermitted} from './reaction-restriction.mjs';
import {UserFacingError} from './errors.mjs';

export const BOB2_RULE_SOURCES=Object.freeze({
 blood:'Compendium.pf2e.feat-effects.Item.52owimBcCQNBuNfM',
 overture:'Compendium.pf2e.spells-srd.Item.f0Z5mqGA6Yu79B8x',
 overtureEffect:'Compendium.pf2e.spell-effects.Item.ITErgFRfydm1xmnW',
 aid:'Compendium.pf2e.actionspf2e.Item.HCl3pzVefiv9ZKQW',
 aidEffect:'Compendium.pf2e.other-effects.Item.AHMUpMbaVkZ5A1KX',
});
const values=c=>Array.from(c?.values?.()??c??[]);
const liveEffect=i=>i?.type==='effect'&&!i.isExpired&&!i.system?.expired&&!i.suppressed;
function mind(actor){
 const items=values(actor?.items);
 const background=items.find(item=>item.type==='background'&&getSourceId(item)==='Compendium.pf2e.backgrounds.Item.kW9aZ5uxAuACeYRL');
 const rules=background?._source?.system?.rules??background?.system?.rules;
 // Dailies writes the current routine on the background. The previous day's separate effect can still be on the sheet.
 const daily=rules?.filter(rule=>rule['pf2e-dailies']==='dailies.blooded-dead');
 if(daily?.length)return daily.some(rule=>rule.key==='Note'&&rule.text==='PF2E.SpecificRule.BastionOfBlasphemies.Background.BloodedByTheDead.BolsterTheMind.Note');
 return items.some(i=>liveEffect(i)&&getSourceId(i)===BOB2_RULE_SOURCES.blood&&i.system.rules?.some(r=>r.key==='ChoiceSet'&&r.rollOption==='blooded-by-the-dead'&&r.selection==='bolster-the-mind'));
}

/** StatisticCheck already added ordinary incapacitation. Add only the comparison
 * newly crossed by Bolster the Mind; the prepared actor and roll options stay intact. */
export function bolsterMindCheckContext(context){
 const options=new Set(context.options??[]),has=trait=>options.has(trait)||options.has(`item:trait:${trait}`);
 if(!context.dc||!has('mental')||!has('incapacitation'))return context;
 const actor=context.actor??(context.origin?.self?context.origin.actor:context.target?.actor),item=context.item;
 const level=item?.type==='spell'?item.rank*2:item?.isOfType?.('physical')?item.level:context.origin?.actor?.level??actor?.level;
 const saving=context.type==='saving-throw',opposed=['attack-roll','spell-attack-roll','skill-check'].includes(context.type);
 const protectedActor=saving?actor:opposed?context.target?.actor:null;
 if(!mind(protectedActor)||!Number.isFinite(level)||!Number.isFinite(protectedActor.level)||protectedActor.level>level||protectedActor.level+2<=level)return context;
 const prior=context.dosAdjustments??[];
 if(prior.some(r=>r.adjustments?.all?.label==='PF2E.TraitIncapacitation'))return context;
 return {...context,dosAdjustments:[...prior,{adjustments:{all:{label:'PF2E.TraitIncapacitation',amount:saving?1:-1}}}]};
}

const enabled=game=>game.system?.id==='pf2e'&&BOB2_AUTOMATION_WORLDS.has(game.world?.id);
const own=item=>item?.flags?.[MODULE_ID]?.overture;
const skills=['acrobatics','arcana','athletics','crafting','deception','diplomacy','intimidation','medicine','nature','occultism','performance','religion','society','stealth','survival','thievery'];
const skillKeys=actor=>[...new Set([...skills,...Object.keys(actor.skills??{})])];
const route=`${MODULE_ID}:usage:bob2:aid`;
const escape=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

export function showOverturePreparation({candidates}){
 const choices=rows=>rows.map(({value,label})=>`<option value="${escape(value)}">${escape(label)}</option>`).join('');
 const single=candidates.length===1,first=candidates[0];
 const target=single?`<p>受益人：${escape(first.label)}</p>`:`<label>受益人 <select name="target">${choices(candidates)}</select></label>`;
 return globalThis.foundry.applications.api.DialogV2.wait({
  window:{title:'振奋序曲'},content:`<p>选择 60 尺内愿意接受表演协助的盟友及其将要使用的技能。</p>${target}
   <label>准备协助的技能 <select name="skill">${choices(first.skills)}</select></label>`,
  render:(_event,dialog)=>{
   const target=dialog.element.querySelector('select[name=target]');
   target?.addEventListener('change',()=>{
    const skills=candidates.find(row=>row.value===target.value).skills;
    dialog.element.querySelector('select[name=skill]').innerHTML=choices(skills);
   });
  },
  buttons:[{action:'prepare',label:'施放并准备协助',default:true,callback:(_event,button)=>({targetUuid:single?first.value:button.form.elements.target.value,skill:button.form.elements.skill.value})},{action:'cancel',label:'取消施法',callback:()=>false}],rejectClose:false,
 });
}

function showAidDC(){
 return globalThis.foundry.applications.api.DialogV2.prompt({window:{title:'振奋序曲 · 裁定协助 DC'},
  content:'<label>本次协助 DC <input type="number" name="dc" value="15" step="1" required></label>',
  ok:{label:'使用此 DC',callback:(_event,button)=>button.form.elements.dc.valueAsNumber},rejectClose:false});
}

export function buildBob2RuleLinkRepairs(original,{game}={}){
 const rules=structuredClone(original),changes=[];
 if(!enabled(game)||game.modules?.get('patreon-v3')?.active!==true)return {rules,changes};
 // Patreon 214 puts the preparation on the target. A managed Cast already gives it to the performer.
 const overture=rules?.['3PPxj3uN6s2mA3yQ'],cast=overture?.baseRules?.[0];
 if(overture?.uuid==='3PPxj3uN6s2mA3yQ'&&overture.source?.length===1&&overture.source[0]===BOB2_RULE_SOURCES.overture&&
    Array.isArray(overture.baseRules)&&overture.baseRules.length===1&&cast?.type==='base'&&cast.triggerType==='spell-cast'&&
    cast.target==='TargetEffect'&&cast.value===BOB2_RULE_SOURCES.overtureEffect&&
    cast.predicate?.length===1&&cast.predicate[0]==='origin:item:uplifting-overture'){
  const before=cast.predicate;
  cast.predicate=[...before,{not:`${MODULE_ID}:usage:bob2:overture`}];
  changes.push({path:'3PPxj3uN6s2mA3yQ.baseRules.0.predicate',before,after:structuredClone(cast.predicate),reason:'振奋序曲由施法者准备协助，受益人只在协助检定后获得效果。'});
 }
 const group=rules?.['5tMRJEGX3HmeZu3s'];
 if(group?.uuid!=='5tMRJEGX3HmeZu3s'||JSON.stringify(group.source)!==JSON.stringify([BOB2_RULE_SOURCES.aid]))return {rules,changes};
 for(const [index,rule]of (Array.isArray(group.baseRules)?group.baseRules:[]).entries()){
  if(rule.type!=='base'||rule.triggerType!=='postInfo'||rule.target!=='TargetEffect'||rule.value!==BOB2_RULE_SOURCES.aidEffect||!Array.isArray(rule.predicate)||!rule.predicate.includes('origin:item:aid')||rule.predicate.some(p=>p?.not===route))continue;
  const before=structuredClone(rule.predicate);rule.predicate.push({not:route});
  changes.push({path:`5tMRJEGX3HmeZu3s.baseRules.${index}.predicate`,before,after:structuredClone(rule.predicate),reason:'序曲协助按表演结果给一次收益；普通协助照旧。'});
 }
 return {rules,changes};
}

/** Native Cast prepares the ally's skill; the later original Aid Use owns the
 * reaction, Performance roll and one native Aid effect. */
export function createBob2RuleLinks({game,fromUuid=globalThis.fromUuid,choose,runNative,castEvents,reactionRestriction,choosePreparation=showOverturePreparation,chooseDC=showAidDC}){
 const queue=new SerialActions(),castInputs=new Map(),selecting=new Set();
 const overture=item=>enabled(game)&&item?.type==='spell'&&getSourceId(item)===BOB2_RULE_SOURCES.overture;
 const prepared=actor=>values(actor?.items).filter(i=>liveEffect(i)&&getSourceId(i)===BOB2_RULE_SOURCES.overtureEffect&&own(i)?.castMessageId);
 function resolveAction(item,message){
  if(overture(item)){
   if(!message)return castInputs.has(item.uuid)?'bob2:overture':undefined;
   const flags=message?.flags?.[MODULE_ID];
   return flags?.nativeCast?.id&&flags.overturePreparation?'bob2:overture':undefined;
  }
  if(enabled(game)&&item?.type==='action'&&getSourceId(item)===BOB2_RULE_SOURCES.aid&&prepared(item.actor).length)return 'bob2:aid';
 }
 castEvents.addMatcher(overture);
 castEvents.addCapture('overturePreparation',item=>castInputs.get(item.uuid));
 castEvents.addCastMiddleware(async({item,options={}},native)=>{
  if(!overture(item)||options.consume===false||options.message===false)return native();
  const scene=game.scenes?.current,actor=item.actor,user=game.user;
  if(!scene||!actor?.testUserPermission(user,'OWNER')||!game.users.activeGM)return native();
  if(selecting.has(item.uuid))throw new UserFacingError('本次序曲的准备尚未完成。');
  const eligible=t=>t.parent===scene&&scene.tokens.get(t.id)===t&&t.actor&&t.actor.uuid!==actor.uuid&&(user.isGM||!t.hidden&&t.object?.isVisible===true);
  const selected=values(user.targets).map(t=>t.document??t),tokens=(selected.length?selected:values(scene.tokens)).filter(eligible);
  if(!tokens.length)return native();
  selecting.add(item.uuid);
  try{
   const candidates=tokens.map((t,index)=>{const name=publicTargetName(t,{game,user});
    return {value:t.uuid,label:name==='目标'?`目标 ${index+1}`:name,skills:skillKeys(t.actor).map(value=>({value,label:t.actor.skills?.[value]?.label??game.i18n?.localize?.(globalThis.CONFIG?.PF2E?.skills?.[value]?.label??value)??value}))};
   });
   const choice=await choosePreparation({candidates});if(!choice)return;
   const target=tokens.find(t=>t.uuid===choice.targetUuid);
   if(!target||!eligible(target)||!skillKeys(target.actor).includes(choice.skill))throw new UserFacingError('序曲受益人或技能已改变。');
   castInputs.set(item.uuid,{targetUuid:target.uuid,targetActorUuid:target.actor.uuid,skill:choice.skill});
   return await native();
  }finally{castInputs.delete(item.uuid);selecting.delete(item.uuid);}
 });
 const save=(message,record)=>message.update({[`flags.${MODULE_ID}.overtureUse`]:record});
 const load=async uuid=>{const source=await fromUuid(uuid);if(source?.type!=='effect'||!source.toObject)throw Error('无法读取序曲或协助的原生效果。');const data=source.toObject();delete data._id;data._stats={...data._stats,compendiumSource:uuid};return data;};
 function sourceContext({actor,item,message,user,action}){
  if(!enabled(game)||!isActiveGM(game))throw Error('序曲协助必须由当前主GM结算。');requireOwner(actor,user);
  const origin=message?.flags?.pf2e?.origin,author=message?.author?.id??message?.user?.id??message?.user;
  const source=action==='bob2:overture'?BOB2_RULE_SOURCES.overture:action==='bob2:aid'?BOB2_RULE_SOURCES.aid:null;
  if(!source||getSourceId(item)!==source||item.actor!==actor||actor.items.get(item.id)!==item||game.messages.get(message?.id)!==message||author!==user.id||message.speaker?.actor!==actor.id||origin?.uuid!==item.uuid||origin.actor!==actor.uuid||message.isRoll||message.rolls?.length)throw Error('序曲协助需要原操作者的原始使用消息。');
  if(action==='bob2:overture'&&!message.flags?.[MODULE_ID]?.nativeCast)throw new UserFacingError('需要本次真实施法回执，展示法术卡不准备协助。');
  if(action==='bob2:aid'&&!isActualUseMessage(message))throw new UserFacingError('需要实际使用协助反应。');
 }
 async function executeUsage(context){
  const {actor,item,message,user,action}=context;sourceContext(context);
  return queue.run(actor.uuid,async()=>{
   sourceContext(context);const prior=message.flags?.[MODULE_ID]?.overtureUse;
   if(prior?.status==='done'||prior?.status==='cancelled')return prior.result;
   if(prior)throw new UserFacingError('此序曲活动已开始但结果未确认；请看卡上的结果，不会自动重试。');
   const cancel=async()=>{const result='已取消；未使用序曲协助。';await save(message,{status:'cancelled',result});return result;};
   if(action==='bob2:overture'){
    const input=message.flags?.[MODULE_ID]?.overturePreparation;
    if(!input)return '请从施法卡手动准备本次序曲协助。';
    const scene=game.scenes.get(message.speaker.scene),target=await fromUuid(input.targetUuid),skill=input.skill;
    const validTarget=()=>target?.documentName==='Token'&&target.parent===scene&&scene?.tokens.get(target.id)===target&&target.actor&&target.actor.uuid===input.targetActorUuid&&target.actor.uuid!==actor.uuid&&skillKeys(target.actor).includes(skill);
    if(!validTarget())throw new UserFacingError('序曲受益人或技能已改变，请看施法卡。');
    await castEvents.ensurePaid(context);sourceContext(context);
    const data=await load(BOB2_RULE_SOURCES.overtureEffect);sourceContext(context);
    if(!validTarget())throw new UserFacingError('序曲受益人或技能已改变，请看施法卡。');
    data.system.start={value:game.time.worldTime,initiative:game.combat?.combatant?.initiative??null};
    data.flags={...data.flags,[MODULE_ID]:{...data.flags?.[MODULE_ID],overture:{castMessageId:message.id,targetUuid:target.uuid,targetActorUuid:target.actor.uuid,skill}}};
    await save(message,{status:'preparing'});
    const old=prepared(actor);if(old.length)await actor.deleteEmbeddedDocuments('Item',old.map(i=>i.id));
    await actor.createEmbeddedDocuments('Item',[data]);
    const result='已准备振奋序曲；盟友进行所选技能检定前，使用协助反应。';await save(message,{status:'done',result});return result;
   }
   const effects=prepared(actor);if(effects.length!==1)throw new UserFacingError('没有唯一且未到期的序曲准备效果。');
   const effect=effects[0],preparation=structuredClone(own(effect)),target=await fromUuid(preparation.targetUuid);
   const assertReady=()=>{
    sourceContext(context);
    if(!liveEffect(effect)||actor.items.get(effect.id)!==effect||!target?.actor||target.actor.uuid!==preparation.targetActorUuid||game.scenes.get(target.parent?.id)?.tokens.get(target.id)!==target||target.parent.id!==message.speaker.scene||!skillKeys(target.actor).includes(preparation.skill)||own(effect)?.aidMessageId&&own(effect).aidMessageId!==message.id)throw new UserFacingError('序曲效果、受益人或本次协助已改变。');
   };assertReady();requireReactionPermitted(actor,reactionRestriction);
   const answer=await choose({actor,user,title:'振奋序曲',prompt:'盟友即将检定，自愿且表演适用时可使用协助反应。',choices:[{value:'aid',label:'使用协助反应（DC 15）'},{value:'custom',label:'使用协助反应，由 GM 裁定特殊 DC'},{value:'cancel',label:'保留协助反应'}]});
   if(answer!=='aid'&&answer!=='custom')return cancel();
   assertReady();const dc=answer==='custom'?await chooseDC():15;
   if(dc===null||dc===false||dc===undefined)return cancel();
   if(!Number.isSafeInteger(dc))throw new UserFacingError('协助 DC 必须是整数。');
   assertReady();
   const native=await runNative(context,{type:'check',nativeAction:'aid',statistic:'performance',action:'aid',itemUuid:item.uuid,sourceUuid:BOB2_RULE_SOURCES.aid,tokenUuid:`Scene.${message.speaker.scene}.Token.${message.speaker.token}`,targetUuid:target.uuid,targetActorUuid:target.actor.uuid,dc:{value:dc},options:['action:aid','action:aid:performance',route]},undefined,async()=>{
    assertReady();requireReactionPermitted(actor,reactionRestriction);await effect.update({[`flags.${MODULE_ID}.overture.aidMessageId`]:message.id});await save(message,{status:'rolling'});
   });
   if(native?.status==='cancelled')return cancel();assertReady();
   const outcome=native?.check?.rolls?.[0]?.options?.degreeOfSuccess,rank=actor.getStatistic('performance')?.rank;
   if(native?.status!=='rolled'||![0,1,2,3].includes(outcome)||!Number.isInteger(rank)||rank<0||rank>4)throw Error('未收到本次协助的原生成功度。');
   const bonus=outcome===0?-1:outcome===2?1:outcome===3?rank>=3?rank:2:null;
   await save(message,{status:'applying',outcome});
   if(bonus!==null){
    const data=await load(BOB2_RULE_SOURCES.aidEffect);assertReady();
    data.system.rules=[{key:'FlatModifier',selector:preparation.skill,type:'circumstance',value:bonus,removeAfterRoll:[`check:statistic:${preparation.skill}`]}];
    data.system.duration={value:1,unit:'rounds',expiry:'turn-start',sustained:false};data.system.start={value:game.time.worldTime,initiative:game.combat?.combatant?.initiative??null};
    data.flags={...data.flags,[MODULE_ID]:{...data.flags?.[MODULE_ID],overtureAid:{messageId:message.id,sourceActorUuid:actor.uuid,skill:preparation.skill}}};
    await target.actor.createEmbeddedDocuments('Item',[data]);
   }
   await actor.deleteEmbeddedDocuments('Item',[effect.id]);
   const result=bonus===null?'本次协助失败，没有收益；已消耗序曲准备。':`已结算协助（${bonus>0?'+':''}${bonus}环境修正）；盟友下一次所选技能检定后自动移除。`;
   await save(message,{status:'done',result});return result;
  });
 }
 return {resolveAction,requiresActualUse:(_item,action)=>action==='bob2:aid',executeUsage,
  interceptCheck:(native,check,context,...args)=>native(check,enabled(game)?bolsterMindCheckContext(context):context,...args)};
}
