import {MODULE_ID as ID} from './rules.mjs';
import {getSourceId,isActiveGM} from './native-context.mjs';
import {SerialActions} from './runtime.mjs';
import {BOB2_AUTOMATION_WORLDS} from './world-gates.mjs';
import {checkReactionAvailable,rollWithNativeCheckChoice} from './native-check-choice.mjs';

export const BOB2_SWASHBUCKLER_SOURCES=Object.freeze({
 panache:'Compendium.pf2e.feat-effects.Item.uBJsxCzNhje8m8jj',
 temporary:'Compendium.pf2e.feat-effects.Item.paKKHPds77fq5VTH',
 feature:'Compendium.pf2e.classfeatures.Item.LzYi0OuOoypNb6jd',
 flying:'Compendium.pf2e.feats-srd.Item.qgNc5XwjsaWET0Op',
 riposte:'Compendium.pf2e.actionspf2e.Item.EfjoIuDmtUn4yiow',
 charmed:'Compendium.pf2e.feats-srd.Item.DkoxNw9tsFFXrfJY',
});
const S=BOB2_SWASHBUCKLER_SOURCES,PARRY='WJjRqP7GYCWlSnXw',PANACHE='wmvqDMawtx5dcYHd',MARKER=ID+':swashbuckler:';
const values=c=>Array.from(c?.values?.()??c??[]),copy=v=>structuredClone(v),equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const enabled=game=>BOB2_AUTOMATION_WORLDS.has(game?.world?.id)&&game.system?.id==='pf2e';
const feature=(actor,source)=>values(actor?.items).find(i=>getSourceId(i)===source);
const outcomes=new Set(['criticalSuccess','success','failure','criticalFailure']);
const successful=outcome=>outcome==='success'||outcome==='criticalSuccess';
const optionsOf=m=>new Set(m.flags?.pf2e?.context?.options??[]);
const author=m=>m.author?.id??m.user?.id??m.user;
const own=m=>m.flags?.[ID]?.swashbuckler;

/** PF2e prepares Riposte's AdjustStrike before Check.roll. Compare the
 * same Strike without that one rule so other sources of bravado survive. */
function riposteTrait(context,action){
 const trait='bravado',option='self:action:trait:bravado';
 const hasTrait=context.traits?.includes(trait),hasOption=new Set(context.options).has(option);
 if(!hasTrait&&!hasOption)return null;
 const actor=context.origin?.actor??context.actor,weapon=context.origin?.item??context.item;
 if(!weapon?.id||!Array.isArray(actor?._source?.items)||typeof actor.clone!=='function')return null;
 const items=copy(actor._source.items),source=items.find(i=>i._id===action.id),rules=source?.system?.rules;
 if(!Array.isArray(rules))return null;
 const native=rule=>rule.key==='AdjustStrike'&&rule.property==='traits'&&rule.mode==='add'&&rule.value===trait&&equal(rule.definition,['item:melee'])&&equal(rule.predicate,['opportune-riposte']);
 if(rules.filter(native).length!==1)return null;
 source.system.rules=rules.filter(rule=>!native(rule));
 const comparison=actor.clone({items},{keepId:true});
 const strikes=values(comparison.system.actions).flatMap(s=>[s,...s.altUsages??[]]).filter(s=>s.item?.id===weapon.id&&s.item.isMelee&&s.item.altUsageType===weapon.altUsageType);
 if(strikes.length!==1||!Array.isArray(strikes[0].traits)||strikes[0].traits.some(t=>(t.name??t)===trait))return null;
 return (use,options,ctx)=>{
  if(hasOption){if(use)options.add(option);else options.delete(option);}
  if(hasTrait){
   const traits=ctx.traits??[];
   if(use&&!traits.includes(trait))ctx.traits=[...traits,trait];
   if(!use&&traits.includes(trait))ctx.traits=traits.filter(t=>t!==trait);
  }
 };
}

const obsoleteParry=r=>r?.type==='base'&&r.triggerType==='postInfo'&&r.target==='SelfEffect'&&r.value==='Compendium.pf2e.feat-effects.Item.1nCwQErK6hpkNvfw'&&equal(r.predicate,['origin:item:extravagant-parry'])&&r.range==null&&r.extend==null&&(!Object.hasOwn(r,'values')||equal(r.values,[]))&&Object.keys(r).every(key=>['type','triggerType','target','value','predicate','range','extend','values'].includes(key));
export function inspectBob2Parry(rules,{game}={}){
 const result=(status,reason)=>({name:'奢华拨挡',status,reason});
 if(!enabled(game))return result('skipped','本世界未启用奢华拨挡修复。');
 if(!game.modules?.get('patreon-v3')?.active)return result('skipped','Patreon 未启用。');
 const group=rules?.[PARRY];
 if(!group)return result('skipped','没有奢华拨挡规则组。');
 if(group.uuid!==PARRY||!equal(group.source,['Compendium.pf2e.feats-srd.Item.WcY7H7mRiK2VDquV'])||!Array.isArray(group.baseRules))return result('review','规则来源或结构已改变，待 GM 确认。');
 const candidates=group.baseRules.filter(r=>r?.value==='Compendium.pf2e.feat-effects.Item.1nCwQErK6hpkNvfw'||r?.predicate?.includes?.('origin:item:extravagant-parry')||r?.triggerType==='postInfo'&&r.target==='SelfEffect');
 if(candidates.length===0)return result('applied','未配置固定自身效果，使用 PF2e 的 +1／+2 持握选项。');
 if(candidates.length===1&&obsoleteParry(candidates[0]))return result('pending','匹配已知的固定 +2 映射，可移除。');
 return result('review','自身效果规则有自定义或重复分支，待 GM 确认。');
}

/** PF2e handles Parry's self-effect. The GM can remove the old fixed +2 mapping from the maintenance panel. */
export function buildBob2SwashbucklerPatreonRepairs(original,{game,includeParry=true}={}){
 const rules=copy(original),changes=[];
 if(!enabled(game)||game.modules?.get('patreon-v3')?.active!==true)return {rules,changes};
 const parry=rules?.[PARRY];
 if(includeParry&&inspectBob2Parry(rules,{game}).status==='pending'){
  const before=copy(parry.baseRules);parry.baseRules=parry.baseRules.filter(r=>!obsoleteParry(r));
  changes.push({path:PARRY+'.baseRules',before,after:copy(parry.baseRules),reason:'奢华拨挡改用 PF2e 自身效果选择 +1/+2，移除旧的固定 +2 Dueling Parry 映射。'});
 }
 const panache=rules?.[PANACHE];
 if(panache?.uuid===PANACHE&&equal(panache.source,[S.feature])&&Array.isArray(panache.handlerRules)){
  const melee=['item:melee','finisher','self:effect:panache',{or:['finisher:confident','agile','finesse']}];
  const thrown=['feat:flying-blade','item:ranged','item:thrown','target:range-increment:1',{or:['item:trait:agile','item:trait:finesse']},'finisher','self:effect:panache'];
  for(const [index,rule]of panache.handlerRules.entries()){
   const outcome=rule.triggerType==='attack-roll'?[{or:['outcome:failure','outcome:criticalFailure']}]:[];
   if(rule.type!=='handler'||rule.target!=='none'||rule.value!=='deletePanache'||!['attack-roll','damage-roll'].includes(rule.triggerType)||!equal(rule.predicate,[...melee,...outcome]))continue;
   const before=copy(rule.predicate);rule.predicate=[{or:[{and:copy(melee)},{and:copy(thrown)}]},...outcome];
   changes.push({path:`${PANACHE}.handlerRules.${index}.predicate`,before,after:copy(rule.predicate),reason:'派头消费继续由 Patreon 处理；仅补飞刀手在第一射程增量内使用灵巧或娴熟投掷武器的终结。'});
  }
 }
 return {rules,changes};
}

/** Patreon owns skill bravado and all finisher consumption; Trove owns Parry
 * misses and Unbalancing Finisher. Only explicit reaction checks grant here. */
export function createBob2SwashbucklerProvider({game,fromUuid=globalThis.fromUuid,reactionRestriction,onError=()=>{},randomId=()=>globalThis.foundry?.utils?.randomID?.()??globalThis.crypto.randomUUID()}={}){
 const scopes=new Map(),pending=new Set(),queue=new SerialActions();
 let hooks;
 const managed=actor=>enabled(game)&&actor?.type==='character'&&!!feature(actor,S.feature);
 const panaches=actor=>values(actor.items).filter(i=>i.type==='effect'&&[S.panache,S.temporary].includes(getSourceId(i)));
 const temporary=(item,actor)=>item.system.duration?.unit!=='encounter'||getSourceId(actor.items.get(item.flags?.pf2e?.grantedBy?.id))===S.temporary;
 async function clearToggle(actor,item,option){
  const rule=item.system.rules?.find(r=>r.key==='RollOption'&&r.option===option);
  if(rule?.value===true)await actor.toggleRollOption(rule.domain??'all',option,item.id,false);
 }
 async function interceptCheck(native,check,context={},event=null,callback){
  const candidate=context.actor??(context.origin?.self?context.origin.actor:context.target?.self?context.target.actor:null),worldActor=game.actors?.get(candidate?.id);
  const actor=worldActor?.uuid===candidate?.uuid?worldActor:candidate,options=new Set(context.options??[]);
  if(!managed(actor)||actor.testUserPermission?.(game.user,'OWNER')!==true||context.isReroll)return native(check,context,event,callback);
  const kind=context.type==='saving-throw'&&options.has('charmed-life')?'charmed':context.type==='attack-roll'&&context.domains?.includes('strike-attack-roll')&&options.has('item:melee')&&options.has('opportune-riposte')?'riposte':null;
  const item=kind&&feature(actor,S[kind]);if(!item)return native(check,context,event,callback);
  const option=kind==='charmed'?'charmed-life':'opportune-riposte';
  const setTrait=kind==='riposte'?riposteTrait(context,item):null;
  setTrait?.(false,options,context);context.options=options;
  const armed=()=>managed(actor)&&actor.testUserPermission(game.user,'OWNER')&&actor.items.get(item.id)===item&&getSourceId(item)===S[kind]&&item.system.rules?.some(r=>r.key==='RollOption'&&r.option===option&&r.value===true);
  // Reflexive Riposte can use a dedicated reaction outside the general budget.
  const available=()=>armed()&&checkReactionAvailable(actor,game,reactionRestriction,{dedicated:kind==='riposte'&&actor.rollOptions?.all?.['feat:reflexive-riposte']});
  if(!available()||pending.has(item.uuid)){
   options.delete(option);context.options=options;return native(check,context,event,callback);
  }
  const marker=MARKER+randomId();let selected=false,rolled=false;pending.add(item.uuid);
  scopes.set(marker,{actorUuid:actor.uuid,itemUuid:item.uuid,kind});
  try{
   const result=await rollWithNativeCheckChoice({game,Hooks:hooks,check,context,event,native,option,available,
    callback:callback&&((...args)=>{rolled=true;return callback(...args);}),
    label:kind==='charmed'?'使用快乐人生反应，本次豁免获得 +2 环境加值':'使用适时反击，确认触及内的敌人刚对你打击大失败，且反应可用',
    onChange:(value,active,ctx)=>{selected=value;setTrait?.(value,active,ctx);if(value)active.add(marker);else active.delete(marker);}});
   rolled||=result!=null;return result;
  }finally{
   scopes.delete(marker);
   try{if(selected&&rolled&&armed())await clearToggle(actor,item,option)}catch(error){onError(error)}
   finally{pending.delete(item.uuid)}
  }
 }
 function captureCheck(message,_data,_options,userId){
  const actor=message.actor,context=message.flags?.pf2e?.context,options=optionsOf(message);
  if(userId!==game.user.id||!managed(actor)||!message.isCheckRoll||!outcomes.has(context?.outcome)||context.isReroll||!Number.isFinite(message.rolls?.[0]?.total))return;
  const marker=[...options].find(o=>scopes.has(o)),scope=scopes.get(marker);
  const kind=scope?.actorUuid===actor.uuid?scope.kind:null;
  if(!kind)return;
  message.updateSource({[`flags.${ID}.swashbuckler`]:{nonce:marker.slice(MARKER.length),kind,actorUuid:actor.uuid,itemUuid:scope.itemUuid,status:'pending'}});
 }
 async function grant(actor,temporaryResult){
  const existing=panaches(actor);
  if(existing.some(i=>getSourceId(i)===S.panache&&!temporary(i,actor)&&!i.isExpired))return;
  const source=await fromUuid(S.panache);if(!source)throw Error('找不到原生派头效果。');
  const effect=source.toObject();delete effect._id;
  // Use the same Panache effect as Patreon, with native duration metadata. A
  // second GrantItem wrapper would cascade-delete an upgraded encounter effect.
  if(temporaryResult){
   const current=game.combat?.combatant?.initiative,owner=actor.combatant?.initiative;
   const rounds=Number.isFinite(current)&&Number.isFinite(owner)&&current>owner?0:1;
   effect.system.duration={unit:'rounds',value:rounds,expiry:'turn-end',sustained:false};
  }
  effect.system.start={value:game.time.worldTime,initiative:actor.combatant?.initiative??null};
  effect.flags={...effect.flags,[ID]:{...effect.flags?.[ID],swashbucklerPanache:{combatId:game.combat.id}}};
  if(existing.length)await actor.deleteEmbeddedDocuments('Item',existing.map(i=>i.id));
  await actor.createEmbeddedDocuments('Item',[effect]);
 }
 async function processCheck(message){
  const actor=message.actor;
  if(!isActiveGM(game)||!managed(actor)||!own(message)||game.messages.get(message.id)!==message)return;
  return queue.run(actor.uuid,async()=>{
   const receipt=own(message),context=message.flags?.pf2e?.context,options=optionsOf(message),user=game.users.get(author(message));
   if(!isActiveGM(game)||receipt.status!=='pending'||receipt.actorUuid!==actor.uuid||typeof receipt.nonce!=='string'||!receipt.nonce||!user?.active||actor.testUserPermission?.(user,'OWNER')!==true||!message.isCheckRoll||!Number.isFinite(message.rolls?.[0]?.total)||!outcomes.has(context?.outcome)||context.isReroll)return;
   const history=actor.flags?.[ID]?.swashbucklerChecks??[];
   if(history.includes(receipt.nonce))return;
   const kind=receipt.kind;
   if(kind==='riposte'||kind==='charmed'){
    if(!options.has(MARKER+receipt.nonce)||feature(actor,S[kind])?.uuid!==receipt.itemUuid)return;
    if(kind==='riposte'&&(context.type!=='attack-roll'||!context.domains?.includes('strike-attack-roll')||!options.has('item:melee')||!options.has('opportune-riposte')))return;
    if(kind==='charmed'&&(context.type!=='saving-throw'||!options.has('charmed-life')))return;
   }else return;
   // Claim before document mutation: duplicate hooks cannot restore spent panache.
   await actor.update({[`flags.${ID}.swashbucklerChecks`]:[...history.slice(-63),receipt.nonce]});
   await message.update({[`flags.${ID}.swashbuckler.status`]:'settling'});
   if(game.combat?.started){
    if(successful(context.outcome))await grant(actor,kind==='charmed');
    else if(kind==='riposte'&&context.outcome==='failure')await grant(actor,true);
   }
   await message.update({[`flags.${ID}.swashbuckler.status`]:'settled'});
  });
 }
 async function endEncounter(combat){
  if(!isActiveGM(game)||!enabled(game))return;
  for(const actor of new Set(values(combat.combatants).map(c=>c.actor).filter(Boolean))){
   await queue.run(actor.uuid,async()=>{
    const effects=panaches(actor).filter(i=>i.system.duration.unit==='rounds'&&i.flags?.[ID]?.swashbucklerPanache?.combatId===combat.id);
    if(effects.length)await actor.deleteEmbeddedDocuments('Item',effects.map(i=>i.id));
   });
  }
 }
 function register({Hooks}){
  if(!enabled(game))return()=>{};
  hooks=Hooks;
  const handles=[['preCreateChatMessage',Hooks.on('preCreateChatMessage',captureCheck)],['createChatMessage',Hooks.on('createChatMessage',message=>processCheck(message).catch(onError))],['deleteCombat',Hooks.on('deleteCombat',combat=>endEncounter(combat).catch(onError))]];
  return()=>{for(const[name,id]of handles)Hooks.off(name,id);scopes.clear()};
 }
 return {interceptCheck,processCheck,register};
}
