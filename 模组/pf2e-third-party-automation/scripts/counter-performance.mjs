import {MODULE_ID as ID} from './rules.mjs';
import {getSourceId,isActiveGM,publicTargetName} from './native-context.mjs';
import {SerialActions} from './runtime.mjs';
import {canSeeToken} from './card-markup.mjs';
import {BOB2_AUTOMATION_WORLDS} from './world-gates.mjs';
import {UserFacingError} from './errors.mjs';
import {reportError} from './usage-events.mjs';

export const COUNTER_PERFORMANCE_SOURCE='Compendium.pf2e.spells-srd.Item.WILXkjU5Yq3yw10r';
const TOOL='pf2e-toolbelt',KEY='counterPerformance';
const outcomes=['criticalFailure','failure','success','criticalSuccess'];
const labels=['大失败','失败','成功','大成功'];
const performances={
 acting:{label:'表演 Acting（听觉、语言、视觉）',traits:['auditory','linguistic','visual']},
 comedy:{label:'喜剧 Comedy（听觉、语言、视觉）',traits:['auditory','linguistic','visual']},
 dance:{label:'舞蹈 Dance（移动、视觉）',traits:['move','visual']},
 keyboards:{label:'键盘乐器 Keyboards（听觉、操控）',traits:['auditory','manipulate']},
 oratory:{label:'演说 Oratory（听觉、语言）',traits:['auditory','linguistic']},
 percussion:{label:'打击乐器 Percussion（听觉、操控）',traits:['auditory','manipulate']},
 singing:{label:'歌唱 Singing（听觉、语言）',traits:['auditory','linguistic']},
 strings:{label:'弦乐器 Strings（听觉、操控）',traits:['auditory','manipulate']},
 winds:{label:'管乐器 Winds（听觉、操控）',traits:['auditory','manipulate']},
};
const copy=value=>structuredClone(value),same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const values=collection=>Array.from(collection?.values?.()??collection??[]);
const helper=message=>message?.flags?.[TOOL]?.targetHelper;
const author=message=>message?.author?.id??message?.user?.id??message?.user;
const publicMessage=message=>message?.blind===false&&Array.isArray(message.whisper)&&message.whisper.length===0;
const readable=message=>publicMessage(message)&&message.visible!==false&&message.isContentVisible!==false;
const readableReceipt=message=>readable(message)||message?.visible===true&&message.isContentVisible===true;
const readableSource=message=>readable(message)&&helper(message)?.private!==true;
const sourceMatches=item=>item?.type==='spell'&&getSourceId(item)===COUNTER_PERFORMANCE_SOURCE;
const demand=(condition,text)=>{if(!condition)throw new UserFacingError(`反制表演：${text}`);};
const escape=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const link=(uuid,label,receipt=false)=>`<a href="#"${receipt?' data-counter-damage-receipt':''} data-counter-performance-message="${escape(uuid.split('.').at(-1))}">${escape(label)}</a>`;
const saveLabels={fortitude:'强韧',reflex:'反射',will:'意志'};

// The trigger must be auditory or visual, and the performance has to match it.
function performancesFor(traits){
 const auditory=traits.has('auditory'),visual=traits.has('visual');
 const need=auditory&&!visual?'auditory':visual&&!auditory?'visual':null;
 const hint=auditory&&visual?'触发效果既是听觉也是视觉的，两类表演都可以。':
  auditory?'触发效果是听觉的，下面只列听觉表演。':visual?'触发效果是视觉的，下面只列视觉表演。':
  '这张卡没有记下听觉或视觉特征。反制表演只对听觉或视觉效果有用，先确认触发效果属于哪一种，再选对应的表演。';
 return {hint,choices:Object.entries(performances).filter(([,data])=>!need||data.traits.includes(need)).map(([value,data])=>({value,label:data.label}))};
}

export function showCounterPerformanceSetup({sources,performance}){
 const [first]=sources,targetChoices=new Map();
 const sourceField=sources.length===1?`<p>触发：<strong>${escape(first.trigger)}</strong></p>`:
  `<label>触发豁免（最新在前）<select name="source">${sources.map(({key,trigger})=>`<option value="${escape(key)}">${escape(trigger)}</option>`).join('')}</select></label>`;
 function fields(source){
  const options=source.performances.map(({value,label})=>`<option value="${escape(value)}"${value===performance?' selected':''}>${escape(label)}</option>`).join('');
  const rows=source.targets.map(row=>`<label style="display:block;margin:2px 0"><input type="checkbox" name="target" value="${escape(row.uuid)}"${(targetChoices.get(row.uuid)??row.checked)?' checked':''}> ${escape(row.label)}</label>`).join('');
  return `<label>表演方式<select name="performance">${options}</select></label>
<p>${escape(source.hint)}</p>
<fieldset><legend>谁用表演结果（至少勾选一人）</legend><p>你自己和 60 尺内的盟友可以选用较好的结果。</p>${rows}</fieldset>`;
 }
 return globalThis.foundry.applications.api.DialogV2.wait({
  classes:['tpa-native-choice','tpa-counter-performance-setup'],position:{width:520},window:{title:'反制表演'},
  content:sourceField+`<div data-counter-options>${fields(first)}</div>`,
  render:(_event,dialog)=>{
   const element=dialog.element,source=element.querySelector('[name=source]');
   const controls=element.querySelector('[data-counter-options]'),cast=element.querySelector('button[data-action="cast"]');
   const updateCast=()=>{cast.disabled=!controls.querySelector('input[name="target"]:checked');};
   updateCast();
   controls.addEventListener('change',({target})=>{
    if(target.name==='performance')performance=target.value;
    if(target.name==='target'){
     targetChoices.set(target.value,target.checked);
     updateCast();
    }
   });
   source?.addEventListener('change',()=>{
    controls.innerHTML=fields(sources.find(entry=>entry.key===source.value));
    updateCast();
   });
  },
  buttons:[
   {action:'cast',label:'使用反应',default:true,callback:(_event,button)=>{
    const data=new FormData(button.form);
    return {source:data.get('source')??first.key,performance:data.get('performance'),targets:data.getAll('target')};
   }},
   {action:'manual',label:'照常施法，手动比较',callback:()=>'manual'},
   {action:'cancel',label:'取消',callback:()=>false},
  ],rejectClose:false,
 });
}

function setupSources(entries){
 const totals=new Map(),seen=new Map();
 for(const {label} of entries)totals.set(label,(totals.get(label)??0)+1);
 return entries.map(({key,label,traits,rows,candidate})=>{
  let trigger=label;
  if(totals.get(label)>1){
   const index=(seen.get(label)??0)+1;
   seen.set(label,index);
   const timestamp=candidate.message.timestamp;
   const time=Number.isFinite(timestamp)?new Date(timestamp).toLocaleTimeString('zh-CN',{hour12:false,hour:'2-digit',minute:'2-digit',second:'2-digit'}):'';
   trigger=`同名第 ${index} 条 · ${time?time+' · ':''}${label}`;
  }
  const {hint,choices}=performancesFor(traits);
  return {key,trigger,hint,performances:choices,targets:rows.map(({uuid,label,checked})=>({uuid,label,checked}))};
 });
}

function damageApplied(helper,tokenId){
 const applied=helper?.applied;
 if(!applied||typeof applied!=='object'||Array.isArray(applied))return undefined;
 if(!Object.hasOwn(applied,tokenId))return false;
 const rolls=applied[tokenId];
 if(!rolls||typeof rolls!=='object')return undefined;
 const marks=Object.entries(rolls);
 if(marks.some(([index,mark])=>/^\d+$/.test(index)&&mark===true))return true;
 return marks.every(([index,mark])=>/^\d+$/.test(index)&&mark===false)?false:undefined;
}

function damageNotice(source,row,tokenId,receipts){
 const prefix=`${ID}:source:`,marked=damageApplied(helper(source),tokenId);
 const matching=receipts.filter(receipt=>{
  const pf=receipt.flags?.pf2e;
  if(!row.actorUuid||pf?.context?.type!=='damage-taken'||pf.appliedDamage?.uuid!==row.actorUuid||pf.appliedDamage.isHealing)return false;
  const speaker=receipt.speaker;
  // A receipt without a token could belong to another token of the same actor.
  return !speaker?.scene||!speaker.token||`Scene.${speaker.scene}.Token.${speaker.token}`===row.targetUuid;
 });
 if(matching.length===1){
  const [receipt]=matching,pf=receipt.flags.pf2e,speaker=receipt.speaker;
  const markers=Array.isArray(pf.context.options)?pf.context.options.filter(option=>typeof option==='string'&&option.startsWith(prefix)):[];
  const sourceMarker=`${prefix}${source.id}:`;
  if(readableReceipt(receipt)&&`Scene.${speaker?.scene}.Token.${speaker?.token}`===row.targetUuid&&markers.length===1&&markers[0].startsWith(sourceMarker)&&/^\d+$/.test(markers[0].slice(sourceMarker.length))){
   const ref=link(receipt.uuid,'伤害结果',true);
   return pf.appliedDamage.isReverted?`${ref}已撤销。`:`如需更正，可在${ref}上使用撤销。`;
  }
 }
 if(marked===true)return 'Toolbelt 已标记此目标，是否撤销请看那次伤害结果。';
 return marked===undefined&&row.damageAlreadyApplied===true?'结算时已标记伤害，请看那次伤害结果。':'';
}

function readSave(row){
 if(!row||row.private!==false||row.rerolled||!Number.isFinite(row.value)||!Number.isInteger(row.die)||row.die<1||row.die>20||!outcomes.includes(row.success))return null;
 try{
  const roll=JSON.parse(row.roll);
  if(roll.options?.isReroll||roll.options?.domains?.includes('secret')||roll.options?.options?.includes('secret')||roll.options?.messageMode&&roll.options.messageMode!=='public'||roll.class!=='CheckRoll'||roll.options?.type!=='saving-throw'||roll.total!==row.value||outcomes[roll.options.degreeOfSuccess]!==row.success)return null;
  return roll;
 }catch{return null;}
}

// Reuse the original save's already-filtered degree adjustments. No statistic
// is rolled again, and neither the original roll JSON nor its die is changed.
export function counterPerformanceOutcome(total,die,dc,adjustments={}){
 let degree=total>=dc+10?3:total>=dc?2:total<=dc-10?0:1;
 const clamp=n=>Math.min(3,Math.max(0,n));
 degree=clamp(degree+(die===20?1:die===1?-1:0));
 const unadjusted=outcomes[degree];
 for(const key of ['all',...outcomes]){
  const adjustment=adjustments[key];
  if(!adjustment?.label||!adjustment.amount||key!=='all'&&key!==unadjusted||degree===3&&adjustment.amount===1||degree===0&&adjustment.amount===-1)continue;
  degree=typeof adjustment.amount==='number'?clamp(degree+adjustment.amount):outcomes.indexOf(adjustment.amount);
  demand(degree>=0,'原豁免成功度修正无效。');break;
 }
 return {success:outcomes[degree],unadjustedOutcome:unadjusted};
}

/** The Cast chooser is local to the casting owner. The normal usage dispatcher
 * then runs one authenticated Performance check on that owner's client. */
export function createCounterPerformance({game,fromUuid=globalThis.fromUuid,nativeCasts,runNative,chooseSetup=showCounterPerformanceSetup,damageReceiptsFor=()=>[]}={}){
 const scopes=new Map(),castQueue=new SerialActions(),queue=new SerialActions(),lastPerformance=new Map();
 const enabled=()=>BOB2_AUTOMATION_WORLDS.has(game.world?.id)&&game.system?.id==='pf2e';
 const matches=item=>enabled()&&sourceMatches(item);
 const matchCast=(item,context={})=>matches(item)&&!context.actorScan&&(context.message?!!context.message.flags?.[ID]?.counterPerformanceInput&&!!context.message.flags?.[ID]?.nativeCast:context.payment?context.payment.matchedCast===true:scopes.has(item.uuid));
 const compatible=()=>game.pf2e?.settings?.metagame?.results!==false&&game.system?.id==='pf2e'&&game.modules?.get(TOOL)?.active===true;
 const assertGM=ctx=>demand(isActiveGM(game)&&game.messages.get(ctx.message.id)===ctx.message&&author(ctx.message)===ctx.user.id&&ctx.actor.testUserPermission(ctx.user,'OWNER')&&matches(ctx.item)&&ctx.actor.items.get(ctx.item.id)===ctx.item,'施法来源、所有者或主GM已改变。');
 function visibleTarget(token){
  if(game.user.isGM)return true;
  if(!token||token.hidden)return false;
  return token.hasPlayerOwner||!token.parent?.tokenVision||!token.actor?.hasCondition?.('unnoticed','undetected');
 }
 function candidates(){
  const result=[];
  for(const message of values(game.messages).slice(-100).reverse()){
   const h=helper(message);if(!readableSource(message)||!Array.isArray(h?.targets))continue;
   for(const [variantId,variant]of Object.entries(h.saveVariants??{})){
    if(!/^[A-Za-z0-9-]+$/.test(variantId)||!Number.isFinite(variant.dc)||!['fortitude','reflex','will'].includes(variant.statistic))continue;
    const used=Object.values(message.flags?.[ID]?.[KEY]??{}).flatMap(record=>record.results??[]).map(row=>row.targetUuid);
    const targets=h.targets.filter(uuid=>typeof uuid==='string'&&/^Scene\.[^.]+\.Token\.[^.]+$/.test(uuid)&&!used.includes(uuid)&&readSave(variant.saves?.[uuid.split('.').at(-1)]));
    if(targets.length)result.push({message,variantId,variant,targets});
   }
  }
  return result.slice(0,40);
 }
 async function inspect(input){
  demand(compatible(),'需要启用 Toolbelt 的豁免结果卡。');
  const source=game.messages.get(input?.sourceMessageId),h=helper(source),variant=h?.saveVariants?.[input?.variantId];
  demand(readableSource(source)&&variant&&same({dc:variant.dc,statistic:variant.statistic,basic:variant.basic??false,item:h.item??null},input.source),'豁免卡或DC已改变。');
  demand(Array.isArray(input.targets)&&input.targets.length>0&&input.targets.length<=100&&new Set(input.targets.map(row=>row.targetUuid)).size===input.targets.length,'没有明确的原豁免目标。');
  demand(!Object.values(source.flags?.[ID]?.[KEY]??{}).some(record=>(record.results??[]).some(row=>input.targets.some(target=>target.targetUuid===row.targetUuid))),'该原豁免已经使用过反制表演。');
  for(const saved of input.targets){
   const token=await fromUuid(saved.targetUuid),row=variant.saves?.[saved.targetUuid.split('.').at(-1)];
   demand(token?.actor?.uuid===saved.actorUuid&&visibleTarget(token)&&h.targets?.includes(saved.targetUuid)&&same(row,saved.original)&&readSave(row),'豁免的目标或骰值已改变，请照卡上结果手动完成。');
  }
  return {source,h,variant};
 }
 const lookup=async uuid=>{try{return typeof uuid==='string'?await fromUuid(uuid):null;}catch{return null;}};
 // Name the save card the way the chat log shows it; never fall back to an ID.
 async function describe(candidate,caster){
  const {message,variantId,variant}=candidate,h=helper(message);
  const item=await lookup(h.item)??message.item??null;
  const traits=new Set([...(Array.isArray(h.traits)?h.traits:[]),...(Array.isArray(item?.system?.traits?.value)?item.system.traits.value:[])]);
  const tokens=[];
  for(const uuid of candidate.targets){const token=await lookup(uuid);if(token?.actor&&visibleTarget(token))tokens.push(token);}
  let speaker;
  if(message.speaker?.token){
   const token=message.token;
   if(canSeeToken(token,game.user))speaker=publicTargetName(token,{game});
  }else if(game.user.isGM||!message.speaker?.actor)speaker=message.alias;
  const names=tokens.map(token=>publicTargetName(token,{game}));
  const who=names.length>4?`${names.slice(0,4).join('、')} 等 ${names.length} 人`:names.join('、');
  const sense=[traits.has('auditory')&&'听觉',traits.has('visual')&&'视觉'].filter(Boolean).join('、');
  const label=`${[item?.name??'未命名效果',speaker&&speaker!=='目标'?speaker:null,`${saveLabels[variant.statistic]}豁免`,sense].filter(Boolean).join(' · ')}（${who}）`.slice(0,300);
  const rows=tokens.map(token=>{
   const actor=token.actor,ally=actor===caster||actor.uuid===caster.uuid||(typeof caster.isAllyOf==='function'?caster.isAllyOf(actor)===true:actor.hasPlayerOwner===true);
   const save=variant.saves[token.id],name=publicTargetName(token,{game});
   return {uuid:token.uuid,id:token.id,actorUuid:actor.uuid,checked:ally,
    label:ally?`${name}（原豁免 ${save.value}，${labels[outcomes.indexOf(save.success)]}）`:`${name}（仅在确认为盟友时勾选）`};
  }).sort((a,b)=>b.checked-a.checked);
  return {key:`${message.id}:${variantId}`,candidate,label,traits,rows};
 }
 function interceptCast(request,native){
  if(!matches(request.item))return native();
  return castQueue.run(request.item.uuid,()=>selectCast(request,native));
 }
 async function selectCast({item,options={}},native){
  if(!matches(item)||options.consume===false||options.message===false)return native();
  const mode=options.messageMode??game.settings?.get?.('core','messageMode');
  if(mode!=='public'||options.rollMode&&options.rollMode!=='publicroll'||!compatible()||!item.actor?.testUserPermission(game.user,'OWNER')||!game.users.activeGM?.id)return native();
  demand(!scopes.has(item.uuid),'本次施法选择尚未完成。');
  const caster=item.actor,described=[];
  for(const candidate of candidates()){const entry=await describe(candidate,caster);if(entry.rows.length)described.push(entry);}
  if(!described.length)return native();
  const sources=setupSources(described);
  const setup=await chooseSetup({sources,performance:lastPerformance.get(caster.uuid)});
  if(!setup)return;if(setup==='manual')return native();
  const sourceKey=setup.source??(sources.length===1?sources[0].key:null);
  const index=sources.findIndex(source=>source.key===sourceKey);
  demand(index>=0,'所选的原豁免来源无效。');
  const picked=described[index];
  const performance=setup.performance;
  demand(sources[index].performances.some(choice=>choice.value===performance),'所选表演方式与触发效果不符。');
  const chosen=new Set(Array.isArray(setup.targets)?setup.targets:[]);
  demand(chosen.size,'没有勾选任何人，本次没有施法。');
  const selectedRows=picked.rows.filter(row=>chosen.has(row.uuid));
  demand(selectedRows.length===chosen.size,'勾选的角色不在这张豁免卡上。');
  const candidate=picked.candidate;
  const targets=selectedRows.map(row=>({targetUuid:row.uuid,actorUuid:row.actorUuid,original:copy(candidate.variant.saves[row.id])}));
  const h=helper(candidate.message),input={performance,sourceMessageId:candidate.message.id,variantId:candidate.variantId,source:{dc:candidate.variant.dc,statistic:candidate.variant.statistic,basic:candidate.variant.basic??false,item:h.item??null},targets};
  await inspect(input);scopes.set(item.uuid,input);lastPerformance.set(caster.uuid,performance);
  try{return await native();}finally{scopes.delete(item.uuid);}
 }
 const captureCast=item=>matches(item)&&scopes.has(item.uuid)?copy(scopes.get(item.uuid)):undefined;
 async function executeUsage(ctx){
  const {actor,item,message}=ctx,input=message.flags?.[ID]?.counterPerformanceInput;
  if(!matches(item)||!publicMessage(message)||!message.flags?.[ID]?.nativeCast||!input)return {status:'cancelled',result:'展示卡未绑定实际反制表演施法。'};
  return queue.run(input.sourceMessageId,async()=>{
   assertGM(ctx);const prior=message.flags?.[ID]?.[KEY];
   if(prior)return {status:prior.status==='cancelled'?'cancelled':prior.status==='done'?'done':'waiting',result:prior.result??'本次已开始处理，请看卡上的结果，不能再掷骰。'};
   demand(performances[input.performance],'本次表演方式无效。');
   await inspect(input);assertGM(ctx);
   await nativeCasts.ensurePaid(ctx);assertGM(ctx);
   await message.update({[`flags.${ID}.${KEY}`]:{status:'rolling',sourceMessageId:input.sourceMessageId}});
   try{
    const performance=performances[input.performance];
    const rolled=await runNative(ctx,{type:'check',statistic:'performance',checkKind:'skill-check',itemUuid:item.uuid,sourceUuid:COUNTER_PERFORMANCE_SOURCE,action:'counter-performance',label:'反制表演',traits:[...new Set([...(item.system.traits?.value??[]),...performance.traits])],options:['action:counter-performance',`action:perform:${input.performance}`],messageMode:'public'});
    assertGM(ctx);
    if(rolled?.status==='cancelled'){
     const result='已施放反制表演并消耗聚能；表演检定已取消，豁免结果没有改动。请手动完成本次表演，不要重新施法。';
     await message.update({[`flags.${ID}.${KEY}`]:{status:'cancelled',sourceMessageId:input.sourceMessageId,result}});return {status:'cancelled',result};
    }
    const check=rolled?.check,roll=check?.rolls?.[0];
    demand(rolled?.status==='rolled'&&game.messages.get(check?.id)===check&&publicMessage(check)&&check.speaker?.actor===actor.id&&author(check)===ctx.user.id&&roll?._evaluated===true&&Number.isFinite(roll.total),'表演结果没能确认或不是公开掷骰；请手动完成，不会重新掷骰。');
    const performanceDie=roll.dice?.find(die=>die.faces===20)?.total;
    demand(Number.isInteger(performanceDie)&&performanceDie>=1&&performanceDie<=20,'表演骰读不到 d20，请手动完成。');
    const {source,h}=await inspect(input);assertGM(ctx);
    const results=[];
    for(const saved of input.targets){
     const targetId=saved.targetUuid.split('.').at(-1),original=saved.original;
     const candidate=counterPerformanceOutcome(roll.total,performanceDie,input.source.dc,original.dosAdjustments);
     const degree=outcomes.indexOf(candidate.success),originalDegree=outcomes.indexOf(original.success);
     const better=degree>originalDegree||degree===originalDegree&&roll.total>original.value;
     const outcome=better?candidate:{success:original.success,unadjustedOutcome:original.unadjustedOutcome};
     results.push({...copy(saved),performanceTotal:roll.total,performanceOutcome:candidate.success,effectiveTotal:better?roll.total:original.value,success:outcome.success,usedPerformance:better,damageAlreadyApplied:damageApplied(h,targetId)===true});
    }
    const record={settlement:'manual',castMessageUuid:message.uuid,performanceMessageUuid:check.uuid,sourceMessageUuid:source.uuid,variantId:input.variantId,dc:input.source.dc,performance:input.performance,performanceRoll:copy(roll.toJSON()),results};
    await source.update({[`flags.${ID}.${KEY}.${message.id}`]:record});assertGM(ctx);
    const result='表演已完成。';
    await message.update({
     [`flags.${ID}.${KEY}`]:{status:'done',sourceMessageUuid:source.uuid,result},
     [`flags.${ID}.counterPerformanceInput.-=targets`]:null,
     [`flags.${ID}.counterPerformanceInput.-=source`]:null,
    });
    return {status:'done',result};
   }catch(error){await message.update({[`flags.${ID}.${KEY}`]:{...message.flags[ID][KEY],status:'uncertain',result:`${error.message} 不会自动重骰或再次应用后果。`}});throw error;}
  });
 }
 function resultHTML(message){
  const flags=message.flags?.[ID],data=flags?.[KEY];if(!data||!readable(message))return '';
  if(data.status==='done'){
   const source=game.messages.get(data.sourceMessageUuid?.split('.').at(-1));
   const ref=readableSource(source)?`，${link(source.uuid,'查看原豁免')}`:'';
   const receipt=flags.usage?.status==='done'?' tpa-counter-cast-receipt':'';
   return `<p class="tpa-counter-performance${receipt}">表演已完成${ref}。</p>`;
  }
  if(data.status)return data.result&&data.result!==flags.usage?.result?`<p class="tpa-counter-performance">${escape(data.result)}</p>`:'';
  if(!readableSource(message)||!game.user.isGM&&game.pf2e?.settings?.metagame?.results===false)return '';
  const receipts=damageReceiptsFor(message);
  let manualSettlement=false;
  const sections=Object.entries(data).map(([castId,record])=>{
   if(record.sourceMessageUuid!==message.uuid)return '';
   const cast=game.messages.get(castId),check=game.messages.get(record.performanceMessageUuid.split('.').at(-1));
   if(!readable(check)||!game.user.isGM&&!readable(cast))return '';
   const manual=record.settlement==='manual';
   let visibleIndex=0;
   const rows=record.results.map(row=>{
    const [,sceneId,,tokenId]=row.targetUuid.split('.'),token=game.scenes?.get(sceneId)?.tokens?.get(tokenId);
    const save=helper(message)?.saveVariants?.[record.variantId]?.saves?.[tokenId];
    if(!game.user.isGM&&(!visibleTarget(token)||save?.private!==false))return '';
    visibleIndex++;const name=publicTargetName(token,{game});
    const before=`${row.original.value}（${labels[outcomes.indexOf(row.original.success)]}）`,after=`${row.effectiveTotal}（${labels[outcomes.indexOf(row.success)]}）`;
    const decision=record.selections?.[tokenId];
    const select=row.usedPerformance&&manual&&isActiveGM(game)?` <select aria-label="选用豁免结果" data-counter-cast="${escape(castId)}" data-counter-token="${escape(tokenId)}"><option value="">待选择</option><option value="original"${decision==='original'?' selected':''}>保留原豁免</option><option value="performance"${decision==='performance'?' selected':''}>采用表演</option></select>`:decision?` 已选：${decision==='original'?'原豁免':'表演'}。`:'';
    const performance=Number.isFinite(row.performanceTotal)?`，表演 ${row.performanceTotal}（${labels[outcomes.indexOf(row.performanceOutcome)]}）`:'';
    const advice=manual?(row.usedPerformance?'可改用表演':'保留原豁免'):`此前卡上已按 ${after}结算`;
    const notice=damageNotice(message,row,tokenId,receipts);
    return `<li>${escape(name==='目标'?`目标 ${visibleIndex}`:name)}：原豁免 ${escape(before+performance)}，${escape(advice)}。${select}${notice}</li>`;
   }).join('');
   if(!rows)return '';
   if(manual)manualSettlement=true;
   const refs=[readable(cast)&&link(cast.uuid,'施法卡'),link(check.uuid,'表演骰')].filter(Boolean);
   return `<p><strong>反制表演</strong> · ${refs.join(' · ')}</p><ul>${rows}</ul>`;
  }).join('');
  return sections?`<div class="tpa-counter-performance">${sections}${manualSettlement?'<p>GM 按选定结果手工结算伤害和状态。</p>':''}</div>`:'';
 }
 function register({Hooks}={}){
  if(!enabled())return()=>{};
  async function recordChoice(source,castId,tokenId,choice){
   demand(isActiveGM(game)&&readableSource(source)&&game.messages.get(source.id)===source&&/^[a-zA-Z0-9_-]+$/.test(castId)&&/^[a-zA-Z0-9_-]+$/.test(tokenId)&&['original','performance',''].includes(choice),'结果卡或所选结果无效。');
   const record=source.flags?.[ID]?.[KEY]?.[castId],row=record?.results?.find(r=>r.targetUuid.split('.').at(-1)===tokenId);
   const save=helper(source)?.saveVariants?.[record?.variantId]?.saves?.[tokenId];
   demand(record?.settlement==='manual'&&record.sourceMessageUuid===source.uuid&&readable(game.messages.get(record.performanceMessageUuid.split('.').at(-1)))&&row?.usedPerformance&&readSave(save)&&same(save,row.original),'豁免或表演结果已改变，请手动完成。');
   await source.update({[`flags.${ID}.${KEY}.${castId}.selections.${tokenId}`]:choice});
  }
  const hook=Hooks.on('renderChatMessageHTML',(message,html)=>{
   const element=html?.[0]??html,markup=resultHTML(message);element?.querySelector?.('.tpa-counter-performance')?.remove();
   if(markup)(element?.querySelector?.('.message-content')??element)?.insertAdjacentHTML?.('beforeend',markup);
   for(const node of element?.querySelectorAll?.('select[data-counter-cast]')??[]){
    node.addEventListener('change',()=>queue.run(message.id,()=>recordChoice(message,node.dataset.counterCast,node.dataset.counterToken,node.value)).catch(error=>reportError(error)));
   }
   for(const node of element?.querySelectorAll?.('[data-counter-performance-message]')??[])node.addEventListener('click',event=>{
    event.preventDefault();const original=game.messages.get(node.dataset.counterPerformanceMessage);
    const visible='counterDamageReceipt' in node.dataset?readableReceipt(original):readableSource(original);
    if(visible)new globalThis.CONFIG.ChatMessage.popoutClass({message:original}).render({force:true});
   });
  });return()=>Hooks.off('renderChatMessageHTML',hook);
 }
 return {matches,matchCast,resolveAction:(item,message)=>matchCast(item,message?{message}:{})?'counter-performance':null,interceptCast,captureCast,executeUsage,resultHTML,register};
}
