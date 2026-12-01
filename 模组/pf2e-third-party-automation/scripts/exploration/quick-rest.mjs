import {escapeHTML} from './proposal-panel.mjs';
import {readQuickActors,planQuickRest} from './quick-plan.mjs';
import {currentResults,applyQuickDocuments} from './quick-documents.mjs';
import {values} from '../salubrious-kiss-rules.mjs';
import {UserFacingError} from '../errors.mjs';

function span(seconds){
 if(seconds<0)return `−${span(-seconds)}`;
 if(seconds%60===0)return `${seconds/60} 分钟`;
 if(seconds<60)return `${seconds} 秒`;
 return `${Math.floor(seconds/60)} 分钟 ${seconds%60} 秒`;
}
const reasons={complete:'已达到恢复目标',budget:'剩余时限不足以完成下一项活动',unavailable:'剩余目标需要 GM 处理',changed:'世界时钟返回时仍有成员未达到恢复目标',partial:'休息结算中断'};

function partialClock(result){
 const {elapsedSeconds,requestedSeconds,worldDeltaSeconds}=result;
 if(!Number.isFinite(worldDeltaSeconds))return '读不到世界时间，请看一眼日历。';
 if(requestedSeconds===0)return worldDeltaSeconds===0?'时间没有推进。':`这次休息没有推进时间，但时间变了 ${span(worldDeltaSeconds)}，请看一眼日历。`;
 if(elapsedSeconds===null)return `已请求推进 ${span(requestedSeconds)}，没能确认结果；时间实际推进了 ${span(worldDeltaSeconds)}，请看一眼日历。`;
 if(elapsedSeconds===worldDeltaSeconds)return `时间推进了 ${span(elapsedSeconds)}。`;
 return `时间推进了 ${span(worldDeltaSeconds)}，其中 ${span(worldDeltaSeconds-elapsedSeconds)} 不是这次休息造成的，请看一眼日历。`;
}

function recoveryNotes(rows,plan,actual){
 const hidden=new Set(rows.flatMap(row=>row.immunityNotes??[]));
 for(const [i,row] of rows.entries()){
  if(!row.immunityNotes?.length||!row.poolReady||row.dying||row.passiveHealing)continue;
  const target=plan.actors[i],observed=actual[i];
  if(target.hpAfter<target.hpLimit&&Number.isFinite(observed.hpAfter)&&observed.hpAfter<observed.hpLimit){
   for(const note of row.immunityNotes)hidden.delete(note);
  }
 }
 return plan.notes.filter(note=>!hidden.has(note));
}

function writeNotes(writes,worldTime){
 return writes.map(write=>{
  const status=write.status==='confirmed'?'已确认':write.status==='unconfirmed'?'已发送，没确认是否写入':'未发送';
  let observed;
  try{observed=write.observe?.(worldTime)}catch{observed='当前状态无法读取'}
  return `${status}：${write.label}${observed?`（${observed}）`:''}。`;
 });
}

function resourceSummary(result,plan,writes) {
 // One table row per member: HP and focus share it; a shared HP pool repeats on each member.
 const changes=[],cells=new Map(),pools=new Map(),readbacks=new Set();
 const planned=new Map(plan.actors.map(row=>[row.actorUUID,row]));
 const updates=new Map(writes.filter(write=>write.method==='update').map(write=>[write.actor.uuid,write]));
 function add(members,field){
  const actor=members[0],name=members.map(row=>row.name).join('、');
  const hp=field==='hp',kind=hp?(members.length>1?'共享 HP':'HP'):'聚能';
  const owner=hp?actor.poolUUID:actor.actorUUID,path=hp?'system.attributes.hp.value':'system.resources.focus.value';
  const update=updates.get(owner);
  const intended=update?.args[0][path],unconfirmed=intended!==undefined&&update.status==='unconfirmed';
  const before=actor[field+'Before'],after=actor[field+'After'],max=actor[field+'Max'],limit=hp?actor.hpLimit:max;
  const expected=planned.get(actor.actorUUID)[field+'After'];
  const cap=limit!==null&&limit<max?`（可恢复至 ${limit}）`:'';
  const value=after===null?'读不到':`${after} / ${max??'读不到'}${cap}`;
  for(const member of members)cells.set(member.actorUUID,{...cells.get(member.actorUUID),[field]:members.length>1?`${value}（共享）`:value});
  const knownBefore=Number.isFinite(before);
  const changedByClock=result.status==='complete'&&knownBefore&&Number.isFinite(after)&&Number.isFinite(expected)&&after!==expected;
  const computed=changedByClock?`（快休结算为 ${expected} ${hp?'HP':'聚能'}）`:'';
  if(changedByClock)readbacks.add(`${name} 的${kind}休息结算为 ${expected}，时钟返回时为 ${after}。`);
  const unknown=!knownBefore||after===null||limit===null;
  if(before===after&&!unconfirmed&&!unknown&&!changedByClock&&after>=limit)return;
  const delta=knownBefore&&after!==null&&before!==after?`${before} → `:'';
  const start=knownBefore?'':' · 读不到原值';
  let pending='';
  if(unconfirmed)pending=knownBefore&&after!==intended?` · 没确认是否写入（请求 ${intended}），请看角色卡`:' · 没确认是否写入，请看角色卡';
  else if(intended!==undefined&&!update.status)pending=' · 尚未写入';
  else if(result.status==='partial'&&knownBefore&&after>before&&intended===after&&update.status==='confirmed'){
   pending=after<limit?' · 已恢复部分':' · 已恢复';
  }else if(after!==null&&limit===null)pending=' · 请看角色卡';
  else if(after!==null&&after<limit)pending=' · 待恢复';
  changes.push(`${name} · ${kind} ${delta}${value}${start}${pending}${computed}`);
 }
 for(const actor of result.actors){
  if(!pools.has(actor.poolUUID))pools.set(actor.poolUUID,[]);
  pools.get(actor.poolUUID).push(actor);
 }
 for(const group of pools.values()){
  const first=group[0],update=updates.get(first.poolUUID);
  const unconfirmed=update?.status==='unconfirmed'&&update.args[0]['system.attributes.hp.value']!==undefined;
  const same=group.length>1&&!unconfirmed&&group.every(row=>['hpBefore','hpAfter','hpMax','hpLimit'].every(
   field=>Number.isFinite(row[field])&&row[field]===first[field]));
  if(same)add(group,'hp');
  else for(const row of group)add([row],'hp');
 }
 for(const row of result.actors){
  if(row.focusMax===0&&row.focusBefore===0&&row.focusAfter===0)continue;
  add([row],'focus');
 }
 if(result.status==='partial')for(const write of writes){
  if(write.method!=='update'&&write.status!=='confirmed')changes.push(`${write.label} · ${write.status==='unconfirmed'?'没确认是否写入':'尚未处理'}`);
 }
 const rows=result.actors.map(row=>{
  const cell=cells.get(row.actorUUID)??{};
  return `<tr><td>${escapeHTML(row.name)}</td><td>${escapeHTML(cell.hp??'—')}</td><td>${escapeHTML(cell.focus??'—')}</td></tr>`;
 }).join('');
 return {changes,rows,readbacks};
}

function summary(result,plan,{changes,rows,readbacks},advisories,writeDetails) {
 const names=new Map(result.actors.map(row=>[row.actorUUID,row.name]));
 const details=[];
 const treatmentSkills={medicine:'医疗',nature:'自然',crafting:'手艺',occultism:'神秘'};
 for(const action of plan.details){
  const actor=names.get(action.actorUUID),patient=names.get(action.patientUUID);
  const at=span(action.end-plan.startTime);
  if(action.kind==='refocus'){
   const recovery=`再聚能，恢复 ${action.focusAfter-action.focusBefore} 点聚能（${action.focusBefore} → ${action.focusAfter}）`;
   // The planner records the combined refocus immediately after its single Three Pecks treatment.
   if(action.combined)details[details.length-1]+=`，同时${recovery}`;
   else details.push(`${at} · ${actor} ${recovery}`);
   continue;
  }
  let title=action.spell??'延长治疗';
  if(action.kind==='treat-wounds'){
   const treatment=action.skill==='occultism'?'仙露三吻':'治疗伤势';
   title=`${treatment}（${treatmentSkills[action.skill]}）`;
  }
  const check=action.check;
  const roll=check?`，${check.assurance?'驾轻就熟':'d20'} ${check.face}，合计 ${check.total} / DC ${check.dc}（${['大失败','失败','成功','大成功'][action.outcome]}）`:'';
  const dice=action.dice?.length?`，骰面 ${action.dice.join('、')}`:'';
  const cost=action.kind==='focus-healing'?`，消耗 ${action.focusBefore-action.focusAfter} 点聚能（${action.focusBefore} → ${action.focusAfter}）`:'';
  details.push(`${at} · ${actor} 对${patient}使用${title}${roll}${dice}，HP ${action.hpBefore} → ${action.hpAfter}${cost}`);
 }
 const list=lines=>lines.length?`<ul>${lines.map(line=>`<li>${escapeHTML(line)}</li>`).join('')}</ul>`:'';
 const fold=(title,lines)=>lines.length?`<details><summary>${title}（${lines.length}）</summary>${list(lines)}</details>`:'';
 const clock=result.status==='partial'?partialClock(result):`时间推进了 ${span(result.elapsedSeconds)}。`;
 const state=`<details><summary>全员状态（${result.actors.length}）</summary><table><thead><tr><th>成员</th><th>HP</th><th>聚能</th></tr></thead><tbody>${rows}</tbody></table></details>`;
 const warnings=result.notes.filter(note=>!advisories.has(note)&&!readbacks.has(note)&&!writeDetails.includes(note));
 const outcome=reasons[result.reason]+'。';
 return `<h3>探索 · 快速休息</h3><p>${escapeHTML(clock)}${escapeHTML(outcome)}</p>`+
  list(changes)+list(warnings)+state+
  fold('写入与读回',writeDetails)+fold('其他提示',[...advisories])+fold(result.status==='partial'?'本次试算':'行动与掷骰',details);
}

export function createQuickRest({game,fromUuid,hpPools,random=Math.random,checkClock,
 ChatMessage=globalThis.CONFIG?.ChatMessage?.documentClass??globalThis.ChatMessage}) {
 let busy=false;
 function checkGM(){
  if(!game.user?.isGM)throw new UserFacingError('请由 GM 结算快速休息。');
  if(game.system?.id!=='pf2e'||game.combat?.started)throw new UserFacingError('快速休息只能在 PF2e 的遭遇外进行。');
 }
 function checkConnection(){
  if(game.socket?.connected===false)throw new UserFacingError('连接已断开');
 }
 async function getActors(uuids){
  if(uuids===undefined)return values(game.actors?.party?.members).filter(actor=>actor?.system?.attributes?.hp);
  if(!Array.isArray(uuids))throw Error('参与角色名单无效。');
  return Promise.all([...new Set(uuids)].map(async uuid=>{
   const actor=typeof uuid==='string'&&await fromUuid(uuid);
   if(!actor?.system?.attributes?.hp||actor.uuid!==uuid)throw new UserFacingError('有参与角色已不可用，请重新打开休息窗口。');
   return actor;
  }));
 }
 async function describe(uuids,{resourcesOnly=false}={}){
  checkGM();
  const expectedTime=game.time.worldTime;
  const actors=await getActors(uuids);
  const rows=await readQuickActors({game,actors,hpPools,resourcesOnly});
  checkGM();
  return {expectedTime,actors:rows};
 }

 async function settle({actorUUIDs,minutes}){
  checkGM();
  checkConnection();
  if(minutes!==undefined&&(!Number.isInteger(minutes)||minutes<0||minutes>1440))throw new UserFacingError('时间上限须为 0 至 1440 的整数分钟。');
  const gmId=game.user.id,startTime=game.time?.worldTime;
  if(!Number.isFinite(startTime))throw Error('无法读取世界时钟。');
  function guard(){
   checkGM();
   checkConnection();
   if(game.user.id!==gmId)throw Error('结算期间 GM 已改变。');
   if(game.time.worldTime!==startTime)throw new UserFacingError('结算期间世界时间已变化。');
   checkClock?.();
   if(typeof game.time.advance!=='function')throw Error('无法调用世界时钟。');
  }
  const actors=await getActors(actorUUIDs);
  const rows=await readQuickActors({game,actors,hpPools,skipFullParty:true});
  guard();
  const plan=planQuickRest(rows,{minutes,startTime,random});
  if(!plan.elapsedSeconds)return {...plan,status:'noop',notes:[reasons[plan.reason],...recoveryNotes(rows,plan,plan.actors)]};

  const documents=new Map(actors.map(actor=>[actor.uuid,actor]));
  for(const row of rows)if(!documents.has(row.poolUUID))documents.set(row.poolUUID,await fromUuid(row.poolUUID));
  const writes=[],notes=[],writeDetails=[],advisories=new Set(plan.advisories);
  let requestedSeconds=0,elapsedSeconds=0,status='complete';
  try{
   const restId=globalThis.foundry?.utils?.randomID?.()??crypto.randomUUID();
   await applyQuickDocuments({game,plan,rows,documents,hpPools,fromUuid,guard,restId,writes});
   guard();
   const end=startTime+plan.elapsedSeconds;
   requestedSeconds=plan.elapsedSeconds;elapsedSeconds=null;
   const acknowledged=await game.time.advance(requestedSeconds);
   if(acknowledged!==end)throw Error('推进世界时钟的请求未得到预期回执。');
   elapsedSeconds=requestedSeconds;
   if(game.time.worldTime!==end)throw Error('世界时钟返回的时间与本次休息不符。');
  }catch(error){
   if(!requestedSeconds&&!writes.some(write=>write.status))throw error;
   status='partial';
   writeDetails.push(`结算中断：${error?.message??error??'没有收到操作回执'}`,...writeNotes(writes,game.time.worldTime));
   notes.push(...writeDetails);
  }

  const actual=currentResults(rows,documents,hpPools,notes);
  notes.push(...recoveryNotes(rows,plan,actual));
  const result={status,reason:status==='partial'?'partial':plan.reason,startTime,
   elapsedSeconds,requestedSeconds,worldDeltaSeconds:game.time.worldTime-startTime,actors:actual,notes};
  const resources=resourceSummary(result,plan,writes);
  if(status==='partial'){
   if(elapsedSeconds===null)notes.push('请看一眼日历；少走了时间就手动补上。');
   else if(result.worldDeltaSeconds!==elapsedSeconds)notes.push('请看一眼日历和角色卡。');
   else if(actual.some(row=>Number.isFinite(row.hpAfter)&&row.hpAfter<row.hpLimit||Number.isFinite(row.focusAfter)&&row.focusAfter<row.focusMax)){
    notes.push('先查看待处理成员的角色卡。确认仍有缺口后，可从角色表重新打开「快速休息」。');
   }else notes.push('请在角色卡上看一眼本次写入的资源、效果和状态。');
  }
  if(status==='complete'){
   const unfinished=actual.some(row=>row.hpAfter===null||row.hpAfter<row.hpLimit||row.focusAfter===null||row.focusAfter<row.focusMax);
   if(result.reason==='complete'&&unfinished)result.reason='changed';
   else if(!unfinished&&resources.readbacks.size&&actual.every(row=>Number.isFinite(row.hpBefore)&&Number.isFinite(row.focusBefore)))result.reason='complete';
   notes.push(...resources.readbacks);
  }
  result.summaryHTML=summary(result,plan,resources,advisories,writeDetails);
  try{
   if(!gmId||!game.user?.isGM||game.user.id!==gmId)throw Error('无法确认本次休息的 GM');
   checkConnection();
   if(typeof ChatMessage?.create!=='function')throw Error('无法创建聊天消息');
   const message=await ChatMessage.create({author:gmId,whisper:[gmId],sound:null,content:result.summaryHTML});
   if(!message?.id)throw Error('没有收到聊天消息回执');
   result.messageId=message.id;
   result.summarySaved=true;
  }catch(error){
   result.summarySaved=false;
   notes.push(`GM 私聊汇总未确认：${error?.message??error??'没有收到聊天消息回执'}。`);
   result.summaryHTML=summary(result,plan,resources,advisories,writeDetails);
  }
  return result;
 }
 async function submit(request={}){
  if(busy)throw new UserFacingError('本窗口已在结算快速休息。');
  busy=true;
  try{return await settle(request)}
  finally{busy=false}
 }
 return {describe,submit,isRunning:()=>busy};
}
