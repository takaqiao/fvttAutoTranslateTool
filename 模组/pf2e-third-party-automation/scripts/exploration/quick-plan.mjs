export {readQuickActors} from './quick-rules.mjs';

const TEN_MINUTES=600;
const MAX_STALLED_TREATMENTS=100;
const tierBonus=[0,10,30,50];
const missing=patient=>Math.max(0,patient.pool.limit-patient.pool.hp);
const able=actor=>actor.canAct&&!actor.dying&&actor.pool.hp>0&&!actor.pool.review;
const canHeal=patient=>patient.poolReady&&!patient.dying&&!patient.pool.review&&!patient.pool.passiveHealing&&!patient.healingBlocked&&
  patient.pool.hp>0&&missing(patient)>0;

function ordinaryPatient(healer,patient,model){
  if(model.skill==='occultism')return patient.vitality&&healer.capabilities.canRefocus;
  return patient.modeOfBeing==='living'||patient.modeOfBeing==='undead'&&healer.stitchFlesh&&model.skill==='medicine';
}

function treatmentAmount(healer,patient,model){
  const magic=(model.skill==='medicine'||model.skill==='crafting')&&healer.magicHands!=null;
  const bonus=tierBonus[model.tier]+Math.max(healer.medic?model.tier*5:0,patient.robustHealth)+
    patient.godlessHealing+(magic?healer.magicHands:0);
  return {faces:magic?10:8,bonus};
}

function bestTreatment(healer,patient,alternatives){
  let best=null;
  for(const model of healer.treatments){
    if(!ordinaryPatient(healer,patient,model)||!model.outcomes.some(degree=>degree>=2))continue;
    const {bonus,faces}=treatmentAmount(healer,patient,model);
    let score=0;
    for(const degree of model.outcomes){
      if(degree===0)score-=4.5;
      if(degree>=2)score+=Math.min(missing(patient),bonus+(faces+1)*(degree-1));
    }
    score/=model.outcomes.length;
    if(!best||score>best.score||score===best.score&&model.assurance&&!best.model.assurance){
      if(alternatives&&best?.score>0)alternatives.push(best);
      best={patient,model,score};
    }else if(alternatives&&score>0)alternatives.push({patient,model,score});
  }
  return best;
}

function rollDice(random,count,faces){
  return Array.from({length:count},()=>{
    const sample=random();
    if(!Number.isFinite(sample)||sample<0||sample>=1)throw Error('invalid-quick-rest-random');
    return Math.floor(sample*faces)+1;
  });
}
const total=dice=>dice.reduce((sum,n)=>sum+n,0);

function treatmentGroups(healer,targets,start){
  const groups=new Map();
  for(const target of targets.sort((a,b)=>b.score-a.score)){
    const {model}=target;
    if(!groups.has(model))groups.set(model,{kind:'treat-wounds',healer,targets:[],start,end:start+TEN_MINUTES,score:0,
      capacity:model.skill==='occultism'?1:healer.capabilities.wardCapacity});
    groups.get(model).targets.push(target);
  }
  return [...groups.values()];
}

function hasTreatmentSlot(duty){
  return !duty||duty.kind==='refocus'||duty.kind==='treat-wounds'&&duty.targets.length<duty.capacity;
}

function shareTreatments(proposals,scheduled,reserved,alternateChecks){
  let medical=proposals.filter(p=>p.kind==='treat-wounds');
  const doctors=new Set(medical.map(p=>p.healer));
  const spare=[...doctors].filter(h=>hasTreatmentSlot(scheduled.get(h)));
  if(doctors.size<2||!spare.length||!medical.some(p=>p.targets.some(t=>!reserved.has(t.patient.pool))))return;
  if(alternateChecks.size){
    medical=medical.filter(p=>!alternateChecks.has(p.healer));
    for(const [healer,targets] of alternateChecks)medical.push(...treatmentGroups(healer,targets,proposals[0].start));
  }
  // Each handoff fills one open slot and brings one previously unreserved pool into treatment.
  for(const healer of spare){
    const offers=medical.filter(p=>p.healer===healer);
    while(true){
      const duty=scheduled.get(healer);
      if(!hasTreatmentSlot(duty))break;
      const check=duty?.targets[0]?.model;
      const compatible=check?offers.filter(p=>p.targets[0].model===check):offers;
      let best=null;
      for(const option of medical){
        const activity=scheduled.get(option.healer);
        if(option.healer===healer||activity?.kind!=='treat-wounds'||option.capacity<activity.targets.length)continue;
        const extra=option.targets.find(t=>!reserved.has(t.patient.pool));
        if(!extra||extra.score<=0)continue;
        // Reprice the patients the Ward Medic keeps under the group's proposed check.
        const retained=activity.targets.map(t=>option.targets.find(candidate=>candidate.patient===t.patient));
        for(const [slot,assigned] of activity.targets.entries()){
          const targets=[...retained];
          targets[slot]=extra;
          if(targets.includes(undefined))continue;
          const score=targets.reduce((sum,t)=>sum+t.score,0);
          for(const offer of compatible){
            const cover=offer.targets.find(t=>t.patient.pool===assigned.patient.pool);
            if(!cover||cover.score<=0)continue;
            const gain=cover.score+score-activity.score;
            if(gain>0&&(!best||gain>best.gain))best={gain,option,targets,score,offer,cover,extra};
          }
        }
      }
      if(!best)break;
      scheduled.set(best.option.healer,{...best.option,targets:best.targets,score:best.score});
      scheduled.set(healer,{...best.offer,targets:[...(duty?.targets??[]),best.cover],score:(duty?.score??0)+best.cover.score});
      reserved.add(best.extra.patient.pool);
    }
  }
}

/** Simulate whole activities, in world seconds, on a private copy of the roster. */
export function planQuickRest(rows,{minutes,random=Math.random,startTime=0}={}){
  if(!Number.isFinite(startTime)||minutes!==undefined&&(!Number.isInteger(minutes)||minutes<0||minutes>1440))throw Error('invalid-quick-rest-time');
  const pools=new Map(),notes=new Set(),advisories=new Set(),immunities=new Map(),woundedCleared=new Set(),details=[];
  const roster=rows.map(row=>{
    const limit=Math.max(0,row.hp.max-row.hp.unrecoverable);
    let pool=pools.get(row.poolUUID);
    if(!pool){
      pool={hp:row.hp.value,limit,review:false,bestHP:row.hp.value,stalledTreatments:0};
      pools.set(row.poolUUID,pool);
    }else if(pool.hp!==row.hp.value||pool.limit!==limit)throw Error('inconsistent-quick-rest-pool');
    pool.passiveHealing||=row.passiveHealing;
    for(const note of row.notes??[])notes.add(note);
    for(const note of row.advisories??[])advisories.add(note);
    return {...row,pool,points:row.focus.value,immuneUntil:row.cooldownUnknown?Infinity:row.cooldownExpiresAt??-Infinity};
  });
  const cap=minutes===undefined?Infinity:startTime+minutes*60;
  let now=startTime,active=[],extensions=[],reason;
  const note=(actor,text)=>notes.add(`${actor.name}：${text}`);

  function settle(activity){
    const {kind,healer,targets,spell,start,end}=activity;
    const base={kind,actorUUID:healer.actorUUID,start,end};
    if(!able(healer))return;
    if(kind==='refocus'){
      const focusBefore=healer.points;
      healer.points=Math.min(healer.focus.max,healer.points+1);
      details.push({...base,focusBefore,focusAfter:healer.points});
      return;
    }
    for(const {patient,model,extendedHP} of targets){
      const {pool}=patient;
      const event={...base,patientUUID:patient.actorUUID,hpBefore:pool.hp};
      if(kind==='focus-healing'){
        event.spell=spell.name;
        if(spell.acBonus&&healer!==patient)event.acBonusUntil=end+6;
        event.focusBefore=healer.points;
        event.focusAfter=--healer.points;
        event.dice=rollDice(random,spell.d6,6);
        event.rolled=spell.constant+total(event.dice);
        pool.hp+=Math.min(missing(patient),event.rolled);
        if(spell.divine&&pool.hp>event.hpBefore)patient.divineHealingAt=end;
      }else if(kind==='extend-treatment'){
        event.rolled=extendedHP;
        pool.hp+=Math.min(missing(patient),extendedHP);
      }else{
        const {bonus,faces}=treatmentAmount(healer,patient,model);
        const face=model.assurance?10:rollDice(random,1,20)[0];
        const degree=model.outcomes[model.assurance?0:face-1];
        event.skill=model.skill;
        event.check={face,dc:model.dc,total:face+model.modifier,modifier:model.modifier,assurance:model.assurance};
        event.outcome=degree;
        event.dice=rollDice(random,degree===0?1:degree===3?4:degree===2?2:0,degree===0?8:faces);
        event.rolled=total(event.dice)+(degree>=2?bonus:0);
        if(degree===0){
          if(patient.damageManual){
            pool.review=true;
            note(patient,`治疗大失败，${event.rolled} 点伤害请结合临时 HP、耐力或减伤手动结算。`);
          }else{
            pool.hp=Math.max(0,pool.hp-event.rolled);
            if(pool.hp===0)note(patient,'治疗大失败使 HP 降至 0，请处理濒死及相关状态。');
          }
        }else if(degree>=2){
          pool.hp+=Math.min(missing(patient),event.rolled);
          if(patient.wounded){woundedCleared.add(patient.actorUUID);patient.wounded=false}
          if(missing(patient)>0&&!healer.capabilities.continualRecovery&&model.skill!=='occultism'){
            extensions.push({healer,patient,extendedHP:event.rolled,start:end});
          }
        }
        const expiresAt=start+(healer.capabilities.continualRecovery?600:3600);
        patient.immuneUntil=expiresAt;
        immunities.set(patient.actorUUID,{actorUUID:patient.actorUUID,healerUUID:healer.actorUUID,startsAt:start,expiresAt});
        if(model.skill==='nature')note(healer,'自然医疗按角色当前修正结算，野外材料加值由 GM 判定。');
        if(model.cardModifier&&!model.assurance)note(healer,'按角色卡当前检定修正结算，限次或情境修正待 GM 确认。');
      }
      event.hpAfter=pool.hp;
      event.amount=Math.abs(pool.hp-event.hpBefore);
      details.push(event);
      if(minutes===undefined){
        // A success can merely undo the last critical failure on this shared pool.
        if(pool.hp>pool.bestHP){pool.bestHP=pool.hp;pool.stalledTreatments=0}
        else if(kind==='treat-wounds'){
          pool.stalledTreatments++;
          if(pool.stalledTreatments===MAX_STALLED_TREATMENTS){
            note(patient,`连续 ${pool.stalledTreatments} 次治疗伤势后，生命值仍未超过 ${pool.bestHP}，暂停对该生命池使用治疗伤势。`);
          }
        }
      }
    }
    if(targets.some(target=>target.model?.skill==='occultism')&&healer.points<healer.focus.max){
      const focusBefore=healer.points++;
      details.push({...base,kind:'refocus',combined:true,focusBefore,focusAfter:healer.points});
    }
  }

  while(true){
    const occupied=new Set(active.map(a=>a.healer));
    const reserved=new Set(active.flatMap(a=>a.targets.map(t=>t.patient.pool)));
    const patients=roster.filter(canHeal).sort((a,b)=>missing(b)-missing(a));
    const complete=roster.every(a=>a.poolReady&&!a.pool.review&&missing(a)===0&&a.points>=a.focus.max);
    if(!active.length&&complete){reason='complete';break}
    const proposals=[];
    let wake=Infinity,beyondBudget=false;
    const propose=(kind,healer,targets,seconds,score,spell,capacity)=>{
      const end=now+seconds;
      if(end<=now)return;
      if(end<=cap)proposals.push({kind,healer,targets,start:now,end,score,spell,capacity});
      else beyondBudget=true;
    };
    const candidates=patients.filter(patient=>!reserved.has(patient.pool));
    const free=roster.filter(healer=>!occupied.has(healer)&&able(healer));
    const multipleDoctors=now+TEN_MINUTES<=cap&&candidates.length>1&&free.filter(h=>h.treatments.length).length>1;
    const alternateChecks=new Map();
    for(const healer of free){
      const medical=[];
      const alternatives=multipleDoctors&&candidates.length>2&&healer.capabilities.wardCapacity>1?[]:null;
      for(const patient of candidates){
        if(patient.pool.stalledTreatments>=MAX_STALLED_TREATMENTS)continue;
        const recentDivineHealing=Number.isFinite(patient.divineHealingAt)&&now-patient.divineHealingAt<86400;
        if(healer.mortalHealing&&!recentDivineHealing)continue;
        const until=patient.immuneUntil;
        const treatment=bestTreatment(healer,patient,until>now?null:alternatives);
        if(!treatment)continue;
        if(until>now){
          if(Number.isFinite(until)){
            if(until+TEN_MINUTES<=cap)wake=Math.min(wake,until);
            else beyondBudget=true;
          }
        }else medical.push(treatment);
      }
      if(alternatives?.length)alternateChecks.set(healer,medical.concat(alternatives));
      if(medical.length){
        if(now+TEN_MINUTES<=cap)proposals.push(...treatmentGroups(healer,medical,now));
        else beyondBudget=true;
      }
      if(healer.points>0)for(const spell of healer.spells){
        for(const patient of candidates.filter(p=>p.vitality)){
          const rounds=spell.rounds>1?Math.min(spell.rounds,Math.ceil(missing(patient)/(spell.constant/spell.rounds))):1;
          const cast=spell.rounds>1?{...spell,seconds:6*rounds,constant:spell.constant*rounds/spell.rounds}:spell;
          const gain=Math.min(missing(patient),cast.constant+cast.d6*3.5);
          if(gain>0)propose('focus-healing',healer,[{patient}],cast.seconds,gain,cast);
        }
      }
      if(healer.capabilities.canRefocus&&healer.points<healer.focus.max)propose('refocus',healer,[],TEN_MINUTES,0);
      const extended=extensions.filter(e=>e.healer===healer&&e.start===now&&candidates.includes(e.patient));
      if(extended.length)propose('extend-treatment',healer,extended,3000,
        extended.reduce((sum,t)=>sum+Math.min(missing(t.patient),t.extendedHP),0)/5);
    }
    // Rebuild Ward Medic groups after another healer reserves a patient.
    const scheduled=new Map();
    while(true){
      let chosen=null;
      for(const proposal of proposals){
        if(occupied.has(proposal.healer))continue;
        const seen=new Set(reserved);
        const targets=proposal.targets.filter(({patient})=>{
          if(seen.has(patient.pool))return false;
          seen.add(patient.pool);return true;
        }).slice(0,proposal.capacity??proposal.targets.length);
        if(proposal.targets.length&&!targets.length)continue;
        const score=proposal.capacity?targets.reduce((sum,t)=>sum+t.score,0):proposal.score;
        if(!chosen||score>chosen.score||score===chosen.score&&proposal.end<chosen.end)chosen={...proposal,score,targets};
      }
      if(!chosen)break;
      occupied.add(chosen.healer);
      for(const {patient} of chosen.targets)reserved.add(patient.pool);
      scheduled.set(chosen.healer,chosen);
    }
    if(multipleDoctors)shareTreatments(proposals,scheduled,reserved,alternateChecks);
    active.push(...scheduled.values());
    const next=active.reduce((to,activity)=>Math.min(to,activity.end),wake);
    if(!Number.isFinite(next)||next<=now){
      reason=beyondBudget?'budget':'unavailable';
      break;
    }
    now=next;
    extensions=[];
    for(const activity of active.filter(a=>a.end===now))settle(activity);
    active=active.filter(a=>a.end>now);
  }
  for(const event of details){
    if(event.acBonusUntil>now){
      const patient=roster.find(row=>row.actorUUID===event.patientUUID);
      note(patient,`圣疗的 +2 AC 状态加值尚余 ${event.acBonusUntil-now} 秒，请由 GM 处理。`);
    }
  }
  if(reason==='unavailable'&&now===startTime&&roster.every(a=>a.poolReady&&a.points>=a.focus.max&&
    (!missing(a)||a.pool.passiveHealing&&!a.dying&&!a.healingBlocked))){
    notes.add('可从世界时钟推进时间，让有持续治疗或再生的成员按原效果恢复 HP。');
  }
  for(const actor of roster){
    if(!actor.wounded||actor.dying||!actor.poolReady||actor.pool.hp!==actor.hp.max)continue;
    const members=new Set(roster.filter(a=>a.pool===actor.pool).map(a=>a.actorUUID));
    const since=details.reduce((last,event)=>event.actorUUID===actor.actorUUID||
      members.has(event.patientUUID)&&event.hpBefore!==event.hpAfter?Math.max(last,event.end):last,startTime);
    if(now-since>=TEN_MINUTES)note(actor,'已在满 HP 时静养至少十分钟，可由 GM 移除伤势。');
  }
  return {
    startTime,elapsedSeconds:now-startTime,reason,
    actors:roster.map(a=>({actorUUID:a.actorUUID,name:a.name,poolUUID:a.poolUUID,hpBefore:a.hp.value,hpAfter:a.pool.hp,
      hpMax:a.hp.max,hpLimit:a.pool.limit,focusBefore:a.focus.value,focusAfter:a.points,focusMax:a.focus.max})),
    details,immunities:[...immunities.values()].filter(i=>i.expiresAt>now),woundedCleared:[...woundedCleared],notes:[...notes],advisories:[...advisories],
  };
}
