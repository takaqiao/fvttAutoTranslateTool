import {SALUBRIOUS_SOURCE,TREAT_WOUNDS_IMMUNITY,sourceId,values} from '../salubrious-kiss-rules.mjs';
import {WAVE_SOURCE,hasAvWaveEnergy} from '../av-wave-repair.mjs';
import {MEDIC_SOURCES} from '../medic-rules.mjs';
import {canReceiveVitalityHealing,immunityExpiry,isSuppressedItem,refocusUnsupported,wardCapacity} from './capabilities.mjs';
import {LAY_ON_HANDS} from './refocus.mjs';
import {canonicalItemSource} from './source-ids.mjs';
import {treatmentOutcomeRows} from './treatment-context.mjs';

const focusSpells=new Map([
  [LAY_ON_HANDS,{name:'圣疗',seconds:6,hpPerRank:6,acBonus:true}],
  ['Compendium.pf2e.spells-srd.Item.gSUQlTDYoLDGAsCP',{name:'疗愈赞美诗',seconds:24,hpPerRank:8,rounds:4}],
  ['Compendium.pf2e.spells-srd.Item.fAlzXtQAASaJx0mY',{name:'生命滋养',seconds:24,hpPerRank:8,rounds:4}],
  ['Compendium.pf2e.spells-srd.Item.vQuwLqtFFYt0K15N',{name:'丰饶之角',seconds:6,hpPerRank:4,dice:true}],
]);
const source=item=>canonicalItemSource(sourceId(item));
const slug=item=>item.slug??item.system?.slug;
const ongoingHealing=new Set(['Compendium.pf2e.spell-effects.Item.C1GAlZ6Gmmw0QIJN','Compendium.pf2e.spell-effects.Item.NQZ88IoKeMBsfjp7']);
const toolkits=new Set([MEDIC_SOURCES.toolkit,'Compendium.pf2e.equipment-srd.Item.SGkOHFyBbzWdBk8D']);

function hasPassiveHealing(actor,items){
  const active=item=>item&&item.isExpired!==true&&item.remainingDuration?.expired!==true&&!isSuppressedItem(item);
  return items.some(item=>active(item)&&ongoingHealing.has(source(item)))||
    values(actor.rules).some(rule=>!rule.ignored&&['FastHealing','Regeneration'].includes(rule.key)&&active(rule.item));
}

function readTreatment(game,actor,skill,assuranceSkills){
  const stat=actor.getStatistic?.(skill)??actor.skills?.[skill];
  if(!Number.isInteger(stat?.rank)||stat.rank<1||stat.rank>4||stat.proficient===false)return [];
  const trace=actor.system.skills?.[skill];
  const domains=[...new Set([...(stat.domains??[]),...(stat.data?.check?.domains??[]),'all','skill-check','check',skill,`${skill}-check`])];
  // AdjustModifier closures may spend their maxApplications even when called on a cloned modifier.
  const cardModifier=domains.some(key=>actor.synthetics?.modifierAdjustments?.[key]?.length);
  const check=cardModifier?null:stat.check,extra=['action:treat-wounds','exploration','healing','manipulate',
    'item:trait:exploration','item:trait:healing','item:trait:manipulate','check:type:skill',`check:statistic:${skill}`];
  const options=new Set(check?.createRollOptions?.({origin:actor,extraRollOptions:extra})??extra);
  options.delete('risky-surgery');
  options.delete('substitute:assurance');
  const modifiers=check?.modifiers??trace?.modifiers??stat.modifiers;
  const CheckModifier=game.pf2e?.CheckModifier;
  const adjusted=cardModifier||modifiers?.some(mod=>mod.adjustments?.length);
  const contextual=!adjusted&&CheckModifier&&Array.isArray(check?.modifiers)?new CheckModifier(skill,{modifiers},[],options):null;
  const modifier=contextual?.totalModifier??trace?.totalModifier??trace?.value??(cardModifier?Object.getOwnPropertyDescriptor(stat,'mod')?.value:stat.mod);
  if(!Number.isFinite(modifier))return [];
  const adjustments=(check?.domains??domains).flatMap(key=>actor.synthetics?.degreeOfSuccessAdjustments?.[key]??[]);
  function build(modifier,assurance){
    const params={rank:stat.rank,modifier,assurance,options};
    let rows,approximate=!!adjusted;
    try{rows=treatmentOutcomeRows({...params,adjustments})}
    catch{rows=treatmentOutcomeRows(params);approximate=true}
    return rows.map(({dc,cases},tier)=>({skill,dc,tier,modifier,assurance,cardModifier:approximate,outcomes:cases.map(c=>c.outcome)}));
  }
  const result=build(modifier,false);
  const proficiency=modifiers?.find(mod=>mod.type==='proficiency'&&mod.enabled!==false)?.modifier;
  if(assuranceSkills.has(skill)&&Number.isFinite(proficiency)){
    options.add('fortune');
    options.add('substitute:assurance');
    result.push(...build(proficiency,true));
  }
  return result;
}

function readFocusSpells(items){
  const result=[];
  for(const item of items){
    const spell=focusSpells.get(source(item));
    if(!spell||item.type!=='spell'||item.spellcasting?.isFocusPool!==true||item.system.cast?.focusPoints!==1||
       item.system.location?.uses?.max>0||!Number.isInteger(item.rank)||item.rank<1||item.rank>10)continue;
    result.push({name:spell.name,seconds:spell.seconds,constant:spell.hpPerRank*item.rank,d6:spell.dice?item.rank:0,
      divine:item.spellcasting.tradition==='divine',acBonus:spell.acBonus===true,rounds:spell.rounds??1});
  }
  return result;
}

/** Read each selected creature's prepared statistics once. The shared pool may belong to an unselected master. */
export async function readQuickActors({game,actors,hpPools,resourcesOnly=false,skipFullParty=false}){
  const members=new Map(actors.map(actor=>[actor.uuid,actor]));
  const roster=actors.map(actor=>{
    const pool=hpPools?.discover(actor)??{poolUUID:actor.uuid,ready:true};
    const master=members.get(pool.poolUUID)??game.toolbelt?.api?.shareData?.getMasterInMemory?.(actor);
    const sharedHP=master?.system?.attributes?.hp;
    const poolReady=pool.ready&&master?.uuid===pool.poolUUID&&Number.isFinite(sharedHP?.value)&&Number.isFinite(sharedHP?.max)&&
      Number.isFinite(sharedHP.unrecoverable??0);
    const hp=poolReady?sharedHP:actor.system.attributes?.hp??{value:0,max:0};
    const focus=actor.system.resources?.focus??{value:0,max:0};
    const resources={actorUUID:actor.uuid,name:actor.name,poolUUID:pool.poolUUID,poolReady,
      hp:{value:hp.value,max:hp.max,unrecoverable:hp.unrecoverable??0},focus:{value:focus.value,max:focus.max}};
    return {actor,pool,master,poolReady,hp,focus,resources};
  });
  if(resourcesOnly)return roster.map(row=>row.resources);
  const fullParty=skipFullParty&&roster.every(({poolReady,resources:{hp,focus}})=>poolReady&&
    hp.value>=Math.max(0,hp.max-hp.unrecoverable)&&Number.isFinite(focus.value)&&Number.isFinite(focus.max)&&focus.value>=focus.max);
  const passiveByPool=new Map(),inventories=new Map();
  function itemsOf(actor){
    if(!inventories.has(actor))inventories.set(actor,values(actor.items).filter(item=>!isSuppressedItem(item)));
    return inventories.get(actor);
  }
  return roster.map(({actor,pool,master,poolReady,hp,focus,resources})=>{
    const notes=[],advisories=[];
    const note=text=>{const line=`${actor.name}：${text}`;notes.push(line);return line};
    const dying=actor.isDead||actor.hasCondition?.('dying')||hp.value===0;
    if(dying)note('死亡、濒死或零 HP 的处理交给 GM。');
    if(fullParty)return {...resources,notes};
    const items=itemsOf(actor);
    const feats=items.filter(item=>item.type==='feat'),slugs=new Set(feats.map(slug));
    const wounded=actor.hasCondition?.('wounded')===true;
    const canAct=!dying&&actor.canAct!==false&&!actor.hasCondition?.('unconscious');
    if(!poolReady)note('共享生命池未能确认，HP 交给 GM 处理。');
    const refocusManual=refocusUnsupported(feats).length>0;
    if(refocusManual&&focus.value<focus.max)note('有特殊再聚能专长，请按角色卡恢复聚能点。');
    if(actor.class?.slug==='psychic'&&focus.value<focus.max)note('再聚能按每十分钟 1 点结算，此前仅以聚能点增幅时，额外恢复待 GM 确认。');
    if(feats.some(item=>source(item)===WAVE_SOURCE)&&!hasAvWaveEnergy(actor,'none'))note('热流谐摆恢复中性请用再聚能处理。');
    const assuranceSkills=new Set(feats.filter(item=>slug(item)==='assurance').map(item=>
      item.flags?.pf2e?.rulesSelections?.assurance??item.flags?.system?.rulesSelections?.assurance));
    const threePecks=feats.some(item=>source(item)===SALUBRIOUS_SOURCE)&&!refocusManual&&focus.max>0;
    const skills=['medicine'];
    if(slugs.has('chirurgeon'))skills.push('crafting');
    if(slugs.has('natural-medicine'))skills.push('nature');
    if(threePecks)skills.push('occultism');
    const trained=[];
    if(canAct)for(const skill of skills){
      try{trained.push(...readTreatment(game,actor,skill,assuranceSkills))}
      catch{note(`该角色的 ${skill} 治疗检定有特殊修正，请由 GM 处理。`)}
    }
    const toolkit=items.some(item=>item.type==='equipment'&&toolkits.has(source(item))&&item.system.quantity>0&&
      !item.system.containerId&&['worn','held'].includes(item.system.equipped?.carryType));
    const treatments=trained.filter(t=>toolkit||t.skill==='occultism');
    if(treatments.length<trained.length)advisories.push(note('未找到佩戴或持握的医疗工具包，借用工具后可从角色卡使用治疗伤势。'));
    if(slugs.has('mortal-healing')&&treatments.length)advisories.push(note('凡人医术仅对本次已受神术治疗的目标自动检定，其余目标请从角色卡使用治疗伤势，由 GM 裁定。'));
    const medicineRank=Math.max(0,...trained.filter(t=>t.skill==='medicine'||t.skill==='crafting').map(t=>t.tier+1));
    const capacity=wardCapacity({wardMedic:slugs.has('ward-medic'),medicineRank});
    const spells=canAct&&!refocusManual?readFocusSpells(items):[];
    const immunities=items.filter(item=>source(item)===TREAT_WOUNDS_IMMUNITY||
      item.flags?.['pf2e-third-party-automation']?.salubriousKiss?.kind==='immunity');
    const expiries=immunities.map(item=>immunityExpiry(item,game.time?.worldTime??0)).filter(time=>time!==null);
    const finiteExpiries=expiries.filter(Number.isFinite);
    const cooldownUnknown=expiries.some(time=>!Number.isFinite(time));
    const immunityNotes=[];
    if(cooldownUnknown)immunityNotes.push(note('治疗免疫的结束时间未知，本次跳过对其治疗伤势。'));
    const immunitiesToHealing=values(actor.attributes?.immunities).map(i=>i.type);
    const healingBlocked=immunitiesToHealing.includes('healing');
    if(healingBlocked)immunityNotes.push(note('具有治疗免疫，请由 GM 判断可用手段。'));
    if(!passiveByPool.has(pool.poolUUID)){
      const linked=new Set([actor,master].filter(Boolean));
      for(const uuid of pool.memberUUIDs??[]){
        const relative=members.get(uuid)??(uuid.startsWith('Actor.')?game.actors?.get?.(uuid.slice(6)):null);
        if(relative)linked.add(relative);
      }
      passiveByPool.set(pool.poolUUID,[...linked].some(relative=>hasPassiveHealing(relative,itemsOf(relative))));
    }
    const passiveHealing=passiveByPool.get(pool.poolUUID);
    if(passiveHealing)note('身上已有持续治疗或再生，该生命池交给原效果结算。');
    const level=actor.level??actor.system.details?.level?.value??0;
    return {
      ...resources,canAct,dying:!!dying,wounded,modeOfBeing:actor.modeOfBeing,
      cooldownExpiresAt:finiteExpiries.length?Math.max(...finiteExpiries):null,cooldownUnknown,
      vitality:canReceiveVitalityHealing(actor),healingBlocked,passiveHealing,damageManual:(hp.temp??0)>0||(hp.sp?.value??0)>0||
        (actor.hardness??0)>0||values(actor.attributes?.resistances).some(i=>i.type==='all-damage'),
      capabilities:{treatmentSkills:[...new Set(treatments.map(t=>t.skill))],wardCapacity:capacity,
        continualRecovery:slugs.has('continual-recovery'),focusHealing:spells[0]?.name??null,canRefocus:canAct&&!refocusManual&&focus.max>0},
      treatments,spells,stitchFlesh:slugs.has('stitch-flesh'),medic:slugs.has('medic-dedication'),
      magicHands:slugs.has('magic-hands')?level:null,robustHealth:slugs.has('robust-health')?level:0,
      godlessHealing:slugs.has('godless-healing')?5:0,mortalHealing:slugs.has('mortal-healing'),notes,advisories,immunityNotes,
    };
  });
}
