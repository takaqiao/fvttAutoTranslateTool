import {test} from 'node:test';
import assert from 'node:assert/strict';
import {planQuickRest,readQuickActors} from '../../scripts/exploration/quick-plan.mjs';
import {LAY_ON_HANDS} from '../../scripts/exploration/refocus.mjs';
import {SALUBRIOUS_SOURCE,TREAT_WOUNDS_IMMUNITY} from '../../scripts/salubrious-kiss-rules.mjs';
import {WAVE_SOURCE} from '../../scripts/av-wave-repair.mjs';

const feat=(slug,extra={})=>({type:'feat',slug,...extra});
const stat=(rank,mod,proficiency)=>({rank,mod,modifiers:[{type:'proficiency',modifier:proficiency}]});
const spell=(sourceId,rank,extra={})=>({type:'spell',rank,sourceId,spellcasting:{isFocusPool:true},system:{cast:{focusPoints:1}},...extra});
const hands=rank=>spell(LAY_ON_HANDS,rank);
const hymn=rank=>spell('Compendium.pf2e.spells-srd.Item.gSUQlTDYoLDGAsCP',rank);
const forbidden=()=>assert.fail('unexpected write or actor lookup');
function actor(id,{hp=30,max=30,unrecoverable=0,temp=0,focus=0,focusMax=0,level=5,skills={},items=[],conditions=[],mode='living',toolkit=true}={}){
  const health={value:hp,max,unrecoverable,temp,negativeHealing:mode==='undead'};
  if(toolkit&&Object.keys(skills).length)items=[...items,{type:'equipment',sourceId:'Compendium.pf2e.equipment-srd.Item.s1vB3HdXjMigYAnY',
    system:{quantity:1,equipped:{carryType:'held'}}}];
  return {uuid:'Actor.'+id,name:id,level,skills,items,modeOfBeing:mode,attributes:{hp:health,immunities:[],resistances:[]},
    system:{attributes:{hp:health},resources:{focus:{value:focus,max:focusMax}}},hasCondition:slug=>conditions.includes(slug),
    getStatistic:skill=>skills[skill],update:forbidden,createEmbeddedDocuments:forbidden};
}
async function read(actors,options={}){
  return readQuickActors({actors,game:{time:{worldTime:0,advance:forbidden},actors:{values:forbidden},...options.game},hpPools:options.hpPools});
}
const noRoll=()=>assert.fail('unexpected roll');
const normal={random:()=>0.5};
const byId=(plan,id)=>plan.actors.find(a=>a.name===id);
const types=(plan,kind)=>plan.details.filter(e=>e.kind===kind);

test('full recoverable HP and full focus cost no game time, dice or input mutations',async()=>{
  const rows=await read([actor('A',{hp:25,max:30,unrecoverable:5,focus:1,focusMax:1,skills:{medicine:stat(1,7)}})]);
  const before=structuredClone(rows),plan=planQuickRest(rows,{startTime:-3000,random:noRoll});
  assert.equal(plan.reason,'complete');assert.equal(plan.elapsedSeconds,0);assert.deepEqual(plan.details,[]);
  assert.equal(byId(plan,'A').hpLimit,25);assert.deepEqual(rows,before);
});

test('unreachable injuries and dead or dying patients do not stop another character from refocusing',async()=>{
  const rows=await read([actor('Zero',{hp:0}),actor('No doctor',{hp:5}),actor('Caster',{focusMax:2})]);
  const plan=planQuickRest(rows,{random:noRoll});
  assert.equal(plan.reason,'unavailable');assert.equal(plan.elapsedSeconds,1200);
  assert.equal(byId(plan,'Caster').focusAfter,2);assert.match(plan.notes.join(),/零 HP/);
  const noActions=planQuickRest(rows.slice(0,2),{random:noRoll});
  assert.equal(noActions.elapsedSeconds,0);assert.equal(noActions.reason,'unavailable');
});

test('ordinary treatment and its extensions can fill a pool over more than a day unless minutes are specified',async()=>{
  const rows=await read([actor('Doc',{skills:{medicine:stat(1,8)}}),actor('P',{hp:1,max:501})]);
  const full=planQuickRest(rows,normal);
  assert.equal(full.reason,'complete');assert.equal(byId(full,'P').hpAfter,501);assert.equal(full.elapsedSeconds,25*3600);
  assert.equal(types(full,'treat-wounds').length,25);assert.equal(types(full,'extend-treatment').length,25);
  for(const minutes of [0,120,1440]){
    const plan=planQuickRest(rows,{minutes,random:minutes?normal.random:noRoll});
    assert.equal(plan.reason,'budget');assert.equal(plan.elapsedSeconds,minutes*60);
    assert.equal(byId(plan,'P').hpAfter,1+minutes/60*20);
  }
  for(const minutes of [-1,1441,1.5,Infinity,null,'120'])assert.throws(()=>planQuickRest(rows,{minutes}),/invalid-quick-rest-time/);
});

test('ordinary failures can be retried after immunity expires until a roll heals the patient',async()=>{
  const rows=await read([actor('Doc',{skills:{medicine:stat(1,8)}}),actor('P',{hp:27})]);
  let rolls=0;
  const plan=planQuickRest(rows,{random:()=>++rolls<=4?0.25:0.5});
  assert.equal(plan.reason,'complete');assert.equal(plan.elapsedSeconds,4*3600+600);
  assert.deepEqual(types(plan,'treat-wounds').map(e=>[e.outcome,e.hpAfter]),[[1,27],[1,27],[1,27],[1,27],[2,30]]);
});

test('an unlimited rest stops futile treatment even when successes undo alternating critical failures',async()=>{
  const doc=actor('Doc',{skills:{medicine:stat(1,8)},items:[feat('continual-recovery')]});
  const patient=actor('P',{hp:20}),partner=actor('E',{hp:20}),caster=actor('Caster',{focusMax:3});
  const rows=await read([doc,patient,partner,caster],{hpPools:{discover:a=>({poolUUID:a===partner?patient.uuid:a.uuid,ready:true})}});
  const samples=[0,0.20,0.50,0,0]; // Take 2 damage, then heal 2 HP.
  let rolls=0;
  const plan=planQuickRest(rows,{random:()=>{assert.ok(rolls<500,'treatment never stopped');return samples[rolls++%samples.length]}});
  assert.equal(plan.reason,'unavailable');assert.equal(byId(plan,'Caster').focusAfter,3);
  const treated=types(plan,'treat-wounds');
  assert.equal(treated.length,100);assert.ok(treated.some(e=>e.outcome===2));assert.ok(treated.some(e=>e.outcome===0));
  assert.equal(byId(plan,'P').hpAfter,treated.at(-1).hpAfter);assert.equal(byId(plan,'E').hpAfter,byId(plan,'P').hpAfter);
  assert.match(plan.notes.join(),/连续 100 次治疗伤势/);
});

test('a stalled patient leaves the doctor free to treat another patient after their immunity expires',async()=>{
  const stitch=actor('Stitch',{skills:{medicine:stat(1,8)},items:[feat('stitch-flesh'),feat('continual-recovery')]});
  const doctor=actor('Doc',{skills:{medicine:stat(1,18)}});
  const undead=actor('Undead',{hp:20,mode:'undead'}),waiting=actor('Waiting',{hp:29,items:[{
    type:'effect',sourceId:TREAT_WOUNDS_IMMUNITY,system:{start:{value:0},duration:{value:20,unit:'hours'}}}]});
  let rolls=0;
  const plan=planQuickRest(await read([stitch,doctor,undead,waiting]),{random:()=>{assert.ok(++rolls<200);return 0.25}});
  assert.equal(plan.reason,'unavailable');assert.equal(plan.elapsedSeconds,20*3600+600);
  assert.equal(byId(plan,'Undead').hpAfter,20);assert.equal(byId(plan,'Waiting').hpAfter,30);
  assert.equal(types(plan,'treat-wounds').at(-1).patientUUID,waiting.uuid);
});

test('stopping futile checks still permits focus healing and refocusing for the same pool',async()=>{
  const doc=actor('Doc',{skills:{medicine:stat(1,8)},focus:1,focusMax:1,items:[feat('continual-recovery'),hands(1)]});
  let rolls=0;
  const plan=planQuickRest(await read([doc,actor('P',{hp:20})]),{random:()=>{assert.ok(++rolls<300);return 0.25}});
  assert.equal(plan.reason,'complete');assert.equal(byId(plan,'P').hpAfter,30);assert.equal(byId(plan,'Doc').focusAfter,1);
  assert.ok(types(plan,'treat-wounds').length>=100);assert.deepEqual(types(plan,'focus-healing').map(e=>e.amount),[6,4]);
});

test('a healing activity that cannot advance HP or time leaves other actors free to refocus',async()=>{
  const rows=await read([actor('Healer',{focus:1,focusMax:1,items:[hands(1)]}),actor('Patient',{hp:20}),actor('Caster',{focusMax:1})]);
  for(const change of [{constant:0},{seconds:0}]){
    const unusable=structuredClone(rows);
    Object.assign(unusable[0].spells[0],change);
    const plan=planQuickRest(unusable,{random:noRoll});
    assert.equal(plan.reason,'unavailable');assert.equal(plan.elapsedSeconds,600);assert.equal(byId(plan,'Patient').hpAfter,20);
    assert.deepEqual(plan.details.map(e=>e.kind),['refocus']);assert.equal(byId(plan,'Caster').focusAfter,1);
  }
});

test('explicit time still permits ongoing unsuccessful attempts while an impossible check costs no time',async()=>{
  const doc=actor('Doc',{skills:{medicine:stat(1,8)},items:[feat('continual-recovery')]});
  const patient=actor('P',{hp:20});
  const capped=planQuickRest(await read([doc,patient]),{minutes:1440,random:()=>0.25});
  assert.equal(capped.reason,'budget');assert.equal(capped.elapsedSeconds,86400);assert.equal(types(capped,'treat-wounds').length,144);
  assert.equal(byId(capped,'P').hpAfter,20);
  const impossible=planQuickRest(await read([actor('Doc',{skills:{medicine:stat(1,-50)}}),patient]),{random:noRoll});
  assert.equal(impossible.reason,'unavailable');assert.equal(impossible.elapsedSeconds,0);assert.equal(byId(impossible,'P').hpAfter,20);
});

test('two Ward Medics each treat two separate injuries while a patient refocuses',async()=>{
  const doc=id=>actor(id,{skills:{medicine:stat(2,10)},items:[feat('ward-medic')]});
  const patients=[1,2,3,4].map(n=>actor(String(n),{hp:29,focusMax:n===1?1:0,conditions:['wounded']}));
  const plan=planQuickRest(await read([doc('A'),doc('B'),...patients]),{minutes:20,...normal});
  assert.equal(plan.elapsedSeconds,600);assert.equal(plan.reason,'complete');
  const treated=types(plan,'treat-wounds');
  assert.equal(treated.length,4);assert.equal(new Set(treated.map(e=>e.patientUUID)).size,4);
  assert.equal(treated.filter(e=>e.actorUUID==='Actor.A').length,2);assert.equal(types(plan,'refocus').length,1);
  assert.equal(plan.woundedCleared.length,4);assert.equal(plan.immunities.length,4);
});

test('a Stitch Flesh doctor and a second doctor can finish both patients in either roster order',async()=>{
  const generalist=actor('Generalist',{skills:{medicine:stat(1,8)}});
  const living=actor('Living',{hp:16,max:20}),undead=actor('Undead',{hp:17,max:20,mode:'undead'});
  for(const skills of [{medicine:stat(1,8)},{medicine:stat(1,12)},{medicine:stat(1,8),nature:stat(1,15)}]){
    const specialist=actor('Specialist',{skills,items:[feat('stitch-flesh'),feat('natural-medicine')]});
    for(const doctors of [[specialist,generalist],[generalist,specialist]]){
      const plan=planQuickRest(await read([...doctors,living,undead]),{minutes:10,...normal});
      const treated=types(plan,'treat-wounds');
      assert.deepEqual(treated.map(e=>[e.actorUUID,e.patientUUID,e.start,e.end]).sort(),[
        ['Actor.Generalist','Actor.Living',0,600],['Actor.Specialist','Actor.Undead',0,600]]);
      assert.equal(plan.reason,'complete');assert.equal(plan.immunities.length,2);
    }
  }
});

test('the more beneficial injury keeps its doctor when another doctor is unavailable or too weak',async()=>{
  const specialist=actor('Specialist',{skills:{medicine:stat(2,16)},items:[feat('stitch-flesh')]});
  const living=actor('Living',{hp:1,max:50}),undead=actor('Undead',{hp:29,mode:'undead'});
  const untrained=actor('Untrained'),novice=actor('Novice',{skills:{medicine:stat(1,4)}});
  for(const other of [untrained,novice]){
    const plan=planQuickRest(await read([specialist,other,living,undead]),{minutes:10,...normal});
    assert.deepEqual(types(plan,'treat-wounds').map(e=>[e.actorUUID,e.patientUUID]),[['Actor.Specialist','Actor.Living']]);
  }
});

test('a Ward Medic can leave one living patient to another doctor and fill both slots',async()=>{
  const ward=actor('Ward',{skills:{medicine:stat(2,12)},items:[feat('ward-medic'),feat('stitch-flesh')]});
  const second=actor('Second',{skills:{medicine:stat(1,8)}});
  const first=actor('First',{hp:25}),other=actor('Other',{hp:26}),undead=actor('Undead',{hp:27,mode:'undead'});
  const eidolon=actor('Eidolon',{hp:25});
  const hpPools={discover:a=>({poolUUID:a===eidolon?first.uuid:a.uuid,ready:true})};
  const plan=planQuickRest(await read([ward,second,first,eidolon,other,undead],{hpPools}),{minutes:10,...normal});
  const treated=types(plan,'treat-wounds');
  assert.equal(plan.reason,'complete');assert.equal(treated.filter(e=>e.actorUUID===ward.uuid).length,2);
  assert.equal(treated.find(e=>e.patientUUID===undead.uuid).actorUUID,ward.uuid);
  assert.equal(treated.length,3);assert.equal(plan.immunities.length,3);
  assert.equal(treated.filter(e=>[first.uuid,eidolon.uuid].includes(e.patientUUID)).length,1);
});

test('a Ward Medic keeps one check for the group even when another doctor can cover a patient',async()=>{
  const ward=actor('Ward',{skills:{medicine:stat(2,8),nature:stat(2,18)},
    items:[feat('ward-medic'),feat('stitch-flesh'),feat('natural-medicine')]});
  const second=actor('Second',{skills:{medicine:stat(1,8)}});
  const rows=await read([ward,second,actor('First',{hp:25}),actor('Other',{hp:26}),actor('Undead',{hp:27,mode:'undead'})]);
  const plan=planQuickRest(rows,{minutes:10,...normal});
  assert.deepEqual(types(plan,'treat-wounds').map(e=>[e.actorUUID,e.patientUUID,e.skill]),[
    [ward.uuid,'Actor.First','nature'],[ward.uuid,'Actor.Other','nature']]);
});

test('two Ward Medics can use both their slots for living and undead patients',async()=>{
  const stitch=actor('Stitch',{skills:{medicine:stat(2,13)},items:[feat('ward-medic'),feat('stitch-flesh')]});
  const ward=actor('Ward',{skills:{medicine:stat(2,8)},items:[feat('ward-medic')]});
  const patients=[actor('L5',{hp:25}),actor('L4',{hp:26}),actor('U3',{hp:27,mode:'undead'}),actor('U2',{hp:28,mode:'undead'})];
  for(const doctors of [[stitch,ward],[ward,stitch]]){
    const plan=planQuickRest(await read([...doctors,...patients]),{minutes:10,...normal});
    assert.deepEqual(types(plan,'treat-wounds').map(e=>[e.actorUUID,e.patientUUID]).sort(),[
      [stitch.uuid,'Actor.U2'],[stitch.uuid,'Actor.U3'],[ward.uuid,'Actor.L4'],[ward.uuid,'Actor.L5']]);
    assert.equal(plan.reason,'complete');assert.equal(plan.elapsedSeconds,600);
  }
});

test('a Ward Medic can switch the whole group to Medicine when Nature only treats living patients',async()=>{
  const stitch=actor('Stitch',{skills:{medicine:stat(2,13),nature:stat(2,18)},
    items:[feat('ward-medic'),feat('stitch-flesh'),feat('natural-medicine')]});
  const second=actor('Second',{skills:{medicine:stat(1,8)}});
  const patients=[actor('L5',{hp:25}),actor('L4',{hp:26}),actor('U3',{hp:27,mode:'undead'})];
  for(const doctors of [[stitch,second],[second,stitch]]){
    const plan=planQuickRest(await read([...doctors,...patients]),{minutes:10,...normal});
    assert.deepEqual(types(plan,'treat-wounds').map(e=>[e.actorUUID,e.patientUUID,e.skill,e.check.dc]).sort(),[
      [second.uuid,'Actor.L4','medicine',15],[stitch.uuid,'Actor.L5','medicine',15],[stitch.uuid,'Actor.U3','medicine',15]]);
    assert.equal(plan.reason,'complete');assert.equal(plan.elapsedSeconds,600);
  }
});

test('one doctor must finish treatment before refocusing, with world seconds on a negative clock',async()=>{
  const rows=await read([actor('Doc',{skills:{medicine:stat(1,12)},focusMax:1}),actor('Patient',{hp:25})]);
  const plan=planQuickRest(rows,{startTime:-2000,...normal});
  assert.equal(plan.elapsedSeconds,1200);assert.deepEqual(plan.details.map(e=>[e.kind,e.start,e.end]),
    [['treat-wounds',-2000,-1400],['refocus',-1400,-800]]);
  assert.deepEqual(plan.immunities,[{actorUUID:'Actor.Patient',healerUUID:'Actor.Doc',startsAt:-2000,expiresAt:1600}]);
});

test('existing ordinary immunity on the actual patient survives choosing a Continual Recovery doctor',async()=>{
  const root=actor('Master',{hp:15,max:30}),eidolon=actor('Eidolon',{hp:10,max:80,items:[{
    type:'effect',sourceId:TREAT_WOUNDS_IMMUNITY.replace('.Item.','.'),system:{start:{value:-1200},duration:{value:1,unit:'hours'}}}]});
  const doc=actor('Doc',{skills:{medicine:stat(1,12)},items:[feat('continual-recovery'),feat('ward-medic')]});
  const rows=await read([doc,eidolon],{game:{toolbelt:{api:{shareData:{getMasterInMemory:()=>root}}}},
    hpPools:{discover:a=>({poolUUID:a===eidolon?root.uuid:a.uuid,ready:true})}});
  const plan=planQuickRest(rows,{minutes:60,...normal});
  assert.deepEqual(types(plan,'treat-wounds').map(e=>e.start),[2400,3000]);
  assert.equal(byId(plan,'Eidolon').hpAfter,30);
  assert.equal(plan.elapsedSeconds,3600);assert.deepEqual(plan.immunities,[]);
});

test('a missing shared master cannot receive guessed local HP; an unselected known master is used',async()=>{
  const master=actor('Master',{hp:30,unrecoverable:4,max:34}),eidolon=actor('E',{hp:3,max:60});
  const hpPools={discover:()=>({ready:true,poolUUID:master.uuid})};
  const rows=await read([eidolon],{hpPools,game:{toolbelt:{api:{shareData:{getMasterInMemory:()=>master}}}}});
  assert.equal(rows[0].hp.value,30);assert.equal(planQuickRest(rows).elapsedSeconds,0);
  const unknown=await read([eidolon],{hpPools});
  assert.equal(unknown[0].poolReady,false);assert.equal(planQuickRest(unknown).reason,'unavailable');
});

test('Nature and Crafting require their own feats; Ward Medic capacity uses Medicine or Chirurgeon',async()=>{
  const skills={medicine:stat(2,10),nature:stat(4,30),crafting:stat(3,15)};
  const readSkills=async items=>(await read([actor('A',{skills,items})]))[0].capabilities;
  assert.deepEqual((await readSkills([feat('natural-medicine',{isSuppressed:true})])).treatmentSkills,['medicine']);
  const nature=await readSkills([feat('natural-medicine'),feat('ward-medic')]);
  assert.deepEqual(nature.treatmentSkills,['medicine','nature']);assert.equal(nature.wardCapacity,2);
  const craft=await readSkills([feat('chirurgeon'),feat('ward-medic')]);
  assert.deepEqual(craft.treatmentSkills,['medicine','crafting']);assert.equal(craft.wardCapacity,4);
});

test('degree, DC, Assurance, d10 Magic Hands and non-stacking circumstance bonuses use current statistics',async()=>{
  const doc=actor('Doc',{level:9,skills:{medicine:stat(2,8,10)},items:[feat('medic-dedication'),feat('magic-hands'),
    feat('assurance',{flags:{pf2e:{rulesSelections:{assurance:'medicine'}}}})]});
  const patient=actor('Patient',{level:7,hp:1,max:60,items:[feat('robust-health'),feat('godless-healing')]});
  let rolls=0;
  const plan=planQuickRest(await read([doc,patient]),{minutes:10,random:()=>{rolls++;return 0.99}});
  const [event]=plan.details;
  assert.deepEqual(event.check,{face:10,total:20,dc:20,assurance:true,modifier:10});
  assert.deepEqual(event.dice,[10,10]);assert.equal(rolls,2);
  assert.equal(event.rolled,20+10+9+7+5);assert.equal(event.hpAfter,52);
});

test('critical failure zeroes only the injured pool, preserves wounded and leaves the rest of the party running',async()=>{
  const rows=await read([actor('Doc',{skills:{medicine:stat(1,7)}}),actor('Patient',{hp:1,conditions:['wounded']}),
    actor('Other',{focusMax:2})]);
  const plan=planQuickRest(rows,{random:()=>0});
  assert.equal(types(plan,'treat-wounds')[0].outcome,0);assert.equal(byId(plan,'Patient').hpAfter,0);
  assert.equal(byId(plan,'Other').focusAfter,2);assert.deepEqual(plan.woundedCleared,[]);assert.equal(plan.reason,'unavailable');
});

test('critical failure against temporary HP records actual damage for GM settlement',async()=>{
  const plan=planQuickRest(await read([actor('Doc',{skills:{medicine:stat(1,5)}}),actor('Temp',{hp:2,temp:4})]),{random:()=>0});
  assert.equal(byId(plan,'Temp').hpAfter,2);assert.equal(plan.details[0].rolled,1);
  assert.match(plan.notes.join(),/1 点伤害/);assert.equal(plan.reason,'unavailable');
});

test('a successful doctor can spend the remaining fifty minutes to double the actual healing',async()=>{
  const plan=planQuickRest(await read([actor('Doc',{skills:{medicine:stat(1,8)}}),actor('P',{hp:1,max:21})]),
    {minutes:60,...normal});
  assert.equal(plan.reason,'complete');assert.equal(plan.elapsedSeconds,3600);
  assert.deepEqual(plan.details.map(e=>[e.kind,e.hpAfter]),[['treat-wounds',11],['extend-treatment',21]]);
  assert.deepEqual(plan.immunities,[]);
});

test('only a renewable Focus entry casts Lay on Hands, healing at owned rank then recovering actual points',async()=>{
  const patient=actor('Patient',{hp:10,max:32,unrecoverable:4});
  const prepared=hands(5);prepared.spellcasting={isFocusPool:false};
  const daily=hands(5);daily.system.location={uses:{value:1,max:1}};
  const rows=await read([actor('Champion',{focus:1,focusMax:1,items:[prepared,daily,hands(2)]}),patient]);
  const plan=planQuickRest(rows,{random:noRoll});
  assert.equal(plan.elapsedSeconds,1212);assert.equal(byId(plan,'Patient').hpAfter,28);
  assert.deepEqual(types(plan,'focus-healing').map(e=>[e.rolled,e.amount]),[[12,12],[12,6]]);
  assert.deepEqual(types(plan,'refocus').map(e=>e.focusAfter),[1,1]);
});

test('Hymn of Healing uses four rounds; neither vital healing nor ordinary Nature treats undead',async()=>{
  const rows=await read([actor('Bard',{focus:1,focusMax:1,items:[hymn(3)]}),actor('Living',{hp:6}),
    actor('Undead',{hp:8,mode:'undead'})]);
  const plan=planQuickRest(rows,{random:noRoll});
  assert.equal(plan.reason,'unavailable');assert.equal(plan.elapsedSeconds,624);
  assert.equal(plan.details[0].spell,'疗愈赞美诗');assert.equal(plan.details[0].rolled,24);assert.equal(byId(plan,'Undead').hpAfter,8);
});

test('Three Pecks checks and refocuses in the same ten minutes; unsupported refocus and heat stay visible',async()=>{
  const rows=await read([actor('Monk',{focusMax:1,skills:{occultism:stat(1,9)},items:[feat('three-pecks-of-dew',{sourceId:SALUBRIOUS_SOURCE})]}),
    actor('P',{hp:26}),actor('Psychic',{focusMax:1,items:[feat('domain-focus'),feat('the-oscillating-wave',{sourceId:WAVE_SOURCE})]})]);
  const plan=planQuickRest(rows,normal);
  assert.equal(plan.elapsedSeconds,600);assert.equal(byId(plan,'Monk').focusAfter,1);
  assert.equal(plan.details[0].skill,'occultism');assert.equal(types(plan,'refocus')[0].combined,true);
  assert.equal(byId(plan,'Psychic').focusAfter,0);assert.match(plan.notes.join(),/热流谐摆/);assert.match(plan.notes.join(),/特殊再聚能/);
});

test('too little time for any whole activity never samples dice or burns the remaining allowance',async()=>{
  const rows=await read([actor('Doc',{skills:{medicine:stat(1,7)}}),actor('Patient',{hp:3})]);
  const plan=planQuickRest(rows,{minutes:9,random:noRoll});
  assert.equal(plan.reason,'budget');assert.equal(plan.elapsedSeconds,0);assert.equal(plan.details.length,0);
});

test('Hymn can stop sustaining when the first tick already fills the recoverable pool',async()=>{
  const rows=await read([actor('Bard',{focus:1,focusMax:1,items:[hymn(3)]}),actor('P',{hp:23,max:30,unrecoverable:5})]);
  const plan=planQuickRest(rows,{random:noRoll});
  assert.equal(plan.elapsedSeconds,606);assert.equal(byId(plan,'P').hpAfter,25);
  assert.equal(types(plan,'focus-healing')[0].rolled,6);
});

test('read the character sheet total without invoking a limited-use modifier on a live actor',async()=>{
  const medicine={rank:1,domains:['medicine'],get check(){throw Error('live check constructed')}};
  const doc=actor('Doc',{skills:{medicine}});
  doc.system.skills={medicine:{totalModifier:12}};
  doc.synthetics={modifierAdjustments:{medicine:[{getNewValue:forbidden}]}};
  const rows=await read([doc,actor('P',{hp:25})],{game:{pf2e:{CheckModifier:class{constructor(){forbidden()}}}}});
  const plan=planQuickRest(rows,normal);
  assert.equal(plan.details[0].check.modifier,12);assert.match(plan.notes.join(),/限次或情境/);
});

test('an AC bonus left at a short rest boundary is visible to the GM and expires after refocusing',async()=>{
  const rows=await read([actor('C',{focus:1,focusMax:1,items:[hands(1)]}),actor('P',{hp:29})]);
  const short=planQuickRest(rows,{minutes:1,random:noRoll}),long=planQuickRest(rows,{random:noRoll});
  assert.equal(short.reason,'budget');assert.equal(short.elapsedSeconds,6);assert.match(short.notes.join(),/AC.*6 秒/);
  assert.doesNotMatch(long.notes.join(),/AC/);
});

test('Mortal Healing with unknown divine history takes no roll, time, immunity or wounded removal',async()=>{
  const healer=actor('M',{skills:{medicine:stat(1,7)},items:[feat('mortal-healing')]});
  const patient=actor('P',{hp:5,max:26,conditions:['wounded']});
  const ordinary=actor('N',{skills:{medicine:stat(1,7)}});
  // A natural 11 is an ordinary success; healing would differ by two d8 if Mortal Healing applied.
  const rows=await read([healer,patient,ordinary]),random=()=>0.5;
  const blocked=planQuickRest(rows.slice(0,2),{random:noRoll});
  assert.equal(blocked.elapsedSeconds,0);assert.equal(blocked.reason,'unavailable');assert.deepEqual(blocked.immunities,[]);
  assert.deepEqual(blocked.woundedCleared,[]);assert.match(blocked.notes.join(),/凡人医术/);
  const alternate=planQuickRest(rows,{minutes:10,random});
  assert.deepEqual(alternate.details.map(e=>[e.actorUUID,e.check.face,e.outcome,e.dice]),[['Actor.N',11,2,[5,5]]]);
  assert.equal(alternate.immunities[0].healerUUID,'Actor.N');assert.equal(byId(alternate,'P').hpAfter,15);
});

test('identify only the actual patient of divine healing before allowing their regular Mortal Healing check',async()=>{
  const healer=actor('M',{skills:{medicine:stat(1,7)},items:[feat('mortal-healing')]});
  const healing=hands(1);healing.spellcasting.tradition='divine';
  const cast=actor('C',{focus:1,focusMax:1,items:[healing]});
  const plan=planQuickRest(await read([healer,cast,actor('P',{hp:10,max:25}),actor('Q',{hp:29,max:30})]),{minutes:11,...normal});
  const [event]=types(plan,'treat-wounds');
  assert.deepEqual([event.patientUUID,event.start,event.check.face,event.outcome,event.dice],['Actor.P',6,11,2,[5,5]]);
  assert.equal(byId(plan,'P').hpAfter,25);assert.equal(types(plan,'treat-wounds').length,1);
  healing.spellcasting.tradition='occult';
  const occult=planQuickRest(await read([healer,cast,actor('P',{hp:10,max:25})]),{minutes:11,random:noRoll});
  assert.equal(types(occult,'treat-wounds').length,0);
});

test('mundane healing needs a carried toolkit, Three Pecks can use Occultism without one',async()=>{
  const noTools=actor('N',{skills:{medicine:stat(1,7),nature:stat(2,14)},items:[feat('natural-medicine')],toolkit:false});
  const monk=actor('M',{focusMax:1,skills:{occultism:stat(1,10)},items:[feat('three-pecks-of-dew',{sourceId:SALUBRIOUS_SOURCE})],toolkit:false});
  const rows=await read([noTools,monk,actor('P',{hp:29})]);
  assert.deepEqual(rows[0].capabilities.treatmentSkills,[]);assert.match(rows[0].notes.join(),/工具包/);
  assert.deepEqual(rows[1].capabilities.treatmentSkills,['occultism']);
  assert.deepEqual(types(planQuickRest(rows,normal),'treat-wounds').map(e=>e.actorUUID),['Actor.M']);
});

test('ongoing Hymn or regeneration reserves a shared pool for its native ticks; temporary HP never increase ordinary HP',async()=>{
  const sourceId='Compendium.pf2e.spell-effects.Item.C1GAlZ6Gmmw0QIJN';
  const caster=actor('C',{focus:1,focusMax:1,items:[hymn(3)]}),patient=actor('P',{hp:8,max:30,temp:9,items:[{type:'effect',sourceId}]}),
    other=actor('E',{hp:8}),pools={discover:a=>({poolUUID:a===other?patient.uuid:a.uuid,ready:true})};
  let plan=planQuickRest(await read([caster,patient,other],{hpPools:pools}),{random:noRoll});
  assert.equal(plan.elapsedSeconds,0);assert.equal(byId(plan,'P').hpAfter,8);assert.equal(byId(plan,'E').hpAfter,8);
  assert.equal(byId(plan,'C').focusAfter,1);assert.match(plan.notes.join(),/原效果/);
  assert.match(plan.notes.join(),/世界时钟/);
  const zero=actor('Zero',{hp:0,max:30,unrecoverable:30});
  const mixed=planQuickRest(await read([patient,zero]),{random:noRoll});
  assert.equal(mixed.elapsedSeconds,0);
  assert.match(mixed.notes.join(),/Zero：[^。]*零 HP[^。]* GM/);
  const clockTip=mixed.notes.find(note=>note.includes('世界时钟'));
  assert.match(clockTip,/有持续治疗或再生的成员/);
  caster.system.resources.focus.value=0;
  const duringRefocus=planQuickRest(await read([caster,patient]),{random:noRoll});
  assert.equal(duringRefocus.elapsedSeconds,600);
  assert.doesNotMatch(duringRefocus.notes.join(),/世界时钟/);
  caster.system.resources.focus.value=1;
  patient.items[0].isExpired=true;
  patient.rules=[{key:'Regeneration',ignored:false,item:{type:'feat'}}];
  assert.equal(planQuickRest(await read([caster,patient])).elapsedSeconds,0);
  patient.rules=[];
  plan=planQuickRest(await read([caster,patient,other],{hpPools:pools}),{random:noRoll});
  assert.deepEqual(types(plan,'focus-healing').map(e=>[e.rolled,e.amount]),[[24,22]]);
  assert.equal(byId(plan,'P').hpAfter,30);
});

test('only genuine full HP maintained through ten quiet minutes qualifies for the wounded rest reminder',async()=>{
  const rows=await read([actor('Full',{conditions:['wounded']}),actor('Limit',{hp:25,unrecoverable:5,conditions:['wounded']}),
    actor('Busy',{conditions:['wounded'],focusMax:1})]);
  const plan=planQuickRest(rows,{random:noRoll}),notes=plan.notes.filter(n=>n.includes('静养'));
  assert.equal(plan.elapsedSeconds,600);assert.deepEqual(plan.woundedCleared,[]);
  assert.equal(notes.length,1);assert.match(notes[0],/^Full/);
});

test('shared HP is healed once per Ward Medic activity; only the treated creature is immune in this and later batches',async()=>{
  const m=actor('M',{hp:5,max:90}),e=actor('E',{hp:5,max:90}),doc=actor('Doc',{skills:{medicine:stat(2,9)},items:[feat('ward-medic')]});
  const domain={hpPools:{discover:a=>({poolUUID:a===e?m.uuid:a.uuid,memberUUIDs:a===doc?[doc.uuid]:[m.uuid,e.uuid],ready:true})},
    game:{toolbelt:{api:{shareData:{getMasterInMemory:()=>m}}}}};
  const whole=planQuickRest(await read([doc,m,e],domain),{minutes:20,...normal});
  assert.deepEqual(types(whole,'treat-wounds').map(a=>[a.patientUUID,a.start,a.hpAfter]),[['Actor.M',0,25],['Actor.E',600,45]]);
  const first=planQuickRest(await read([doc,m,e],domain),{minutes:10,...normal});
  assert.equal(types(first,'treat-wounds').length,1);assert.equal(first.immunities.length,1);assert.equal(first.immunities[0].actorUUID,m.uuid);
  m.items.push({type:'effect',sourceId:TREAT_WOUNDS_IMMUNITY,system:{start:{value:0},duration:{value:1,unit:'hours'}}});
  m.system.attributes.hp.value=25;
  for(const selected of [[doc,m,e],[doc,e]]){
    const next=planQuickRest(await read(selected,domain),{startTime:600,minutes:10,...normal});
    assert.deepEqual(types(next,'treat-wounds').map(a=>[a.patientUUID,a.start,a.hpAfter]),[['Actor.E',600,45]]);
  }
  const immune=planQuickRest(await read([doc,m],domain),{startTime:600,minutes:10,random:noRoll});
  assert.equal(immune.elapsedSeconds,0);assert.deepEqual(immune.immunities,[]);
});

test('persistent healing on an unselected shared-pool member is read by UUID and never counted again',async()=>{
  const master=actor('M',{hp:5}),eidolon=actor('E',{hp:5,items:[{type:'effect',sourceId:'Compendium.pf2e.spell-effects.Item.C1GAlZ6Gmmw0QIJN'}]}),
    healer=actor('C',{focus:1,focusMax:1,items:[hands(3)]});
  const rows=await read([healer,master],{hpPools:{discover:a=>({poolUUID:a.uuid,memberUUIDs:a===master?[master.uuid,eidolon.uuid]:[a.uuid],ready:true})},
    game:{actors:{get:id=>id==='E'?eidolon:undefined,values:forbidden}}});
  const plan=planQuickRest(rows,{random:noRoll});
  assert.equal(plan.elapsedSeconds,0);assert.equal(plan.reason,'unavailable');assert.deepEqual(plan.details,[]);
});
