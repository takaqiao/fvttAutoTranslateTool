import test from 'node:test';
import assert from 'node:assert/strict';
import {submitDialog} from './eldamon-dialog-fixture.mjs';
import {fixture} from './eldamon-electricity-fixture.mjs';
import {createEldamonElectricityProvider} from '../scripts/eldamon-electricity-provider.mjs';
import {ELECTRICITY_MODULE_ID as ID,ELECTRICITY_SOURCES as S,electricityEffects,electricityState} from '../scripts/eldamon-electricity.mjs';

function resultCard(f,source,outcome){
 f.receipt.sourceUuid=f.power.sourceId=source;
 const attack=source===S.static,roller=attack?f.caster:f.target;
 const context={type:attack?'attack-roll':'saving-throw',outcome,options:[ID+':metapower:channel:channel']};
 if(attack)context.target={actor:f.target.uuid,token:f.tokens[1].uuid};
 const m={id:'check',uuid:'ChatMessage.check',author:f.owner,isCheckRoll:true,rolls:[{_evaluated:true,total:14}],speaker:{actor:roller.id,scene:'s',token:roller.id},
  flags:{pf2e:{origin:{uuid:f.power.uuid},context}}};
 f.game.messages.set(m.id,m);f.docs.set(m.uuid,m);return m;
}

function uiFixture(f){
 const hooks=new Map(),errors=[];
 const provider=createEldamonElectricityProvider({game:f.game,fromUuid:async uuid=>f.docs.get(uuid),onError:e=>errors.push(e)});
 provider.register({Hooks:{on:(name,callback)=>hooks.set(name,callback)}});
 const doc={createElement:()=>node()};
 function node(){return {ownerDocument:doc,children:[],dataset:{},textContent:'',get childElementCount(){return this.children.length},
  append(value){this.children.push(value)},querySelector(){return null},addEventListener(event,fn){this[event]=fn}};}
 async function render(card){const root=node();await hooks.get('renderChatMessageHTML')(card,root);assert.deepEqual(errors,[]);return root;}
 const lines=node=>[node.textContent,...node.children.flatMap(n=>typeof n==='string'?[n]:lines(n))].join(' ');
 return {render,lines,hooks,node,errors};
}

for(const saveFirst of [false,true])for(const amount of [0,4]){
 test(`mixed Anvil damage settles old Shocked before new Shocked (save first: ${saveFirst}, amount: ${amount})`,async()=>{
  const f=fixture(),save=resultCard(f,S.anvil,'failure'),old=f.item(f.target,'old',S.shocked);
  if(saveFirst)await f.ledger().check(save);
  const damage=await f.damage(f.target,{kind:'mixed',amount:10});await damage.finish();
  if(!saveFirst)await f.ledger().check(save);
  assert.deepEqual(electricityEffects(f.target,S.shocked),[old]);
  await f.ledger().confirmMixed({...damage.payload,receiptUuid:damage.receipt.uuid,confirmed:true,amount},f.gm);
  const after=electricityEffects(f.target,S.shocked);assert.equal(after.includes(old),amount===0);
  assert.equal(after.filter(e=>e.flags?.[ID]?.electricityShock?.checkUuid===save.uuid).length,1);
  await damage.finish();assert.deepEqual(electricityEffects(f.target,S.shocked),after);
 });
}

test('mixed source shell charge waits for one primary GM choice on the actual receipt',async()=>{
 const f=fixture();f.item(f.caster,'shell',S.shell);const charged=f.item(f.caster,'charge',S.charged,{system:{badge:{value:1}}});
 await f.ledger().channel(f.channel,f.owner);assert.equal(charged.flags[ID].electricityCharge.ownCount,1);assert.equal(charged.system.badge.value,2);
 const damage=await f.damage(f.caster);const result=await damage.finish();assert.deepEqual(result.shellReview,{itemId:charged.id,total:2,ownCount:1});
 const choice={...damage.payload,receiptUuid:damage.receipt.uuid,loss:1};
 await assert.rejects(f.ledger().confirmShell(choice,f.owner));assert.equal(charged.system.badge.value,2);
 await f.ledger().confirmShell(choice,f.gm);assert.equal(charged.system.badge.value,1);assert.equal(charged.flags[ID].electricityCharge.ownCount,1);
 await assert.rejects(f.ledger().confirmShell(choice,f.gm));await(await f.damage(f.caster)).finish();assert.equal(charged.system.badge.value,1);
});

test('closing the shell charge choice leaves the charge unchanged',async t=>{
 const prior=globalThis.foundry;t.after(()=>{globalThis.foundry=prior});
 const f=fixture();f.item(f.caster,'shell',S.shell);const charged=f.item(f.caster,'charge',S.charged,{system:{badge:{value:1}}});
 await f.ledger().channel(f.channel,f.owner);const damage=await f.damage(f.caster);await damage.finish();
 const ui=uiFixture(f),root=await ui.render(damage.receipt),button=root.children[0].children.find(b=>b.textContent?.includes('甲壳蓄电'));
 for(const action of ['cancel','close']){
  const titles=[],wait=submitDialog(action);globalThis.foundry={applications:{api:{DialogV2:{wait:options=>{titles.push(options.window.title);return wait(options)}}}}};
  await button.click({preventDefault(){}});
  assert.deepEqual(ui.errors,[]);assert.deepEqual(titles,['甲壳蓄电']);assert.equal(charged.system.badge.value,2);
 }
});

test('only the primary GM sees attribution on a mixed receipt awaiting an amount',async()=>{
 const f=fixture(),mixed=await f.damage(f.target,{kind:'mixed'}),pure=await f.damage();await mixed.finish();await pure.finish();
 const ui=uiFixture(f);assert.match(ui.lines(await ui.render(mixed.receipt)),/确认混合/);assert.doesNotMatch(ui.lines(await ui.render(pure.receipt)),/确认混合/);
 f.game.user={id:'other-gm',isGM:true};assert.doesNotMatch(ui.lines(await ui.render(mixed.receipt)),/确认混合/);
 f.game.user=f.gm;await f.ledger().confirmMixed({...mixed.payload,receiptUuid:mixed.receipt.uuid,confirmed:true,amount:0},f.gm);
 assert.doesNotMatch(ui.lines(await ui.render(mixed.receipt)),/确认混合/);
});

test('a Static Shock reroll identifies prior damage and duration for GM correction',async()=>{
 const f=fixture(),first=resultCard(f,S.static,'criticalSuccess');await f.ledger().check(first);await(await f.damage()).finish();
 const kept={...first,id:'reroll',uuid:'ChatMessage.reroll',flags:structuredClone(first.flags)};kept.flags.pf2e.context.isReroll=true;kept.flags.pf2e.context.outcome='criticalFailure';kept.flags.pf2e.context.options.push('check:reroll');
 f.game.messages.delete(first.id);f.game.messages.set(kept.id,kept);f.docs.set(kept.uuid,kept);await f.ledger().check(kept);
 const ui=uiFixture(f);const notes=ui.lines(await ui.render(kept));assert.match(notes,/target/);assert.match(notes,/2 轮/);assert.match(notes,/实际电击 13/);
 assert.match(notes,/无伤且不带电/);assert.equal(electricityEffects(f.target,S.shocked).length,1);
 f.game.user=f.owner;assert.doesNotMatch(ui.lines(await ui.render(kept)),/实际电击/);
});

for(const outcome of ['criticalSuccess','success','failure','criticalFailure']){
 test(`Retributive Shock uses the kept ${outcome} save and honors Siphon and target ownership`,async()=>{
  const f=fixture(),save=resultCard(f,S.retributive,outcome),ui=uiFixture(f),apply=()=>f.ledger().applyRetributive({checkUuid:save.uuid,outcome},f.owner);
  await f.ledger().check(save);const rendered=ui.lines(await ui.render(save));
  if(outcome==='criticalSuccess'){assert.doesNotMatch(rendered,/施加带电/);await assert.rejects(apply());return;}
  assert.match(rendered,/按保留的豁免施加带电/);f.receipt.snapshot.siphon={applies:true};
  assert.doesNotMatch(ui.lines(await ui.render(save)),/施加带电/);await assert.rejects(apply());f.receipt.snapshot.siphon.applies=false;
  const outsider={id:'outsider'};f.game.users.set(outsider.id,outsider);await assert.rejects(f.ledger().applyRetributive({checkUuid:save.uuid,outcome},outsider),/拥有/);
  // Only a shock still waiting for its damage returns a note to show; an applied one is silent.
  const note=await apply();assert.equal(note===null,outcome==='success');
  if(outcome!=='success'){assert.equal(electricityEffects(f.target,S.shocked).length,0);await(await f.damage()).finish();}
  const [shock]=electricityEffects(f.target,S.shocked);assert.ok(shock);
  if(outcome==='success')assert.equal(shock.flags[ID].electricityShock.expires.phase,'end');else assert.deepEqual(shock.system.duration,{value:1,unit:'minutes',expiry:'turn-end',sustained:false});
  await apply();assert.equal(electricityEffects(f.target,S.shocked).length,1);
 });
}

test('a forged attack author cannot schedule Shocked on the target',async()=>{
 const f=fixture(),check=resultCard(f,S.static,'success');check.author={id:'bystander'};f.game.users.set(check.author.id,check.author);
 await f.ledger().check(check);assert.deepEqual(electricityState(f.target).pendingShocks,{});
});

test('Shocked sheet names supported AC modifiers and the manual attack window',()=>{
 const f=fixture(),ui=uiFixture(f),root=ui.node(),item=f.item(f.target,'shock',S.shocked);
 ui.hooks.get('renderItemSheetPF2e')({item},root);assert.match(ui.lines(root),/电击符文/);assert.match(ui.lines(root),/其他临时附加电伤/);
});

test('a GM manual Retributive settlement consumes a queued Shocked without applying it again on a later receipt',async()=>{
 const f=fixture(),save=resultCard(f,S.retributive,'failure'),payload={checkUuid:save.uuid,outcome:'failure'};
 await f.ledger().check(save);await f.ledger().applyRetributive(payload,f.owner);
 await assert.rejects(f.ledger().applyRetributive({...payload,manual:true},f.owner),/GM/);
 await f.ledger().applyRetributive({...payload,manual:true},f.gm);await(await f.damage()).finish();
 assert.equal(electricityEffects(f.target,S.shocked).length,0);assert.deepEqual(electricityState(f.target).pendingShocks,{});
});

test('mixed attribution keeps the receipt pending after cancellation or invalid input and accepts a confirmed zero',async t=>{
 const prior=globalThis.foundry;t.after(()=>{globalThis.foundry=prior});
 const f=fixture(),damage=await f.damage(f.target,{kind:'mixed',amount:13});await damage.finish();
 const ui=uiFixture(f),root=await ui.render(damage.receipt),button=root.children[0].children.find(b=>b.textContent.includes('确认混合'));
 const record=()=>electricityState(f.target).damage[damage.payload.nonce];
 for(const [action,value]of [['cancel','8'],['close','8'],['confirm',''],['confirm','-1'],['confirm','2.5'],['confirm','14'],['confirm','0']]){
  globalThis.foundry={applications:{api:{DialogV2:{wait:submitDialog(action,'amount',value)}}}};
  await button.click({preventDefault(){}});
  assert.deepEqual(ui.errors,[]);assert.equal(record().status,value==='0'?'confirmed':'needs-attribution');
  if(value==='0')assert.equal(record().electricityAmount,0);
 }
});
