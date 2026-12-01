import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createRecallCardReader,isRecallCard,readHudRecall,readWorkbenchRecall} from '../scripts/recall-cards.mjs';

const card=name=>fs.readFileSync(new URL(`./fixtures/${name}`,import.meta.url),'utf8');
const context=(extra={})=>({type:'skill-check',options:['action:recall-knowledge','check:type:skill','secret'],...extra});
const workbench=(name,extra)=>({content:card(name),rolls:[{total:12,options:{}}],flags:{pf2e:{context:context(extra)}}});
const hud=name=>({flavor:card(name),rolls:[{total:12}],flags:{'pf2e-hud':{action:'recall-knowledge'}}});
function reader(versions={}){
 const warnings=[],game={modules:new Map(Object.entries(versions).map(([id,version])=>[id,{active:true,version}]))};
 return {warnings,read:createRecallCardReader({game,warn:(...args)=>warnings.push(args)})};
}

for(const [name,expected] of [
 ['workbench-recall-single.html',{targets:1,degree:2}],
 ['workbench-recall-adjusted.html',{targets:1,degree:3}],
 ['workbench-recall-unique.html',{targets:1,degree:0}],
 ['workbench-recall-multi.html',{targets:2,degree:null}],
 ['workbench-recall-untargeted.html',{targets:0,degree:null}],
])test(`Workbench 7.7.5 stored card ${name} yields the best first-tier degree`,()=>{
 assert.deepEqual(readWorkbenchRecall(card(name)),expected);
});

test('the struck-through value is ignored and the adjusted value is read from the last span',()=>{
 const html=card('workbench-recall-adjusted.html');
 assert.match(html,/line-through">Suc<\/span><br>\s*<span[^>]*>CrSuc</);
 assert.equal(readWorkbenchRecall(html).degree,3);
});

test('rkBreakdown rows and lore rows do not count, even when a lore total beats every DC',()=>{
 const html=card('workbench-recall-adjusted.html');
 assert.match(html,/colspan="7"/);assert.match(html,/Warfare Lore/);
 assert.equal(readWorkbenchRecall(card('workbench-recall-single.html')).degree,2);
});

test('skill names are not used: a localized label reads the same',()=>{
 const html=card('workbench-recall-single.html').replace('>Arcana<','>奥秘<').replace('>Nature<','>自然<');
 assert.deepEqual(readWorkbenchRecall(html),{targets:1,degree:2});
});

test('an unknown degree word or a missing identification table is a parse failure',()=>{
 assert.throws(()=>readWorkbenchRecall(card('workbench-recall-single.html').replace('>Suc<','>Erfolg<')),/Erfolg/);
 assert.throws(()=>readWorkbenchRecall(card('workbench-recall-single.html').replace('>1st<','>1.<')),/辨识表/);
});

test('minimal HUD fixture, unverified against live card: the first check after each total is read',()=>{
 assert.deepEqual(readHudRecall(card('hud-recall-target.html')),{targets:1,degree:2});
 assert.deepEqual(readHudRecall(card('hud-recall-critical.html')),{targets:1,degree:3});
 assert.deepEqual(readHudRecall(card('hud-recall-untargeted.html')),{targets:0,degree:null});
});

test('minimal HUD fixture, unverified against live card: a total without checks is a parse failure',()=>{
 const html=card('hud-recall-target.html').replace(/<span class="success 2"/g,'<span class="result 2"');
 assert.throws(()=>readHudRecall(html),/成功度格/);
});

test('the reader recognizes native, Workbench and HUD cards and stays silent on others',()=>{
 const {read,warnings}=reader();
 assert.deepEqual(read({rolls:[{options:{degreeOfSuccess:3}}],content:'17',flags:{pf2e:{context:context()}}}),{source:'native',degree:3});
 assert.deepEqual(read({rolls:[{}],content:'17',flags:{pf2e:{context:context({outcome:'failure'})}}}),{source:'native',degree:1});
 assert.deepEqual(read({rolls:[{}],content:'17',flags:{pf2e:{context:context()}}}),{source:'native',degree:null});
 assert.deepEqual(read(workbench('workbench-recall-adjusted.html')),{source:'workbench',targets:1,degree:3});
 assert.deepEqual(read(hud('hud-recall-target.html')),{source:'hud',targets:1,degree:2});
 for(const message of [{content:'<table></table>',flags:{}},{flags:{pf2e:{context:{type:'attack-roll',options:['action:recall-knowledge']}}}},{flags:{'pf2e-hud':{action:'other'}}}])assert.equal(read(message),null);
 assert.deepEqual(warnings,[]);
});

test('an unreadable Recall Knowledge card yields no degree and warns once per source with its version',()=>{
 const {read,warnings}=reader({'xdy-pf2e-workbench':'7.7.5','pf2e-hud':'2.57.1'});
 const broken=workbench('workbench-recall-single.html');broken.content=broken.content.replace('>Suc<','>Erfolg<');
 assert.equal(read(broken).degree,null);assert.equal(read(broken).degree,null);
 const unreadable=hud('hud-recall-target.html');unreadable.flavor=unreadable.flavor.replace('class="rk-skills"','class="rk-grid"');
 assert.equal(read(unreadable).degree,null);assert.equal(read(unreadable).degree,null);
 assert.equal(warnings.length,2);
 assert.match(warnings[0][1],/xdy-pf2e-workbench 7\.7\.5/);assert.match(warnings[1][1],/pf2e-hud 2\.57\.1/);
});

test('both foreign card shapes are Recall Knowledge cards for the target snapshot',()=>{
 assert.equal(isRecallCard(hud('hud-recall-target.html')),true);
 assert.equal(isRecallCard(workbench('workbench-recall-multi.html')),true);
 assert.equal(isRecallCard({flags:{pf2e:{context:{type:'skill-check',options:['action:seek']}}}}),false);
});
