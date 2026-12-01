import test from 'node:test';
import assert from 'node:assert/strict';
import {MODULE_ID,SOURCES} from '../scripts/rules.mjs';
let runtime={};try{runtime=await import('../scripts/runtime.mjs')}catch(e){if(e.code!=='ERR_MODULE_NOT_FOUND')throw e}
test('actions require actor ownership',()=>{
 assert.equal(typeof runtime.requireOwner,'function');
 assert.throws(()=>runtime.requireOwner({type:'character',testUserPermission:()=>false},{id:'p'}),/权限/);
 assert.doesNotThrow(()=>runtime.requireOwner({type:'character',testUserPermission:()=>true},{id:'p'}));
});
test('same actor operations serialize including after a failure',async()=>{
 assert.equal(typeof runtime.SerialActions,'function');
 const q=new runtime.SerialActions(),events=[];
 const a=q.run('a',async()=>{events.push(1);await new Promise(r=>setTimeout(r,15));events.push(2);throw Error('expected')});
 const b=q.run('a',async()=>events.push(3));
 await assert.rejects(a,/expected/);await b;assert.deepEqual(events,[1,2,3]);
});
test('magic item selection rejects consumables, zero quantity and nonmagical items',()=>{
 assert.equal(typeof runtime.isLegendEligible,'function');
 assert.equal(runtime.isLegendEligible({type:'consumable',isMagical:true,quantity:1}),false);
 assert.equal(runtime.isLegendEligible({type:'weapon',isMagical:true,quantity:0}),false);
 assert.equal(runtime.isLegendEligible({type:'weapon',isMagical:false,quantity:1}),false);
 assert.equal(runtime.isLegendEligible({type:'weapon',isMagical:true,quantity:1}),false);
 assert.equal(runtime.isLegendEligible({type:'weapon',isMagical:true,quantity:1,system:{description:{value:'@Check[reflex|dc:20]'}}}),true);
});

test('full maintenance opens with its native routes collapsed and follows current cycle, daily and exploration capabilities',async t=>{
 const actor={name:'测试角色',type:'character',level:4,items:[],flags:{},testUserPermission:()=>true,toObject:()=>({items:[]})};
 const capabilities={mode:'full',cycle:true,dailies:true};
 const api={capabilities,exploration:{open(){}}};
 const game={user:{isGM:true},modules:new Map([[MODULE_ID,{api}]]),pf2e:{settings:{iwr:true}}};
 const previousGame=globalThis.game,previousFoundry=globalThis.foundry;
 t.after(()=>{globalThis.game=previousGame;globalThis.foundry=previousFoundry;});
 globalThis.game=game;
 globalThis.foundry={applications:{api:{DialogV2:{wait:options=>options}}}};
 const open=runtime.createPanel(()=>assert.fail('opening the help must not apply an action'));
 const help=async()=>(await open(actor)).content.match(/<details><summary>当前可用接口与手动结算<\/summary>([\s\S]*?)<\/details>/)[1];
 assert.doesNotMatch(await help(),/循环能量/);
 actor.items.push({type:'action',sourceId:SOURCES.cycle,system:{}});
 const available=await help();
 assert.match(available,/伤害卡上使用反应，再应用伤害/);assert.match(available,/IWR/);
 assert.match(available,/Dailies 的「每日准备」/);assert.match(available,/按当前 HP 与聚能恢复至可恢复上限/);assert.match(available,/第三方世界设置维护/);
 game.pf2e.settings.iwr=false;capabilities.dailies=false;
 const manual=await help();
 assert.match(manual,/关闭自动应用免疫、弱点与抗力/);assert.match(manual,/在伤害卡上手动结算/);
 assert.match(manual,/奥术演化请在角色卡手动准备/);assert.doesNotMatch(manual,/等级抗力随这次伤害结算/);
 capabilities.cycle=false;assert.match(await help(),/读不到伤害骰/);
});

test('the Cycle Energy record links to its damage card with a button, not the message id',async t=>{
 const actor={name:'测试角色',type:'character',level:4,items:[],testUserPermission:()=>true,toObject:()=>({items:[]}),
  flags:{[MODULE_ID]:{cyclePending:{messageId:'damage1',reactionId:'reaction1',status:'claimed',incoming:'applied',strike:'pending'}}}};
 const message={id:'damage1',visible:true,isContentVisible:true,flags:{}},scrolled=[];
 const card={dataset:{messageId:'damage1'},scrollIntoView:options=>scrolled.push(options)};
 const game={user:{isGM:true},modules:new Map(),messages:Object.assign(new Map([[message.id,message]]),{contents:[message]})};
 const previous={game:globalThis.game,foundry:globalThis.foundry,ui:globalThis.ui};
 t.after(()=>Object.assign(globalThis,previous));
 Object.assign(globalThis,{game,foundry:{applications:{api:{DialogV2:{wait:options=>options}}}},
  ui:{chat:{rendered:true,activate(){},element:{querySelectorAll:()=>[card]}}}});
 const options=await runtime.createPanel(()=>assert.fail('opening the panel must not apply an action'))(actor);
 assert.match(options.content,/<button type="button" data-tpa-show-damage>查看伤害卡<\/button>/);
 assert.doesNotMatch(options.content,/damage1/);
 let click;
 options.render(null,{element:{querySelector:selector=>selector==='[data-tpa-show-damage]'?{addEventListener:(type,fn)=>{assert.equal(type,'click');click=fn}}:null}});
 assert.equal(await click(),true);assert.deepEqual(scrolled,[{block:'center',behavior:'auto'}]);
});
