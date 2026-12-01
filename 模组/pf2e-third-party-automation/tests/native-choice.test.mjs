import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,readdirSync} from 'node:fs';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import * as native from '../scripts/native-context.mjs';

test('Strike choices describe the prepared usage without changing the weapon name',()=>{
 assert.equal(typeof native.nativeStrikeChoiceLabel,'function');
 const weapon={name:'组合武器 & Test',isMelee:false,isRanged:true};
 assert.equal(native.nativeStrikeChoiceLabel({item:weapon}),'远程 · 组合武器 & Test');
 assert.equal(native.nativeStrikeChoiceLabel({item:{...weapon,isMelee:true,isRanged:false,altUsageType:'melee'}}),'近战 · 组合武器 & Test');
 assert.equal(native.nativeStrikeChoiceLabel({item:{...weapon,isThrown:true,altUsageType:'thrown'}}),'远程（投掷） · 组合武器 & Test');
 assert.equal(native.nativeStrikeChoiceLabel({item:{name:'远程名称不决定模式',isMelee:true}}),'近战 · 远程名称不决定模式');
 assert.equal(native.nativeStrikeChoiceLabel({item:{name:'未知模式',altUsageType:'melee'}}),'未知模式');
});

test('native choice labels stay literal text and callbacks preserve the selected value',async()=>{
 const previous=globalThis.foundry;let config;
 globalThis.foundry={applications:{api:{DialogV2:{wait:async options=>{config=options;return options.buttons[1].callback();}}}}};
 try{
  const choices=[{value:'weapon:',label:'远程 · Test & <Weapon>'},{value:'weapon:melee',label:'近战 · Test & <Weapon>'}];
  assert.equal(await native.showNativeChoice({title:'选择攻击模式',choices}),'weapon:melee');
  assert.deepEqual(config.buttons.map(button=>button.label),[...choices.map(choice=>choice.label),'取消']);
  assert.deepEqual(config.buttons.map(button=>button.callback()),['weapon:','weapon:melee',false]);
  assert.equal(config.rejectClose,false);
 }finally{globalThis.foundry=previous;}
});

test('closing a native choice keeps cancellation and a single option needs no window',async()=>{
 const previous=globalThis.foundry;let opened=0;
 globalThis.foundry={applications:{api:{DialogV2:{wait:async()=>{opened++;return null;}}}}};
 try{
  assert.equal(await native.showNativeChoice({choices:[{value:'one',label:'近战 · One'}]}),'one');
  assert.equal(opened,0);
  assert.equal(await native.showNativeChoice({choices:[{value:'one',label:'近战 · One'},{value:'two',label:'远程 · Two'}]}),null);
  assert.equal(opened,1);
 }finally{globalThis.foundry=previous;}
});

test('the window is titled with the ability and the prompt asks the question',async()=>{
 const previous=globalThis.foundry;const configs=[];
 globalThis.foundry={applications:{api:{DialogV2:{wait:async options=>{configs.push(options);return null;}}}}};
 try{
  const choices=[{value:'a',label:'A'},{value:'b',label:'B'}];
  await native.showNativeChoice({title:'启动围巾',prompt:'选择围巾缠绕的武器 <手持>',choices});
  await native.showNativeChoice({choices});
  assert.equal(configs[0].window.title,'启动围巾');
  assert.equal(configs[0].content,'<p>选择围巾缠绕的武器 &lt;手持&gt;</p>');
  assert.equal(configs[1].window.title,'请选择');
  assert.equal(configs[1].content,'');
 }finally{globalThis.foundry=previous;}
});

test('option buttons end with a cancel that is the only default, so nothing is preselected',async()=>{
 const previous=globalThis.foundry;let config;
 globalThis.foundry={applications:{api:{DialogV2:{wait:async options=>{config=options;return options.buttons.at(-1).callback();}}}}};
 try{
  assert.equal(await native.showNativeChoice({title:'热流谐摆',choices:[{value:'fire',label:'火焰'},{value:'cold',label:'寒冷'}]}),null);
  assert.deepEqual(config.buttons.map(button=>[button.action,button.label,!!button.default]),[['choice-0','火焰',false],['choice-1','寒冷',false],['cancel','取消',true]]);
 }finally{globalThis.foundry=previous;}
});

test('the option named by cancel becomes the cancel button and keeps its value',async()=>{
 const previous=globalThis.foundry;let config;
 globalThis.foundry={applications:{api:{DialogV2:{wait:async options=>{config=options;return options.buttons.at(-1).callback();}}}}};
 try{
  assert.equal(await native.showNativeChoice({choices:[{value:'decline',label:'不使用'},{value:'use',label:'使用'}],cancel:'decline'}),'decline');
  assert.deepEqual(config.buttons.map(button=>button.label),['使用','不使用']);
  assert.equal(await native.showNativeChoice({choices:[{value:'use',label:'使用'},{value:'cancel',label:'保留反应'}]}),'cancel');
  assert.deepEqual(config.buttons.map(button=>button.label),['使用','保留反应']);
 }finally{globalThis.foundry=previous;}
});

test('only the option window stacks its buttons; setup windows keep the Foundry row',async()=>{
 const previous=globalThis.foundry;const configs=[];
 globalThis.foundry={applications:{api:{DialogV2:{wait:async options=>{configs.push(options);return null;}}}}};
 try{
  await native.showNativeChoice({choices:[{value:'a',label:'A'},{value:'b',label:'B'}]});
  await native.showNativeChoice({choices:Array.from({length:6},(_,i)=>({value:'v'+i,label:'L'+i}))});
  assert.deepEqual(configs.map(config=>config.classes),[['tpa-native-choice','tpa-option-buttons'],['tpa-native-choice','tpa-choice-list']]);
 }finally{globalThis.foundry=previous;}
 const root=fileURLToPath(new URL('..',import.meta.url));
 const rules=[...readFileSync(join(root,'styles/native-choices.css'),'utf8').matchAll(/([^{}]+)\{([^}]*)\}/g)].map(([,selector,body])=>({selector:selector.trim(),body}));
 const stacked=rules.filter(rule=>/\.form-footer/.test(rule.selector)&&/flex-direction:\s*column/.test(rule.body));
 assert.ok(stacked.length);
 for(const rule of stacked)assert.match(rule.selector,/^\.tpa-option-buttons /);
 assert.ok(!rules.some(rule=>/\.tpa-native-choice\s+\.form-footer/.test(rule.selector)));
 // Setup windows carry tpa-native-choice for its width; only the shared choice window may stack.
 const scripts=join(root,'scripts');
 const users=readdirSync(scripts,{recursive:true}).filter(name=>name.endsWith('.mjs')&&readFileSync(join(scripts,name),'utf8').includes('tpa-option-buttons'));
 assert.deepEqual(users,['native-context.mjs']);
});

test('the GM request carries the prompt and the cancel option to the owner',async()=>{
 const gm={id:'gm'},player={id:'player'},actor={type:'character',uuid:'Actor.a',testUserPermission:u=>u===player};
 let payload;const choose=native.createNativeChooser({game:{user:gm,users:{activeGM:gm}},send:async(_id,data)=>{payload=data;return null;}});
 assert.equal(await choose({actor,user:player,title:'战吼',prompt:'先攻后的自由动作',cancel:'decline',choices:[{value:'t',label:'T'},{value:'decline',label:'不使用战吼'}]}),null);
 assert.deepEqual([payload.title,payload.prompt,payload.cancel],['战吼','先攻后的自由动作','decline']);
});

test('grouped options ask the group in a select and the picked group’s options as buttons',async t=>{
 const previous=globalThis.foundry;t.after(()=>{globalThis.foundry=previous;});
 let config;globalThis.foundry={applications:{api:{DialogV2:{wait:async options=>{config=options;return null;}}}}};
 const group=(key,label)=>({key,label});
 const choices=[
  {value:'0:0',label:'第 1 次（+12）',group:group('0','剑 <双手>')},{value:'0:1',label:'第 2 次（MAP -5，+7）',group:group('0','剑 <双手>')},
  {value:'1:0',label:'第 1 次（+14）',group:group('1','剑 <双手>')},{value:'1:1',label:'第 2 次（MAP -4，+10）',group:group('1','剑 <双手>')},{value:'1:2',label:'第 3 次及以后（MAP -8，+6）',group:group('1','剑 <双手>')},
 ];
 assert.equal(await native.showNativeChoice({title:'摔击',prompt:'本回合第几次攻击？',choices}),null);
 assert.deepEqual(config.classes,['tpa-native-choice','tpa-option-buttons']);
 assert.equal(config.content,'<select name="group"><option value="0">剑 &lt;双手&gt;</option><option value="1">剑 &lt;双手&gt;</option></select><p>本回合第几次攻击？</p>','groups sharing a name stay apart');
 assert.deepEqual(config.buttons.map(button=>[button.action,!!button.default]),[['choice-0',false],['choice-1',false],['choice-2',false],['cancel',true]]);
 const picked={value:'0',addEventListener(type,fn){assert.equal(type,'change');this.change=fn;}};
 const buttons=[0,1,2].map(()=>({hidden:false,span:{textContent:''},querySelector(){return this.span;}}));
 config.render(null,{element:{querySelector:selector=>selector==='select[name="group"]'?picked:buttons[Number(selector.match(/choice-(\d)/)[1])]}});
 const shown=()=>buttons.filter(button=>!button.hidden).map(button=>button.span.textContent);
 assert.deepEqual(shown(),['第 1 次（+12）','第 2 次（MAP -5，+7）']);
 picked.value='1';picked.change();
 assert.deepEqual(shown(),['第 1 次（+14）','第 2 次（MAP -4，+10）','第 3 次及以后（MAP -8，+6）']);
 const form=value=>({form:{elements:{group:{value}}}});
 assert.deepEqual([config.buttons[1].callback(null,form('0')),config.buttons[2].callback(null,form('1'))],['0:1','1:2']);
 assert.equal(config.buttons[3].callback(),false);
 await native.showNativeChoice({choices:choices.slice(2)});
 assert.equal(config.content,'');assert.deepEqual(config.buttons.map(button=>button.label),[...choices.slice(2).map(choice=>choice.label),'取消'],'one group needs no select');
 await native.showNativeChoice({choices:[...choices.slice(0,2),{value:'plain',label:'Plain'}]});
 assert.doesNotMatch(config.content,/<select/,'groups apply only when every option has one');
});

test('a group travels with its option to the owner and a malformed group is refused',async()=>{
 const gm={id:'gm'},player={id:'player'},actor={type:'character',uuid:'Actor.a',testUserPermission:u=>u===player};
 let payload;const choose=native.createNativeChooser({game:{user:gm,users:{activeGM:gm}},send:async(_id,data)=>{payload=data;return null;}});
 const choices=[{value:'0:0',label:'A',group:{key:'0',label:'剑'}},{value:'1:0',label:'B',group:{key:'1',label:'拳头'},extra:true}];
 await choose({actor,user:player,title:'摔击',choices});
 assert.deepEqual(payload.choices,[{value:'0:0',label:'A',group:{key:'0',label:'剑'}},{value:'1:0',label:'B',group:{key:'1',label:'拳头'}}]);
 for(const group of [null,'剑',{key:0,label:'剑'},{key:'0'},{key:'0',label:'剑'.repeat(501)}])assert.throws(()=>native.validateNativeChoices([{value:'a',label:'A',group},{value:'b',label:'B'}]),/无效/);
});

test('long choices keep the original values and leave confirmation and cancellation in the footer',async t=>{
 const previous=globalThis.foundry,choices=Array.from({length:40},(_,i)=>({value:`value:"${i}`,label:`目标 <${i}> &`}));
 let submit;
 globalThis.foundry={applications:{api:{DialogV2:{wait:async config=>submit(config)}}}};
 t.after(()=>{globalThis.foundry=previous;});
 submit=config=>{
  assert.equal(config.buttons.length,2);
  assert.equal((config.content.match(/type="radio"/g)??[]).length,40);
  assert.match(config.content,/目标 &lt;39&gt; &amp;/);
  assert.doesNotMatch(config.content,/value:"39/);
  assert.doesNotMatch(config.content,/ checked/);
  assert.equal(config.buttons[0].disabled,true);
  assert.equal(config.buttons.filter(button=>button.default).map(button=>button.action).join(),'cancel');
  return config.buttons[0].callback(null,{form:{querySelector:()=>({value:'39'})}});
 };
 assert.equal(await native.showNativeChoice({choices}),choices[39].value);
 submit=config=>config.buttons[1].callback()??config.buttons[1].action;
 assert.equal(await native.showNativeChoice({choices}),null);
 submit=config=>{
  assert.equal((config.content.match(/type="radio"/g)??[]).length,40);
  assert.equal(config.buttons[1].label,'取消施法');
  return config.buttons[1].callback();
 };
 assert.equal(await native.showNativeChoice({choices:[...choices,{value:'cancel',label:'取消施法'}]}),'cancel');
 submit=()=>null;
 assert.equal(await native.showNativeChoice({choices}),null);
});

for(const count of [1,4,6,101])test(`communal healing requires a recipient and explicit confirmation with ${count} candidates`,async t=>{
 const choices=Array.from({length:count},(_,i)=>({value:'token-'+i,label:'<受益人 '+i+'>'})),gm={id:'gm'},player={id:'player'};
 const game={user:gm,users:{activeGM:gm}},actor={type:'character',uuid:'Actor.cleric',testUserPermission:u=>u===player};
 let payload,dialog;
 const old=globalThis.foundry;globalThis.foundry={applications:{api:{DialogV2:{wait:async config=>{dialog=config;return config.buttons[1].callback();}}}}};
 t.after(()=>{globalThis.foundry=old;});
 const choose=native.createNativeChooser({game,send:async(userId,data)=>{assert.equal(userId,player.id);payload=data;return native.showNativeChoice(data);}});
 assert.equal(await choose({actor,user:player,mode:'communalHealing',title:'共享治疗',choices}),null);
 assert.equal(payload.mode,'communalHealing');assert.deepEqual(dialog.buttons.map(b=>b.label),['应用共享治疗','跳过']);
 assert.equal(dialog.buttons[0].disabled,true);assert.equal(dialog.rejectClose,false);
 assert.equal((dialog.content.match(/type="radio"/g)??[]).length,count);assert.doesNotMatch(dialog.content,/ checked|<受益人/);
 assert.equal(dialog.buttons[0].callback(null,{form:{querySelector:()=>null}}),false);
 assert.equal(dialog.buttons[0].callback(null,{form:{querySelector:()=>({value:String(count-1)})}}),choices.at(-1).value);
});
