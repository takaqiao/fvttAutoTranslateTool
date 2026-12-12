import test from 'node:test';
import assert from 'node:assert/strict';
import {createQuickRecoveryPanel} from '../../scripts/exploration/quick-panel.mjs';
import {createQuickCalendar} from '../../scripts/exploration/quick-calendar.mjs';

const healer={
 actorUUID:'Actor.H',name:'医师 <甲>',hp:{value:19,max:21,unrecoverable:2},focus:{value:1,max:2}
};
const patient={
 actorUUID:'Actor.P',name:'患者',hp:{value:8,max:28,unrecoverable:0},focus:{value:0,max:0}
};

function fixture(t,interact,{actors=[healer,patient],result={status:'complete',notes:[],summarySaved:true},describeError,clock,atlas,submitError,onSubmit}={}) {
 const reads=[],writes=[],errors=[],notices=[],dialogs=[],hooks=new Map();
 const game={user:{id:'gm',isGM:true}};
 const previousCalendar=globalThis.CALENDARIA,previousAtlas=globalThis.ATLAS;
 if(clock){
  game.time={worldTime:-1000};game.modules=new Map([['calendaria',{active:true}]]);
  globalThis.CALENDARIA={api:clock,managers:{TimeClock:clock}};
  globalThis.ATLAS=atlas;
  t.after(()=>{globalThis.CALENDARIA=previousCalendar;globalThis.ATLAS=previousAtlas;});
 }
 const calendar=createQuickCalendar({game,Hooks:{
  on:(name,callback)=>{hooks.set(name,callback);return callback;},off:name=>hooks.delete(name)
 }});
 const panel=createQuickRecoveryPanel({
  game,quick:{
   async describe(ids,options){
    reads.push({ids,options});
    if(describeError)throw describeError;
    return {actors,minutes:120,expectedTime:-1000,requestId:'old-preview'};
   },
   async submit(request){writes.push(request);if(submitError)throw submitError;await onSubmit?.();return result;}
  },calendar,onError:error=>{errors.push(error);}
 });
 const wait=async options=>{
  dialogs.push(options);
  if(!options.render)return interact({options});
  const selected=new Set(actors.map(a=>a.actorUUID)),validation={},listeners={};
  const button={disabled:options.buttons.find(b=>b.action==='settle').disabled};
  const minutes={value:'',validity:{badInput:false},get valueAsNumber(){return this.value===''?NaN:Number(this.value);}};
  const pause={addEventListener:(event,listener)=>{pause[event]=listener;}},clockText={};
  const clockBox={querySelector:tag=>tag==='button'?pause:clockText};
  const form={
   elements:{minutes},
   querySelector:selector=>({
    'button[data-action="settle"]':button,'.quick-recovery-validation':validation,
    '.quick-recovery-clock':options.content.includes('class="quick-recovery-clock"')?clockBox:null,
   })[selector],
   querySelectorAll:()=>Array.from(selected,value=>({value})),
   addEventListener:(event,callback)=>{listeners[event]=callback;}
  };
  options.render(null,{element:{querySelector:()=>form}});
  const settle=()=>options.buttons.find(b=>b.action==='settle').callback({},Object.assign(button,{form}));
  const action=await interact({options,selected,minutes,button,validation,input:()=>listeners.input(),settle,
   pause,clockBox,clockText,hooks});
  if(action===null)return null;
  const config=options.buttons.find(b=>b.action===action);
  return (await config.callback({},Object.assign(button,{form})))??config.action;
 };
 const originalFoundry=globalThis.foundry,originalUI=globalThis.ui;
 globalThis.foundry={applications:{api:{DialogV2:{wait}}}};
 globalThis.ui={notifications:{info:message=>notices.push(message),warn:message=>notices.push(message)}};
 t.after(()=>{globalThis.foundry=originalFoundry;globalThis.ui=originalUI;});
 return {panel,reads,writes,errors,notices,dialogs,game,hooks};
}

test('one open shows the party and settles selected members until full by default',async t=>{
 const f=fixture(t,({options,selected,button,input})=>{
  assert.deepEqual(options.buttons.map(b=>b.action),['settle','cancel']);
  assert.match(options.content,/医师 &lt;甲&gt;/);
  assert.match(options.content,/HP 19\/21 · 可恢复至 19 · 聚能 1\/2/);
  assert.match(options.content,/时间上限[\s\S]*name="minutes"[^>]*placeholder="不限"/);
  assert.doesNotMatch(options.content,/<details>/);
  assert.match(options.content,/实际用时/);
  assert.doesNotMatch(options.content,/value="120"|required|治疗与计时规则|旧记录|收据/);
  selected.delete(patient.actorUUID);input();
  assert.equal(button.disabled,false);
  return 'settle';
 });
 const first=f.panel.open(),second=f.panel.open();
 assert.equal(first,second);
 assert.equal((await first)?.status,'complete',f.errors[0]?.message);
 assert.deepEqual(f.reads,[{ids:undefined,options:{resourcesOnly:true}}]);
 assert.deepEqual(f.writes,[{actorUUIDs:[healer.actorUUID],minutes:undefined}]);
 assert.deepEqual(f.notices,[]);assert.deepEqual(f.errors,[]);
 assert.equal(f.dialogs.length,1);
});

for(const cap of [0,30,1440])test('submits an explicit time limit of '+cap+' minutes',async t=>{
 const f=fixture(t,({selected,minutes,button,input})=>{
  selected.delete(healer.actorUUID);minutes.value=String(cap);input();
  assert.equal(button.disabled,false);
  return 'settle';
 });
 await f.panel.open([patient.actorUUID]);
 assert.deepEqual(f.reads,[{ids:[patient.actorUUID],options:{resourcesOnly:true}}]);
 assert.deepEqual(f.writes,[{actorUUIDs:[patient.actorUUID],minutes:cap}]);
});

test('cancel and native window dismissal leave the party untouched',async t=>{
 let action='cancel';
 const f=fixture(t,({options})=>{
  assert.equal(options.buttons.find(b=>b.action==='cancel').type,'button');
  return action;
 });
 await f.panel.open();action=null;await f.panel.open();
 assert.deepEqual(f.writes,[]);assert.deepEqual(f.errors,[]);
});

test('a party change blocks a stale default roster but not an explicit member list',async t=>{
 const f=fixture(t,()=>{
  f.game.actors.party={id:'new'};
  return 'settle';
 });
 f.game.actors={party:{id:'old'}};
 await f.panel.open();
 assert.equal(f.writes.length,0);
 assert.equal(f.errors.length,1);
 assert.match(f.errors[0].message,/队伍已切换/);
 await f.panel.open([healer.actorUUID,patient.actorUUID]);
 assert.equal(f.writes.length,1);
 assert.equal(f.errors.length,1);
});

test('a selected member removed from the same party cannot be settled from its old window',async t=>{
 const f=fixture(t,()=>{
  f.game.actors.party.members.pop();
  return 'settle';
 });
 f.game.actors={party:{members:[{uuid:healer.actorUUID},{uuid:patient.actorUUID}]}};
 await f.panel.open();
 assert.equal(f.writes.length,0);
 assert.match(f.errors[0].message,/已离队/);
});

test('a change to unselected party members does not interrupt a valid rest',async t=>{
 const f=fixture(t,({selected})=>{
  selected.delete(patient.actorUUID);
  f.game.actors.party.members.pop();
  return 'settle';
 });
 f.game.actors={party:{members:[{uuid:healer.actorUUID},{uuid:patient.actorUUID}]}};
 await f.panel.open();
 assert.deepEqual(f.writes,[{actorUUIDs:[healer.actorUUID],minutes:undefined}]);
 assert.deepEqual(f.errors,[]);
});

test('settlement stays on the button until the write returns, including a second submission or dismissal',async t=>{
 const release=Promise.withResolvers(),dismissed=Promise.withResolvers();
 const f=fixture(t,async({settle,button,input})=>{
  settle();
  assert.equal(button.disabled,true);
  assert.match(button.textContent,/正在结算/);
  input();
  assert.equal(button.disabled,true);
  settle();
  assert.equal(f.writes.length,1);
  dismissed.resolve();
  return null;
 },{onSubmit:()=>release.promise});
 const opened=f.panel.open();
 await dismissed.promise;
 assert.equal(f.panel.open(),opened);
 release.resolve();
 const result=await opened;
 assert.deepEqual(f.errors,[]);assert.equal(result.status,'complete');
 assert.equal(f.dialogs.length,1);assert.equal(f.writes.length,1);
});

test('the roster shows a recoverable HP floor of zero',async t=>{
 const actor={...healer,hp:{value:0,max:8,unrecoverable:9}};
 const f=fixture(t,({options})=>{
  assert.match(options.content,/可恢复至 0/);
  return null;
 },{actors:[actor]});
 await f.panel.open();
 assert.deepEqual(f.errors,[]);
});

test('an empty party cannot settle',async t=>{
 const f=fixture(t,({options,button})=>{
  assert.equal(button.disabled,true);
  assert.match(options.content,/没有可参与休息的角色/);
  return 'settle';
 },{actors:[]});
 await f.panel.open([]);
 assert.deepEqual(f.reads,[{ids:[],options:{resourcesOnly:true}}]);assert.deepEqual(f.writes,[]);assert.deepEqual(f.errors,[]);
});

test('empty selections and invalid time limits cannot be submitted',async t=>{
 const f=fixture(t,({selected,minutes,input,button,validation})=>{
  selected.clear();input();assert.equal(button.disabled,true);assert.match(validation.textContent,/勾选/);
  selected.add(patient.actorUUID);
  for(const value of ['-1','1.5','1441']){
   minutes.value=value;input();assert.equal(button.disabled,true);assert.match(validation.textContent,/分钟/);
  }
  minutes.value='';minutes.validity.badInput=true;input();assert.equal(button.disabled,true);
  minutes.validity.badInput=false;input();assert.equal(button.disabled,false);
  minutes.value='-1';input();
  return 'settle';
 });
 await f.panel.open();
 assert.deepEqual(f.writes,[]);assert.deepEqual(f.errors,[]);
});

test('a roster error reaches the GM without opening another panel',async t=>{
 const describeError=Error('遭遇进行中。');
 const f=fixture(t,assert.fail,{describeError});
 await f.panel.open([patient.actorUUID]);
 assert.deepEqual(f.errors,[describeError]);assert.deepEqual(f.dialogs,[]);assert.deepEqual(f.writes,[]);
});

test('a no-op reports the reason without opening a result dialog',async t=>{
 const result={status:'noop',notes:['大家都已恢复。']};
 const f=fixture(t,()=> 'settle',{result});
 assert.equal(await f.panel.open(),result);
 assert.equal(f.dialogs.length,1);assert.equal(f.notices.length,1);assert.match(f.notices[0],/大家都已恢复/);
 assert.deepEqual(f.errors,[]);
});

test('a partial result points to this settlement and allows opening again',async t=>{
 const result={status:'partial',summarySaved:true,notes:['有成员的写入未确认。'],messageId:'current'};
 const f=fixture(t,()=> 'settle',{result});
 assert.equal(await f.panel.open(),result);
 assert.equal(f.dialogs.length,1);assert.equal(f.notices.length,1);
 assert.match(f.notices[0],/本次|本张/);
 assert.equal(await f.panel.open(),result);
 assert.equal(f.writes.length,2);assert.deepEqual(f.errors,[]);
});

for(const status of ['complete','partial'])test('a '+status+' result appears locally if its summary could not be saved',async t=>{
 const result={status,summarySaved:false,summaryHTML:'<p>甲 10 HP，1 聚能</p>',notes:['聊天不可用']};
 const f=fixture(t,({options})=>{
  if(options.render)return 'settle';
  assert.equal(options.content,result.summaryHTML);
  assert.deepEqual(options.buttons.map(b=>b.action),['close']);
  return 'close';
 },{result});
 assert.equal(await f.panel.open(),result);
 assert.equal(f.dialogs.length,2);assert.equal(f.writes.length,1);assert.deepEqual(f.errors,[]);
});

test('a failed settlement reports the original error and can be reopened',async t=>{
 const submitError=Object.assign(Error('角色已离开。'),{quickRestMessageId:'previous'});
 const f=fixture(t,()=> 'settle',{submitError});
 await f.panel.open();await f.panel.open();
 assert.deepEqual(f.errors,[submitError,submitError]);assert.equal(f.dialogs.length,2);assert.equal(f.writes.length,2);
});

test('a player cannot read party members',async t=>{
 const f=fixture(t,assert.fail);
 f.game.user={id:'player',isGM:false};
 await f.panel.open();
 assert.equal(f.errors.length,1);
 assert.deepEqual(f.reads,[]);assert.deepEqual(f.dialogs,[]);assert.deepEqual(f.writes,[]);
});

test('losing GM permission while selecting prevents settlement',async t=>{
 const f=fixture(t,()=>{f.game.user.isGM=false;return 'settle';});
 await f.panel.open();
 assert.equal(f.errors.length,1);
 assert.equal(f.dialogs.length,1);assert.deepEqual(f.writes,[]);
});

for(const [authority,atlas] of [['the Atlas primary GM',{isPrimaryGM:true}],['no Atlas',undefined],['no primary GM field',{}]])
test(`pausing Calendaria with ${authority} waits for the final time batch and keeps the selection`,async t=>{
 let running=true,stops=0;
 const clock={isClockRunning:()=>running,predictedWorldTime:-993,stopClock(){running=false;stops++;}};
 const f=fixture(t,({selected,minutes,button,clockBox,clockText,pause,hooks,input})=>{
  selected.delete(healer.actorUUID);minutes.value='15';input();
  assert.equal(button.disabled,true);assert.equal(clockBox.hidden,false);assert.equal(pause.hidden,false);
  assert.match(clockText.textContent,/正在实时计时/);
  pause.click();
  assert.equal(button.disabled,true);assert.equal(pause.hidden,true);assert.match(clockText.textContent,/最后一批/);
  f.game.time.worldTime=-993;hooks.get('calendaria.worldTimeUpdated')();
  assert.equal(clockBox.hidden,true);assert.equal(button.disabled,false);
  return 'settle';
 },{clock,atlas});
 await f.panel.open();
 assert.deepEqual(f.errors,[]);assert.equal(stops,1);assert.equal(f.hooks.size,0);
 assert.deepEqual(f.writes,[{actorUUIDs:[patient.actorUUID],minutes:15}]);
});

test('a stopped calendar submits normally; an external start and stop updates the open form without changing the clock',async t=>{
 let running=false;
 const clock={isClockRunning:()=>running,predictedWorldTime:-1000,stopClock:assert.fail};
 const f=fixture(t,({button,clockBox,hooks})=>{
  assert.equal(button.disabled,false);assert.equal(clockBox.hidden,true);
  running=true;hooks.get('calendaria.clockStartStop')();
  assert.equal(button.disabled,true);assert.equal(clockBox.hidden,false);
  running=false;hooks.get('calendaria.clockStartStop')();
  assert.equal(button.disabled,false);assert.equal(clockBox.hidden,true);
  return 'settle';
 },{clock});
 await f.panel.open();assert.deepEqual(f.errors,[]);assert.equal(f.hooks.size,0);
 assert.equal(f.writes.length,1);assert.equal(f.dialogs.length,1);
});

test('a calendar exposing only stopClock leaves the regular settlement available',async t=>{
 const clock={stopClock:assert.fail};
 const f=fixture(t,({options,button})=>{
  assert.doesNotMatch(options.content,/data-quick-rest-pause/);
  assert.equal(button.disabled,false);
  return 'settle';
 },{clock});
 await f.panel.open();
 assert.deepEqual(f.errors,[]);assert.equal(f.writes.length,1);assert.equal(f.hooks.size,0);
});
