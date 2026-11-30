import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
import {installLagRecorderResumePatch,resumeMarker} from '../scripts/patches/lag-recorder-resume.mjs';

const WORLD='bob-2',KEY=`lag-recorder:resume:${WORLD}`,ID='LagRecorder1x08A',HOUR=3_600_000;
// The parts of the recorder the patch and core look at: the marker key in its command, the scope it reads.
const RECORDER='const RESUME = `lag-recorder:resume:${game.world.id}`;\nreturn typeof scope === "object" && scope?.lagRecorderResume === true ? "recording" : "not-resumed";';

function storage(entries={}){
  const map=new Map(Object.entries(entries));
  return {map,getItem:key=>map.has(key)?map.get(key):null,setItem:(key,value)=>map.set(key,String(value)),removeItem:key=>map.delete(key)};
}
function hooks(){
  const handlers=[];
  return {handlers,once(hook,fn){handlers.push({hook,fn});return handlers.length;},
    callAll(hook){for(const entry of handlers.filter(entry=>entry.hook===hook)){handlers.splice(handlers.indexOf(entry),1);entry.fn();}}};
}
function fakeMacro(extra={}){
  const macro={type:'script',command:RECORDER,canExecute:true,calls:[],execute(scope){macro.calls.push(scope);return Promise.resolve('recording');},...extra};
  return macro;
}
const marker=(extra={})=>JSON.stringify({at:Date.now()-HOUR,macroId:ID,count:0,page:'230832-049m',...extra});
function environment({isGM=true,ready=false,stored={[KEY]:marker()},macro=fakeMacro()}={}){
  const reports=[];
  const runtime={Hooks:hooks(),localStorage:storage(stored),
    game:{ready,user:{isGM},world:{id:WORLD},macros:new Map(macro?[[ID,macro]]:[])}};
  return {runtime,macro,reports,report:entry=>reports.push(structuredClone(entry))};
}
const settle=()=>new Promise(resolve=>setTimeout(resolve,0));
const quietWarn=async fn=>{const {warn}=console,lines=[];console.warn=(...args)=>lines.push(args.map(String).join(' '));try{await fn();}finally{console.warn=warn;}return lines;};

test('a fresh marker runs the recorder once, at ready, with lagRecorderResume in its scope',async()=>{
  const env=environment();
  const result=installLagRecorderResumePatch({runtime:env.runtime,report:env.report});
  assert.equal(result.status,'installed');
  assert.deepEqual(env.runtime.Hooks.handlers.map(entry=>entry.hook),['ready']);
  assert.deepEqual(env.macro.calls,[]);
  env.runtime.Hooks.callAll('ready');
  assert.deepEqual(env.macro.calls,[{lagRecorderResume:true}]);
  await settle();
  assert.deepEqual(result.stats,{resumed:1,errors:0});
  assert.deepEqual(env.reports,[
    {feature:'lagRecorderResume',status:'installed',stats:{resumed:0,errors:0}},
    {feature:'lagRecorderResume',status:'installed',stats:{resumed:0,errors:0},reason:'resuming'},
    {feature:'lagRecorderResume',status:'installed',stats:{resumed:1,errors:0},reason:'resumed'}]);
  // The macro only reads the marker; it is left for the recorder to update.
  assert.equal(env.runtime.localStorage.map.get(KEY),marker({at:JSON.parse(env.runtime.localStorage.map.get(KEY)).at}));
});

test('without a marker, and for players, nothing runs and nothing more is reported',()=>{
  for(const env of [environment({stored:{}}),environment({isGM:false})]){
    installLagRecorderResumePatch({runtime:env.runtime,report:env.report});
    env.runtime.Hooks.callAll('ready');
    assert.deepEqual(env.macro.calls,[]);
    assert.equal(env.reports.length,1);
  }
});

test('old, future and malformed markers are ignored with their reason',()=>{
  const cases=[
    [marker({at:Date.now()-13*HOUR}),'stale-marker'],
    [marker({at:Date.now()+60_000}),'stale-marker'],
    ['{"at":',"invalid-marker"],
    [JSON.stringify({at:'yesterday',macroId:ID}),'invalid-marker'],
    [JSON.stringify({at:Date.now(),macroId:5}),'invalid-marker'],
    ['null','invalid-marker']];
  for(const [stored,reason] of cases){
    const env=environment({stored:{[KEY]:stored}});
    installLagRecorderResumePatch({runtime:env.runtime,report:env.report});
    env.runtime.Hooks.callAll('ready');
    assert.deepEqual(env.macro.calls,[],stored);
    assert.equal(env.reports.at(-1).reason,reason,stored);
  }
  // Exactly 12 hours old still counts; another world's marker does not.
  const now=Date.now();
  assert.ok(resumeMarker(storage({[KEY]:marker({at:now-12*HOUR})}),WORLD,now).marker);
  assert.equal(resumeMarker(storage({[KEY]:marker()}),'cotct',now).reason,'no-marker');
});

test('the marker must name an existing recorder macro the user may execute',()=>{
  const cases=[
    [{macro:null},'macro-missing'],
    [{macro:fakeMacro({command:'ui.notifications.info("hi")'})},'not-recorder'],
    [{macro:fakeMacro({type:'chat'})},'not-recorder'],
    [{macro:fakeMacro({canExecute:false})},'cannot-execute']];
  for(const [options,reason] of cases){
    const env=environment(options);
    installLagRecorderResumePatch({runtime:env.runtime,report:env.report});
    env.runtime.Hooks.callAll('ready');
    assert.deepEqual(env.macro?.calls??[],[],reason);
    assert.equal(env.reports.at(-1).reason,reason);
    assert.equal(env.reports.at(-1).stats.resumed,0);
  }
});

test('a storage that throws is reported, not thrown',()=>{
  const env=environment();
  env.runtime.localStorage.getItem=()=>{throw new DOMException('denied','SecurityError');};
  installLagRecorderResumePatch({runtime:env.runtime,report:env.report});
  env.runtime.Hooks.callAll('ready');
  assert.equal(env.reports.at(-1).reason,'storage-unavailable');
  assert.deepEqual(env.macro.calls,[]);
});

test('a recorder that declines, or answers nothing, is not counted as resumed',async()=>{
  for(const [answer,reason] of [['resume-limit','recorder-resume-limit'],[undefined,'recorder-no-answer'],[true,'recorder-no-answer']]){
    const env=environment({macro:fakeMacro({execute:()=>Promise.resolve(answer)})});
    const result=installLagRecorderResumePatch({runtime:env.runtime,report:env.report});
    env.runtime.Hooks.callAll('ready');
    await settle();
    assert.deepEqual(result.stats,{resumed:0,errors:0},String(answer));
    assert.equal(env.reports.at(-1).reason,reason);
  }
});

test('a macro that rejects or throws is counted and logged',async()=>{
  const rejected=environment({macro:fakeMacro({execute:()=>Promise.reject(new Error('boom'))})});
  const thrown=environment({macro:fakeMacro({execute:()=>{throw new Error('sync boom');}})});
  const results=[];
  const lines=await quietWarn(async()=>{
    for(const env of [rejected,thrown]){
      results.push(installLagRecorderResumePatch({runtime:env.runtime,report:env.report}));
      env.runtime.Hooks.callAll('ready');
    }
    await new Promise(resolve=>setTimeout(resolve,0));
  });
  // The entry keeps the reported object, so a later failure shows in its live stats.
  for(const result of results)assert.deepEqual(result.stats,{resumed:0,errors:1});
  for(const env of [rejected,thrown])assert.equal(env.reports.at(-1).reason,'recorder-failed');
  assert.equal(lines.length,2);
  assert.ok(lines.every(line=>line.startsWith('av-v14-hotfix | lagRecorderResume: the recorder macro failed')));
});

test('installed after ready, it resumes at once',()=>{
  const env=environment({ready:true});
  installLagRecorderResumePatch({runtime:env.runtime,report:env.report});
  assert.deepEqual(env.runtime.Hooks.handlers,[]);
  assert.deepEqual(env.macro.calls,[{lagRecorderResume:true}]);
});

test('a second install is reported and registers nothing; a runtime without Hooks is unsupported',()=>{
  const env=environment();
  assert.equal(installLagRecorderResumePatch({runtime:env.runtime}).status,'installed');
  assert.equal(installLagRecorderResumePatch({runtime:env.runtime}).status,'already-installed');
  assert.equal(env.runtime.Hooks.handlers.length,1);
  assert.equal(installLagRecorderResumePatch({runtime:{}}).status,'unsupported-runtime');
});

// The installed core's BaseMacro and its client Macro members, as in package-macro-copies.test.mjs: approval,
// canExecute and #executeScript run as in Foundry.
const app=process.env.FVTT_NATIVE_APP??'C:/Program Files/Foundry Virtual Tabletop/resources/app';
const file=`${app}/client/documents/macro.mjs`;
const native=fs.existsSync(file)?fs.readFileSync(file,'utf8'):null;
const approval=!!native?.includes('get isApproved()');
const skipNative=!native?'Set FVTT_NATIVE_APP to the installed Foundry resources/app':!approval&&'this core has no macro approval (14.371 or later)';
const ns=native&&approval?await import(pathToFileURL(`${app}/common/server.mjs`).href):null;
const ids={gm:'gamemaster000000',player:'playerplayer0000'};
const warnings=[];
let Macro;
if(ns){
  class Collection extends Map {*[Symbol.iterator](){yield* this.values();}}
  const ROLES=ns.CONST.USER_ROLES;
  const person=(id,role)=>({id,role,isBanned:false,character:null,hasRole(value){return this.role>=(typeof value==='string'?ROLES[value]:value);},
    get isGM(){return this.hasRole(ROLES.ASSISTANT);},get isTrusted(){return this.hasRole(ROLES.TRUSTED);}});
  const users=new Collection([[ids.gm,person(ids.gm,ROLES.GAMEMASTER)],[ids.player,person(ids.player,ROLES.PLAYER)]]);
  Object.assign(globalThis,{CONST:ns.CONST,CONFIG:{Macro:{}},canvas:{ready:false},Hooks:{onError(){}},
    foundry:{...ns,utils:{...ns.utils,AsyncFunction:(async()=>{}).constructor},documents:{...ns.documents,ChatMessage:{implementation:{getSpeaker:()=>({})}}}},
    game:{users,user:users.get(ids.gm),ready:false,world:{id:WORLD},release:{version:'14.371',generation:14,build:371},system:{id:'pf2e',version:'8.7.2'},
      model:{Macro:{chat:{},script:{}},User:{base:{}},Folder:{base:{}}},actors:{get:()=>null},macros:new Collection(),packs:new Collection()},
    ui:{notifications:{warn:(message,options)=>warnings.push(options?.format?{message,...options.format}:{message}),error:message=>warnings.push({message})}}});
  const start=native.indexOf('  get isAuthor()'),end=native.lastIndexOf('  /**',native.indexOf('_onClickDocumentLink('));
  Macro=(0,eval)(`(BaseMacro)=>class Macro extends BaseMacro {
  get compendium() { return null; }
  get sheet() { return {render(){}}; }
${native.slice(start,end)}
}`)(ns.documents.BaseMacro);
}
// The recorder as write-macro.js stores it: authored by the world's Gamemaster, owned by that GM only.
function worldRecorder(extra={}){
  const macro=new Macro({_id:ID,name:'卡顿记录仪（GM）',type:'script',author:ids.gm,command:RECORDER,ownership:{default:0,[ids.gm]:3},...extra});
  game.macros.clear();game.macros.set(ID,macro);warnings.length=0;
  // Keep what core's execute returns, to await the macro's own result.
  const results=[],execute=macro.execute;
  macro.execute=function(...args){const value=execute.apply(this,args);results.push(value);return value;};
  return {macro,results};
}
const nativeRuntime=()=>({Hooks:hooks(),localStorage:storage({[KEY]:marker()}),game});

test('core 14.371 approves the GM-authored recorder for the GM and hands it the scope',{skip:skipNative},async()=>{
  game.user=game.users.get(ids.gm);
  const {macro,results}=worldRecorder();
  assert.equal(macro._source.approver,null);
  assert.equal(macro.isApproved,true);
  assert.equal(macro.canExecute,true);
  const runtime=nativeRuntime(),reports=[];
  installLagRecorderResumePatch({runtime,report:entry=>reports.push(entry)});
  runtime.Hooks.callAll('ready');
  assert.equal(results.length,1);
  assert.equal(await results[0],'recording');
  assert.deepEqual(warnings,[]);
  assert.equal(reports.at(-1).reason,'resumed');
  // Started by hand (no scope key) the same command sees no resume; a bare identifier would not exist.
  assert.equal(await Macro.prototype.execute.call(macro,{}),'not-resumed');
  macro.updateSource({command:`${RECORDER.split('\n')[0]}\nreturn lagRecorderResume;`});
  await assert.rejects(Macro.prototype.execute.call(macro,{}),ReferenceError);
  assert.equal(await Macro.prototype.execute.call(macro,{lagRecorderResume:true}),true);
});

test('a recorder copy authored by a player is left alone until a GM approves it',{skip:skipNative},async()=>{
  game.user=game.users.get(ids.gm);
  const unapproved=worldRecorder({author:ids.player});
  assert.equal(unapproved.macro.canExecute,false);
  const runtime=nativeRuntime(),reports=[];
  installLagRecorderResumePatch({runtime,report:entry=>reports.push(entry)});
  runtime.Hooks.callAll('ready');
  assert.equal(reports.at(-1).reason,'cannot-execute');
  assert.equal(unapproved.results.length,0);
  assert.deepEqual(warnings,[],'core\'s approval warning is not raised either');
  const approved=worldRecorder({author:ids.player,approver:ids.gm});
  const again=nativeRuntime();
  installLagRecorderResumePatch({runtime:again});
  again.Hooks.callAll('ready');
  assert.equal(await approved.results[0],'recording');
});
