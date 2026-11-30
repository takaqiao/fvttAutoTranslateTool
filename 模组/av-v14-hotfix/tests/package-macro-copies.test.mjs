import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
import {installPackageMacroCopiesPatch} from '../scripts/patches/package-macro-copies.mjs';

// The installed core's own BaseMacro (fields, ownership, Document permissions) and its client Macro
// members from isAuthor through #executeScript, so instance fields and source behave as in Foundry.
const app=process.env.FVTT_NATIVE_APP??'C:/Program Files/Foundry Virtual Tabletop/resources/app';
const file=`${app}/client/documents/macro.mjs`;
const native=fs.existsSync(file)?fs.readFileSync(file,'utf8'):null;
const approval=!!native?.includes('get isApproved()');
const needs=want=>!native?'Set FVTT_NATIVE_APP to the installed Foundry resources/app'
  :want!==approval&&(want?'this core has no macro approval (14.371 or later)':'this core has macro approval');
const ns=native?await import(pathToFileURL(`${app}/common/server.mjs`).href):null;

class Collection extends Map {*[Symbol.iterator](){yield* this.values();}}
const ROLES=ns?.CONST.USER_ROLES,LEVELS=ns?.CONST.DOCUMENT_OWNERSHIP_LEVELS;
const person=(id,role)=>({id,role,isBanned:false,hasRole(value){return this.role>=(typeof value==='string'?ROLES[value]:value);},
  get isGM(){return this.hasRole(ROLES.ASSISTANT);},get isTrusted(){return this.hasRole(ROLES.TRUSTED);}});
const ids={gm:'gamemaster000000',trusted:'trustedplayer000',player:'playerplayer0000',other:'otherplayer00000'};
const warnings=[],sheets=[],logs=[];
let Macro;
if(ns){
  const users=new Collection([[ids.gm,person(ids.gm,ROLES.GAMEMASTER)],[ids.trusted,person(ids.trusted,ROLES.TRUSTED)],
    [ids.player,person(ids.player,ROLES.PLAYER)],[ids.other,person(ids.other,ROLES.PLAYER)]]);
  Object.assign(globalThis,{CONST:ns.CONST,CONFIG:{Macro:{}},canvas:{ready:false},Hooks:{onError(){}},
    foundry:{...ns,utils:{...ns.utils,AsyncFunction:(async()=>{}).constructor},documents:{...ns.documents,ChatMessage:{implementation:{getSpeaker:()=>({})}}}},
    game:{users,user:null,release:{version:'14.371',generation:14,build:371},system:{id:'pf2e',version:'8.7.2'},world:{id:'world'},model:{Macro:{chat:{},script:{}},User:{base:{}},Folder:{base:{}}},actors:{get:()=>null},macros:new Collection(),packs:new Collection()},
    ui:{notifications:{warn:(message,options)=>warnings.push(options?.format?{message,...options.format}:{message}),error:message=>warnings.push({message})},chat:{processMessage:async()=>'chat'}}});
}
// A new client Macro class per test: the patch records the class it wrapped.
function makeMacro(){
  const start=native.indexOf('  get isAuthor()'),end=native.lastIndexOf('  /**',native.indexOf('_onClickDocumentLink('));
  assert(start>0&&end>start,'Macro members not found in '+file);
  return (0,eval)(`(BaseMacro,sheets)=>class Macro extends BaseMacro {
  get compendium() { return this.pack ? game.packs.get(this.pack) : null; }
  get sheet() { return {render:()=>sheets.push(this.name)}; }
${native.slice(start,end)}
}`)(ns.documents.BaseMacro,sheets);
}

function environment(user='player'){
  Macro=makeMacro();
  game.packs.clear();game.macros.clear();game.user=game.users.get(ids[user]);
  warnings.length=sheets.length=logs.length=0;
  const registered=[];
  const runtime={game,foundry:{documents:{Macro}},libWrapper:{register(moduleId,target,fn,type){
    registered.push({moduleId,target,type});
    const original=Macro.prototype.execute;
    Macro.prototype.execute=function(...args){return Reflect.apply(fn,this,[original.bind(this),...args]);};
  }}};
  return {runtime,registered,as:name=>{game.user=game.users.get(ids[name]);}};
}
// A compendium as core holds it: index from the start, documents cached once loaded.
function pack(id,docs,{packageType='module',fail=null}={}){
  const cache=new Map();
  const value={collection:id,documentName:'Macro',metadata:{id,packageType},index:new Map(docs.map(doc=>[doc._id,{_id:doc._id,name:doc.name}])),calls:0,cache,
    getUserLevel:user=>user.isGM?LEVELS.OWNER:LEVELS.LIMITED,
    get:docId=>cache.get(docId),
    async getDocument(docId){
      value.calls++;
      if(fail)throw new Error(fail);
      if(!cache.has(docId)){const doc=docs.find(entry=>entry._id===docId);if(!doc)return null;cache.set(docId,new Macro(structuredClone(doc),{pack:id}));}
      return cache.get(docId);
    },
    async getDocuments(){for(const doc of docs)await value.getDocument(doc._id);return [...cache.values()];}};
  game.packs.set(id,value);
  return value;
}
const quiet=async fn=>{const {warn,info}=console;console.warn=(...args)=>logs.push(['warn',String(args[0])]);console.info=(...args)=>logs.push(['info',String(args[0])]);
  try{return await fn();}finally{Object.assign(console,{warn,info});}};

const WORKBENCH='xdy-pf2e-workbench.asymonous-benefactor-macros-internal';
// Workbench's internal Lingering Fortissimo as stored in its pack: no author, no approver.
const fortissimo={_id:'6O47AtPDtBGa9EC7',name:'XDY DO_NOT_IMPORT Lingering Fortissimo',type:'script',author:null,
  img:'icons/svg/dice-target.svg',command:'return `ran ${game.user.id} ${scope.marker ?? ""}`;',ownership:{default:1}};
// What PF2e Automations Patreon V3 does: load the pack, copy the macro, raise ownership, execute.
async function patreonCopy(){
  const original=(await game.packs.get(WORKBENCH).getDocuments()).find(macro=>macro.name===fortissimo.name);
  const copy=new Macro(original.toObject());
  copy.ownership.default=3;
  return copy;
}
const ran=(user,marker='')=>`ran ${ids[user]} ${marker}`;
const refusal={message:'MACRO.APPROVAL.Required',name:fortissimo.name};

test('14.371 refuses a copy of a module compendium macro for every user and has nothing to approve',{skip:needs(true)},async()=>{
  for(const user of ['player','trusted','gm']){
    environment(user);
    pack(WORKBENCH,[fortissimo]);
    const copy=await patreonCopy();
    // The pack document itself runs: it is package-authored.
    assert.equal(await game.packs.get(WORKBENCH).get(fortissimo._id).execute(),ran(user),user);
    assert.equal(copy.execute(),undefined,user);
    assert.deepEqual(warnings,[refusal],user);
    assert.equal(copy.isApproved,false);
  }
});

test('a copy of a cached original runs at once, as the original would',{skip:needs(true)},async()=>{
  for(const user of ['player','gm']){
    const env=environment(user);
    pack(WORKBENCH,[fortissimo]);
    const result=installPackageMacroCopiesPatch({runtime:env.runtime});
    assert.equal(result.status,'installed');
    assert.deepEqual(env.registered,[{moduleId:'av-v14-hotfix',target:'foundry.documents.Macro.prototype.execute',type:'MIXED'}]);
    const copy=await patreonCopy();
    const lookups=game.packs.get(WORKBENCH).calls;
    assert.equal(await quiet(()=>copy.execute({marker:'scope'})),ran(user,'scope'),user);
    assert.equal(game.packs.get(WORKBENCH).calls,lookups,'decided from the pack cache');
    assert.deepEqual(warnings,[],user);
    assert.deepEqual(result.stats,{allowed:1,refused:0});
    assert.deepEqual(logs,[['info',`av-v14-hotfix | packageMacroCopies: running a copy of ${WORKBENCH} ${fortissimo.name}`]]);
    // Each copy is decided on its own; the prototype keeps core's answer.
    const next=await patreonCopy();
    assert.equal(next.isApproved,false);
    assert.equal(await quiet(()=>next.execute()),ran(user));
    assert.deepEqual(result.stats,{allowed:2,refused:0});
  }
});

test('the copy starts in the caller\'s turn, so context set around execute() is seen',{skip:needs(true)},async()=>{
  const env=environment();
  const probe={...fortissimo,command:'return globalThis.__selected;'};
  pack(WORKBENCH,[probe]);
  installPackageMacroCopiesPatch({runtime:env.runtime});
  const original=(await game.packs.get(WORKBENCH).getDocuments())[0];
  const copy=new Macro(original.toObject());
  copy.ownership.default=3;
  globalThis.__selected=true;
  const started=quiet(()=>copy.execute());
  globalThis.__selected=false;
  assert.equal(await started,true);
  delete globalThis.__selected;
});

test('an original that is not cached is fetched first; Sequencer\'s new Macro(doc) runs too',{skip:needs(true)},async()=>{
  const env=environment();
  const workbench=pack(WORKBENCH,[fortissimo]);
  const {stats}=installPackageMacroCopiesPatch({runtime:env.runtime});
  const copy=await patreonCopy();
  workbench.cache.clear();
  const pending=quiet(()=>copy.execute());
  assert(pending instanceof Promise);
  assert.equal(await pending,ran('player'));
  assert.equal(workbench.cache.size,1);
  const sequencer=new Macro(workbench.get(fortissimo._id));
  sequencer.ownership.default=3;
  assert.equal(await quiet(()=>sequencer.execute()),ran('player'));
  assert.deepEqual(warnings,[]);
  assert.deepEqual(stats,{allowed:2,refused:0});
});

test('edited copies stay refused, also when the command changes after approval',{skip:needs(true)},async()=>{
  const env=environment('gm');
  pack(WORKBENCH,[fortissimo]);
  const {stats}=installPackageMacroCopiesPatch({runtime:env.runtime});
  const stored=await patreonCopy();
  stored.updateSource({command:'return "edited source";'});
  stored.ownership.default=3;
  const executable=await patreonCopy();
  executable.command='return "edited instance";';
  assert.notEqual(executable.command,executable._source.command);
  for(const macro of [stored,executable])assert.equal(macro.execute(),undefined);
  const approved=await patreonCopy();
  assert.equal(await quiet(()=>approved.execute()),ran('gm'));
  approved.updateSource({command:'return "edited later";'});
  approved.ownership.default=3;
  assert.equal(approved.isApproved,false);
  assert.equal(approved.execute(),undefined);
  assert.deepEqual(warnings,[refusal,refusal,refusal]);
  assert.deepEqual(stats,{allowed:1,refused:3});
});

test('world compendiums, originals that require approval and unknown ids stay refused',{skip:needs(true)},async()=>{
  const env=environment();
  pack('world.macros',[{...fortissimo,_id:'worldPackMacro01'}],{packageType:'world'});
  const locked=pack('some-module.locked',[{...fortissimo,_id:'requiredMacro001',approver:'required'}]);
  pack(WORKBENCH,[fortissimo]);
  const {stats}=installPackageMacroCopiesPatch({runtime:env.runtime});
  await locked.getDocuments();
  const fromWorldPack=new Macro({...fortissimo,_id:'worldPackMacro01',ownership:{default:3}});
  const required=new Macro({...fortissimo,_id:'requiredMacro001',approver:'required',ownership:{default:3}});
  const unknown=new Macro({...fortissimo,_id:'notInAnyPack0001',ownership:{default:3}});
  for(const macro of [fromWorldPack,required,unknown])assert.equal(macro.execute(),undefined,macro.id);
  assert.deepEqual(warnings.map(entry=>entry.message),Array(3).fill('MACRO.APPROVAL.Required'));
  // Only the copy of a package macro id counts as refused.
  assert.deepEqual(stats,{allowed:0,refused:1});
});

test('the same id in two packs: a differing or failing pack is passed over',{skip:needs(true)},async()=>{
  const env=environment();
  pack('aaa.differs',[{...fortissimo,command:'return "other";'}]);
  pack(WORKBENCH,[fortissimo]);
  const {stats}=installPackageMacroCopiesPatch({runtime:env.runtime});
  await game.packs.get('aaa.differs').getDocuments();
  const copy=new Macro({...fortissimo,ownership:{default:3}});
  assert.equal(await quiet(()=>copy.execute()),ran('player'));
  game.packs.clear();
  pack('aaa.broken',[{...fortissimo,command:'return "other";'}],{fail:'socket timeout'});
  pack(WORKBENCH,[fortissimo]);
  assert.equal(await quiet(()=>new Macro({...fortissimo,ownership:{default:3}}).execute()),ran('player'));
  assert(logs.some(([level,text])=>level==='warn'&&text==='av-v14-hotfix | packageMacroCopies could not load a macro from aaa.broken'));
  game.packs.clear();
  pack(WORKBENCH,[fortissimo],{fail:'socket timeout'});
  assert.equal(await quiet(()=>new Macro({...fortissimo,ownership:{default:3}}).execute()),undefined);
  assert.deepEqual(warnings,[refusal]);
  assert.deepEqual(stats,{allowed:2,refused:1});
});

test('saved world macros, ownership refusals and runnable macros are left to core',{skip:needs(true)},async()=>{
  const env=environment();
  const workbench=pack(WORKBENCH,[fortissimo]);
  const {stats}=installPackageMacroCopiesPatch({runtime:env.runtime});
  // A world macro imported with the pack's id and authored by another player.
  const imported=new Macro({...fortissimo,author:ids.other,ownership:{default:3}});
  game.macros.set(imported.id,imported);
  assert.equal(imported.execute(),undefined);
  // A copy the player may not even see.
  const hidden=new Macro({...fortissimo,_id:'hiddenCopy000001',ownership:{default:0}});
  assert.equal(hidden.execute(),undefined);
  assert.deepEqual(warnings.map(entry=>entry.message),['MACRO.APPROVAL.Required','MACRO.APPROVAL.Required']);
  // A GM clicking an unapproved world macro still gets core's prompt and sheet, synchronously.
  env.as('gm');
  const unapproved=new Macro({...fortissimo,_id:'unapprovedWorld1',author:ids.other,approver:'required',ownership:{default:3}});
  game.macros.set(unapproved.id,unapproved);
  assert.equal(unapproved.execute({}, {promptApproval:true}),undefined);
  assert.deepEqual(sheets,[fortissimo.name]);
  // Runnable macros take core's path without a lookup.
  env.as('player');
  const own=new Macro({...fortissimo,_id:'playerOwnMacro01',author:ids.player,ownership:{default:3}});
  const trusted=new Macro({...fortissimo,_id:'trustedMacro0001',author:ids.trusted,ownership:{default:3}});
  const chat=new Macro({...fortissimo,_id:'chatMacro0000001',type:'chat',command:'hello',ownership:{default:3}});
  for(const macro of [own,trusted])assert.equal(await macro.execute(),ran('player'));
  assert.equal(await chat.execute(),'chat');
  assert.equal(workbench.calls,0);
  assert.deepEqual(stats,{allowed:0,refused:0});
});

test('a second install is reported and does not wrap again',{skip:needs(true)},()=>{
  const env=environment();
  assert.equal(installPackageMacroCopiesPatch({runtime:env.runtime}).status,'installed');
  assert.equal(installPackageMacroCopiesPatch({runtime:env.runtime}).status,'already-installed');
  assert.equal(env.registered.length,1);
});

test('a core without macro approval runs the copy itself and is not wrapped',{skip:needs(false)},async()=>{
  const env=environment();
  pack(WORKBENCH,[fortissimo]);
  const reports=[];
  const result=installPackageMacroCopiesPatch({runtime:env.runtime,report:entry=>reports.push(entry)});
  assert.deepEqual(result,{feature:'packageMacroCopies',status:'inactive',reason:'no-macro-approval'});
  assert.deepEqual(reports,[result]);
  assert.deepEqual(env.registered,[]);
  assert.equal(await (await patreonCopy()).execute(),ran('player'));
  assert.deepEqual(warnings,[]);
});

test('missing libWrapper or Macro is reported',()=>{
  assert.equal(installPackageMacroCopiesPatch({runtime:{foundry:{documents:{}}}}).status,'unsupported-runtime');
  assert.equal(installPackageMacroCopiesPatch({runtime:{foundry:{documents:{Macro:class{}}}}}).status,'unsupported-runtime');
});
