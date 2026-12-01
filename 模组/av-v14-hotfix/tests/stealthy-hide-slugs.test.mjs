import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {createHash} from 'node:crypto';
import {installStealthyHideSlugsPatch,slugsReferences} from '../scripts/patches/stealthy-hide-slugs.mjs';

const fixture=JSON.parse(fs.readFileSync(new URL('./fixtures/stealthy-hide.json',import.meta.url),'utf8'));
const ENTRY='modules/pf2e-stealthy/dist/main.min.js';
// Objects made in a VM context have that context's prototypes; compare their JSON.
const plain=value=>JSON.parse(JSON.stringify(value));

// Stealthy enabled with `sources` as its esmodules, served by path.
function runtimeFor(sources,{active=true}={}){
  const files=new Map(Object.entries(sources)),requested=[];
  return {requested,game:{modules:new Map([['pf2e-stealthy',{active,esmodules:new Set(files.keys())}]])},
    foundry:{utils:{getRoute:path=>`/${path}`}},
    fetch:async url=>{
      requested.push(url);
      const text=files.get(url.slice(1));
      return text===undefined?{ok:false,status:404}:{ok:true,status:200,text:async()=>text};
    }};
}
const install=(runtime,reports=[])=>installStealthyHideSlugsPatch({runtime,report:entry=>reports.push(entry)});

// Stealthy 1.6.1's resolveHide with its own constants, in a context whose global the patch installs on.
// N, Stealthy's lookup of the hider's current stealth to the observer, answers `was`.
function hideContext(sources={[ENTRY]:fixture['1.6.1'].resolveHide}){
  const context=vm.createContext({}),{resolveHide,dos,stealth,stealthLabels,slugs}=fixture['1.6.1'];
  const name=resolveHide.match(/^function ([\w$]+)\(/)[1];
  vm.runInContext(`var a="pf2e-stealthy",E=${dos},p=${stealth},L=${stealthLabels},was=0;function N(){return was;}\n${resolveHide}\nglobalThis.resolveHide=${name};globalThis.bundledSlugs=${slugs};`,context);
  const global=vm.runInContext('globalThis',context);
  Object.assign(global,runtimeFor(sources));
  return {context,global};
}
const origin=(...slugs)=>({tokenDoc:{actor:{items:slugs.map(slug=>({system:{slug}}))}}});
const check=degreeOfSuccess=>({tokenDoc:{id:'observer'},degreeOfSuccess});

test('only member reads of a name nothing binds are the unbound shape',()=>{
  assert.equal(slugsReferences('x.some(i=>i.slug===SLUGS.legendarySneak)'),'unbound');
  assert.equal(slugsReferences('f(SLUGS?.a, `${SLUGS.b}`)'),'unbound');
  for(const source of ['const SLUGS={a:1};f(SLUGS.a)','import {SLUGS} from "./const.js";f(SLUGS.a)','var C={},SLUGS=C;f(SLUGS.a)',
    'f(SLUGS.a);SLUGS=g()','f(SLUGS.a,{SLUGS})','typeof SLUGS<"u"&&SLUGS.a'])assert.equal(slugsReferences(source),'bound',source);
  for(const source of ['f(C.legendarySneak)','f(o.SLUGS.a,{SLUGS:1})','// SLUGS.a\nf("SLUGS.a")','f(`SLUGS.a`)'])
    assert.equal(slugsReferences(source),null,source);
  assert.throws(()=>slugsReferences('if(a){}/x/.test(b)'),{message:'source-shape-unsupported'});
});

test('1.6.1 resolveHide throws without SLUGS and resolves with the installed global',async()=>{
  const {context,global}=hideContext(),hider=origin('stealth','legendary-sneak');
  assert.throws(()=>global.resolveHide(hider,check(2)),{name:'ReferenceError',message:'SLUGS is not defined'});
  const reports=[],result=await install(global,reports);
  assert.equal(result.status,'installed');assert.deepEqual(reports,[result]);
  assert.deepEqual(global.requested,[`/${ENTRY}`]);
  const hidden=check(2);global.resolveHide(hider,hidden);
  assert.deepEqual(plain(hidden.tooltips),[{format:'pf2e-stealthy.sneak.legendarySneak'}]);
  assert.deepEqual([hidden.was,hidden.stealth,hidden.stealthLabel],[0,1,'hidden']);
  vm.runInContext('was=2',context);
  const kept=check(3);global.resolveHide(origin('stealth'),kept);
  assert.deepEqual(plain(kept.tooltips),[{format:'pf2e-stealthy.hide.retain'}]);
  assert.deepEqual([kept.was,kept.stealth,kept.stealthLabel],[2,2,'undetected']);
  const seen=check(1);global.resolveHide(origin(),seen);
  assert.deepEqual([seen.tooltips,seen.stealth,seen.stealthLabel],[undefined,0,'observed']);
  // Three items looked at before the legendary sneak was found, then one.
  assert.equal(result.stats.reads,3);
});

test('the global holds Stealthy\'s SLUGS, read-only and not enumerable',async()=>{
  const {global}=hideContext();
  await install(global);
  assert.deepEqual(plain(global.SLUGS),plain(global.bundledSlugs));
  // A VM context's global ignores writes to an accessor instead of throwing, so writes are checked on a plain global.
  const runtime=runtimeFor({[ENTRY]:fixture['1.6.1'].resolveHide});
  await install(runtime);
  const descriptor=Object.getOwnPropertyDescriptor(runtime,'SLUGS');
  assert.equal(descriptor.enumerable,false);assert.equal(descriptor.set,undefined);
  assert.equal(Object.keys(runtime).includes('SLUGS'),false);
  assert.throws(()=>{runtime.SLUGS={};},TypeError);
  assert.throws(()=>{runtime.SLUGS.legendarySneak='x';},TypeError);
  assert.equal(runtime.SLUGS.legendarySneak,'legendary-sneak');
});

test('a source without the unbound read is left alone as upstream-fixed',async()=>{
  const {resolveHide,slugs}=fixture['1.6.1'];
  const sources=[
    fixture['1.5.0'].resolveHide,
    // An import of SLUGS: renamed to the bundle's constant, or kept and declared.
    `var C=${slugs};${resolveHide.replace('SLUGS.','C.')}`,
    `var a="pf2e-stealthy";const SLUGS=${slugs};${resolveHide}`];
  for(const source of sources){
    const runtime=runtimeFor({[ENTRY]:source}),result=await install(runtime);
    assert.deepEqual([result.status,result.reason],['skipped','upstream-fixed']);
    assert.equal('SLUGS' in runtime,false);
  }
  // One esmodule with the read is enough.
  const mixed=runtimeFor({'modules/pf2e-stealthy/a.js':fixture['1.5.0'].resolveHide,[ENTRY]:resolveHide});
  assert.equal((await install(mixed)).status,'installed');
});

test('an existing SLUGS global is not replaced',async()=>{
  const runtime=runtimeFor({[ENTRY]:fixture['1.6.1'].resolveHide}),theirs={legendarySneak:'legendary-sneak'};
  runtime.SLUGS=theirs;
  const result=await install(runtime);
  assert.deepEqual([result.status,result.reason],['skipped','global-defined']);
  assert.equal(result.detail,'SLUGS.legendarySneak is "legendary-sneak"');
  assert.equal(runtime.SLUGS,theirs);
});

test('Stealthy disabled, unreadable or unscannable source installs nothing',async()=>{
  const inactive=runtimeFor({[ENTRY]:fixture['1.6.1'].resolveHide},{active:false});
  assert.deepEqual(await install(inactive),{feature:'stealthyHideSlugs',status:'skipped',reason:'module-inactive'});
  assert.deepEqual(inactive.requested,[]);
  const missing=runtimeFor({[ENTRY]:fixture['1.6.1'].resolveHide});missing.game.modules.get('pf2e-stealthy').esmodules.add('modules/pf2e-stealthy/gone.js');
  const unavailable=await install(missing);
  assert.deepEqual([unavailable.status,unavailable.reason],['skipped','source-unavailable']);
  assert.match(unavailable.detail,/gone\.js: HTTP 404/);
  assert.equal('SLUGS' in missing,false);
  const unscannable=runtimeFor({[ENTRY]:`${fixture['1.6.1'].resolveHide};if(a){}/x/.test(b)`});
  assert.equal((await install(unscannable)).status,'unsupported-source');
  assert.equal('SLUGS' in unscannable,false);
});

// The release bundles are not kept in this repository; each variable names a saved dist/main.min.js,
// identified by its file hash.
for(const {version,env:variable,status} of [
  {version:'1.6.1',env:'STEALTHY_161_BUNDLE',status:['installed',undefined]},
  {version:'1.5.0',env:'STEALTHY_150_BUNDLE',status:['skipped','upstream-fixed']}]){
  const path=process.env[variable];
  test(`Stealthy ${version} bundle: ${status.filter(Boolean).join(' / ')}`,{skip:path?false:`${variable} is not set`},async()=>{
    const text=fs.readFileSync(path,'utf8'),provenance=fixture.provenance[version];
    assert.equal(createHash('sha256').update(text).digest('hex'),provenance.bundleSha256);
    for(const [key,{start,end}] of Object.entries(provenance.fragments))assert.equal(text.slice(start,end),fixture[version][key],key);
    const runtime=runtimeFor({[ENTRY]:text}),result=await install(runtime);
    assert.deepEqual([result.status,result.reason],status);
    assert.equal('SLUGS' in runtime,status[0]==='installed');
  });
}
