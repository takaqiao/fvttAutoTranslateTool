import test from 'node:test';
import assert from 'node:assert/strict';
import {installTokenTextureCapPatch} from '../scripts/patches/token-texture-cap.mjs';
import {FakeBitmap,ORIGIN,actor,capEnvironment,missingPixi,scene,token} from './token-texture-cap-harness.mjs';

const MiB=1024**2;
const native={skip:missingPixi};
const HULK='modules/bob/tokens/SkeletonHulk.webp';

async function installed(options){
  const env=await capEnvironment(options),reports=[];
  env.result=installTokenTextureCapPatch({runtime:env.runtime,report:entry=>reports.push(entry)});
  env.reports=reports;
  return env;
}
const dims=texture=>{
  const base=texture.baseTexture;
  return {width:texture.width,height:texture.height,baseWidth:base.width,baseHeight:base.height,
    realWidth:base.realWidth,realHeight:base.realHeight,resolution:base.resolution};
};

test('a 4096² token image keeps its logical size on 2048² pixels',native,async()=>{
  const env=await installed({sizes:{[HULK]:[4096,4096]},scenes:[scene(token(HULK))]});
  assert.deepEqual(env.reports,[{feature:'tokenTextureCap',status:'installed',stats:env.result.stats}]);
  const texture=await env.assets.load(HULK),base=texture.baseTexture;
  assert.deepEqual(dims(texture),{width:4096,height:4096,baseWidth:4096,baseHeight:4096,realWidth:2048,realHeight:2048,resolution:0.5});
  assert.equal(base.valid,true);
  const [{bitmap:full}]=env.decoded,[{from,options,bitmap}]=env.resized;
  assert.deepEqual(from,[4096,4096]);
  assert.deepEqual(options,{resizeWidth:2048,resizeHeight:2048,resizeQuality:'low'});
  assert.equal(base.resource.source,bitmap);
  assert.equal(full.closed,true);
  assert.equal(bitmap.closed,false);
  // What core's getTexture/loadTexture hand out for it, and what its memory estimate reads.
  assert.deepEqual([new env.PIXI.Texture(base).width,new env.PIXI.Texture(base).height],[4096,4096]);
  assert.equal(base.realWidth*base.realHeight*4,16*MiB);
  assert.deepEqual(env.result.stats,{downscaled:1,savedMB:48,skipped:0,errors:0});
});

test('non-square, ring subject, prototype and higher-resolution images keep their logical size',native,async()=>{
  const portrait='modules/bob/portraits/BlasphemousBlood.webp',subject='modules/bob/subjects/AngelChoral.webp';
  const dragon='modules/bob/tokens/DragonetFeyTaxidermy.webp',retina='worlds/w/hero@2x.webp';
  const env=await installed({
    sizes:{[portrait]:[2086,2700],[subject]:[4096,4096],[dragon]:[6144,6144],[retina]:[4096,4096]},
    scenes:[scene(token(portrait),token('modules/bob/tokens/Base.webp',{subject}))],
    actors:[actor(dragon),actor(retina)]
  });
  const tall=await env.assets.load(portrait);
  assert.deepEqual([tall.baseTexture.realWidth,tall.baseTexture.realHeight],[1582,2048]);
  assert.equal(tall.height,2700);
  // The short side rounds to whole pixels (1582.27 to 1582), so its logical width is 2085.64.
  assert(Math.abs(tall.width-2086)<0.5,String(tall.width));
  assert.equal((await env.assets.load(subject)).baseTexture.realWidth,2048);
  const third=await env.assets.load(dragon);
  assert.equal(third.baseTexture.realWidth,2048);
  assert(Math.abs(third.width-6144)<1e-6);
  // A file Pixi reads at resolution 2 is 2048 logical pixels before and after.
  const sharp=await env.assets.load(retina);
  assert.deepEqual(dims(sharp),{width:2048,height:2048,baseWidth:2048,baseHeight:2048,realWidth:2048,realHeight:2048,resolution:1});
  assert.equal(env.result.stats.downscaled,4);
});

test('images over twice the cap are halved before the last bilinear step',native,async()=>{
  const sizes={'t/6144.webp':[6144,6144],'t/8192.webp':[8192,8192],'t/wide.webp':[12288,8192],'t/tall.webp':[2086,2700]};
  const env=await installed({sizes,scenes:[scene(...Object.keys(sizes).map(src=>token(src)))]});
  const steps={},logical={};
  for(const src of Object.keys(sizes)){
    const first=env.resized.length,texture=await env.assets.load(src),made=env.resized.slice(first);
    steps[src]=made.map(({from,options})=>`${from.join('×')}→${options.resizeWidth}×${options.resizeHeight} ${options.resizeQuality}`);
    logical[src]=[texture.width,texture.height];
    // Only the last step is kept, as the texture's source.
    assert.deepEqual(made.map(({bitmap})=>bitmap.closed),made.map((_,index)=>index<made.length-1),src);
    assert.equal(texture.baseTexture.resource.source,made.at(-1).bitmap,src);
  }
  assert.deepEqual(steps,{
    't/6144.webp':['6144×6144→3072×3072 low','3072×3072→2048×2048 low'],
    't/8192.webp':['8192×8192→4096×4096 low','4096×4096→2048×2048 low'],
    't/wide.webp':['12288×8192→6144×4096 low','6144×4096→3072×2048 low','3072×2048→2048×1365 low'],
    't/tall.webp':['2086×2700→1582×2048 low']
  });
  assert(env.decoded.every(({bitmap})=>bitmap.closed));
  assert.deepEqual(logical['t/8192.webp'],[8192,8192]);
  // 8192 × 2048/12288 = 1365.33 rounds to 1365 pixels, 8190 logical.
  assert.equal(logical['t/wide.webp'][0],12288);
  assert(Math.abs(logical['t/wide.webp'][1]-8192)<3,String(logical['t/wide.webp'][1]));
});

test('a failure after a halving step closes the half-size copy and keeps the original',native,async t=>{
  t.mock.method(console,'warn',()=>{});
  const env=await installed({sizes:{'t/6144.webp':[6144,6144]},scenes:[scene(token('t/6144.webp'))]});
  env.resizeError=new Error('out of memory');
  env.resizesBeforeError=1;
  const texture=await env.assets.load('t/6144.webp');
  const [{bitmap:original}]=env.decoded,[{bitmap:half}]=env.resized;
  assert.deepEqual([half.closed,original.closed],[true,false]);
  assert.equal(texture.baseTexture.resource.source,original);
  assert.deepEqual(dims(texture),{width:6144,height:6144,baseWidth:6144,baseHeight:6144,realWidth:6144,realHeight:6144,resolution:1});
  assert.deepEqual(env.result.stats,{downscaled:0,savedMB:0,skipped:0,errors:1});
});

test('the same file as a tile or background, and token images within the cap, load as they are',native,async()=>{
  const small='modules/bob/subjects/SoulGlutton.webp';
  const env=await installed({sizes:{'worlds/w/tiles/hulk-tile.webp':[4096,4096],'worlds/w/bg/castle.webp':[8192,4096],[small]:[2048,2048]},
    scenes:[scene(token(small))]});
  for(const src of ['worlds/w/tiles/hulk-tile.webp','worlds/w/bg/castle.webp',small]){
    const texture=await env.assets.load(src);
    assert.equal(texture.baseTexture.resolution,1,src);
    assert.equal(texture.baseTexture.realWidth,texture.width,src);
  }
  assert.deepEqual(env.resized,[]);
  assert(env.decoded.every(({bitmap})=>!bitmap.closed));
  assert.deepEqual(env.result.stats,{downscaled:0,savedMB:0,skipped:0,errors:0});
});

test('paths match across origin, leading slash, query string and percent-encoding',native,async()=>{
  const chinese='worlds/sog/角色 立绘/甲.webp',encoded=encodeURI(chinese),percent='worlds/w/50%.webp';
  const sizes=Object.fromEntries([chinese,percent,'modules/m/a.webp','modules/m/b.webp','modules/m/c.webp'].map(src=>[src,[4096,4096]]));
  const env=await installed({sizes,scenes:[scene(
    token(chinese),token(percent),token(`${ORIGIN}/modules/m/a.webp`),token('/modules/m/b.webp'),token('modules/m/c.webp')
  )]});
  // Core retries a failed load under its cache-busting URL; the loader also takes absolute URLs without an alias.
  for(const src of [`${encoded}?cors-retry=1`,percent,'modules/m/a.webp',`${ORIGIN}/modules/m/b.webp`])
    assert.equal((await env.assets.load(src)).baseTexture.realWidth,2048,src);
  assert.equal((await env.assets.loader.load(`${ORIGIN}/modules/m/c.webp`)).baseTexture.realWidth,2048);
  assert.equal(env.result.stats.downscaled,5);
});

test('one read of the world serves a batch of loads; a later miss reads it again',native,async()=>{
  const sizes=Object.fromEntries(['a','b','c','d','e'].map(name=>[`tiles/${name}.webp`,[4096,4096]]));
  sizes['tokens/new.webp']=[4096,4096];
  const scenes=[scene(token('tokens/old.webp'))];
  let reads=0;
  const env=await installed({sizes});
  Object.defineProperty(env.game,'scenes',{get:()=>(reads++,scenes)});
  await Promise.all(['a','b','c'].map(name=>env.assets.load(`tiles/${name}.webp`)));
  assert.equal(reads,1);
  // Placed after the copy was read; its own load starts later and reads again.
  scenes[0].tokens.push(token('tokens/new.webp'));
  assert.equal((await env.assets.load('tokens/new.webp')).baseTexture.realWidth,2048);
  assert.equal(reads,2);
  await env.assets.load('tiles/d.webp');
  assert.equal(reads,3);
  // Loads within the cap never read the world.
  await env.assets.load('tokens/old.webp');
  assert.equal(reads,3);
});

test('a token image loaded before the world documents exist is left alone and read on the next load',native,async()=>{
  const env=await installed({sizes:{[HULK]:[4096,4096],'tokens/later.webp':[4096,4096]}});
  env.game.scenes=undefined;
  assert.equal((await env.assets.load(HULK)).baseTexture.realWidth,4096);
  env.game.scenes=[scene(token(HULK),token('tokens/later.webp'))];
  assert.equal((await env.assets.load('tokens/later.webp')).baseTexture.realWidth,2048);
  assert.equal(env.result.stats.downscaled,1);
});

test('images whose resource does not own an ImageBitmap are skipped untouched',native,async()=>{
  const env=await capEnvironment({sizes:{[HULK]:[4096,4096]},scenes:[scene(token(HULK),token('tokens/element.webp'))]});
  const {PIXI}=env,pixiLoad=env.parser.load;
  // An image element stands in here as any other resource; a parser ahead of this one may hand those out.
  class ElementResource extends PIXI.Resource {}
  env.parser.load=async function(url,asset,loader){
    if(!url.endsWith('element.webp'))return pixiLoad.call(this,url,asset,loader);
    return new PIXI.Texture(new PIXI.BaseTexture(new ElementResource(4096,4096)));
  };
  const {stats}=installTokenTextureCapPatch({runtime:env.runtime});
  assert.equal((await env.assets.load('tokens/element.webp')).baseTexture.realWidth,4096);
  // A bitmap the asset says the resource does not own is not closed by it either.
  env.assets.add({alias:HULK,src:HULK,data:{resourceOptions:{ownsImageBitmap:false}}});
  const shared=await env.assets.load(HULK);
  assert.equal(shared.baseTexture.resource.ownsImageBitmap,false);
  assert.equal(shared.baseTexture.realWidth,4096);
  assert.equal(env.decoded[0].bitmap.closed,false);
  assert.deepEqual(stats,{downscaled:0,savedMB:0,skipped:2,errors:0});
});

test('a resize that ignores the requested size stops after one step and keeps the original',native,async t=>{
  t.mock.method(console,'warn',()=>{});
  const env=await installed({sizes:{'t/8192.webp':[8192,8192]},scenes:[scene(token('t/8192.webp'))]});
  env.ignoreResize=true;
  const texture=await env.assets.load('t/8192.webp');
  assert.equal(env.resized.length,1);
  assert.equal(env.resized[0].bitmap.closed,true);
  assert.equal(texture.baseTexture.resource.source,env.decoded[0].bitmap);
  assert.equal(texture.baseTexture.realWidth,8192);
  assert.deepEqual(env.result.stats,{downscaled:0,savedMB:0,skipped:0,errors:1});
});

test('a failed resize or world read returns the texture as loaded and is counted',native,async t=>{
  const warn=t.mock.method(console,'warn',()=>{});
  const env=await installed({sizes:{[HULK]:[4096,4096],'tokens/two.webp':[4096,4096],'tiles/three.webp':[4096,4096]},
    scenes:[scene(token(HULK),token('tokens/two.webp'))]});
  env.resizeError=new Error('resize unsupported');
  for(const src of [HULK,'tokens/two.webp']){
    const texture=await env.assets.load(src);
    assert.deepEqual(dims(texture),{width:4096,height:4096,baseWidth:4096,baseHeight:4096,realWidth:4096,realHeight:4096,resolution:1});
  }
  assert(env.decoded.every(({bitmap})=>!bitmap.closed));
  env.resizeError=null;
  // A load the copy of the paths misses reads the world again.
  Object.defineProperty(env.game,'scenes',{get(){throw new Error('scenes unavailable');}});
  assert.equal((await env.assets.load('tiles/three.webp')).baseTexture.realWidth,4096);
  assert.deepEqual(env.result.stats,{downscaled:0,savedMB:0,skipped:0,errors:3});
  assert.equal(warn.mock.callCount(),1);
  assert.match(warn.mock.calls[0].arguments[0],/tokenTextureCap kept http:\/\/localhost\/modules\/bob\/tokens\/SkeletonHulk\.webp at full size/);
});

test('unloading releases the reduced bitmap, and a reload is reduced again',native,async()=>{
  const env=await installed({sizes:{[HULK]:[4096,4096]},scenes:[scene(token(HULK))]});
  const base=(await env.assets.load(HULK)).baseTexture,bitmap=base.resource.source;
  await env.assets.unload(HULK);
  assert.equal(base.destroyed,true);
  assert.equal(bitmap.closed,true);
  assert.equal(env.assets.cache.has(HULK),false);
  assert.deepEqual(Object.keys(env.assets.loader.promiseCache),[]);
  const again=await env.assets.load(HULK);
  assert.notEqual(again.baseTexture,base);
  assert.equal(again.baseTexture.realWidth,2048);
  assert.deepEqual(env.result.stats,{downscaled:2,savedMB:96,skipped:0,errors:0});
});

// Stand-ins only: install reads shapes, not behaviour.
function shapes({parser=null,...overrides}={}){
  class ImageBitmapResource {}
  class BaseTexture {setResolution(){}}
  const loadTextures=parser??{load(url,asset,loader){return {url,asset,loader};}};
  return {PIXI:{ImageBitmapResource,BaseTexture,loadTextures,Assets:{loader:{parsers:[loadTextures]}}},
    ImageBitmap:FakeBitmap,createImageBitmap(){},...overrides};
}

test('install needs the browser image APIs and Pixi\'s image parser, once',()=>{
  const status=runtime=>installTokenTextureCapPatch({runtime}).status;
  assert.equal(status({}),'unsupported-runtime');
  assert.equal(status(shapes({createImageBitmap:undefined})),'unsupported-runtime');
  assert.equal(status(shapes({ImageBitmap:undefined})),'unsupported-runtime');
  const other=shapes();other.PIXI.BaseTexture=class {};
  assert.equal(status(other),'unsupported-runtime');
  // Rewrapped with another signature, or not the parser the loader runs.
  const spread={load:(...args)=>args};
  const rewrapped=shapes({parser:spread});
  assert.equal(status(rewrapped),'unsupported-source');
  assert.equal(spread.load.length,0);
  const detached=shapes();detached.PIXI.Assets.loader.parsers=[];
  const original=detached.PIXI.loadTextures.load;
  const result=installTokenTextureCapPatch({runtime:detached});
  assert.equal(result.status,'unsupported-source');
  assert.match(result.detail,/load\(url, asset, loader\)/);
  assert.equal(detached.PIXI.loadTextures.load,original);
  const runtime=shapes();
  assert.equal(status(runtime),'installed');
  const wrapper=runtime.PIXI.loadTextures.load;
  assert.notEqual(wrapper,original);
  assert.equal(wrapper.length,3);
  assert.equal(status(runtime),'already-installed');
  assert.equal(runtime.PIXI.loadTextures.load,wrapper);
});
