// Foundry's own Pixi 7 with a fresh asset manager per environment, running the real image parser. Network
// and decoding are stubbed: a file decodes to a stand-in ImageBitmap of the size listed for its path, and a
// resize returns one of the requested size. Like a real ImageBitmap, a closed one reports 0×0.
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const app=process.env.FVTT_NATIVE_APP??'C:/Program Files/Foundry Virtual Tabletop/resources/app';
const file=path.join(app,'node_modules/pixi.js/dist/pixi.mjs');
export const missingPixi=!fs.existsSync(file)&&'Set FVTT_NATIVE_APP to the installed Foundry resources/app';
export const ORIGIN='http://localhost';

export class FakeBitmap {
  constructor(width,height){this.width=width;this.height=height;this.closed=false;}
  close(){this.closed=true;this.width=0;this.height=0;}
}

const decodePath=value=>{try{return decodeURI(value);}catch{return value;}};
let current=null,PIXI=null;
async function pixi(){
  if(PIXI)return PIXI;
  // Pixi reads these globals when it picks a resource and when it disposes one.
  globalThis.ImageBitmap=FakeBitmap;
  globalThis.createImageBitmap=(...args)=>current.createImageBitmap(...args);
  PIXI=await import(pathToFileURL(file));
  PIXI.settings.ADAPTER={...PIXI.settings.ADAPTER,getBaseUrl:()=>`${ORIGIN}/`,
    fetch:async url=>({ok:true,status:200,blob:async()=>({url:String(url)})})};
  return PIXI;
}

export const scene=(...tokens)=>({tokens});
export const token=(src,{subject=null,source}={})=>({texture:{src},ring:{subject:{texture:subject}},
  _source:{texture:{src:source??src},ring:{subject:{texture:subject}}}});
export const actor=(src,options)=>({prototypeToken:token(src,options)});

/**
 * `sizes` maps a site path to [width, height]; anything else decodes at 512×512. With `resizeError` set,
 * resizes throw it once `resizesBeforeError` more have succeeded. With `ignoreResize`, resizes return the source size.
 */
export async function capEnvironment({sizes={},scenes=[],actors=[]}={}){
  const PIXI=await pixi();
  const decoded=[],resized=[];
  const env={PIXI,decoded,resized,resizeError:null,resizesBeforeError:0,ignoreResize:false,
    async createImageBitmap(source,options){
      if(source instanceof FakeBitmap){
        if(source.closed)throw new Error('InvalidStateError: the source image bitmap is closed');
        if(env.resizeError&&env.resizesBeforeError--<=0)throw env.resizeError;
        const bitmap=env.ignoreResize?new FakeBitmap(source.width,source.height):new FakeBitmap(options.resizeWidth,options.resizeHeight);
        resized.push({from:[source.width,source.height],options,bitmap});
        return bitmap;
      }
      const at=decodePath(new URL(source.url).pathname.slice(1));
      const bitmap=new FakeBitmap(...(sizes[at]??[512,512]));
      decoded.push({path:at,bitmap});
      return bitmap;
    }};
  current=env;
  // The asset and texture caches are Pixi-wide; each environment starts with them empty.
  PIXI.Cache.reset();
  PIXI.utils.clearTextureCache();
  // The image parser as Pixi defines it, decoding on the page instead of in a worker.
  const parser={...PIXI.loadTextures,config:{...PIXI.loadTextures.config,preferWorkers:false}};
  const assets=new PIXI.AssetsClass();
  assets.loader.parsers.push(parser);
  await assets.init({basePath:ORIGIN,skipDetections:true});
  env.game={scenes,actors};
  env.parser=parser;
  env.assets=assets;
  env.runtime={PIXI:{...PIXI,loadTextures:parser,Assets:assets},ImageBitmap:FakeBitmap,game:env.game,
    createImageBitmap:(...args)=>env.createImageBitmap(...args)};
  return env;
}
