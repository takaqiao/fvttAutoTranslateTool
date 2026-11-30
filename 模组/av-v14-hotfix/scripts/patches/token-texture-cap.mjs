// Token art is often published at 4096² and up but drawn a few hundred pixels wide. Core loads the token
// images of a level together and keeps each decoded at full size, in memory and on the GPU; one Bastion of
// Blasphemies level with 25 such images holds 1.9 GB of them.
//
// This scales a token image whose long side is over the cap down to the cap inside Pixi's texture parser,
// before the load resolves and so before anything can upload or draw it. The base texture's resolution drops
// by the same factor, so its logical width and height, which token meshes, grid fitting and the dynamic ring
// size from, stay those of the file. Only a decoded ImageBitmap the resource owns is replaced; compressed
// textures, video and SVG come through other parsers, and image elements are left as loaded.
const MiB=1024**2;
const installed=new WeakSet();

// A document path or loader URL as a site-relative path without query or fragment, decoded when it is valid
// URI text. The loader's alias is the path as requested; its URL is that path resolved against the site.
function sitePath(value){
  if(typeof value!=='string'||!value)return null;
  const path=value.replace(/^[a-z][\w+.-]*:\/\/[^/]*/i,'').replace(/[?#].*$/s,'').replace(/^\/+/,'');
  try{return decodeURI(path);}catch{return path;}
}

/** Downscale token images over `maxSide` pixels on their long side as they load. */
export function installTokenTextureCapPatch({runtime=globalThis,report=()=>{},maxSide=2048}={}){
  // Counters since startup; savedMB is decoded RGBA no longer kept, summed over every downscale.
  const stats={downscaled:0,savedMB:0,skipped:0,errors:0};
  const finish=(status,extra)=>{const result={feature:'tokenTextureCap',status,stats,...extra};report(result);return result;};
  const PIXI=runtime.PIXI,parser=PIXI?.loadTextures;
  if(typeof PIXI?.ImageBitmapResource!=='function'||typeof PIXI.BaseTexture?.prototype?.setResolution!=='function'
    ||typeof runtime.createImageBitmap!=='function'||typeof runtime.ImageBitmap!=='function')return finish('unsupported-runtime');
  // The parser object the asset loader calls, with its own load(url, asset, loader).
  if(typeof parser?.load!=='function'||parser.load.length!==3||!PIXI.Assets?.loader?.parsers?.includes?.(parser))
    return finish('unsupported-source',{detail:'PIXI.loadTextures is not the asset loader\'s image parser with load(url, asset, loader).'});
  if(installed.has(parser))return finish('already-installed');

  // Token image paths of every scene token and prototype token, prepared and source values both: PF2e derives
  // token art from rule elements. Read when a large texture finishes loading, and read again when that load
  // misses and the copy predates it, so anything placed or changed before a load started is included.
  let paths=null,pathsAt=0,started=0,bytes=0;
  function readPaths(){
    const {scenes,actors}=runtime.game??{};
    if(!scenes||!actors)return null;
    const raw=new Set();
    const add=token=>{
      for(const value of [token?.texture?.src,token?._source?.texture?.src,token?.ring?.subject?.texture,token?._source?.ring?.subject?.texture])
        if(value)raw.add(value);
    };
    for(const scene of scenes)for(const token of scene.tokens)add(token);
    for(const actor of actors)add(actor.prototypeToken);
    return new Set(Array.from(raw,sitePath));
  }
  function isTokenImage(keys,ticket){
    if(paths&&keys.some(key=>paths.has(key)))return true;
    if(paths&&pathsAt>=ticket)return false;
    const read=readPaths();
    if(!read)return false;
    paths=read;pathsAt=started;
    return keys.some(key=>paths.has(key));
  }

  const resize=(source,width,height)=>runtime.createImageBitmap(source,
    {resizeWidth:Math.max(1,Math.round(width)),resizeHeight:Math.max(1,Math.round(height)),resizeQuality:'low'});

  // Chrome's 'high' and 'medium' resizes block the main thread for tens of milliseconds per image, and far
  // longer when a level loads dozens at once; 'low' is bilinear and costs little. Bilinear skips pixels past
  // 2:1, so the image is halved while it is over twice the cap: an exact 2:1 bilinear step averages each 2×2
  // block, as mip levels are made. The last step goes from there to the cap.
  async function shrink(bitmap,width,height){
    let step=bitmap;
    try{
      while(Math.max(step.width,step.height)>2*maxSide){
        const long=Math.max(step.width,step.height);
        const half=await resize(step,step.width/2,step.height/2);
        if(step!==bitmap)step.close();
        step=half;
        // A resize that ignores the requested size would otherwise loop here forever.
        if(Math.max(step.width,step.height)>=long)throw new Error(`resize returned ${step.width}×${step.height} for a ${long}-pixel side`);
      }
      const scale=maxSide/Math.max(width,height);
      return await resize(step,width*scale,height*scale);
    }finally{
      if(step!==bitmap)step.close();
    }
  }

  async function downscale(base,resource,bitmap){
    const {width,height}=bitmap,long=Math.max(width,height);
    const small=await shrink(bitmap,width,height);
    // The resource is replaced in place: setResource refuses a second resource, and a new base texture would
    // not be the one the loader caches. Resolution first, so the resize the update reports keeps the logical size.
    base.setResolution(base.resolution*Math.max(small.width,small.height)/long);
    resource.source=small;
    resource.update();
    bitmap.close();
    stats.downscaled++;
    bytes+=(width*height-small.width*small.height)*4;
    stats.savedMB=Math.round(bytes/MiB);
  }

  const load=parser.load;
  parser.load=async function(url,asset,loader){
    const ticket=++started;
    const texture=await load.call(this,url,asset,loader);
    try{
      const base=texture.baseTexture;
      if(Math.max(base.realWidth,base.realHeight)<=maxSide)return texture;
      if(!isTokenImage([asset?.alias??[],url].flat().map(sitePath).filter(Boolean),ticket))return texture;
      const resource=base.resource,bitmap=resource?.source;
      if(!(resource instanceof PIXI.ImageBitmapResource)||resource.ownsImageBitmap!==true||!(bitmap instanceof runtime.ImageBitmap)){
        stats.skipped++;
        return texture;
      }
      await downscale(base,resource,bitmap);
    }catch(error){
      // The texture is returned as the parser made it.
      if(++stats.errors===1)console.warn(`av-v14-hotfix | tokenTextureCap kept ${url} at full size; further failures are only counted`,error);
    }
    return texture;
  };
  installed.add(parser);
  return finish('installed');
}
