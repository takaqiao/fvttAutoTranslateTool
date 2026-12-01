import {sourceShapeTokens} from '../source-shape.mjs';

// pf2e-stealthy 1.6.1: resolveHide in src/hide.js reads SLUGS.legendarySneak, but hide.js does not import
// SLUGS from const.js (sneak.js does). In the bundle that read is an undeclared global, so on the client of
// the user who rolled Hide, Stealthy's createChatMessage handler throws `ReferenceError: SLUGS is not
// defined` and the card gets neither its observer list nor its apply button. 1.5.0 has no such read.
//
// This defines the global with the values of Stealthy's SLUGS, read-only and not enumerable, when one of
// Stealthy's esmodules reads `SLUGS.` and has no other mention of the name. A release that imports it either
// renames it in the bundle or leaves a declaration, and then nothing is defined.

const MODULE='pf2e-stealthy';
// SLUGS in Stealthy 1.6.1 src/const.js; `stealthy` is `${MODULE_ID}-stealth` there.
const SLUGS=Object.freeze({avoidNotice:'avoid-notice',blinded:'blinded',circumstanceBonus:'circumstance-bonus',deafened:'deafened',foilSenses:'foil-senses',incredibleScout:'incredible-scout',legendarySneak:'legendary-sneak',perception:'perception',scout:'scout',scoutDedication:'scout-dedication',sneakAdept:'sneak-adept',stealth:'stealth',stealthy:'pf2e-stealthy-stealth'});

// How `source` mentions the name SLUGS: 'unbound' when every mention reads a member of it, 'bound' when it
// is mentioned any other way (declared, imported, assigned, passed on), null when it is not mentioned.
// Member names (`x.SLUGS`), object keys (`{SLUGS: …}`), strings and comments are not mentions.
export function slugsReferences(source){
  const tokens=sourceShapeTokens(source),punct=(token,...texts)=>token?.kind==='punct'&&texts.includes(token.text);
  let reads=0;
  for(const [index,token] of tokens.entries()){
    if(token.kind!=='word'||token.text!=='SLUGS'||token.property)continue;
    const previous=tokens[index-1],next=tokens[index+1];
    if(punct(previous,'{',',')&&punct(next,':'))continue;
    if(!punct(next,'.','?.'))return 'bound';
    reads++;
  }
  return reads?'unbound':null;
}

export async function installStealthyHideSlugsPatch({runtime=globalThis,report=()=>{}}={}){
  const finish=(status,extra)=>{const result={feature:'stealthyHideSlugs',status,...extra};report(result);return result;};
  const module=runtime.game?.modules?.get(MODULE);
  if(!module?.active)return finish('skipped',{reason:'module-inactive'});
  let shapes;
  try{
    shapes=await Promise.all([...module.esmodules??[]].map(async path=>{
      const response=await runtime.fetch(runtime.foundry?.utils?.getRoute?.(path)??path);
      if(!response.ok)throw new Error(`${path}: HTTP ${response.status}`);
      return slugsReferences(await response.text());
    }));
  }catch(error){
    if(error.message==='source-shape-unsupported')return finish('unsupported-source');
    return finish('skipped',{reason:'source-unavailable',detail:String(error)});
  }
  if(!shapes.includes('unbound'))return finish('skipped',{reason:'upstream-fixed'});
  // Someone else's SLUGS is what Stealthy reads already; it is left as it is.
  if('SLUGS' in runtime)return finish('skipped',{reason:'global-defined',detail:`SLUGS.legendarySneak is ${JSON.stringify(runtime.SLUGS?.legendarySneak)}`});
  // `reads` counts every read of the global. Stealthy reads it for each item it looks at on the hiding
  // actor, once per observer, so the count only shows that Hide checks get past this point.
  const stats={reads:0};
  Object.defineProperty(runtime,'SLUGS',{get(){stats.reads++;return SLUGS;},enumerable:false,configurable:true});
  return finish('installed',{stats});
}
