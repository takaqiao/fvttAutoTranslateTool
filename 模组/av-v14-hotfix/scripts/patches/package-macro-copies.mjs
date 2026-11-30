// Core 14.371 lets a script macro run for anyone but its author only once it is approved. A macro inside
// a system or module compendium counts as approved by its package (Macro#isApproved). Several modules run
// such a macro through a copy, `new Macro(packMacro.toObject())` with OWNER ownership: PF2e Automations
// Patreon V3 (Lingering Composition, Fortissimo Composition, Extend Boost), Automation Core, and the
// compendium macros of Item Piles and Sequencer. The copy belongs to no compendium and keeps the pack's
// author, usually null, so core refuses it for every user, Gamemasters included, and there is no saved
// document a Gamemaster could approve.
//
// When a script macro is about to be refused for approval, the system and module compendiums are checked
// for a macro with the same id. If that original is a script macro core already approves, and both the
// copy's stored and its executable command are exactly the original's, the copy runs. Its approval holds
// only while the command stays that text. Anything else is left to core: world macros, macros from world
// compendiums, edited copies, originals marked as requiring approval, and copies the user has no
// permission for. Like before 14.371, the user's access to the original's compendium is not checked.
//
// Callers have usually just loaded the original (getDocuments / getDocument), so it is in the pack cache
// and the decision is synchronous, as core's own. Only an original that is not cached is fetched first.

const TARGET='foundry.documents.Macro.prototype.execute';
const installed=new WeakSet();

// System and module Macro compendiums indexing `macro`'s id, if `macro` is an unsaved copy.
export function candidatePacks(macro,game){
  const source=macro?._source;
  if(source?.type!=='script'||!source._id||macro.pack||game?.macros?.get(source._id)===macro)return [];
  const packs=[];
  for(const pack of game?.packs??[])
    if(pack?.documentName==='Macro'&&pack.metadata&&pack.metadata.packageType!=='world'&&pack.index?.has(source._id))packs.push(pack);
  return packs;
}

export function isUneditedCopy(macro,original){
  const data=original?._source,command=data?.command;
  return data?.type==='script'&&original.isApproved===true&&typeof command==='string'
    &&macro._source.command===command&&macro.command===command;
}

// The original among `packs` that `macro` is an unedited copy of, read from the pack caches only.
// `pending` lists the packs whose document is not cached.
export function cachedOriginal(macro,packs){
  const pending=[];
  for(const pack of packs){
    const original=pack.get?.(macro._source._id);
    if(!original){pending.push(pack);continue;}
    if(isUneditedCopy(macro,original))return {original,pending:[]};
  }
  return {original:null,pending};
}

// The same, fetching the documents of `packs`. A pack that fails to load is skipped.
export async function fetchOriginal(macro,packs,warn=()=>{}){
  for(const pack of packs){
    try{
      const original=await pack.getDocument(macro._source._id);
      if(isUneditedCopy(macro,original))return original;
    }catch(error){warn(pack,error);}
  }
  return null;
}

export function installPackageMacroCopiesPatch({moduleId='av-v14-hotfix',runtime=globalThis,report=()=>{}}={}){
  const finish=(status,extra)=>{const result={feature:'packageMacroCopies',status,...extra};report(result);return result;};
  const Macro=runtime.foundry?.documents?.Macro;
  if(typeof Macro!=='function'||typeof runtime.libWrapper?.register!=='function')return finish('unsupported-runtime');
  if(installed.has(Macro))return finish('already-installed');
  // Cores without macro approval run these copies themselves.
  if(typeof Object.getOwnPropertyDescriptor(Macro.prototype,'isApproved')?.get!=='function')return finish('inactive',{reason:'no-macro-approval'});
  if(typeof Macro.prototype.execute!=='function'||typeof Object.getOwnPropertyDescriptor(Macro.prototype,'canExecute')?.get!=='function')return finish('unsupported-source');
  // `allowed`: copies approved as their package original. `refused`: copies of a package macro id left to
  // core's refusal, because they were edited, the original is not approved, or it could not be loaded.
  const stats={allowed:0,refused:0};
  const logged=new Set();
  const approve=(macro,original)=>{
    const command=original._source.command;
    // Only this copy, and only while it runs the original's text; ownership is still checked by core.
    Object.defineProperty(macro,'isApproved',{configurable:true,get(){return macro._source.command===command&&macro.command===command;}});
    stats.allowed++;
    const label=`${original.pack} ${original.name}`;
    if(!logged.has(label)){logged.add(label);console.info(`${moduleId} | packageMacroCopies: running a copy of ${label}`);}
  };
  const warn=(pack,error)=>console.warn(`${moduleId} | packageMacroCopies could not load a macro from ${pack.collection}`,error);
  runtime.libWrapper.register(moduleId,TARGET,function(wrapped,...args){
    if(this?._source?.type!=='script'||this.canExecute||this.isApproved||!this.testUserPermission(runtime.game.user,'LIMITED'))return wrapped(...args);
    const packs=candidatePacks(this,runtime.game);
    if(!packs.length)return wrapped(...args);
    const {original,pending}=cachedOriginal(this,packs);
    if(original){approve(this,original);return wrapped(...args);}
    if(!pending.length){stats.refused++;return wrapped(...args);}
    return fetchOriginal(this,pending,warn).then(found=>{
      if(found)approve(this,found);
      else stats.refused++;
      return wrapped(...args);
    });
  },'MIXED');
  installed.add(Macro);
  return finish('installed',{stats});
}
