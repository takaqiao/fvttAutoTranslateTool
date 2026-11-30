// The lag recorder is a GM-only world macro that keeps recording until it is stopped, but a page reload ends
// it with the page. While it records it keeps a marker in localStorage, `lag-recorder:resume:<world id>` =
// {at, macroId, count, ...}, and removes the marker when it is stopped. At ready this runs the macro the
// marker names with `scope.lagRecorderResume` set, and the macro picks the recording up on the new page.
//
// Nothing is run without a marker. With one, the macro runs only for a Gamemaster, only if the marker was
// written within the last 12 hours, and only if that macro exists, is a script macro the user may execute
// (core 14.371 approval included) and is the recorder: its command contains the marker key. The macro
// itself limits how many times in a row it resumes.

const KEY_PREFIX='lag-recorder:resume:';
const MAX_AGE_MS=12*60*60*1000;
const installed=new WeakSet();

// {marker} for a usable marker of `worldId`, otherwise {reason}.
export function resumeMarker(storage,worldId,now=Date.now()){
  let text;
  try{text=storage.getItem(KEY_PREFIX+worldId);}catch{return {reason:'storage-unavailable'};}
  if(text==null)return {reason:'no-marker'};
  let marker;
  try{marker=JSON.parse(text);}catch{return {reason:'invalid-marker'};}
  if(typeof marker?.macroId!=='string'||!Number.isFinite(marker.at))return {reason:'invalid-marker'};
  const age=now-marker.at;
  if(age<0||age>MAX_AGE_MS)return {reason:'stale-marker'};
  return {marker};
}

// {macro} when the marker's macro is the recorder and the user may run it, otherwise {reason}.
export function recorderMacro(game,marker){
  const macro=game.macros?.get?.(marker.macroId);
  if(!macro)return {reason:'macro-missing'};
  if(macro.type!=='script'||typeof macro.command!=='string'||!macro.command.includes(KEY_PREFIX))return {reason:'not-recorder'};
  if(macro.canExecute!==true)return {reason:'cannot-execute'};
  return {macro};
}

export function installLagRecorderResumePatch({moduleId='av-v14-hotfix',runtime=globalThis,report=()=>{}}={}){
  const stats={resumed:0,errors:0};
  let reason;
  const finish=status=>{const result={feature:'lagRecorderResume',status,stats,...(reason?{reason}:{})};report(result);return result;};
  const {Hooks}=runtime;
  if(typeof Hooks?.once!=='function')return finish('unsupported-runtime');
  if(installed.has(Hooks))return finish('already-installed');
  installed.add(Hooks);
  const resume=()=>{
    const game=runtime.game;
    // Players and pages without a marker are not reported: nothing was asked for.
    if(!game?.user?.isGM||!runtime.localStorage)return;
    const found=resumeMarker(runtime.localStorage,game.world?.id);
    if(found.reason==='no-marker')return;
    const target=found.marker&&recorderMacro(game,found.marker);
    if(!target?.macro){reason=found.reason??target.reason;finish('installed');return;}
    // The macro answers 'recording', or why it did not record ('resume-limit' after ten resumes in a row).
    // Core answers nothing when the script throws at once; that is not a resume either.
    reason='resuming';
    const answered=outcome=>{
      if(outcome==='recording'){stats.resumed++;reason='resumed';}
      else reason=`recorder-${typeof outcome==='string'?outcome.slice(0,40):'no-answer'}`;
      finish('installed');
    };
    const failed=error=>{
      stats.errors++;reason='recorder-failed';finish('installed');
      console.warn(`${moduleId} | lagRecorderResume: the recorder macro failed`,error);
    };
    try{Promise.resolve(target.macro.execute({lagRecorderResume:true})).then(answered,failed);}
    catch(error){failed(error);}
    finish('installed');
  };
  // Among the ready hooks, so the recording covers the rest of startup. The recorder replaces the Hooks
  // methods only after this module's ready chain reports ready: that chain checks them against core's source.
  if(runtime.game?.ready)resume();
  else Hooks.once('ready',resume);
  return finish('installed');
}
