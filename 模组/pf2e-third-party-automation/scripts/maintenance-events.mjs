/** Merge observational maintenance only; actual actions keep their own queues. */
export function createDirtyMaintenance({enabled,run,onError}){
 let pending=null,dirty=false,disposed=false,all=false;const keys=new Set();
 const schedule=()=>pending=Promise.resolve().then(async()=>{
  while(dirty&&!disposed){
   const scope=all?null:new Set(keys);dirty=false;all=false;keys.clear();
   if(enabled())try{await run(scope)}catch(error){onError(error)}
  }
 }).finally(()=>{pending=null;if(dirty&&!disposed&&enabled())return schedule()});
 const request=(key=null)=>{
  if(disposed||!enabled())return Promise.resolve();
  dirty=true;if(key===null){all=true;keys.clear()}else if(!all)keys.add(key);
  return pending??schedule();
 };
 return {request,dispose(){disposed=true;dirty=false;all=false;keys.clear()}};
}

const changesInventory=(changes,prefix='')=>Object.keys(changes??{}).some(key=>
 key===prefix+'items'||key.startsWith(prefix+'items.')||key===prefix+'-=items'||key===prefix+'type');
const changesTokenActor=changes=>'actorId' in changes||'actorLink' in changes||changes.delta===null||'-=delta' in changes||
 changesInventory(changes.delta)||changesInventory(changes,'delta.');

// A parent Actor, Token or Scene import can include owned Items without a separate createItem event.
export function createInventoryRepairs({on,game,enabled,actors,inScene,repair,onError}){
 const liveToken=token=>!!token&&inScene(token.parent)&&token.parent.tokens.get(token.id)===token;
 const current=actor=>actor?.isToken?liveToken(actor.token)&&actor.token.actor===actor:!!actor&&game.actors?.get?.(actor.id)===actor;
 const maintenance=createDirtyMaintenance({enabled,onError,run:scope=>Promise.all(
  [...(scope??actors())].map(actor=>repair(actor,scope?current:undefined))
 )});
 const actorChanged=actor=>{if(enabled()&&current(actor))return maintenance.request(actor)};
 const tokenChanged=token=>{
  if(!enabled()||!liveToken(token))return;
  const actor=token.actor;if(actor)return maintenance.request(actor);
 };
 on('createActor',actorChanged);
 on('updateActor',(actor,changes={})=>{if(changesInventory(changes))return actorChanged(actor)});
 on('createToken',tokenChanged);
 on('updateToken',(token,changes={})=>{if(changesTokenActor(changes))return tokenChanged(token)});
 on('createScene',scene=>{
  if(enabled()&&inScene(scene))return Promise.all(Array.from(scene.tokens.values(),tokenChanged));
 });
 on('updateScene',(scene,changes={})=>{
  if(enabled()&&inScene(scene)&&Array.isArray(changes.tokens))
   return Promise.all(changes.tokens.filter(changesTokenActor).map(data=>tokenChanged(scene.tokens.get(data._id))));
 });
 return maintenance;
}

/** Skip only explicitly unrelated fields; imports and unknown changes still run. */
export function isUnrelatedMaintenanceUpdate(changes,ignored){
 const paths=[];
 const visit=(value,path)=>{
  if(value&&typeof value==='object'&&!Array.isArray(value)&&Object.keys(value).length){for(const [key,child]of Object.entries(value))visit(child,path?`${path}.${key}`:key)}
  else if(path)paths.push(path);
 };
 visit(changes,'');
 return paths.length>0&&paths.every(path=>ignored.some(prefix=>path===prefix||path.startsWith(prefix+'.')));
}
export const COSMETIC_UPDATE_FIELDS=Object.freeze(['name','img','sort','_id','_stats.modifiedTime','_stats.lastModifiedBy']);
export const COSMETIC_USER_FIELDS=Object.freeze([...COSMETIC_UPDATE_FIELDS,'color','avatar']);
