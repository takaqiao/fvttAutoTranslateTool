const values=collection=>Array.from(collection?.values?.()??collection??[]);
/** Foundry 14 builds an unlinked Token's synthetic Actor the first time its `actor` or `delta`
 * is read, at a few milliseconds per Token. A scan over every scene therefore reads only Tokens
 * whose stored data could produce a match: `mayMatch(delta,base)` gets the raw ActorDelta source
 * ({} when there is none) and the base world Actor, and must accept every pair from which a
 * matching synthetic Actor could be built. Linked Tokens are skipped; their Actor is in game.actors. */
export function unlinkedTokenActors(game,mayMatch,scenes=values(game.scenes)){
 const actors=[];
 for(const scene of scenes)for(const token of values(scene?.tokens)){
  const base=token.actorLink?null:game.actors?.get?.(token.actorId);
  if(base&&mayMatch(token._source?.delta??{},base)){const actor=token.actor;if(actor)actors.push(actor)}
 }
 return actors;
}
/** A synthetic Actor merges its base Actor's data with the delta, so a check on raw Actor
 * data has to accept either source. */
export const deltaOrBase=check=>(delta,base)=>check(delta)||check(base._source??{});

/** Each membership is keyed by Actor UUID, including synthetic Token Actors. */
export function watchActorDocuments({game,remember,memberships,mayMatch=()=>true}){
 let installed=false;
 const refresh=actor=>{
  remember(actor);
  if(actor?.isToken)return;
  for(const token of actor?.getDependentTokens?.({concreteOnly:true})??[]){
   const dependent=token.actor;if(dependent&&dependent!==actor)remember(dependent);
  }
 };
 const scene=(scene,visit=remember)=>{for(const actor of unlinkedTokenActors(game,mayMatch,[scene]))visit(actor)};
 function scan(visit=remember){for(const actor of values(game.actors))visit(actor);for(const actor of unlinkedTokenActors(game,mayMatch))visit(actor)}
 function forget(uuid){
  let removed=false;
  for(const members of memberships)if(members.delete(uuid))removed=true;
  return removed;
 }
 function forgetDescendants(prefix){for(const members of memberships)for(const uuid of members.keys())if(uuid.startsWith(prefix))members.delete(uuid)}
 function removeToken(token){
  if(token?.uuid)forgetDescendants(`${token.uuid}.Actor.`);
  const actor=token?.actor;if(actor&&game.actors?.get?.(actor.id)!==actor)forget(actor.uuid);
 }
 function register(Hooks,recover){
  if(installed)return;installed=true;recover?.();
  for(const name of ['createActor','updateActor'])Hooks.on(name,refresh);
  Hooks.on('deleteActor',actor=>forget(actor.uuid));
  for(const name of ['createItem','updateItem','deleteItem'])Hooks.on(name,item=>refresh(item.actor??item.parent));
  Hooks.on('createToken',token=>refresh(token.actor));Hooks.on('deleteToken',removeToken);
  Hooks.on('updateToken',(token,changes={})=>{if(Object.hasOwn(changes,'actorId')||Object.hasOwn(changes,'actorLink')){removeToken(token);refresh(token.actor)}});
  Hooks.on('createScene',document=>scene(document));
  Hooks.on('deleteScene',document=>forgetDescendants(`Scene.${document.id}.Token.`));
 }
 return {refresh,scan,register};
}

/** Recover once, then track actors at document mutations. Pure token movement
 * does no work. The caller's predicate must read current state without cloning it;
 * `mayMatch` screens unlinked Tokens as in unlinkedTokenActors. */
export function createActorStateIndex({game,matches,mayMatch,observedRecovery=false}){
 const entries=new Map();let seeded=false;
 const remember=(actor,evaluate=matches)=>{if(!actor?.uuid)return;if(evaluate(actor))entries.set(actor.uuid,actor);else entries.delete(actor.uuid)};
 const documents=watchActorDocuments({game,remember,memberships:[entries],mayMatch});
 function seed(evaluate=matches){if(seeded)return false;seeded=true;documents.scan(actor=>remember(actor,evaluate));return true}
 const recoverIndex=observedRecovery?()=>{if(!seeded)throw Error('Observed actor index requires initialization');return false}:seed;
 const register=(Hooks,{recover=true}={})=>documents.register(Hooks,recover?recoverIndex:null);
 const index={refresh:documents.refresh,register,recover:recoverIndex,invalidate(){entries.clear();seeded=false},values(){recoverIndex();return [...entries.values()]}};
 if(observedRecovery){
  index.initialize=cohort=>{
   if(seeded)return false;
   try{entries.clear();for(const actor of cohort){const uuid=actor?.uuid;if(uuid)entries.set(uuid,actor)}seeded=true;return true}
   catch(error){entries.clear();seeded=false;throw error}
  };
  index.observe=(actor,related)=>{
   if(related!==false||!seeded)return false;
   const uuid=actor?.uuid;return entries.get(uuid)===actor&&entries.delete(uuid);
  };
 }
 return index;
}
