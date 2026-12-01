const values=collection=>Array.from(collection?.values?.()??collection??[]);
/** Each membership is keyed by Actor UUID, including synthetic Token Actors. */
export function watchActorDocuments({game,remember,memberships}){
 let installed=false;
 const refresh=actor=>{
  remember(actor);
  if(actor?.isToken)return;
  for(const token of actor?.getDependentTokens?.({concreteOnly:true})??[]){
   const dependent=token.actor;if(dependent&&dependent!==actor)remember(dependent);
  }
 };
 const scene=(scene,visit=remember)=>{for(const token of values(scene?.tokens))visit(token.actor)};
 function scan(visit=remember){for(const actor of values(game.actors))visit(actor);for(const document of values(game.scenes))scene(document,visit)}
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
 * does no work. The caller's predicate must read current state without cloning it. */
export function createActorStateIndex({game,matches,observedRecovery=false}){
 const entries=new Map();let seeded=false;
 const remember=(actor,evaluate=matches)=>{if(!actor?.uuid)return;if(evaluate(actor))entries.set(actor.uuid,actor);else entries.delete(actor.uuid)};
 const documents=watchActorDocuments({game,remember,memberships:[entries]});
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
