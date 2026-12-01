import {validateSalubriousPrivacy} from './salubrious-privacy.mjs';
import {MODULE_ID} from './rules.mjs';
import {assertSource} from './salubrious-kiss-context.mjs';
import {patreonChangesTreatmentMode} from './patreon-treatment-compat.mjs';
import {AlreadyHandledError} from './errors.mjs';
const marker=nonce=>`${MODULE_ID}:salubrious-check:${nonce}`;
const options=c=>new Set(c.options??[]);

// Only the pre-dice boundary can return a manual handoff. Later failures can
// already have a native roll and must retain the ordinary uncertain state.
export class TreatmentAudienceHandoff extends Error {}
export function createSalubriousCheckScope({game}){
 const scopes=new Map();
 function valid(scope,c,{beforeDice=false}={}){
  const {actor,item,token,claim}=scope;
  assertSource({game,actor,item,token,user:game.user,privacy:claim.privacy});
  if(game.user.id!==claim.userId||actor.uuid!==claim.actorUuid||item.uuid!==claim.itemUuid||token.uuid!==claim.tokenUuid)throw Error('Invalid native treatment owner scope');
  if(c&&(c.actor!==actor||c.item!==item||c.token!==token||c.type!=='skill-check'||c.action!=='treat-wounds'||!c.domains?.includes('occultism')||c.dc?.value!==claim.dc||c.createMessage!==false||!options(c).has('action:treat-wounds')||!options(c).has(marker(claim.nonce))))throw Error('Native treatment scope identity mismatch');
  try{return validateSalubriousPrivacy({game,user:game.user,token,item,privacy:claim.privacy,context:c})}
  catch(error){if(beforeDice)throw new TreatmentAudienceHandoff('本次检定需要更严格的受众。');throw error}
 }
 async function run({actor,item,token,claim},operation){
  if(!claim?.nonce)throw Error('Invalid treatment scope');const key=marker(claim.nonce);
  if(scopes.has(key))throw new AlreadyHandledError('Treatment scope already running');
  const scope={actor,item,token,claim:{...claim},entered:false};valid(scope);scopes.set(key,scope);
  try{const result=await operation();if(!scope.entered)throw Error('Native treatment check boundary was not observed');if(valid(scope,scope.context)!==scope.context.messageMode)throw Error('原生治疗检定的可见范围已改变。');return result;}
  finally{scopes.delete(key)}
 }
 function matching(context){const matches=[...options(context)].filter(o=>scopes.has(o));if(matches.length>1)throw Error('Conflicting treatment scope');return matches.length?scopes.get(matches[0]):null;}
 async function interceptCheck(wrapped,check,context={},event,callback){
  const scope=matching(context);if(!scope)return wrapped(check,context,event,callback);
  if(scope.entered)throw Error('A treatment scope may enter native dice only once');
  const mode=valid(scope,context,{beforeDice:true});
  if(check?.slug!=='occultism')throw Error('Native treatment check identity changed');
  scope.entered=true;scope.context=context;
  if(context.messageMode!==mode||patreonChangesTreatmentMode({game,user:game.user,token:scope.token,domains:context.domains,mode}))throw new TreatmentAudienceHandoff('原生检定会改变本次仙露治疗的可见范围。');
  return wrapped(check,context,event,callback);
 }
 return {run,interceptCheck};
}
