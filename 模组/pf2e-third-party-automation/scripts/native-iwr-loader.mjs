import {verifyNativeIWRBridge} from './native-iwr-verification.mjs';
import {MODULE_ID} from './rules.mjs';
import {nativeIWRFeatures} from './native-iwr-status.mjs';
import {deflectionFeat} from './transcendent-deflection-rules.mjs';

const unavailable=reason=>Object.freeze({ready:false,reason});
const idle=unavailable('not-requested');
const values=c=>Array.from(c?.values?.()??c??[]);
const currentBridge=()=>globalThis.CONFIG?.Actor?.documentClass?.thirdPartyNativeIWRBridge;
// The page loaded this file moments ago and Foundry serves it with an ETag, so the HTTP cache
// holds the bytes that are running. Take them as they are instead of revalidating 6 MB again.
async function fetchSource(){
 const response=await fetch('systems/pf2e/pf2e.mjs',{cache:'force-cache',signal:AbortSignal.timeout(10000)});
 if(!response.ok)throw Error(`PF2e source HTTP ${response.status}`);
 return new Uint8Array(await response.arrayBuffer());
}

/** One in-flight proof per loaded native bridge. Owning an ability can change
 * after ready, including when a previously unseen synthetic token is created;
 * such an ability is only recorded, and its first damage loads the proof. */
export function createNativeIWRLoader({game,Hooks,loadSource=fetchSource,getNativeBridge=currentBridge,getRollContext=()=>null,onResult=()=>{}}={}){
 let attempt=null,registered=false;const hooks=[],known=new Set(),reported=new Set(),manual=new Set();
 const readBridge=()=>{try{return getNativeBridge()}catch{return null}};
 const matches=state=>state&&state.system===game.system&&state.version===game.system?.version&&state.bridge===readBridge();
 const getProof=()=>matches(attempt)?attempt.proof:idle;
 const retryDue=state=>state?.proof.reason==='system-source-unavailable'&&Date.now()>=state.retryAt;
 function ensure(){
  if(matches(attempt)&&!retryDue(attempt))return attempt.task;
  const state={system:game.system,version:game.system?.version,bridge:readBridge(),proof:unavailable('verifying-native-iwr'),pending:true};
  attempt=state;
  state.task=Promise.resolve().then(async()=>{
   if(!state.bridge)return unavailable('missing-native-iwr-bridge');
   if(!Object.isFrozen(state.bridge)||typeof Object.getOwnPropertyDescriptor(state.bridge,'applyDamage')?.value!=='function')return unavailable('native-bridge-invalid');
   let source;try{source=await loadSource()}catch{return unavailable('system-source-unavailable')}
   if(!matches(state))return unavailable('native-bridge-changed');
   return verifyNativeIWRBridge({game,source,...getNativeBridge===currentBridge?{}:{getNativeBridge}});
  }).then(proof=>{
   state.pending=false;state.proof=proof;state.retryAt=Date.now()+10000;
   if(attempt===state&&matches(state)){
    if(!proof.ready)for(const feature of nativeIWRFeatures(game))reported.add(feature);
    onResult(proof);
   }
   return proof;
  });
  return state.task;
 }
 function observe(actors){
  if(matches(attempt)&&attempt.proof.ready)return [];
  const features=nativeIWRFeatures(game,actors);
  for(const key of features)known.add(key);
  if(features.length&&matches(attempt)&&!attempt.pending&&!retryDue(attempt)&&features.some(key=>!reported.has(key))){
   for(const key of features)reported.add(key);
   onResult(attempt.proof);
  }
  return features;
 }
 function start(){
  if(!registered){
   registered=true;
   const on=(name,fn)=>{if(Hooks?.on)hooks.push([name,Hooks.on(name,fn)])};
   const touches=(change,path)=>Object.hasOwn(change,path)||Object.keys(change).some(key=>key.startsWith(path+'.'))||path.split('.').reduce((value,key)=>value?.[key],change)!==undefined;
   on('createItem',item=>{if(item.actor)observe([item.actor])});
   on('updateItem',(item,changes={})=>{
    if(['type','_stats.compendiumSource','flags.core.sourceId','system.rules'].some(path=>touches(changes,path))&&item.actor)observe([item.actor]);
   });
   on('createActor',actor=>{observe([actor])});
   on('updateActor',(actor,changes={})=>{if(touches(changes,'items')||touches(changes,'type'))observe([actor])});
   on('createToken',token=>{if(token.actor)observe([token.actor])});
   on('updateToken',(token,changes={})=>{
    if((changes.delta===null||['actorId','actorLink','delta.items','delta.type'].some(path=>touches(changes,path)))&&token.actor)observe([token.actor]);
   });
   // World Actors are already covered; a newly viewed scene adds only its Tokens.
   on('canvasReady',board=>{observe(values(board?.scene?.tokens).map(token=>token.actor))});
  }
  if(matches(attempt)&&attempt.proof.ready)return attempt.task;
  if(observe().length)return ensure();
 }
 function damageFeatures(actor,params){
  const token=params.token?.document??params.token,live=token?.actor??actor,flags=live?.flags?.[MODULE_ID];
  const found=new Set(nativeIWRFeatures(game,[live,params.item?.actor]));
  const applications=flags?.transcendentDeflection?.applications,claims=token?.combatant?.flags?.[MODULE_ID]?.spiritualScarClaims;
  if(applications?.length||claims?.length||flags?.spiritualScarApplications){
   const source=getRollContext(params.damage);
   if(source&&token?.uuid){
    const key=`${source.messageId}:${source.rollIndex}:${token.uuid}`;
    if(applications?.some(a=>a.sourceKey===key))found.add('transcendent-deflection');
    if(flags?.spiritualScarApplications?.[key.replaceAll('.',':')]||claims?.some(c=>c.sourceKey===key&&c.status!=='refunded'))found.add('spiritual-scar');
   }
  }
  if(params.damage?.instances?.some?.(i=>i.type==='electricity')&&(known.has('eldamon-electricity')||params.damage.options?.[MODULE_ID]?.electricitySource?.nonce||Object.keys(flags?.electricity?.pendingShocks??{}).length))found.add('eldamon-electricity');
  if(known.has('transcendent-deflection')&&!found.has('transcendent-deflection')&&values(token?.parent?.tokens).some(t=>deflectionFeat(t.actor)))found.add('transcendent-deflection');
  return [...found];
 }
 function matchingDamage(actor,params){
  if(matches(attempt)&&!attempt.pending){
   if(attempt.proof.ready)return [];
   if(!retryDue(attempt)&&known.size&&[...known].every(key=>manual.has(key)))return [];
  }
  return damageFeatures(actor,params);
 }
 const needsDamage=(actor,params)=>matchingDamage(actor,params).length>0;
 function beforeDamage(actor,params){
  const features=matchingDamage(actor,params);if(!features.length)return null;
  for(const key of features)known.add(key);
  return ensure().then(proof=>{
   const affected=features.filter(key=>!manual.has(key));
   if(!proof.ready&&affected.length){
    for(const key of affected)manual.add(key);
    onResult({...proof,unavailableFeatures:affected},{atUse:true});
   }
   return null;
  });
 }
 return {start,get proof(){return getProof()},needsDamage,beforeDamage,
  stop(){for(const [name,id] of hooks.splice(0))Hooks.off(name,id);registered=false;attempt=null;reported.clear();manual.clear();known.clear()}};
}
