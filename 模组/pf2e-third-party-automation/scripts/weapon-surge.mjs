import {createNextStrikeEffectFrame} from './next-strike-effects.mjs';
import {isEatFortuneProbe} from './eat-fortune.mjs';
import {MODULE_ID} from './rules.mjs';
import {WEAPON_SURGE_OPTION,createWeaponSurgeSnapshot,isWeaponSurgeFor,validWeaponSurgeSnapshot} from './weapon-surge-snapshot.mjs';
export {prepareWeaponSurgeDamageSnapshotItems} from './weapon-surge-snapshot.mjs';

const values=collection=>Array.from(collection?.values?.()??collection??[]);
const marked=actor=>actor?._source?.items?.some(item=>item.flags?.[MODULE_ID]?.weaponSurgeSnapshot);
const serialKey=Symbol('weaponSurgeNativeGate');
/** Observe the actual native Strike and awaited Check.roll callback. No chat
 * hook, inferred latest attack, geometry or second confirmation is involved. */
export function createWeaponSurgeAutomation({game}={}){
 const open=new Map(),gates=new Map(),wrappedVariants=new WeakSet(),wrappedDamage=new WeakMap();
 function acquire(keys){
  const wait=Promise.all(keys.map(key=>gates.get(key)));let finish;
  const pending=new Promise(resolve=>{finish=resolve});
  for(const key of keys)gates.set(key,pending);
  return {keys,wait,release(){
   for(const key of keys)if(gates.get(key)===pending)gates.delete(key);
   finish();
  }};
 }
 const effectKeys=(actor,weapon)=>values(actor.itemTypes?.effect??actor.items)
  .filter(effect=>isWeaponSurgeFor(effect,weapon.id)).map(effect=>effect.uuid??(actor.uuid+'.Item.'+effect.id)).sort();
 function wrapStrike(strike,actor){
  if(strike?.item?.type!=='weapon'||strike.item.actor?.uuid!==actor?.uuid||marked(actor))return strike;
  for(const [index,variant]of (strike.variants??[]).entries()){
   const native=variant.roll;if(typeof native!=='function'||wrappedVariants.has(variant))continue;
   const wrapped=async function(params={}){
    if(isEatFortuneProbe(params))return native.call(this,params);
    const options=Array.from(params.options??[]);
    // MTC asks a different question for each target: its marked probe stops
    // before rolling, creating a card or spending ammunition.
    const probe=params.createMessage===false&&params.consumeAmmo===false&&options.some(o=>typeof o==='string'&&o.startsWith('pf2e-mtc:probe:'));
    if(probe&&game?.modules?.get('pf2e-multi-target-checks')?.active&&[...open.values()].some(entry=>entry.actor===actor&&entry.strike.item.uuid===strike.item.uuid))return native.call(this,params);
    const parent=options.map(o=>open.get(o)).find(entry=>entry?.actor===actor&&entry.strike.item.uuid===strike.item.uuid);
    const carried=params[serialKey],keys=effectKeys(actor,strike.item);
    if(!parent&&!carried&&!keys.length)return native.call(this,params);
    // A provider can replace our outer check with actual per-target Strikes.
    // Only the first child carrying this invocation's nonce inherits its reservation.
    const inherited=parent&&!parent.delegated&&keys.length&&keys.join()===parent.gate.keys.join()?parent.gate:null;
    if(inherited)parent.delegated=true;
    const gate=carried??inherited??(keys.length?acquire(keys):null);
    const {[serialKey]:_carried,...clean}=params;
    if(parent){
     clean.options=options.filter(o=>!open.has(o));
     if(clean.extraRollOptions)clean.extraRollOptions=Array.from(clean.extraRollOptions).filter(o=>!open.has(o));
    }
    params=clean;
    if(gate&&!carried&&!inherited)await gate.wait;
    try{
     const current=values(actor.system?.actions).flatMap(action=>[action,...action.altUsages??[]]).find(action=>action.item?.uuid===strike.item.uuid&&(action.item.altUsageType??'')===(strike.item.altUsageType??''));
     const liveKeys=effectKeys(actor,strike.item);
     if(gate&&liveKeys.length&&liveKeys.join()!==gate.keys.join()){
      gate.release();
      return await (current??strike).variants[index].roll(params);
     }
     if(!carried&&current&&current!==strike&&typeof current.variants?.[index]?.roll==='function'){
      wrapStrike(current,actor);return await current.variants[index].roll({...params,[serialKey]:gate});
     }
     if(!liveKeys.length)return native.call(this,params);
     const target=params.target?.document??params.target??values(game?.user?.targets)[0]?.document??values(game?.user?.targets)[0];
     const frame=createNextStrikeEffectFrame({actor,strike,target,consumeTumble:false}),record=frame.snapshot(),marker=record?WEAPON_SURGE_OPTION+record.nonce:null;
     if(!marker)return native.call(this,params);
     const options=new Set([...params.options??[],marker]);open.set(marker,{actor,strike,record,gate,delegated:false});let settlement;
     try{return await native.call(this,{...params,options,extraRollOptions:[...params.extraRollOptions??[],marker],callback:(roll,outcome,message)=>settlement??=(async()=>{
      // The Check middleware normally puts this in the card before publication.
      // createMessage:false also provides an unsaved native document here.
      if(message&&!message.flags?.pf2e?.context?.weaponSurgeSnapshot&&message.updateSource)message.updateSource({'flags.pf2e.context.weaponSurgeSnapshot':record});
      frame.capture(message,{confirmedNativeStrike:roll?._evaluated===true&&Number.isFinite(roll.total)});
      // Release once the actual check has settled, before calling activity code:
      // a callback may await another Strike by this same actor.
      try{await frame.consume()}finally{gate.release()}
      return params.callback?.(roll,outcome,message);
     })()});}finally{open.delete(marker)}
    }finally{gate?.release()}
   };
   // Later providers can add their own outer handler. Function identity then
   // changes, but this prepared variant already contains our gate exactly once.
   wrappedVariants.add(variant);variant.roll=wrapped;
  }
  const damageMethods=wrappedDamage.get(strike)??new Set();wrappedDamage.set(strike,damageMethods);
  for(const method of ['damage','critical']){
   const native=strike[method];if(typeof native!=='function'||damageMethods.has(method))continue;
   const wrapped=async function(params={}){
    const context=params.checkContext;let record=context?.weaponSurgeSnapshot;
    const unenhanced=record==null;
    if(unenhanced){
     if(context?.type!=='attack-roll'||!effectKeys(actor,strike.item).length)return native.call(this,params);
     // Ordinary attacks carry no snapshot. Exclude a later casting only when
     // damage is actually requested from the old check.
     record=createWeaponSurgeSnapshot(actor,strike.item);
    }else if(!validWeaponSurgeSnapshot(record,actor,strike.item))throw Error('本次激发武器快照无效。');
    const targetUuid=context.target?.token,target=targetUuid?{uuid:targetUuid}:null,frame=createNextStrikeEffectFrame({actor,strike,target,consumeTumble:false});
    const ownCard=unenhanced||context.options?.includes(WEAPON_SURGE_OPTION+record.nonce)===true;
    if(!frame.capture({flags:{pf2e:{origin:{uuid:strike.item.uuid},context:{...context,weaponSurgeSnapshot:record}}}},{confirmedNativeStrike:ownCard}))throw Error('本次激发武器攻击快照尚未确认。');
    const prepared=frame.damage(strike),options=frame.damageOptions(params.options??[]);
    return prepared===strike?native.call(this,{...params,options}):prepared[method]({...params,options});
   };
   damageMethods.add(method);strike[method]=wrapped;
  }
  return strike;
 }
 function interceptCheck(native,check,context={},...args){
  if(context.type!=='attack-roll')return native(check,context,...args);
  const entry=values(context.options).map(option=>open.get(option)).find(Boolean);
  if(!entry||context.origin?.actor?.uuid!==entry.actor.uuid||context.origin?.item?.uuid!==entry.strike.item.uuid)return native(check,context,...args);
  return native(check,{...context,weaponSurgeSnapshot:structuredClone(entry.record)},...args);
 }
 const register=()=>()=>open.clear();
 return {wrapStrike,interceptCheck,register};
}
