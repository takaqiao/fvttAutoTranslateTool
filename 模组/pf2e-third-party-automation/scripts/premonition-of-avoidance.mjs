import {getSourceId} from './native-context.mjs';
import {BOB2_AUTOMATION_WORLDS} from './world-gates.mjs';
import {checkReactionAvailable,rollWithNativeCheckChoice} from './native-check-choice.mjs';

const SOURCE='Compendium.pf2e.feats-srd.Item.KYl1rWFOHe0e6VqJ',OPTION='premonition-of-avoidance';
export {SOURCE as PREMONITION_SOURCE};
const values=collection=>Array.from(collection?.values?.()??collection??[]);
const toggle=item=>item.system.rules?.find(rule=>rule.key==='RollOption'&&rule.option===OPTION&&rule.domain==='saving-throw'&&rule.toggleable===true);

export function createPremonitionOfAvoidance({game,Hooks=globalThis.Hooks,reactionRestriction,onError=()=>{}}={}){
 const pending=new Set();
 const managed=actor=>BOB2_AUTOMATION_WORLDS.has(game?.world?.id)&&game.system?.id==='pf2e'&&actor?.type==='character'&&actor.testUserPermission?.(game.user,'OWNER')===true;
 const matches=item=>item?.type==='feat'&&!item.suppressed&&getSourceId(item)===SOURCE;
 async function interceptCheck(native,check,context={},event=null,callback){
  const candidate=context.actor??(context.origin?.self?context.origin.actor:context.target?.self?context.target.actor:null),worldActor=game.actors?.get(candidate?.id);
  const actor=worldActor?.uuid===candidate?.uuid?worldActor:candidate,options=new Set(context.options??[]);
  if(!managed(actor)||context.isReroll||context.type!=='saving-throw'||!options.has('origin:type:hazard')||!options.has(OPTION))return native(check,context,event,callback);
  const item=values(actor.items).find(matches);if(!item)return native(check,context,event,callback);
  // A second prepared check can still carry the saved option while the first
  // confirmation is open, or after its original actor has been disarmed.
  const armed=()=>managed(actor)&&actor.items.get(item.id)===item&&matches(item)&&toggle(item)?.value===true;
  const available=()=>armed()&&checkReactionAvailable(actor,game,reactionRestriction);
  if(pending.has(actor.uuid)||!available()){
   options.delete(OPTION);context.options=options;
   return native(check,context,event,callback);
  }
  let selected=false,rolled=false;
  pending.add(actor.uuid);
  context.options=options;
  try{
   const result=await rollWithNativeCheckChoice({game,Hooks,check,context,event,native,option:OPTION,available,
    label:'预感回避：使用反应，本次危害豁免获得 +2 环境加值（未使用或取消时继续待命）',
    onChange:value=>{selected=value;},
    callback:callback&&((...args)=>{rolled=true;return callback(...args);}),
   });
   rolled||=result!=null;
   return result;
  }finally{
   try{
    if(rolled&&selected&&armed())await actor.toggleRollOption('saving-throw',OPTION,item.id,false);
   }catch(error){onError(error)}
   finally{pending.delete(actor.uuid)}
  }
 }
 return {interceptCheck};
}
