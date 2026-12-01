import {UserFacingError} from '../errors.mjs';
const values=c=>Array.from(c?.values?.()??c??[]);
/** Supply the native delegated entrance only for explicitly supported sources.
 * PF2e omits Use for activities with no frequency/self-effect. */
export function ensureNativeUseControls(root,actor,supported){
 for(const row of root.querySelectorAll?.('[data-item-id]')??[]){
  const item=actor.items.get(row.dataset.itemId);if(!item||!supported(item)||row.querySelector('[data-action="use-action"],button.use-action'))continue;
  const host=row.querySelector('.item-controls, .button-group');if(!host)continue;
  const button=root.ownerDocument.createElement('button');button.type='button';button.dataset.action='use-action';button.className='metapower-native-use';button.textContent='使用';button.title=item.name??'使用';host.append(button);
 }
}
const patchedHud=new WeakMap();
/** Use the installed HUD interface without pinning its source or version. */
export async function patchHudController(controller,{kind,eligible,useToolbelt}){
 const prototype=Object.getPrototypeOf(controller);if(patchedHud.has(prototype))return patchedHud.get(prototype);
 const descriptor=Object.getOwnPropertyDescriptor(prototype,'use');
 if(!descriptor?.configurable||typeof descriptor.value!=='function')throw new UserFacingError('HUD 使用按钮不可用；请从角色卡使用威能调整。');
 if(patchedHud.has(prototype))return patchedHud.get(prototype);
 const native=descriptor.value;
 const use=function(event,...args){
  if(!this.item||!eligible(this.item.actor)||this.isExploration)return native.call(this,event,...args);
  if(this.virtualData)throw new UserFacingError('虚拟HUD动作的威能调整需要手动结算。');
  return useToolbelt(event,this.item);
 };
 Object.defineProperty(prototype,'use',{...descriptor,value:use});patchedHud.set(prototype,use);return use;
}
export function createToolbeltEntrance({native,eligible,observe}){
 return (event,item,virtual)=>{
  if(!eligible(item?.actor))return native(event,item,virtual);
  if(virtual||item.flags?.['pf2e-toolbelt']?.actionable?.linked)throw new UserFacingError('虚拟动作或关联宏需要手动结算威能调整；请使用角色拥有的原始条目。');
  return observe({actor:item.actor,item},()=>native(event,item,virtual));
 };
}
/** Callback-only aliases cannot distinguish a cancelled action from a completed one. */
export function installLegacyActionBoundary({game,blocked,decide,clear}){
 for(const key of Object.keys(game.pf2e.actions)){
  const descriptor=Object.getOwnPropertyDescriptor(game.pf2e.actions,key),native=descriptor?.value;
  if(typeof native!=='function'||!descriptor.configurable)continue;
  Object.defineProperty(game.pf2e.actions,key,{...descriptor,value:function(options={},...args){
   const selected=options.actors??game.user.getActiveTokens?.().map(t=>t.actor)??[];
   const actors=[...new Set(values(Array.isArray(selected)?selected:[selected]))];
   const armed=[];
   for(const actor of actors){
    const state=blocked(actor);
    if(state?.pending)throw new UserFacingError('动作正在处理，请等它结束后再执行宏。');
    if(state?.armed?.nonce)armed.push({actor,activationNonce:state.armed.nonce});
   }
   if(!armed.length)return native.call(this,options,...args);
   return (async()=>{
    if(await decide()!=='clear')return null;
    if(armed.some(({actor,activationNonce})=>blocked(actor)?.armed?.nonce!==activationNonce||actor.testUserPermission?.(game.user,'OWNER')===false))throw new UserFacingError('待用威能或角色权限已变化，请重新选择动作。');
    for(const {actor,activationNonce} of armed){
     const remaining=await clear(actor,{activationNonce});
     if(remaining)throw new UserFacingError('待用威能已变化，请重新选择动作。');
    }
    return native.call(this,options,...args);
   })();
  }});
 }
}
export function wrapSheetHandlers(sheet,handlers,observe,eligible){
 const native=handlers?.['use-action'];if(typeof native!=='function'||!eligible(sheet.actor))return handlers;
 handlers['use-action']=function(event,target,...rest){
  if(target?.closest?.('[data-action-slug]'))return native.call(this,event,target,...rest);
  const item=sheet.actor.items.get(target?.closest?.('[data-item-id]')?.dataset.itemId);
  return item?observe({actor:sheet.actor,item},()=>native.call(this,event,target,...rest)):native.call(this,event,target,...rest);
 };return handlers;
}
/** Wrap the complete resolved variant, including subclass side effects after
 * super.use, plus cached variants and future factory products. Never split a
 * multi-actor native call: acquire sorted independent leases around one call. */
export function installActionEntrances({game,eligible,observe,continuation=()=>false}){
 const patched=new WeakSet(),restores=[];
 const patch=variant=>{
  if(!variant||patched.has(variant)||typeof variant.use!=='function')return variant;patched.add(variant);
  const native=variant.use,descriptor=Object.getOwnPropertyDescriptor(variant,'use');
  const use=function(options={}){
   const selected=options.actors??game.user.getActiveTokens?.().map(t=>t.actor)??[];
   const actors=values(Array.isArray(selected)?selected:[selected]).filter(a=>a&&eligible(a)).sort((a,b)=>a.uuid.localeCompare(b.uuid));
   const parent=options['pf2e-third-party-automation']?.metapowerContinuation;
   if(parent){if(!actors.every(actor=>continuation(actor,parent)))throw Error('原始动作的续接绑定无效。');return native.call(this,options)}
   const invoke=index=>index===actors.length?native.call(this,options):observe({actor:actors[index],entry:'statistic'in variant?'native-check':'native-action'},()=>invoke(index+1));
   return invoke(0);
  };
  Object.defineProperty(variant,'use',{configurable:true,writable:true,value:use});
  restores.push(()=>{if(variant.use===use){if(descriptor)Object.defineProperty(variant,'use',descriptor);else delete variant.use}});return variant;
 };
 for(const action of values(game.pf2e.actions)){
  if(typeof action.toActionVariant!=='function')continue;
  for(const variant of values(action.variants))patch(variant);
  const native=action.toActionVariant,descriptor=Object.getOwnPropertyDescriptor(action,'toActionVariant');
  const factory=function(...args){return patch(native.apply(this,args))};
  Object.defineProperty(action,'toActionVariant',{configurable:true,writable:true,value:factory});
  restores.push(()=>{if(action.toActionVariant===factory){if(descriptor)Object.defineProperty(action,'toActionVariant',descriptor);else delete action.toActionVariant}});
 }
 return ()=>{for(const restore of restores.reverse())restore()};
}
