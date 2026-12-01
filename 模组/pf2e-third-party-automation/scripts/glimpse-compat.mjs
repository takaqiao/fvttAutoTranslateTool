import {isActiveGM} from './native-context.mjs';
import {createConfigurationMaintenance} from './config-maintenance.mjs';
import {GLIMPSE_SOURCES,glimpseSourceId} from './glimpse-source.mjs';
import {validGlimpseTemplate,glimpseLevelSupported} from './glimpse-native.mjs';
import {createGlimpseExpiry} from './glimpse-expiry.mjs';
import {GLIMPSE_WORLDS} from './world-gates.mjs';
import {AlreadyHandledError,UserFacingError} from './errors.mjs';
import {reportError} from './usage-events.mjs';
export const GLIMPSE_TRIGGER_ID='TPAGlimpseFlow01',GLIMPSE_EVENT='tpa-glimpse-resist-event';
export const glimpseWorld=game=>GLIMPSE_WORLDS.has(game.world?.id);
const ENGINE='trigger-engine',SETTING='pf2e-trigger-triggers';
const random=()=>globalThis.foundry?.utils?.randomID?.(24)??crypto.randomUUID();
const slugFor=nonce=>`tpa-glimpse-${nonce.toLowerCase()}`;
function eligibleChampion(actor){
 if(actor?.type!=='character'||!glimpseLevelSupported(actor.level))return false;
 const sources=new Set(Array.from(actor.items?.values?.()??[],glimpseSourceId));
 return sources.has(GLIMPSE_SOURCES.glimpse)&&sources.has(GLIMPSE_SOURCES.aura)&&!sources.has(GLIMPSE_SOURCES.weight);
}
function champions(game){
 const actors=new Set(game.actors?.values?.()??[]);
 for(const combat of game.combats?.values?.()??[])for(const combatant of combat.turns??[])actors.add(combatant.actor);
 return Array.from(actors).filter(eligibleChampion);
}
/** Rule facts only: the installed engine remains the sole condition writer. */
export function glimpseGraph(){return {id:GLIMPSE_TRIGGER_ID,name:'救赎瞥视：已验证的抗拒后续',priority:0,nodes:[
 {id:'TPAGlimpseEvnt01',type:GLIMPSE_EVENT,position:{x:0,y:0},outs:{out:{connection:'TPAGlimpseCond01:ins:in'}}},
 {id:'TPAGlimpseCond01',type:'create-condition',position:{x:300,y:0},state:'timed',inputs:{condition:{value:'enfeebled'},value:{value:2},duration:{value:1},unit:{value:'rounds'},expiry:{value:'turn-end'},name:{value:'救赎瞥视：力竭 2'},target:{connection:'TPAGlimpseEvnt01:outputs:target'},origin:{connection:'TPAGlimpseEvnt01:outputs:target'},slug:{connection:'TPAGlimpseEvnt01:outputs:slug'}}},
 ]}}
export function createGlimpseCompat({game,fromUuid=globalThis.fromUuid,api=()=>globalThis.triggerEngine,query=data=>globalThis.CONFIG?.queries?.['trigger-engine.user-query']?.(data)}={}){
 const scopes=new Map(),acquisitionHooks=[];let registered=false,engineReady=false,initialized=false,template,probed=false,wake,lifecycle,hooksApi,maintain;
 const readyPromise=new Promise(resolve=>wake=resolve);
 const setting=()=>game.settings.get(ENGINE,SETTING)??{};
 const versions=()=>game.system?.id==='pf2e'&&game.modules.get(ENGINE)?.active&&game.modules.get('pf2e-trigger-trove')?.active;
 const safeSetting=()=>{const s=setting();if(s.sources?.some(g=>g.id===GLIMPSE_TRIGGER_ID))throw new UserFacingError('救赎瞥视模块图已被世界配置覆盖。');return s};
 const ready=()=>glimpseWorld(game)&&initialized&&versions()&&setting().enabled?.includes(GLIMPSE_TRIGGER_ID)&&!setting().disabled?.includes(GLIMPSE_TRIGGER_ID)&&!setting().sources?.some(g=>g.id===GLIMPSE_TRIGGER_ID)&&(!isActiveGM(game)||probed);
 const currentScope=scope=>{
  const user=scope.user,enemy=scope.enemy,actor=scope.actor,scene=scope.scene;
  return isActiveGM(game)&&game.user===user&&game.users.activeGM===user&&game.users.get(user.id)===user&&user.active&&user.isGM&&ready()&&enemy?.uuid===scope.tokenUuid&&actor?.uuid===scope.actorUuid&&enemy.actor===actor&&enemy.parent===scene&&game.scenes.get(scene?.id)===scene&&scene.tokens.get(enemy.id)===enemy&&(actor.isToken?actor.token===enemy:game.actors.get(actor.id)===actor);
 };
 function register({Hooks}){
  if(registered)return;registered=true;hooksApi=Hooks;
  Hooks.once('triggerEngine.registerNodes',registerNodes=>{
   const Base=api()?.TriggerNode;if(!Base)return;
   class GlimpseResistEvent extends Base{
    static get type(){return GLIMPSE_EVENT}static get isEvent(){return true}
    static get defineOutputs(){return [{key:'target',type:'target'},{key:'slug',type:'text'}]}
    get title(){return '救赎瞥视：已验证后续'}
    async _execute(args){
     const scope=scopes.get(args?.key);if(!scope||scope.used||!isActiveGM(game))return true;scope.used=true;
     if(scope.probe){scope.done=true;return true}
     if(!currentScope(scope)||await scope.authorize()!==true||scopes.get(args.key)!==scope||!currentScope(scope))return true;
     this.setOutputValue('target',{actor:scope.actor,token:scope.enemy});this.setOutputValue('slug',scope.slug);
     await this.executeNext('out');scope.done=true;return true;
    }
   }
   registerNodes(ENGINE,'pf2e-trigger',[GlimpseResistEvent]);
  });
  Hooks.once('triggerEngine.registerTriggers',registerTriggers=>registerTriggers(ENGINE,'pf2e-trigger',[glimpseGraph()]));
  Hooks.once('triggerEngine.ready',()=>{engineReady=true;wake()});
 }
 async function dispatch(scope){const key=random();scopes.set(key,scope);try{await query({_type:'execute-trigger',triggerPath:`${ENGINE}:pf2e-trigger:${GLIMPSE_TRIGGER_ID}`,eventName:GLIMPSE_EVENT,args:{key},userId:game.user.id});if(!scope.done)throw Error('救赎瞥视原生后续未得到可验证完成。')}finally{scopes.delete(key)}}
 function watchFirstChampion(){
  if(acquisitionHooks.length)return;
  const activate=actor=>{
   if(!acquisitionHooks.length||!eligibleChampion(actor))return;
   for(const [event,id]of acquisitionHooks.splice(0))hooksApi.off?.(event,id);
   return initialize().catch(error=>reportError(error));
  };
  const itemChanged=item=>{
   if([GLIMPSE_SOURCES.glimpse,GLIMPSE_SOURCES.aura,GLIMPSE_SOURCES.weight].includes(glimpseSourceId(item)))return activate(item.actor);
  };
  const updated=(actor,change)=>{if(change.items||change.system?.details?.level||Object.keys(change).some(k=>k.startsWith('system.details.level')||k.startsWith('items.')))return activate(actor)};
  for(const [event,fn]of [['createActor',activate],['createCombatant',c=>activate(c.actor)],['updateActor',updated],['createItem',itemChanged],['updateItem',itemChanged],['deleteItem',itemChanged]]){
   acquisitionHooks.push([event,hooksApi.on(event,fn)]);
  }
 }
 async function initialize({game:runtimeGame}={}){
  // Foundry replaces the bootstrap `game` after loading module scripts. Node
  // registration must happen early; all world authorization uses the ready Game.
  if(runtimeGame)game=runtimeGame;
  // Cleanup of previously verified owned effects must remain available even
  // when a dependency upgrade prevents creating any new Glimpse automation.
  lifecycle??=createGlimpseExpiry({game});
  const enabled=glimpseWorld(game);
  // Only a GM ever arms or settles these effects; a player client never needs the world index.
  if(game.user?.isGM&&(enabled||lifecycle.hasArmedEffects())){
   if(!registered)throw Error('救赎瞥视节点须在 Trigger Engine init 前注册。');
   lifecycle.register({Hooks:hooksApi});await lifecycle.reconcile();
  }
  if(!enabled)return false;
  if(!champions(game).length){watchFirstChampion();return false}
  if(!versions())throw new UserFacingError('救赎瞥视依赖未启用或系统不匹配。');
  if(!engineReady){let timer;try{await Promise.race([readyPromise,new Promise((_,reject)=>timer=setTimeout(()=>reject(Error('Trigger Engine 尚未就绪。')),10000))])}finally{clearTimeout(timer)}}
  const doc=await fromUuid(GLIMPSE_SOURCES.resistance);template=doc?.toObject?.();if(!validGlimpseTemplate(template))throw Error('救赎瞥视原生抗力模板已改变。');
  const s=safeSetting();if(s.disabled?.includes(GLIMPSE_TRIGGER_ID))throw new UserFacingError('救赎瞥视后续图已明确禁用。');
  if(isActiveGM(game)){
   maintain??=createConfigurationMaintenance({game,settings:[{module:ENGINE,key:SETTING,path:'enabled',
     actors:()=>champions(game).map(a=>a.name).filter(Boolean),
     when:()=>glimpseWorld(game)&&champions(game).length>0&&versions(),
     transform:current=>current.disabled?.includes(GLIMPSE_TRIGGER_ID)||current.sources?.some(g=>g.id===GLIMPSE_TRIGGER_ID)||current.enabled?.includes(GLIMPSE_TRIGGER_ID)?current:{...current,enabled:[...current.enabled??[],GLIMPSE_TRIGGER_ID]},
     reason:'启用救赎瞥视抗拒后在敌方创建力竭的规则图。'
    }]});
   if(!s.enabled?.includes(GLIMPSE_TRIGGER_ID)){
    await maintain();
    if(!isActiveGM(game)||!safeSetting().enabled?.includes(GLIMPSE_TRIGGER_ID))return false;
   }
   await dispatch({probe:true});probed=true;
  }
  initialized=true;return ready();
 }
 function exactEffects(enemy,slug){const uuid=game.pf2e?.ConditionManager?.conditions?.get('enfeebled')?.uuid;return Array.from(enemy.actor.items.values()).filter(i=>i.type==='effect'&&i.system?.slug===slug&&i.system.context?.origin?.actor===enemy.actor.uuid&&i.system.context?.origin?.token===enemy.uuid&&i.system.duration?.unit==='rounds'&&i.system.duration.value===1&&i.system.duration.expiry==='turn-end'&&i.system.rules?.length===1&&i.system.rules[0].key==='GrantItem'&&i.system.rules[0].uuid===uuid&&i.system.rules[0].inMemoryOnly===true&&i.system.rules[0].alterations?.some(a=>a.mode==='override'&&a.property==='badge-value'&&a.value===2))}
 async function apply({nonce,enemy,expiry,authorize}){
  if(!ready()||!isActiveGM(game)||!/^[A-Za-z0-9-]{1,80}$/.test(nonce))throw Error('救赎瞥视后续未就绪。');
  const slug=slugFor(nonce);if(Array.from(enemy.actor.items.values()).some(i=>i.system?.slug===slug))throw new AlreadyHandledError('本次救赎瞥视效果已存在，不能重复执行。');
  const scope={enemy,slug,authorize,actor:enemy.actor,scene:enemy.parent,tokenUuid:enemy.uuid,actorUuid:enemy.actor.uuid,user:game.user};
  await dispatch(scope);
  if(!currentScope(scope))throw Error('后续期间原目标文档或主GM已改变。');
  const effects=exactEffects(enemy,slug);if(!effects.length)throw Error('没有本次原生衰弱效果的确切回执；不能重试。');
  if(effects.length>1)await enemy.actor.deleteEmbeddedDocuments('Item',effects.slice(1).map(i=>i.id));
  await lifecycle.arm({effect:effects[0],expiry,nonce});
  return {effectId:effects[0].id,slug};
 }
 return {register,initialize,ready,apply,template:()=>template&&structuredClone(template)};
}
