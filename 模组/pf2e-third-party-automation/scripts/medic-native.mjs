import {MODULE_ID} from './rules.mjs';
import {nativeRollEvent} from './manual-native-roll.mjs';
import {UserFacingError} from './errors.mjs';
const author=message=>message?.author?.id??message?.user?.id??message?.user;
// PF2e asks the Actor for its active token. Keep the selected token even when several tokens share that Actor.
const scoped=(original,overrides)=>{
 const read=key=>{if(Object.hasOwn(overrides,key))return overrides[key];const value=Reflect.get(original,key,original);return typeof value==='function'?value.bind(original):value;};
 return new Proxy(Object.create(Object.getPrototypeOf(original)),{
  get:(_target,key)=>read(key),
  has:(_target,key)=>Object.hasOwn(overrides,key)||key in original,
  ownKeys:()=>[...new Set([...Reflect.ownKeys(original),...Reflect.ownKeys(overrides)])],
  getOwnPropertyDescriptor:(_target,key)=>{const descriptor=Reflect.getOwnPropertyDescriptor(original,key);return Object.hasOwn(overrides,key)||descriptor?{value:read(key),writable:false,enumerable:descriptor?.enumerable??true,configurable:true}:undefined;},
 });
};
export const pinnedMedicTarget=token=>scoped(token.actor,{getActiveTokens:()=>[token]});
export const BATTLE_MEDICINE_MACRO='Compendium.xdy-pf2e-workbench.asymonous-benefactor-macros.Macro.XL8lq9m1HqyfxZZa';
const WORKBENCH_776_MEDICINE='Compendium.xdy-pf2e-workbench.asymonous-benefactor-macros.Macro.yM4uEoHRD36PjyBr';

export function checkWorkbenchSelection(game,healer,target,canvas=globalThis.canvas){
 const controlled=canvas?.tokens?.controlled??[],selected=Array.from(game.user?.targets??[]);
 if(controlled.length!==1||controlled[0]?.document!==healer||selected.length!==1||selected[0]?.document!==target)throw new UserFacingError('请只控制原施治者并选中原患者，再从本卡打开战地医疗。');
}

export function createMedicNative({game,choose,fromUuid=globalThis.fromUuid,canvas=globalThis.canvas}={}){
 return async function delegate({actor,healer,target,user,branch,continuation,validate}){
  validate();
  if(!user?.id||game.user?.id!==user.id)throw Error('原生医疗必须在原操作者客户端执行。');
  if(branch==='battle-medicine'){
   if(!game.modules.get('xdy-pf2e-workbench')?.active)throw new UserFacingError('请按桌上规则完成战地医疗。');
   for(const uuid of [WORKBENCH_776_MEDICINE,BATTLE_MEDICINE_MACRO]){
    const macro=await fromUuid(uuid);
    if(!macro)continue;
    if(macro.uuid!==uuid||typeof macro.execute!=='function'||macro.canExecute===false)break;
    validate();checkWorkbenchSelection(game,healer,target,canvas);
    await macro.execute();
    return {status:'handoff'};
   }
   throw new UserFacingError('无法执行 Workbench 的公开战地医疗宏，请由原操作者手动施治。');
  }
  if(!['treat-poison','administer-first-aid'].includes(branch))throw Error('无效的医师探访原生分支。');
  const action=game.pf2e?.actions?.get?.(branch);if(!action?.use)throw Error('缺少原生医疗动作接口。');
  let variant;
  if(branch==='administer-first-aid'){
   variant=await choose?.({actor,user,title:'急救',prompt:'选择方式',choices:[{value:'stabilize',label:'稳定濒死'},{value:'stop-bleeding',label:'止血'}]});
   if(!variant)return {status:'cancelled'};if(!['stabilize','stop-bleeding'].includes(variant))throw Error('无效急救方式。');
  }
  const marker=`${MODULE_ID}:medic-native:${continuation.nonce}`;
  validate();const results=await action.use({actors:[pinnedMedicTarget(healer)],target:pinnedMedicTarget(target),variant,rollOptions:[marker],event:nativeRollEvent(game,'check'),[MODULE_ID]:{metapowerContinuation:continuation}});
  if(!results?.length)return {status:'cancelled'};
  if(results.length!==1)throw Error('原生医疗返回了多个不明确的检定。');
  const check=results[0].message,pf=check?.flags?.pf2e?.context;
  if(!check?.id||game.messages.get(check.id)!==check||author(check)!==user.id||check.speaker?.actor!==actor.id||pf?.type!=='skill-check'||pf.isReroll||!pf.options?.includes(marker)||pf.target?.actor!==target.actor.uuid||pf.target?.token!==target.uuid)throw Error('原生医疗检定回执不匹配。');
  validate();await check.update({[`flags.${MODULE_ID}.medicNative`]:{nonce:continuation.nonce,cardId:continuation.cardId,actorUuid:actor.uuid,targetUuid:target.uuid,branch}});
  return {status:'delegated',checkId:check.id,text:'医疗检定已完成，请在检定卡上处理后续效果。'};
 };
}
