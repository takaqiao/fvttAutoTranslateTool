import {MODULE_ID} from './rules.mjs';

const SETTING='battleCryInitiativeProvider';
const PATREON='patreon-v3';
const INITIATIVE_ACTIONS='tVpMQKZYqFRcCBBa';
const providers=new WeakMap();

export function registerBattleCrySetting(game){
 game.settings.register(MODULE_ID,SETTING,{
  name:'战吼 Battle Cry',hint:'开启后：有战吼的角色掷先攻后，弹窗选一个敌人挫败士气，TPA 掷检定并结算；开着 Patreon 先攻动作的团由 Patreon 提示。重击后的战吼不受这项影响。关闭：TPA 在先攻时不提示。',
  scope:'world',config:false,type:String,choices:{auto:'由可用的 Patreon 或 TPA 提示',table:'交给其他提供者或手动处理'},default:'auto',requiresReload:true
 });
}

export function battleCryInitiativeProvider(game){
 if(!providers.has(game))providers.set(game,selectProvider(game));
 return providers.get(game);
}

function selectProvider(game){
 if(game.settings?.get?.(MODULE_ID,SETTING)==='table')return 'table';
 if(!game.modules?.get(PATREON)?.active)return 'tpa';
 if(game.settings?.settings?.has?.(PATREON+'.rulesV3')===false)return 'patreon';
 const rules=game.settings?.get?.(PATREON,'rulesV3');
 const group=rules?.[INITIATIVE_ACTIONS];
 if(group?.uuid!==INITIATIVE_ACTIONS||group.isActive!==false)return 'patreon';
 const sharedPrompt=Object.values(rules).some(rule=>rule?.isActive!==false&&rule?.handlerRules?.some(handler=>handler.triggerType==='initiative'&&handler.value==='rollInitiative'));
 return sharedPrompt?'patreon':'tpa';
}
