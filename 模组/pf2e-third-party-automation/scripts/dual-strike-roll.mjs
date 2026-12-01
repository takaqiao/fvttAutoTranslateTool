import {getSourceId} from './native-context.mjs';
import {UserFacingError} from './errors.mjs';

export const DOUBLE_SLICE='Compendium.pf2e.feats-srd.Item.onde0SxLoxLBTnvm';
export const TWIN_TAKEDOWN='Compendium.pf2e.feats-srd.Item.Gw0wGXikhAhiGoud';
export const heldMeleeStrike=strike=>strike?.type==='strike'&&strike.ready!==false&&strike.item?.type==='weapon'&&strike.item.isMelee===true&&strike.item.system.equipped?.carryType==='held'&&strike.item.system.equipped.handsHeld===1;
const isDouble=request=>request.type==='attack'&&request.dualStrikeMode==='double-slice';
const manualToggle=rule=>rule.key==='RollOption'&&rule.option==='double-slice-second';

/** PF2e re-adds a saved RollOption in beforeRoll. Turn it off on a detached
 * actor for these two rolls only, including the first attack with MAP. */
export function prepareDualStrikeRoller(actor,request){
 if(!isDouble(request))return actor;
 const feats=Array.from(actor.items.values()).filter(item=>getSourceId(item)===DOUBLE_SLICE&&item.system.rules?.some(rule=>manualToggle(rule)&&rule.value!==false));
 if(!feats.length)return actor;
 const ids=new Set(feats.map(item=>item.id)),items=structuredClone(actor._source.items);
 for(const item of items)if(ids.has(item._id))for(const rule of item.system.rules)if(manualToggle(rule))rule.value=false;
 return actor.clone({items},{keepId:true});
}

export function dualStrikeRollParameters(game,strike,request,actor,target){
 if(request.type!=='attack'||!request.dualStrikeMode)return {};
 if(actor){
  const held=new Set(Array.from(actor.system.actions.values()).filter(heldMeleeStrike).map(s=>s.item.id));
  if(!request.dualWeaponIds.every(id=>held.has(id)))throw new UserFacingError('原活动的一把武器已不再单手持用。');
  if(request.dualStrikeMode==='twin-takedown'&&!target?.actor?.getRollOptions?.(['all']).includes(`self:prey:${actor.signature}`))throw new UserFacingError('双重攻击的目标已不是本角色的猎物。');
 }
 if(!heldMeleeStrike(strike))throw new UserFacingError('本击武器已不再单手持用。');
 if(!isDouble(request)||request.flags.dualStrikeAttack.index!==1||strike.item.system.traits?.value?.includes('agile'))return {};
 const Modifier=game.pf2e?.Modifier;
 if(typeof Modifier!=='function')throw Error('PF2e 的双重切割第二击修正不可用。');
 return {modifiers:[new Modifier({slug:'double-slice-second',label:'PF2E.SpecificRule.Fighter.DoubleSlice.SecondAttackLabel',modifier:-2,type:'untyped',predicate:[{not:'item:trait:agile'}],hideIfDisabled:true})]};
}
