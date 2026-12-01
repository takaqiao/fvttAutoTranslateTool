import {getSourceId} from './native-context.mjs';
import {FORCE_BARRAGE_WORLDS} from './world-gates.mjs';
import {UserFacingError} from './errors.mjs';

export const FORCE_BARRAGE_SOURCE='Compendium.pf2e.spells-srd.Item.gKKqvLohtrSJj3BM';
const values=c=>Array.from(c?.values?.()??c??[]);
const fail=reason=>({handled:true,eligible:false,reason});
export const isForceBarrageItem=item=>item?.type==='spell'&&getSourceId(item)===FORCE_BARRAGE_SOURCE;

// Use the learned spell's rank: a cast variant can carry an unlearned rank.
export const isForceBarrageRankAllowed=(original,rank)=>Number.isInteger(rank)&&rank>=1&&rank<=10&&(original.system.location?.signature===true||rank===original.rank);

// PF2e adds this origin roll option only to the card of an actual cast, which
// SpellcastingEntryPF2e#cast posts after the slot is consumed.
const ACTUAL_CAST='origin:action:slug:cast-a-spell';

/** The native cast card is the slot payment. Split only a public card cast
 * from the spell's own spontaneous entry at a rank its repertoire allows. */
export function assessForceBarrageCard({game,message}={}){
 const pf=message?.flags?.pf2e,origin=pf?.origin,actor=message?.actor;
 if(!FORCE_BARRAGE_WORLDS.has(game?.world?.id)||!values(origin?.rollOptions).includes(ACTUAL_CAST)||actor?.type!=='character'||actor.isToken||origin.actor!==actor.uuid||typeof origin.uuid!=='string')return {handled:false,eligible:false};
 const base=actor.items?.get(origin.uuid.split('.').at(-1));
 if(!isForceBarrageItem(base)||base.uuid!==origin.uuid)return {handled:false,eligible:false};
 if(game.system?.id!=='pf2e')return fail('力场飞弹分弹需要 PF2e 系统。');
 const entry=actor.items.get(pf.casting?.id);
 if(pf.casting?.embeddedSpell||entry?.type!=='spellcastingEntry'||entry.isSpontaneous!==true||entry.system.prepared?.value!=='spontaneous'||base.system.location?.value!==entry.id)return fail('自动分弹需要从此法术所属的自发施法条目施放。');
 const rank=origin.castRank;
 if(!isForceBarrageRankAllowed(base,rank))return fail('非标志性法术只能按法术表中学会的那一环自动分弹。');
 if(message.blind||message.whisper?.length)return fail('分弹只支持公开施法；私密施法请手动掷伤害。');
 if(origin.variant||Object.keys(base.system.overlays??{}).length||base.flags?.['pf2e-toolbelt']?.actionable?.linked||base.flags?.['pf2e-toolbelt']?.linked)return fail('法术覆盖或另接宏尚未验证，请手动掷伤害。');
 const data=base.system,damage=Object.values(data.damage??{});
 if(data.level?.value!==1||data.time?.value!=='1 to 3'||data.range?.value!=='120 feet'||data.area||data.duration?.sustained||data.duration?.value||data.heightening||data.rules?.length||damage.length!==1)return fail('原法术的施法、伤害或升环数据已改变，需要人工处理。');
 const d=damage[0],traits=values(data.traits?.value).sort();
 if(traits.join(',')!=='concentrate,force,manipulate'||d.type!=='force'||d.formula?.replace(/\s+/g,'')!=='1d4+1'||d.applyMod||d.category||values(d.kinds).join(',')!=='damage'||d.materials?.length)return fail('当前只接管已验证的原始力场伤害配置。');
 return {handled:true,eligible:true,actor,base,entry,rank};
}

/** Bind the allocation to live documents. The table adjudicates range and sight;
 * GM and player canvases need not render the same lighting, floor or token. */
export function validateForceBarrageTargets({game,actor,token,targets}={}){
 const scene=token?.parent;
 if(!scene||game.scenes?.get(scene.id)!==scene||scene.tokens?.get(token.id)!==token||token.documentName!=='Token'||token.actor!==actor)throw new UserFacingError('需要当前场景中本角色的原始来源 Token。');
 if(!Array.isArray(targets)||targets.length<1||targets.length>15||new Set(targets.map(t=>t?.uuid)).size!==targets.length)throw new UserFacingError('请选择 1 至 15 个不同的目标 Token。');
 for(const target of targets){
  if(target?.documentName!=='Token'||target.parent!==scene||scene.tokens.get(target.id)!==target||!['character','npc','familiar'].includes(target.actor?.type))throw new UserFacingError('分弹目标需要是同一场景中仍存在的生物 Token。');
 }
 return targets;
}

export function getMissileCount({rank,actions}){
 if(!Number.isInteger(rank)||rank<1||rank>10||!Number.isInteger(actions)||actions<1||actions>3)throw Error('力场飞弹环级或动作数无效。');
 return Math.ceil(rank/2)*actions;
}

/** Deal missiles one at a time in target selection order. */
export function distributeMissiles(missiles,targets){
 return Array.from({length:targets},(_,i)=>Math.floor(missiles/targets)+(i<missiles%targets?1:0));
}

export function validateForceBarrageAllocation({targets,allocations,missiles}={}){
 if(!Number.isSafeInteger(missiles)||missiles<1||missiles>15||!Array.isArray(targets)||!Array.isArray(allocations)||allocations.length!==targets.length||new Set(targets.map(t=>t?.uuid)).size!==targets.length)throw Error('分弹目标或总弹数无效。');
 const wanted=new Set(targets.map(t=>t.uuid));let total=0;
 for(const a of allocations){if(!wanted.delete(a?.targetUuid)||!Number.isSafeInteger(a.count)||a.count<0||a.count>missiles)throw new UserFacingError('每个目标的弹数必须是不重复的非负整数。');total+=a.count;}
 if(wanted.size||total!==missiles)throw new UserFacingError(`本次必须分配全部${missiles}枚飞弹。`);
 return allocations.map(({targetUuid,count})=>({targetUuid,count}));
}
