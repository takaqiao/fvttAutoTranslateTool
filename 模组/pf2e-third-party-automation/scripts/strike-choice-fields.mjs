import {publicTargetName} from './native-context.mjs';
import {canReadCard,canSeeToken} from './card-markup.mjs';

const escape=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

export const attackNumberLabel='本回合第几次攻击';
const ordinals=['第 1 次','第 2 次','第 3 次及以后'];
const signed=value=>value<0?String(value):`+${value}`;

/** Resolve the recorded token on the recipient's canvas. The GM's line of sight may differ. */
export function originalTargetField(uuid,{game,message}={}){
 const [,sceneId,tokenId]=/^Scene\.([^.]+)\.Token\.([^.]+)$/.exec(uuid)??[];
 const token=game?.scenes?.get(sceneId)?.tokens?.get(tokenId);
 const visible=message?.isContentVisible===true&&canReadCard(message,game?.user)&&token?.name&&canSeeToken(token,game?.user);
 const name=visible?publicTargetName(token,{game}):'目标';
 return `<p><strong>原目标</strong> · ${escape(name==='目标'?'名称不可见':name)}</p>`;
}

/** Penalty written as on PF2e's strike buttons ("MAP -5"); `total` is the attack modifier with it applied, omitted for a maneuver. */
export function attackNumberText(map,penalty,total){
 const parts=[penalty?`MAP ${penalty}`:'',total===undefined?'':signed(total)].filter(Boolean);
 return `${ordinals[map]}（${parts.join('，')||'无减值'}）`;
}

/** For a Strike whose weapon is not chosen yet. Values are the MAP steps 0/1/2. */
export const attackMaps=[{value:'0',label:'第 1 次（无减值）'},{value:'1',label:'第 2 次（MAP -5，灵巧 -4）'},{value:'2',label:'第 3 次及以后（MAP -10，灵巧 -8）'}];

/** A PF2e action given MAP step 1 or 2 always takes -5 or -10; no weapon trait changes that. */
export const maneuverMaps=[0,-5,-10].map((penalty,map)=>({value:String(map),label:attackNumberText(map,penalty)}));

/** One Strike's own numbers, read from its variants so agile and MAP rule elements match its sheet buttons. */
export function strikeAttackMaps(strike){
 return strike.variants.map(({penalty},map)=>({value:String(map),label:attackNumberText(map,penalty,strike.totalModifier+penalty)}));
}

export function strikeChoiceField(name,label,choices,selected){
 if(choices.length===1){
  const option=choices[0];
  return `<p><strong>${escape(label)}</strong> · ${escape(option.label)}<input type="hidden" name="${name}" value="${escape(option.value)}"></p>`;
 }
 const options=choices.map(({value,label})=>`<option value="${escape(value)}"${value===selected?' selected':''}>${escape(label)}</option>`).join('');
 return `<div class="form-group"><label>${escape(label)}<select name="${name}">${options}</select></label></div>`;
}

/** `weapons` may carry `maps` from strikeAttackMaps; the select starts on the first weapon, as the weapon select does. */
export function attackNumberField(weapons){
 return strikeChoiceField('map',attackNumberLabel,weapons[0]?.maps??attackMaps);
}

/** Relabels the attack numbers, a select or `map-N` buttons, when another weapon is picked. */
export function followWeaponMaps(root,weapons){
 if(weapons.length<2||!weapons.some(weapon=>weapon.maps))return;
 const weapon=root.querySelector('select[name="weapon"]');
 const labels=[...root.querySelectorAll('select[name="map"] option, button[data-action^="map-"] span')];
 weapon.addEventListener('change',()=>{
  const maps=weapons.find(option=>option.value===weapon.value)?.maps??attackMaps;
  labels.forEach((node,index)=>{node.textContent=maps[index].label;});
 });
}
