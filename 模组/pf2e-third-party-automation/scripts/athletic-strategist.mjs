import {MODULE_ID,hasSource} from './rules.mjs';
import {attackNumberLabel,attackNumberText} from './strike-choice-fields.mjs';
import {UserFacingError} from './errors.mjs';

export const ATHLETIC_STRATEGIST='Compendium.pf2e.feats-srd.Item.Tu1hOEr6Ko9Df54L';
export const DEVISE_EFFECT='Compendium.pf2e.feat-effects.Item.XQpTyjXFYYNexyOk';
const attack='devise-a-stratagem:attack',mark='target:mark:devise-a-stratagem';
const maneuvers=['action:disarm','action:grapple','action:shove','action:trip'];

function deviseEffect(item){
 return hasSource(item,DEVISE_EFFECT)||item.flags?.[MODULE_ID]?.nativeEffectKey==='knowledge:devise';
}

function includeReposition(rule,conditions,Predicate,boundTarget=false){
 const group=rule.predicate?.find(term=>Array.isArray(term?.or)&&maneuvers.every(action=>term.or.includes(action)));
 if(!group||group.or.some(term=>typeof term!=='string'))return;
 const actions=group.or.filter(action=>action!=='action:reposition');
 const reposition={and:['action:reposition',...conditions]};
 rule.predicate=new Predicate(Array.from(rule.predicate,term=>{
  if(term===group)return {or:[...actions,reposition]};
  // The legacy theater-of-the-mind alternative also matches the effect's
  // always-on option. A maneuver against another token must leave this die.
  if(boundTarget&&term?.or?.length===2&&term.or.includes('devise-a-stratagem')&&term.or.includes(mark))return mark;
  return term;
 }));
}

// Work on prepared rule elements. PF2e owns modifier stacking, the required
// substitution, and removal of the effect after the first substituted roll.
export function registerAthleticStrategist({libWrapper=globalThis.libWrapper,classes=globalThis.CONFIG?.PF2E?.Item?.documentClasses,Predicate=globalThis.game?.pf2e?.Predicate}={}){
 if(!libWrapper?.register||!Predicate)return;
 for(const type of ['feat','effect']){
  if(typeof classes?.[type]?.prototype?.prepareRuleElements!=='function')continue;
  libWrapper.register(MODULE_ID,`CONFIG.PF2E.Item.documentClasses.${type}.prototype.prepareRuleElements`,function(wrapped,...args){
   const rules=wrapped(...args);
   if(!rules.length)return rules;
   const applies=type==='feat'?hasSource(this,ATHLETIC_STRATEGIST):deviseEffect(this);
   if(!applies)return rules;
   for(const rule of rules){
    if(rule.ignored||![rule.selector].flat().includes('athletics'))continue;
    if(type==='feat'&&rule.key==='FlatModifier'&&rule.ability==='int'&&rule.type==='ability'&&rule.predicate.includes(mark)){
     includeReposition(rule,[attack,{not:'misfortune'},{or:['item:trait:agile','item:trait:finesse',{nor:['item:melee','item:thrown']}]}],Predicate);
    }
    if(type==='effect'&&rule.key==='SubstituteRoll'&&rule.required&&rule.removeAfterRoll==='if-enabled'&&rule.predicate.includes(attack)&&rule.predicate.includes('feat:athletic-strategist')){
     const boundTarget=rules.some(other=>other.key==='TokenMark'&&other.slug==='devise-a-stratagem'&&other.uuid&&!other.ignored);
     includeReposition(rule,[mark],Predicate,boundTarget);
    }
   }
   return rules;
  },'WRAPPER');
 }
}

const heldWeapons=actor=>(actor.itemTypes?.weapon??[]).filter(item=>item.isHeld&&typeof item.getRollOptions==='function');

export function canRepositionWithWeapon(actor){
 const options=actor.rollOptions?.all;
 return options?.['feat:athletic-strategist']&&options[attack]&&heldWeapons(actor).length>0;
}

// Reposition takes these penalties as given, so they come from the weapon's
// own Strike: an agile weapon gives -4 and -8, as on its strike buttons.
function repositionMaps(actor,weapon){
 const strike=(actor.system?.actions??[]).find(s=>s.item?.id===weapon.id&&s.variants?.length);
 // Without a Strike, PF2e's penalties for a check made without a weapon.
 const penalties=strike?strike.variants.map(variant=>variant.penalty):[0,-5,-10];
 return penalties.map((penalty,map)=>({value:String(penalty),label:attackNumberText(map,penalty)}));
}

// PF2e's basic Reposition action has no weapon picker. Supply the actual
// weapon's options only when the player declares a weapon-assisted maneuver.
export async function repositionWithWeapon({game,actor,Dialog}){
 if(!actor.testUserPermission(game.user,'OWNER')||!canRepositionWithWeapon(actor))return;
 const weapons=heldWeapons(actor);
 const choice=await Dialog.prompt({window:{title:'用武器移位'},content:`<label>本次使用的武器 <select name="weapon"></select></label><label>${attackNumberLabel} <select name="map"></select></label>`,
  render:(_event,dialog)=>{
   const select=dialog.element.querySelector('[name="weapon"]'),map=dialog.element.querySelector('[name="map"]');
   const fill=()=>map.replaceChildren(...repositionMaps(actor,weapons.find(weapon=>weapon.id===select.value)).map(({value,label})=>new Option(label,value)));
   for(const weapon of weapons)select.add(new Option(weapon.name,weapon.id));
   select.addEventListener('change',fill);fill();
  },
  ok:{callback:(_event,button)=>({id:button.form.elements.weapon.value,map:Number(button.form.elements.map.value)})},rejectClose:false});
 if(!choice)return;
 const weapon=heldWeapons(actor).find(item=>item.id===choice.id);
 if(!weapon||!canRepositionWithWeapon(actor))throw new UserFacingError('策略或武器已改变，请重新选择。');
 return game.pf2e.actions.get('reposition').use({actors:[actor],rollOptions:weapon.getRollOptions('item'),multipleAttackPenalty:choice.map});
}

export function registerRepositionButton({game,Hooks,globals=globalThis,onError=console.error}){
 const controls=new Map(),hooks=[];
 function release(app){controls.get(app)?.remove();controls.delete(app);}
 function render(app,html){
  release(app);
  const actor=app.actor,root=html?.[0]??html,tab=root?.querySelector?.('section[data-tab="proficiencies"]');
  if(!tab||actor?.type!=='character'||!actor.testUserPermission(game.user,'OWNER')||!canRepositionWithWeapon(actor)||!game.pf2e.actions?.get?.('reposition')?.use)return;
  const group=tab.ownerDocument.createElement('div'),button=tab.ownerDocument.createElement('button');
  button.type='button';button.textContent='用武器移位';
  button.addEventListener('click',async()=>{
   if(button.disabled)return;
   button.disabled=true;
   try{await repositionWithWeapon({game,actor,Dialog:globals.foundry.applications.api.DialogV2});}catch(error){onError(error);}finally{button.disabled=false;}
  });
  group.append(button);tab.prepend(group);controls.set(app,group);
 }
 for(const [name,fn] of [['renderCharacterSheetPF2e',render],['closeCharacterSheetPF2e',release]])hooks.push([name,Hooks.on(name,fn)]);
 return()=>{for(const [name,id] of hooks)Hooks.off(name,id);for(const app of controls.keys())release(app);};
}
