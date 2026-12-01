import {nativeRollEvent} from './manual-native-roll.mjs';
import {genericReactionAvailable,reactionEpoch} from './reaction-budget.mjs';
import {reactionPermitted} from './reaction-restriction.mjs';

const reactionChoices=Symbol('reactionChoices');

export function checkReactionAvailable(actor,game,reactionRestriction,{dedicated=false}={}){
 return actor.canAct!==false&&!actor.isDead&&!actor.hasCondition?.('unconscious','paralyzed','stunned')&&reactionPermitted(actor,reactionRestriction)&&(!reactionEpoch(actor,game)||dedicated||genericReactionAvailable(actor,game));
}

/** Offer an armed roll option on this check's own PF2e modifier dialog. */
export async function rollWithNativeCheckChoice({game,Hooks=globalThis.Hooks,check,context,event,callback,native,label,option,onChange,available=()=>true}){
 const options=context.options instanceof Set?context.options:new Set(context.options??[]);
 context.options=options;
 options.delete(option);
 if(!Hooks?.on||!Hooks?.off)return native(check,context,event,callback);
 const rendered=new WeakSet(),listened=new WeakSet(),manual=new Map();
 let selected=false;
 // Other check providers can rebuild the check, its options or the context.
 // A shallow context copy retains this local group without adding chat flags.
 const choices=context[reactionChoices]??=new Set();
 const choice={clear(active,ctx){
  if(!selected)return;
  selected=false;active.delete(option);onChange?.(false,active,ctx);
 }};
 choices.add(choice);
 const change=(next,app)=>{
  const active=app.context.options;
  selected=next&&available();
  if(selected)for(const other of choices)if(other!==choice)other.clear(active,app.context);
  if(selected)active.add(option);else active.delete(option);
  onChange?.(selected,active,app.context);
  app.check.calculateTotal(active);
  if(manual.size){
   for(const [modifier,ignored] of manual)modifier.ignored=ignored;
   app.check.calculateTotal();
  }
 };
 const hook=Hooks.on('renderCheckModifiersDialog',(app,html)=>{
  if(!app.context?.[reactionChoices]?.has(choice)||app.context.isReroll)return;
  const root=html?.[0]??html??app.element?.[0]??app.element;
  const submit=root?.querySelector?.('button[type=submit]');
  if(!submit||!root.ownerDocument)return;
  for(const input of root.querySelectorAll?.('.modifier-container input[type=checkbox]')??[]){
   const modifier=app.check.modifiers[Number(input.dataset.modifierIndex)];
   if(!modifier)continue;
   if(modifier.predicate?.includes(option)){input.disabled=true;continue;}
   if(listened.has(input))continue;
   listened.add(input);input.addEventListener('click',()=>manual.set(modifier,!input.checked));
  }
  if(!rendered.has(app)){
   rendered.add(app);
   const resolve=app.resolve.bind(app);
   app.resolve=accepted=>{
    if(selected&&(!accepted||!available()))change(false,app);
    return resolve(accepted);
   };
  }
  if(root.querySelector(`input[data-tpa-roll-option="${option}"]`))return;
  const row=root.ownerDocument.createElement('label'),input=root.ownerDocument.createElement('input');
  input.type='checkbox';input.dataset.tpaRollOption=option;
  input.checked=selected;input.disabled=!available();
  input.addEventListener('change',()=>{change(input.checked,app);app.render();});
  row.append(input,' '+label);submit.before(row);
 });
 // PF2e overwrites skipDialog from Shift when an event is supplied. Preserve
 // Ctrl/Meta (secret roll) while showing the choice on this armed check.
 const dialogEvent=event?{...nativeRollEvent(game),ctrlKey:!!event.ctrlKey,metaKey:!!event.metaKey}:event;
 context.skipDialog=false;
 try{return await native(check,context,dialogEvent,callback);}
 finally{
  Hooks.off('renderCheckModifiersDialog',hook);choices.delete(choice);
  if(!choices.size)delete context[reactionChoices];
 }
}
