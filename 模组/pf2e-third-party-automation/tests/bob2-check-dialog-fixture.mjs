export function choiceDialogRoot(){
 const controls=new Map();
 const root={
  ownerDocument:{createElement:()=>({
   dataset:{},addEventListener(type,callback){this[type+'Listener']=callback;},
   append(input){this.input=input;},change(value){this.checked=value;this.changeListener();},
  })},
  querySelector(selector){
   if(selector==='button[type=submit]')return {before:row=>{root.input=row.input;controls.set(row.input.dataset.tpaRollOption,row.input);}};
   return controls.get(selector.match(/data-tpa-roll-option="([^"]+)"/)?.[1]);
  },
 };
 return root;
}

export function simulateNativeChoice({Hooks,check,context,selected,accepted=true}){
 const root=choiceDialogRoot();
 let result;
 const app={check,context,render(){},resolve:value=>{result=value;}};
 Hooks.call('renderCheckModifiersDialog',app,root);
 if(selected)root.input?.change(true);
 app.resolve(accepted);
 return result;
}
