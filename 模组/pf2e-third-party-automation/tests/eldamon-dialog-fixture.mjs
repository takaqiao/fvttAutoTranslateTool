import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {runInNewContext} from 'node:vm';

let Dialog;
if(process.env.FVTT_NATIVE_APP){
 const source=readFileSync(join(process.env.FVTT_NATIVE_APP,'client/applications/api/dialog.mjs'),'utf8');
 const declaration=source.slice(source.indexOf('export default class DialogV2')).replace('export default ','');
 Dialog=runInNewContext(declaration+'\nDialogV2',{ApplicationV2:class {}});
}

// When the Foundry client is installed, execute its wait and _onSubmit against
// the same button and form as the dependency-free fixture.
export function submitDialog(action,name,value){
 const target={dataset:{action},form:{elements:{namedItem:key=>key===name?{valueAsNumber:value===''?NaN:Number(value)}:null}}};
 const event={preventDefault(){}};
 return async options=>{
  if(!Dialog){
   if(action==='close')return null;
   const button=options.buttons.find(b=>b.action===action);
   return (await button.callback?.(event,target))??button.action;
  }
  class RenderedDialog extends Dialog{
   constructor(config){
    super();this.options={...config,buttons:Object.fromEntries(config.buttons.map(b=>[b.action,b])),form:{closeOnSubmit:true}};
    this.element={querySelector:()=>({disabled:false})};
   }
   addEventListener(event,fn){if(event==='close')this.dismiss=fn}
   close(){this.dismiss({})}
   render(){if(action==='close')this.close();else this._onSubmit(target,event)}
  }
  return RenderedDialog.wait(options);
 };
}
