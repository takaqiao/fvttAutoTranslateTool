import {MODULE_ID} from './rules.mjs';

// Workbench 7.7.5 and PF2e HUD 2.57.1 roll one d20 against several skills and
// keep each degree only in the card HTML. The server stores that HTML after
// cleanHTML: tables gain <tbody>, <br /> becomes <br>, style values are
// rewritten. Read cells by position and the macro's fixed English words.
const WORKBENCH_DEGREES={CrFail:0,Fail:1,Suc:2,CrSuc:3},WORKBENCH_TIERS=['1st','2nd','3rd','4th'];
const NATIVE_DEGREES={criticalFailure:0,failure:1,success:2,criticalSuccess:3};
const VOID=new Set(['area','br','col','hr','img','input','source','track','wbr']);
const ENTITIES={amp:'&',lt:'<',gt:'>',quot:'"','#39':"'",nbsp:' '};

function parse(html){
 if(typeof html!=='string')throw Error('卡面不是 HTML。');
 const root={tag:'',attrs:{},children:[]},stack=[root];
 for(const [token,name,rest] of html.matchAll(/<!--[\s\S]*?-->|<(\/?[a-zA-Z][\w-]*)((?:[^>"']|"[^"]*"|'[^']*')*)>|[^<]+|</g)){
  const top=stack.at(-1);
  if(token.startsWith('<!--'))continue;
  if(!name){top.children.push(token);continue;}
  const tag=name.replace('/','').toLowerCase();
  if(name.startsWith('/')){const index=stack.findLastIndex(node=>node.tag===tag);if(index>0)stack.length=index;continue;}
  const attrs=Object.fromEntries(Array.from(rest.matchAll(/([^\s=/]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/g),([,key,a,b,c])=>[key.toLowerCase(),a??b??c??'']));
  const node={tag,attrs,children:[]};top.children.push(node);
  if(!VOID.has(tag))stack.push(node);
 }
 return root;
}
const elements=node=>node.children.filter(child=>typeof child!=='string');
function* descendants(node){for(const child of elements(node)){yield child;yield* descendants(child);}}
const find=(node,tag)=>Array.from(descendants(node)).filter(child=>child.tag===tag);
const raw=node=>typeof node==='string'?node.replace(/&(#39|amp|lt|gt|quot|nbsp);/g,(_match,key)=>ENTITIES[key]):node.children.map(raw).join('');
const text=node=>raw(node).trim();
const classes=node=>(node.attrs.class??'').split(/\s+/).filter(Boolean);
const highest=degrees=>degrees.length?Math.max(...degrees):null;

/** One identification table per targeted creature. The degree is the best
 * first-tier result among its skills, and only when there is exactly one table. */
export function readWorkbenchRecall(html){
 const root=parse(html),targets=find(root,'strong').filter(node=>text(node).startsWith('vs. ')).length,degrees=[];let tables=0;
 for(const table of find(root,'table')){
  const [header=[],...rows]=find(table,'tr').map(row=>elements(row).filter(cell=>cell.tag==='td'||cell.tag==='th'));
  const column=header.findIndex(cell=>text(cell)===WORKBENCH_TIERS[0]);
  if(column<1||header.slice(column).map(text).join()!==WORKBENCH_TIERS.join()||header.slice(0,column).some(text))continue;
  tables++;
  // Header cells are <th>; skill rows have <td> results. Breakdown rows are a single colspan cell.
  for(const row of rows){
   if(row.length!==header.length||row[column].tag!=='td')continue;
   const label=text(find(row[column],'span').at(-1)??row[column]);
   if(label==='-')continue;
   if(!Object.hasOwn(WORKBENCH_DEGREES,label))throw Error(`未知的成功度「${label}」。`);
   degrees.push(WORKBENCH_DEGREES[label]);
  }
 }
 if(tables!==targets)throw Error(`目标标题 ${targets} 个，辨识表 ${tables} 张。`);
 return {targets,degree:targets===1?highest(degrees):null};
}

/** The HUD posts only for exactly one NPC target. Each skill's total (<u>) is
 * followed by one span per DC tier; the first span is the first tier. */
export function readHudRecall(html){
 const root=parse(html),all=Array.from(descendants(root)),degrees=[];
 const grids=all.filter(node=>classes(node).includes('rk-skills')),targeted=all.some(node=>classes(node).includes('target-dc'));
 if(grids.length!==(targeted?1:0))throw Error('目标与技能表不一致。');
 if(!grids.length)return {targets:0,degree:null};
 const cells=elements(grids[0]);
 for(const [index,cell] of cells.entries()){
  if(cell.tag!=='u'||!classes(cell).includes('success'))continue;
  const check=cells[index+1],value=check?.tag==='span'&&classes(check).includes('success')?classes(check).filter(name=>name!=='success'):null;
  if(!value)throw Error('技能总值后没有成功度格。');
  if(!value.length&&!text(check))continue;
  if(value.length!==1||!/^[0-3]$/.test(value[0]))throw Error(`未知的成功度「${value.join(' ')}」。`);
  degrees.push(Number(value[0]));
 }
 return {targets:1,degree:highest(degrees)};
}

const hudRecall=message=>message?.flags?.['pf2e-hud']?.action==='recall-knowledge';
const nativeRecall=message=>message?.flags?.pf2e?.context?.type==='skill-check'&&Array.from(message.flags.pf2e.context.options??[]).includes('action:recall-knowledge');
export const isRecallCard=message=>hudRecall(message)||nativeRecall(message);

/** Returns {source,degree} for Recall Knowledge cards and null for anything else.
 * A card that cannot be read yields degree null and one warning per source. */
export function createRecallCardReader({game,warn=(...args)=>console.warn(...args)}={}){
 const warned=new Set();
 function read(source,module,parser,html){
  try{return {source,...parser(html)};}
  catch(error){
   if(!warned.has(source)){
    warned.add(source);
    warn(MODULE_ID,`无法读出 ${module} ${game?.modules?.get?.(module)?.version??'（版本未知）'} 回忆知识卡的成功度，这类卡上的职业联动不会触发。`,error);
   }
   return {source,targets:null,degree:null};
  }
 }
 return message=>{
  if(hudRecall(message))return read('hud','pf2e-hud',readHudRecall,message.flavor);
  if(!nativeRecall(message))return null;
  const native=message.rolls?.[0]?.options?.degreeOfSuccess??NATIVE_DEGREES[message.flags.pf2e.context.outcome];
  // Native check cards keep only the total in content; Workbench writes its tables there.
  if(Number.isInteger(native)||typeof message.content!=='string'||!message.content.includes('<table'))return {source:'native',degree:Number.isInteger(native)?native:null};
  return read('workbench','xdy-pf2e-workbench',readWorkbenchRecall,message.content);
 };
}
