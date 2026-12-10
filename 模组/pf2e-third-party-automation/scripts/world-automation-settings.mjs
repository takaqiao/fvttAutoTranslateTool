import {MODULE_ID,hasSource} from './rules.mjs';
import {isActiveGM} from './native-context.mjs';
import {hasLegacyWorldPreferences,registerWorldFeatureSettings} from './world-gates.mjs';
import {registerWorldAutomationMenu} from './world-automation-menu.mjs';
import {inspectBob2Parry} from './bob2-swashbuckler.mjs';
import {KNOWLEDGE_SOURCES} from './knowledge-automation.mjs';
import {DISARMING_BLOCK_SOURCE} from './disarming-block.mjs';
import {UserFacingError} from './errors.mjs';
import {reportError} from './usage-events.mjs';

const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const values=c=>Array.from(c?.values?.()??c??[]);
const labels={
 available:'可恢复',modified:'设置已被改过',prepared:'写入没有完成',unavailable:'对应模组没有启用',
 superseded:'有更新的备份',confirmRestore:'已恢复，待确认',retryRestore:'恢复没有生效',restoreConflict:'恢复途中设置被改过',restored:'已恢复',
 review:'请 GM 确认',applied:'已采用',skipped:'已略过',pending:'待采纳',
};
const ruleLists={baseRules:'基础规则',complexRules:'复合规则',handlerRules:'处理规则'};
const button=(action,index,label,disabled=false)=>`<button type="button" data-op="${action}" data-row="${index}" ${disabled?'disabled':''}>${label}</button>`;
const viewKey=(...parts)=>`data-view="${esc(JSON.stringify(parts))}"`;

function settingDiagnostics(game){
 const descriptions=[
  ['pf2e-ranged-combat','postActionToChat','猎物指定的行动卡（Ranged Combat）',[KNOWLEDGE_SOURCES.hunt]],
  ['pf2e-reaction','builtinReactionsEnabled','卸武格挡提示（Reaction Checker）',[DISARMING_BLOCK_SOURCE]],
 ];
 const party=values(game.actors?.party?.members);
 return descriptions.map(([module,key,name,sources])=>{
  const setting=module+'.'+key,active=game.modules.get(module)?.active&&(!game.settings.settings||game.settings.settings.has(setting));
  const actors=party.filter(actor=>sources.every(source=>values(actor.items).some(item=>hasSource(item,source)))).map(actor=>actor.name);
  return {name,setting,active,actors};
 });
}

export function registerWorldAutomationSettings({game,getMaintenance}){
 registerWorldFeatureSettings(game);
 game.settings.register(MODULE_ID,'configurationBackups',{scope:'world',config:false,type:Array,default:[]});
 game.settings.register(MODULE_ID,'configurationPausedRules',{scope:'world',config:false,type:Array,default:[]});
 game.settings.register(MODULE_ID,'configurationAutoApply',{
  name:'自动修正其他模组的设置',hint:'开启后：主 GM 登入或 Patreon 规则重载时，TPA 自动采纳认得的设置修正，暂停的除外。关闭：到「第三方世界设置维护」逐条采纳。',
  scope:'world',config:false,type:Boolean,default:hasLegacyWorldPreferences(game.world?.id),
 });
 registerWorldAutomationMenu(game);
 const {ApplicationV2}=globalThis.foundry.applications.api;
 class WorldSettingsPanel extends ApplicationV2{
  #actionButton;
  static DEFAULT_OPTIONS={id:'tpa-world-maintenance',window:{title:'第三方世界设置维护',resizable:true},position:{width:700,height:640}};
  async _prepareContext(){
   if(!game.user.isGM)throw new UserFacingError('仅 GM 可以查看世界设置与备份。');
   const maintenance=getMaintenance();
   if(!maintenance)throw new UserFacingError('请在世界就绪后打开维护面板。');
   const overview=maintenance.inspect(),patreon=game.modules.get('patreon-v3')?.active&&(!game.settings.settings||game.settings.settings.has('patreon-v3.rulesV3'));
   const local=game.modules.get(MODULE_ID)?.api?.capabilities?.mode==='local',rules=patreon?game.settings.get('patreon-v3','rulesV3'):null;
   return {...overview,local,rules,diagnostics:settingDiagnostics(game),parry:inspectBob2Parry(rules,{game})};
  }
  async _renderHTML(data){
   this.snapshot=data;
   const mainGM=isActiveGM(game);
   const reason=row=>row.reason??'TPA 的设置修正';
   // Patreon rows can differ only by path: name the rule group, and the rule within it.
   const patreonParts=row=>row.setting==='patreon-v3.rulesV3'?row.path.split('.'):null;
   const ruleGroup=row=>{const id=patreonParts(row)?.[0];return id&&data.rules&&Object.hasOwn(data.rules,id)?data.rules[id]:null;};
   const groupName=row=>{const name=ruleGroup(row)?.name;return typeof name==='string'&&name?`「${name}」`:'';};
   const titled=(row,text)=>groupName(row)?`${groupName(row)} · ${text}`:text;
   const place=row=>{
    const [,list,index]=patreonParts(row)??[],kind=ruleLists[list];
    if(!kind)return groupName(row);
    if(!/^\d+$/.test(index??''))return groupName(row)+kind;
    const trigger=ruleGroup(row)?.[list]?.[index]?.triggerType;
    return `${groupName(row)}${kind}第 ${Number(index)+1} 条${typeof trigger==='string'&&trigger&&trigger!=='none'?`（${trigger}）`:''}`;
   };
   const where=row=>{
    const title=game.modules.get(row.setting.split('.')[0])?.title;
    return `<p>${title?`改的是「${esc(title)}」的设置。`:''}相关角色：${row.actors.length?row.actors.map(esc).join('、'):'没有记录'}。</p>`;
   };
   const groups=new Map();
   data.pending.forEach((row,i)=>{
    if(!groups.has(row.rule))groups.set(row.rule,{rows:[],i});
    groups.get(row.rule).rows.push(row);
   });
   const pending=[...groups.values()].map(({rows,i})=>{
    const row=rows[0],reasons=[...new Set(rows.map(reason))];
    const paused=data.paused.includes(row.rule);
    const actors=[...new Set(rows.flatMap(field=>field.actors))];
    return `<details ${viewKey('pending',row.rule)} data-rule="${esc(row.rule)}"><summary>${esc(titled(row,reasons[0]))}（${rows.length} 处改动${paused?'，已暂停':''}）</summary>${reasons.slice(1).map(text=>`<p>${esc(text)}</p>`).join('')}${where({...row,actors})}${button('apply',i,'采纳这条修正',!mainGM||paused)} ${button('pausePending',i,paused?'恢复自动维护':'暂停这条修正',!mainGM)}</details>`;
   }).join('');
   const history=data.history.map((row,i)=>{
    const paused=data.paused.includes(row.rule);
    const action={available:'恢复原值并暂停这条修正',confirmRestore:'确认已恢复',retryRestore:'再恢复一次'}[row.status];
    const hint={restoreConflict:'恢复途中这项设置又被改过。请到对应模组的设置里决定保留哪个值。',superseded:'这项设置后来又备份过，请从较新的那条恢复。'}[row.status];
    const key=['history',row.index,row.time,row.setting,row.path];
    return `<details ${viewKey(...key)} data-rule="${esc(row.rule)}"><summary>${esc([row.time,place(row),reason(row),labels[row.status]].filter(Boolean).join(' · '))}</summary>${where(row)}${row.legacy?'<p>旧版留下的备份。恢复前请先到对应模组的设置里看一眼现在的值。</p>':''}${hint?`<p>${hint}</p>`:''}${button('restore',i,action??'恢复原值',!mainGM||!action)} ${button('pauseHistory',i,paused?'恢复自动维护':'暂停这条修正',!mainGM)}</details>`;
   }).join('');
   const legacy=data.diagnostics.map(row=>`<details ${viewKey('diagnostic',row.setting)}><summary>${esc(row.name)}</summary><p>活动队伍中有这项能力的角色：${row.actors.map(esc).join('、')||'无人'}。${row.active?'这项由 GM 在对应模组的设置里调整。':'对应模组没有启用。'}</p></details>`).join('');
   const reasons=new Map([...data.history,...data.pending].map(row=>[row.rule,titled(row,reason(row))]));
   const paused=data.paused.map((rule,i)=>`<p ${viewKey('paused',rule)} data-rule="${esc(rule)}">${esc(reasons.get(rule)??'一条已暂停的设置修正')} ${button('resume',i,'恢复自动维护',!mainGM)}</p>`).join('');
   const state=data.local?'本地模式暂停新的跨模组修复，可查看和恢复旧备份。':`自动维护${data.automatic?'已启用':'已关闭'}。主 GM 可以逐项采纳或恢复。`;
   return `<div class="tpa-maintenance"><p>${state}Patreon 规则改变后，在线客户端需各自刷新。</p>
    ${data.issues.map(issue=>`<p>${esc(issue)}</p>`).join('')}
    ${data.local?'':'<h3>待采纳的规则</h3>'+(pending||'<p>没有待采纳的规则。</p>')}
    <h3>备份与恢复</h3>${history||'<p>本世界尚无 TPA 设置备份。</p>'}
    ${paused?'<h3>已暂停的规则</h3>'+paused:''}
    <h3>其他模组里的相关设置</h3><p>${esc(data.parry.name)} · ${esc(labels[data.parry.status])}。 ${esc(data.parry.reason)}</p>${legacy}
    ${button('refresh',0,'刷新')}</div>`;
  }
  _replaceHTML(result,content){
   const open=new Set(Array.from(content.querySelectorAll('details[open]'),row=>row.dataset.view));
   const doc=content.ownerDocument,active=doc.activeElement;
   const focused=content.contains(active)?active:active===doc.body?this.#actionButton:null;
   const group=focused?.closest('[data-view]')?.dataset,op=focused?.dataset.op;
   const scroll=content.firstElementChild?.scrollTop??0,top=focused?.getBoundingClientRect().top;
   this.#actionButton=null;
   content.innerHTML=result;
   const rows=Array.from(content.querySelectorAll('[data-view]'));
   for(const row of rows)if(open.has(row.dataset.view))row.open=true;
   const viewport=content.firstElementChild;
   viewport.scrollTop=scroll;
   if(focused){
    let row=group&&rows.find(el=>el.dataset.view===group.view);
    if(!row&&group?.rule){
     // An adopted rule moves from the pending group to its newest backup.
     row=rows.find(el=>el.tagName==='DETAILS'&&el.dataset.rule===group.rule);
     if(row)row.open=true;
    }
    const control=row&&Array.from(row.querySelectorAll('button:not(:disabled)')).find(el=>el.dataset.op===op);
    const target=control??row?.querySelector(':scope > summary')??content.querySelector('[data-op="refresh"]');
    target.focus({preventScroll:true});
    viewport.scrollTop+=target.getBoundingClientRect().top-top;
   }
   content.onclick=event=>{
    const target=event.target.closest('button[data-op]');
    if(target){this.#actionButton=target;target.disabled=true;this.perform(target.dataset.op,Number(target.dataset.row)).catch(error=>reportError(error)).finally(()=>this.render());}
   };
  }
  async perform(action,i){
   if(action==='refresh')return;
   const maintenance=getMaintenance(),data=this.snapshot;
   if(action==='restore')return maintenance.restore(data.history[i]);
   if(action==='resume')return maintenance.setPaused(data.paused[i],false);
   const row=(action==='pauseHistory'?data.history:data.pending)[i];
   if(action==='apply'&&!data.local)return maintenance.apply(row.rule,{expected:data.pending});
   if(action==='pausePending'||action==='pauseHistory')return maintenance.setPaused(row.rule,!data.paused.includes(row.rule));
  }
 }
 game.settings.registerMenu(MODULE_ID,'worldMaintenance',{
  name:'第三方世界设置维护',label:'查看规则、备份与恢复',icon:'fa-solid fa-sliders',
  hint:'TPA 改过其他模组的哪些设置、为什么改、关系到谁；可以暂停某条修正或恢复原值。',type:WorldSettingsPanel,restricted:true,
 });
}
