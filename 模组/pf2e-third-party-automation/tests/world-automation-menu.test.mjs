import test from 'node:test';
import assert from 'node:assert/strict';
import {MODULE_ID} from '../scripts/rules.mjs';
import {registerWorldAutomationSettings} from '../scripts/world-automation-settings.mjs';
import {registerDualStrikeCriticalSettings} from '../scripts/dual-strike-critical-compat.mjs';
import {registerBattleCrySetting} from '../scripts/patreon-initiative-compat.mjs';
import {worldAutomationGroups,saveWorldAutomation} from '../scripts/world-automation-menu.mjs';
import {DESTRUCTIVE_BLOCK_SOURCE} from '../scripts/shield-damage-adapter.mjs';
import {BARD_FAMILIAR_SOURCES} from '../scripts/bard-familiar.mjs';

const id=key=>MODULE_ID+'.'+key;
function openWorld(saved=new Map(),actors=[]){
 const definitions=new Map(),menus=new Map(),writes=[];
 const game={system:{id:'pf2e'},world:{id:'bob-2'},user:{id:'gm',isGM:true},users:{activeGM:{id:'gm'}},modules:new Map(),actors:new Map(actors.map(actor=>[actor.id,actor])),
  settings:{settings:definitions,register:(m,k,d)=>definitions.set(m+'.'+k,d),registerMenu:(m,k,d)=>menus.set(m+'.'+k,d),
   get:(m,k)=>saved.has(m+'.'+k)?saved.get(m+'.'+k):definitions.get(m+'.'+k).default,
   set:async(m,k,v)=>{writes.push([k,v]);saved.set(m+'.'+k,v);return v}},
 };
 const old=globalThis.foundry;
 try{
  globalThis.foundry={applications:{api:{ApplicationV2:class{}}}};
  registerWorldAutomationSettings({game,getMaintenance:()=>null});
 }finally{globalThis.foundry=old;}
 registerDualStrikeCriticalSettings(game);registerBattleCrySetting(game);
 return {game,definitions,menus,writes};
}
const rows=game=>worldAutomationGroups(game).flatMap(group=>group.rows);
const checked=game=>Object.fromEntries(rows(game).map(row=>[row.key,row.checked]));
const actor=(name,type,items,extra={})=>({id:name,name,type,items:new Map(items.map((item,i)=>[String(i),item])),_source:{items:[]},...extra});
const menuOf=f=>{const Menu=f.menus.get(id('worldAutomation')).type;return {Menu,menu:new Menu()};};
const render=async menu=>menu._renderHTML(await menu._prepareContext());
async function warnings(run){
 const old=globalThis.ui,shown=[];
 globalThis.ui={notifications:{warn:message=>shown.push(message)}};
 try{await run();}finally{globalThis.ui=old;}
 return shown;
}

test('the 本团自动化 menu lists every named TPA world setting and the flat settings list shows none of them',()=>{
 const {game,definitions,menus}=openWorld();
 const own=[...definitions].filter(([key])=>key.startsWith(MODULE_ID+'.'));
 assert.deepEqual(own.filter(([,setting])=>setting.config!==false).map(([key])=>key),[]);
 assert.deepEqual(rows(game).map(row=>id(row.key)).sort(),own.filter(([,setting])=>setting.name).map(([key])=>key).sort());
 assert.deepEqual([...menus.keys()],[id('worldAutomation'),id('worldMaintenance')]);
 assert.equal(menus.get(id('worldAutomation')).restricted,true);
 for(const row of rows(game))assert.match(row.hint,/^开启后：.*关闭：/,row.key);
});

test('checkboxes read the saved values and saving writes only the changed settings in their stored form',async()=>{
 const f=openWorld(new Map([[id('enableGlimpse'),false],[id('battleCryInitiativeProvider'),'table'],[id('dualStrikeSwordCompatibility'),'existing']]));
 const before=checked(f.game);
 assert.equal(before.enableGlimpse,false);assert.equal(before.battleCryInitiativeProvider,false);
 assert.equal(before.dualStrikeSwordCompatibility,true,'existing reads as on while Trigger Trove is not running');
 assert.equal(await saveWorldAutomation(f.game,before),false);assert.deepEqual(f.writes,[]);
 assert.equal(await saveWorldAutomation(f.game,{...before,configurationAutoApply:!before.configurationAutoApply}),false,'no reload for this one');
 assert.equal(await saveWorldAutomation(f.game,{...checked(f.game),enableGlimpse:true,battleCryInitiativeProvider:true,dualStrikeSwordCompatibility:false}),true);
 assert.deepEqual(f.writes,[['configurationAutoApply',!before.configurationAutoApply],['enableGlimpse',true],['dualStrikeSwordCompatibility','off'],['battleCryInitiativeProvider','auto']]);
});

test('holders are the characters whose items come from the feature source; a familiar counts for its master',async()=>{
 const lem=actor('Lem','character',[]);
 const f=openWorld(new Map(),[
  actor('Amiri','character',[{_stats:{compendiumSource:DESTRUCTIVE_BLOCK_SOURCE}}]),lem,
  actor('Pip','familiar',[{flags:{core:{sourceId:BARD_FAMILIAR_SOURCES.focus.replace('.Item.','.')}}}],{master:lem}),
  actor('Goblin','npc',[{sourceId:DESTRUCTIVE_BLOCK_SOURCE}]),
 ]);
 const holders=Object.fromEntries(rows(f.game).map(row=>[row.key,row.holders]));
 assert.deepEqual(holders.enableDestructiveBlock,['Amiri']);assert.deepEqual(holders.enableCharacterLinks,['Lem']);
 assert.deepEqual(holders.enableGlimpse,[]);assert.equal(holders.configurationAutoApply,null);
 const Menu=f.menus.get(id('worldAutomation')).type,menu=new Menu();
 const html=await menu._renderHTML(await menu._prepareContext());
 assert.ok(html.includes('本团持有人：Amiri')&&html.includes('本团没有人有这项能力')&&html.includes('<legend>盾牌与防御反应</legend>'));
 assert.match(html,/name="enableCharacterLinks" checked/);assert.match(html,/name="enableDestructiveBlock" >/);
 assert.doesNotMatch(html.replace(/<[^>]*>/g,''),/enable[A-Z]|configuration|battleCry|dualStrike|Compendium/);
 const reloads=[],old=globalThis.foundry;
 try{
  globalThis.foundry={applications:{settings:{SettingsConfig:{reloadConfirm:options=>reloads.push(options)}}}};
  await Menu.DEFAULT_OPTIONS.form.handler(null,null,{object:{...checked(f.game),enableCharacterLinks:false}});
  await Menu.DEFAULT_OPTIONS.form.handler(null,null,{object:checked(f.game)});
 }finally{globalThis.foundry=old;}
 assert.deepEqual(f.writes,[['enableCharacterLinks',false]]);assert.deepEqual(reloads,[{world:true}]);
});

function maintenanceWorld(){
 const opened=[],cleric=actor('牧师','character',[]);
 const fighter=actor('战士','character',[],{flags:{[MODULE_ID]:{autoRepairDisabled:true}}});
 const f=openWorld(new Map(),[cleric,fighter,actor('魔宠','familiar',[],{master:cleric}),actor('地精','npc',[])]);
 f.game.modules.set(MODULE_ID,{api:{capabilities:{mode:'full',dailies:true},inspectKeenEye:()=>({action:'none'}),
  open:async target=>{opened.push(target.name);if(target===fighter)fighter.flags={};}}});
 return {...f,opened};
}
const button=(html,name)=>html.match(new RegExp(`<button type="button" data-action="openMaintenance" data-actor-id="${name}">(.*?)</button>`))?.[1];

test('角色维护 lists the world\'s characters, the ones needing repair first and marked, and opens the chosen one\'s panel',async()=>{
 const f=maintenanceWorld(),{Menu,menu}=menuOf(f);
 const html=await render(menu);
 const section=html.match(/<fieldset class="tpa-character-maintenance">.*?<\/fieldset>/s)?.[0];
 assert.ok(section,'the GM sees the 角色维护 group');
 assert.match(section,/<legend>角色维护<\/legend><p class="hint">打开某个角色的维护面板：回滚数据修复、清除本模组效果、重置休息记录。<\/p>/);
 assert.deepEqual([...section.matchAll(/data-actor-id="([^"]+)"/g)].map(match=>match[1]),['战士','牧师'],'characters only, the one needing repair first');
 assert.equal(button(section,'战士'),'战士 <span class="tpa-maintenance-gap">有待修复</span>');
 assert.equal(button(section,'牧师'),'牧师');
 assert.doesNotMatch(section,/name=|type="submit"/,'the buttons stay out of the saved form');
 assert.ok(html.indexOf(section)>html.lastIndexOf('<legend>规则修正与提醒</legend>')&&html.indexOf(section)<html.indexOf('<footer'));
 const cleric={dataset:{actorId:'牧师'},innerHTML:'牧师'},fighter={dataset:{actorId:'战士'},innerHTML:button(section,'战士')};
 await Menu.DEFAULT_OPTIONS.actions.openMaintenance.call(menu,{},cleric);
 await Menu.DEFAULT_OPTIONS.actions.openMaintenance.call(menu,{},fighter);
 assert.deepEqual(f.opened,['牧师','战士']);
 assert.equal(cleric.innerHTML,'牧师');assert.equal(fighter.innerHTML,'战士','the mark follows what was fixed in the panel');
 assert.match(f.menus.get(id('worldAutomation')).hint,/各角色的维护面板/);
});

test('角色维护 is not shown to players, and a player who opens it anyway is refused',async()=>{
 const f=maintenanceWorld(),{Menu,menu}=menuOf(f);
 f.game.user={id:'player',isGM:false};
 const html=await render(menu);
 assert.doesNotMatch(html,/角色维护|openMaintenance/);assert.match(html,/<legend>盾牌与防御反应<\/legend>/);
 const shown=await warnings(()=>Menu.DEFAULT_OPTIONS.actions.openMaintenance.call(menu,{},{dataset:{actorId:'战士'},innerHTML:'战士'}));
 assert.deepEqual(shown,['只有 GM 能打开角色维护。']);assert.deepEqual(f.opened,[]);
});

test('a character deleted after the list was drawn is reported instead of opening someone else',async()=>{
 const f=maintenanceWorld(),{Menu,menu}=menuOf(f);
 await render(menu);f.game.actors.delete('牧师');
 const shown=await warnings(()=>Menu.DEFAULT_OPTIONS.actions.openMaintenance.call(menu,{},{dataset:{actorId:'牧师'},innerHTML:'牧师'}));
 assert.deepEqual(shown,['这个角色已经不在本世界了，请重新打开本窗口。']);assert.deepEqual(f.opened,[]);
});

test('a character whose maintenance check throws is still listed and marked, and the other rows are unaffected',async()=>{
 const f=maintenanceWorld(),{Menu,menu}=menuOf(f),broken=actor('法师','character',[]),failure=new TypeError('bad item data');
 Object.defineProperty(broken,'_source',{get(){throw failure;}});f.game.actors.set(broken.id,broken);
 const warned=[],warn=console.warn;console.warn=(...args)=>warned.push(args);
 let html;try{html=await render(menu);}finally{console.warn=warn;}
 const section=html.match(/<fieldset class="tpa-character-maintenance">.*?<\/fieldset>/s)?.[0];
 assert.deepEqual([...section.matchAll(/data-actor-id="([^"]+)"/g)].map(match=>match[1]),['战士','法师','牧师']);
 assert.equal(button(section,'法师'),'法师 <span class="tpa-maintenance-gap">无法检查</span>');
 assert.equal(button(section,'战士'),'战士 <span class="tpa-maintenance-gap">有待修复</span>');assert.equal(button(section,'牧师'),'牧师');
 assert.equal(warned.length,1);assert.ok(warned[0].includes(failure));
 const row={dataset:{actorId:'法师'},innerHTML:button(section,'法师')};
 console.warn=()=>{};
 try{await Menu.DEFAULT_OPTIONS.actions.openMaintenance.call(menu,{},row);}finally{console.warn=warn;}
 assert.deepEqual(f.opened,['法师']);assert.equal(row.innerHTML,'法师 <span class="tpa-maintenance-gap">无法检查</span>');
});

test('saving the checkboxes still writes only changed settings with 角色维护 on the page',async()=>{
 const f=maintenanceWorld(),{Menu,menu}=menuOf(f);
 await render(menu);
 const reloads=[],old=globalThis.foundry;
 try{
  globalThis.foundry={applications:{settings:{SettingsConfig:{reloadConfirm:options=>reloads.push(options)}}}};
  await Menu.DEFAULT_OPTIONS.form.handler(null,null,{object:checked(f.game)});
  await Menu.DEFAULT_OPTIONS.form.handler(null,null,{object:{...checked(f.game),configurationAutoApply:!checked(f.game).configurationAutoApply}});
 }finally{globalThis.foundry=old;}
 assert.deepEqual(f.writes.map(([key])=>key),['configurationAutoApply']);assert.deepEqual(reloads,[]);assert.deepEqual(f.opened,[]);
});
