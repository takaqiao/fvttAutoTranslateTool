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
const actor=(name,type,items,extra={})=>({id:name,name,type,items:new Map(items.map((item,i)=>[String(i),item])),...extra});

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
