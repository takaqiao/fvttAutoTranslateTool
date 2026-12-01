import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,readdirSync} from 'node:fs';
import * as world from '../scripts/world-gates.mjs';
import {MODULE_ID} from '../scripts/rules.mjs';
const gates=Object.fromEntries(Object.entries(world).filter(([name])=>name.endsWith('_WORLDS')));

const teams=['avvvvvv','-','sog','sog-2','pnvfcgjbf2cjp7gz','avecnu','team-automation-qa2'],fortress='ujx5r8oipw7ercdr';
const shieldGates=['DESTRUCTIVE_BLOCK_WORLDS','RUNE_TRANSFER_WORLDS','NATIVE_IWR_STATUS_WORLDS','SHIELD_BLOCK_WORLDS'];

test('ECNU shares every shield-chain gate with the other audited teams',()=>{
 for(const name of ['DESTRUCTIVE_BLOCK_WORLDS','RUNE_TRANSFER_WORLDS','NATIVE_IWR_STATUS_WORLDS'])assert.deepEqual([...gates[name]].sort(),[...teams].sort(),name);
 for(const name of ['SHIELD_BLOCK_WORLDS'])assert.deepEqual([...gates[name]].sort(),[...teams,fortress].sort(),name);
});

test('AV group one joins the shield chain and no campaign-specific feature',()=>{
 for(const [name,gate] of Object.entries(gates))assert.equal(gate.has('avvvvvv'),shieldGates.includes(name),name);
});

test('SoG groups differ only in Force Barrage for group one and Sunlit Dawn for group two',()=>{
 for(const [name,gate] of Object.entries(gates)){
  if(name==='FORCE_BARRAGE_WORLDS'){
   assert.equal(gate.has('sog'),true);
   assert.equal(gate.has('sog-2'),false);
  }else if(name==='SUNLIT_DAWN_WORLDS'){
   assert.equal(gate.has('sog'),false);
   assert.equal(gate.has('sog-2'),true);
  }else assert.equal(gate.has('sog-2'),gate.has('sog'),name);
 }
});

test('fortress and pilgrim features stay limited to their own worlds',()=>{
 for(const name of ['DEFENSIVE_ADVANCE_WORLDS','DESPERATE_PRAYER_WORLDS','ELECTRICITY_SETTLEMENT_WORLDS','SPIRITUAL_SCAR_WORLDS'])assert.deepEqual([...gates[name]],[fortress],name);
 assert.deepEqual([...gates.GLIMPSE_WORLDS].sort(),[fortress,'team-automation-qa2'].sort());
 assert.deepEqual([...gates.SOG_PILGRIM_WORLDS].sort(),['sog','sog-2','sog-pilgrim-qa'].sort());
});

test('Sunlit Dawn starts only in sog-2 and Contingent Shroud only in cotct',()=>{
 assert.deepEqual([...gates.SUNLIT_DAWN_WORLDS],['sog-2']);
 assert.deepEqual([...gates.CONTINGENT_SHROUD_WORLDS],['cotct']);
 for(const [name,gate] of Object.entries(gates))if(name!=='CONTINGENT_SHROUD_WORLDS')assert.equal(gate.has('cotct'),false,name);
});

test('world ids are written only in world-gates.mjs',()=>{
 const root=new URL('../scripts/',import.meta.url),ids=[...new Set(Object.values(gates).flatMap(gate=>[...gate]))].filter(id=>id!=='-');
 assert.ok(ids.includes('avecnu')&&ids.includes(fortress));
 for(const file of readdirSync(root,{recursive:true}).filter(file=>file.endsWith('.mjs')&&file!=='world-gates.mjs')){
  const source=readFileSync(new URL(file.replaceAll('\\','/'),root),'utf8');
  for(const id of ids)assert.equal(source.includes(`'${id}'`)||source.includes(`"${id}"`),false,`${file} hard-codes ${id}`);
 }
});

test('every exported gate is a set of world ids',()=>{
 for(const [name,gate] of Object.entries(gates)){assert.ok(gate instanceof Set,name);for(const id of gate)assert.equal(typeof id,'string',name);}
});

test('bob-2 enables only its approved existing providers',()=>{
 for(const name of ['FORTRESS_RULE_COMPAT_WORLDS','ROARING_APPLAUSE_WORLDS'])assert.deepEqual([...gates[name]].sort(),[fortress,'bob-2'].sort(),name);
 assert.deepEqual([...gates.FORCE_BARRAGE_WORLDS].sort(),[fortress,'bob-2','sog','avecnu'].sort());
 assert.deepEqual([...gates.BOB2_AUTOMATION_WORLDS],['bob-2']);
 for(const [name,gate] of Object.entries(gates))if(!['BOB2_AUTOMATION_WORLDS','COMMUNAL_HEALING_WORLDS','FORCE_BARRAGE_WORLDS','FORTRESS_RULE_COMPAT_WORLDS','ROARING_APPLAUSE_WORLDS'].includes(name))assert.equal(gate.has('bob-2'),false,name);
});

const links='enableCharacterLinks',communal='enableCommunalHealing';
function openWorld(id,saved,role='gm'){
 const definitions=new Map(),ready=[],writes=[];
 const game={world:{id},system:{id:'pf2e'},ready:false,user:{id:role,isGM:role!=='player',hasPermission:key=>key==='SETTINGS_MODIFY'&&['gm','second-gm'].includes(role)},users:{activeGM:{id:role==='assistant'?role:'gm'}},
  settings:{
   settings:definitions,
   register(module,key,data){definitions.set(module+'.'+key,data);},
   get(module,key,{document=false}={}){
    const def=definitions.get(module+'.'+key);assert.ok(def,'Read before registration: '+key);
    const doc={_id:saved.has(key)?key:null,value:saved.get(key)??def.default};
    return document?doc:doc.value;
   },
   async set(module,key,value){
    assert.equal(game.ready,true);assert.equal(role,'gm');
    writes.push(key);saved.set(key,value);definitions.get(module+'.'+key).onChange?.(value);
   },
  },
 };
 const Hooks={once(event,callback){assert.equal(event,'ready');ready.push(callback);}};
 world.registerWorldFeatureSettings(game,Hooks);
 const value=()=>world.worldFeatureEnabled(game,world.COMMUNAL_HEALING_WORLDS);
 return {game,value,writes,definitions,async start(){game.ready=true;for(const callback of ready)await callback();}};
}
for(const [id,legacy,expected] of [['bob-2',undefined,true],['sog',undefined,false],['new-campaign',undefined,true],['bob-2',false,false],['sog',true,true],['new-campaign',false,false]])test(`communal healing keeps the first character-links value across reload: ${id}, ${legacy}`,async()=>{
 const saved=new Map(legacy===undefined?[]:[[links,legacy]]);
 const f=openWorld(id,saved),setting=f.definitions.get(MODULE_ID+'.'+communal);
 assert.ok(setting);assert.equal(setting.scope,'world');assert.equal(setting.config,false);assert.equal(setting.type,Boolean);
 assert.equal(f.value(),expected);assert.deepEqual(f.writes,[]);
 await f.start();assert.deepEqual(f.writes,[communal]);
 await f.game.settings.set(MODULE_ID,links,!expected);assert.equal(f.value(),expected);
 const reload=openWorld(id,saved);await reload.start();
 assert.equal(reload.value(),expected);assert.deepEqual(reload.writes,[]);
 await reload.game.settings.set(MODULE_ID,communal,!expected);assert.equal(reload.value(),!expected);
 await reload.game.settings.set(MODULE_ID,links,expected);assert.equal(reload.value(),!expected);
});
for(const own of [false,true])test(`an existing communal setting wins on first registration: ${own}`,async()=>{
 const f=openWorld('bob-2',new Map([[links,!own],[communal,own]]));await f.start();
 assert.deepEqual(f.writes,[]);assert.equal(f.value(),own);
});
test('a stored spell preference still wins over the world default',()=>{
 for(const id of ['new-campaign','bob-2',fortress,'avecnu','sog']){
  const existing=openWorld(id,new Map([['enableForceBarrage',false]]));
  assert.equal(world.worldFeatureEnabled(existing.game,world.FORCE_BARRAGE_WORLDS),false,id);
 }
});
for(const role of ['player','second-gm','assistant'])test(`${role} inherits the setting while only the active GM with settings permission saves it`,async()=>{
 const saved=new Map([[links,true]]),client=openWorld('sog',saved,role);await client.start();
 assert.equal(client.value(),true);assert.deepEqual(client.writes,[]);assert.equal(saved.has(communal),false);
 const gm=openWorld('sog',saved);await gm.start();assert.equal(saved.get(communal),true);
});
