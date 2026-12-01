import {test} from 'node:test';
import assert from 'node:assert/strict';
import {FORCE_BARRAGE_SOURCE,assessForceBarrageCard,validateForceBarrageTargets,validateForceBarrageAllocation,getMissileCount,distributeMissiles} from '../scripts/force-barrage-rules.mjs';
import {FORCE_BARRAGE_WORLDS} from '../scripts/world-gates.mjs';

const CAST='origin:action:slug:cast-a-spell';
function fixture(){
 const actor={id:'a',uuid:'Actor.a',type:'character',items:new Map()};
 const entry={id:'e',uuid:'Actor.a.Item.e',type:'spellcastingEntry',actor,isSpontaneous:true,system:{prepared:{value:'spontaneous'},tradition:{value:'occult'}}};
 const item={id:'s',uuid:'Actor.a.Item.s',type:'spell',rank:1,sourceId:FORCE_BARRAGE_SOURCE,actor,flags:{},system:{location:{value:'e',signature:true},level:{value:1},rules:[],overlays:{},traits:{value:['concentrate','force','manipulate']},time:{value:'1 to 3'},range:{value:'120 feet'},area:null,duration:{value:'',sustained:false},damage:{0:{applyMod:false,category:null,formula:'1d4+1',kinds:['damage'],materials:[],type:'force'}}}};
 actor.items.set('s',item);actor.items.set('e',entry);
 const message={actor,blind:false,whisper:[],flags:{pf2e:{origin:{uuid:item.uuid,actor:actor.uuid,type:'spell',castRank:3,rollOptions:['origin:item:slug:force-barrage',CAST]},casting:{id:'e',tradition:'occult'}}}};
 const scene={id:'sc',uuid:'Scene.sc',grid:{type:1,units:'ft',distance:5},tokens:new Map()};
 const token={id:'src',uuid:'Scene.sc.Token.src',documentName:'Token',parent:scene,actor,hidden:false,object:{center:{x:0,y:0},distanceTo:()=>120,checkCollision:()=>false}};scene.tokens.set(token.id,token);
 const target={id:'tar',uuid:'Scene.sc.Token.tar',documentName:'Token',parent:scene,actor:{type:'npc',isDead:false,hasCondition:()=>false},hidden:false,object:{center:{x:500,y:0}}};scene.tokens.set(target.id,target);
 const game={world:{id:'ujx5r8oipw7ercdr'},system:{id:'pf2e',version:'8.7.2'},scenes:new Map([['sc',scene]])};
 token.elevation=0;target.elevation=0;
 return {game,actor,item,entry,message,token,targets:[target]};
}

for(const version of ['8.6.0','8.7.2','9.0.0'])test(`Force Barrage cast cards are admitted on PF2e ${version}`,()=>{
 const f=fixture();f.game.system.version=version;assert.equal(assessForceBarrageCard(f).eligible,true);
 f.game.system.id='other';assert.equal(assessForceBarrageCard(f).eligible,false);
});
test('a public spontaneous cast card is admitted at the rank written on the card',()=>{
 const f=fixture(),result=assessForceBarrageCard(f);
 assert.equal(result.eligible,true);assert.equal(result.rank,3);assert.equal(result.base,f.item);assert.equal(result.entry,f.entry);assert.equal(result.actor,f.actor);
 assert.equal(validateForceBarrageTargets(f).length,1);
});
test('cards that are not an actual cast of this spell stay native',()=>{
 const changes=[
  f=>f.message.flags.pf2e.origin.rollOptions=['origin:item:slug:force-barrage'],
  f=>f.item.sourceId='same-name-copy',
  f=>f.game.world.id='cotct',
  f=>f.actor.type='npc',
  f=>f.actor.isToken=true,
  f=>f.message.flags.pf2e.origin.actor='Actor.other',
  f=>f.message.flags.pf2e.origin.uuid='Actor.a.Item.wand',
  f=>delete f.message.flags.pf2e.origin,
 ];
 for(const mutate of changes){const f=fixture();mutate(f);assert.deepEqual(assessForceBarrageCard(f),{handled:false,eligible:false});}
});
test('entry, rank, overlay, data or privacy uncertainty keeps the native damage button',()=>{
 const changes=[
  f=>f.entry.isSpontaneous=false,
  f=>f.item.system.location.value='book',
  f=>f.message.flags.pf2e.casting.id='other-entry',
  f=>f.message.flags.pf2e.casting.embeddedSpell={},
  f=>f.item.system.location.signature=false,
  f=>f.message.flags.pf2e.origin.castRank=11,
  f=>f.item.system.damage[0].formula='2d4+1',
  f=>f.item.system.rules.push({key:'DamageDice'}),
  f=>f.message.flags.pf2e.origin.variant={overlays:['x']},
  f=>f.item.flags['pf2e-toolbelt']={actionable:{linked:'Macro.x'}},
  f=>f.message.whisper=['gm'],
  f=>f.message.blind=true,
 ];
 for(const mutate of changes){const f=fixture();mutate(f);const result=assessForceBarrageCard(f);assert.equal(result.handled,true);assert.equal(result.eligible,false);assert.equal(typeof result.reason,'string');}
});
test('prepared slots, spellbook-only spells and a wand cast keep their native damage path',()=>{
 for(const mutate of [f=>{f.entry.system.prepared.value='prepared';f.entry.isSpontaneous=false},f=>{f.item.system.location.value='book'},f=>{f.message.flags.pf2e.casting={id:'wand-entry',embeddedSpell:{}}}]){
  const f=fixture();mutate(f);assert.equal(assessForceBarrageCard(f).eligible,false);
 }
});
for(const signature of [false,undefined])test(`a non-signature card splits only at the learned rank (${signature})`,()=>{
 const f=fixture();f.item.system.location.signature=signature;
 f.message.flags.pf2e.origin.castRank=1;assert.equal(assessForceBarrageCard(f).eligible,true);
 for(const rank of [2,3]){f.message.flags.pf2e.origin.castRank=rank;assert.equal(assessForceBarrageCard(f).eligible,false);}
 f.item.rank=3;f.item.system.location.heightenedLevel=3;
 f.message.flags.pf2e.origin.castRank=1;assert.equal(assessForceBarrageCard(f).eligible,false);
 f.message.flags.pf2e.origin.castRank=3;assert.equal(assessForceBarrageCard(f).eligible,true);
});
test('every spontaneous tradition and every signature rank is admitted, and the setting hint names no tradition',()=>{
 for(const tradition of ['arcane','divine','occult','primal'])for(const rank of [1,3,4,10]){
  const f=fixture();f.entry.system.tradition.value=tradition;f.message.flags.pf2e.casting.tradition=tradition;f.message.flags.pf2e.origin.castRank=rank;
  assert.equal(assessForceBarrageCard(f).eligible,true,tradition+' '+rank);
 }
 // pf2_cn trait labels for the four traditions.
 assert.doesNotMatch(FORCE_BARRAGE_WORLDS.hint,/奥术|神术|异能|原能/);
 assert.match(FORCE_BARRAGE_WORLDS.hint,/^开启后：.*「分弹」按钮/);
 assert.match(FORCE_BARRAGE_WORLDS.hint,/Workbench 的独立分弹宏.*扣.*法术位/);
});
test('original scene, source and creature identity still bind each allocation',()=>{
 for(const mutate of [f=>f.token.actor={},f=>f.token.documentName='Actor',f=>f.targets[0].actor.type='loot',f=>f.targets[0].parent={...f.token.parent},f=>f.token.parent.tokens.delete('tar'),f=>f.token.parent.tokens.delete('src'),f=>f.game.scenes.clear(),f=>f.targets.push(f.targets[0]),f=>f.targets.length=0]){
  const f=fixture();mutate(f);assert.throws(()=>validateForceBarrageTargets(f));
 }
});
test('target settlement leaves visibility, range, elevation and grid adjudication to the table',()=>{
 const f=fixture();
 f.actor.canSee=false;f.token.hidden=true;f.targets[0].hidden=true;f.targets[0].actor.isDead=true;
 f.token.parent.grid={type:2,units:'m'};f.targets[0].elevation=30;f.targets[0].level='upstairs';
 const forbidden=()=>{throw Error('spatial or condition probe must not run')};
 f.actor.hasCondition=forbidden;f.targets[0].actor.hasCondition=forbidden;
 f.token.object.distanceTo=forbidden;f.token.object.checkCollision=forbidden;
 assert.deepEqual(validateForceBarrageTargets(f),f.targets);
 f.token.object=null;f.targets[0].object=null;
 assert.deepEqual(validateForceBarrageTargets(f),f.targets,'Document-bound allocation works without either client rendering the token');
});
test('missile counts use spell rank and spent actions',()=>{
 for(const [rank,perAction] of [[1,1],[2,1],[3,2],[4,2],[5,3],[9,5],[10,5]])for(const actions of [1,2,3])assert.equal(getMissileCount({rank,actions}),perAction*actions);
 for(const invalid of [0,11,NaN,1.5,'2']){assert.throws(()=>getMissileCount({rank:invalid,actions:1}));assert.throws(()=>getMissileCount({rank:1,actions:invalid}));}
 assert.throws(()=>getMissileCount({rank:1,actions:4}));
});
test('missiles are dealt one at a time in target selection order',()=>{
 assert.deepEqual(distributeMissiles(1,1),[1]);
 assert.deepEqual(distributeMissiles(2,3),[1,1,0]);
 assert.deepEqual(distributeMissiles(3,2),[2,1]);
 assert.deepEqual(distributeMissiles(6,3),[2,2,2]);
 assert.deepEqual(distributeMissiles(15,4),[4,4,4,3]);
});
test('allocation takes upstream missile count and refuses any unsafe numeric or target input',()=>{
 const targets=[{uuid:'Scene.s.Token.a'},{uuid:'Scene.s.Token.b'}];
 const good=[{targetUuid:targets[0].uuid,count:0},{targetUuid:targets[1].uuid,count:6}];
 assert.deepEqual(validateForceBarrageAllocation({targets,allocations:good,missiles:6}),good);
 for(const count of [NaN,Infinity,-1,1.5,'6',Number.MAX_SAFE_INTEGER+1])assert.throws(()=>validateForceBarrageAllocation({targets,allocations:[good[0],{...good[1],count}],missiles:6}));
 for(const allocations of [[good[1]],[good[0],good[0]],[good[0],{targetUuid:'Scene.s.Token.c',count:6}],[{...good[0],count:0},{...good[1],count:0}]])assert.throws(()=>validateForceBarrageAllocation({targets,allocations,missiles:6}));
});
