import test from 'node:test';
import assert from 'node:assert/strict';
import {electricityBasicSettlementEnabled} from '../scripts/eldamon-electricity.mjs';
import {fortressRuleCompatibilityEnabled} from '../scripts/fortress-rule-compat.mjs';
import {loadSalubriousWorkbench} from '../scripts/salubrious-message-privacy.mjs';

function gameFor(version){
 return {world:{id:'ujx5r8oipw7ercdr'},system:{id:'pf2e',version},release:{generation:14},modules:new Map([
  ['battlezoo-eldamon-pf2e',{active:true}],['xdy-pf2e-workbench',{active:true,version:'installed'}],['patreon-v3',{active:true,version:'installed'}],
 ]),PF2eWorkbench:{refocus(){}},pf2e:{Check:{}}};
}

for(const version of ['8.5.1','8.6.0','9.0.0'])test(`world repair and native Refocus interface remain available on PF2e ${version}`,async()=>{
 const game=gameFor(version);
 assert.equal(electricityBasicSettlementEnabled(game),true);
 assert.equal(fortressRuleCompatibilityEnabled(game),true);
 assert.equal((await loadSalubriousWorkbench({game})).ready,true);
 game.system.id='other';
 assert.equal(electricityBasicSettlementEnabled(game),false);
 assert.equal(fortressRuleCompatibilityEnabled(game),false);
 assert.equal((await loadSalubriousWorkbench({game})).ready,false);
});

test('Refocus still requires the installed callable interface and active dependency',async()=>{
 for(const change of [game=>delete game.PF2eWorkbench.refocus,game=>game.modules.get('xdy-pf2e-workbench').active=false]){
  const game=gameFor('8.6.0');change(game);assert.equal((await loadSalubriousWorkbench({game})).ready,false);
 }
});
