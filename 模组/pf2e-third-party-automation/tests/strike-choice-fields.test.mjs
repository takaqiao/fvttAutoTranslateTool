import test from 'node:test';
import assert from 'node:assert/strict';
import {attackMaps,attackNumberField,attackNumberLabel,followWeaponMaps,maneuverMaps,strikeAttackMaps} from '../scripts/strike-choice-fields.mjs';

const strike=(totalModifier,penalties)=>({totalModifier,variants:penalties.map(penalty=>({penalty,roll:async()=>null}))});

test('before the weapon is known, the attack numbers name both the usual and the agile penalty',()=>{
 assert.equal(attackNumberLabel,'本回合第几次攻击');
 assert.deepEqual(attackMaps,[{value:'0',label:'第 1 次（无减值）'},{value:'1',label:'第 2 次（MAP -5，灵巧 -4）'},{value:'2',label:'第 3 次及以后（MAP -10，灵巧 -8）'}]);
 assert.deepEqual(maneuverMaps,[{value:'0',label:'第 1 次（无减值）'},{value:'1',label:'第 2 次（MAP -5）'},{value:'2',label:'第 3 次及以后（MAP -10）'}]);
});

test('a known Strike shows its own penalty and total, as its sheet buttons do',()=>{
 assert.deepEqual(strikeAttackMaps(strike(22,[0,-5,-10])),[{value:'0',label:'第 1 次（+22）'},{value:'1',label:'第 2 次（MAP -5，+17）'},{value:'2',label:'第 3 次及以后（MAP -10，+12）'}]);
 assert.deepEqual(strikeAttackMaps(strike(15,[0,-4,-8])).map(m=>m.label),['第 1 次（+15）','第 2 次（MAP -4，+11）','第 3 次及以后（MAP -8，+7）'],'agile');
 // PF2e already folds a MultipleAttackPenalty rule element into the variant's penalty.
 assert.deepEqual(strikeAttackMaps(strike(15,[0,-2,-4])).map(m=>m.label),['第 1 次（+15）','第 2 次（MAP -2，+13）','第 3 次及以后（MAP -4，+11）'],'rule element');
 assert.deepEqual(strikeAttackMaps(strike(3,[0,-5,-10])).map(m=>m.label),['第 1 次（+3）','第 2 次（MAP -5，-2）','第 3 次及以后（MAP -10，-7）']);
 assert.deepEqual(strikeAttackMaps(strike(8,[0])),[{value:'0',label:'第 1 次（+8）'}],'a Strike not subject to MAP');
});

test('the attack-number field starts on the first weapon and falls back to the generic numbers',()=>{
 const maps=strikeAttackMaps(strike(22,[0,-5,-10]));
 assert.match(attackNumberField([{value:'a',label:'A',maps}]),/<label>本回合第几次攻击<select name="map"><option value="0">第 1 次（\+22）<\/option><option value="1">第 2 次（MAP -5，\+17）<\/option>/);
 assert.match(attackNumberField([{value:'a',label:'A'}]),/第 2 次（MAP -5，灵巧 -4）/);
 assert.match(attackNumberField([]),/第 3 次及以后（MAP -10，灵巧 -8）/);
});

function form(slots){
 const weapon={value:'sword',addEventListener(type,fn){assert.equal(type,'change');this.change=fn;}};
 const labels=Array.from({length:slots},()=>({textContent:''}));
 const queries=[];
 return {weapon,labels,queries,root:{querySelector:selector=>{queries.push(selector);return selector==='select[name="weapon"]'?weapon:null;},querySelectorAll:selector=>{queries.push(selector);return labels;}}};
}

test('picking another weapon relabels the attack numbers with that weapon’s own numbers',()=>{
 const sword=strikeAttackMaps(strike(16,[0,-5,-10])),dagger=strikeAttackMaps(strike(17,[0,-4,-8]));
 const f=form(3);
 followWeaponMaps(f.root,[{value:'sword',maps:sword},{value:'dagger',maps:dagger},{value:'other'}]);
 f.weapon.value='dagger';f.weapon.change();
 assert.deepEqual(f.labels.map(l=>l.textContent),['第 1 次（+17）','第 2 次（MAP -4，+13）','第 3 次及以后（MAP -8，+9）']);
 f.weapon.value='other';f.weapon.change();
 assert.deepEqual(f.labels.map(l=>l.textContent),attackMaps.map(m=>m.label));
 f.weapon.value='sword';f.weapon.change();
 assert.deepEqual(f.labels.map(l=>l.textContent),sword.map(m=>m.label));
 for(const weapons of [[{value:'sword',maps:sword}],[{value:'a'},{value:'b'}]]){
  const g=form(3);followWeaponMaps(g.root,weapons);assert.deepEqual(g.queries,[],'one weapon, or no numbers to show, needs no listener');
 }
});
