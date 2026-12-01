import {test} from 'node:test';
import assert from 'node:assert/strict';
import {wardCapacity} from '../../scripts/exploration/capabilities.mjs';
test('Ward Medic capacity follows Medicine rank',()=>{
  assert.equal(wardCapacity({wardMedic:false,medicineRank:4}),1);
  assert.deepEqual([1,2,3,4].map(medicineRank=>wardCapacity({wardMedic:true,medicineRank})),[1,2,4,8]);
});
