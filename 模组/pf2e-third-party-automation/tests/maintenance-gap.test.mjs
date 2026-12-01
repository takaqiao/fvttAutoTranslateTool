import test from 'node:test';
import assert from 'node:assert/strict';
import {MODULE_ID,SOURCES} from '../scripts/rules.mjs';
import {hasMaintenanceGap} from '../scripts/maintenance-gap.mjs';

const actor=({items=[],flags={},source=[]}={})=>({items:new Map(items.map((item,i)=>[String(i),item])),flags:{[MODULE_ID]:flags},_source:{items:source}});
const voidWarp=formula=>({_id:'warp',type:'spell',_stats:{compendiumSource:'Compendium.pf2e-team-plus-magic.items.Item.g2xM25qb607keJxw'},
 system:{overlays:{np6AuFc56zRKjwBM:{system:{damage:{XoyXJJytPkTqPW6c:{formula}}}}}}});

test('第三方维护 counts as needed only for something the GM fixes or settles in the panel',()=>{
 const api={capabilities:{mode:'full',dailies:true},inspectKeenEye:()=>({action:'none'})};
 assert.equal(hasMaintenanceGap(actor({source:[voidWarp('2d4')]}),api),false);
 assert.equal(hasMaintenanceGap(actor({source:[voidWarp('1d4')]}),api),true);
 assert.equal(hasMaintenanceGap(actor({flags:{autoRepairDisabled:true}}),api),true);
 assert.equal(hasMaintenanceGap(actor(),{...api,inspectKeenEye:()=>({action:'repair'})}),true);
 assert.equal(hasMaintenanceGap(actor({flags:{partialRest:{status:'applied',night:{status:'review'}}}}),api),true);
 assert.equal(hasMaintenanceGap(actor({flags:{cyclePending:{reactionId:'r',status:'claimed'}}}),api),true);
 assert.equal(hasMaintenanceGap(actor({flags:{cyclePending:{reactionId:'r',status:'settled'}}}),api),false);
 const legend=actor({items:[{sourceId:SOURCES.legend}]});
 assert.equal(hasMaintenanceGap(legend,api),false,'Dailies prepares it');
 assert.equal(hasMaintenanceGap(legend,{capabilities:{mode:'local',features:{dailies:false}}}),true);
});
