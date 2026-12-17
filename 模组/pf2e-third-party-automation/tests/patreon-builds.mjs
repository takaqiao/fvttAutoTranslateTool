import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';

// Patreon builds the Hunt Prey and rule-sync tests were checked against, with
// the minified names syncRulesFn closes over (rules getter, version getter,
// module id, the two setting keys, rebuild) and the rule version it writes.
// Any other build fails here until its pins and names are added.
// Patreon 3.2.34 shipped new rules with the same script as 3.2.33.
const script3233={index:'9f28c9155ac1c5e1b244dd43a7d391b7e7580cd7d772d5d665c64511254dcfed',sync:'Ca',scope:['De','Ht','u','B','ye','Dt']};
const BUILDS=[
 {version:'3.2.32',index:'74961f3f5fa2e75b7a84367fbe9be4634c9f861f4c5ffccef58da68ea1b97523',config:'8e6bfd8f36e34b6849719d7547733168d3c805362b12e6138558eb845ebf4c94',sync:'Sa',scope:['Fe','xt','u','B','ye','Ft'],ruleVersion:212},
 {version:'3.2.33',...script3233,config:'2458f80e87cd56387de638c01a823a03cdde2a39cc3e15651ce8613aec464659',ruleVersion:213},
 {version:'3.2.34',...script3233,config:'e7db3fd970a0fcca23bdcc70306253040e6c4a62bdf8ecae6e019e4437c4a63b',ruleVersion:214},
];
const sha256=bytes=>createHash('sha256').update(bytes).digest('hex');

export function loadPatreonBuild(root){
 const index=readFileSync(`${root}/src/index.js`),config=readFileSync(`${root}/rules/config.json`);
 const scriptHash=sha256(index),configHash=sha256(config);
 const build=BUILDS.find(entry=>entry.index===scriptHash&&entry.config===configHash);
 if(!build)throw Error(`Unchecked Patreon build at ${root} (src/index.js ${scriptHash}, rules/config.json ${configHash})`);
 return {...build,source:index.toString('utf8'),config:JSON.parse(config.toString('utf8'))};
}
