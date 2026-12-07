import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import {createHash} from 'node:crypto';

// Writes the DsN 6.4.6 queue and chat fixtures from the released dice-so-nice directory.
const root=process.argv[2];
if(!root)throw new Error('Usage: node scripts/build-dsn-646-test-fixture.mjs /path/to/modules/dice-so-nice');
const directory=new URL('../tests/fixtures/',import.meta.url);
const read=name=>JSON.parse(fs.readFileSync(new URL(name,directory),'utf8'));
const write=(name,value)=>fs.writeFileSync(new URL(name,directory),JSON.stringify(value,null,2)+'\n');
const sha=text=>createHash('sha256').update(text).digest('hex');
const pins={'main.js':{bytes:1969558,sha256:'33d71575c4a25cf811e31dbe25ea38f3e8316d289b2aceb5deb724983221b108'},
  'module.json':{bytes:4407,sha256:'349b0ac61609824ae703cc2c5f566fee98a1aea460e549dde8f1e612db40c05a'}};
function source(file){
  const bytes=fs.readFileSync(path.join(root,file)),pin=pins[file];
  if(bytes.length!==pin.bytes||sha(bytes)!==pin.sha256)throw new Error('Not the DsN 6.4.6 release file: '+file);
  return bytes.toString('utf8');
}
const bundle=source('main.js'),manifestText=source('module.json'),manifest=JSON.parse(manifestText);
if(manifest.id!=='dice-so-nice'||manifest.version!=='6.4.6')throw new Error('Unexpected manifest');

function classSource(name){
  const start=bundle.indexOf('class '+name+'{');
  if(start<0)throw new Error('Missing class: '+name);
  let depth=0,quote=null;
  for(let i=bundle.indexOf('{',start);i<bundle.length;i++){
    const char=bundle[i];
    if(quote){if(char==='\\')i++;else if(char===quote)quote=null;continue;}
    if(char==='"'||char==="'"||char==='`'){quote=char;continue;}
    if(char==='{')depth++;
    if(char==='}'&&--depth===0)return bundle.slice(start,i+1);
  }
  throw new Error('Unclosed class: '+name);
}
const text=fn=>Function.prototype.toString.call(fn);

const queue={queue:classSource('AnimationQueue'),accumulator:classSource('Accumulator'),
  boxClass:classSource('DiceBox'),engineClass:classSource('ThrowEngine')};
const context=vm.createContext({game:{settings:{get:()=>false}},DsnSettings:{isEnabled:()=>true}});
const classes=vm.runInContext(`(()=>{${queue.accumulator};${queue.queue};${queue.boxClass};${queue.engineClass};${classSource('ThrowPipeline')};return {AnimationQueue,DiceBox,ThrowEngine,ThrowPipeline};})()`,context);
const methods={boxStart:classes.DiceBox.prototype.startUnifiedBatch,engineStart:classes.ThrowEngine.prototype.startUnifiedBatch,
  boxAnimate:classes.DiceBox.prototype.animateThrow,engineComplete:classes.ThrowEngine.prototype.handlePersistentThrowCompletion,
  engineEffects:classes.ThrowEngine.prototype.handleSpecialEffectsInit,engineFinished:classes.ThrowEngine.prototype.throwFinished,
  engineResult:classes.ThrowEngine.prototype.fireResultEvents};
for(const[key,fn]of Object.entries(methods))queue[key]=text(fn);
queue.hashes=Object.fromEntries(Object.entries(queue).map(([key,value])=>[key,sha(value)]));
queue.hashes.onEnd=sha(text(new classes.AnimationQueue({}).nextAnimation._onEnd));
queue.hashes.attach=sha(text(classes.AnimationQueue.prototype.attach));
queue.completionConsumers={...read('dsn-queue-6.4.4-native.json').completionConsumers};
for(const[key,value]of Object.entries(queue.completionConsumers)){
  if(!queue.boxAnimate.includes(value))throw new Error('Changed completion consumer: '+key);
  queue.hashes[key]=sha(value);
}

const pipeline=classes.ThrowPipeline.prototype;
const chat={methods:Object.fromEntries(['renderRolls','showForRoll','show','_revealMessage','animateRolls','_showRollList','_holdRoll']
  .map(key=>[key,text(pipeline[key])])),rollRules:classSource('RollRules')};

const fragments=value=>Object.fromEntries(Object.entries(value).filter(([,item])=>typeof item==='string').map(([key,item])=>{
  const start=bundle.indexOf(item);
  if(start<0)throw new Error('Fragment missing from bundle: '+key);
  return [key,{start,end:start+item.length,sha256:sha(item)}];
}));
const provenance={module:manifest.id,version:manifest.version,file:'main.js',sha256:pins['main.js'].sha256,bytes:pins['main.js'].bytes,
  manifest:{file:'module.json',...pins['module.json']},
  extraction:'Exact excerpts from the released 6.4.6 main.js; bundle hashes are provenance only.'};
queue.provenance={...provenance,fragments:fragments(queue)};
chat.provenance={...provenance,fragments:{...fragments(chat.methods),rollRules:fragments({rollRules:chat.rollRules}).rollRules}};
write('dsn-queue-6.4.6-native.json',queue);
write('dsn-chat-6.4.6-native.json',chat);
console.log('Wrote DsN 6.4.6 queue and chat fixtures.');
