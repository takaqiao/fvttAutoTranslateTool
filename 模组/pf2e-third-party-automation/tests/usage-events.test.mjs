import test from 'node:test';
import assert from 'node:assert/strict';
import {MODULE_ID,SOURCES} from '../scripts/rules.mjs';
import {ChoiceCancelled} from '../scripts/errors.mjs';
let usage={};try{usage=await import('../scripts/usage-events.mjs')}catch(e){if(e.code!=='ERR_MODULE_NOT_FOUND')throw e;}
const fn=name=>{assert.equal(typeof usage[name],'function',`${name} is implemented`);return usage[name]};
const actor={id:'actor',uuid:'Actor.actor',type:'character',testUserPermission:u=>u.id==='player'};
const item=(key='breath')=>({id:'item',uuid:'Actor.actor.Item.item',type:'feat',actor,sourceId:SOURCES[key],system:{frequency:{value:1,max:1}}});
const message=()=>({id:'message',author:{id:'player'},speaker:{actor:'actor'},flags:{pf2e:{origin:{uuid:'Actor.actor.Item.item',actor:'Actor.actor',type:'feat',rollOptions:[]}}},rolls:[]});

test('routes exact original feature cards, including ordinary send to chat',()=>{
 for(const [key,action]of [['breath','breath'],['circadian','rest'],['cycle','cycle']])assert.equal(fn('parseUsageMessage')(message(),item(key)).action,action);
 assert.equal(fn('parseUsageMessage')(message(),{...item(),sourceId:'Compendium.other.Item.fake',name:'鼓舞之息'}),null);
});
test('Toolbelt actual use is the origin roll option, not an invented flag',()=>{
 const m=message();m.flags.pf2e.origin.rollOptions.push('origin:action:slug:use-action');
 assert.equal(fn('parseUsageMessage')(m,item()).actualUse,true);
 assert.equal(fn('parseUsageMessage')(message(),item()).actualUse,false);
});
test('rejects rolls, generated messages and previously consumed messages',()=>{
 for(const mutate of [m=>m.rolls.push({}),m=>m.isCheckRoll=true,m=>m.flags.pf2e.context={type:'skill-check'},m=>m.flags[MODULE_ID]={usageGenerated:true},m=>m.flags[MODULE_ID]={usage:{status:'done'}}]){const m=message();mutate(m);assert.equal(fn('parseUsageMessage')(m,item()),null)}
});
test('rejects mismatched actor/item origins and accepts native self effect cards',()=>{
 const wrong=message();wrong.flags.pf2e.origin.actor='Actor.other';assert.equal(fn('parseUsageMessage')(wrong,item()),null);
 wrong.flags.pf2e.origin.actor=actor.uuid;wrong.flags.pf2e.origin.uuid='Actor.actor.Item.other';assert.equal(fn('parseUsageMessage')(wrong,item()),null);
 const m=message();delete m.flags.pf2e.origin;m.flags.pf2e.context={type:'self-effect',item:'item'};
 assert.equal(fn('parseUsageMessage')(m,item()).action,'breath');
});
test('frequency receipt is based on actual observed decrement and can be claimed once',()=>{
 const t=fn('createFrequencyTracker')({now:()=>1000}),i=item();t.seed(i);
 const proof={id:'r1',itemUuid:i.uuid,userId:'player',before:1,after:0,createdAt:1000};i.system.frequency.value=0;
 assert(t.observe(i,{[MODULE_ID]:{frequencyReceipt:proof}},'player'));
 assert.deepEqual(t.claim('r1',{itemUuid:i.uuid,userId:'player'}),proof);
 assert.throws(()=>t.claim('r1',{itemUuid:i.uuid,userId:'player'}),/回执/);
});
test('concurrent stale 1-to-0 updates do not create a second receipt',()=>{
 const t=fn('createFrequencyTracker')({now:()=>1000}),i=item();t.seed(i);i.system.frequency.value=0;
 const proof={id:'r1',itemUuid:i.uuid,userId:'player',before:1,after:0,createdAt:1000};t.observe(i,{[MODULE_ID]:{frequencyReceipt:proof}},'player');
 assert.equal(t.observe(i,{[MODULE_ID]:{frequencyReceipt:{...proof,id:'r2'}}},'player'),null);
 assert.throws(()=>t.claim('r2',{itemUuid:i.uuid,userId:'player'}),/回执/);
});
test('rejects cross-user cross-item and expired receipts without losing rightful claim',()=>{
 let now=1000;const t=fn('createFrequencyTracker')({now:()=>now,ttl:5000}),i=item();t.seed(i);i.system.frequency.value=0;
 const proof={id:'r1',itemUuid:i.uuid,userId:'player',before:1,after:0,createdAt:1000};t.observe(i,{[MODULE_ID]:{frequencyReceipt:proof}},'player');
 assert.throws(()=>t.claim('r1',{itemUuid:i.uuid,userId:'other'}),/回执/);
 assert.throws(()=>t.claim('r1',{itemUuid:'Actor.other.Item.item',userId:'player'}),/回执/);
 now=7000;assert.throws(()=>t.claim('r1',{itemUuid:i.uuid,userId:'player'}),/回执/);
});
test('unknown metadata or non-decrement never creates a receipt',()=>{
 const t=fn('createFrequencyTracker')(),i=item();t.seed(i);i.system.frequency.value=0;
 assert.equal(t.observe(i,{},'player'),null);
 assert.throws(()=>t.claim('anything',{itemUuid:i.uuid,userId:'player'}));
});
test('a consumed receipt ID cannot be replayed after resetting frequency',()=>{
 const t=fn('createFrequencyTracker')({now:()=>1000}),i=item();t.seed(i);i.system.frequency.value=0;
 const proof={id:'r1',itemUuid:i.uuid,userId:'player',before:1,after:0,createdAt:1000};
 t.observe(i,{[MODULE_ID]:{frequencyReceipt:proof}},'player');t.claim('r1',{itemUuid:i.uuid,userId:'player'});
 i.system.frequency.value=1;t.observe(i,{},'player');i.system.frequency.value=0;
 assert.equal(t.observe(i,{[MODULE_ID]:{frequencyReceipt:proof}},'player'),null);
});

function harness({active=true,initialActors=true,worldActors,canvas,scenes,requiresActualUse,resolveAction,executeUsage,now}={}){
 const callbacks=new Map(),Hooks={on:(n,cb)=>{callbacks.set(n,cb);return n},off:n=>callbacks.delete(n)};
 const gm={id:'gm',name:'GM'},player={id:'player'},i=item(),a=i.actor,m=message();a.items=[i];m.update=async changes=>{for(const[k,v]of Object.entries(changes)){if(k===`flags.${MODULE_ID}.usage`)m.flags[MODULE_ID]={...m.flags[MODULE_ID],usage:v}}};
 const game={user:active?gm:player,users:{activeGM:gm,get:id=>id==='player'?player:gm},actors:worldActors??(initialActors?[a]:[]),scenes:typeof scenes==='function'?scenes(a):scenes};
 const calls=[],errors=[],sourceReads=[];const unregister=fn('registerUsageEvents')({game,Hooks,requiresActualUse,resolveAction,now,canvas:typeof canvas==='function'?canvas(a):canvas,fromUuid:async uuid=>{sourceReads.push(uuid);return uuid===i.uuid?i:null},executeUsage:async e=>{calls.push(e);return executeUsage?executeUsage(e):'ok'},onError:e=>errors.push(e)});
 return {callbacks,game,i,m,calls,errors,sourceReads,unregister};
}
test('ordinary chat cards skip source lookups and an original self-effect card still uses its native item',async()=>{
 const h=harness({resolveAction:()=>'test-action'}),send=()=>h.callbacks.get('createChatMessage')(h.m,{},'player');
 let reads=0;
 Object.defineProperty(h.m,'item',{get(){reads++;return h.i}});
 h.m.rolls=[{}];await send();h.m.rolls=[];
 h.m.flags[MODULE_ID]={usageGenerated:true};await send();delete h.m.flags[MODULE_ID];
 h.m.flags.pf2e.context={type:'skill-check'};await send();
 h.m.flags.pf2e={};await send();
 assert.deepEqual(h.sourceReads,[]);assert.equal(reads,0);assert.equal(h.calls.length,0);
 h.m.flags.pf2e.context={type:'self-effect',item:h.i.id};await send();
 assert.equal(reads,1);assert.equal(h.calls.length,1);assert.deepEqual(h.errors,[]);h.unregister();
});
test('active GM handles once and writes a persistent completed marker',async()=>{
 const h=harness();h.m.flags[MODULE_ID]={usageInput:{actualUse:true}};
 await Promise.all([h.callbacks.get('createChatMessage')(h.m,{},'player'),h.callbacks.get('createChatMessage')(h.m,{},'player')]);
 assert.equal(h.calls.length,1);assert.equal(h.m.flags[MODULE_ID].usage.status,'done');assert.equal(h.calls[0].user.id,'player');
 await h.callbacks.get('createChatMessage')(h.m,{},'player');assert.equal(h.calls.length,1);h.unregister();
});
async function receiveFirstNativeUse(h,id){
 const proof={id,itemUuid:h.i.uuid,userId:'player',before:1,after:0,createdAt:Date.now()};
 h.i.system.frequency.value=0;
 h.callbacks.get('updateItem')(h.i,{'system.frequency.value':0},{[MODULE_ID]:{frequencyReceipt:proof}},'player');
 h.m.flags[MODULE_ID]={usageInput:{actualUse:true,frequencyReceiptId:id}};
 await h.callbacks.get('createChatMessage')(h.m,{},'player');
 return proof;
}
test('first native use without a prior frequency snapshot is rejected',async()=>{
 const h=harness({initialActors:false});
 await receiveFirstNativeUse(h,'no-snapshot');
 assert.equal(h.calls.length,0);assert.equal(h.m.flags[MODULE_ID].usage.status,'error');h.unregister();
});
test('createActor seeds embedded items before the imported actor first native use',async()=>{
 const h=harness({initialActors:false});
 h.callbacks.get('createActor')?.(h.i.actor);
 const proof=await receiveFirstNativeUse(h,'imported-actor');
 assert.equal(h.calls.length,1,'imported actor has a committed before-value');
 assert.deepEqual(h.calls[0].frequencyReceipt,proof);assert.equal(h.m.flags[MODULE_ID].usage.status,'done');h.unregister();
});
test('ready seeds existing synthetic actors on a scene the active GM is not viewing',async()=>{
 // The unlinked Token stores the tracked item in its delta over a base world Actor.
 const base={id:'base',items:[],_source:{items:[]}};
 const h=harness({worldActors:new Map([[base.id,base]]),scenes:a=>[{id:'player-scene',tokens:[{actorLink:false,actorId:base.id,_source:{delta:{items:[...a.items]}},actor:a}]}],canvas:{scene:{id:'gm-scene',tokens:[]}}});
 const proof=await receiveFirstNativeUse(h,'different-scene');
 assert.equal(h.calls.length,1);assert.deepEqual(h.calls[0].frequencyReceipt,proof);h.unregister();
});
for(const source of ['current-canvas','canvasReady','createToken'])test(`${source} seeds synthetic actor items before first native use`,async()=>{
 const h=harness({initialActors:false,canvas:source==='current-canvas'?a=>({scene:{tokens:[{actor:a}]}}):undefined});
 if(source==='canvasReady')h.callbacks.get('canvasReady')?.({scene:{tokens:[{actor:h.i.actor}]}});
 if(source==='createToken')h.callbacks.get('createToken')?.({actor:h.i.actor});
 const proof=await receiveFirstNativeUse(h,source);
 assert.equal(h.calls.length,1,`${source} supplies the synthetic actor frequency snapshot`);
 assert.deepEqual(h.calls[0].frequencyReceipt,proof);h.unregister();
});
test('non-active-GM client never executes the same message',async()=>{const h=harness({active:false});await h.callbacks.get('createChatMessage')(h.m,{},'player');assert.equal(h.calls.length,0);h.unregister()});
test('invalid claimed receipt rejects usage instead of silently charging again',async()=>{
 const h=harness();h.m.flags[MODULE_ID]={usageInput:{frequencyReceiptId:'unknown',actualUse:true}};
 await h.callbacks.get('createChatMessage')(h.m,{},'player');assert.equal(h.calls.length,0);assert.equal(h.m.flags[MODULE_ID].usage.status,'error');h.unregister();
});
test('ignores unauthorized speaker and generated survival rolls',async()=>{
 const h=harness();h.m.author={id:'intruder'};await h.callbacks.get('createChatMessage')(h.m,{},'intruder');assert.equal(h.calls.length,0);
 h.m.author={id:'player'};h.m.flags.pf2e.context={type:'skill-check'};await h.callbacks.get('createChatMessage')(h.m,{},'player');assert.equal(h.calls.length,0);h.unregister();
});
test('usage footer renders safe Chinese pending done and failure results',()=>{
 const render=fn('usageStatusHTML');
 assert.equal(render({status:'pending'}),'');
 for(const action of ['counter-performance','defensive-advance']){
  assert.equal(render({action,status:'done',result:'旧过程'}),'');
  assert.match(render({action,status:'error',userFacing:true,error:'请手动核对'}),/请手动核对/);
  assert.match(render({action,status:'waiting',result:'选一个目标'}),/选一个目标/);
 }
 assert.equal(render({action:'medic:treat-condition',status:'done',result:'本次处理状态已结算。'}),'');
 assert.equal(render({action:'dual:double-slice',status:'done',result:'已完成两次打击尝试，1次命中；合并伤害只需应用一次。'}),'');
 assert.match(render({action:'dual:double-slice',status:'done',result:'已完成两次打击尝试，2次命中；合并伤害只需应用一次。'}),/<p>合并伤害只需应用一次。<\/p>/);
 assert.match(render({action:'dual:double-slice',status:'done',result:'已完成两次打击尝试，1次平检失败，1次命中；合并伤害只需应用一次。'}),/平检失败/);
 assert.equal(render({action:'spell-combination:strike',status:'done',result:'活动已结算。每名目标按自己的伤害卡应用一次。'}).includes('已结算'),false);
 assert.match(render({action:'spell-combination:strike',status:'done',result:'活动已结算。每名目标按自己的伤害卡应用一次。若强韧豁免重骰了，先撤销。'}),/重骰.*撤销/);
 assert.match(render({status:'done',result:'恢复1点聚能'}),/<strong>已完成<\/strong>：恢复1点聚能/);
 const internal=render({status:'error',error:'<script>x<\/script>'});
 assert.match(internal,/<strong>没能自动完成<\/strong>：已停下，没有重复消耗或掷骰。请照本卡已有结果手动完成。/);assert.doesNotMatch(internal,/script/);
 assert.match(render({status:'error',error:'<b>请用 T 选定目标</b>',userFacing:true}),/没能自动完成<\/strong>：&lt;b&gt;请用 T 选定目标/);
 assert.equal(render(undefined),'');
 for(const status of ['pending','waiting','cancelled','done','error'])assert.doesNotMatch(render({status,result:'x'}),/style=/);
});
test('a result and its next step render as two lines; a lone result keeps one line',()=>{
 const render=fn('usageStatusHTML');
 assert.equal(render({status:'waiting',result:'摔击命中。',next:'在伤害卡上应用伤害。'}),
  '<div class="tpa-card-status third-party-usage-result" role="status"><p><strong>结果</strong>：摔击命中。</p><p><strong>下一步</strong>：在伤害卡上应用伤害。</p></div>');
 assert.equal(render({status:'waiting',result:'等 GM 确认。'}),'<div class="tpa-card-status third-party-usage-result" role="status"><p><strong>下一步</strong>：等 GM 确认。</p></div>');
 assert.match(render({status:'waiting',next:'选择摔绊方式。'}),/^<div[^>]*><p><strong>下一步<\/strong>：选择摔绊方式。<\/p><\/div>$/);
 // A provider that finishes the usage spreads the waiting flag, so its old next step is still stored.
 assert.equal(render({status:'done',result:'已结算。',next:'在伤害卡上应用伤害。'}),'<div class="tpa-card-status third-party-usage-result" role="status"><p><strong>已完成</strong>：已结算。</p></div>');
});
test('unreadable source cards cannot reveal medical or Defensive Advance summaries',()=>{
 const h=harness({active:false}),render=h.callbacks.get('renderChatMessageHTML');
 const lines=[],html={querySelector:()=>null,insertAdjacentHTML:(_where,text)=>lines.push(text)};
 for(const field of ['medicInput','medic','defensiveAdvance']){
  h.m.flags[MODULE_ID]={[field]:{},usage:{status:'waiting',result:'private'}};
  for(const guard of [{visible:false},{isContentVisible:false},{blind:true}])render({...h.m,...guard},html);
 }
 assert.deepEqual(lines,[]);
 render(h.m,html);assert.equal(lines.length,1);
 h.unregister();
});
test('the live medical handoff takes precedence over the original waiting line without hiding other results',()=>{
 const h=harness(),render=h.callbacks.get('renderChatMessageHTML');
 const usage={action:'medic:doctors-visitation',status:'waiting',result:'earlier'};
 const medic={branch:'battle-medicine'};
 h.m.flags[MODULE_ID]={medic,usage};
 const inserted=[],html={querySelector:()=>null,insertAdjacentHTML:(_where,text)=>inserted.push(text)};
 for(const status of ['handoff','treatment','manual','uncertain']){
  medic.status=status;render(h.m,html);assert.deepEqual(inserted,[]);
 }
 medic.branch='treat-condition';render(h.m,html);assert.match(inserted.pop(),/earlier/);
 medic.branch='battle-medicine';
 usage.status='error';render(h.m,html);assert.equal(inserted.length,1);
 h.m.isContentVisible=false;render(h.m,html);assert.equal(inserted.length,1);
 h.unregister();
});
test('UserFacingError is recognized across module copies; reportError warns only the current client',t=>{
 const UserFacingError=usage.UserFacingError,isUserFacing=fn('isUserFacing'),reportError=fn('reportError');
 const error=new UserFacingError('请用 T 选定目标。');
 assert.equal(error.name,'UserFacingError');assert.ok(error instanceof Error);
 assert.equal(isUserFacing(error),true);assert.equal(isUserFacing(Object.assign(Error('x'),{name:'UserFacingError'})),true);
 assert.equal(isUserFacing(Error('请用 T 选定目标。')),false);assert.equal(isUserFacing(undefined),false);
 const logged=t.mock.method(console,'error',()=>{}),notices=[];
 reportError(error,{notify:text=>notices.push(text)});
 assert.deepEqual(notices,['请用 T 选定目标。']);assert.equal(logged.mock.callCount(),0);
 const internal=Error('原生 IWR 结果不匹配。');reportError(internal,{notify:text=>notices.push(text)});
 assert.equal(notices.at(-1),'没能自动完成，已停下。请照卡上已有结果手动完成。');
 assert.deepEqual(logged.mock.calls[0].arguments,[MODULE_ID,internal]);
});
for(const kind of ['user','internal'])test(`a ${kind} failure keeps its text in the flag and writes the card line for that kind`,async t=>{
 const thrown=kind==='user'?new usage.UserFacingError('请先举盾。'):Error('内部校验失败。');
 const h=harness({executeUsage:async()=>{throw thrown}});h.m.flags[MODULE_ID]={usageInput:{actualUse:true}};
 const logged=t.mock.method(console,'error',()=>{});
 await h.callbacks.get('createChatMessage')(h.m,{},'player');
 const flag=h.m.flags[MODULE_ID].usage,html=fn('usageStatusHTML')(flag);
 assert.equal(flag.status,'error');assert.equal(flag.error,thrown.message);assert.equal(flag.userFacing,kind==='user');
 assert.deepEqual(h.errors,[thrown]);assert.equal(logged.mock.callCount(),0,'the harness onError replaces the default log');
 if(kind==='user')assert.match(html,/请先举盾。/);else{assert.doesNotMatch(html,/内部校验失败/);assert.match(html,/已停下/);}
 h.unregister();
});
test('reportError keeps an already-handled event to a debug line',t=>{
 const reportError=fn('reportError'),error=new usage.AlreadyHandledError('另一窗口正在处理这张卡。'),notices=[];
 const debug=t.mock.method(console,'debug',()=>{}),logged=t.mock.method(console,'error',()=>{});
 assert.equal(error.name,'AlreadyHandledError');assert.equal(fn('isAlreadyHandled')(error),true);assert.equal(fn('isUserFacing')(error),false);
 reportError(error,{notify:text=>notices.push(text)});
 assert.deepEqual(notices,[]);assert.equal(logged.mock.callCount(),0);assert.deepEqual(debug.mock.calls[0].arguments,[MODULE_ID,'另一窗口正在处理这张卡。']);
});
test('a cancellation outside a usage card reports its instructions once',t=>{
 const logged=t.mock.method(console,'error',()=>{}),notices=[];
 fn('reportError')(new ChoiceCancelled('未扣反应。可在伤害卡上重试。'),{notify:text=>notices.push(text)});
 assert.deepEqual(notices,['未扣反应。可在伤害卡上重试。']);
 assert.equal(logged.mock.callCount(),0);
});
test('an already-handled usage closes its own pending card as not repeated and reports nothing',async t=>{
 const h=harness({executeUsage:async()=>{throw new usage.AlreadyHandledError('这条消息已经结算。')}});h.m.flags[MODULE_ID]={usageInput:{actualUse:true}};
 const writes=[],update=h.m.update;h.m.update=async changes=>{writes.push(structuredClone(changes));return update(changes)};
 const debug=t.mock.method(console,'debug',()=>{}),logged=t.mock.method(console,'error',()=>{});
 await h.callbacks.get('createChatMessage')(h.m,{},'player');
 assert.equal(writes.length,2,'the pending marker, then the closing status');assert.equal(h.m.flags[MODULE_ID].usage.status,'cancelled');assert.equal(h.m.flags[MODULE_ID].usage.result,'已经处理过，没有重复执行。');
 assert.deepEqual(h.errors,[]);assert.equal(logged.mock.callCount(),0);assert.equal(debug.mock.callCount(),1);
 h.unregister();
});
test('a choice closed deep in a usage ends the card as cancelled and reports nothing',async t=>{
 const closed=Object.assign(Error('已取消能力选择。'),{name:'ChoiceCancelled'});
 const h=harness({executeUsage:async()=>{throw closed}});h.m.flags[MODULE_ID]={usageInput:{actualUse:true}};
 const logged=t.mock.method(console,'error',()=>{});
 await h.callbacks.get('createChatMessage')(h.m,{},'player');
 const flag=h.m.flags[MODULE_ID].usage;assert.equal(flag.status,'cancelled');assert.equal(flag.result,'已取消能力选择。');assert.equal(flag.error,undefined);
 assert.deepEqual(h.errors,[]);assert.equal(logged.mock.callCount(),0);
 h.unregister();
});
test('a provider may return its next step separately',async()=>{
 const h=harness({executeUsage:async()=>({status:'waiting',result:'摔击命中。',next:'在伤害卡上应用伤害。'})});h.m.flags[MODULE_ID]={usageInput:{actualUse:true}};
 await h.callbacks.get('createChatMessage')(h.m,{},'player');
 const flag=h.m.flags[MODULE_ID].usage;assert.equal(flag.status,'waiting');assert.equal(flag.result,'摔击命中。');assert.equal(flag.next,'在伤害卡上应用伤害。');
 h.unregister();
});

test('opted-in display cards are quietly ignored before usage claim, receipt claim or executor',async()=>{
 const h=harness({resolveAction:()=> 'spell-combination:combination',requiresActualUse:(i,action)=>i===h.i&&action==='spell-combination:combination'});
 h.m.flags[MODULE_ID]={usageInput:{actualUse:false,frequencyReceiptId:'not-a-use'}};
 const before=structuredClone(h.m.flags);
 await h.callbacks.get('createChatMessage')(h.m,{},'player');
 assert.equal(h.calls.length,0);assert.equal(h.errors.length,0);assert.deepEqual(h.m.flags,before);h.unregister();
});
for(const proof of ['local','native'])test(`opted-in ${proof} actual Use dispatches exactly once`,async()=>{
 const h=harness({requiresActualUse:()=>true});
 if(proof==='local')h.m.flags[MODULE_ID]={usageInput:{actualUse:true}};
 else h.m.flags.pf2e.origin.rollOptions=['origin:action:slug:use-action'];
 await Promise.all([h.callbacks.get('createChatMessage')(h.m,{},'player'),h.callbacks.get('createChatMessage')(h.m,{},'player')]);
 assert.equal(h.calls.length,1);assert.equal(h.m.flags[MODULE_ID].usage.status,'done');assert.equal(h.errors.length,0);h.unregister();
});
test('an unrelated feature can keep its own display-card dispatch policy',async()=>{
 const h=harness({resolveAction:()=>'another-feature',requiresActualUse:(_item,action)=>action==='spell-combination:combination'});
 await h.callbacks.get('createChatMessage')(h.m,{},'player');assert.equal(h.calls.length,1);assert.equal(h.m.flags[MODULE_ID].usage.status,'done');h.unregister();
});

test('an observed native payment survives normal network delay and remains single-use',()=>{
 let time=1000;const tracker=fn('createFrequencyTracker')({now:()=>time}),i=item();tracker.seed(i);i.system.frequency.value=0;
 const proof={id:'slow',itemUuid:i.uuid,userId:'player',before:1,after:0,createdAt:time};tracker.observe(i,{[MODULE_ID]:{frequencyReceipt:proof}},'player');
 time+=60000;assert.deepEqual(tracker.claim('slow',{itemUuid:i.uuid,userId:'player',messageId:'original'}),proof);
 assert.throws(()=>tracker.claim('slow',{itemUuid:i.uuid,userId:'player',messageId:'copy'}),/回执/);
});

test('pending chat update latency cannot expire an already observed payment',async()=>{
 let time=1000;const h=harness({now:()=>time}),update=h.m.update;
 h.m.update=async changes=>{await update(changes);time+=60000;};
 const proof={id:'slow-pending',itemUuid:h.i.uuid,userId:'player',before:1,after:0,createdAt:time};h.i.system.frequency.value=0;
 h.callbacks.get('updateItem')(h.i,{}, {[MODULE_ID]:{frequencyReceipt:proof}},'player');
 h.m.flags[MODULE_ID]={usageInput:{actualUse:true,frequencyReceiptId:proof.id}};
 await h.callbacks.get('createChatMessage')(h.m,{},'player');
 assert.equal(h.calls.length,1);assert.equal(h.m.flags[MODULE_ID].usage.status,'done');h.unregister();
});

for(const status of ['waiting','cancelled'])test(`provider ${status} is not reported as completed`,async()=>{
 const h=harness({executeUsage:async()=>({status,result:'等待原生检定'})});
 h.m.flags[MODULE_ID]={usageInput:{actualUse:true}};
 await h.callbacks.get('createChatMessage')(h.m,{},'player');
 assert.equal(h.m.flags[MODULE_ID].usage.status,status);assert.equal(h.m.flags[MODULE_ID].usage.result,'等待原生检定');
 assert.doesNotMatch(fn('usageStatusHTML')(h.m.flags[MODULE_ID].usage),/已完成/);h.unregister();
});
for(const key of ['breath','circadian','cycle'])test(`showing the published ${key} card has no usage or resource consequences`,async()=>{
 const h=harness();h.i.sourceId=SOURCES[key];
 await h.callbacks.get('createChatMessage')(h.m,{},'player');
 assert.equal(h.calls.length,0);assert.equal(h.m.flags[MODULE_ID],undefined);h.unregister();
});

test('native Use listeners release replaced roots and closed applications',()=>{
 const h=harness(),app={actor:h.i.actor},counts={adds:0,removes:0};
 const root=()=>({addEventListener(){counts.adds++;},removeEventListener(){counts.removes++;}});
 const first=root(),second=root();h.callbacks.get('renderActorSheetPF2e')(app,first);
 h.callbacks.get('renderCharacterSheetPF2e')(app,first);assert.equal(counts.adds,1);
 h.callbacks.get('renderActorSheetPF2e')(app,second);assert.equal(counts.removes,1);
 h.callbacks.get('closeApplication')?.(app);assert.equal(counts.removes,2);
 h.unregister();assert.equal(counts.removes,2,'closed roots are no longer retained for unregister');
});

test('native sheet Use scope survives a slow handler and ends when that real call is cancelled',async()=>{
 const previous=globalThis.CONFIG,callbacks=new Map(),wrappers=new Map();let time=1000;
 class Sheet{};const i=item();i.actor.items=new Map([[i.id,i]]);const app=new Sheet();app.actor=i.actor;
 const game={user:{id:'player',targets:[]},users:{activeGM:{id:'gm'}},actors:new Map([[i.actor.id,i.actor]]),messages:new Map()};
 globalThis.CONFIG={Actor:{sheetClasses:{character:{'pf2e.Native':{cls:Sheet}}}}};Sheet.prototype.activateClickListener=()=>{};
 const un=fn('registerUsageEvents')({game,Hooks:{on(name,fn){callbacks.set(name,fn);return name;},off(name){callbacks.delete(name);}},libWrapper:{register(_id,path,fn){wrappers.set(path,fn);},unregister(){}},now:()=>time,executeUsage:async()=>{}});
 try{
  const wrap=wrappers.get('CONFIG.Actor.sheetClasses.character["pf2e.Native"].cls.prototype.activateClickListener');assert.equal(typeof wrap,'function');
  const create=()=>({speaker:{actor:i.actor.id},flags:{pf2e:{context:{type:'self-effect',item:i.id}}},updateSource(data){this.input=data[`flags.${MODULE_ID}.usageInput`];}});
  const handlers=wrap.call(app,()=>({'use-action':async()=>{time+=60000;const card=create();callbacks.get('preCreateChatMessage')(card);assert.equal(card.input.actualUse,true);assert.equal(card.input.shiftKey,true);return null;}}));
  await handlers['use-action']({shiftKey:true}, {closest:()=>({dataset:{itemId:i.id}})});
  const after=create();callbacks.get('preCreateChatMessage')(after);assert.equal(after.input.actualUse,false,'a finished or cancelled native call leaves no later actual-use scope');assert.equal(after.input.shiftKey,undefined);
 }finally{un();globalThis.CONFIG=previous;}
});

test('durable consumed receipts restore replay protection and release with their exact source document',()=>{
 const tracker=fn('createFrequencyTracker')(),i=item(),proof={id:'durable',itemUuid:i.uuid,userId:'player',before:1,after:0};
 tracker.seed(i);tracker.remember(proof,'original');i.system.frequency.value=0;
 assert.equal(tracker.observe(i,{[MODULE_ID]:{frequencyReceipt:proof}},'player'),null);
 assert.deepEqual(tracker.diagnostic(),{observed:1,unclaimed:0,consumed:1});
 tracker.forgetMessage('copy');assert.equal(tracker.diagnostic().consumed,1);
 tracker.forgetMessage('original');assert.equal(tracker.diagnostic().consumed,0);
});
