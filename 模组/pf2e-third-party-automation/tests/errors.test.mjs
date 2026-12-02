import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {dirname,join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {AlreadyHandledError,ChoiceCancelled,UserFacingError,createModuleSocket,failedReply,isAlreadyHandled,isChoiceCancelled,isUserFacing,replyError} from '../scripts/errors.mjs';
import * as context from '../scripts/native-context.mjs';
import * as usage from '../scripts/usage-events.mjs';

test('usage events re-exports the error types from the leaf module',()=>{
 assert.equal(usage.UserFacingError,UserFacingError);assert.equal(usage.AlreadyHandledError,AlreadyHandledError);
 assert.equal(usage.isUserFacing,isUserFacing);assert.equal(usage.isAlreadyHandled,isAlreadyHandled);
});
test('each kind is recognized by name across module copies and the kinds do not overlap',()=>{
 const user=new UserFacingError('请用 T 选定目标。'),quiet=new AlreadyHandledError('这条消息已经结算。');
 assert.ok(user instanceof Error);assert.ok(quiet instanceof Error);
 assert.equal(isUserFacing(user),true);assert.equal(isAlreadyHandled(user),false);
 assert.equal(isAlreadyHandled(quiet),true);assert.equal(isUserFacing(quiet),false);
 assert.equal(isAlreadyHandled(Object.assign(Error('x'),{name:'AlreadyHandledError'})),true);
 for(const other of [Error('x'),undefined,null,'text'])assert.equal(isUserFacing(other)||isAlreadyHandled(other),false);
 const cause=Error('inner');assert.equal(new UserFacingError('外层',{cause}).cause,cause);
});
test('a socket reply keeps the kind of failure',()=>{
 const user=replyError(failedReply(new UserFacingError('请先举盾。')),'没有回复。');
 assert.equal(isUserFacing(user),true);assert.equal(user.message,'请先举盾。');
 const quiet=replyError(failedReply(new AlreadyHandledError('已登记。')));
 assert.equal(isAlreadyHandled(quiet),true);assert.equal(isUserFacing(quiet),false);assert.equal(quiet.message,'已登记。');
 const internal=failedReply(Error('原生回执不匹配。'));
 assert.deepEqual(internal,{ok:false,error:'原生回执不匹配。'});
 const rebuilt=replyError(internal,'没有回复。');assert.equal(isUserFacing(rebuilt)||isAlreadyHandled(rebuilt),false);assert.equal(rebuilt.message,'原生回执不匹配。');
 for(const reply of [null,undefined,{ok:false}]){const error=replyError(reply,'没有回复。');assert.equal(error.message,'没有回复。');assert.equal(isUserFacing(error),false);}
 assert.deepEqual(failedReply('超时'),{ok:false,error:'超时'});
});
test('a caller can wrap only the internal failures of a reply',()=>{
 const wrap=reason=>Error(`前缀：${reason}`);
 assert.equal(replyError(failedReply(Error('没有确认')),'无回复',wrap).message,'前缀：没有确认');
 assert.equal(replyError(null,'无回复',wrap).message,'前缀：无回复');
 const user=replyError(failedReply(new UserFacingError('患者未受伤。')),'无回复',wrap);
 assert.equal(isUserFacing(user),true);assert.equal(user.message,'患者未受伤。');
});
test('a closed choice is its own kind, survives a socket reply, and ends the usage as cancelled',()=>{
 assert.equal(context.ChoiceCancelled,ChoiceCancelled);
 const closed=new ChoiceCancelled('已取消吞噬奴仆。');
 assert.equal(isChoiceCancelled(closed),true);assert.equal(isUserFacing(closed)||isAlreadyHandled(closed),false);
 assert.equal(isChoiceCancelled(Object.assign(Error('x'),{name:'ChoiceCancelled'})),true);
 const rebuilt=replyError(failedReply(closed),'没有回复。');assert.equal(isChoiceCancelled(rebuilt),true);assert.equal(rebuilt.message,'已取消吞噬奴仆。');
 assert.deepEqual(context.cancelledUsage(closed),{status:'cancelled',result:'已取消吞噬奴仆。'});
 assert.throws(()=>context.cancelledUsage(new UserFacingError('请先举盾。')),/请先举盾/);
});

test('socketlib delivers classified failures to their caller and preserves existing reply formats',async()=>{
 const path=process.env.FVTT_SOCKETLIB_SOURCE;
 assert.ok(path,'FVTT_SOCKETLIB_SOURCE must point to socketlib');
 const source=readFileSync(path,'utf8'),errors=await import(pathToFileURL(join(dirname(path),'errors.js')));
 const instantiate=Function('game','foundry','errors','console','Hooks',
  source.slice(source.indexOf('const RECIPIENT_TYPES'))+'\nreturn new SocketlibSocket("tpa","module");');
 const peers=new Map(),remoteErrors=[],users=new Map(['gm','player'].map(id=>[id,{id,name:id,active:true}]));
 function connect(id,other){
  const game={userId:id,user:users.get(id),users,socket:{on(){},emit(_name,packet){
   const data=JSON.parse(JSON.stringify(packet)),peer=peers.get(other);
   if(data.handlerName)peer._handleRequest(data,id).catch(error=>remoteErrors.push(error));
   else peer._handleResponse(data,id);
  }}};
  const connection=instantiate(game,{utils:{randomID:()=>crypto.randomUUID()}},errors,{error(){}},{once(){},on(){}});
  peers.set(id,connection);return createModuleSocket(connection,id);
 }
 const gm=connect('gm','player'),player=connect('player','gm');
 const reasons={user:new UserFacingError('请先选择角色。'),quiet:new AlreadyHandledError('已经处理。'),close:new ChoiceCancelled('已取消选择。'),internal:Error('private details')};
 function choose(key,...args){
  if(Object.hasOwn(reasons,key))throw reasons[key];
  if(key==='arguments')return {sender:this.socketdata.userId,args};
  return args[0];
 }
 for(const socket of [gm,player])socket.register('choose',choose);
 for(const key of ['user','quiet','close']){
  const original=reasons[key];
  await assert.rejects(gm.executeAsUser('choose','player',key),e=>e!==original&&e.constructor===original.constructor&&e.message===original.message);
 }
 assert.deepEqual(await gm.executeAsUser('choose','player','arguments',false,0,'x'),{sender:'gm',args:[false,0,'x']});
 for(const value of [null,false,0,{status:'cancelled'},{ok:false,userFacing:true,code:'existing'},{ok:true,value:'existing'}])
  assert.deepEqual(await gm.executeAsUser('choose','player','value',value),value);
 assert.equal(await gm.executeAsUser('choose','player','value'),undefined);
 await assert.rejects(gm.executeAsUser('choose','gm','user'),e=>e===reasons.user);
 await assert.rejects(gm.executeAsUser('choose','player','internal'),errors.SocketlibRemoteException);
 // An older caller cannot decode a structured failure, and an older callee returns raw values.
 await assert.rejects(peers.get('gm').executeAsUser('choose','player','user'),errors.SocketlibRemoteException);
 assert.deepEqual(remoteErrors,[reasons.internal,reasons.user]);
 peers.get('player').register('legacy',function(value){return {value,userId:this.socketdata.userId};});
 gm.register('legacy',()=>{});
 assert.deepEqual(await gm.executeAsUser('legacy','player',false),{value:false,userId:'gm'});
 const notices=[];
 for(const socket of [gm,player])socket.register('notice',function(...args){notices.push([this.socketdata.userId,...args]);});
 await gm.executeForEveryone('notice','complete');
 assert.deepEqual(notices,[['gm','complete'],['gm','complete']]);
 users.get('player').active=false;
 await assert.rejects(gm.executeAsUser('choose','player','close'),errors.SocketlibInvalidUserError);
});
