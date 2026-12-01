import {test} from 'node:test';
import assert from 'node:assert/strict';
import {runCheckReactionPipeline} from '../scripts/reaction-checks.mjs';

const ID='pf2e-third-party-automation',copy=value=>structuredClone(value);
function fixture(){
 const gm={id:'gm',isGM:true,active:true},owner={id:'owner',isGM:false,active:true},offlineGM={id:'offline-gm',isGM:true,active:false};
 const users=new Map([[gm.id,gm],[owner.id,owner],[offlineGM.id,offlineGM]]);users.activeGM=gm;
 const actor={id:'actor',uuid:'Actor.actor',type:'character',canAct:true,isDead:false,flags:{},items:new Map(),testUserPermission:user=>user===owner||user.isGM};
 const messages=new Map(),game={user:gm,users,actors:new Map([[actor.id,actor]]),messages,time:{worldTime:100},pf2e:{}};let sequence=0;
 const original={total:8,options:{degreeOfSuccess:1},toJSON(){return {class:'CheckRoll',evaluated:true,total:8,options:{degreeOfSuccess:1},terms:[{class:'Die',number:1,faces:20,results:[{result:3,active:true}]}]}},async render(){return '<div class="dice-roll">原骰 3 + 5 = 8</div>'}};
 const nativeData={user:gm.id,blind:true,whisper:[gm.id],speaker:{actor:actor.id},flavor:'private native flavor',rolls:[original.toJSON()],flags:{pf2e:{context:{type:'saving-throw',outcome:'failure',messageMode:'blind',options:[]}},other:{nativeData:'preserve'}}};
 const references=[],finalPublications=[],callbacks=[],nativeCalls=[];
 const publishReference=async data=>{const message={id:`reference-${++sequence}`,uuid:`ChatMessage.reference-${sequence}`,...copy(data)};references.push(message);messages.set(message.id,message);return message};
 const native=async(check,context,event,callback)=>{nativeCalls.push({check,context,event});if(nativeCalls.length===2)return null;await callback(original,'failure',{toObject:()=>copy(nativeData),flags:nativeData.flags},event);return original};
 const context={actor,type:'saving-throw',domains:['will'],options:new Set(),dc:{value:18},createMessage:true};
 return {game,gm,owner,offlineGM,actor,messages,original,nativeData,references,finalPublications,callbacks,nativeCalls,context,native,publishReference};
}

function clockFixture(){
 const f=fixture(),nonce='paid-clock';f.actor.flags[ID]={reactionChecks:{reactions:[{nonce,kind:'clock',state:'claimed',userId:f.gm.id,checkId:'clock-use'}]}};
 f.messages.set('clock-use',{id:'clock-use',speaker:{actor:f.actor.id},flags:{[ID]:{reactionChecks:{kind:'reaction-use',reaction:'clock',nonce}}}});
 f.game.pf2e.Modifier=class{constructor(data){Object.assign(this,data)}};f.game.pf2e.CheckModifier=class{constructor(slug,base,extra){this.slug=slug;this.modifiers=[...base.modifiers,...extra]}};
 const args={game:f.game,check:{slug:'will',modifiers:[]},context:f.context,native:f.native,decide:async()=>({reaction:'clock',nonce,actorUuid:f.actor.uuid}),publish:async data=>{f.finalPublications.push(data)},referencePublisher:f.publishReference,callback:(...args)=>f.callbacks.push(args)};
 return {...f,args,run:()=>runCheckReactionPipeline(args)};
}

test('paid Clock reference remains readable by all GMs after primary GM handoff',async()=>{
 const f=clockFixture(),native=f.args.native;f.args.native=async(...args)=>{if(f.nativeCalls.length===1)f.game.users.activeGM=f.offlineGM;return native(...args)};
 await assert.rejects(f.run(),/倒转光阴.*重掷未完成/);assert.equal(f.references.length,1);assert.deepEqual(f.references[0].whisper,['gm','offline-gm']);assert.equal(f.finalPublications.length,0);assert.equal(f.callbacks.length,0);
});

for(const failure of ['no-gm','no-publisher','publisher-cancel','publisher-throw','unverified-nonce','foreign-actor'])test(`paid reroll ${failure} cannot silently claim a saved reference or publish publicly`,async()=>{
 const f=clockFixture();
 if(failure==='no-gm'){f.gm.isGM=false;f.offlineGM.isGM=false}
 if(failure==='no-publisher')f.args.referencePublisher=null;
 if(failure==='publisher-cancel')f.args.referencePublisher=async()=>null;
 if(failure==='publisher-throw')f.args.referencePublisher=async()=>{throw Error('storage refused')};
 if(failure==='unverified-nonce')f.args.decide=async()=>({reaction:'clock',nonce:'unknown',actorUuid:f.actor.uuid});
 if(failure==='foreign-actor')f.args.decide=async()=>({reaction:'clock',nonce:'paid-clock',actorUuid:'Actor.foreign'});
 await assert.rejects(f.run(),error=>{assert.match(error.message,/重掷未完成/);assert.match(error.message,/原检定参考未保存/);return true});
 assert.equal(f.references.length,0);assert.equal(f.finalPublications.length,0);assert.equal(f.callbacks.length,0);assert.equal(f.nativeCalls.length,2);
});

test('successful and initially cancelled native checks never create reference-only cards',async()=>{
 const f=clockFixture();f.args.decide=async()=>null;f.game.pf2e.Check={};f.args.publish=async data=>({id:'native-final',...data});
 assert.equal(await f.run(),f.original);assert.equal(f.references.length,0);assert.equal(f.callbacks.length,1);
 const other=clockFixture();other.args.native=async()=>null;assert.equal(await other.run(),null);assert.equal(other.references.length,0);assert.equal(other.callbacks.length,0);
});

test('a Clock submission interrupted by Eat Fortune spends once and delivers the original without a new die',async()=>{
 const f=clockFixture(),hooks=new Map();let payments=0,dice=0,arbitrations=0;
 f.args.Hooks={on:(event,fn)=>{hooks.set(event,fn);return fn;},off:event=>hooks.delete(event)};
 f.args.decide=async()=>({reaction:'clock',nonce:'paid-clock',actorUuid:f.actor.uuid,submit:async()=>{payments++;return true;},close(){}});
 f.args.beforeReroll=async()=>{arbitrations++;assert.equal(payments,1);return {disrupted:true,nonce:'eat',sourceKind:'clock',clockNonce:'paid-clock'};};
 f.args.native=async(check,context,event,callback)=>{
  if(context.isReroll){
   const accepted=await new Promise(resolve=>{
    const dialog={context,resolve,close(){}};hooks.get('renderCheckModifiersDialog')(dialog);dialog.resolve(true);
   });
   if(!accepted)return null;
  }
  dice++;return f.native(check,context,event,callback);
 };
 f.args.publish=async data=>({id:'final',...data});
 assert.equal(await f.run(),f.original);assert.equal(dice,1);assert.equal(payments,1);assert.equal(arbitrations,1);
 assert.equal(f.callbacks.length,1);assert.equal(f.callbacks[0][0],f.original);assert.equal(f.callbacks[0][2].flags[ID].reactionChecks.disrupted,true);assert.equal(f.references.length,0);
});
