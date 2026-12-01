import {test} from 'node:test';
import assert from 'node:assert/strict';
import {showChatMessage} from '../scripts/card-markup.mjs';

const message=id=>({id,visible:true,isContentVisible:true,update:()=>assert.fail('evidence navigation must not update messages')});
function chatFixture({loaded=['NEW'],onRender,onBatch}={}){
 const messages=new Map(['OLD','MID','NEW'].map(id=>[id,message(id)]));messages.contents=[...messages.values()];const cards=new Map(),calls=[];
 const add=id=>cards.set(id,{dataset:{messageId:id},scrollIntoView:options=>calls.push(['scroll',id,options])});loaded.forEach(add);
 const chat={rendered:true,element:{querySelectorAll:selector=>{assert.equal(selector,'.chat-log .message[data-message-id]');return [...cards.values()]}},activate:()=>calls.push(['activate']),render:async options=>{calls.push(['render',options]);chat.rendered=true;await onRender?.(messages)},renderBatch:async size=>{calls.push(['batch',size]);await onBatch?.(messages);add('OLD');add('MID')},postOne:()=>assert.fail('must not repost a saved message')};
 const warnings=[];
 return {game:{messages,time:{worldTime:123},actors:new Map()},chat,calls,messages,warnings,warn:text=>warnings.push(text)};
}
test('evidence navigation activates and scrolls the existing native card without applying or reposting it',async()=>{
 const f=chatFixture({loaded:['OLD','NEW']});assert.equal(await showChatMessage('OLD',f),true);assert.deepEqual(f.calls,[['activate'],['scroll','OLD',{block:'center',behavior:'auto'}]]);assert.equal(f.game.time.worldTime,123);assert.equal(f.messages.size,3);assert.deepEqual(f.warnings,[]);
});
test('evidence navigation loads the older native batch through the target before scrolling',async()=>{
 const f=chatFixture();assert.equal(await showChatMessage('OLD',f),true);assert.deepEqual(f.calls,[['activate'],['batch',3],['scroll','OLD',{block:'center',behavior:'auto'}]]);
});
test('hidden, deleted and nonchat receipt IDs cannot open native chat evidence',async()=>{
 for(const mode of ['hidden','content-hidden','deleted','nonce']){const f=chatFixture();if(mode==='hidden')f.messages.get('OLD').visible=false;if(mode==='content-hidden')f.messages.get('OLD').isContentVisible=false;if(mode==='deleted')f.messages.delete('OLD');assert.equal(await showChatMessage(mode==='nonce'?'refocus-nonce':'OLD',f),false);assert.deepEqual(f.calls,[]);assert.deepEqual(f.warnings,['那条消息已删除或不可见。'])}
});
test('evidence navigation revalidates message deletion after rendering and privacy after batch loading',async()=>{
 const first=chatFixture({onRender:messages=>messages.delete('OLD')});first.chat.rendered=false;assert.equal(await showChatMessage('OLD',first),false);assert.deepEqual(first.calls,[['render',{force:true}]]);
 const second=chatFixture({onBatch:messages=>{messages.get('OLD').isContentVisible=false}});assert.equal(await showChatMessage('OLD',second),false);assert.deepEqual(second.calls,[['activate'],['batch',3]]);
});
test('a hostile message ID is selected by exact dataset equality',async()=>{
 const id='C" onclick="bad<',f=chatFixture({loaded:[id]});f.messages.set(id,message(id));assert.equal(await showChatMessage(id,f),true);assert.equal(f.calls[1][1],id);
});
