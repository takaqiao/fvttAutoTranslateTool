import test from 'node:test';
import assert from 'node:assert/strict';
import {installChatOffscreenPatch,CHAT_OFFSCREEN_CSS,CHAT_OFFSCREEN_STYLE_ID} from '../scripts/patches/chat-offscreen.mjs';

// Just enough of a document: elements by id, a head that takes children.
function fakeDocument(){
  const byId=new Map(),head={children:[],append(node){this.children.push(node);if(node.id)byId.set(node.id,node);}};
  return {head,getElementById:id=>byId.get(id)??null,createElement:tag=>({tagName:tag.toUpperCase(),id:'',textContent:''})};
}

test('adds one style sheet that skips off-screen cards of the sidebar chat log, except the last twenty',()=>{
  const document=fakeDocument(),reports=[];
  const result=installChatOffscreenPatch({runtime:{document},report:entry=>reports.push(entry)});
  assert.deepEqual(result,{feature:'chatOffscreen',status:'installed'});
  assert.deepEqual(reports,[result]);
  assert.equal(document.head.children.length,1);
  const [style]=document.head.children;
  assert.equal(style.tagName,'STYLE');
  assert.equal(style.id,CHAT_OFFSCREEN_STYLE_ID);
  assert.equal(style.textContent,CHAT_OFFSCREEN_CSS);
  // The log's own cards, not the notifications pane (`.overflow > .chat-log`) or anything else. Every card records
  // the height it was last drawn at, so one pushed out of the last twenty keeps it while skipped.
  assert.match(CHAT_OFFSCREEN_CSS,/^\.chat-sidebar \.chat-scroll > \.chat-log > li\.chat-message \{\n  contain-intrinsic-block-size: auto \d+px;\n\}/);
  // The newest twenty stay drawn so that core's one-shot scroll to the bottom sees their real height.
  assert.match(CHAT_OFFSCREEN_CSS,/\n\.chat-sidebar \.chat-scroll > \.chat-log > li\.chat-message:not\(:nth-last-child\(-n\+20\)\) \{\n  content-visibility: auto;\n\}/);
});

test('installs once per document',()=>{
  const document=fakeDocument();
  installChatOffscreenPatch({runtime:{document}});
  assert.deepEqual(installChatOffscreenPatch({runtime:{document}}),{feature:'chatOffscreen',status:'already-installed'});
  assert.equal(document.head.children.length,1);
});

test('without a document there is nothing to install',()=>{
  assert.deepEqual(installChatOffscreenPatch({runtime:{}}),{feature:'chatOffscreen',status:'unsupported-runtime'});
});
