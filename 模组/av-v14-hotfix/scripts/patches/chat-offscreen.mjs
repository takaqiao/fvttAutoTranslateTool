// The sidebar chat log keeps every card it has shown in the page, and a PF2e card is some forty elements. Any change
// that makes the browser restyle the whole page (a theme variable, an A/V tile reading its own visibility after a
// write, a timestamp whose text changed, which core's `:has()` rules turn into a restyle of every card) then pays for
// every card in the log, scrolled out of view or not. On a test page with two hundred cards one full restyle took
// 128-162 ms, and about 22 ms with the older off-screen cards skipped; bob-2 on 2026-12-06 measured 164-197 ms at
// 8,000 elements.
//
// `content-visibility: auto` lets the browser skip style, layout and paint inside the cards that are off screen and
// do them when they scroll in. A skipped card keeps the height it last had (`auto` in contain-intrinsic-block-size);
// one never shown yet counts as 160 px until it is.
//
// The last twenty cards are always drawn. Core keeps the log at the bottom by setting scrollTop once, and a new card
// still counted at 160 px grows after that without a scroll event, so the log stopped short of the bottom while
// core went on treating it as there. Twenty cards cover more than the height of the chat on a 1440 px screen even
// when every message is one line.
//
// The containment it brings makes a card the containing block of anything positioned inside it and clips what it
// draws outside its own box. In the stylesheets scanned (PF2e and the bob-2 modules) nothing is positioned out of a
// card; elements a module adds to a card from script were not checked.

export const CHAT_OFFSCREEN_STYLE_ID='av-v14-hotfix-chat-offscreen';
export const CHAT_OFFSCREEN_CSS=`.chat-sidebar .chat-scroll > .chat-log > li.chat-message:not(:nth-last-child(-n+20)) {
  content-visibility: auto;
  contain-intrinsic-block-size: auto 160px;
}
`;

export function installChatOffscreenPatch({runtime=globalThis,report=()=>{}}={}){
  const finish=(status,reason)=>{const result={feature:'chatOffscreen',status,...(reason?{reason}:{})};report(result);return result;};
  const doc=runtime.document;
  if(!doc?.head||typeof doc.createElement!=='function')return finish('unsupported-runtime');
  if(doc.getElementById(CHAT_OFFSCREEN_STYLE_ID))return finish('already-installed');
  const style=doc.createElement('style');
  style.id=CHAT_OFFSCREEN_STYLE_ID;
  style.textContent=CHAT_OFFSCREEN_CSS;
  doc.head.append(style);
  return finish('installed');
}
