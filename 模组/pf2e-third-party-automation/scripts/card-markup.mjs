const escapeHTML=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

// For local rendering only. An executing GM's canvas cannot establish what a remote player sees.
export const canReadCard=(message,user)=>!!message&&message.visible!==false&&message.isContentVisible!==false&&(!message.blind||user?.isGM===true);
export const canSeeToken=(token,user)=>!!token&&(user?.isGM===true||!token.hidden&&token.object?.isVisible===true);

// Many results open with their own status word ('已取消，…'): show that word once, in place.
function statusLine({label,text}){
 const value=String(text??'');
 if(label&&value.startsWith(label))return {label,rest:value.slice(label.length)};
 return {label,rest:label&&value?`：${value}`:value};
}

/** Status block appended to a chat card. Each line is {label,text}; a result and its next step are two lines. */
export function cardStatusHTML(lines,{className}={}){
 const rows=lines.map(line=>{const {label,rest}=statusLine(line);return `<p>${label?`<strong>${escapeHTML(label)}</strong>`:''}${escapeHTML(rest)}</p>`;});
 return `<div class="tpa-card-status${className?' '+className:''}" role="status">${rows.join('')}</div>`;
}

export function cardStatusElement(doc,lines){
 const block=doc.createElement('div');block.className='tpa-card-status';block.setAttribute('role','status');
 for(const line of lines){
  const row=doc.createElement('p'),{label,rest}=statusLine(line);
  if(label){const strong=doc.createElement('strong');strong.textContent=label;row.append(strong,rest);}
  else row.textContent=rest;
  block.append(row);
 }
 return block;
}

/**
 * PF2e's own button container; `onClick(event,button)`. `owner` marks a button only the
 * actor's owner may use. PF2e removes such a button for other users only on cards it
 * processes itself, so callers still render owner buttons for owners only.
 */
export function cardButtons(doc,buttons,{horizontal=false}={}){
 const section=doc.createElement('section');
 section.className=`message-buttons tpa-card-buttons${horizontal?' horizontal':''}`;
 for(const {label,title,owner=false,onClick} of buttons){
  const button=doc.createElement('button');button.type='button';button.textContent=label;
  if(title)button.title=title;
  if(owner)button.dataset.visibility='owner';
  button.addEventListener('click',event=>onClick(event,button));
  section.append(button);
 }
 return section;
}

function visibleMessage(messages,id){const message=messages?.get?.(id);return message?.id===id&&message.visible===true&&message.isContentVisible===true?message:null}
/**
 * Scroll V14's chat log to an existing visible message, loading older batches
 * when needed; never repost it. `@UUID[ChatMessage.id]` links do nothing in
 * 14.371, so cards point back to another card through this.
 */
export async function showChatMessage(id,{game=globalThis.game,chat=globalThis.ui?.chat,warn=text=>globalThis.ui?.notifications?.warn?.(text)}={}){
 const shown=await scrollToMessage(id,game,chat);
 if(!shown)warn('那条消息已删除或不可见。');
 return shown;
}

async function scrollToMessage(id,game,chat){
 const message=visibleMessage(game?.messages,id);if(!message||!chat)return false;
 const current=()=>visibleMessage(game.messages,id)===message;
 if(!chat.rendered){if(typeof chat.render!=='function')return false;await chat.render({force:true});if(!current())return false}
 if(!chat.rendered||typeof chat.activate!=='function')return false;chat.activate();if(!current())return false;
 const cards=()=>Array.from(chat.element?.querySelectorAll?.('.chat-log .message[data-message-id]')??[]);
 let card=cards().find(el=>el.dataset.messageId===id);
 if(!card){
  if(typeof chat.renderBatch!=='function')return false;
  const contents=game.messages.contents??[],target=contents.indexOf(message),indices=cards().map(el=>contents.findIndex(m=>m.id===el.dataset.messageId)).filter(i=>i>=0),oldest=indices.length?Math.min(...indices):contents.length;
  if(target<0||oldest<=target)return false;
  await chat.renderBatch(oldest-target+1);if(!current())return false;card=cards().find(el=>el.dataset.messageId===id);
 }
 if(!current()||typeof card?.scrollIntoView!=='function')return false;
 card.scrollIntoView({block:'center',behavior:'auto'});return true;
}
