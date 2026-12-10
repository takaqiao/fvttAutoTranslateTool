import test from 'node:test';
import assert from 'node:assert/strict';
import {cardStatusHTML,cardStatusElement} from '../scripts/card-markup.mjs';
import {usageStatusHTML} from '../scripts/usage-events.mjs';

function fakeDocument(){
 return {createElement(tag){return {tag,children:[],text:'',
  get textContent(){return this.text+this.children.map(node=>typeof node==='string'?node:node.textContent).join('')},set textContent(value){this.text=value;this.children=[]},
  setAttribute(name,value){this[name]=value},append(...nodes){this.children.push(...nodes)}}}};
}
const rows=block=>block.children.map(row=>row.textContent);

test('a status text that already opens with its label shows the label once',()=>{
 assert.equal(cardStatusHTML([{label:'已取消',text:'已取消，法术和充能都没有消耗。'}]),
  '<div class="tpa-card-status" role="status"><p><strong>已取消</strong>，法术和充能都没有消耗。</p></div>');
 assert.equal(cardStatusHTML([{label:'已取消',text:'已取消。'}]),'<div class="tpa-card-status" role="status"><p><strong>已取消</strong>。</p></div>');
 assert.equal(cardStatusHTML([{label:'下一步',text:'下一步请 GM 确认。'}]),'<div class="tpa-card-status" role="status"><p><strong>下一步</strong>请 GM 确认。</p></div>');
 const block=cardStatusElement(fakeDocument(),[{label:'已取消',text:'已取消能力选择。'},{label:'下一步',text:'在伤害卡上应用伤害。'},{text:'只有正文。'}]);
 assert.deepEqual(rows(block),['已取消能力选择。','下一步：在伤害卡上应用伤害。','只有正文。']);
 assert.equal(block.children[0].children[0].textContent,'已取消','the label stays bold');
});

test('a cancelled usage card does not repeat its status word',()=>{
 assert.equal(usageStatusHTML({status:'cancelled',result:'已取消，法术和充能都没有消耗。'}),
  '<div class="tpa-card-status third-party-usage-result" role="status"><p><strong>已取消</strong>，法术和充能都没有消耗。</p></div>');
 assert.equal(usageStatusHTML({status:'done',result:'已完成两次打击尝试，2次命中。'}),
  '<div class="tpa-card-status third-party-usage-result" role="status"><p><strong>已完成</strong>两次打击尝试，2次命中。</p></div>');
 assert.equal(usageStatusHTML({status:'cancelled',result:'第二次攻击已取消。'}),
  '<div class="tpa-card-status third-party-usage-result" role="status"><p><strong>已取消</strong>：第二次攻击已取消。</p></div>','a label in the middle of the text keeps the colon');
});
