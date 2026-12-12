// 主服 GM 的同步面板、角色目录上的入口按钮、登录时的待处理弹框和定时检查。面板上的操作只在 activeGM 的客户端可用，
// 和定时检查一样经 `exclusive` 排队写卡。
import { OWN_FLAG } from '../lib/rules.mjs';
import {currentModuleUsage, moduleUsageHTML, openModuleManagement} from './module-usage.mjs';
import { formatClock, formatTime } from '../lib/time.mjs';
import { getCopies, getMeta } from '../foundry/published.mjs';
import {
  applyNew, applyPending, campaignCards, exclusive, ignoreCopy, importNewFromWorking, lastCheck, otherCards,
  previewPending, pullWorking, replacementActors, replaceTarget, runApplyCheck, undoLast, unmappedFamiliars,
} from './apply.mjs';

const TITLE = '角色卡同步';
const CHECK_INTERVAL_MS = 60_000;
const PULL = '用建卡服现在的版本覆盖';
const RETRY = '<button type="button" data-action="retry">重新读取面板</button>';

const REASONS = {
  paused: '同步暂停，两服的规则版本不一致或尚未发布',
  stale: '主服等级已变，旧副本不能套用。忽略后不再提醒',
  pred: '副本基于其他版本，请先查看变动',
  'same-level': '同级修改，等 GM 确认',
  gap: '一次升多级，等 GM 确认',
  session: '有玩家在线或正在战斗，等 GM 套用',
  conflict: '两服改动有冲突，套用时按规则取值。可先点「查看变动」核对',
  error: '自动套用失败，请核对后手动重试',
  force: '整卡覆盖会替换主服的血量、物品和金币，保留主人经验',
};

const escape = text => foundry.utils.escapeHTML(String(text));
const errorMessage = error => (error instanceof Error ? error.message : String(error));
const actionable = item => item.reason !== 'paused';

function notifyError(prefix, error) {
  console.error(`taka-charsync | ${prefix}`, error);
  ui.notifications.error(`${prefix}：${escape(errorMessage(error))}`);
}

function copyLabel(copy) {
  if (copy.kind === 'new') return `新卡「${copy.name}」`;
  if (copy.kind === 'force') return copy.companions?.length ? `整卡副本（含 ${copy.companions.length} 个同伴）` : '整卡副本';
  return `${copy.level} 级副本`;
}

function describe(item) {
  if (item.reason === 'error' && !item.copy) return `检查失败，下次会重试（${item.message}）`;
  if (item.reason === 'pred' && item.message) return `${copyLabel(item.copy)}：暂时无法核对版本（${item.message}）`;
  const reason = REASONS[item.reason] ?? item.reason;
  const message = item.message ? `（${item.message}）` : '';
  return item.copy ? `${copyLabel(item.copy)}：${reason}${message}` : `${reason}${message}`;
}

function replacementNote(copy, replaceId) {
  if (!copy.replaces) return '待确认新增';
  return replaceId ? `玩家希望替换「${game.actors.get(replaceId).name}」` : '玩家希望替换旧卡，暂时找不到对应卡';
}

/** 检查一次（`runApplyCheck`），再刷新目录按钮上的角标和开着的面板。返回检查结果。 */
export async function checkNow(trigger) {
  const result = await runApplyCheck({trigger});
  refreshBadge();
  if (panel?.rendered) await panel.render();
  return result;
}

const activeCheck = () => game.users.activeGM?.isSelf ? lastCheck() : null;
const pendingCount = () => (activeCheck()?.pending ?? []).filter(actionable).length;

function refreshBadge() {
  const count = pendingCount();
  for (const badge of document.querySelectorAll('.taka-charsync-panel-button .taka-charsync-badge')) {
    badge.textContent = String(count);
    badge.hidden = count === 0;
  }
}

/** `renderActorDirectory` 钩子：GM 在角色目录顶部的按钮下面多一行「角色卡同步」，角标是待处理的项数。 */
export function addPanelButton(app, html) {
  if (!game.user.isGM) return;
  const actions = html.querySelector('.directory-header .header-actions');
  if (!actions || html.querySelector('.taka-charsync-panel-button')) return;
  const row = document.createElement('div');
  row.className = 'header-actions action-buttons flexrow';
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'taka-charsync-panel-button';
  const count = pendingCount();
  button.innerHTML = `<i class="fa-solid fa-arrows-rotate" inert></i><span>${TITLE}</span>`
    + `<span class="taka-charsync-badge"${count ? '' : ' hidden'}>${count}</span>`;
  button.addEventListener('click', () => openPanel());
  row.append(button);
  actions.after(row);
}

/** GM 登录后调一次：马上检查，有要处理的就弹框；之后每 60 秒检查一次，新出现的只加角标。 */
export function startChecks() {
  // 模组启用了、世界还没配同步数据目录：每分钟都会读失败，提示一次就不再检查
  if (!game.settings.get('taka-charsync', 'publishDir')) {
    console.warn('taka-charsync | 本世界没有设置同步数据目录（publishDir），不检查建卡服的副本');
    return;
  }
  checkNow('ready')
    .then(result => (result.pending.some(actionable) ? showPendingDialog(result.pending) : undefined))
    .catch(error => console.error('taka-charsync | 登录时的同步检查失败', error));
  setInterval(() => {
    checkNow('tick').catch(error => console.error('taka-charsync | 定时同步检查失败', error));
  }, CHECK_INTERVAL_MS);
}

// 新卡要单独确认，旧副本只能忽略，报过错的项留在面板里处理。
const appliesInBulk = item => item.copy && item.copy.kind !== 'new' && item.reason !== 'stale' && item.reason !== 'paused' && !item.message;

async function confirmNewCard({name, cardId, copy = null}, replaceId) {
  const meta = await getMeta();
  if (!meta) throw new Error('读不到同步数据，请刷新同步面板');
  const companions = copy
    ? await Promise.all((copy.companions ?? []).map(async entry => {
      const companion = (await getCopies(entry.sourceId)).find(candidate => candidate.copyId === entry.copyId && candidate.rev === entry.rev);
      return companion?.name ?? entry.sourceId;
    }))
    : (await unmappedFamiliars(meta, cardId)).map(entry => entry.working.doc.name);
  const archived = replaceId ? replacementActors(meta, replaceId).map(actor => actor.name) : [];
  const names = values => values.map(value => `「${escape(value)}」`).join('、');
  return {
    window: {title: replaceId ? '替换角色卡' : '新增角色卡'},
    content: `<p>将在本团新建主人「${escape(name)}」${companions.length ? `及同伴${names(companions)}` : ''}，所有者使用卡主在本团的账号。</p>`
      + (archived.length ? `<p>旧卡及同伴${names(archived)}将一起移进「charsync 归档」，保留旧卡内容并停止同步。</p>` : ''),
    yes: {label: replaceId ? '新建并归档旧卡' : '新增整组卡'}, no: {label: '取消'},
  };
}

function confirmUndo(actor, applied) {
  const names = ids => ids.map(id => `「${escape(game.actors.get(id)?.name ?? id)}」`).join('、');
  return {
    window: {title: '恢复到套用前'},
    content: `<p>恢复「${escape(actor.name)}」${applied.companions?.length ? `及同伴${names(applied.companions)}` : ''}到 ${formatTime(applied.at)} 套用前，套用后的改动会丢失。</p>`
      + (applied.createdCompanions?.length ? `<p>那次新建的同伴${names(applied.createdCompanions)}将被删除。</p>` : ''),
    yes: {label: '恢复'}, no: {label: '取消'},
  };
}

function confirmOverwrite(actor, copy = null) {
  const name = escape(actor.name);
  const source = copy
    ? `用玩家提交的${escape(copyLabel(copy))}覆盖「${name}」。`
    : `用建卡服最新发布的工作卡覆盖「${name}」和同伴，包括玩家尚未提交的改动。`;
  return {
    window: {title: copy ? '整卡覆盖' : PULL},
    content: `<p>${source}</p><p>${REASONS.force}。主服上未同步的改动会丢失。可在面板恢复到本次套用前。</p>`,
    yes: {label: '覆盖主服卡'}, no: {label: '取消'},
  };
}

// 弹框打开后或排队期间，负责同步的 GM 可能已更换。已经开始的写入仍由原客户端完成。
function runAsActiveGM(task) {
  return exclusive(() => game.users.activeGM?.isSelf ? task() : 'handoff');
}

function handoffNotice() {
  refreshBadge();
  const gm = game.users.activeGM;
  ui.notifications.warn(gm ? `已停止处理，请由 ${escape(gm.name)} 接手同步。` : '已停止处理，请等负责同步的 GM 上线。');
}

async function applyAll(items) {
  const failures = [];
  let done = 0, skipped = 0;
  for (const item of items) {
    try {
      const result = await runAsActiveGM(() => applyPending(item));
      if (result === 'handoff') {
        handoffNotice();
        break;
      }
      if (result === 'already') skipped++;
      else done++;
    } catch (error) {
      console.error('taka-charsync | 套用失败', error);
      failures.push(`${game.actors.get(item.actorId)?.name ?? item.copy.name}：${errorMessage(error)}`);
    }
  }
  const counts = [];
  if (done) counts.push(`已套用 ${done} 项`);
  if (skipped) counts.push(`跳过 ${skipped} 项已处理的副本`);
  if (failures.length) {
    counts.push(`${failures.length} 项失败：${escape(failures.join('；'))}`);
    ui.notifications.error(counts.join('，'));
  } else if (counts.length) ui.notifications.info(counts.join('，'));
  await checkNow('tick');
}

/** 登录时按实际批量范围列出待办。逐张看打开面板，规则版本不一致的暂停项不列。 */
export async function showPendingDialog(pending) {
  const items = pending.filter(actionable);
  if (!items.length) return;
  const bulk = items.filter(appliesInBulk);
  const review = items.filter(item => !appliesInBulk(item));
  let meta;
  if (review.some(item => item.copy?.replaces)) {
    try {
      meta = await getMeta();
    } catch (error) {
      console.warn('taka-charsync | 暂时无法核对替换的旧卡', error);
    }
  }
  const line = item => {
    if (item.copy?.kind === 'new') {
      const replaceId = meta ? replaceTarget(meta, item.copy) : null;
      return `<li>${escape(copyLabel(item.copy))}：${escape(replacementNote(item.copy, replaceId))}</li>`;
    }
    const name = game.actors.get(item.actorId)?.name ?? item.copy?.name ?? item.actorId;
    return `<li>「${escape(name)}」${escape(describe(item))}</li>`;
  };
  const sections = [];
  const buttons = [{action: 'review', label: '逐张看', default: true}];
  if (bulk.length) {
    const force = bulk.some(item => item.copy.kind === 'force');
    const label = force && bulk.length === 1 ? '整卡覆盖 1 项' : `套用 ${bulk.length} 项${force ? '（含整卡覆盖）' : ''}`;
    sections.push(`<strong>可套用 ${bulk.length} 项</strong><ul>${bulk.map(line).join('')}</ul>`);
    buttons.push({action: 'all', label, style: {flexBasis: 'auto'}});
  }
  if (review.length) sections.push(`<strong>${review.length} 项需在面板逐张处理</strong><ul>${review.map(line).join('')}</ul>`);
  buttons.push({action: 'later', label: '以后再说'});
  const choice = await foundry.applications.api.DialogV2.wait({
    window: {title: `${TITLE}：有 ${items.length} 项待处理`},
    position: {width: 520},
    content: `<div class="taka-charsync-review">${sections.join('')}</div>`,
    buttons,
  });
  try {
    if (choice === 'all' && bulk.length) await applyAll(bulk);
    else if (choice === 'review') await openPanel();
  } catch (error) {
    notifyError('无法刷新同步面板', error);
  }
}

let panel = null;

/** 打开（已开着就刷新并提到最前）同步面板。 */
export async function openPanel() {
  panel ??= new SyncPanel();
  if (!lastCheck() && game.users.activeGM?.isSelf) {
    try {
      await checkNow('tick');
    } catch (error) {
      notifyError('同步检查失败', error);
    }
  }
  await panel.render({force: true});
  panel.bringToFront();
  return panel;
}

const {ApplicationV2} = foundry.applications.api;

class SyncPanel extends ApplicationV2 {
  static DEFAULT_OPTIONS = {
    id: 'taka-charsync-panel',
    classes: ['taka-charsync-panel'],
    window: {title: TITLE, icon: 'fa-solid fa-arrows-rotate', resizable: true},
    position: {width: 600, height: 640},
    actions: {
      run(event, target) {
        return this.runAction(target);
      },
      retry(event, target) {
        target.disabled = true;
        // checkNow 可能自动套用升级，这里只重读面板。
        return this.render();
      },
    },
  };

  // 本次渲染的按钮，按钮上的 data-index 指向这里
  #handlers = [];
  #busy = false;

  #button(label, key, handler) {
    const index = this.#handlers.push(handler) - 1;
    const disabled = this.#busy || !game.users.activeGM?.isSelf ? ' disabled' : '';
    return `<button type="button" data-action="run" data-index="${index}" data-review-key="${escape(key)}"${disabled}>${escape(label)}</button>`;
  }

  async _renderHTML() {
    this.#handlers = [];
    const body = document.createElement('div');
    body.className = 'taka-charsync-panel-body';
    let meta;
    try {
      meta = await getMeta();
    } catch (error) {
      body.innerHTML = `<p>读不到同步数据（${escape(errorMessage(error))}）。</p>${RETRY}`;
      return body;
    }
    if (!meta) {
      body.innerHTML = `<p>未找到同步数据（meta.json），请等引擎发布后再试。</p>${RETRY}`;
      return body;
    }
    let working = [], workingError;
    try {
      working = await otherCards(meta);
    } catch (error) {
      workingError = errorMessage(error);
    }
    const check = activeCheck();
    const pending = check?.pending ?? [];
    const parts = [];
    if (!game.users.activeGM?.isSelf) {
      const gm = game.users.activeGM;
      const owner = gm ? `由 ${escape(gm.name)} 检查并套用副本。` : '暂时没有负责同步的 GM。';
      parts.push(`<p class="taka-charsync-note">${owner}此处只读，未检查待办。</p>`);
    } else if (check) {
      parts.push(`<p class="taka-charsync-note">上次检查 ${formatTime(check.at)}</p>`);
    }

    const cards = campaignCards(meta);
    const synced = new Set(Object.values(meta.cards ?? {}).filter(card => card.world === game.world.id).map(card => card.mainId));
    const actors = game.actors.contents.filter(actor => {
      const own = actor._source.flags?.[OWN_FLAG] ?? {};
      return !own.retired && (synced.has(actor.id) || own.charId || own.applied);
    });
    const modules = moduleUsageHTML(currentModuleUsage(actors));
    if (modules) {
      parts.push('<section><h3>同步角色的模组提示</h3>', modules,
        this.#button('打开模组管理', 'modules', {manageModules: true}),
        '<p class="taka-charsync-note">由 GM 在模组管理中勾选并确认依赖；保存后按 Foundry 提示重载世界。</p></section>');
    }
    parts.push('<section><h3>本团的卡</h3>');
    if (!cards.length) parts.push('<p>本团还没有对应到建卡服的卡。</p>');
    for (const entry of cards) parts.push(this.#cardRow(meta, entry, check));
    parts.push('</section>');

    const newItems = pending.filter(item => item.reason === 'new');
    if (newItems.length) {
      parts.push('<section><h3>建卡服提交的新卡</h3>');
      for (const item of newItems) parts.push(this.#newCopyRow(meta, item));
      parts.push('</section>');
    }

    const submitted = new Set(newItems.map(item => item.copy.cardId));
    if (workingError) parts.push(`<p>读不到建卡服的其他卡（${escape(workingError)}）。</p>`, RETRY);
    const others = working.filter(card => !submitted.has(card.cardId));
    if (others.length) {
      parts.push('<section><h3>建卡服上本团玩家的其他卡</h3>');
      for (const card of others) parts.push(this.#otherRow(meta, card, cards));
      parts.push('</section>');
    }
    body.innerHTML = parts.join('');
    return body;
  }

  _replaceHTML(result, content) {
    // 轮询时名单和操作顺序都可能变化。只把焦点交还给原版本的同一操作，保留屏幕上的相对位置。
    const next = new Map([...result.querySelectorAll('[data-review-key]')].map(el => [el.dataset.reviewKey, el]));
    const active = content.ownerDocument.activeElement;
    const bounds = content.getBoundingClientRect();
    let focus, anchor;
    for (const el of content.querySelectorAll('[data-review-key]')) {
      const replacement = next.get(el.dataset.reviewKey);
      if (!replacement) continue;
      if (el.tagName === 'SUMMARY') replacement.parentElement.open = el.parentElement.open;
      if (el === active && !replacement.disabled) focus = replacement;
      if ((anchor || !content.scrollTop) && el !== active) continue;
      const rect = el.getBoundingClientRect();
      if (rect.bottom > bounds.top && rect.top < bounds.bottom) {
        anchor = {replacement, top: el.offsetTop - content.scrollTop};
      }
    }
    content.replaceChildren(result);
    if (anchor) content.scrollTop = anchor.replacement.offsetTop - anchor.top;
    focus?.focus({preventScroll: true});
  }

  #cardRow(meta, {cardId, card, actor}, check) {
    const source = actor._source;
    const level = source.system.details?.level?.value ?? '?';
    const xp = source.system.details?.xp;
    const {applied} = source.flags?.[OWN_FLAG] ?? {};
    const items = (check?.pending ?? []).filter(item => item.actorId === actor.id);
    const waiting = (check?.waiting ?? []).find(item => item.actorId === actor.id);

    const status = [];
    if (applied) status.push(`最近一次套用：${formatTime(applied.at)}`);
    if (waiting) status.push(`${copyLabel(waiting.copy)}等经验满`);
    if (!items.length && !waiting && game.users.activeGM?.isSelf) {
      status.push(check?.checkedActorIds.includes(actor.id) ? '没有待处理的副本' : '尚未检查，等待下一轮同步');
    }
    const companions = (card.companions ?? []).map(id => meta.cards[id]?.mainId && game.actors.get(meta.cards[id].mainId)?.name)
      .filter(Boolean);

    const entries = items.map(item => {
      const buttons = [];
      const key = item.copy && `${actor.id}:${item.copy.copyId}:${item.copy.rev}:${item.reason}`;
      if (item.reason === 'stale') {
        buttons.push(this.#button('忽略此副本', `ignore:${key}`, {run: () => ignoreCopy(actor, item.copy)}));
      } else if (item.copy) {
        buttons.push(this.#button('查看变动', `preview:${key}`, {preview: item}));
        const force = item.copy.kind === 'force';
        buttons.push(this.#button(force ? '整卡覆盖' : '套用', `apply:${key}`, {
          confirm: force ? () => confirmOverwrite(actor, item.copy) : null,
          run: () => applyPending(item),
        }));
      }
      return `<li class="taka-charsync-item" data-reason="${escape(item.reason)}"><span>${escape(describe(item))}</span>`
        + `<span class="taka-charsync-actions">${buttons.join('')}</span></li>`;
    });

    const actions = [];
    const undoPath = applied?.undoPath;
    if (undoPath) actions.push(this.#button('恢复到套用前', `undo:${actor.id}:${applied.at}`, {
      confirm: () => confirmUndo(actor, applied),
      run: () => {
        // 确认期间可能已经自动套用了下一份副本，旧确认不能撤销新的套用。
        if (game.actors.get(actor.id) !== actor || actor._source.flags?.[OWN_FLAG]?.applied?.undoPath !== undoPath) {
          return 'undo-changed';
        }
        return undoLast(actor);
      },
    }));
    const working = meta.working?.[cardId];
    if (working) {
      actions.push(this.#button(`${PULL}（读取于 ${formatClock(working.readAt)}）`, `pull:${actor.id}:${cardId}:${working.hash}`, {
        confirm: () => confirmOverwrite(actor),
        run: () => pullWorking(actor),
      }));
    }

    return `<div class="taka-charsync-card" data-actor-id="${actor.id}" data-review-key="actor:${actor.id}">`
      + `<header><strong>${escape(actor.name)}</strong><span>等级 ${escape(level)}`
      + `${xp ? ` · 经验 ${escape(xp.value)}/${escape(xp.max)}` : ''}</span></header>`
      + (status.length ? `<p class="taka-charsync-status">${escape(status.join('；'))}</p>` : '')
      + (companions.length ? `<p class="taka-charsync-status">同伴：${escape(companions.join('、'))}</p>` : '')
      + (entries.length ? `<ul class="taka-charsync-pending">${entries.join('')}</ul>` : '')
      + (actions.length ? `<div class="taka-charsync-actions">${actions.join('')}</div>` : '')
      + '</div>';
  }

  #newCopyRow(meta, item) {
    const {copy} = item;
    const key = `new:${copy.copyId}:${copy.rev}`;
    const confirmation = replaceId => () => confirmNewCard({name: copy.name, cardId: copy.cardId, copy}, replaceId);
    const buttons = [this.#button('新增', `add:${key}`, {confirm: confirmation(null), run: () => applyNew(copy, {replaceId: null, meta})})];
    const replaceId = replaceTarget(meta, copy);
    if (replaceId) {
      const name = game.actors.get(replaceId).name;
      buttons.push(this.#button(`替换〈${name}〉`, `replace:${key}:${replaceId}`, {
        confirm: confirmation(replaceId), run: () => applyNew(copy, {replaceId, meta}),
      }));
    }
    buttons.push(this.#button('查看变动', `preview:${key}`, {preview: item}));
    return `<div class="taka-charsync-card" data-card-id="${escape(copy.cardId)}" data-review-key="${escape(key)}">`
      + `<header><strong>${escape(copy.name)}</strong><span>等级 ${escape(copy.level)}</span></header>`
      + `<p class="taka-charsync-status">${escape(replacementNote(copy, replaceId))}</p>`
      + `<div class="taka-charsync-actions">${buttons.join('')}</div></div>`;
  }

  #otherRow(meta, card, campaign) {
    const key = `working:${card.cardId}:${card.hash}`;
    const confirmation = replaceId => () => confirmNewCard(card, replaceId);
    const buttons = [this.#button('新增', `add:${key}`, {
      confirm: confirmation(null), run: () => importNewFromWorking(card.cardId, {replaceId: null}),
    })];
    for (const {card: mapped, actor} of campaign) {
      if (mapped.charOwner !== card.owner) continue;
      buttons.push(this.#button(`替换〈${actor.name}〉`, `replace:${key}:${actor.id}`, {
        confirm: confirmation(actor.id), run: () => importNewFromWorking(card.cardId, {replaceId: actor.id}),
      }));
    }
    return `<div class="taka-charsync-card taka-charsync-other" data-card-id="${escape(card.cardId)}" data-review-key="${escape(key)}">`
      + `<header><strong>${escape(card.name)}</strong><span>等级 ${escape(card.level ?? '?')}</span></header>`
      + `<p class="taka-charsync-status">工作卡读取于 ${formatTime(card.readAt)}</p>`
      + `<div class="taka-charsync-actions">${buttons.join('')}</div></div>`;
  }

  async runAction(target) {
    if (target.isConnected === false || target.disabled || this.#busy) return;
    // 重读数据期间旧按钮仍可见，但对应的操作已清空，不能在刷新后按旧序号重放。
    if (!this.#handlers.length) return ui.notifications.info('同步面板正在刷新，请稍后再试。');
    const handler = this.#handlers[Number(target.dataset.index)];
    if (!handler) return;
    if (!game.users.activeGM?.isSelf) {
      handoffNotice();
      return this.render();
    }
    if (handler.preview) return showPreview(handler.preview);
    if (handler.manageModules) return openModuleManagement();
    this.#busy = true;
    let completed = false;
    for (const button of this.element.querySelectorAll('button[data-action="run"]')) button.disabled = true;
    try {
      if (handler.confirm) {
        const confirmation = typeof handler.confirm === 'function' ? await handler.confirm() : handler.confirm;
        if (!(await foundry.applications.api.DialogV2.confirm(confirmation))) return;
      }
      const result = await runAsActiveGM(handler.run);
      if (result === 'handoff') return handoffNotice();
      if (result === 'undo-changed') return ui.notifications.warn('套用记录已变，未恢复。请核对当前版本后重新确认。');
      completed = true;
      if (result === 'already') ui.notifications.info('这份副本已经套用过了');
      await checkNow('tick');
    } catch (error) {
      notifyError(completed ? '操作已完成，后续检查失败' : '同步操作失败', error);
    } finally {
      this.#busy = false;
      if (this.rendered) await this.render();
    }
  }
}

async function showPreview(item) {
  try {
    const html = await previewPending(item);
    await foundry.applications.api.DialogV2.prompt({
      window: {title: `变动：${copyLabel(item.copy)}`},
      content: html || '<p>没有变动。</p>',
      ok: {label: '关闭'},
    });
  } catch (error) {
    notifyError('读不出这份副本的变动', error);
  }
}
