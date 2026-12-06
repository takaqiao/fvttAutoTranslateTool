import {registerLegacyCompat} from './scripts/compat/legacy.mjs';
import {installItemNameFastPath} from './scripts/patches/item-name.mjs';
import {installSundryPatch,prepareSundryPatch} from './scripts/patches/sundry.mjs';
import {installTimestampPatch} from './scripts/patches/timestamps.mjs';
import {installChatDeleteCoalescing} from './scripts/patches/chat.mjs';
import {installTokenizerChatPortraitPatch} from './scripts/patches/tokenizer-chat.mjs';
import {registerDsnQualitySettings,installDsnQualityLocks} from './scripts/patches/dsn-quality.mjs';
import {installTurnLifecyclePatch,prepareTurnLifecyclePatch} from './scripts/patches/turn-lifecycle.mjs';
import {installDsnChatRecovery} from './scripts/patches/dsn-chat.mjs';
import {installTokenDirectoryPerformancePatch} from './scripts/patches/token-directory-performance.mjs';
import {installCalendariaHudPatch} from './scripts/patches/calendaria-hud.mjs';
import {installCalendariaPartyRestPatch} from './scripts/patches/calendaria-party-rest.mjs';
import {installToolbeltCoverPatch} from './scripts/patches/toolbelt-cover.mjs';
import {installToolbeltSplitLayoutPatch} from './scripts/patches/toolbelt-split-layout.mjs';
import {installBobTileCachePatch} from './scripts/patches/bob-tile-cache.mjs';
import {installHudTrackerPatch} from './scripts/patches/hud-tracker.mjs';
import {installItemActivationsCnPatch} from './scripts/patches/item-activations-cn.mjs';
import {installTokenImageScalePatch} from './scripts/patches/token-image-scale.mjs';
import {installPackageMacroCopiesPatch} from './scripts/patches/package-macro-copies.mjs';
import {installTokenTextureCapPatch} from './scripts/patches/token-texture-cap.mjs';
import {installLagRecorderResumePatch} from './scripts/patches/lag-recorder-resume.mjs';
import {installStealthyHideSlugsPatch} from './scripts/patches/stealthy-hide-slugs.mjs';
import {installChatOffscreenPatch} from './scripts/patches/chat-offscreen.mjs';

const ID='av-v14-hotfix';
const state={version:'0.6.42',patches:{patreon:{status:'retired',detail:'Upstream 3.2.29 includes the relationship refresh guards.'},wayfinderFog:{status:'retired',detail:'Wayfinder 14.1.1 replaced the old fog implementation; the 14.0.1 adapter is retired.'},grid:{status:'retired',detail:'Use Grid 2.3.1 distance and undrawn-token aura handling.'},bbmmLocks:{status:'retired',detail:'Use BBMM 1.4.11 submenu hard locks and notifications.'},babele:{status:'retired',detail:'Translation 3.2.3 replaces changed document index entries itself.'},duration:{status:'retired',detail:'The timestamp formatter cache saved a few milliseconds per refresh and no longer matched core 14.369.'},legacyAdventureSettings:{status:'retired',detail:'The Murder in Metal City importer setting pre-registration is retired; legacy keeps the chat type and scene field migrations.'},soundStop:{status:'retired',detail:'Core 14.370 _stop stops a buffer source in the STOPPING state itself (core #14763).'},turnLifecycleReaction:{status:'retired',detail:'No world enables Reaction Checker; turnLifecycle keeps the Sustain and Summons parts.'},battleFormSize:{status:'retired',detail:'PF2e 8.7.1 applies a battle form size in beforePrepareData, before the token size is queued (PF2e #23678).'}}};
// Patches report under their own names; status keys follow the world switches.
const ALIASES={'legacy-compat':'legacy','turn-lifecycle':'turnLifecycle'};
// Everything else means a repair that should be running is not, and is warned about.
const QUIET=new Set(['installed','registered','retired','disabled','ready','initializing','already-installed','already-registered','waiting-dsn','inactive','inactive-dsn','inactive-bbmm','unsupported-system']);
const QUIET_REASONS=new Set(['module-inactive','feature-disabled','unsupported-system','no-generated-name-sample','upstream-fixed']);
const SUBSTATUS=['chatStatus','sceneStatus','queueStatus','queueCompletionStatus','modelStatus'];
const signatures=new Map();
function gaps(data){
  const found=[],check=(label,status,reason)=>{
    if(status===undefined||QUIET.has(status)||(status==='skipped'&&QUIET_REASONS.has(reason)))return;
    found.push(label+status+(reason?` (${reason})`:''));
  };
  // A feature with independent parts is judged part by part.
  if(data.parts)for(const [key,part] of Object.entries(data.parts))check(key+' ',part?.status,part?.reason);
  else check('',data.status,data.reason);
  for(const key of SUBSTATUS)check(key+' ',data[key]);
  return found;
}
const report=(feature,status,detail)=>{
  const {restore,...data}=typeof feature==='object'?feature:{feature,status,...(detail!==undefined?{detail}: {})};
  const key=data.feature=ALIASES[data.feature]??data.feature;
  state.patches[key]=data;
  // Counters and hook ids change without the outcome changing; log each outcome once.
  const signature=JSON.stringify([data.status,data.reason,data.detail,...SUBSTATUS.map(name=>data[name]),data.parts&&Object.entries(data.parts).map(([name,part])=>[name,part?.status,part?.reason])]);
  if(signatures.get(key)===signature)return;
  signatures.set(key,signature);
  const missing=gaps(data);
  if(missing.length)return console.warn(`${ID} | ${key} is not active: ${missing.join('; ')}`,data.detail??'');
  // Say why something expected is idle, and which parts of an installed repair are still waiting.
  const notes=[data.reason,...SUBSTATUS.filter(name=>data[name]!==undefined&&data[name]!=='installed').map(name=>`${name} ${data[name]}`),
    ...Object.entries(data.parts??{}).filter(([,part])=>part?.status!=='installed').map(([name,part])=>`${name} ${part?.reason??part?.status}`)].filter(Boolean);
  console.info(`${ID} | ${key}: ${data.status}${notes.length?` (${notes.join(', ')})`:''}`,data.detail??'');
};
const enabled=key=>game.settings.get(ID,key);
const run=async(key,fn)=>{try{if(!enabled(key))return report(key,'disabled');await fn();}catch(error){report(key,'failed',String(error));console.error(`${ID} | ${key}`,error);}};
const status=()=>{
  const copy=structuredClone(state),runtime=copy.patches.runtime;
  if(runtime?.status==='initializing')runtime.waitedMs=Date.now()-runtime.since;
  return copy;
};

Hooks.once('init',()=>{
  for(const [key,name] of Object.entries({legacy:'旧导入器数据兼容',itemNames:'PF2e 物品名称性能优化',sundry:'Sundry 效果图标刷新优化',timestamps:'聊天时间戳 DOM 更新优化',chat:'批量删除聊天性能优化',tokenizerChat:'Tokenizer2 聊天头像缩放与遮罩修正',dsnQualityLocks:'BBMM / DsN 画质硬锁适配',turnLifecycle:'共享回合与奴仆到期兼容修正',dsnChat:'DsN 动画失败后恢复聊天与队列',tokenDirectory:'原生 Token 目录移动更新优化',tokenDirectoryHidden:'原生 Token 目录：侧栏看不见时延后重绘（需同时开启上一项）',calendariaHud:'Calendaria HUD 文本更新优化',calendariaPartyRest:'Calendaria：PF2e 团队休息只推进一次时间',toolbeltCover:'Toolbelt 自动掩护：开着的门与潜行重复加值修正',toolbeltSplitLayout:'Toolbelt 拆分叠放物品：渲染角色卡时不再逐行强制排版',bobTileCache:'亵渎堡垒地图：卸载久未看到的瓦片',hudTracker:'PF2e HUD 浮动先攻栏：合并重绘、内容不变不重画',itemActivationsCn:'Item Activations：中文描述生成的启动项去掉多余破折号、补上特征',tokenImageScale:'PF2e：未开自动缩放的 Token 也套用 TokenImage 的缩放（#23627）',packageMacroCopies:'核心 14.371：模组复制执行的系统/模组合集宏免审批（绕梁组曲等）',tokenTextureCap:'Token 图片：长边超过 2048 像素的加载时等比缩小（省内存和显存，不改文件和世界数据）',lagRecorderResume:'卡顿记录仪：页面刷新后自动接着记（只对 GM，停止记录后不再续）',stealthyHideSlugs:'PF2e Stealthy：补上藏匿结算缺的 SLUGS，掷藏匿时不再报错',chatOffscreen:'聊天栏：滚出视野的消息卡片不参与样式和排版（聊天多了不再拖慢整页）'}))
    game.settings.register(ID,key,{name,scope:'world',config:true,type:Boolean,default:true,requiresReload:true});
  game.modules.get(ID).api={status};
  // World documents, tokens included, are prepared before setup; this applies while they are.
  void run('tokenImageScale',()=>installTokenImageScalePatch({moduleId:ID,report}));
  // Before any module can run a copied macro.
  void run('packageMacroCopies',()=>installPackageMacroCopiesPatch({moduleId:ID,report}));
  // The first canvas draw, before ready, loads the token images of the viewed level.
  void run('tokenTextureCap',()=>installTokenTextureCapPatch({report}));
  // Runs the recorder macro at ready when the page it was recording on was reloaded.
  void run('lagRecorderResume',()=>installLagRecorderResumePatch({moduleId:ID,report}));
  // Stealthy resolves a Hide check on the roller's own client, from ready on; the source is read from here.
  void run('stealthyHideSlugs',()=>installStealthyHideSlugsPatch({report}));
  // A style sheet; the chat log renders its first batch after setup.
  void run('chatOffscreen',()=>installChatOffscreenPatch({report}));
  void run('dsnQualityLocks',()=>registerDsnQualitySettings({report}));
});

Hooks.once('setup',async()=>{
  // Install the quality bridge before upstream ready synchronization.
  void run('dsnQualityLocks',()=>installDsnQualityLocks({moduleId:ID,report}));
  // Register synchronously in setup so the first chat history render is covered.
  void run('tokenizerChat',()=>installTokenizerChatPortraitPatch({moduleId:ID,report}));
  // The chat log binds its periodic refresh on first render, right after setup.
  void run('timestamps',()=>installTimestampPatch({moduleId:ID,report}));
  void run('tokenDirectory',()=>installTokenDirectoryPerformancePatch({moduleId:ID,report,deferHidden:enabled('tokenDirectoryHidden')}));
  void run('calendariaHud',()=>installCalendariaHudPatch({moduleId:ID,report}));
  void run('calendariaPartyRest',()=>installCalendariaPartyRestPatch({moduleId:ID,report}));
  // Toolbelt builds its tools at load and only computes cover at roll or highlight time.
  void run('toolbeltCover',()=>installToolbeltCoverPatch({report}));
  // Toolbelt registers its sheet hook in ready; this one has to run ahead of it.
  void run('toolbeltSplitLayout',()=>installToolbeltSplitLayoutPatch({report}));
  // The tracker is adopted on its first render; the tile budget checks the canvas on a timer.
  void run('hudTracker',()=>installHudTrackerPatch({report}));
  void run('bobTileCache',()=>installBobTileCachePatch({report}));
  // Item Activations creates its actions from ready on.
  void run('itemActivationsCn',()=>installItemActivationsCnPatch({report}));
  // Register before DsN starts its ready-time model preloads.
  void run('dsnChat',()=>installDsnChatRecovery({report}));
  await run('legacy',()=>registerLegacyCompat({moduleId:ID,registerWrapper:(target,fn,type)=>libWrapper.register(ID,target,fn,type),report}));
});

Hooks.once('ready',()=>queueMicrotask(async()=>{
  const started=Date.now();
  // Name the step in progress so a stalled chain is distinguishable from a slow one.
  const step=async(key,fn)=>{state.patches.runtime={status:'initializing',step:key,since:Date.now()};await run(key,fn);};
  await step('itemNames',()=>installItemNameFastPath({report}));
  await step('sundry',async()=>{await prepareSundryPatch();return installSundryPatch({report});});
  await step('turnLifecycle',async()=>{await prepareTurnLifecyclePatch();return installTurnLifecyclePatch({report});});
  await step('dsnChat',()=>installDsnChatRecovery({report}));
  await step('chat',()=>installChatDeleteCoalescing({moduleId:ID,report}));
  report({feature:'runtime',status:'ready',elapsedMs:Date.now()-started});
  const missing=Object.entries(state.patches).flatMap(([key,data])=>gaps(data).map(text=>`${key}: ${text}`));
  if(missing.length)console.warn(`${ID} | ${missing.length} repair(s) not active after startup: ${missing.join(' | ')}`);
}));
