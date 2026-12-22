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
import {installSpeakerBordersPatch} from './scripts/patches/speaker-borders.mjs';
import {installCollapsedPlaylistsPatch} from './scripts/patches/collapsed-playlists.mjs';

const ID='av-v14-hotfix';
const state={version:'0.6.45',patches:{patreon:{status:'retired',detail:'Upstream 3.2.29 includes the relationship refresh guards.'},wayfinderFog:{status:'retired',detail:'Wayfinder 14.1.1 replaced the old fog implementation; the 14.0.1 adapter is retired.'},grid:{status:'retired',detail:'Use Grid 2.3.1 distance and undrawn-token aura handling.'},bbmmLocks:{status:'retired',detail:'Use BBMM 1.4.11 submenu hard locks and notifications.'},babele:{status:'retired',detail:'Translation 3.2.3 replaces changed document index entries itself.'},duration:{status:'retired',detail:'The timestamp formatter cache saved a few milliseconds per refresh and no longer matched core 14.369.'},legacyAdventureSettings:{status:'retired',detail:'The Murder in Metal City importer setting pre-registration is retired; legacy keeps the chat type and scene field migrations.'},soundStop:{status:'retired',detail:'Core 14.370 _stop stops a buffer source in the STOPPING state itself (core #14763).'},turnLifecycleReaction:{status:'retired',detail:'No world enables Reaction Checker; turnLifecycle keeps the Sustain and Summons parts.'},battleFormSize:{status:'retired',detail:'PF2e 8.7.1 applies a battle form size in beforePrepareData, before the token size is queued (PF2e #23678).'}}};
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
  for(const [key,setting] of Object.entries({
    legacy:{name:'旧导入器数据兼容'},
    itemNames:{name:'PF2e 物品名称性能优化'},
    sundry:{name:'Sundry 效果图标刷新优化'},
    timestamps:{name:'聊天时间戳 DOM 更新优化'},
    chat:{name:'批量删除聊天性能优化'},
    tokenizerChat:{name:'Tokenizer2 聊天头像缩放与遮罩修正'},
    dsnQualityLocks:{name:'BBMM / DsN 画质硬锁适配'},
    turnLifecycle:{name:'共享回合与奴仆到期兼容修正'},
    dsnChat:{name:'DsN 动画失败后恢复聊天与队列'},
    tokenDirectory:{name:'原生 Token 目录移动更新优化'},
    tokenDirectoryHidden:{
      name:'原生 Token 目录延后重绘',
      hint:'需同时开启「原生 Token 目录移动更新优化」。侧栏和弹窗都没显示目录时，移动或选中 Token 可延后重绘目录。'
    },
    calendariaHud:{name:'Calendaria HUD 文本更新优化'},
    calendariaPartyRest:{
      name:'Calendaria 团队休息计时',
      hint:'PF2e 同一次团队休息只推进一次时间，休息时长沿用 Calendaria 设置。'
    },
    toolbeltCover:{
      name:'Toolbelt 自动掩护修正',
      hint:'按移动限制判断掩护时，开着的门不提供掩护。Stealthy 选用 Toolbelt 时，藏匿和潜行对每名观察者只算一次掩护。'
    },
    toolbeltSplitLayout:{
      name:'Toolbelt 拆分叠放物品',
      hint:'启用拆分选项后，渲染角色卡时不再逐行重排物品栏。'
    },
    bobTileCache:{
      name:'亵渎堡垒地图瓦片缓存',
      hint:'缓存超限时优先卸载久未看到的瓦片，回到视野后再加载。'
    },
    hudTracker:{
      name:'PF2e HUD 浮动先攻栏',
      hint:'合并重绘请求，内容不变时跳过重绘。'
    },
    itemActivationsCn:{
      name:'Item Activations 中文启动项',
      hint:'从中文描述生成启动项时，去掉名称中多余的破折号，补上能识别的特征。已有启动项保持原样。'
    },
    tokenImageScale:{
      name:'PF2e TokenImage 缩放',
      hint:'未开启自动缩放的 Token 也应用 TokenImage 指定的缩放（#23627）。'
    },
    packageMacroCopies:{
      name:'合集宏副本沿用原宏审批',
      hint:'核心 14.371 起，临时副本（如绕梁组曲）的 ID、保存和执行的命令都须与已批准的系统或模组合集脚本宏一致。仍需副本执行权限。'
    },
    tokenTextureCap:{
      name:'Token 图片长边上限',
      hint:'加载时将长边超过 2048 像素的位图等比缩小，节省内存和显存。原文件和世界数据保持不变。'
    },
    lagRecorderResume:{
      name:'卡顿记录仪自动续记',
      hint:'仅 GM。刷新页面后，如有 12 小时内的记录标记且有权执行原宏，则尝试继续记录。手动停止后不再续记。'
    },
    stealthyHideSlugs:{
      name:'PF2e Stealthy 藏匿结算',
      hint:'Stealthy 引用未定义的 SLUGS 时补上它，避免掷藏匿时报错。'
    },
    speakerBorders:{
      name:'Modular A/V 棋子发言边框',
      hint:'用通话的发言状态在可见棋子上画框。请先关闭 Sundry 的 Voice Activity，重载后由 GM 结束场景里遗留的同款发言框。',
      default:false
    },
    collapsedPlaylists:{
      name:'跳过折叠播放列表中的曲目',
      hint:'减少侧栏的排版开销。展开列表即可正常显示曲目，不改变播放状态。',
      default:false
    },
    chatOffscreen:{
      name:'聊天栏延后绘制旧卡片',
      hint:'旧消息滚出视野后跳过排版和绘制，滚回时再显示。最新 20 条照常绘制。'
    }
  }))
    game.settings.register(ID,key,{...setting,scope:'world',config:true,type:Boolean,default:setting.default??true,requiresReload:true});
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
  void run('collapsedPlaylists',()=>installCollapsedPlaylistsPatch({report}));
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
  // Modular A/V registers its public state API during startup. Do not wait on voice or block other patches.
  void run('speakerBorders',()=>installSpeakerBordersPatch({report}));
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
