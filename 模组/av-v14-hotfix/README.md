# FVTT v14 Local Hotfix 0.6.45

当前源码及隔离回归基线为 Foundry **14.369**、PF2e **8.6.1**、Dice So Nice **6.4.4**、BBMM **1.4.11**、Sundry **1.11.0**、Summons Assistant **2.20.3**；0.6.34 新增的三项按 Foundry 14.370、PF2e 8.7.0、Item Activations 14.3.3 核过，0.6.40 新增的一项按 PF2e Stealthy 1.6.1、1.5.0 核过。清单保留最低核心版本 14.367，已验证标签自 0.6.34 起只写大版本 `14`，没有核心最高版本限制。运行时不按 Foundry、PF2e 或第三方模组的版本号决定装不装。每项可在世界设置中关闭，刷新后生效。该装而没装上的修正会在控制台输出一行警告并写明原因；全部状态和各项实际生效的次数见：

```js
game.modules.get('av-v14-hotfix').api.status()
```

## 0.6.45 棋子发言边框与折叠播放列表

两个独立的世界开关默认关闭，改动后需要全员重载。已在 Foundry 14.371、PF2e 8.7.2 上测试。

### speakerBorders

开启「Modular A/V 棋子发言边框」前，请关闭 Sundry 的 `Voice Activity - Enabled`。如果两个开关都开着，保留 Sundry 的原行为，Hotfix 报告 `sundry-voice-enabled`，避免重复画框。

- 使用 Modular A/V 0.16.1 的参与者状态。每个客户端给发言者当前角色的第一枚可见棋子画框。没有活动角色棋子时，本人可以看到自己选中的可见棋子亮起，其他客户端无法得知这一选择。
- 使用已安装的 Sundry 边框图片，缺少图片时画浅蓝色圆环。发言与静音跟随通话，不另开麦克风，也不再依赖 Sundry 的音量阈值。画框不调用 Sequencer，不写日志册。
- 棋子隐藏、切层、销毁或发言者离线时清除本地边框。进入场景时由主 GM 通过 Sequencer 的结束接口逐 ID 结束该场景里早于本页加载、符合原版 Sundry 特征的持久发言框。此项兼容处理会同步清理旧特效。不会批量清空特效库。
- 在 `api.status().patches.speakerBorders.stats` 中可检查创建、移除、当前显示、错误和结束旧框的次数。要恢复原行为，关闭此开关，重新开启 Sundry 的原开关并重载。

### collapsedPlaylists

开启「跳过折叠播放列表中的曲目」后，浏览器在折叠过渡结束时跳过曲目内容的排版和绘制。列表标题、正在播放的控制区、播放状态和侧栏滚动逻辑不变。展开列表即恢复。关闭该开关并重载即可还原。

## 0.6.44 世界设置中分开显示开关名称和说明

13 个开关改用短名称，在下方说明生效条件和作用。搜索「绕梁组曲」或「2048」也能找到对应设置。

- 「原生 Token 目录延后重绘」需要同时开启「原生 Token 目录移动更新优化」。
- 「合集宏副本沿用原宏审批」要求临时副本与已批准的系统或模组合集脚本宏 ID 相同，保存和执行的命令都与原宏一致。执行者仍需有权运行副本。

24 个开关的默认值和已有设置不变。

## 0.6.43 跟上 Dice So Nice 6.4.6 和 PF2e Stealthy 1.8.0

- **dsnChat**：DsN 6.4.6 改了出骰和排队的代码。隐藏了别人骰子的客户端，会把别人的掷骰按估计时长排进第二条计时队列，等骰子估计落地再显示聊天卡片。0.6.42 认不出新写法，聊天恢复和队列收尾整套停用，只在控制台警告。现在认得 6.4.6，旧版照旧。
- **toolbeltCover**：Stealthy 1.8.0 把「使用 Toolbelt 自动掩护」换成「掩蔽计算来源」（`coverProvider`），旧设置不迁移。0.6.42 只读旧键，读不到就当成 Stealthy 不用 Toolbelt，于是选了 Toolbelt 时，被选为目标的观察者掩护会算两次。现在以 `coverProvider` 为准，1.7.x 及更早仍读旧键。

## 0.6.42 聊天栏里滚出视野的旧卡片不参与样式和排版

### chatOffscreen

聊天栏会把显示过的卡片一直留在页面里，一张 PF2e 卡片大约 40 个元素。浏览器每次重算整页样式，都要把这些卡片逐张算一遍，不管它们在不在视野里。会触发整页重算的改动包括：
- 主题变量变化；
- A/V 小窗写完又读自己的可见性；
- 消息时间戳的文字变了。核心的 `:has()` 规则会让每张被改了时间戳的卡片整张重算。

bob-2 在 12-06 的卡顿记录里，参与样式的元素约 8,000 个时，GM 端一次整页重算要 164–197 ms，帧率也随聊天卡片变多而下降。

新开关 `chatOffscreen`，默认开启，在 `init` 时往页面加一张样式表，关闭后刷新生效：

```css
.chat-sidebar .chat-scroll > .chat-log > li.chat-message {
  contain-intrinsic-block-size: auto 160px;
}
.chat-sidebar .chat-scroll > .chat-log > li.chat-message:not(:nth-last-child(-n+20)) {
  content-visibility: auto;
}
```

效果：
- 最后 20 张以外的卡片滚出视野后，浏览器跳过其中的样式、排版和绘制，滚进视野时再计算。
- 每张卡片都记住自己上次画出来的高度，跳过时按这个高度占位，包括刚被挤出最后 20 张的卡片。从没画过的先按 160 px 占位。
- 最后 20 张始终照常绘制。核心让聊天栏贴底的做法，是一次性把 `scrollTop` 设到底，之后不再跟进。如果新卡片还按 160 px 占位，它画出来长高后底部就被推下去，而核心仍然认为聊天栏在底部，「回到底部」按钮也不出现。20 条一行字的消息约 1,560 px，比 1440 px 高的屏幕上的聊天栏还高。
- 只影响侧栏聊天和弹出的聊天窗口。右下角的消息通知照常绘制。

状态：
- 装上时为 `installed`。
- 页面没有 `document` 时报告 `unsupported-runtime`。

已知差异：
- 往上翻到从没画过的卡片时，滚动条长度会随卡片画出而变化，视野里的内容不会跳。
- 加载更早的一批之后，原来最上面那张卡片应该停在视野顶端：
  - 用滚轮一路往上翻时，和不开时一样停在原位；
  - 从远处直接拖到最顶、或按 Home 键时，中间的卡片都没画过，视野可能偏开几 px 到两千多 px，测到的有 −308、−4、0、2,645。不开时是 0。
- 卡片成为其中定位元素的包含块，画到卡片框外的部分会被裁掉。扫描过 PF2e 和 bob-2 各模组的样式表，没有把东西定位到卡片外面的规则；模组用脚本插进卡片的元素没有检查。

核验：

测试页面是隔离的 Foundry 14.371，装 PF2e 8.7.2、Modular A/V 0.16.1、线上同款 Dock 和本模组（`timestamps` 开着），注入 bob-2 镜像里 128 张模组样式表；侧栏展开，聊天栏放 200 张 PF2e 卡片。
- 参与样式的元素：不开时 5,680 个，开启后 1,017 个。
- 根上改一个自定义属性引起的整页样式重算，7 次取中位数：
  - 同一页上跑三轮，不开时 165–175 ms，开启后 49–52 ms；
  - 不同次启动之间波动较大，单轮里开启后约为不开时的 1/3 到 1/6。
- GM 和一名玩家开着语音、有人在说话，各录三段 30 秒追踪：
  - 时间戳文字变化引起的整页重算：不开时每次 79–132 ms（3,276–5,462 个元素），开启后每次 20–22 ms（817 个元素）；
  - 长任务：不开时三段分别是 4 个、1 个、0 个，开启后分别是 1 个、0 个、0 个。
- 贴底：以下每一项之后量离底部的距离，窗口高 1,080 px 和 2,400 px 时都在 1 px 以内，核心的 `isAtBottom` 和「回到底部」按钮也和实际一致：
  - 日志以高卡片结尾时，重载后再展开侧栏；
  - 自己发 24 段文字（卡片高 1,084 px）；
  - 发 PF2e 专长卡；
  - 连发 6 张；
  - 聊天页签隐藏期间来两条，再切回；
  - 卡片先隐藏、600 ms 后揭示并贴底，照 Dice So Nice 的做法模拟；
  - 一张高卡片后跟 19 条一行字，再由玩家发两条，把高卡片挤出最后 20 张。高卡片保持 1,084 px，不退回占位高度。
- 另外在启用 chatlog-prune 1.1.12 的页面上，重载、发高卡片、裁剪到 100 张后再发、连发，离底部都在 1 px 以内。
- 回到底部、删消息，都和关掉时一样。
- 同一页上开关这张样式表：
  - 332 张卡片的高度、间距、总高度和视野里各卡片的位置都相同；
  - 两种状态下聊天栏的截图看不出差别。

没有验证：
- 没有在线上 bob-2 开团时验证。开团时卡顿记录仪的「参与样式」元素数能看出效果。
- 测试页只加载了各模组的样式表，没有运行它们的脚本，包括 Dice So Nice、PF2e Toolbelt、PF2e HUD。
- 只在 Chrome 上测过。

## 0.6.41

Summons Assistant 2.21.1 的奴仆到期效果仍然只会移除它所属的未链接场景指示物。如果效果属于世界角色，GM 可以在地图上核对后手动移除对应的奴仆。

## 0.6.40 Stealthy 藏匿补上缺的 SLUGS；退役战斗形态体型

### stealthyHideSlugs

PF2e Stealthy 1.6.1 结算藏匿时，要看藏匿者身上有没有 slug 为 `legendary-sneak` 的物品。`src/hide.js` 为此读了 `SLUGS.legendarySneak`，却没有从 `const.js` 导入 `SLUGS`（`sneak.js` 导入了）。打包后这是一个没有声明的全局名：掷藏匿时，掷骰者客户端上 Stealthy 的 `createChatMessage` 处理抛出 `ReferenceError: SLUGS is not defined`，卡片上既没有观察者列表，也没有应用按钮。1.5.0 没有这段读取。上游截至 12-01 还没修。

新开关 `stealthyHideSlugs`，默认开启，在 `init` 开始检查，关闭后刷新生效。Stealthy 只在发出这条检定消息的用户那一端结算，所以每个客户端都装，不只 GM。

以下三条都满足时，在 `globalThis` 上加一个 `SLUGS`：
- pf2e-stealthy 已启用；
- 它的某个 esmodule 里有 `SLUGS.` 这样的成员读取，并且这个名字没有别的用法。声明、导入、赋值、单独引用都算别的用法；成员名（`x.SLUGS`）、对象键、字符串和注释不算。上游补上导入以后，打包会把这个名字换成压缩名，或者留下声明，这一条就不成立；
- 全局上还没有 `SLUGS`。

加上的 `SLUGS` 是冻结对象，值和 Stealthy 1.6.1 `const.js` 里的 `SLUGS` 相同，13 个键。它是只读、不可枚举的访问器属性，没有 setter。不改 Stealthy 的文件。源码按 `module.esmodules` 列出的路径读取，用 `scripts/source-shape.mjs` 的扫描器按词法判断，不比对版本号和哈希。

状态：
- 装上时为 `installed`。`stats.reads` 是这个全局被读的次数：Stealthy 每结算一个观察者，就逐件看藏匿者的物品，每看一件读一次，所以次数远多于藏匿次数，大于 0 只说明藏匿结算走过了这一步。
- 装的这一版没有这个问题时（比如 1.5.0，或者上游修好以后）报告 `skipped / upstream-fixed`，不警告。
- 全局上已经有别人定义的 `SLUGS` 时报告 `skipped / global-defined` 并警告，不覆盖；`detail` 写明它的 `legendarySneak` 是什么值。
- 源码读不到时报告 `skipped / source-unavailable`，扫描器读不懂时报告 `unsupported-source`，都会警告。

已知限制：源码是在 `init` 时异步读的，正常会在 `ready` 之前装好。装好之前结算的藏匿仍会报错，比如服务器响应很慢的时候。

核验：
- 测试用 1.6.1 打包文件里原样截出的藏匿结算函数和它用到的常量。装之前，调用它会抛 `ReferenceError: SLUGS is not defined`；装之后能正常结算，身上有 `legendary-sneak` 的会带上对应提示，加上的 `SLUGS` 与打包里的常量对象逐键相同。
- 1.5.0 的结算函数、改成压缩名的、留下声明的，都判为 `upstream-fixed`，不加全局。已有全局时不覆盖。Stealthy 没启用、源码 404、扫描器读不懂时，也都不加全局。
- 设了 `STEALTHY_161_BUNDLE`、`STEALTHY_150_BUNDLE` 时，再按文件 SHA-256 核对两个版本的整份 `dist/main.min.js`：1.6.1 装上，1.5.0 判为 `upstream-fixed`。
- 没有在 Foundry 里实际掷过藏匿。

### 退役 battleFormSize

PF2e 8.7.1 起（#23678，修的就是 #23652），`BattleFormRuleElement` 在 `beforePrepareData` 末尾用 `CreatureSize` 改体型。这一步属于角色的派生数据准备，早于核心在 `final` 阶段排 token 尺寸，所以排进去的已经是战斗形态的体型。`afterPrepareData` 只处理 AC、技能、速度、打击和免疫／弱点／抗性，不再改体型。

这项修正包的正是 `afterPrepareData`，在 8.7.1、8.7.2 上包装前后的体型永远相同，`resized` 一直是 0。现在删除它的安装入口、设置和实现，`api.status()` 里 `battleFormSize` 显示为 `retired` 并附说明。世界里这个开关已保存的值留在数据库里，不再注册和读取。部署时把 `scripts/patches/battle-form-size.mjs` 从部署目录删掉。

清单最低版本不变；还停在 PF2e 8.7.0 的世界会失去这项修正。

## 0.6.39 token 大图加载时缩小；卡顿记录仪刷新后自动续记，记录时 HUD 抑制照常生效

### tokenTextureCap

很多 token 图按 4096² 甚至更大的尺寸发布，在画布上只画几百像素宽。核心换层时把当前层的 token 图一起载入，每张都按原尺寸解码，内存和显存里各留一份：一张 4096² 就是 64 MB。亵渎堡垒阿鲁多拉岛的「城堡庭院」一层有 25 张这样的图，合计 1.9 GB。

新开关 `tokenTextureCap`，默认开启，在 `init` 安装，关闭后刷新生效。它在 Pixi 的图片解析器（`PIXI.loadTextures.load`）返回之前处理 token 图，这时还没有上传 GPU，也还没有画出来：
- 只处理长边超过 2048 像素的 token 图。token 图指任何场景 token 和角色原型 token 的 `texture.src` 与动态环 subject 图，准备后的值和源数据里的值都算。
- 等比缩到长边 2048。比例超过 2 时先逐次对半缩（每步 2:1），最后一步缩到目标尺寸，全程用 `resizeQuality:'low'`。
- 缩好的位图原地换进原来的资源，关掉原图。BaseTexture 的 resolution 按同一比例调低，逻辑宽高仍是原图的，所以 token 网格尺寸、镜像、动态环的尺寸都不变。
- 压缩纹理（KTX2）、视频、SVG 走别的解析器，不处理。图块和场景背景即使同样大，也不处理。

不改文件，也不改世界数据。所有用户都生效，玩家端一样省。

状态：`tokenTextureCap.stats`：
- `downscaled` 是缩小的张数；
- `savedMB` 是启动以来累计少保留的解码数据；
- `skipped` 是超过上限、但资源不是自有位图而没处理的张数；
- `errors` 是缩小失败、原样放行的张数。第一次失败时控制台有一行警告。

已知差异：
- 同一个文件既当 token 又当图块用时，第一次以什么身份载入就决定大小。
- 非正方形图的短边取整，逻辑尺寸会差不到 1 像素。
- 解码时仍会先完整解出原图，峰值内存要等缩完才下来。

核验：
- 测试用已安装核心自带的 Pixi 7.4.3 跑真实的图片解析器，覆盖以下情况：4096、6144、8192、12288×8192 与非正方形图的逐步缩小；中间位图是否全部关闭；逻辑尺寸；路径归一化（中文、编码、cache-bust、绝对 URL）；图块和背景不动；非自有资源；缩小失败和读取世界失败时放行；卸载后重新载入。
- 本地隔离的 14.371 世界里，用亵渎堡垒的 4096²/6144² token 截图比对。开和关相比：token 网格尺寸、镜像、动态环参数完全一致；相对 `high` 画质缩放，屏幕上的 PSNR 为 56–85 dB。
- 本地 bob-2 世界副本（105 个模组）里，先进湖岸、再换到城堡庭院：
  - 纹理估算：关 6961 MB，开 3571 MB；湖岸一层 2471 MB 变为 1386 MB。
  - 换层耗时：关 6.1–6.3 秒，开 6.8–7.2 秒。
  - 改用 `high` 缩放时换层要 10 秒，所以没有用 `high`。

### lagRecorderResume

卡顿记录仪是 GM 才能看到的世界宏，开始后一直记到停止，但页面一刷新就跟着停了。1.2.0 起，记录时它在浏览器的 localStorage 里留一个标记 `lag-recorder:resume:<世界 id>`，停止时删掉。

新开关 `lagRecorderResume`，默认开启，在 `init` 安装、`ready` 时检查，关闭后刷新生效。只有同时满足以下几条，才以 `{lagRecorderResume: true}` 执行标记里的那个宏，由宏自己接着记：
- 当前用户是 GM；
- 标记是 12 小时内写的；
- 那个宏还在，是脚本宏，命令里有记录仪的标记字样；
- 当前用户能执行它，包括 14.371 的宏审批：作者是 GM 的宏直接放行。

没有标记时什么也不做。连续自动续记的次数由宏自己限制。

宏执行后返回 `'recording'` 表示开始记了，否则返回没记的原因，比如连续续记到上限时返回 `'resume-limit'`。

状态：
- `lagRecorderResume.stats.resumed` 是宏回答 `'recording'` 的次数，`errors` 是宏执行失败的次数。
- `reason` 是最近一次的结果：执行中为 `resuming`，开始记了为 `resumed`，宏没记为 `recorder-<宏给的原因>`，宏什么也没返回为 `recorder-no-answer`，执行失败为 `recorder-failed`。
- 没有执行时，`reason` 写明原因：`stale-marker`、`invalid-marker`、`macro-missing`、`not-recorder`、`cannot-execute`、`storage-unavailable`。

核验：
- 测试覆盖标记校验、宏校验、只对 GM、已过 ready 时当场执行、宏的回答、执行失败计数。
- 另有两项用 14.371 核心真实的 `Macro`：GM 作者的宏能执行，scope 能传进去，返回值能拿到；玩家作者的宏会被拦。
- 本地 bob-2 世界副本里，开始记录后刷新，记录仪自动接着记，状态为 `installed (resumed)`。那次用的是加上返回值之前的宏和 Hotfix。当时控制台有 calendariaHud 退回原生的警告，原因见下一节。改完以后没有在世界副本里复测。

### calendariaHud：认得只计时转发的 Hooks 包装

calendariaHud 在每次 HUD 渲染、每次回调时都核对 `Hooks.on` 和 `Hooks.callAll` 还是不是安装时的那两个函数。换过了就退回原生（`render-chain-changed`），HUD 又会每个时钟节拍重写一次文字。卡顿记录仪要给钩子计时，就得包这两个方法，于是记录期间这项抑制整段失效。记录仪量到的开销里，有一部分是它自己造成的。

现在包装函数可以在数据属性 `Symbol.for('av-v14-hotfix.hookPassThrough')` 上写明它原样转发给哪个函数。满足以下两条就照原生算：
- 顺着这个声明（最多四层）能走回安装时的原方法；
- 属性描述（可写、可配置、可枚举）没有变。

没写声明、声明指向别的函数、声明是访问器的，仍退回原生。卡顿记录仪 1.2.0 的包装写了这个声明，并在每笔里记下 calendariaHud 的状态和计数（`snap.hud`），可以看出记录期间抑制是否生效。

核验：
- 测试覆盖首次渲染之前或之后换上带声明的包装，HUD 抑制照常生效；两层嵌套也照常生效。
- 没写声明、指向别处、访问器、改了属性描述的，都退回原生。
- 把这项改动去掉，对应测试会失败。
- 没有在本地世界副本里复测。

## 0.6.38 模组复制执行的合集宏不再要 GM 批准

Foundry 14.371 起，脚本宏只有作者本人能直接运行，别人运行要先经 GM 批准。系统或模组合集包里的宏算作包自带，不用批准。PF2e Automations Patreon V3 在施放绕梁组曲、强音组曲、延伸强化时，先把 Workbench 或其他模组合集包里的宏 `toObject()` 复制成一个临时宏（`new Macro(...)`，所有权设成 OWNER），再执行这个副本。Automation Core 的 `executeMacro`、Item Piles 和 Sequencer 引用合集包宏时也是这样做的。副本不在任何合集包里，作者沿用包里的值（通常是 `null`），核心于是对所有人都弹「Macro "…" must be approved by a Gamemaster」，GM 自己施放也一样。副本没有存进库，GM 也没有可以批准的文档。

新开关 `packageMacroCopies`，默认开启，在 `init` 安装，关闭后刷新生效。它用 libWrapper 包住 `Macro#execute`。一个脚本宏要因为没有批准被拒绝时，修正会在系统和模组的合集包里找同 id 的宏。找到的原宏要满足三条：是脚本宏；核心已经批准它（`isApproved`）；副本存储的命令和实际执行的命令都跟它一字不差。满足的话，这一个副本就按原宏放行；之后副本的命令一旦改动，又回到需要批准。

调用方一般刚读过原宏（`getDocuments` / `getDocument`），原宏在合集包缓存里，修正当场判断，副本跟核心一样马上开始执行。原宏不在缓存里时，先读出来再判断，这时 `execute` 返回 Promise。一个合集包读取失败，会跳过它接着查下一个，并在控制台警告一次。

以下情况仍按核心原样处理：世界里的宏、世界合集包里的宏、改过命令的副本、原宏标了「必须批准」的、当前用户对副本没有权限的。当前用户对原宏所在的合集包有没有权限，修正不检查，这和 14.371 之前副本的行为一样。去掉 `_id` 的副本找不到原宏，仍会被拒绝：Workbench 公开包里的包装宏只有在内部包对玩家设成「无」时才会这样复制。核心没有宏审批（14.371 之前）时，状态为 `inactive / no-macro-approval`，不安装。

状态：`packageMacroCopies.stats` 的 `allowed` 是按原宏放行的次数；`refused` 是 id 在系统或模组合集包里、但仍交给核心拒绝的次数，原因可能是改过命令、原宏没获批准或读不出来。普通世界宏被拒绝不计数。每个原宏第一次放行时，控制台输出一行 `packageMacroCopies: running a copy of <合集包> <宏名>`。

核验：测试用已安装核心自己的 `BaseMacro`（`common/server.mjs`），加上 `client/documents/macro.mjs` 里 `Macro` 的审批和执行代码。在 14.371 上，没装修正时，Workbench「XDY DO_NOT_IMPORT Lingering Fortissimo」的副本对玩家、受信任玩家和 GM 都被拒绝，原宏本身可以运行。装上修正以后：缓存里有原宏时，副本当场开始执行，调用方在 `execute()` 前后设的上下文看得到；不在缓存里的先读再跑；Sequencer 式的 `new Macro(doc)` 也照常运行，传入的 scope 照常生效。以下都仍被拒绝：改过存储命令或实际执行命令的副本、放行以后命令被改的副本、世界合集包里的宏、标了必须批准的原宏、找不到原宏的副本、已存进世界的宏、没有权限的副本。同 id 的另一个合集包命令不同或读取失败时，会接着查下一个包。GM 点没获批准的世界宏，照旧同步弹提示并打开设置页。本来就能运行的宏不做查找。去掉实际执行命令的比对，或者让缓存命中也走异步，对应的测试会失败。在 14.368 上不安装，副本由核心直接运行。另在本地隔离的 14.371 世界副本（PF2e 8.7.1、Patreon V3 3.2.32、Workbench 7.7.5）里，用 GM 账号通过焦点施法条目施放绕梁组曲：0.6.37 弹出上面那条审批提示；0.6.38 不再弹，Workbench 的宏照常运行到检查所选 token 那一步，控制台报错和 0.6.37 相同。玩家账号没有在实际 Foundry 里试过。

## 0.6.37 团队休息推进一次世界时间

PF2e 一次团队休息会为每名角色发出休息事件。Calendaria 1.4.11 每隔 500 毫秒允许一次时间推进，队伍结算超过这个间隔时，同一次休息可能推进多次。启用 `calendariaPartyRest` 时，按一次休息的聊天消息批次推进时间。连续发起两次休息，仍分别结算。休息时长和过场使用 Calendaria 的世界设置。

这个开关默认开启，改动后刷新。它在 `setup` 时识别 Calendaria 原有的逐角色回调，只在发起休息的主 GM 客户端推进时间。时钟锁定或关闭「休息时推进时间」时跳过。原回调已替换时，状态为 `skipped / no-matching-rest-handler`。HUD 的同文更新优化仍使用独立开关 `calendariaHud`，1.4.11 的 HUD 继续使用已有适配器。

## 0.6.36：Toolbelt 拆分叠放物品不再逐行强制排版

新开关 `toolbeltSplitLayout`，默认开启，在 `setup` 安装，关闭后刷新生效。Toolbelt 没启用时报告 `skipped / module-inactive`。不改 Toolbelt 的文件，也不包它的方法。

Toolbelt 的「拆分物品」（`betterInventory.splitItem`，每个用户自己的设置）在每次 `renderActorSheet` 时把库存里数量大于 1 的数字换成拆分链接。它逐行先读数量 `<span>` 的 `innerText`，再替换这个 `<span>` 的子节点；`innerText` 要排版才能算，上一行刚改过 DOM，所以每一行都逼浏览器同步重排一次整页。亵渎堡垒一团 11-17 的世界副本里，队伍表单每次重绘这一项要 8–9 ms，每多一行叠放物品约多 0.6 ms；关掉这个设置只要 0.2–0.4 ms。

这个 `<span>` 里只有 PF2e 模板写进去的数量（`{{item.quantity}}`），文本内容就是同一个值，不用排版。修正在 `setup` 注册一个 `renderActorSheet` 钩子，排在 Toolbelt 的前面（Toolbelt 在 `ready` 才注册）：拆分开着、当前用户拥有这张卡时，给库存页每个数量 `<span>` 加一个自己的 `innerText`，读的是去掉首尾空白的 `textContent`；有人写 `innerText` 时去掉这层，交给原生的写入。渲染钩子是同步跑完的，第一次加的时候排一个微任务，整串钩子（包括 Toolbelt 的）跑完就把这些属性全部删掉。拆分链接、点击拆分和数量显示都不变。

状态：`toolbeltSplitLayout.stats` 的 `renders` 是接管过的渲染次数，`spans` 是加过属性的数量节点数。

核验：隔离测试用按 Toolbelt 3.61.3 原样写的替身钩子和会计排版次数的替身 DOM：没有修正时 3 行叠放逼出 3 次排版，有修正时 0 次，拆分结果相同，微任务后属性都删掉。另在本机亵渎堡垒一团副本（Foundry 14.370、PF2e 8.7.1、Toolbelt 3.61.3，GM 三项都开）里量队伍表单库存页：库存 45 行（43 行叠放）时 `renderActorSheet` 从 26.4 ms 降到 0.9 ms，85 行（83 行叠放）时从 51.0 ms 降到 1.8 ms（叠放行是测试时另加的消耗品，各取 4 次平均）；副本原样的 3 行叠放从 3.4 ms 降到 0.4 ms。拆分链接数照旧，钩子顺序在 Toolbelt 之前；连续渲染 3 次，渲染钩子运行时 5 个数量节点都带着这层属性，`_render` 结束后表单和整页上都是 0 个。线上开团的效果要等下一次卡顿记录。

## 0.6.35：Calendaria HUD 改按方法形状认

Calendaria 1.4.10 重新压缩打包，HUD 类的压缩名和私有成员名都换了。`calendariaHud` 原先比对整个 HUD 类和 `_onRender`、`_onClose` 的源码指纹，在 1.4.10 上因此报告 `skipped / hud-source-mismatch`，HUD 退回原生。修正本身没有改，只改装不装的判断：

- 不再比对 HUD 类的源码，只看这项修正实际依赖的两个方法：`_onRender` 注册它接管的 visual tick 和世界时间两条回调，`_onClose` 按 hook ID 移除这两条。
- 两个方法按形状比（`scripts/source-shape.mjs`，与 Extra 用的同一套）：逐个词法单元比，压缩短名（三个字符以内的标识符）和私有成员名只要一一对应地换名就算相同；属性名、字符串、较长的名字和标点照原样比。只是重新压缩的构建照常装上；方法里的逻辑改了（比如每次渲染都注册回调、改用 `Hooks.once`、关闭时不再移除回调），仍报告 `skipped / hud-source-mismatch` 并在控制台警告，HUD 保持原生行为。
- 登记的形状取自 1.4.8，1.4.10 的两个方法与它一致。不比对 Calendaria 的版本号。
- 其余检查不变：核心 Hooks 契约、libWrapper 包装链、每次渲染新注册的两条回调记录，以及时间、日期节点在 HUD 模板里的位置。

核验：行为回归照旧用 1.4.8 的 HUD 类；另用它造了两类变体：只换名（两个私有成员互换名字、两个模块级绑定改名）的照常装上并接管回调，改了上述逻辑的装不上。设了 `CALENDARIA_148_BUNDLE`、`CALENDARIA_1410_BUNDLE` 时，再从原版 `calendaria.mjs` 里取出 1.4.8 和 1.4.10 的 HUD 类，两版都能装上，加上同样的逻辑改动后都装不上。1.4.10 只核对了安装判断，HUD 的实际显示没有在 Foundry 里跑过。

## 0.6.34：退役两处，新增三处 PF2e 8.7.0 与 Item Activations 修正

### 退役

- **原生缓冲音频停止**（开关 `soundStop`）。Foundry 14.370 的 `Sound#_stop` 自己会停掉处于 STOPPING 状态的缓冲音源（核心 #14763），这项在 14.370 上是多余的。清单最低版本仍是 14.367，留在 14.367–14.369 的世界会失去这项修正。
- **回合生命周期里的 Reaction Checker 部分**。已经没有世界启用 `pf2e-reaction`。`turnLifecycle` 只剩 Sustain 和 Summons 两段；Reaction Checker 的回合开始回调保持原样，也不再比对它的文本。

`api.status()` 里这两处显示为 `retired`（键是 `soundStop` 和 `turnLifecycleReaction`）并附说明；`turnLifecycle` 的 `parts` 和 `stats` 不再有 `reaction`。世界里 `soundStop` 开关已保存的值留在数据库里，不再注册和读取。部署时把 `scripts/patches/sound-stop.mjs` 从部署目录删掉。

### 新增的三个开关

都默认开启，关闭后刷新生效。

- **Item Activations 中文启动项**（开关 `itemActivationsCn`，在 `setup` 安装；`pf2e-item-activations` 没启用时报告 `skipped / module-inactive`）：模组把物品描述里每个以「启动」开头的粗体段落生成一个动作，名字是「启动项: 」加上粗体文字去掉一个「—」，特征取段落里第一组半角括号。中文合集写的是「启动——释放龙息」「（专注，操作）」，生成的动作就叫「启动项: —释放龙息」，也没有自己的特征（半角括号里的中文不是有效特征，PF2e 建文档时丢掉）。现在在 `preCreateItem` 里改模组正要创建的动作：
  - 按 `flags["pf2e-item-activations"].grantedBy` 认动作，模组生成的每个动作都带这个 flag；不按名字认。
  - 名字里「启动项: 」后面多出的「—」「―」去掉；去掉后什么都不剩就不改。停用动作前面的「[X] 」保留。
  - 动作除了模组自己加的 `activation`、`invested` 没有别的特征时，读粗体名字后面的第一组全角括号（或者装着中文的半角括号），按「，」「,」「、」拆开，用本地化后的特征名反查 `CONFIG.PF2E.actionTraits`。只收恰好对上一个特征的；对不上的丢掉并计数；一个都对不上就不改。粗体名字里的英文注释括号（「燃火（Stoke Flames）」）不读。
  - `system.slug` 和 flags 不动。模组按 `grantedBy._id` 找自己的动作，按 `system.slug` 判断动作是否已经存在；slug 是模组用改之前的名字生成的，sluggify 后和改过的名字一样，所以这项修正前后建的动作在模组看来仍是同一个，不会重复创建。
  - 已经建好的动作不改。
  - 英文描述不受影响：半角括号里的英文特征模组自己会读。
  - 已知对不上的：「想象」（旧版启动组件 envision）不是 PF2e 8.7.0 的特征名，计入 `labelsDropped`。
- **TokenImage 缩放**（开关 `tokenImageScale`，在 `init` 安装）：PF2e #23627。8.7.0 的 `ActiveEffectPF2e.applyChange` 对没开自动缩放的 token 一律丢掉 `texture.scaleX` / `texture.scaleY`。这道门本来是给按体型推出的缩放（`initial` 阶段）用的；TokenImage 规则元素的缩放在 `final` 阶段，也被一起丢了，开关这类效果时 token 大小不变。上游 #23641（11-07 合并，还没有进正式版）改成只拦 `initial` 阶段。这里用 libWrapper 包住同一个方法做同样的事：目标是 token、键是缩放、不是 `initial` 阶段、没开自动缩放，四条都满足时，照原分支保留镜像（源数据里缩放为负就取反），交给核心的 `applyChange`；其余调用照原样。不改 `pf2e.mjs`。
  - 安装前检查方法形状：类型守卫、`switch (change.key)`、只有一个同时标着两个缩放键的分支、末尾交给父类，按词法比对；参数和分支里声明的变量按位置比，换了压缩名也认。分支是 #23641 改过的样子时报告 `skipped / upstream-fixed`，不包装，也不警告；两种都不是时报告 `unsupported-source`。不比对版本号和哈希。
  - 在 `init` 安装，因为世界文档（包括 token）在 `setup` 之前就准备好了。
- **战斗形态改变 token 体型**（开关 `battleFormSize`，在 `init` 安装）：PF2e #23652，当时上游还没修（8.7.1 的 #23678 修了，这项 0.6.40 退役）。8.7.0 的 `ActorPF2e#applyActiveEffects` 在角色的 `final` 阶段按当时的体型把 token 的宽、高、深和缩放排进队列；战斗形态到 `afterPrepareData` 才改体型，那时队列里还是原来的体型。token 在角色准备完以后才读队列。现在包住 `BattleForm` 规则元素的 `afterPrepareData`：它改了体型，并且队列里 PF2e 自己的那五条（`initial` 阶段、优先级 50 的 override，不带 `effect`）正好是按改之前的体型算出来的值（尺寸取 `tokenDimensions`，缩放小型 0.8、其余 1），就按改之后的体型重写这五条。
  - 队列不是这个样子（被别的模组改过，或者某个键重复、缺失）就不动，计入 `unmatched`。上游以后改成在规则元素之后才排队列，或者提前改体型，这里就没有可改的，自然让路。
  - 效果自己写的 `token.width` 一类不受影响。
  - 要求 `BattleForm` 原型上有自己的 `afterPrepareData`，否则报告 `unsupported-source`。

状态：

- `itemActivationsCn.stats`：`renamed` / `traitsFilled` 是改了名字 / 补了特征的动作数，`labelsDropped` 是对不上特征的标签数。
- `tokenImageScale.stats.applied`：放行的非 `initial` 阶段缩放次数。
- `battleFormSize.stats`：`resized` 是按战斗形态重写的队列数，`unmatched` 是体型变了但队列对不上、没有动的次数。

核验：Item Activations 用模组 14.3.3 的 `generateActivations`、`augmentAction`、`deactivateAction` 原文，PF2e 8.7.0 的特征表和 sluggify，pf2_cn 的特征译名，以及世界物品描述里的 11 段启动段落（双破折号、单破折号、全角多特征、半角中文、无特征、对不上的标签、英文）核过。另两项用 PF2e 8.7.0 的 `ActiveEffectPF2e.applyChange`、`ActorPF2e#applyActiveEffects` 和 `ActorSizePF2e` 原文核过。离线探针在线上的 `pf2e.mjs` 和官方 8.7.0 上，这两项都装上了；战斗形态那项跑的是 `BattleForm` 自己的 `afterPrepareData`，其余私有步骤换成空函数，改体型那步换成直接设成新体型。三项都没有在实际 Foundry 里跑过，token 的实际显示和 Item Activations 的实际建卡要在客户端确认。

## 0.6.33：长时间开团的三处卡顿

来源是一次亵渎堡垒长团的卡顿记录：GM 端开团两三个小时以后，每次界面更新都越来越贵。三处各有一个开关，默认开启，在 `setup` 安装，关闭后刷新生效。

- **亵渎堡垒地图瓦片**（开关 `bobTileCache`）：`pf2e-bastion-of-blasphemies` 把阿鲁多拉岛这类大地图切成 3000×3000 的 KTX2 瓦片，镜头到哪里加载到哪里，离开场景之前不卸载。核心的纹理缓存只在重画画布时才过期，一整晚停在一张图上，内存会一直涨（那晚从 2.0 GB 涨到 4.5 GB）。现在每 30 秒检查一次：所有瓦片层合计超过 1 GiB 时，从离开视野最久、已闲置至少 2 分钟的瓦片开始卸载，降到 768 MiB 为止。视野里的瓦片、它们的上级、预载圈里的瓦片和最粗一层不卸载。卸掉的瓦片改为显示最近一个已加载上级的对应区域，这正是模组自己处理未加载瓦片的方式；下层那些借它显示的瓦片也一并改过去。镜头回来时，由模组照常重新加载。
  - 只用模组文档里写明的节点结构和 `updateView`、`_updateSprite`、`_invalidateSprites` 三个方法，不改模组文件。
  - 根节点是私有的，取法是：第一次见到某个瓦片金字塔时，临时让它看一眼全图，再立即还原当前视野，两步在同一个同步段里完成。代价是当时视野里还没加载的瓦片要晚 1 秒开始加载。
  - 不同金字塔会共用瓦片文件（岸边远景的第二层用的就是岸边背景的文件）。一个文件要等所有用它的瓦片都卸下后才从纹理缓存里卸载；视野里的瓦片还在显示的文件，用它的其他瓦片也不卸。跨域文件按核心纹理加载器的缓存键（带 `cors-retry` 的地址）卸载。
  - 还在加载中的瓦片不卸。
  - 节点结构不符时报告 `unsupported-source`，整套不卸载。读过以后金字塔又换了一批瓦片（画面上出现读取时没见过的瓦片），或者实例上已经有别人的 `_updateSprite`，也一样。换到所有金字塔都对得上的场景后，状态恢复为 `installed`。模组没启用时报告 `inactive`。
- **PF2e HUD 浮动先攻栏**（开关 `hudTracker`）：核心在战斗参与者的角色每更新一次都会重绘先攻栏，pf2e-hud 的浮动先攻栏跟着整块替换 HTML，接着读布局，滚动到当前行动者。现在 100 ms 内的连续重绘合并成两次：第一次立即重绘，窗口结束时再补一次，用最新状态。窗口内先攻栏被关掉的，补的那次就不做；关闭排在一次还没画完的重绘后面时也一样，不会把关掉的先攻栏重新打开。生成的 HTML 和折叠状态都与上次相同时，不替换 DOM，也不再滚动和设置效果栏高度。
  - 改在先攻栏这个单例的实例上，不改原型，也不改模组文件；它第一次渲染时被认出来，所以第一次渲染不经过这项修正。原方法每次调用时都从原型链上现取，之后别的模组在原型上注册的包装照常经过。
  - 合并只针对不带参数或只带 `force` 的普通刷新，其他调用照常执行。
  - pf2e-hud 没启用时报告 `inactive`；先攻栏不再用渲染结果整块替换内容时报告 `unsupported-source`。
  - 副作用：手动滚动过先攻栏的话，内容没变就不会被拉回当前行动者。
  - 副作用：别的模组在 `renderTrackerPF2eHUD` 钩子里改过的 DOM，内容没变时不会重新生成，钩子照常触发但面对的是上次改过的 DOM。PF2e Flatcheck Helper 开着 `pf2e-hud-enable` 时会把每行的延迟按钮换成自己的延迟按钮、「返回先攻」按钮或骰子图标；GM 手动增删延迟效果、先攻栏内容又没变时，这个图标会停在旧状态，直到先攻栏内容下一次真的变化（换人行动、改先攻顺序）。
- **侧栏 Token 页看不见时延后重建**（开关 `tokenDirectoryHidden`，需要同时开着 `tokenDirectory`）：Foundry 14 侧栏的「场景物件」页把场景里所有 token 列成一页（那张图有 600 个）。任何 token 更新，或者 GM 每次选中、取消选中，都会整页重建，侧栏显示别的页签或收起时也一样。现在，侧栏没有显示这一页、也没有弹出窗口时，选中变化和 token 更新都不重建。token 更新照常跑一次原生过滤，画布上「是否被侧栏过滤掉」读的是这次过滤的结果，所以画布显示不受影响。选中变化不改任何过滤条件，所以只在选中了被过滤掉的 token 时才跑过滤（原生过滤会把它取消选中），其余时候省掉过滤末尾那次全层 token 刷新。切回这一页或展开侧栏时，补一次完整重建。新建、删除 token，可见成员变了，强制重绘，切换页签或楼层，都照常整页重建。
  - 延后期间侧栏里过时的只有显示：名称、排序、隐藏/锁定图标、按层分组、选中高亮。

状态：
- `bobTileCache.stats`：`pyramids` 是当前管理的瓦片金字塔数，`loadedMB` 是上一次检查后保留的瓦片内存（场景里没有金字塔时为 0），`evictedTiles` / `unloaded` 是累计卸下的瓦片 / 纹理文件数。
- `hudTracker.stats`：`rendered` / `throttled` / `dropped` 是实际重绘 / 被合并 / 因为已关闭而丢掉的次数，`identical` 是内容没变、没换 DOM 的次数；`adopted` 表示先攻栏已经被认出来。
- `tokenDirectory`：多了 `deferHidden`；开着时，`stats.deferred` / `stats.flushed` 是延后的次数 / 补重建的次数。

核验：隔离测试用按亵渎堡垒 1.0.1 瓦片节点结构和可观察行为写的替身金字塔（不含模组代码）、pf2e-hud 2.57.0 先攻栏的渲染方式，以及 Foundry 14.370 的 Token 目录原生方法核过。另外在本机用模组自带的瓦片金字塔类和阿鲁多拉岛岸边背景的配置跑过一遍卸载和重新加载；在本机 Foundry 14.368 的隔离世界里跑过侧栏延后和补重建，那次是在「选中时省掉过滤」和「按缓存键卸载」两处改动之前，之后没有重跑。实际世界里的效果要等下一次开团，用卡顿记录仪对比。

## 0.6.32：Toolbelt 自动掩护的两处修正

新开关 `toolbeltCover`，默认开启，在 `setup` 安装，关闭后刷新生效。Toolbelt 没启用时报告 `skipped / module-inactive`。两处都改在 Toolbelt 的 Auto Cover 工具实例上，不改它的文件。实例通过 `game.toolbelt.debug.tools.autoCover` 取得：读的那一刻临时打开 `CONFIG.debug['pf2e-toolbelt']`，读完立即还原。

- **墙**（`parts.walls`）：Toolbelt 3.60 起的墙默认模式「Cover if Movement」，说明写的是「墙同时限制移动时才给掩护」，但过滤条件是 `edge.isLimited("move")`。核心的 `Edge#isLimited` 只认 `LIMITED`，而墙的移动限制只有 NONE、NORMAL 两档，条件永远不成立，所以一面墙也排除不掉：开着的门、只挡视线／光／声音的墙都给标准掩护。现在把解析出的 `move` 按这面墙当前的边改成 `normal`（限制移动）或 `none`（不限制，开着的门在核心里所有限制都是 NONE）。逐墙设成「Provide Cover / No Cover」的照原样；Stealthy 通过 `calculateWallCover` 算的掩护同样生效。
- **潜行**（`parts.stealth`）：Stealthy 开着 `useToolbeltCover` 时，会在卡片上把每个观察者的掩护直接加到躲藏／潜行的检定总值上。Toolbelt 也会在这类检定带目标时往检定里加掩护修正，于是被选中的观察者算两次，其他观察者也白得这份加值。Stealthy 是在总值外面做加法，碰不到 PF2e 的同类加值取最高规则。所以 Stealthy 启用并开着这一项时，Toolbelt 为技能检定算出的掩护按「无」返回，由 Stealthy 按观察者各算一次。攻击检定和不带检定上下文的掩护高亮不受影响；Stealthy 关掉这一项时修正自动让路。
  - Stealthy 1.8.0 删掉了 `useToolbeltCover`，换成世界设置 `coverProvider`（掩护来源），默认 `disabled`，没有迁移旧值。1.8.0 上以 `coverProvider` 为准：选 Toolbelt（`toolbelt`）时同上让给 Stealthy；默认值或设置里的「Disabled」（存为 `none`）时 Stealthy 不算掩护，修正让路，Toolbelt 的掩护照常进检定。世界里还存着的 `useToolbeltCover` 在 1.8.0 上不再读。选 AutoCover（`autocover`）时也让路，这种组合没有核过。

状态：`toolbeltCover.stats` 的 `wallsWithCover` / `wallsWithoutCover` 是「Cover if Movement」墙被判成有／无掩护的次数，`stealthDeferred` 是让给 Stealthy 的技能检定数。

核验：本机隔离 Foundry 14.368 + PF2e 8.7.0 + Toolbelt 3.61.3 + Stealthy 1.3.1。修正关闭时，开着的门、只挡视线的墙、只挡声音的墙都返回 `standard`；躲藏（骰面 9，选中隔墙的观察者）总值含 Toolbelt 的 +2，Stealthy 再加 +2，对隔墙观察者的差值是 +3（应为 +1），对无墙观察者是 +1（应为 −1）。修正开启后，这三种墙返回 `none`，墙和关着的门仍为 `standard`，逐墙设成 Provide Cover 的开着的门为 `standard`；躲藏总值不再含掩护，Stealthy 只加一次；攻击检定在关门时 DC 12、开门时 DC 10（AC 10）。Stealthy 1.8.0 的 `coverProvider` 只在隔离测试里用替身设置核过 `toolbelt`、`disabled`、`none` 三个值，没有在 Foundry 里实际掷过。

## 0.6.31：三处安装前检查改按能力判断

Foundry 14.370 和 Dice So Nice 6.4.5 改了上游文本，下面三项因此没装上、退回原生。修正本身没有改，只放宽装不装的判断：

- **Token 目录移动更新**（`tokenDirectory`）：`PlaceableTab` 的 `_applyFilters`、`_getPlaceableFromElement`、`_prepareSearchContext` 不再逐词比对原文（14.370 给它们加了空场景保护）。现在要求三者是 `PlaceableTab` 原型上的普通方法、`TokenTab` 没有覆盖；`_applyFilters` 还要遍历 `[data-entry-id]` 条目并重设 `hidden`，因为省去重建时由它代替重绘刷新筛选结果。其余 21 个方法和 getter 仍逐词比对。
- **旧导入器兼容的场景部分**（`legacy`）：schema 字段类型改用 `instanceof` 判断，接受子类。14.370 的 Level `elevation` 改用 `NumberField` 的子类 `ExtendedNumberField`。
- **DsN 动画收尾恢复**（`dsnChat` 的 `queueCompletionStatus`）：不再核对整个 DiceBox 类、`animateThrow`、两个引擎方法和六个 ticker 消费方法的 SHA-256，改为检查：DiceBox 里对 `animateThrow` 的引用都是 `this.animateThrow`，原有的六个消费方法仍这样引用，新增的同类方法一并跟踪身份；类里没有私有成员，因为接管期间 `animateThrow` 以 Proxy 为接收者运行；`animateThrow` 里仍有队列按摘要识别的两个收尾闭包；`handlePersistentThrowCompletion` 和 `handleSpecialEffectsInit` 是异步函数。队列、Accumulator、`attach`、两个 `startUnifiedBatch`、worker `exec`、两个收尾闭包和 PersistentDice 桥仍按摘要核对。

隔离测试和离线探针用 Foundry 14.369 / 14.370 的实际方法和 schema、DsN 6.4.2–6.4.5 的实际类核过；实际世界中的效果需客户端核验。

## 0.6.30：日历 HUD 与 Token 目录更新

- **Calendaria HUD 文本更新**（开关 `calendariaHud`）：保留 visual tick 和世界时间回调的完整执行，只在回调期间拦下时间、日期纯文本节点的同值 `textContent` 写入。秒显示、跨日、倒退、月相 HTML 和天体更新继续走 Calendaria；不隐藏 HUD，不停时钟，也不降低更新频率。
- **原生 Token 目录移动更新**（开关 `tokenDirectory`）：已渲染的原生停靠目录收到纯 x/y 更新，且可见成员与 DOM 一致时，保留原生过滤更新，省去条目 HTML 重建。名称、隐藏、锁定、层、高度、创建删除、未知字段、混合批次、弹出目录和自定义目录继续走原生。存在高度筛选或筛选窗口时，也保留原生重绘及清理行为。

两项默认开启，在 `setup` 同步安装，分别关闭后刷新生效。状态键与开关同名：`calendariaHud.stats` 的 `adapted` 是接管的 HUD 回调数，`skipped` / `written` 是拦下的同文写入 / 放行的写入；`tokenDirectory.stats` 的 `skipped` / `delegated` 是省去重建 / 交回原生的次数。

本轮新增修正针对 Foundry 14.369、PF2e 8.6.1 和 Calendaria 1.4.8 的实际源码及隔离浏览器核验。Token 目录核对24个原生方法/getter及消费者；Calendaria核对HUD和核心Hooks契约，只接管本次HUD渲染新注册的两条回调。源码、包装链或节点结构不符时保留原路径；版本数字本身不决定是否安装。Calendaria 未启用时报告 `skipped / module-inactive`。

## 0.6.29：旧 Quench 动画的手动维护工具

AA8 忽略 schema 4 的自定义动画，旧 Quench 可能因此回退到全局同名配置。`scripts/maintenance/quench-aa8.mjs` 提供纯函数 `migrateQuenchFlags(flags)`，只接受已核对的蓝色水花配置：施法者位置、重复 3 次、无声音和附加效果、非持续。其他配置会抛出错误，避免丢失未支持的定制。

该工具没有启动钩子；安装升级不会修改世界物品。维护时先备份原 flags，显式导入工具，将返回的种子交给 AA8 原生模型补全和验证：

```js
const {migrateQuenchFlags} = await import('/modules/av-v14-hotfix/scripts/maintenance/quench-aa8.mjs');
const candidate = AutomatedAnimations.DataModels.validateEntry(migrateQuenchFlags(savedFlags));
```

确认候选后应整体替换 `flags.autoanimations`，不能与旧字段合并，也不能只把版本数字改成 5。维护者需自行限定目标、核对当前值并保存备份；这段示例只构造候选，不写文档。

转换遵循 [AA7 的 schema 5 迁移](https://github.com/theripper93/autoanimations/blob/7.1.10/src/mergeScripts/items/merges/version05.js)：空的延迟、尺寸、不透明度分别转为 `0`、`1`、`1`。重复间隔明确为 `0`，三份效果几乎同时开始，播放完自然结束；不会变成持续的区域模板或添加水声。

## 0.6.28：退役三处、去掉一批源码指纹、没装上的会说明原因

### 退役

- **汉化索引增量更新**（开关 `babele`）。汉化合集 3.2.3 自己按条目更新索引。0.6.27 已经判定不安装，但每次加载仍要抓三份源码来确认这一点。
- **聊天时间戳格式化缓存**（开关 `duration`）。在 14.369 上因为源码指纹失配一直没装上，收益也只有每次刷新几毫秒。
- **旧导入器兼容里的冒险包设置预注册**。只为 Murder in Metal City 的导入器补 `autoOpenAdventures` 定义。聊天 `type` 和场景旧字段两段兼容保留，开关仍是 `legacy`。代价：Murder in Metal City 13.2.0 的导入器在就绪时会向世界里每个带冒险合集的包读这个设置，没有预注册时它会在控制台报一次「设置未注册」，它自己的自动打开提示随之中断，别的模组不受影响。目前没有世界启用这个模组；要启用，先把它升到 14.0.0 再看。

世界里 `babele`、`duration` 两个开关已保存的值留在数据库里，不迁移也不删除，只是不再注册和读取。`api.status()` 里这三处显示为 `retired` 并附说明；顶层的 `babele` 字段去掉了。

### 不再比对函数文本的五项

以前这五项拿目标函数全文的 SHA-256 决定装不装，上游改一个字节（包括只换压缩名）就静默停用。现在不比对文本，各自靠下面的检查：

| 项目 | 去掉的指纹 | 现在靠什么 |
| --- | --- | --- |
| PF2e 物品名称 | 4 个整函数哈希 | 安装前自检：在世界角色身上和世界物品里的护甲、盾、武器（最多 2000 件）中找一件 PF2e 会为它生成名字的（带符文、材质或品级），把「没有基础类型」「特定物品」「名字被改过」三个条件各翻转一次，原函数每次都原样返回物品名才算这一条验过，三条都验过才安装；现有的物品也各比对一遍原函数和快路径。有一处不一致报 `behavior-mismatch` 不安装，`detail.claim` 写明是哪一条；找不到会被生成名字的物品时报 `skipped / no-generated-name-sample` 不安装。探测只读，不改世界物品。 |
| Tokenizer2 聊天头像 | 3 个整方法哈希 | 只改返回的消息里 `header.message-header > .portrait > img` 这一个元素；找不到就原样返回。 |
| 原生缓冲音频停止 | 14 个成员哈希 | 安装时记下这 14 个成员的函数身份，每次停止前核对身份、状态、缓冲区和节点；有一项对不上就走原路径。 |
| 聊天时间戳 | 4 个核心方法哈希 | 不读核心源码。包住核心的周期刷新：刷新进行期间给每个时间戳元素临时挂一个 `textContent` 访问器，内容相同的写入不执行，其余照常；刷新结束即摘掉。核心自己的循环原样执行。 |
| BBMM / DsN 画质硬锁 | 9 个方法哈希 | 只要求实际包装的三个 DiceConfig 方法和工厂的 `setQualitySettings` 是可写的函数；返回值不是对象时原样返回；预览外观或渲染上下文里缺少被锁的键时判定上游改了选项名，停用并报 `source-changed`。这个检查要到玩家打开 DsN 设置窗口时才会触发。 |

代价要说清楚：这五项以后在上游改了函数体的版本上也会安装，是否仍然正确由上表的运行时检查兜底，不再有「文本变了就一律不装」这道闸。物品名称的自检是抽样核对，不是等价证明：三个条件只在找到的第一件样本上验，也就是一种物品类型、一种符文和材质的组合；上游若只对某一类物品、或只在某种组合下改了规则，验不到。

聊天时间戳的包装在 `setup` 里注册，早于聊天栏首次渲染；核心是在那一刻把刷新方法绑进定时器的。核心将来如果把这个方法改成异步，状态会变成 `ineffective / async-refresh`。

### 仍按源码文本识别目标的

DsN 的聊天恢复、模型加载和队列（38 个哈希），原生 Hooks 记录适配器（7 个），Sundry、Sustain、Reaction、Summons 的回调文本，以及批量删除聊天的收尾闭包。这些修正要改写上游的私有流程，认错目标的后果比不装更糟，所以照旧：对不上就跳过。和以前不同的是，跳过时控制台会有警告。

PersistentDice 桥的配合代码（队列修补里的四个函数指纹和相关分支）保留。

### 诊断

控制台：

- 每一项的每种结果输出一行；结果没变时不重复输出，计数变化不算结果变化。
- 该装而没装上的用 `console.warn`，格式是 `av-v14-hotfix | <开关名> is not active: <状态> (<原因>)`。有多个独立部分的项（`turnLifecycle` 的两段，`legacy` 的聊天和场景，`dsnChat` 的队列和模型）逐部分列出。
- 启动流程走完后，如果还有没装上的，再汇总输出一行。之后状态变化（比如别的模组中途改了被包装的函数）照样单独输出。
- 不算问题、只用 `console.info` 的情况：开关关着；对应的第三方模组没启用；系统不是 PF2e；DsN 还没就绪（无画布模式下一直如此）；上游自己的功能开关关着（Sundry 的「隐藏效果」为 none，Summons 的奴仆自动到期关着，这两种报 `skipped / feature-disabled`）；物品名称找不到会被生成名字的样本（世界里还没有带符文、材质或品级的护甲、盾、武器；上游改成按名字做判断时也会落到这里）。

`api.status()`：

- `patches.runtime` 在启动流程进行中是 `{status:'initializing', step, since, waitedMs}`，`step` 是正在执行的开关名；走完后是 `{status:'ready', elapsedMs}`。据此可以分清「还在加载」和「卡在某一步」。
- 状态键和世界开关同名：`legacy-compat` 改为 `legacy`，`turn-lifecycle` 改为 `turnLifecycle`。
- 已安装的项带 `stats`，是从本次加载起累计的次数，刷新页面归零，不写入世界数据：

| 键 | 计数 | 含义 |
| --- | --- | --- |
| `itemNames` | `fast` / `delegated` | 快路径直接返回 / 交回原函数 |
| `legacy` | `chat` / `sceneCreate` / `sceneUpdate` | 确实迁移了旧字段的调用次数 |
| `sundry` | `fast` / `delegated` | 跳过上游回调的刷新 / 交回上游回调 |
| `timestamps` | `skipped` / `written` | 拦下的同文写入 / 放行的写入 |
| `chat` | `batches` / `messages` | 合并的批次 / 批次里的消息数，两者之差是省掉的收尾次数 |
| `turnLifecycle` | `sustain` / `summons` | 两段各自接管上游回调的次数（0.6.34 起没有 `reaction`） |
| `dsnChat` | `recovered` | 动画失败后恢复聊天的次数 |

隔离回归覆盖以上各项；实际世界里的渲染、多人客户端和其它模组的包装顺序需要在客户端核验。

## 0.6.27 的 PF2e 8.6.1 适配

以下各节是历史记录。其中按完整函数文本登记名称、头像、音频、时间戳和画质的做法，以及索引适配，已被 0.6.28 取代。

PF2e 8.6.1 的构建更换了压缩名，`generateItemName` 和聊天消息 `renderHTML` 的函数文本随之改变；0.6.26 在 8.6.1 上对名称和头像两项报告 `unsupported-source` 并跳过。汉化合集 3.2.3 改写了索引回调，0.6.26 的索引契约也不再匹配。

- 物品名称：官方 8.6.1 `generateItemName` 与 8.6.0 相比，符文数据和强化符文标签两个编译闭包换了名称（共五处引用），另有一个以 `return` 结束的 `if` 之后省去了 `else`，执行路径相同。加入 8.6.1 完整函数哈希，提前返回优化及上游生成名称逻辑不变。
- 聊天头像：8.6.1 `renderHTML` 与 8.6.0 相比，监听器对象和 DamageRoll 类两个编译闭包换了名称，四个私有方法改用短名；头像缩放与遮罩的语句没有变化。加入 8.6.1 完整方法哈希，Tokenizer 修正的范围不变。
- 8.5.0、8.5.1、8.6.0 的登记全部保留，仍在这些版本上的世界行为不变。
- 汉化索引：汉化合集 3.2.3 的索引回调不再请求整库重建，改为按文档替换或移除索引条目，自带合并、串行执行和失败后的整库重建。读到这种源码时，索引适配报告为 `retired` 并附说明，不包装合集，也不注册监听。判断依据是唯一的 `indexDocument` 注册回调及其调用的顶层函数，不读汉化模块的版本号；3.2.2 等仍请求整库重建的源码继续按原契约核验，优化照常安装。

名称和头像仍按完整函数文本登记。PF2e 之后的更新只要改动这两个函数的任何字节，包括只更换压缩名，这两项会再次报告 `unsupported-source`，需要重新核验后登记。隔离测试用官方 8.6.1 函数涵盖原生及修正后的头像、物品名称，并用 3.2.3 的索引源码涵盖退役判定；实际世界渲染与其它模组的包装顺序需客户端核验。

## 0.6.26 的第三方接口兼容

运行时不再以 DsN、BBMM、Summons、Reaction、Sustain、Sundry、汉化、Babele、libWrapper 或 Murder in Metal City 的数字版本决定是否安装。

- DsN 6.4.4 的聊天改走 `animateRolls → _showRollList`。逐函数核验这个委托链，并在聊天恢复代理内调用它；多 Actor 分组、有序骰、私密可见性及公开 API 的异常行为继续使用上游逻辑。队列、模型和画质接口与已核验来源一致，原失败恢复继续保留。
- Sundry 只优化已确认的可见性循环、设置读取及背景模块规则；旧循环保持上游行为。Sustain 核验效果筛选及设置常量，Reaction 和 Summons 保留真实 Hook 回调与 Document 身份检查。Summons 2.20.3 的等价缩进变化可匹配，删除范围仍限于该效果所属的未链接场景 Token。
- 汉化 3.2.2 的索引优化核验必要的注册回调、按需模式和标题闭包，以及 libWrapper 的优先级读取和排序规则。无关源码与版本标签变化不会禁用优化；未知接口、局部语义或所有者变化时使用原链。
- Murder 导入器只补缺失的 Adventure 设置定义，保留已注册值。BBMM 读取器继续检查注册表、硬锁结构、当前账户及 GM 豁免。

局部源码读取失败或契约不匹配时，对应项目跳过并在 API 状态中说明；不会通过完整第三方包哈希或版本白名单锁定更新。

## 0.6.25 的 Foundry 核心版本兼容

该轮移除清单的核心最高版本及运行时的核心代数、精确版本白名单。各补丁继续核对实际 schema、API、函数源码、回调与对象身份；未知契约仍会跳过。回合生命周期继续使用当前运行时文档类和原生消费者接口。权限与设置开关保持；第三方版本条件的后续调整见上节。

## 0.6.24 的 PF2e 8.6.0 适配

- 名称、Sundry 图标、回合生命周期及 Tokenizer 头像路径解除 PF2e 主版本和精确版本标签，继续检查系统身份与各自的实际接口。名称在异步源码核验期间仍检查系统、版本值、目标及函数身份是否发生变化。
- 官方 8.6.0 `generateItemName` 与 8.5.1 只差两处编译闭包名称；无基础类型、特定物品和自定义名称仍会先枚举武器表。加入 8.6.0 完整函数哈希，保留提前返回优化及上游生成名称逻辑。
- 8.6.0 聊天头像为 `scaleX` 增加绝对值处理，仍使用地图缩放、动态环补偿和径向遮罩。Tokenizer 修正继续只处理有 Tokenizer2 flags 的说话者头像。安装时同步核验完整原生 `renderHTML`，接受已核验的 8.5.1/8.6.0 源码；未知实现跳过。

版本号不再代替契约检查。未来 PF2e 若改变目标函数，名称或头像适配仍会报告 `unsupported-source`，需要重新核验。官方函数隔离测试涵盖原生及修正后的头像、物品名称；实际世界渲染与其它模组的包装顺序需客户端核验。

## 0.6.23 的 DsN 队列适配

- DsN 6.4.3 新增了启动和收尾 catch，但启动拒绝后仍会保留 `rolling/_preparingThrow`、pending binds 和临时关闭的碰撞。补修释放受影响批次，恢复其碰撞和 binds，让后续投骰继续。
- 特效、碰撞或位置 worker 收尾拒绝时，该批次返回 `false`，聊天继续沿原生流程恢复。旧批次迟到的特效结果不会结束正在运行的新批次。
- 队列、Accumulator 回调与完整 DiceBox 使用一致的旧版或 6.4.3 来源组合，并核验实际实例、原型上的 ticker 消费方法。实例使用稳定且可恢复的 ticker wrapper，原生 prototype `animateThrow` 及私有特效闭包继续实际执行。原生 spawn、淡出和清场重新注册也使用同一实例函数；异步收尾继续前核验画板、engine、每批 worker/exec、消费者、callback 与 throws 身份，旧清理等待期间的 ticker 帧不会触碰替换的所有者。
- 支持已核验的 PersistentDice adapter 对 spawn、clearScene 与 completion 的窄包装，保留其实际函数值及 dispose 身份判断；原生两个 Promise 消费者也适配桥返回的外层 Promise，外部 await/catch 保留原生行为。等待具体 `box.ready`，质量更新或重建画板时重新安装；未知或混搭来源跳过对应路径。`api.status().version` 与清单同为 0.6.23。
- 在投骰、特效或 worker 等待期间启用、停用 PersistentDice，只有同一画板、engine、worker、callback 和 throws 上完整且已核验的桥安装/拆除才更新该批次的引用；受影响批次明确结算，后批次继续。未知换属在收尾前释放捕获等待为 `false`，保留新所有者的物理状态；未知原生业务异常仍抛出。
- 持久骰或交互骰保留 ticker 时，下一批原生 spawn/simulate 等待仍可运行正常帧。只有该启动尚未取得 callback/throws、且仍在 `_preparingThrow` 阶段时接受原生 null 状态；取得后撤销继续按严格批次身份处理。
- 6.4.3 的聊天、模型和画质函数与已核验来源一致，既有 BBMM 五项画质锁、正常投骰、爆骰、私密及交互 pending 规则保留。新 fixture 独立保存，旧来源记录和历史回归继续保留。

隔离回归涵盖源码契约、失败恢复与并发所有权；实际世界的画面、帧率及第三方完整工作流需另行客户端核验。模型下载失败补修仍需要完整刷新已卡住的旧客户端。

## 0.6.22 的上游维护

- 退役 Grid 距离与未绘制 Token 光环修补，使用上游 2.3.1；退役 BBMM 旧设置值恢复监听器，使用上游 1.4.11 的子菜单硬锁及通知。历史世界开关和 BBMM 规则保留，不迁移或删除。
- 五项 DsN 画质硬锁继续通过独立的 BBMM 规则读取器执行。读取器检查同步开关、当前账户、GM 豁免、真实注册表与规则结构；软锁、未注册项及非法值不强制执行。
- DsN 采用 6 主版本与 Foundry 14 主版本保护，并逐函数验证聊天、模型、队列、画质读写和预览契约。6.4.2 的新画质上下文已核验，阴影支持 `medium`。模型下载/解析与 worker/特效失败仍沿原生流程恢复聊天和下一批投骰，保留私密及交互规则。
- Summons 2.20.2 的到期回调仍需保护：只删除严格属于该到期效果的未链接场景 Token。改用 2 主版本加实际回调与 Document 所有权校验。
- PF2e 名称优化与 Sundry 的 PF2e 图标路径按实际函数及原生 Sprite 属性校验，解除已由这些契约覆盖的精确 PF2e 小版本标签。

DsN 状态中的 `modelStatus`、`modelPendingAtInstall`、`queueStatus` 与 `queueCompletionStatus` 分别说明模型、旧加载、启动队列和收尾消费者的安装情况。完成函数或消费者不匹配时只跳过相应路径；不使用超时强制成功。已卡住的旧客户端需要完整刷新。

## 历史维护记录

### 0.6.21 的 DsN 收尾补修

- 特效或物理 worker 收尾失败后，释放当前批次的等待，恢复聊天显示并继续后续投骰。
- 保留成功动画的等待、私密投骰和爆炸骰的顺序；只适配已核验的 DsN 6.4.1。

本次 Sequencer 4.2.3 的内部 await 取消补修单独部署，不包含在 Hotfix ZIP 中。

### 0.6.20 的 BBMM 并发补修

- 恢复硬锁值期间收到的新设置写入会正常安排下一次恢复，避免漏掉并发修改。
- 待处理标记在执行恢复前释放；原有值比较仍会跳过已经符合锁定值的事件。

### 0.6.19 的 Sundry 1.11.0 适配

- 支持 Sundry 1.11.0，继续跳过显示状态未变化时的效果列表读取。
- 1.11.0 已减少重复图标写入；效果列表仍在每次刷新时读取，因此这部分优化继续保留。
- 悬停、高亮、效果时长和其他模组管理的背景显示行为保持一致。适配不缓存 Actor 或效果列表。

### 0.6.18 的 Grid 2.3.0 适配

- **夹击**：继续使用 Grid 上游已修好的委托，本模组不覆盖 2.2.2/2.3.0 的夹击方法。
- **普通方格距离**：2.3.0 已修复重复扣减触及的问题；仍保留 PF2e 原生距离路径，保证数值一致。例如触及 10 尺、跨三个对角格时，PF2e 8.5.1 返回 15 尺，Grid 2.3.0 返回 20 尺；两者都在触及以外。
- **光环**：保留未绘制 Token 的空对象保护，并沿用 2.3.0 的实际距离与半径比较。碰撞、墙体、六角、无网格及自定义夹击继续走 Grid 原逻辑。
- 当时仅接受核验过的五个上游脚本哈希；这些安装分支现已随 Grid 修补退役。

### 0.6.17 的镜像验证补修

- **骰子初始化时机**：在 setup 阶段注册监听，并等待当前 DiceBox 的初始化完成。画板重建后重新安装队列恢复；旧画板的延迟回调不覆盖新画板。
- **自定义骰子模型加载失败**：补上 DsN 6.4.1 模型加载器缺少的错误回调，使下载、解析失败能进入聊天恢复流程。失败后可重试，不修改成功加载、私密骰或交互投骰的原生规则。
- 诊断状态增加 `modelStatus` 和 `modelPendingAtInstall`。正常完整刷新后应为 `installed` 和 `0`；已经卡住的旧客户端需要刷新。

### 0.6.16 的修复

- **聊天骰点恢复**：Dice So Nice 6.4.1 的动画启动失败后，释放该批次的等待，再继续原生聊天显示流程。修复原生异步队列丢失拒绝、导致后续骰点一起等待的路径；保留私密骰、交互式投骰、原生显示顺序及权限，不靠超时强制显示消息。
- **共享回合兼容**：Toolbelt 的临时参战者没有持久 ID；Reaction Checker 1.4.3 不再对它执行需要真实参战者的写入及出卡。Sustain Reminder 1.1.0 遇到无 Token 的真实 Actor 时仍正常生成维持提醒。
- **奴仆到期清理**：Summons Assistant 2.19.0 只删除与到期效果严格对应的未链接场景 Token，避免把世界 Actor 的空 parent 当作 Token 删除。
- **Grid 2.2.2**：恢复普通方格的 PF2e 原生距离计算，保留 Grid 的碰撞、光环、六角及无网格路径；补回光环处理空 Token 对象的检查。2.2.2 已修好的夹击委托不再由本模组覆盖。
- **Sundry 1.10.3**：核验其效果图标实现与 1.10.2 相同，恢复跳过无实际变化的重复效果计算。

Dice So Nice 的修复针对已复现的动画失败及队列等待，不涵盖网络断开、服务器未创建消息等其他缺失原因。上述回归不等同于正式世界的帧率验收。

## 退役的修复

| 项目 | 处理与依据 |
| --- | --- |
| Patreon 3.2.28 关系线刷新优化 | 删除安装入口、设置及实现。退役依据为上游 3.2.29 增加的相关 flags 检查。 |
| Wayfinder 14.0.1 迷雾适配 | 删除安装入口、设置及实现。上游 14.1.1 已重写纹理读取与释放，旧版本适配不再适用。 |
| Wayfinder 独立 SIMD 文件补丁 | 退役时的 14.1.1 已使用官方文件；无需恢复旧 14.0.1。 |
| Grid 距离、夹击与光环 | 删除安装入口、设置、监听器和运行时实现；自 2.3.1 起全部使用上游。 |
| BBMM 旧玩家设置值恢复 | 删除安装入口、设置与旧事件监听器；当前 1.4.11 子菜单硬锁和通知使用上游。五项 DsN 画质桥继续保留。 |
| 汉化索引增量更新 | 0.6.28 删除安装入口、设置及实现。汉化合集 3.2.3 的索引回调自己按条目替换和移除。 |
| 聊天时间戳格式化缓存 | 0.6.28 删除安装入口、设置及实现。14.369 上已不匹配，收益很小。 |
| 冒险包设置预注册 | 0.6.28 从旧导入器兼容里删除。只服务于 Murder in Metal City 的导入器。 |
| 原生缓冲音频停止 | 0.6.34 删除安装入口、设置及实现。核心 14.370 的 `_stop` 自己停掉 STOPPING 状态的缓冲音源（核心 #14763）。 |
| 共享回合兼容的 Reaction Checker 部分 | 0.6.34 从回合生命周期里删除。已经没有世界启用 `pf2e-reaction`。 |
| 战斗形态体型 | 0.6.40 删除安装入口、设置及实现。PF2e 8.7.1 起战斗形态在 `beforePrepareData` 里改体型，早于 token 尺寸排队（PF2e #23678）。 |

Wayfinder 新版没有等价采纳旧补丁的所有延迟刷新策略，不能据此宣称全部寻路或拖图卡顿已解决。已保存的旧世界设置可以留在数据库中，不再注册或读取，也不需要为清理设置写入世界数据。

## 继续保留的修复

| 项目 | 当前范围 |
| --- | --- |
| 旧导入器兼容 | 核验 ChatMessage 的 type/style 字段、Scene/Level 目标字段类型、嵌入关系及公开创建/更新 API 后，旧 type → style、旧 Scene 图片字段 → levels；现代字段优先。契约不符或运行中更换目标类时原样透传。 |
| PF2e 物品名称 | 检查 PF2e 身份，安装前在世界物品上逐条验证三个提前返回的条件；对无需自动改名的原生分支提前返回。 |
| 聊天时间戳 | 核心周期刷新时跳过同文 DOM 写入；保留实际时间变化。 |
| 批量删除聊天 | 保留核心删除队列及每条删除事件，合并同批动画结束后的布局操作。 |
| Tokenizer2 聊天头像 | 有 Tokenizer2 flags 的头像恢复原生尺寸，清除地图缩放引入的遮罩。8.6.0/8.6.1 仍保留原生地图缩放路径。 |
| BBMM / DsN 画质硬锁 | BBMM 注册表与规则契约、DsN 方法形状检查；读取、保存、重置、画质预览及画板重建遵守已有五项锁。 |
| Item Activations 中文启动项 | 模组正要创建的动作去掉名字里多余的破折号，没有特征时按本地化特征名补上；slug、flags 和已有的动作不动。 |
| TokenImage 缩放 | 没开自动缩放的 token 也套用非 `initial` 阶段的缩放，按 PF2e #23641。 |
| Stealthy 藏匿 `SLUGS` | Stealthy 源码里有没声明的 `SLUGS.` 读取、全局上又没有时，补一个只读的 `SLUGS`。 |

Sundry 与共享回合/奴仆清理使用已验证的原生 Hooks 记录适配器，保留监听 ID、槽位、once 及其它监听器。Grid 已无本地适配或重复监听器。

## 版本守卫审计

| 路径 | 当前守卫与理由 |
| --- | --- |
| 包入口及核心补修 | 没有 Foundry 核心代数或精确版本门槛。批量删除聊天和 Hooks 适配器保留源码文本保护；时间戳自 0.6.28 起只做 API 与身份检查；音频那项 0.6.34 退役。旧导入器按 ChatMessage/Scene/Level schema、API 与目标类身份检查，schema 不符不转换输入。核心标签只用作来源和已验证基线记录。 |
| DsN 聊天/模型/队列 | 解除精确 6.4.1 / 14.368；保留逐函数及回调哈希、实例/原型所有权、具体 ready Promise 与批次所有权。队列和回调按旧版、6.4.3 或 6.4.6 来源核验。6.4.6 让隐藏骰子的客户端把别人的掷骰按估计时长排进第二条计时队列（`heldRolls`），`renderRolls`、`showForRoll` 因此改了，新增的 `_holdRoll` 一并按摘要核对；第二条队列不接管，排队失败经 `showForRoll` 的恢复照常显示消息；自 0.6.31 起 DiceBox、`animateThrow`、两个引擎方法和 ticker 消费方法改按形状检查（`this.animateThrow` 引用、无私有成员、收尾闭包仍在、引擎步骤为异步函数）；PersistentDice 窄包装按函数源码组合及进行中引用核验。普通批次捕获实际 worker.exec 引用；已装桥的原生恢复引用另核验 worker prototype RPC 源码。完整 bundle 哈希仅用于 fixture 来源。 |
| DsN 画质 | 没有 DsN/BBMM 版本门槛；自 0.6.28 起不比对函数文本，检查三个被包装方法和 factory 方法的形状、返回值类型和被锁的键是否还在。注册表和规则不符合时跳过。 |
| BBMM reader | world Boolean/Object 注册定义、client/user 目标、namespace/key/value/soft 结构。只读取规则，不恢复旧通用设置监听器。 |
| Grid / BBMM 旧修补 | 已删除运行时守卫和实现，使用当前上游；历史数据保留。 |
| PF2e 名称 | 没有 PF2e 版本门槛；自 0.6.28 起不比对函数文本，保留 PF2e 身份检查，安装前同步自检分支判定。 |
| Sundry | 解除 PF2e 版本标签，检查 PF2e 身份与原生 Sprite 的可写 boolean `visible` 契约。可见性循环、设置读取、背景规则及绑定采用局部源码契约，另核验真实 Hooks 回调；旧循环保持上游。 |
| 回合生命周期 | 解除核心 14.368、PF2e 版本与 Summons 2.19.0 标签；保留 PF2e 身份、原生 Hooks 回调及严格 Document 关系。Sustain 的私有效果筛选与常量另行核验。Reaction 部分 0.6.34 退役。 |
| Babele 索引、旧冒险导入器 | 0.6.28 已退役，运行时不再有对应代码。 |
| Tokenizer | 没有 PF2e 版本门槛；保留 PF2e 身份与 libWrapper API 检查，自 0.6.28 起不比对 `renderHTML` 文本。 |
| 亵渎堡垒瓦片 | 没有模组版本门槛，也不比对源码；按模组文件头写明的节点结构检查每个节点，并核对未加载的层确实显示最近一个已加载上级。任何一项不符就整套不卸载。 |
| PF2e HUD 先攻栏 | 没有 pf2e-hud 版本门槛；按应用 id 认出先攻栏，要求 `_replaceHTML` 仍把渲染结果整块写进 `innerHTML`，并且 `render`、`close`、`_replaceHTML`、`_onRender` 没有被别人在实例上覆盖。 |
| Item Activations | 没有模组版本门槛，不读模组源码；按 `grantedBy` flag 认动作，只改名字和特征。 |
| TokenImage 缩放 | 没有 PF2e 版本门槛，不比对哈希；按词法核对 `applyChange` 的守卫、`switch`、缩放分支和末尾调用，压缩名按位置比；已是 #23641 的形状就不装。 |
| 战斗形态体型 | 0.6.40 已退役，运行时不再有对应代码。 |
| Stealthy 藏匿 `SLUGS` | 没有 Stealthy 版本门槛，不比对哈希；按词法读它的 esmodule，只在有 `SLUGS.` 成员读取、这个名字又没有别的用法时才装；全局上已有 `SLUGS` 就不装。 |
| Calendaria 团队休息 | 识别按角色触发、500 毫秒防抖的回调形状，并检查 Calendaria 时间与过场 API。仅在唯一匹配时替换该监听器。 |
| Calendaria HUD | 没有 Calendaria 版本门槛；自 0.6.35 起不比对 HUD 类，`_onRender`、`_onClose` 按形状比，压缩短名和私有成员名换了也认。核心 Hooks 仍按函数指纹核对；包装链、新注册的两条回调和时间、日期节点在每次渲染和回调时检查。 |
| Toolbelt 拆分叠放 | 没有 Toolbelt 版本门槛，不读它的源码；只认 `pf2e-toolbelt.betterInventory.splitItem` 设置、库存页 `.tab.inventory .items [data-item-id] .quantity span` 这组选择器。Toolbelt 不再读 `innerText` 时修正只是空转。 |

## 安装、验证与回退

备份旧目录后，将本目录安装到 `Data/modules/av-v14-hotfix`，在需要的世界启用并完整刷新客户端。退役的 `scripts/patches/patreon.mjs`、`wayfinder-fog.mjs`、`wayfinder-fog-texture.mjs`、`grid.mjs`、`bbmm-locks.mjs`、`babele.mjs`、`duration.mjs`、`sound-stop.mjs`、`battle-form-size.mjs` 应从部署目录移除。回退可恢复原目录，或关闭本模组后刷新。

发布包使用独立版本标签 `av-v14-hotfix-v<版本>`。安装时从所选标签取 `module.json` 和同一版本的 `av-v14-hotfix-<版本>.zip`。

运行 `node --test tests/*.test.mjs` 验证隔离回归。原生函数摘录及其来源记录在 `tests/fixtures`；音频、设置操作符等测试需本地 Foundry 安装，可用 `FVTT_NATIVE_APP` 指定 `resources/app`。HUD 原版源码测试用 `CALENDARIA_148_BUNDLE`、`CALENDARIA_1410_BUNDLE`、`CALENDARIA_1411_BUNDLE` 分别指向 1.4.8、1.4.10、1.4.11 的 `calendaria.mjs`；Stealthy 整份打包的测试用 `STEALTHY_161_BUNDLE`、`STEALTHY_150_BUNDLE` 分别指向 1.6.1、1.5.0 的 `dist/main.min.js`。都按文件 SHA-256 核对，未设置的版本会跳过。具体运行命令、数量、跳过项和部署哈希以本次修复回执为准。

本安装包只包含 Hotfix 自己的文件。另有第三方自动化的 GM 举盾结算修复、Sequencer 4.2.3 动画取消修复和 Trigger Engine 来源类型检查，单独记录与部署，不由此安装包代替。Sequencer 4.3.0 的 `_initialize` 与 `_createSprite` 已自带初始化取消保护，使用 4.3.0 的世界不需要该文件补丁。Narrator、Party Automation、Prime 及世界地图资源不属于本包。

本版没有通过删灯、删声音、改区域或改变画质目标来处理卡顿。实际一层地图右键拖动仍需使用修复后的客户端采样确认。
