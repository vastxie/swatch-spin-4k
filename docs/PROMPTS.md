# 模型提示词与 4 段 Agent 提示词

[English](PROMPTS_EN.md) | **中文**

给生成模型（生图、生视频、配乐）的提示词按真实原文贴出；给 Coding Agent 的 4 段提示词与拆解文章完全同步，可直接复制改用。

---

## 1. 即梦 Seedance 2.5 · 匀速转身（每套一条）

设置：首尾帧模式，**首帧和尾帧放同一张定妆图**（转一圈正好首尾闭合）；9:16；先 480p、5 秒、1 条出样片，抠图拼进背景确认没有跳帧，再升档到 4K。

**工程完整版提示词（本次实拍使用）**：

```text
纯白无缝 #FFFFFF 高调商业影棚360度定格旋转展示。固定正平视机位完全静止，不推拉、不摇移、不缩放，景别与构图全程锁死。画面中央的模特保持首尾帧完全一致的站姿动作、手位、自然表情、身高比例和全身服装（{服装描述}），站在隐形匀速旋转圆台上，从0度正面开始，向同一方向极其平稳匀速地原地顺时针旋转整整一圈（360度），依次自然完整展现正面、左侧面、180度完整背面（服装背面与发型背面结构连贯真实）、右侧面，最后丝滑无缝回到首帧0度正面定格。全程身体中心轴笔直不左右晃动、不上下跳动、脚步不走动、不换姿势、衣服细节与鞋袜不闪烁变形，纯白背景干净明亮无阴影变化，无任何文字与水印。
```

**网页版极简速用版**（如果手动在网页端测试）：

```text
纯白影棚固定机位，模特保持站姿原地匀速顺时针旋转 360 度一圈，首尾无缝闭合，镜头不推拉不晃动，衣料与五官保持稳定。
```

`{服装描述}`：

| 套 | 服装描述 |
|---|---|
| L1 | 橘色针织开衫、浅粉马甲、薄荷绿高领与薄荷绿中筒袜粉色玛丽珍鞋 |
| L2 | 浅蓝牛仔外套、亮红拉链卫衣、白印花T恤、阔腿牛仔七分裤与红帆布鞋 |
| L3 | 柠檬黄麻花短袖、浅蓝三角巾、系腰浅蓝衬衫、深棕热裤、深棕中筒袜与浅蓝雨靴 |
| L4 | 天蓝尼龙冲锋衣、棕色内胆领、墨绿衬衫领带、棕色粗花呢百褶短裙裤与浅粉毛绒高跟凉鞋 |

要点：**只让视频模型干最稳的活**——把它当成「360° 素材采集机」，纯白底、匀速、原地、转一圈。急甩、急刹、定格一个字都别写进提示词，全部交给 `scripts/render.py` 按角度查表变速。模型实际转得也并不完全匀速（正面附近会「停住」），`scripts/calibrate.py` 会量出每帧真实朝向角。

---

## 2. 定妆照 · 四图解耦（以 L3 为例）

L3、L4 定稿所用的方法：先盯稳身高基准图（避免源头手臂偏细一路带偏），再把四样东西拆开喂，各管一件事。同一套结构分别交给即梦 Seedream 5.5 和 Codex 生图，L3、L4 最终采用的是 Seedream 5.5 的结果。

| 参考图 | 管什么 |
|---|---|
| 图 1：纯服装拆解图 | 衣服、颜色、材质、鞋袜 |
| 图 2：白模姿态图（Blender 白模摆成原片的站姿） | 姿势、头的角度、手脚位置 |
| 图 3：身高基准图（主角穿基础款的全身照） | 身材比例、身高、构图 |
| 图 4：主角脸 | 脸和发型 |

```text
Ultra high-key bright commercial fashion lookbook full-body studio photograph on a pure seamless #FFFFFF snow-white studio background, strong overhead softbox and bright floor bounce lighting so skin, arms, hands, thighs, and knees are luminous porcelain-bright with almost zero shadows. Strict 4-reference fusion: (1) Identity & Hair: exact same 22-year-old East Asian woman from attached image 3 and attached image 4 (exact face, layered dark-brown collarbone wolf-cut bob hair, relaxed lively subtle playful half-smirk, zero stiff smile); (2) Body Proportions: strictly follow the healthy, natural, well-proportioned realistic arms, wrists, full-sized hands, and straight legs of attached image 3 (NEVER overly skinny arms or hands); (3) Pose: strictly follow the exact standing pose, head tilt, arm angles, hand placement at hips/waist, and staggered front/back foot stance of the 3D mannequin in attached image 2 (do NOT render gray clay surface — render a real live woman); (4) Outfit & Footwear: dress her 100% faithfully in every exact garment, color, texture, socks, and rain boots from attached image 1 (lemon-yellow cable-knit short-sleeve top with tiny chest pin, powder sky-blue triangular neck scarf, light-blue chambray shirt tied around waist with long draping sleeves, dark brown mini shorts, dark brown ribbed knee socks, matte powder sky-blue rain boots with front badges). Clean centered full-body vertical framing matching attached image 3, crisp magazine quality, zero text.
```

不要把带别人身体的原片截图整张喂进去：脸会像硬 P 上去的，身材也会跟着原图乱飘。

---

## 3. Lyria 3.5 · 配乐（L 版，成片用的 L2 段出自这一首）

```text
Instrumental only, no vocals, no electronic synths, no EDM risers, no lush pads, no dreamy reverb, no soft lo-fi, no neo-soul, no sound effects.
An ultra-tight, compact, razor-sharp high-fashion Paris runway editorial instrumental at strictly 108 BPM in E-flat minor, 4/4 time (exact straight 16th-note grid, zero swing, zero laid-back feel). Dead-dry close-mic live studio mix with knife-edge transients and punchy stop-start rhythmic cuts:
- Aggressive, punchy PICKED electric bass guitar (crisp pick attack, clipped short staccato notes, tight punchy low end — NOT soft, NOT mellow).
- Razor-short choppy palm-muted clean electric guitar rhythmic stabs (dead-dry percussive staccato hits, never sustained or ringing out).
- Ultra-tight, punchy close-mic dry acoustic kick drum, razor-crisp tight dry snare/rimshot, and sharp crisp handclaps/finger snaps on beats 2 and 4. Zero cymbal wash, zero reverb tail.

[0:00 - 0:02] Cold Minimal Countdown (1 bar): Tense, ultra-tight muted dry rimshot clicks and clipped low staccato picked bass pulses only, cutting to a sharp dead-stop micro-silence right before 0:02.
[0:02 - 0:04] Bar 1 — Hard Unison Drop: Instant zero-riser SLAM right on Beat 1! Punchy picked bass, choppy staccato muted guitar stab, and tight dry kick hit together in razor-sharp unison, launching a compact, driving, stop-start runway groove with crisp clap-snaps on beats 2 and 4.
[0:04 - 0:07] Bar 2 — Sharp Cut 2: Hard unison bass + muted guitar + kick stab right on Beat 1, razor-tight choppy 16th-note staccato pocket, crisp snap accents, sharp syncopated pickup into Bar 3.
[0:07 - 0:09] Bar 3 — Sharp Cut 3: Instant punchy step-up bass + choppy guitar unison stab right on Beat 1, compact high-tension runway stride, zero looseness.
[0:09 - 0:12] Bar 4 — Sharp Cut 4: Authoritative hard unison stab on Beat 1, razor-tight staccato bass and muted guitar locking cleanly to a crisp dry cutoff on Beat 4.
[0:12 - 0:30] Escalated Tight Runway Sequence: Repeat the tight stop-start countdown into an even punchier, sharper, more percussive 4-bar staccato picked-bass and choppy muted-guitar groove with unmistakable hard unison Beat-1 hits every single bar (every 2.22 seconds), ending on a razor-clean dead stop.
```

时间轴按画面的换装强拍写（每 4 拍 2.22 秒一次），这样重拍正好落在色卡射出的那一帧。

---

## 4. 给 Agent 的四段通用提示词

### 提示词 1 · 开工前先评估确定性与不确定性

```text
我想复刻这条参考视频【放原视频路径】，先别急着写代码，也别急着调生图或视频模型。我们先一起讨论一下方案：
1. 评估确定性与不确定性：把画面按「几何动效 / 文字排版 / 卡点节奏」和「真实主体 / 表演动态 / 材质光影」拆成两块，列出哪些确定性任务必须写代码管死，哪些不确定性留给 AI 生成，以及打算怎么锁住质量。
2. 找关键机关：判断画面里的转场、擦除、遮挡或变色效果，能不能直接用代码图层当透明遮罩（Track Matte）或合成轨道，省掉手抠或硬让模型扛。
3. 提前排雷：直说这套复刻最容易翻车的 3 个环节（比如主体一致性漂移、高速变速变形、文字乱码或边界穿帮），每个环节准备怎么低成本提前验过。
4. 排分步路线：按「0 成本验证 → 低清跑通 → 高清升档」列一版推进步骤，先给我看方案，一起来评估可行性。
```

### 提示词 2 · 剥离代码动效层 + 逐帧反推轨迹

```text
我要把参考视频里适合代码控制的几何、图形或文字动效剥离出来，用纯代码重绘成目标分辨率与帧率（比如 4K 60fps），不要凭肉眼写近似动画交差。请按 4 步做：
1. 分离主体与动效：按原帧率完整拆帧，把前景主体（人物 / 商品 / 道具）与需要代码重绘的动效层分离开。
2. 逐帧反推轨迹：逐帧测量每个动效元素的位置、角度、缩放、出现时机和前后遮挡顺序，导出结构化数据，标清匀速段、加速峰值和拟合误差。
3. 核查遮罩联动：验证画面的转场、遮挡或变色效果，能否直接拿代码动效层的透明通道当 Track Matte（轨道遮罩），不要靠手写近似动画蒙混。
4. 并排验收：代码渲染完后，输出「原片 vs 纯代码动效层」左右并排对比视频给我看。
```

### 提示词 3 · AI 主体素材层 4 道防烧额度门禁

```text
进入 AI 主体素材层（人物 / 产品 / 动作）前，先守住下面 4 道门，上一道没经我确认，不要跳过、不要消耗视频额度：
1. 0 成本占位验通门：先用简易 3D 白模或纯色占位体，按反推的轨迹把位移、缩放、节奏和遮罩联动整条跑通，确认零穿帮再生成正式主体图。
2. 拆要素锁源头门：把主体关键要素拆开喂给生图模型（比如外观身份、比例基准、单品道具、姿态构图分开输入），避免直接喂带干扰元素的原片整图，先出齐全部基准图并统一打光、视角和比例再开拍视频。
3. 低清小样预算门：视频生成先跑最低清短样片（如 480p），抠图拼进代码背景确认动作自然、无跳帧变形后，先给我精确额度或成本报价，我批准再升档 1080p 或 4K。
4. 模型只拍标准素材，变速卡点全交代码：不要用提示词硬逼视频模型卡复杂变速节奏。让模型拍出稳定、匀速、可循环的基础动作素材，再由代码抠图钉齐，按前面反推的节奏蓝图重采样对齐快慢变速。
```

### 提示词 4 · 把「看着不对」量化成数据再定点修改

```text
全屏慢放看成片时，我在【具体秒数或画面部位，比如：转场切口 / 主体边缘 / 某件道具颜色】觉得【具体体感：发涩 / 有重影 / 边缘发脏 / 和背景糊成一片】。
先别整片重渲，按 4 步先查再改：
1. 量化找根因：只拆出问题时段的帧序列或局部像素，先把我说的体感量化成可比对的数据（比如卡顿或偷跑了几帧、局部比例差多少、RGB 或 Lab 明度差多少），再说明问题出在源素材、轨迹噪声、采样方式还是调色误伤。
2. 定点修改：只动出问题的局部或时段，别碰已经过关的画面，留好旧参数方便对照。
3. 局部先验图：跑完整高清渲染前，先出「旧版 vs 修改版」的局部放大对比图给我看。
4. 封装复核：最后导出前确认帧率稳定、色彩空间标记规范，画面没有明显偏色或灰蒙。
```
