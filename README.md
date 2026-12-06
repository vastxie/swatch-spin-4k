# swatch-spin-4k · 只用 AI 复刻一条 4K60 色卡变装

[English](README_EN.md) | **中文**

一条 11 秒的色卡变装短片：模特原地转身，背后的巨幅色卡飞过哪里，哪里就从黑白变成彩色，四套穿搭跟着节拍切换。
这个仓库是我（弎水）只用 AI（Coding Agent + 生图 + 生视频 + 生音乐）把它从零复刻到 4K60 的**完整代码和全部素材**。

- 成片规格：2160×3840，60000/1001 fps，670 帧，11.18 s，108 BPM
- 背景（色卡、扇轮、文字、节奏、黑白变彩色的边界）全部由代码逐帧画出来
- 人物：即梦 Seedance 2.5 生成的四段 5 秒匀速转身，先由 RIFE 离线补成 0.5° 密集角度表，再由代码按蓝图变速、合成
- 配乐：Lyria 3.5 生成的原创 BGM
- 灵感与运动设计来自 陶阿狗君（`@taoagou_X`）的色卡变装视频；仓库里**没有**原片的任何画面和音轨（见 [NOTICE.md](NOTICE.md)）

> 这不是一个「丢一句话就能复刻任意视频」的黑盒 Skill（原因见文末），也不是持续迭代维护的框架，而是这次复刻项目的**最终归档参考工程**——你可以直接照着读、照着跑、拿去改，或者丢给自己的 Coding Agent 当模板拆新视频。

---

## 先跑起来：用仓库里的素材复现成片

### 1. 克隆与环境

```bash
# 仓库含定妆照、原始 4K 转身素材、烘焙贴图和 RIFE 权重（约 216 MB），建议浅克隆
git clone --depth 1 https://github.com/vastxie/swatch-spin-4k.git
cd swatch-spin-4k

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # PyTorch 请按你的平台装（CUDA / Apple Silicon）
# 另需 ffmpeg（macOS: brew install ffmpeg）
```

### 2. 准备转身帧

成片用的四套转身帧（已抠图、钉齐身高、标定角度、调好色，约 738 MB，共 470 帧）放在本仓库的 [Releases](https://github.com/vastxie/swatch-spin-4k/releases) 附件里：

```bash
# 下载 turntable_frames.zip 后在仓库根目录解压，得到 turntables/L1..L4/frames/s_XXXX.png
unzip turntable_frames.zip
```

想自己从即梦原始视频一步步做出这些帧，见下面「从头做一遍」的第 5–7 步。

### 3. 渲染

```bash
# 先抽几帧看看（Apple Silicon 上每帧 1–10 秒）
python scripts/render.py --png 180,300,450,598,268 --png-dir out/png

# 整片：4K + 1080p 两路，混入原创 BGM
python scripts/render.py --dense-dir out/dense \
    --out-4k out/swatch_spin_4k.mp4 --out-1080 out/swatch_spin_1080.mp4 \
    --audio assets/music/bgm_lyria35_L2_108bpm.m4a
```

- `--dense-dir` 会先用 RIFE 把每套转身离线补成 0.5° 一张的密集角度表存到磁盘（每套约 11 GB，四套约 45 GB），整片渲染建议加上。
- 整片 4K 渲染在 Colab 的 L4 GPU 上完成：4 路并行建表约 6.5 分钟 + 4 路并行渲染编码约 7.5 分钟（合计约 14 分钟），每次 0.7–1 CCU。
  想并行，用 `--frames 0:168`、`168:336`、`336:503`、`503:670` 分四段渲（分段时先不加 `--audio`），
  再用 ffmpeg 无重编码拼接，最后混入配乐：
  `ffmpeg -f concat -safe 0 -i list.txt -i assets/music/bgm_lyria35_L2_108bpm.m4a -map 0:v -map 1:a -c copy -shortest out.mp4`
- 在 Mac 上也能跑整片，只是慢；渲染器默认全程 float32，和成片在 CUDA 上的结果一致。

**复现精度**：我用本仓库代码在 Apple M5 上渲了 5 帧（四套各一个停留帧 + 一帧高速甩转），和最终成片解码帧对比，
平均像素差 0.41–0.68（0–255），PSNR 43.7–48.7 dB；把同一帧用成片的编码参数压一次，误差也在这个量级（46.7–46.9 dB），
也就是说剩下的差别来自视频编码。13 张卡面贴图和成片当时用的逐字节一致，L1 的调色结果逐像素一致。

---

## 从头做一遍：每一步做什么、确定性与不确定性怎么拆

完整说明（含每一步怎么把直觉量化、踩了什么坑）在 [docs/PIPELINE.md](docs/PIPELINE.md)，4 段通用 Agent 提示词与模型提示词在 [docs/PROMPTS.md](docs/PROMPTS.md)（[English](docs/PROMPTS_EN.md)），试过和没试过的路线（含 11 秒 Seedance 2.5 一次直出实测）在 [docs/TRIED.md](docs/TRIED.md)。

| 步骤 | 做什么 | 工具 | 仓库里 |
|---|---|---|---|
| 0 拆账评估 | 先分清确定性与不确定性：几何、文字、节奏、变色边界全给代码管死，人物与布料光影留给 AI 再逐级锁死 | Coding Agent | — |
| 1 运动蓝图 | 先遮掉前景人物，670 帧逐帧反推扇轮转角、12 张巨卡位置角度、人物转角和缩放 | Coding Agent + DeepLabV3 + OpenCV | `data/*.json`，测量脚本在 `reference/measure/` |
| 2 白模验证 | 0 积分：Blender 穿衣白模按蓝图转身，先把合成和「色卡即遮罩」跑到零穿帮 | Blender + Agent | `reference/whitemodel/` |
| 3 定妆照 | 盯稳身高基准图，再把主角脸、身高基准、纯服装图、白模姿态四要素拆开喂，出四套 4K 定妆 | 即梦 Seedream 5.5、Codex 生图 | `assets/looks/` |
| 4 转身视频 | 把视频模型当「360° 素材采集机」：纯白底匀速原地转一圈 5 秒。先 480p 验动作，过了再升 4K | 即梦 Seedance 2.5（首尾帧模式） | `assets/turntables/` |
| 5 抠图 | 逐帧剥出发丝级半透明软边通道并做前景去污，省掉手动抠像 | BiRefNet_HR-matting（开源抠图模型） | `scripts/matte.py` |
| 6 标定 | 钉齐头顶脚底，按轮廓极值与光流积分标出每帧真实朝向角 | OpenCV + SciPy | `scripts/calibrate.py` |
| 7 调色 | 衣服在 Lab 空间对色卡并保留自然明暗落差；皮肤提亮且保护衣物；修横向抖动 | OpenCV | `scripts/grade.py` + `data/grade.json` |
| 8 合成渲染 | RIFE 离线补 0.5° 密集角度表，按蓝图查表变速、运动模糊、色卡即遮罩、180° 背面交接 | PyTorch + RIFE v4.25 | `scripts/render.py` + `colorcard/` |
| 9 配乐 | 108 BPM 原创卡点音乐，试了 16 版 | Lyria 3.5 | `assets/music/` |

第 5–7 步的命令：

```bash
python scripts/matte.py --videos L1=assets/turntables/L1_seedance25_4k_5s.mp4 --out-root turntables
python scripts/calibrate.py --look-name L1 --rgba-dir turntables/L1/rgba_frames --stab-dir turntables/L1/stab \
    --calib-json turntables/L1/calib.json --qa-strip turntables/L1/qa_calib.jpg \
    --canvas-w 1408 --canvas-h 2816 --source-video assets/turntables/L1_seedance25_4k_5s.mp4
python scripts/grade.py build L1            # 写 turntables/L1/frames，render.py 读这里
```

L3 标定时额外加了 `--trim-head 3 --cx-band upper --const-scale`。注意：第 6 步会覆盖仓库里的 `calib.json`，复现成片时不要跑。

> 关于第 5–6 步的一致性：成片用的转身帧是标定脚本迭代了好几轮之后的结果，脚本在那之后还改过。
> 我用仓库里的脚本对 L1 重新抠图 + 标定，结果见 [docs/PIPELINE.md](docs/PIPELINE.md#5-6-抠图与标定的复现情况)。
> 要逐像素复现成片，请用 Release 里的转身帧。

---

## 目录

```
assets/looks/          四套 4K 定妆图（L1–L4）
assets/turntables/     即梦 Seedance 2.5 生成的四段 4K 5 秒匀速转身（原始输出，未处理）
assets/music/          原创 BGM（Lyria 3.5，108 BPM）
data/                  运动蓝图、人物蓝图、调色规格
turntables/L*/         标定结果 calib.json；Release 里的 frames/ 解压到这里
tex_cache/             成片用的 13 张卡面 / 扇轮贴图（已烘焙，渲染时不需要字体）
weights/rife_v4.25/    RIFE v4.25 权重（MIT）
colorcard/             渲染库：背景、色卡即遮罩、人物合成、RIFE
scripts/               matte → calibrate → grade → render
reference/             生成蓝图的测量脚本、白模脚本（原样保留，供阅读）
docs/                  流程、提示词与 Agent 指令、试过 / 没试过
```

---

## 为什么不做黑盒 Skill，而是直接开源工程代码

折腾到这个精细度，越来越确定一件事：**想把这套活打包成一个丢一句话就一步到位的黑盒 Skill，指望自动完美复刻任意视频，目前真的不现实。**

- **每条爆款视频的底层结构都不同**：视觉机关、镜头运动、遮罩联动和材质陷阱千差万别。这套工程是顺着「色卡即遮罩、360° 匀速采样、180° 背面切头」这套具体解法长出来的，换一条完全不同玩法的视频，底层结构得重新拆过，硬包成一个万能 Skill 只会越套越死。
- **边角问题随具体素材长出来**：腰间系衬衫让转轴偏移、L3 开头几帧关键帧跳变、L1 正面多停数帧导致微颤、褶裙被美肤算法误伤、袜子需要相对色卡留出 CIE Lab 明度差。这些修法都依赖「人眼指出观感不对 → 让 AI 量化成数据和放大图 → 定点微调」，无法靠一套黑盒模板预先写死。

相比打包一个脆弱的黑盒，把跑通的**完整工程代码 + 全部素材 + 拆解与量化排错过程**直接摊开实用得多：你可以拿去当参考工程改，或者直接丢给自己的 Coding Agent 照着拆新视频，哪怕只借其中一招（色卡即遮罩、360° 匀速查表变速、180° 背面交接），也能省掉大半弯路。

---

## 许可

代码和 AI 生成的素材（定妆图、转身视频、配乐、贴图）使用 [MIT](LICENSE)。
`data/motion_blueprint.json` 和 `data/person_blueprint.json` 是从原作者视频里测出来的运动数据，不在 MIT 范围内，
只供学习研究，见 [NOTICE.md](NOTICE.md)。
