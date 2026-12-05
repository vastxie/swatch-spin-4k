# NOTICE · 来源与第三方

## 原作与运动数据

这条片子的创意和运动设计来自 **陶阿狗君（`@taoagou_X`）** 的色卡变装视频。本仓库是学习性质的复刻：

- **不包含**原片的任何画面、截图或音轨。成片里的色卡、扇轮、文字全部由代码绘制，人物和服装全部由 AI 生成，配乐是 Lyria 3.5 生成的原创音乐。
- `data/motion_blueprint.json`（扇轮转角与缩放、12 张巨卡的逐帧位置角度）和 `data/person_blueprint.json`（人物逐帧转角、缩放、换装时点）
  是从原片逐帧**测量**出来的运动数据。这两份数据**不在本仓库的 MIT 许可范围内**，只供学习和研究，请不要用于商业用途。
- 色卡的编号（如 `16-1453`）是从原片卡面上读到的标识，仓库只把它当作内部键和纹理随机种子；画面上的卡头统一写成 `COLOR / #RRGGBB`，
  不使用任何商标字样。
- `reference/measure/` 里的测量脚本需要你自己准备参考视频（脚本里写的是 `ref/reference_video.mp4`）。

## 第三方模型与代码

| 组件 | 用途 | 来源 | 许可 |
|---|---|---|---|
| RIFE v4.25（`weights/rife_v4.25/flownet.pkl`，`colorcard/rife_rgba.py` 的网络结构） | 转身帧插帧、运动模糊 | [hzwer/Practical-RIFE](https://github.com/hzwer/Practical-RIFE) | MIT |
| BiRefNet_HR-matting（运行时从 Hugging Face 下载，不随仓库分发） | 第 1 步抠图 | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | MIT |
| FB blur fusion 前景去污（`scripts/matte.py`） | 去掉发丝边缘的白边 | PhotoRoom 公开的 fast foreground estimation 方法 | 方法实现，见源码注释 |

## AI 生成素材

| 素材 | 生成工具 |
|---|---|
| `assets/looks/` 四套定妆图 | 即梦（Seedream 5.5）；身高基准图等中间参考由 Codex 生图 |
| `assets/turntables/` 四段转身视频 | 即梦 Seedance 2.5（480p 样片验动作后升 4K） |
| `assets/music/` 配乐 | Google Lyria 3.5 |
| `tex_cache/` 卡面与扇轮贴图 | 本仓库代码程序化生成（字体：Helvetica Neue Bold 渲染后的位图） |

画面中的模特是 AI 生成的虚拟人物，不对应任何真实个人。

定妆图和即梦转身视频保留了平台写入的 AIGC 标识（PNG 里的 TC260 XMP、MP4 里的 dreamina 标签），请不要删除。
