# reference · 原样保留的脚本

这里的脚本是做这条片子时真实用过的，**原样保留、只供阅读**：本仓库没有重新验证它们能直接运行，
里面的路径也只是把本机路径换成了相对路径。

## measure/ · 从参考片测出运动蓝图

`data/motion_blueprint.json` 和 `data/person_blueprint.json` 就是这些脚本一步步测出来、再平滑过的结果。
它们需要你自己准备参考视频（`ref/reference_video.mp4`），换成你自己的参考片，就能看懂每一步在测什么。

| 脚本 | 测什么 |
|---|---|
| `analyze_orig_forensic.py` | 逐帧运动与画面几何的初步取证（先摸清有哪些元素、怎么动） |
| `extract_wheel_670.py`、`solve_wheel_exact.py` | 底部 36 色扇轮：固定轴心、每张卡的偏心斜切几何、670 帧的转角与缩放 |
| `track_12cards_mps.py` | 12 张巨幅色卡：先用人像分割把人遮掉，再逐帧反求位置、角度、前后层级 |
| `extract_person_blueprint.py` | 人物逐帧转角、缩放、头顶位置，换装时点 |
| `extract_wipe_timing.py` | 黑白变彩色的擦除时点（用来验证「色卡即遮罩」） |
| `export_clean_blueprint.py` | 整理导出 `motion_blueprint.json` |
| `smooth_blueprint_v2.py`、`smooth_blueprint_v3.py` | 修追踪噪声：卡片进场只在强拍那一帧出现、停留段去噪、出场持续加速；开场缩放改成单调减速 |

## whitemodel/ · 0 积分白模验证

在消耗积分生成真人转身之前，先用 Blender 穿衣白模按人物蓝图转完 670 帧，把整套合成和「色卡即遮罩」验到零穿帮。

| 脚本 | 做什么 |
|---|---|
| `build_sculptural_mannequin.py` | 搭一个白模人台（需要一个女性人体 rig，脚本里写的是 `rigs/mannequin_female.blend`，不随仓库提供） |
| `render_mannequin_670_blender.py` | 按 `person_blueprint.json` 渲 670 帧白模转身（带 3D 运动模糊） |
| `render_mannequin_zones_670.py` | 渲分区遮罩（上衣、下装、配饰），用来给白模按色卡上色 |
