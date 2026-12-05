"""巨卡轨迹 v2：在原追踪数据上去掉三类顿挫，生成 motion_blueprint_v2.json（原蓝图不改）。

卡顿排查（audit_judder/问题清单.md）里和卡片有关的三条：
  #1 进场：f_visible 之前 8 帧是常速外推，卡片提前露头、匀速爬、到强拍再急刹。
        原片是卡片在强拍那一帧（f_visible 起点）带着重模糊直接出现。v2 写入 f_render=[f_visible起, f_active止]，
        渲染器在此之前不画这张卡；之前的位姿按头两步的减速比反推（越往前越快），只供首帧算运动模糊拖影。
        进场头几帧的速度整理成单调减速（保序回归，首帧位姿不动）。
  #4 停留：慢速上浮里有追踪噪声（加速度标准差约 0.5 px/帧²）。用变带宽局部三次回归平滑，
        进场前几帧带宽≈0（保留原片的急刹），停留段带宽 ±10 帧。
  #5 出场：卡片大半出画后追踪不可靠，之后又是常速外推。可靠段之后按指数加速继续外推。
转盘和人物数据不动。
"""
import json
import math
import os
import sys

import numpy as np

BP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BP, "motion_blueprint.json")
DST = os.path.join(BP, "motion_blueprint_v2.json")

H_HOLD = 10.0          # 停留段局部回归半带宽（帧）
ENTRY_RAW = 3          # 进场头几帧（含首帧）不平滑
ENTRY_RAMP = 12        # 之后多少帧内把带宽从 0 拉到 H_HOLD
ENTRY_MONO = 16        # 进场单调减速整理覆盖的帧数
CY_RELIABLE = 200.0    # 出场：卡片中心 y 低于此值后视为追踪不可靠（4K 坐标，卡半高约 576）
EXIT_FIT = 8           # 出场外推前用于拟合加速的可靠帧数


def iso_nonincreasing(x, w=None):
    """保序回归（非增），pool-adjacent-violators。"""
    x = list(map(float, x))
    w = [1.0] * len(x) if w is None else list(map(float, w))
    blocks = []  # [sum_wx, sum_w, n]
    for xi, wi in zip(x, w):
        blocks.append([xi * wi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
            a = blocks.pop()
            blocks[-1][0] += a[0]
            blocks[-1][1] += a[1]
            blocks[-1][2] += a[2]
    out = []
    for s, ww, n in blocks:
        out += [s / ww] * n
    return np.array(out)


def monotone_entry(p, k0, n):
    """把 p[k0 : k0+n] 的速度整理成「幅度单调不增、方向不变」，首帧 p[k0] 不动。"""
    seg = p[k0:k0 + n + 1].copy()
    v = np.diff(seg)
    sgn = np.sign(np.sum(v)) or 1.0
    mag = np.abs(v) * (np.sign(v) == sgn)          # 反向的步子当作 0
    mag2 = iso_nonincreasing(mag)
    # 总位移不变：按比例补回
    if mag2.sum() > 1e-9:
        mag2 *= mag.sum() / mag2.sum() if mag.sum() > 0 else 1.0
    out = p.copy()
    out[k0 + 1:k0 + n + 1] = seg[0] + sgn * np.cumsum(mag2)
    # 把整理后段末与原轨迹之间的差在之后 6 帧内渐变消掉，避免台阶
    d = out[k0 + n] - p[k0 + n]
    for j in range(1, 7):
        if k0 + n + j < len(p):
            t = j / 7.0
            out[k0 + n + j] = p[k0 + n + j] + d * (1 - t * t * (3 - 2 * t))
    return out


def local_cubic(t, y, h, valid):
    """变带宽局部三次回归（tricube 权重）。h[k] < 0.5 时原样保留。只用 valid 帧。"""
    out = y.copy()
    tv, yv = t[valid], y[valid]
    for k in np.where(valid)[0]:
        hk = h[k]
        if hk < 0.5:
            continue
        d = tv - t[k]
        m = np.abs(d) <= hk
        if m.sum() < 6:
            continue
        ww = (1 - (np.abs(d[m]) / (hk + 1.0)) ** 3) ** 3
        deg = 3 if m.sum() >= 8 else 2
        c = np.polyfit(d[m], yv[m], deg, w=np.sqrt(ww))
        out[k] = c[-1]
    return out


def process_card(c, n_frames):
    f0a, f1a = c["f_active"]
    fv0, fv1 = c["f_visible"]
    P = np.array(c["pose_dx_cy_ang"], np.float64)
    fr = P[:, 0].astype(int)
    assert fr[0] == f0a and fr[-1] == f1a and np.all(np.diff(fr) == 1)
    k_vis0, k_vis1 = fv0 - f0a, fv1 - f0a
    dx, cy, ang = P[:, 1].copy(), P[:, 2].copy(), P[:, 3].copy()
    t = np.arange(len(fr), dtype=np.float64)
    info = {}

    # ---- #1 进场：头 ENTRY_MONO 帧单调减速（cy、ang）
    cy = monotone_entry(cy, k_vis0, ENTRY_MONO)
    ang = monotone_entry(ang, k_vis0, ENTRY_MONO)

    # ---- 可靠段：追踪起止之内，且出场时卡心未高出 CY_RELIABLE
    valid = np.zeros(len(fr), bool)
    valid[k_vis0:k_vis1 + 1] = True
    exits = f1a < n_frames - 1          # L4 停到片尾，没有出场
    k_rel_end = k_vis1
    if exits:
        hold_k = k_vis0 + int(0.5 * (k_vis1 - k_vis0))
        below = np.where(cy[hold_k:k_vis1 + 1] < CY_RELIABLE)[0]
        if len(below):
            k_rel_end = hold_k + int(below[0]) - 1
        valid[k_rel_end + 1:] = False
    info["reliable_end_f"] = int(f0a + k_rel_end)

    # ---- #4 停留平滑：带宽 h(k)
    h = np.zeros(len(fr))
    for k in range(len(fr)):
        j = k - k_vis0
        if j < ENTRY_RAW:
            h[k] = 0.0
        else:
            u = min(1.0, (j - ENTRY_RAW) / float(ENTRY_RAMP))
            h[k] = H_HOLD * u * u * (3 - 2 * u)
    dx_s = local_cubic(t, dx, h, valid)
    cy_s = local_cubic(t, cy, h, valid)
    ang_s = local_cubic(t, ang, h, valid)

    # ---- #5 出场外推（可靠段之后）：cy、ang 速度按指数增长，dx 速度保持
    if exits:
        ke = k_rel_end
        for arr, kind in ((cy_s, "cy"), (ang_s, "ang"), (dx_s, "dx")):
            v = np.diff(arr[ke - EXIT_FIT:ke + 1])
            if kind == "dx":
                g, v_end = 1.0, float(np.mean(v[-4:]))
            else:
                sg = np.sign(v.sum()) or -1.0
                mag = np.abs(v)
                if np.all(mag > 0.5) and np.all(np.sign(v) == sg):
                    beta = np.polyfit(np.arange(len(mag)), np.log(mag), 1)[0]
                    g = float(np.clip(math.exp(beta), 1.0, 1.10))
                    # 用拟合值做末速度，避免最后一步的噪声
                    a = np.polyfit(np.arange(len(mag)), np.log(mag), 1)
                    v_end = sg * float(math.exp(np.polyval(a, len(mag) - 1)))
                else:
                    g, v_end = 1.0, float(v[-1])
            info[f"exit_growth_{kind}"] = round(g, 4)
            vv = v_end
            for k in range(ke + 1, len(fr)):
                vv *= g
                arr[k] = arr[k - 1] + vv

    # ---- #1 进场前的帧：按头两步减速比反推（越往前越快）
    k0 = k_vis0
    for arr, kind in ((cy_s, "cy"), (ang_s, "ang")):
        v1 = arr[k0 + 1] - arr[k0]
        v2 = arr[k0 + 2] - arr[k0 + 1]
        r = abs(v1) / abs(v2) if abs(v2) > 1e-6 else 1.3
        r = float(np.clip(r, 1.2, 1.35))
        info[f"preroll_ratio_{kind}"] = round(r, 3)
        vv = v1
        for k in range(k0 - 1, -1, -1):
            vv *= r
            arr[k] = arr[k + 1] - vv
    dx_s[:k0] = dx_s[k0]

    new = [[int(fr[k]), round(float(dx_s[k]), 3), round(float(cy_s[k]), 3), round(float(ang_s[k]), 3)] for k in range(len(fr))]
    # 变化量统计（可靠段内）
    m = valid
    info["max_shift_cy_px"] = round(float(np.max(np.abs(cy_s[m] - P[m, 2]))), 2)
    info["max_shift_ang_deg"] = round(float(np.max(np.abs(ang_s[m] - P[m, 3]))), 2)
    info["max_shift_dx_px"] = round(float(np.max(np.abs(dx_s[m] - P[m, 1]))), 2)
    return new, info, (P, np.stack([fr, dx_s, cy_s, ang_s], 1), k_vis0, k_rel_end)


def hold_accel_std(arr, k0, k1):
    a = np.diff(arr[k0:k1], 2)
    return float(np.std(a))


def main():
    bp = json.load(open(SRC))
    n = int(bp["source"]["n_frames"])
    report = {}
    for lk in bp["giant_cards"]["looks"]:
        for c in lk["cards"]:
            new, info, (P, Q, k0, ke) = process_card(c, n)
            # 停留段（进场 +20 帧 到 可靠段末 -24 帧）加速度噪声
            a0, a1 = k0 + 20, max(k0 + 30, ke - 24)
            info["hold_accel_std_cy_before"] = round(hold_accel_std(P[:, 2], a0, a1), 3)
            info["hold_accel_std_cy_after"] = round(hold_accel_std(Q[:, 2], a0, a1), 3)
            info["hold_accel_std_ang_before"] = round(hold_accel_std(P[:, 3], a0, a1), 4)
            info["hold_accel_std_ang_after"] = round(hold_accel_std(Q[:, 3], a0, a1), 4)
            c["pose_dx_cy_ang"] = new
            # 原片里卡片在 f_visible 起点那一帧才出现（带重模糊）；之前的帧只用来算这一帧的拖影，不画
            c["f_render"] = [int(c["f_visible"][0]), int(c["f_active"][1])]
            report[c["id"]] = info
            if "-v" in sys.argv:
                vy0, vy1 = np.diff(P[:, 2]), np.diff(Q[:, 2])
                va0, va1 = np.diff(P[:, 3]), np.diff(Q[:, 3])
                print(f"\n{c['id']}  {info}")
                print("  vy entry 旧", np.round(vy0[:k0 + 10]).astype(int).tolist())
                print("  vy entry 新", np.round(vy1[:k0 + 10]).astype(int).tolist())
                print("  va entry 旧", np.round(va0[:k0 + 10], 1).tolist())
                print("  va entry 新", np.round(va1[:k0 + 10], 1).tolist())
                print("  vy exit  旧", np.round(vy0[-20:]).astype(int).tolist())
                print("  vy exit  新", np.round(vy1[-20:]).astype(int).tolist())
    bp["giant_cards"]["v2_smoothing"] = {
        "from": "motion_blueprint.json",
        "script": "scripts/smooth_blueprint_v2.py",
        "params": {"H_HOLD": H_HOLD, "ENTRY_RAW": ENTRY_RAW, "ENTRY_RAMP": ENTRY_RAMP, "ENTRY_MONO": ENTRY_MONO,
                   "CY_RELIABLE": CY_RELIABLE, "EXIT_FIT": EXIT_FIT},
        "per_card": report,
    }
    json.dump(bp, open(DST, "w"), ensure_ascii=False, indent=1)
    print("→", DST)
    for k, v in report.items():
        print(f"{k:7s} 可靠段止 f{v['reliable_end_f']}  停留加速度噪声 cy {v['hold_accel_std_cy_before']}→{v['hold_accel_std_cy_after']}  "
              f"ang {v['hold_accel_std_ang_before']}→{v['hold_accel_std_ang_after']}  最大改动 cy {v['max_shift_cy_px']}px ang {v['max_shift_ang_deg']}° dx {v['max_shift_dx_px']}px")


if __name__ == "__main__":
    main()
