"""蓝图 v3：在 v2 上修开场顿挫（audit_judder/问题清单.md #7），生成 motion_blueprint_v3.json 与 person_blueprint_v3.json。

    python3 -B scripts/smooth_blueprint_v3.py            # 写出两个 v3 文件并打印改动与平滑度
    python3 -B scripts/smooth_blueprint_v3.py --dry-run  # 只打印

只改三条曲线的开场段，其余帧逐值不变（脚本末尾断言）：
  扇轮缩放 wheel.scale_per_frame，f0 到首次回到 1.0（约 f135）：开场本应近乎静止（约 2.005），追踪噪声让它逐帧 ±0.1% 来回，
      接着的大幅缩小（2.0→1.0）速度也忽快忽慢。用 Whittaker 平滑（三阶差惩罚，强度随帧变：静止段强、缩小段弱），
      终点钉在 1.0（保留原片缩到底的急停）；缩小段再整理成单调不增。
  扇轮旋转 wheel.rot_deg_per_frame，f0–约 f66 的匀速段：只去逐帧噪声（保留原有的慢速起伏），之后的甩转逐值不动。
  人物缩放 person.scale_per_frame（f0→首次 1.0，约 f56）与头部高度 head_y_per_frame（f0→首次到顶，约 f48）：
      每帧变化量的幅度整理成单调不增（保序回归），再轻度平滑去掉台阶折角，总位移不变，首末值不变。
人物转角、巨卡（v2 已处理）不动。
"""
import argparse
import json
import os

import numpy as np

BP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_M = os.path.join(BP, "motion_blueprint_v2.json")
SRC_P = os.path.join(BP, "person_blueprint.json")
DST_M = os.path.join(BP, "motion_blueprint_v3.json")
DST_P = os.path.join(BP, "person_blueprint_v3.json")

R_WHEEL_PX = 3200.0   # 扇轮上「卡片两侧」区域到转轴的大致半径（4K px），只用于把缩放/角度噪声折算成像素


def whittaker(y, lam, w=None, order=3):
    """min Σ w_k (z_k − y_k)² + Σ_j lam_j (Δ^order z)_j²；lam 长度 = len(y) − order（逐个差分的惩罚强度）。"""
    n = len(y)
    w = np.ones(n) if w is None else np.asarray(w, float)
    D = np.diff(np.eye(n), order, axis=0)
    lam = np.broadcast_to(np.asarray(lam, float), (n - order,))
    A = np.diag(w) + D.T @ (lam[:, None] * D)
    return np.linalg.solve(A, w * np.asarray(y, float))


def iso_nonincreasing(x):
    """保序回归（非增），pool-adjacent-violators。"""
    blocks = []
    for xi in map(float, x):
        blocks.append([xi, 1.0])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
            s, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += c
    out = []
    for s, c in blocks:
        out += [s / c] * int(c)
    return np.array(out)


def log_ramp(n, k_hi_end, k_lo_start, hi, lo):
    """长度 n：k ≤ k_hi_end 取 hi，k ≥ k_lo_start 取 lo，中间按对数线性过渡。"""
    k = np.arange(n, dtype=float)
    t = np.clip((k - k_hi_end) / max(1.0, k_lo_start - k_hi_end), 0.0, 1.0)
    return np.exp(np.log(hi) * (1 - t) + np.log(lo) * t)


def first_index(a, cond):
    idx = np.where(cond(a))[0]
    return int(idx[0])


def smooth_wheel_scale(s):
    s = np.asarray(s, float)
    E = first_index(s, lambda a: a <= 1.0 + 1e-9)          # 首次回到 1.0
    seg = s[:E + 1]
    # 静止段（≤f56）强平滑，f72 起是缩小段：只去逐帧噪声；最后 10 帧几乎不平滑，保留原片缩到底的急停
    lam = log_ramp(len(seg) - 3, 56, 72, 2e5, 30.0)
    lam[-10:] = np.geomspace(30.0, 0.05, 10)
    w = np.ones(len(seg))
    w[-1] = 1e8                                              # 终点钉在 1.0
    z = whittaker(seg, lam, w)
    # 缩小段（f60 起）单调不增：速度幅度不允许反向
    k0 = 60
    v = -np.diff(z[k0:])
    v = np.maximum(v, 0.0)
    if v.sum() > 0:
        v *= (z[k0] - z[-1]) / v.sum()
    z[k0 + 1:] = z[k0] - np.cumsum(v)
    z[-1] = 1.0
    out = s.copy()
    out[:E + 1] = z
    return out, E


def smooth_wheel_rot(r):
    r = np.asarray(r, float)
    K = 80                                                   # 只在这一段里解；之后逐值不动
    seg = r[:K + 1]
    lam = log_ramp(len(seg) - 3, 50, 66, 3e3, 1e-6)          # f66 起甩转开始加速：不平滑
    w = np.ones(len(seg))
    w[0] = 0.0                                               # f0 单帧跳变（比趋势偏约 0.24°）：按趋势外推
    z = whittaker(seg, lam, w)
    out = r.copy()
    out[:K + 1] = z
    # 从 f66 到 K 的残差（极小）线性收回到 0，保证 K 之后与原值无缝
    j0 = 66
    res = out[j0:K + 1] - r[j0:K + 1]
    out[j0:K + 1] = r[j0:K + 1] + res * np.linspace(1.0, 0.0, len(res))
    return out


def monotone_ease(y, end_val, lam=8.0, keep_head=6):
    """y[0] → 首次到达 end_val 的那一帧 E：每帧变化幅度整理成单调不增并轻度平滑，首末值与总位移不变。
    前 keep_head 步（甩转中的快速缩小）基本不动，只整理之后的部分。"""
    y = np.asarray(y, float)
    sgn = np.sign(end_val - y[0])
    E = first_index(sgn * (y - end_val), lambda a: a >= -1e-9)
    m = np.maximum(sgn * np.diff(y[:E + 1]), 0.0)           # 每帧推进量（≥0）
    m1 = iso_nonincreasing(m)
    w = np.ones(len(m1))
    w[:keep_head] = 1e6
    m2 = whittaker(m1, lam, w, order=2)
    m2 = iso_nonincreasing(np.maximum(m2, 0.0))
    # 总位移不变：差额只摊到 keep_head 之后
    tail = m2[keep_head:]
    tail *= (sgn * (end_val - y[0]) - m2[:keep_head].sum()) / tail.sum()
    out = y.copy()
    out[1:E + 1] = y[0] + sgn * np.cumsum(m2)
    out[E] = end_val
    return out, E


def d2_px(x, a, b, scale=1.0):
    d = np.abs(np.diff(np.asarray(x, float), 2))[a:b] * scale
    return f"{np.median(d):.3f}/{d.max():.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    bp = json.load(open(SRC_M))
    pb = json.load(open(SRC_P))

    ws0 = np.array(bp["wheel"]["scale_per_frame"], float)
    wr0 = np.array(bp["wheel"]["rot_deg_per_frame"], float)
    ws1, E_w = smooth_wheel_scale(ws0)
    wr1 = smooth_wheel_rot(wr0)

    ps0 = np.array(pb["scale_per_frame"], float)
    hy0 = np.array(pb["head_y_per_frame"], float)
    ps1, E_s = monotone_ease(ps0, 1.0)
    hy1, E_h = monotone_ease(hy0, float(hy0[60]))

    rest = float(pb["rest_body_height_px"])
    deg = np.pi / 180.0 * R_WHEEL_PX
    print(f"扇轮缩放 f0–{E_w}：最大改动 {np.abs(ws1 - ws0).max():.5f}（≈{np.abs(ws1 - ws0).max() * R_WHEEL_PX:.1f} px）")
    for lo, hi in ((5, 56), (56, 72), (72, 100), (100, E_w - 1)):
        print(f"   f{lo}–{hi} 二阶差 px 中位/最大：{d2_px(ws0, lo, hi, R_WHEEL_PX)} → {d2_px(ws1, lo, hi, R_WHEEL_PX)}")
    print(f"扇轮旋转 f0–80：最大改动 {np.abs(wr1 - wr0).max():.4f}°（≈{np.abs(wr1 - wr0).max() * deg:.2f} px）"
          f"  f5–62 二阶差 px {d2_px(wr0, 5, 62, deg)} → {d2_px(wr1, 5, 62, deg)}")
    print(f"人物缩放 f0–{E_s}：最大改动 {np.abs(ps1 - ps0).max():.4f}（身高 ≈{np.abs(ps1 - ps0).max() * rest:.1f} px）"
          f"  f3–{E_s} 身高二阶差 px {d2_px(ps0, 3, E_s, rest)} → {d2_px(ps1, 3, E_s, rest)}")
    print(f"头部高度 f0–{E_h}：最大改动 {np.abs(hy1 - hy0).max():.2f} px  f3–{E_h} 二阶差 px {d2_px(hy0, 3, E_h)} → {d2_px(hy1, 3, E_h)}")
    np.set_printoptions(linewidth=200, suppress=True)
    print("人物缩放每帧变化 ×1000（前 / 后）：")
    print(np.round(np.diff(ps0[:E_s + 1]) * 1000, 1))
    print(np.round(np.diff(ps1[:E_s + 1]) * 1000, 1))
    print("扇轮缩放每帧变化 ×1000（后，f50–", E_w, "）：")
    print(np.round(np.diff(ws1[50:E_w + 2]) * 1000, 2))

    # 其余帧逐值不变
    assert np.array_equal(ws1[E_w + 1:], ws0[E_w + 1:])
    assert np.array_equal(wr1[81:], wr0[81:])
    assert np.array_equal(ps1[E_s + 1:], ps0[E_s + 1:]) and np.array_equal(hy1[E_h + 1:], hy0[E_h + 1:])
    assert np.all(np.diff(ws1[60:E_w + 1]) <= 1e-12) and np.all(np.diff(ps1[:E_s + 1]) <= 1e-12)
    assert np.all(np.diff(hy1[:E_h + 1]) >= -1e-12)

    if a.dry_run:
        return
    def splice(orig, new, k_end, nd):
        """只替换 [0, k_end] 这一段，其余帧保留原值（不重新取整）。"""
        return [round(float(x), nd) for x in new[:k_end + 1]] + list(orig[k_end + 1:])

    bp["wheel"]["scale_per_frame"] = splice(bp["wheel"]["scale_per_frame"], ws1, E_w, 6)
    bp["wheel"]["rot_deg_per_frame"] = splice(bp["wheel"]["rot_deg_per_frame"], wr1, 80, 5)
    bp["v3_smoothing"] = {"wheel_scale_frames": [0, E_w], "wheel_rot_frames": [0, 80],
                          "note": "开场扇轮缩放/旋转去追踪噪声（问题清单 #7）；其余同 v2"}
    pb["scale_per_frame"] = splice(pb["scale_per_frame"], ps1, E_s, 6)
    pb["head_y_per_frame"] = splice(pb["head_y_per_frame"], hy1, E_h, 4)
    pb["v3_smoothing"] = {"scale_frames": [0, E_s], "head_y_frames": [0, E_h],
                          "note": "开场缩小改单调减速（问题清单 #7）；其余逐值同原蓝图"}
    json.dump(bp, open(DST_M, "w"), ensure_ascii=False)
    json.dump(pb, open(DST_P, "w"), ensure_ascii=False)
    print("→", DST_M)
    print("→", DST_P)


if __name__ == "__main__":
    main()
