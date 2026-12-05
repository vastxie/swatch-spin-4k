"""第 3 步：转身帧的横向抖动校正 + 衣服对色卡 + 皮肤提亮。读 turntables/<套>/stab，写 turntables/<套>/frames。

    python scripts/grade.py measure                 # 只量各套的横向抖动，打印要校正的帧
    python scripts/grade.py preview L1 [帧号...]     # 出调色前后对照小样（含色卡色块）
    python scripts/grade.py build [L1 L2 ...]        # 写出 frames（默认四套）

一、横向抖动
  转身素材里有些帧整体左右偏了几个像素（头、躯干、脚同向偏移），慢转经过时人物会左右晃一下。
  按角度把头 / 躯干 / 脚三段轮廓重心各拟合一条平滑曲线（周期傅里叶 4 阶，稳健重加权），三段残差同号的帧
  按三者中绝对值最小的那个整帧横移回去（亚像素 Lanczos，预乘 alpha）。只校正 FIX_LOOKS 里的套（成片只校了 L1）。

二、衣服对色卡 + 皮肤（规格在 data/grade.json）
  每件衣服按「颜色 + 身体上的高度区间」认出来，在 Lab 里把它的明度中位与色度中心移到色卡的 Lab，
  保留原有的明暗与褶皱起伏；shade 表示穿在身上的布在 CIE Lab（0–100）里比平放的色卡明度低多少点（原片 L1 高领、袜子比色卡低约 7–9 点）。
  皮肤：整体略提亮、略降饱和；腿部偏深偏红的地方往腿部平均肤色收（膝盖）；衣服区域不做皮肤处理。
"""
import json
import os
import sys

import cv2
import numpy as np

BP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TT = os.environ.get("TURNTABLES_DIR", os.path.join(BP, "turntables"))
IN_SUB = os.environ.get("GRADE_IN", "stab")      # 第 2 步 calibrate.py 的输出
OUT_SUB = os.environ.get("GRADE_OUT", "frames")  # render.py 读的目录
FIX_LOOKS = ("L1",)
BANDS = {"head": (100, 420), "torso": (700, 1300), "feet": (2300, 2800)}   # 源画布 y 区间（1408×2816）


# ------------------------------------------------------------------ 公共
def load_calib(L):
    cal = json.load(open(os.path.join(TT, L, "calib.json")))
    N = int(cal["n_frames"])
    th = np.array(cal.get("theta_raw_per_frame", cal.get("theta_cw_per_frame")), float)[:N]
    return cal, N, th


def read_rgba(L, i, sub=None):
    sub = sub or IN_SUB
    return cv2.imread(os.path.join(TT, L, sub, f"s_{i:04d}.png"), cv2.IMREAD_UNCHANGED)


# ------------------------------------------------------------------ 一、横向抖动
def band_centroids(a):
    xs = np.arange(a.shape[1], dtype=np.float64)[None, :]
    out = {}
    for k, (y0, y1) in BANDS.items():
        b = a[y0:y1]
        out[k] = float((b * xs).sum() / max(1e-6, b.sum()))
    return out


def robust_fourier(theta_deg, v, K=4, iters=5):
    t = np.radians(theta_deg)
    A = np.column_stack([np.ones_like(t)] + [f(k * t) for k in range(1, K + 1) for f in (np.cos, np.sin)])
    w = np.ones_like(v)
    for _ in range(iters):
        co, *_ = np.linalg.lstsq(A * w[:, None], v * w, rcond=None)
        r = v - A @ co
        s = 1.4826 * np.median(np.abs(r)) + 1e-6
        w = 1.0 / np.maximum(1.0, np.abs(r) / (2.0 * s))       # Huber 权
    return A @ co


def measure_shifts(L, verbose=True):
    cal, N, th = load_calib(L)
    C = {k: [] for k in BANDS}
    for i in range(N):
        a = read_rgba(L, i)[:, :, 3].astype(np.float64) / 255.0
        c = band_centroids(a)
        for k in BANDS:
            C[k].append(c[k])
    R = {k: np.array(C[k]) - robust_fourier(th, np.array(C[k])) for k in BANDS}
    # 每帧三段（头 / 躯干 / 脚）各自的横向校正量；只在三段同向偏移（整体平移或前倾）时校正，否则是形体变化，不动
    # 整体：三段同向偏移时按三者最小值整帧平移（刚性，最安全）。
    # 头部：平移后头部剩下的偏差（≥0.6 px，最多 6 px）只校正头部，往下到肩线减到 0。
    # 躯干段不单独校正：它的重心偏差多来自交叉的手臂与衣摆轮廓（实测单独校正后 f86–88 反而更顿）。
    dx = np.zeros((N, len(BANDS)))
    for i in range(N):
        rh, rt, rf = R["head"][i], R["torso"][i], R["feet"][i]
        same = (rh > 0 and rt > 0 and rf > 0) or (rh < 0 and rt < 0 and rf < 0)
        u = -np.sign(rh) * min(abs(rh), abs(rt), abs(rf)) if same else 0.0
        rh_left = rh + u
        dx[i, 0] = u - np.clip(rh_left, -6, 6) if abs(rh_left) >= 0.6 else u
        dx[i, 1] = u
        dx[i, 2] = u
    if verbose:
        big = [(i, round(float(th[i]), 1), [round(float(x), 1) for x in dx[i]]) for i in range(N) if np.abs(dx[i]).max() >= 1.5]
        print(f"{L}: 残差 std 头 {R['head'].std():.2f} 躯干 {R['torso'].std():.2f} 脚 {R['feet'].std():.2f} px；"
              f"要校正的帧 {int((np.abs(dx).max(1) > 0).sum())}/{N}，某段 ≥1.5 px 的（头/躯干/脚）：{big}")
    return dx, R


def shift_x(rgba, dx3):
    """按高度分段横移：头 / 躯干 / 脚三段中心处的位移为 dx3，中间线性插值，头以上、脚以下取端值。"""
    dx3 = np.asarray(dx3, float)
    if not np.any(dx3):
        return rgba
    f = rgba.astype(np.float32) / 255.0
    pm = np.concatenate([f[:, :, :3] * f[:, :, 3:4], f[:, :, 3:4]], 2)
    H, W = f.shape[:2]
    yc = [0.5 * (a + b) for a, b in BANDS.values()]
    # 头段中心 → 肩线（y≈520）过渡到躯干的值，躯干 → 脚按段中心线性
    ys = [yc[0], 520.0, yc[1], yc[2]]
    vs = [dx3[0], dx3[1], dx3[1], dx3[2]]
    dxy = np.interp(np.arange(H, dtype=np.float64), ys, vs).astype(np.float32)
    mx = np.arange(W, dtype=np.float32)[None, :] - dxy[:, None]          # 目标像素从源 x - dx 取
    my = np.repeat(np.arange(H, dtype=np.float32)[:, None], W, axis=1)
    pm = cv2.remap(pm, mx, my, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = np.clip(pm[:, :, 3:4], 0, 1)
    rgb = np.where(a > 1e-4, np.clip(pm[:, :, :3] / np.maximum(a, 1e-4), 0, 1), 0)
    return np.clip(np.concatenate([rgb, a], 2) * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ 二、调色
def to_lab(bgr_u8):
    return cv2.cvtColor(bgr_u8.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def lab_of_rgb(rgb):
    return to_lab(np.array([[rgb[::-1]]], np.uint8))[0, 0]


def smooth_band(y, lo, hi, soft):
    """y 在 [lo, hi] 内为 1，边缘 soft 宽度内平滑过渡到 0（y 为归一化身高坐标）。"""
    t0 = np.clip((y - (lo - soft)) / max(1e-6, soft), 0, 1)
    t1 = np.clip(((hi + soft) - y) / max(1e-6, soft), 0, 1)
    s = np.minimum(t0, t1)
    return s * s * (3 - 2 * s)


# 每套的衣服：name, 目标色卡 sRGB, 采样用的种子色（大致 Lab ab 中心，自动在区间内细化）, 身高区间 [lo, hi]（0=头顶, 1=脚底）,
# 色度容差（ab 平面，Lab 单位）, 明度容差
GRADE = json.load(open(os.path.join(BP, "data", "grade.json")))


def garment_weights(lab, yn, alpha, g, stats):
    ab = lab[..., 1:3]
    d = np.linalg.norm(ab - np.array(stats["ab"], np.float32)[None, None, :], axis=2)
    wc = np.exp(-0.5 * (d / g["ab_tol"]) ** 2)
    if "L_range" in g:
        lo, hi = g["L_range"]
        wl = smooth_band(lab[..., 0], lo, hi, 6.0)
        wc = wc * wl
    wy = np.zeros_like(yn)
    for lo, hi in g["y"]:
        wy = np.maximum(wy, smooth_band(yn, lo, hi, 0.015))
    return wc * wy[:, None] * (alpha > 0.02)


def grade_frame(rgba, L, spec, stats, cal):
    bgr = rgba[:, :, :3]
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    lab = to_lab(bgr)
    H, W = alpha.shape
    yh, hs = float(cal["y_head_norm"]), float(cal["h_norm"])
    yn = (np.arange(H, dtype=np.float32) - yh) / hs
    out = lab.copy()
    wsum = np.zeros((H, W), np.float32)
    acc = np.zeros_like(lab)
    protect = np.zeros((H, W), np.float32)
    for g in spec["garments"]:
        st = stats[g["name"]]
        w = garment_weights(lab, yn, alpha, g, st)
        # 衣服区域（像素密度晕开）：区域里颜色像皮肤的像素（如 L4 褶裙人字纹里的浅色纱线）不做皮肤处理
        protect = np.maximum(protect, np.clip(cv2.GaussianBlur(w.astype(np.float32), (0, 0), 4.0) * 2.5, 0.0, 1.0))
        t = lab_of_rgb(g["card_rgb"]).copy()
        t[0] -= g.get("shade", 0.0)   # 布穿在身上在 CIE Lab 里明度值比平放的卡低数点（防止 L1 袜子推到和卡一样亮、糊进背景）
        tgt = lab.copy()
        # 明度：中位移到色卡明度，保留起伏（亮部不顶到白：按剩余空间压缩）
        kL = min(1.0, (100.0 - t[0]) / max(1.0, 100.0 - st["L"])) if t[0] > st["L"] else 1.0
        tgt[..., 0] = t[0] + (lab[..., 0] - st["L"]) * kL * g.get("L_keep", 1.0)
        # 色度：中心移到色卡，原有色度起伏按比例保留
        tgt[..., 1:3] = t[1:3][None, None, :] + (lab[..., 1:3] - np.array(st["ab"])[None, None, :]) * g.get("ab_keep", 0.5)
        acc += w[..., None] * tgt
        wsum += w
    # 多件衣服的权重归一后得到目标色（acc / wsum），再按总权重（≤1）和原色混合
    wtot = np.minimum(wsum, 1.0)
    out = lab * (1.0 - wtot[..., None]) + (acc / np.maximum(wsum, 1e-6)[..., None]) * wtot[..., None]

    # 皮肤：色相在肤色范围、色度中等、不属于衣服
    sk = spec.get("skin")
    if sk:
        a_, b_ = lab[..., 1], lab[..., 2]
        hue = np.degrees(np.arctan2(b_, a_))
        chroma = np.hypot(a_, b_)
        ws = smooth_band(hue, sk["hue"][0], sk["hue"][1], 8.0) * smooth_band(chroma, sk["chroma"][0], sk["chroma"][1], 4.0) \
            * smooth_band(lab[..., 0], sk["L"][0], sk["L"][1], 6.0) * (alpha > 0.02) * (1.0 - np.minimum(wsum, 1.0)) \
            * (1.0 - protect)
        o = out.copy()
        o[..., 0] = out[..., 0] + sk["dL"]
        o[..., 1:3] = out[..., 1:3] * sk["chroma_scale"]
        # 腿部（膝盖）：偏深、偏红的往腿部平均肤色收
        wl = smooth_band(yn, sk["legs_y"][0], sk["legs_y"][1], 0.03)[:, None] * ws
        if wl.sum() > 50:
            mL = float((out[..., 0] * wl).sum() / wl.sum())
            ma = float((out[..., 1] * wl).sum() / wl.sum())
            darker = np.clip(mL - out[..., 0], 0, None)
            redder = np.clip(out[..., 1] - ma, 0, None)
            o[..., 0] += wl / np.maximum(ws, 1e-6) * sk["legs_even"] * darker
            o[..., 1] -= wl / np.maximum(ws, 1e-6) * sk["legs_even"] * redder * sk["chroma_scale"]
        out = out * (1.0 - ws[..., None]) + o * ws[..., None]

    bgr2 = cv2.cvtColor(np.clip(out, [0, -127, -127], [100, 127, 127]).astype(np.float32), cv2.COLOR_Lab2BGR)
    res = rgba.copy()
    res[:, :, :3] = np.clip(bgr2 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return res


def garment_stats(L, spec, cal, frames=None):
    """在若干角度的帧里，按种子色和身高区间采样，算每件衣服的明度中位与色度中心。"""
    N = int(cal["n_frames"])
    if frames is None:
        frames = (0, 15, 30, 45, 60, 75, 90, 105) if N > 105 else tuple(
            sorted(set(int(round(x)) for x in np.linspace(0, max(0, N - 1), min(8, max(1, N)))))
        )
    yh, hs = float(cal["y_head_norm"]), float(cal["h_norm"])
    stats = {}
    for g in spec["garments"]:
        Ls, ABs = [], []
        for i in frames:
            rgba = read_rgba(L, i)
            if rgba is None:
                continue
            alpha = rgba[:, :, 3].astype(np.float32) / 255.0
            lab = to_lab(rgba[:, :, :3])
            yn = (np.arange(lab.shape[0], dtype=np.float32) - yh) / hs
            seed = {"ab": g["seed_ab"], "L": 50.0}
            w = garment_weights(lab, yn, alpha, dict(g, ab_tol=g["ab_tol"] * 0.8), seed) > 0.5
            if w.sum() > 200:
                Ls.append(lab[..., 0][w])
                ABs.append(lab[..., 1:3][w])
        if not Ls:
            raise SystemExit(f"{L} {g['name']}：采样不到像素，检查 seed_ab / y")
        Lv = np.concatenate(Ls)
        AB = np.concatenate(ABs)
        stats[g["name"]] = {"L": float(np.median(Lv)), "ab": [float(np.median(AB[:, 0])), float(np.median(AB[:, 1]))],
                            "n": int(len(Lv))}
    return stats


# ------------------------------------------------------------------ 入口
def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "measure"
    if cmd == "measure":
        for L in ("L1", "L2", "L3", "L4"):
            measure_shifts(L)
        return
    if cmd == "preview":
        L = sys.argv[2]
        frames = [int(x) for x in sys.argv[3:]] or [0, 30, 60, 90]
        cal, N, th = load_calib(L)
        spec = GRADE[L]
        stats = garment_stats(L, spec, cal)
        print(L, json.dumps(stats, ensure_ascii=False))
        tiles = []
        for i in frames:
            rgba = read_rgba(L, i)
            g = grade_frame(rgba, L, spec, stats, cal)
            for im in (rgba, g):
                a = im[:, :, 3:4] / 255.0
                bg = np.array([float(x) for x in os.environ.get("PREVIEW_BG", "255,255,255").split(",")][::-1])   # R,G,B
                tiles.append(cv2.resize((im[:, :, :3] * a + bg * (1 - a)).astype(np.uint8), (352, 704), interpolation=cv2.INTER_AREA))
        sw = np.full((704, 120, 3), 255, np.uint8)
        for k, gm in enumerate(spec["garments"][:6]):
            y0 = 20 + k * 110
            sw[y0:y0 + 90, 15:105] = gm["card_rgb"][::-1]
        out = os.environ.get("PREVIEW_OUT", f"grade_preview_{L}.jpg")
        cv2.imwrite(out, np.hstack(tiles + [sw]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("→", out)
        return
    if cmd == "build":
        looks = [a for a in sys.argv[2:] if not a.startswith("--")] or ["L1", "L2", "L3", "L4"]
        report = {}
        for L in looks:
            cal, N, th = load_calib(L)
            dx = measure_shifts(L)[0] if L in FIX_LOOKS else np.zeros((N, len(BANDS)))
            spec = None if "--no-grade" in sys.argv else GRADE.get(L)
            stats = garment_stats(L, spec, cal) if spec else None
            od = os.path.join(TT, L, OUT_SUB)
            os.makedirs(od, exist_ok=True)
            for i in range(N):
                rgba = shift_x(read_rgba(L, i), dx[i])
                if spec:
                    rgba = grade_frame(rgba, L, spec, stats, cal)
                cv2.imwrite(os.path.join(od, f"s_{i:04d}.png"), rgba)
            report[L] = {"shift_px_head_torso_feet": [[round(float(x), 3) for x in r] for r in dx], "garment_stats": stats}
            print(f"{L}: 写出 {N} 帧 → {od}")
        json.dump(report, open(os.path.join(TT, f"grade_{OUT_SUB}_report.json"), "w"), ensure_ascii=False)
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
