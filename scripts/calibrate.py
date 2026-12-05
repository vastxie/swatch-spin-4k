"""第 2 步：钉齐身高 + 标定每帧的真实朝向角。读第 1 步的 rgba_frames，写 stab（稳定后的帧）和 calib.json。

    python scripts/calibrate.py --look-name L1 \
        --rgba-dir turntables/L1/rgba_frames --stab-dir turntables/L1/stab \
        --calib-json turntables/L1/calib.json --qa-strip turntables/L1/qa_calib.jpg \
        --canvas-w 1408 --canvas-h 2816 --source-video assets/turntables/L1_seedance25_4k_5s.mp4

成片用的参数：L1、L2、L4 用上面这组；L3 额外加 --trim-head 3 --cx-band upper --const-scale
（开头 3 帧有关键帧跳变；系在腰上的衬衫和雨靴让下半身左右不对称，转轴改用上半身定）。

做了什么：
  - 自动判断原始旋转方向（正面附近的水平光流）；
  - 每帧量头顶、脚底、身体中轴，把人物钉到统一画布上（头顶 y=140.8、脚底 y=2675.2、中轴 x=704），
    四套共用同一画布，换装时头和脚位置完全对齐；遇到即梦素材里突然的一帧缩放跳变，分段平滑、不跨跳变；
  - 标定每帧的真实朝向角 theta：用正面、侧面、背面轮廓的极值定 0/90/180/270°，中间按光流速度积分。
    模型转得并不匀速（正面附近会「停住」），渲染时按角度查表取帧，节奏全由蓝图决定。
"""
import os
import json
import argparse
import cv2
import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import binary_fill_holes


def circ_smooth(arr: np.ndarray, win: int = 15, poly: int = 2) -> np.ndarray:
    core = arr[:-1]
    if len(core) < win:
        win = max(5, (len(core) // 2) * 2 - 1)
    pad = win
    ext = np.concatenate([core[-pad:], core, core[:pad]])
    sm = savgol_filter(ext, win, poly)[pad:-pad]
    return np.append(sm, sm[0])


def step_preserving_smooth(arr: np.ndarray, win: int = 5, jump_thresh: float = 6.0) -> np.ndarray:
    """Fix #1A: Smooth per-frame y_head / y_feet ONLY within continuous segments, NEVER blurring across
    Seedance 2.5's sudden 1-frame camera-zoom/end-anchor steps (e.g. L3 f116->f117 +18px/-24px!).
    Eliminates stabilization overshoot/rebound ringing and locks head/feet to +-1px on every frame!
    """
    n = len(arr)
    out = arr.copy().astype(np.float64)
    # Find cut indices where |arr[k] - arr[k-1]| exceeds jump_thresh
    cuts = [0]
    for k in range(1, n):
        if abs(arr[k] - arr[k - 1]) > jump_thresh:
            cuts.append(k)
    cuts.append(n)
    for i in range(len(cuts) - 1):
        a, b = cuts[i], cuts[i + 1]
        seg = arr[a:b].astype(np.float64)
        L = len(seg)
        if L >= 5:
            w = min(win, L if L % 2 == 1 else L - 1)
            if w >= 3:
                out[a:b] = savgol_filter(seg, w, 1)
        # Segments shorter than 5 frames (like the 4-frame end-anchor f117..f120) keep exact raw measurements!
    return out


def find_sub_ext(arr: np.ndarray, lo: int, hi: int, kind: str = "min") -> float:
    lo = max(1, lo)
    hi = min(len(arr) - 2, hi)
    seg = arr[lo:hi + 1]
    idx = int(np.argmin(seg) if kind == "min" else np.argmax(seg))
    f_best = float(lo + idx)
    if 0 < idx < len(seg) - 1:
        y0, y1, y2 = seg[idx - 1], seg[idx], seg[idx + 1]
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-5:
            f_best += float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return f_best


def repair_head_alpha_holes(im_bgra: np.ndarray, raw_bgr: np.ndarray | None, yh: float, h: float) -> tuple[np.ndarray, int]:
    """Fix #2: Fill small enclosed interior BiRefNet alpha holes inside the head/face region
    (rel_y < 0.24) without touching outer hair wisps or arm/leg background gaps.
    Area cap scales proportionally with frame resolution so 480p and native 4K behave identically!
    """
    a = im_bgra[:, :, 3]
    fg = a > 128
    filled = binary_fill_holes(fg)
    holes = filled & (~fg)
    if not holes.any():
        return im_bgra, 0

    area_cap = max(800, int(round(800.0 * ((im_bgra.shape[0] / 854.0) ** 2))))
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(holes.astype(np.uint8))
    fix_mask = np.zeros_like(holes, dtype=bool)
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        cy = float(centroids[cid, 1])
        rel_y = (cy - yh) / max(h, 1.0)
        if rel_y < 0.24 and 1 <= area < area_cap:
            fix_mask |= (labels == cid)

    n_px = int(fix_mask.sum())
    if n_px == 0:
        return im_bgra, 0

    out = im_bgra.copy()
    k_dil = max(3, int(round(3 * (im_bgra.shape[0] / 854.0))) | 1)
    dil = cv2.dilate(fix_mask.astype(np.uint8), np.ones((k_dil, k_dil), np.uint8), iterations=1) > 0
    out[:, :, 3][fix_mask] = 255
    out[:, :, 3][dil & (~fix_mask)] = np.maximum(out[:, :, 3][dil & (~fix_mask)], 220)
    if raw_bgr is not None:
        if raw_bgr.shape[:2] != out.shape[:2]:
            raw_bgr = cv2.resize(raw_bgr, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)
        out[:, :, :3][fix_mask] = raw_bgr[fix_mask]
    return out, n_px


def clean_foot_shadow_halo(im_bgra: np.ndarray, y_feet_norm: float = 1216.0) -> np.ndarray:
    """Fix #5A: Gently remove semi-transparent dark ground-shadow wisps below shoe soles
    while keeping solid shoe soles 100% crisp and opaque (scales cleanly from 1280 -> 2816 4K!).
    """
    out = im_bgra.copy()
    H = out.shape[0]
    s_can = H / 1280.0
    y0 = int(round(y_feet_norm - 11.0 * s_can))
    if y0 >= H:
        return out
    sub_bgr = out[y0:, :, :3]
    sub_a = out[y0:, :, 3].astype(np.float32)
    luma = 0.299 * sub_bgr[:, :, 2] + 0.587 * sub_bgr[:, :, 1] + 0.114 * sub_bgr[:, :, 0]
    ys = np.arange(y0, H, dtype=np.float32)[:, None]

    dark_w = np.clip((180.0 - luma) / 60.0, 0.0, 1.0)
    semi_w = np.clip((218.0 - sub_a) / 70.0, 0.0, 1.0)
    y_ramp = np.clip((ys - float(y0)) / max(1.0, 8.0 * s_can), 0.0, 1.0)
    atten = 1.0 - 0.85 * dark_w * semi_w * y_ramp
    sub_a = sub_a * atten

    below_fade = np.clip((y_feet_norm + 8.0 * s_can - ys) / max(1.0, 6.0 * s_can), 0.0, 1.0)
    sub_a = sub_a * below_fade

    out[y0:, :, 3] = np.clip(sub_a + 0.5, 0, 255).astype(np.uint8)
    out[y0:, :, :3][out[y0:, :, 3] <= 2] = 0
    return out


def beauty_retouch_person(
    bgr_u8: np.ndarray,
    alpha_u8: np.ndarray,
    look_name: str = "L1",
    y_head_norm: float = 64.0,
    h_norm: float = 1152.0,
) -> np.ndarray:
    """Fix #4A: Commercial fashion selective skin brightening + edge-preserving silky smoothing.
    Spatial & hue guardrails guarantee ZERO washout on L1's pastel pink skirt/polo, pink Mary Janes,
    L4's dusty pink heels, and all footwear across all 4 looks, while keeping subtle 3D sculpting on face!
    """
    if not (alpha_u8 > 20).any():
        return bgr_u8

    H = bgr_u8.shape[0]
    ycrcb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2HSV)
    Cr, Cb = ycrcb[:, :, 1].astype(np.float32), ycrcb[:, :, 2].astype(np.float32)
    Hue, S, V = hsv[:, :, 0].astype(np.float32), hsv[:, :, 1].astype(np.float32), hsv[:, :, 2].astype(np.float32)

    def soft_band(val, lo, hi, feather):
        up = np.clip((val - (lo - feather)) / max(feather, 1e-3), 0.0, 1.0)
        dn = np.clip(((hi + feather) - val) / max(feather, 1e-3), 0.0, 1.0)
        return up * dn

    m_cr = soft_band(Cr, 132.0, 162.0, 6.0)
    m_cb = soft_band(Cb,  98.0, 124.0, 5.0)  # Tighter upper Cb excludes cool pastel pink garments!
    m_s  = soft_band(S,    8.0,  90.0, 14.0)
    m_v  = np.clip((V - 115.0) / 30.0, 0.0, 1.0)
    # Exclude magenta/cool-pink fabric hues (H in [135..174], whereas warm Asian skin is H in [0..24] or [176..179])
    m_not_pink = 1.0 - soft_band(Hue, 142.0, 173.0, 4.0)

    # Anatomical spatial mask on canonical canvas (Y_HEAD=64, H=1152, Y_FEET=1216)
    ys = np.arange(H, dtype=np.float32)
    # 1. Zero retouch in footwear zone across ALL 4 looks (fades out cleanly above shoes: y=1055..1090)
    y_shoe_hi = y_head_norm + 0.860 * h_norm  # 1054.7
    y_shoe_lo = y_head_norm + 0.892 * h_norm  # 1091.6
    m_spatial = np.clip((y_shoe_lo - ys) / max(1.0, y_shoe_lo - y_shoe_hi), 0.0, 1.0)

    # 2. For L1 specifically: mask out the orange cardigan + pastel pink polo/skirt band (y in 275..765)
    #    so L1's pink polo & pleated pink skirt keep 100% rich original saturation!
    if look_name.upper() == "L1":
        y_top_hi = y_head_norm + 0.185 * h_norm  # 277.1 (below jaw/neck)
        y_top_lo = y_head_norm + 0.215 * h_norm  # 311.7
        y_sk_hi  = y_head_norm + 0.605 * h_norm  # 761.0 (hem of pink mini skirt)
        y_sk_lo  = y_head_norm + 0.635 * h_norm  # 795.5 (bare thighs begin)
        above_cl = np.clip((y_top_lo - ys) / max(1.0, y_top_lo - y_top_hi), 0.0, 1.0)
        below_cl = np.clip((ys - y_sk_hi) / max(1.0, y_sk_lo - y_sk_hi), 0.0, 1.0)
        m_spatial = m_spatial * np.maximum(above_cl, below_cl)

    s_can = H / 1280.0
    skin_m = (m_cr * m_cb * m_s * m_v * m_not_pink) * (alpha_u8.astype(np.float32) / 255.0) * m_spatial[:, None]
    skin_m = cv2.GaussianBlur(skin_m, (0, 0), sigmaX=2.2 * s_can)

    d_bil = 9 if s_can < 1.5 else 13
    smooth_bgr = cv2.bilateralFilter(bgr_u8, d=d_bil, sigmaColor=28, sigmaSpace=22.0 * s_can)
    gray = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    detail_keep = np.clip((grad - 18.0) / 36.0, 0.0, 1.0)
    smooth_w = skin_m * (1.0 - 0.85 * detail_keep) * 0.68
    blended = bgr_u8.astype(np.float32) * (1.0 - smooth_w[..., None]) + smooth_bgr.astype(np.float32) * smooth_w[..., None]
    blended_u8 = np.clip(blended + 0.5, 0, 255).astype(np.uint8)

    # Slightly gentler L lift on the face (0.17) vs legs/body (0.21) to preserve delicate 3D nose/cheek sculpting!
    y_face_end = y_head_norm + 0.175 * h_norm
    is_face = np.clip((y_face_end + 20.0 * s_can - ys) / max(1.0, 40.0 * s_can), 0.0, 1.0)[:, None]
    l_strength = 0.17 * is_face + 0.21 * (1.0 - is_face)

    lab = cv2.cvtColor(blended_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    L_new = L + (248.0 - L) * l_strength * skin_m
    B_new = B - 3.0 * skin_m
    A_new = A - 0.7 * skin_m
    lab_out = np.stack([np.clip(L_new, 0, 255), np.clip(A_new, 0, 255), np.clip(B_new, 0, 255)], axis=2).astype(np.uint8)
    out_bgr = cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR)
    out_bgr[alpha_u8 <= 2] = 0
    return out_bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgba-dir", required=True)
    ap.add_argument("--stab-dir", required=True)
    ap.add_argument("--calib-json", required=True)
    ap.add_argument("--qa-strip", required=True)
    ap.add_argument("--look-name", default="L1")
    ap.add_argument("--source-video", default="")
    ap.add_argument("--spin-dir", choices=["auto", "cw", "ccw"], default="auto")
    ap.add_argument("--canvas-w", type=int, default=640, help="Canonical RGBA canvas width (640 for 480p, 1408 for native 4K)")
    ap.add_argument("--canvas-h", type=int, default=1280, help="Canonical RGBA canvas height (1280 for 480p, 2816 for native 4K)")
    ap.add_argument("--cx-band", choices=["core", "upper"], default="core",
                    help="Horizontal spin-axis anchor: 'core' (0.12..0.88h) or 'upper' (0.02..0.44h spine lock for asymmetric skirts/boots)")
    ap.add_argument("--trim-head", type=int, default=0,
                    help="Skip first K forced start-anchor frames (e.g. 2 for L3 where raw 0..1 have a -1.4%% keyframe height pop)")
    ap.add_argument("--const-scale", action="store_true",
                    help="Use a single constant scale across the entire fixed-camera 360° loop (100%% eliminates body size breathing/pumping)")
    args = ap.parse_args()

    os.makedirs(args.stab_dir, exist_ok=True)
    if os.path.dirname(args.calib_json):
        os.makedirs(os.path.dirname(args.calib_json), exist_ok=True)
    if os.path.dirname(args.qa_strip):
        os.makedirs(os.path.dirname(args.qa_strip), exist_ok=True)

    all_files = sorted([f for f in os.listdir(args.rgba_dir) if f.endswith(".png")])
    trim_h = max(0, int(args.trim_head))
    files = all_files[trim_h:]
    N = len(files)
    print(f"[{args.look_name}] Found {len(all_files)} matted RGBA frames (trim_head={trim_h} -> N={N}) -> canonical {args.canvas_w}x{args.canvas_h}")
    assert N >= 60, f"Too few frames: {N}"

    # Streaming 2-pass low-RAM pipeline (<400 MB peak RAM even for 121x native 4K frames!)
    has_src_video = bool(args.source_video and os.path.isfile(args.source_video))
    cap_src = cv2.VideoCapture(args.source_video) if has_src_video else None
    if cap_src is not None and int(cap_src.get(cv2.CAP_PROP_FRAME_COUNT)) != len(all_files):
        cap_src.release()
        cap_src = None
    if cap_src is not None:
        for _ in range(trim_h):
            cap_src.read()
        print(f"[{args.look_name}] Streaming raw source video (offset={trim_h}) for enclosed head-hole RGB recovery")

    # Pass 1: Measure head/feet/cx/torso_w + raw LAB foreground stats (streamed one frame at a time!)
    y_heads = np.zeros(N)
    y_feet = np.zeros(N)
    cx_core = np.zeros(N)
    torso_w = np.zeros(N)
    lab_mean = np.zeros((N, 3), dtype=np.float64)
    lab_std = np.zeros((N, 3), dtype=np.float64)

    for k, fn in enumerate(files):
        im = cv2.imread(os.path.join(args.rgba_dir, fn), cv2.IMREAD_UNCHANGED)
        a = im[:, :, 3]
        ys, xs = np.where(a > 40)
        if len(ys) < 100:
            y_heads[k] = y_heads[max(0, k - 1)]
            y_feet[k] = y_feet[max(0, k - 1)]
            cx_core[k] = cx_core[max(0, k - 1)]
            torso_w[k] = torso_w[max(0, k - 1)]
        else:
            yh = float(np.percentile(ys, 0.3))
            yf = float(np.percentile(ys, 99.7))
            y_heads[k] = yh
            y_feet[k] = yf
            h = max(10.0, yf - yh)
            if args.cx_band == "upper":
                # Upper-body spine axis (head + neck + shoulders + chest: 0.02..0.44*h) — immune to
                # asymmetric waist-tied shirts & wide striding boots slinging the upper body off-axis!
                m_core = (ys >= yh + 0.02 * h) & (ys <= yh + 0.44 * h)
            else:
                m_core = (ys >= yh + 0.12 * h) & (ys <= yh + 0.88 * h)
            cx_core[k] = float(np.median(xs[m_core])) if m_core.any() else float(np.median(xs))
            y0t, y1t = int(yh + 0.22 * h), int(yh + 0.48 * h)
            step_r = max(1, (y1t - y0t) // 160)
            ws = []
            for row in range(y0t, min(a.shape[0], y1t), step_r):
                ix = np.where(a[row] > 80)[0]
                if len(ix) > 5:
                    ws.append(ix[-1] - ix[0])
            torso_w[k] = float(np.median(ws)) if ws else 150.0

        # Measure LAB mean & std on downscaled frame for fast exact foreground exposure lock
        ds = 2 if im.shape[0] > 1500 else 1
        im_s = im[::ds, ::ds]
        m = im_s[:, :, 3] > 180
        lab = cv2.cvtColor(im_s[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float64)
        for ch in range(3):
            vals = lab[:, :, ch][m]
            lab_mean[k, ch] = float(vals.mean()) if vals.size > 100 else 128.0
            lab_std[k, ch] = float(vals.std()) if vals.size > 100 else 20.0

    # Upper-Body Stability Lock:
    # - For y_head: tight step-preserving denoise (win=5, high jump_thresh=14px at 4K) cancels micro-jitter & snaps
    # - For height fh = y_feet - y_head: ultra-smooth Savitzky-Golay (win=25) with high jump_thresh=24px so normal
    #   striding-boot perspective NEVER shatters scale into jagged frame-to-frame vertical pumping!
    # - For cx: when --cx-band upper is set, tight win=5 follows upper-body spine closely & cancels 4-frame VAE jolts!
    raw_h_ref = float(np.median(y_feet - y_heads))
    j_thr_yh = max(4.0, 14.0 * (raw_h_ref / 3300.0))
    j_thr_fh = max(8.0, 24.0 * (raw_h_ref / 3300.0))
    yh_sm = step_preserving_smooth(y_heads, win=5, jump_thresh=j_thr_yh)
    fh_raw_arr = y_feet - y_heads
    if args.const_scale:
        # Fixed-camera constant scale anchored to 0° front standing height -> ZERO body-size breathing/pumping
        # and exact 1:1 height match with L1/L2/L4 at the hero 0° hold!
        raw_h_ref = float(np.median(fh_raw_arr[:min(5, N)]))
        fh_sm = np.full(N, raw_h_ref, dtype=np.float64)
    else:
        fh_sm = step_preserving_smooth(fh_raw_arr, win=25, jump_thresh=j_thr_fh)
    yf_sm = yh_sm + fh_sm
    if args.cx_band == "upper":
        cx_sm = step_preserving_smooth(cx_core, win=5, jump_thresh=j_thr_fh)
    else:
        cx_sm = step_preserving_smooth(cx_core, win=11, jump_thresh=j_thr_fh)
    print(f"[{args.look_name}] Raw height: {fh_raw_arr.min():.1f}..{fh_raw_arr.max():.1f}px (const_scale={args.const_scale}, ref={raw_h_ref:.1f}) | cx({args.cx_band}): {cx_core.min():.1f}..{cx_core.max():.1f}px | fh_sm_max_step={np.abs(np.diff(fh_sm)).max():.1f}px")

    # Canonical RGBA canvas (64px/128px aligned for RIFE v4.25!)
    CAN_W, CAN_H = int(args.canvas_w), int(args.canvas_h)
    Y_HEAD_NORM = CAN_H * 0.05          # 64.0 at 1280, 140.8 at 2816
    Y_FEET_NORM = CAN_H * 0.95          # 1216.0 at 1280, 2675.2 at 2816
    H_NORM = Y_FEET_NORM - Y_HEAD_NORM  # 1152.0 at 1280, 2534.4 at 2816
    CX_NORM = CAN_W * 0.5               # 320.0 at 640, 704.0 at 1408

    # Build clean circular LAB reference curve bridging f_{N-6} -> f_{N-1}/f000 -> f004
    head_end = min(4, N // 10)
    tail_start = max(head_end + 10, N - 6)
    ref_mean = lab_mean.copy()
    ref_std = lab_std.copy()
    span = (N - 1 - tail_start) + head_end
    for step in range(1, span):
        t = step / float(span)
        k = (tail_start + step) % (N - 1)
        ref_mean[k] = lab_mean[tail_start] * (1.0 - t) + lab_mean[head_end] * t
        ref_std[k] = lab_std[tail_start] * (1.0 - t) + lab_std[head_end] * t
    ref_mean[N - 1] = ref_mean[0]
    ref_std[N - 1] = ref_std[0]
    target_mean = np.column_stack([circ_smooth(ref_mean[:, ch], 11, 2) for ch in range(3)])
    target_std = np.column_stack([circ_smooth(ref_std[:, ch], 11, 2) for ch in range(3)])

    max_dl = float(np.max(np.abs(lab_mean[:, 0] - target_mean[:, 0])))
    print(f"[{args.look_name}] Foreground LAB exposure lock: max |dL| corrected = {max_dl:.2f} (tail f{tail_start}..f{N-1} bridged to f000)")

    # Pass 2: Stream repair -> canonical warp -> foot-shadow clean -> LAB lock -> skin retouch -> write PNG + 320x640 flow!
    total_hole_px = 0
    hole_frames = 0
    flow_speed = np.zeros(N - 1, dtype=np.float64)
    flow_signed_front = []
    prev_g0 = None
    first_g0 = None
    sm_grays = []
    sm_masks = []

    for k, fn in enumerate(files):
        im = cv2.imread(os.path.join(args.rgba_dir, fn), cv2.IMREAD_UNCHANGED)
        raw_bgr = None
        if cap_src is not None:
            ok_s, fr_s = cap_src.read()
            if ok_s:
                raw_bgr = fr_s

        fh_raw = max(10.0, y_feet[k] - y_heads[k])
        im, n_fix = repair_head_alpha_holes(im, raw_bgr, y_heads[k], fh_raw)
        if n_fix > 0:
            total_hole_px += n_fix
            hole_frames += 1

        fh = max(10.0, yf_sm[k] - yh_sm[k])
        sc = H_NORM / fh
        M = np.array([
            [sc, 0.0, CX_NORM - cx_sm[k] * sc],
            [0.0, sc, Y_HEAD_NORM - yh_sm[k] * sc],
        ], dtype=np.float32)
        arr = im.astype(np.float32) / 255.0
        a = arr[:, :, 3:4]
        premul = np.concatenate([arr[:, :, :3] * a, a], axis=2)
        interp_w = cv2.INTER_AREA if sc < 0.85 else cv2.INTER_CUBIC
        warped = cv2.warpAffine(
            premul, M, (CAN_W, CAN_H),
            flags=interp_w,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        wa = np.clip(warped[:, :, 3:4], 0.0, 1.0)
        safe_a = np.where(wa > 1e-3, wa, 1.0)
        wrgb = np.where(wa > 1e-3, np.clip(warped[:, :, :3] / safe_a, 0.0, 1.0), 0.0)
        out_u8 = np.concatenate([
            np.clip(wrgb * 255.0 + 0.5, 0, 255).astype(np.uint8),
            np.clip(wa * 255.0 + 0.5, 0, 255).astype(np.uint8),
        ], axis=2)
        y_feet_cur = Y_HEAD_NORM + (y_feet[k] - yh_sm[k]) * sc
        out_u8 = clean_foot_shadow_halo(out_u8, y_feet_norm=y_feet_cur)

        a_u8 = out_u8[:, :, 3]
        bgr_cur = out_u8[:, :, :3]
        if max_dl > 0.6:
            lab = cv2.cvtColor(bgr_cur, cv2.COLOR_BGR2LAB).astype(np.float64)
            for ch in range(3):
                gain = np.clip(target_std[k, ch] / max(lab_std[k, ch], 1.0), 0.88, 1.12)
                shift = target_mean[k, ch] - lab_mean[k, ch]
                lab[:, :, ch] = np.clip((lab[:, :, ch] - lab_mean[k, ch]) * gain + lab_mean[k, ch] + shift, 0.0, 255.0)
            bgr_cur = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
            bgr_cur[a_u8 <= 2] = 0

        bgr_cur = beauty_retouch_person(
            bgr_cur, a_u8, look_name=args.look_name, y_head_norm=Y_HEAD_NORM, h_norm=H_NORM
        )
        out_u8 = np.concatenate([bgr_cur, a_u8[:, :, None]], axis=2)
        cv2.imwrite(os.path.join(args.stab_dir, f"s_{k:04d}.png"), out_u8, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        # Compute optical flow at 320x640 directly during streaming pass (zero extra RAM!)
        sm_im = cv2.resize(out_u8, (320, 640), interpolation=cv2.INTER_AREA)
        a_sm = sm_im[:, :, 3].astype(np.float32) / 255.0
        rgb_w = (sm_im[:, :, :3].astype(np.float32) * a_sm[..., None] + 255.0 * (1.0 - a_sm[..., None])).astype(np.uint8)
        g1 = cv2.cvtColor(rgb_w, cv2.COLOR_BGR2GRAY)
        a_m = sm_im[:, :, 3] > 180
        sm_grays.append(g1)
        sm_masks.append(a_m)
        if first_g0 is None:
            first_g0 = g1
        if prev_g0 is not None:
            flow = cv2.calcOpticalFlowFarneback(prev_g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            band = np.zeros_like(a_m)
            band[80:560, 112:208] = True
            mask = a_m & band
            if mask.sum() > 200:
                fx = flow[:, :, 0][mask]
                flow_speed[k - 1] = float(np.percentile(np.abs(fx), 65))
                if k <= max(14, int(0.14 * N)) or k >= int(0.86 * N):
                    flow_signed_front.append(float(np.median(fx)))
            else:
                flow_speed[k - 1] = 1.0
        prev_g0 = g1

    if cap_src is not None:
        cap_src.release()
    print(f"[{args.look_name}] Head enclosed alpha-hole repair: {total_hole_px} px across {hole_frames} frames")

    # Fix #1B: Detect and excise Seedance 2.5 frozen-tail dead-zone + end-anchor snap (e.g. L3 raw 108..119)!
    # Walk backward from N-2 to find the last genuinely rotating frame (2 consecutive steps with flow_speed >= 0.40)
    # when there is a trailing frozen zone (>= 5 frames with flow_speed < 0.25 in tail [0.82*N .. N-1]).
    tail_lo = int(0.82 * N)
    n_frozen_tail = int((flow_speed[tail_lo:] < 0.25).sum())
    N_eff = N
    if n_frozen_tail >= 5:
        k_active = N - 1
        for idx in range(N - 3, tail_lo, -1):
            if flow_speed[idx] >= 0.40 and flow_speed[idx - 1] >= 0.40:
                k_active = idx + 1
                break
        if k_active < N - 4:
            # Verify closing step from k_active -> 0 via Farneback optical flow!
            flow_cl = cv2.calcOpticalFlowFarneback(sm_grays[k_active], first_g0, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            band = np.zeros_like(sm_masks[0])
            band[80:560, 112:208] = True
            m_cl = sm_masks[0] & band
            fs_close = float(np.percentile(np.abs(flow_cl[:, :, 0][m_cl]), 65)) if m_cl.sum() > 200 else 1.0
            fs_close = max(fs_close, 0.35)
            # Cleanly close loop at index k_active + 1 by copying s_0000.png!
            N_eff = k_active + 2
            s0_img = cv2.imread(os.path.join(args.stab_dir, "s_0000.png"), cv2.IMREAD_UNCHANGED)
            cv2.imwrite(os.path.join(args.stab_dir, f"s_{N_eff - 1:04d}.png"), s0_img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            flow_speed = np.concatenate([flow_speed[:k_active], [fs_close]])
            torso_w = np.concatenate([torso_w[:k_active + 1], [torso_w[0]]])
            print(
                f"[{args.look_name}] EXCISED FROZEN-TAIL DEAD ZONE! raw 0..{k_active} + s_0000 -> N_eff={N_eff} "
                f"(dropped {N - 1 - k_active} frozen/snapped tail frames, fs_close={fs_close:.2f})"
            )

    # 2. Cardinal landmarks & spin direction
    tw_sm = circ_smooth(torso_w, 9, 2)
    f_90 = find_sub_ext(tw_sm, int(round(0.12 * N_eff)), int(round(0.40 * N_eff)), "min")
    f_180 = find_sub_ext(tw_sm, int(round(0.36 * N_eff)), int(round(0.64 * N_eff)), "max")
    f_270 = find_sub_ext(tw_sm, int(round(0.60 * N_eff)), int(round(0.90 * N_eff)), "min")

    med_front_fx = float(np.median(flow_signed_front)) if flow_signed_front else -1.0
    if args.spin_dir == "auto":
        raw_dir = "CCW" if med_front_fx > 0.0 else "CW"
    else:
        raw_dir = args.spin_dir.upper()

    print(
        f"[{args.look_name}] Landmarks: 0=0, 90={f_90:.2f}, 180={f_180:.2f}, 270={f_270:.2f}, 360={N_eff-1} "
        f"| front_fx={med_front_fx:+.3f} -> raw_dir={raw_dir}"
    )

    # Preserve true unsmoothed per-frame optical-flow step magnitudes so Seedance 2.5's 4-frame VAE
    # cadence pulse (1.4-1.5x larger step at 4k-1 -> 4k) gets accurately mapped to proportionally larger
    # angle intervals and smoothly subdivided by RIFE v4.25 (eliminating periodic micro-stutters!).
    fs_exact = np.maximum(flow_speed, 0.20)
    cum_raw = np.concatenate([[0.0], np.cumsum(fs_exact)])
    knots_f = [0.0, f_90, f_180, f_270, float(N_eff - 1)]
    knots_deg = [0.0, 90.0, 180.0, 270.0, 360.0]
    knots_cum = [float(np.interp(kf, np.arange(N_eff), cum_raw)) for kf in knots_f]

    theta_raw = np.zeros(N_eff, dtype=np.float64)
    for k in range(N_eff):
        theta_raw[k] = float(np.interp(cum_raw[k], knots_cum, knots_deg))
    theta_raw[0] = 0.0
    theta_raw[-1] = 360.0
    for k in range(1, N_eff):
        if theta_raw[k] <= theta_raw[k - 1] + 0.05:
            theta_raw[k] = theta_raw[k - 1] + 0.05
    theta_raw = theta_raw * (360.0 / theta_raw[-1])

    calib = {
        "look_name": args.look_name,
        "source_video": args.source_video,
        "n_frames": N_eff,
        "raw_n_frames": N,
        "spin_direction_raw": raw_dir,
        "front_median_fx": round(med_front_fx, 4),
        "canvas_size": [CAN_W, CAN_H],
        "y_head_norm": Y_HEAD_NORM,
        "y_feet_norm": Y_FEET_NORM,
        "h_norm": H_NORM,
        "cx_norm": CX_NORM,
        "cardinal_raw_frames": {
            "0": 0.0,
            "90": round(f_90, 2),
            "180": round(f_180, 2),
            "270": round(f_270, 2),
            "360": float(N_eff - 1),
        },
        "theta_raw_per_frame": [round(float(x), 4) for x in theta_raw],
    }
    with open(args.calib_json, "w") as f:
        json.dump(calib, f, indent=1)

    # Render 8-view CCW verification strip (0°=FRONT, 90°=FACING RIGHT, 180°=BACK, 270°=FACING LEFT!)
    panels = []
    for y_ccw in (0, 45, 90, 135, 180, 225, 270, 315):
        if raw_dir == "CCW":
            t_target = float(y_ccw % 360)
        else:
            t_target = 0.0 if y_ccw == 0 else float(360.0 - y_ccw)
        sf = int(round(float(np.interp(t_target, theta_raw, np.arange(N_eff))))) % N_eff
        im = cv2.imread(os.path.join(args.stab_dir, f"s_{sf:04d}.png"), cv2.IMREAD_UNCHANGED)
        a = im[:, :, 3:4].astype(np.float32) / 255.0
        comp = (im[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)).astype(np.uint8)
        sm = cv2.resize(comp, (220, 440), interpolation=cv2.INTER_AREA)
        cv2.line(sm, (110, 0), (110, 440), (220, 220, 255), 1)
        cv2.line(sm, (0, int(Y_HEAD_NORM * 440 / CAN_H)), (220, int(Y_HEAD_NORM * 440 / CAN_H)), (180, 245, 180), 1)
        cv2.line(sm, (0, int(Y_FEET_NORM * 440 / CAN_H)), (220, int(Y_FEET_NORM * 440 / CAN_H)), (180, 245, 180), 1)
        cv2.putText(sm, f"{args.look_name} CCW {y_ccw:3d}d (f{sf:03d})", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 20), 2, cv2.LINE_AA)
        panels.append(sm)

    qa = np.hstack(panels)
    cv2.imwrite(args.qa_strip, qa, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[{args.look_name}] Saved calib -> {args.calib_json} | QA -> {args.qa_strip}")


if __name__ == "__main__":
    main()
