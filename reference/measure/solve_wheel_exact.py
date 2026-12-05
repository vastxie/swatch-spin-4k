"""Solve exact Pantone wheel geometry via straight paper-edge seam tracking + extract exact intro scale/drop & resting Δθ."""
import os
import cv2
import numpy as np
from scipy.signal import find_peaks

VIDEO = "ref/reference_video.mp4"
OUT_DIR = "./analysis"


def find_paper_seams_and_pivot(frame_bgr, y_band, x_mask_center=None):
    """Track each swatch's razor-sharp straight LEFT paper border (color -> white step as x increases!)
    across horizontal scanlines in y_band=(y0, y1), fit straight lines, and intersect them for exact (cx, cy)!"""
    H, W = frame_bgr.shape[:2]
    y0, y1 = y_band
    hsv = cv2.cvtColor(frame_bgr[y0:y1, :], cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1].astype(np.float32)
    V = hsv[:, :, 2].astype(np.float32)

    # White paper seam mask: low S (< 28) AND bright (V > 210), preceded on the left by colored fabric (S > 45)!
    # Scan every 6 rows
    ys_scan = np.arange(0, y1 - y0, 6)
    pts_by_row = []
    for yr in ys_scan:
        row_s = S[yr]
        row_v = V[yr]
        # Compute sharp downward drop in S from left to right: mean(S[x-14:x-2]) - mean(S[x+1:x+10])
        ks = 10
        left_s = cv2.boxFilter(row_s[None, :], -1, (ks, 1))[0]
        # Shift left by 7, right by 6
        drop = np.zeros(W, dtype=np.float32)
        drop[12:W - 12] = left_s[5:W - 19] - left_s[18:W - 6]
        # Require right side to actually be bright paper (V > 215, S < 32) and left side colored (S > 45)
        valid = np.zeros(W, dtype=bool)
        valid[12:W - 12] = (left_s[5:W - 19] > 42) & (left_s[18:W - 6] < 32) & (row_v[16:W - 8] > 212)
        if x_mask_center is not None:
            valid[x_mask_center[0]:x_mask_center[1]] = False
        score = np.where(valid, drop, 0.0)
        pks, _ = find_peaks(score, distance=60, height=35.0)
        # Refine each peak to exact subpixel edge where S crosses midpoint
        xs_ref = []
        for p in pks:
            seg = row_s[max(0, p - 6):min(W, p + 7)]
            s_hi = np.max(seg[:5])
            s_lo = np.min(seg[-5:])
            mid = 0.5 * (s_hi + s_lo)
            # First crossing
            for k in range(len(seg) - 1):
                if seg[k] >= mid >= seg[k + 1] and seg[k] > seg[k + 1]:
                    frac = (seg[k] - mid) / (seg[k] - seg[k + 1])
                    xs_ref.append(max(0, p - 6) + k + frac)
                    break
        pts_by_row.append((y0 + yr, xs_ref))

    # Link points across rows into continuous seam tracks (nearest neighbor within dx < 14px per 6px row step)
    tracks = []  # list of list of (x, y)
    for y_abs, xs in pts_by_row:
        used = set()
        for tr in tracks:
            lx, ly = tr[-1]
            if y_abs - ly > 24:
                continue
            # Extrapolate expected x if track has >= 3 pts
            if len(tr) >= 3:
                dx_dy = (tr[-1][0] - tr[-3][0]) / max(1.0, tr[-1][1] - tr[-3][1])
                x_pred = lx + dx_dy * (y_abs - ly)
            else:
                x_pred = lx
            best_j, best_d = None, 18.0
            for j, x in enumerate(xs):
                if j in used:
                    continue
                d = abs(x - x_pred)
                if d < best_d:
                    best_d = d
                    best_j = j
            if best_j is not None:
                tr.append((xs[best_j], float(y_abs)))
                used.add(best_j)
        for j, x in enumerate(xs):
            if j not in used:
                tracks.append([(x, float(y_abs))])

    # Fit straight line x = m*y + c -> nx*x + ny*y = d to every track with >= 14 points (span >= 80px)
    lines = []
    for tr in tracks:
        if len(tr) < 14:
            continue
        arr = np.array(tr)
        ys_t, xs_t = arr[:, 1], arr[:, 0]
        if ys_t.max() - ys_t.min() < 75:
            continue
        # Robust linear fit x = a*y + b
        a, b = np.polyfit(ys_t, xs_t, 1)
        for _ in range(3):
            res = np.abs(xs_t - (a * ys_t + b))
            m = res <= max(1.5, np.median(res) * 2.5)
            if m.sum() < 10:
                break
            a, b = np.polyfit(ys_t[m], xs_t[m], 1)
        rms = float(np.sqrt(np.mean((xs_t[m] - (a * ys_t[m] + b)) ** 2)))
        if rms > 3.5:
            continue
        # Line: 1*x - a*y = b -> unit normal
        norm = np.hypot(1.0, a)
        nx, ny, d = 1.0 / norm, -a / norm, b / norm
        lines.append((nx, ny, d, float(ys_t.max() - ys_t.min()), a, b, float(np.mean(xs_t)), float(np.mean(ys_t)), rms))

    if len(lines) < 3:
        return None

    # Solve exact intersection (cx, cy) via weighted least squares with IRLS
    A = np.array([[l[0], l[1]] for l in lines])
    b_vec = np.array([l[2] for l in lines])
    w = np.array([l[3] for l in lines])
    for _ in range(5):
        sw = np.sqrt(w)
        pt, _, _, _ = np.linalg.lstsq(A * sw[:, None], b_vec * sw, rcond=None)
        res = np.abs(A @ pt - b_vec)
        med = max(1.5, np.median(res) * 2.0)
        w = np.array([l[3] for l in lines]) * np.exp(-0.5 * (res / med) ** 2)
    cx, cy = float(pt[0]), float(pt[1])
    res_med = float(np.median(np.abs(A @ pt - b_vec)))

    # Compute exact angle of every detected seam line! (angle of ray from (cx, cy) going UP along the line)
    # Line has dx/dy = a -> going UP (dy = -1) gives vector (-a, -1), wait: phi = atan2(dx, -dy) = atan2(-a, 1)!!
    angles = sorted([float(np.rad2deg(np.arctan2(-l[4], 1.0))) for l in lines])
    return cx, cy, res_med, len(lines), angles, lines


cap = cv2.VideoCapture(VIDEO)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

rest_check = [165, 180, 195, 210, 300, 313, 330, 345, 435, 455, 475, 570, 598, 630, 660]
intro_check = [0, 10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135]
need = set(rest_check + intro_check)
frames = {}
fi = 0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    if fi in need:
        frames[fi] = fr
    fi += 1
cap.release()

print("=== RESTING WHEEL TRUE PIVOT & EXACT Δθ VIA STRAIGHT PAPER SEAMS ===")
rest_cxs, rest_cys, rest_dths = [], [], []
for f in rest_check:
    res = find_paper_seams_and_pivot(frames[f], (3480, 3835))
    if res:
        cx, cy, rmed, nL, angs, _ = res
        diffs = np.diff(angs)
        diffs_ok = diffs[(diffs > 6.0) & (diffs < 14.0)]
        dth = float(np.median(diffs_ok)) if len(diffs_ok) > 0 else np.nan
        rest_cxs.append(cx)
        rest_cys.append(cy)
        if not np.isnan(dth):
            rest_dths.extend(diffs_ok.tolist())
        print(f"  f{f:03d}: cx={cx:7.2f}, cy={cy:7.2f}, err={rmed:4.2f}px ({nL} seams) | Δθ={dth:6.3f}° | angs={[round(a,2) for a in angs]}")

cx_true = float(np.median(rest_cxs))
cy_true = float(np.median(rest_cys))
dth_true = float(np.median(rest_dths))
print(f"\n--> RESTING EXACT PIVOT: cx = {cx_true:.2f} (±{np.std(rest_cxs):.2f}), cy = {cy_true:.2f} (±{np.std(rest_cys):.2f})")
print(f"--> EXACT SWATCH PITCH : Δθ = {dth_true:.4f}° (±{np.std(rest_dths):.4f}°)  ==>  360°/Δθ = {360.0/dth_true:.3f} swatches!!")

# Measure exact R_hdr, R_fab, and card_w around TRUE pivot on resting frames!
R_hdrs, R_fabs = [], []
for f in [180, 313, 455, 598]:
    hsv = cv2.cvtColor(frames[f], cv2.COLOR_BGR2HSV)
    for phi_d in np.linspace(-28, 28, 113):
        if abs(phi_d) < 7:
            continue
        rad = np.deg2rad(phi_d)
        rs = np.arange(cy_true - 3150, cy_true - 3750, -1.0)
        xs = np.round(cx_true + rs * np.sin(rad)).astype(int)
        ys = np.round(cy_true - rs * np.cos(rad)).astype(int)
        m = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        rs, xs, ys = rs[m], xs[m], ys[m]
        vs = hsv[ys, xs, 2]
        ss = hsv[ys, xs, 1]
        ih = np.where((vs < 249) | (ss > 12))[0]
        ic = np.where((ss > 45) & (vs < 245))[0]
        if len(ih) > 8:
            R_hdrs.append(float(rs[ih[0]]))
        if len(ic) > 8:
            R_fabs.append(float(rs[ic[0]]))

R_hdr_true = float(np.median(R_hdrs))
R_fab_true = float(np.median(R_fabs))
hdr_h_true = R_hdr_true - R_fab_true
print(f"--> RESTING RADII around ({cx_true:.1f}, {cy_true:.1f}):")
print(f"    R_hdr_med = {R_hdr_true:.2f} (p95={np.percentile(R_hdrs,95):.1f}, apex_y={cy_true - R_hdr_true:.1f})")
print(f"    R_fab_med = {R_fab_true:.2f} (p95={np.percentile(R_fabs,95):.1f}, apex_y={cy_true - R_fab_true:.1f})")
print(f"    hdr_h     = {hdr_h_true:.2f} px")

print("\n=== INTRO WHEEL TRUE PIVOT, SCALE & Δθ (f000..f135) ===")
print("  f   t(s)     cx       cy    err  nL    R_hdr    R_fab   hdr_h  scale_R  scale_h   Δθ_deg")
for f in intro_check:
    fr = frames[f]
    # Mask model center [540..1380] for f < 115
    xmask = (540, 1380) if f < 115 else None
    y0 = int(max(2100, 2100 + max(0, f - 85) * 28))
    res = find_paper_seams_and_pivot(fr, (min(y0, 3450), 3835), x_mask_center=xmask)
    if res is None:
        print(f"  f{f:03d} {f/fps:5.2f}s  NO SEAMS (too blurred?)")
        continue
    cx, cy, rmed, nL, angs, _ = res
    diffs = np.diff(angs)
    diffs_ok = diffs[(diffs > 6.0) & (diffs < 14.0)]
    dth = float(np.median(diffs_ok)) if len(diffs_ok) > 0 else np.nan
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    rh_l, rf_l = [], []
    for x in list(range(40, 480, 10)) + list(range(1440, 1880, 10)):
        cv_col = hsv[1400:, x, 2]
        cs_col = hsv[1400:, x, 1]
        ih = np.where((cv_col < 249) | (cs_col > 12))[0]
        ic = np.where((cs_col > 45) & (cv_col < 245))[0]
        if len(ih) > 8:
            rh_l.append(np.hypot(x - cx, (1400 + ih[0]) - cy))
        if len(ic) > 8:
            rf_l.append(np.hypot(x - cx, (1400 + ic[0]) - cy))
    Rh = np.median(rh_l) if rh_l else np.nan
    Rf = np.median(rf_l) if rf_l else np.nan
    hh = Rh - Rf
    print(f"  f{f:03d} {f/fps:5.2f}s  {cx:6.1f}  {cy:7.1f}  {rmed:4.1f}  {nL:2d}  {Rh:7.1f}  {Rf:7.1f}  {hh:6.1f}   {Rf/R_fab_true:6.3f}   {hh/hdr_h_true:6.3f}   {dth:6.2f}°")
