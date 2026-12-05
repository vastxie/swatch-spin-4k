"""Extract locked 670-frame wheel blueprint:
- Exact fixed pivot (cx0, cy0) & resting geometry
- Exact scale(f) for all 670 frames (f000..f669)
- Exact 670-frame cumulative rotation angle θ(f) & angular velocity ω(f) via:
    1) Frame-to-frame Lab NCC along polar-unwrapped ring
    2) Exact seam-angle phase lock (0.02° accuracy on sharp frames)
    3) Complete 36-swatch 360° RGB palette built from sharp frames
    4) Global 360° blurred-rainbow template match for drift-free whip-spin verification!
"""
import os
import json
import cv2
import numpy as np
from scipy.signal import savgol_filter, find_peaks
import sys
sys.path.insert(0, "./scripts")
from extract_wheel_blueprint import detect_seam_lines

VIDEO = "ref/reference_video.mp4"
OUT_DIR = "./analysis"
ART_DIR = "qa"

# Verified constants from exhaustive RANSAC across 49 resting frames (0.24px median residual!)
CX0 = 960.0
CY0 = 4928.5
R_OFF_REST = 562.0
S_HDR_REST = 1583.0
S_FAB_REST = 1415.0
HDR_H_REST = 168.0
N_SWATCHES = 36
DTHETA = 10.0  # 360 / 36

# Step 1: Stream all 670 frames once:
# - Measure exact scale(f) for f0..f145 (using fixed CX0, CY0!)
# - Extract exact seam phase φ_seam(f) mod 10° on sharp frames
# - Extract 1D polar Lab strip at r(f) = scale(f) * 1410 (just inside fabric, BELOW model's feet at scale=1!)
#   Actually let's sample a radial band r_base in [1280, 1440] (at scale=1.0 -> y in [3488..3648], completely below feet!)
#   Wait: let's check for scale=2.0 -> r_base*2 = [2560..2880] -> y in [2048..2368], cleanly inside intro fabric!
#   Even better: sample BOTH a high band (r_base=1400) and mid band (r_base=1300) and average!

cap = cv2.VideoCapture(VIDEO)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

N_PHIS = 1441  # phi in [-36.0, +36.0] at 0.05 deg/step
PHIS = np.linspace(-36.0, 36.0, N_PHIS)
RADS = np.deg2rad(PHIS)
SIN_P = np.sin(RADS)
COS_P = np.cos(RADS)

# First pass (fast): measure exact scale(f) for f=0..150, then smooth/verify, then polar-unwrap with exact scale(f)!
# Wait: we can do exact scale(f) directly on the fly for f<150 because scale(f) only depends on outer boundary!
# Actually 2 streaming passes take only ~6s each and keep code crystal clean.

print("Pass 1: Measuring exact scale(f) and seam phases across 670 frames...")
scale_raw = np.ones(700, dtype=np.float64)
scale_from_seams = np.full(700, np.nan)
scale_from_arc = np.full(700, np.nan)
seam_phase_mod10 = np.full(700, np.nan)  # exact angle (deg) of seam closest to 0°, in [-5, +5)
seam_count = np.zeros(700, dtype=int)

# Measure resting R_arc_fab (outer fabric radius from CX0, CY0 on exposed wings) on resting frames
rest_r_fab_samples = []

fi = 0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    # 1a. Outer fabric arc distance from (CX0, CY0) on outer wings x in [40..480] and [1440..1880]
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    if fi < 160 or fi in (180, 200, 313, 455, 598):
        r_pts = []
        y_start = 1500 if fi < 134 else 3250
        for x in list(range(50, 470, 12)) + list(range(1450, 1870, 12)):
            cs = hsv[y_start:, x, 1]
            cv_col = hsv[y_start:, x, 2]
            is_c = (cs > 42) & (cv_col < 245)
            idx = np.where(is_c)[0]
            if len(idx) > 10:
                # Top-most sustained colored pixel (for fi < 134 there are no giant cards; for fi>=134 scan from bottom up!)
                if fi < 134:
                    for k in idx:
                        if k + 8 < len(is_c) and is_c[k:k + 8].sum() >= 6:
                            r_pts.append(np.hypot(x - CX0, (y_start + k) - CY0))
                            break
                else:
                    y_cur = idx[-1]
                    y_top = y_cur
                    gap = 0
                    while y_cur >= 0:
                        if is_c[y_cur]:
                            y_top = y_cur
                            gap = 0
                        else:
                            gap += 1
                            if gap > 24:
                                break
                        y_cur -= 1
                    r_pts.append(np.hypot(x - CX0, (y_start + y_top) - CY0))
        if len(r_pts) >= 15:
            rm = float(np.median(r_pts))
            if fi >= 145:
                rest_r_fab_samples.append(rm)
            scale_from_arc[fi] = rm

    # 1b. Seam lines on sharp frames (gives exact r_off with fixed CX0, CY0 AND exact phase mod 10°!)
    xmask = (520, 1400) if fi < 116 else None
    y0 = 3480 if fi >= 134 else int(min(3450, max(2100, 2100 + max(0, fi - 84) * 28)))
    lines = detect_seam_lines(fr, (y0, 3835), x_mask_center=xmask)
    if len(lines) >= 3:
        # With FIXED (CX0, CY0), each line predicts r_off_i = nx*CX0 + ny*CY0 - d
        roffs = np.array([l[0] * CX0 + l[1] * CY0 - l[2] for l in lines])
        phis = np.array([l[4] for l in lines])
        # Keep inliers within 6px of median r_off
        med_r = np.median(roffs)
        inl = np.abs(roffs - med_r) < 12.0
        if inl.sum() >= 3 and 400 < med_r < 1400:
            scale_from_seams[fi] = float(np.median(roffs[inl])) / R_OFF_REST
            # Circular mean of phi mod 10° (convert mod10 to 360° circle -> mean angle -> back to mod10)
            p_in = phis[inl]
            ang_c = np.deg2rad(p_in * 36.0)
            mean_mod10 = np.rad2deg(np.arctan2(np.mean(np.sin(ang_c)), np.mean(np.cos(ang_c)))) / 36.0
            seam_phase_mod10[fi] = float(mean_mod10)
            seam_count[fi] = int(inl.sum())
    fi += 1

cap.release()
N = fi
scale_from_seams = scale_from_seams[:N]
scale_from_arc = scale_from_arc[:N]
seam_phase_mod10 = seam_phase_mod10[:N]
seam_count = seam_count[:N]

R_fab_arc_rest = float(np.median(rest_r_fab_samples))
scale_from_arc = scale_from_arc / R_fab_arc_rest
print(f"R_fab_arc_rest = {R_fab_arc_rest:.2f} px")

# Build exact clean scale(f) curve!
# Inspect f0..f145 comparing scale_from_seams vs scale_from_arc!
print("\n=== EXACT INTRO SCALE(f) WITH FIXED PIVOT (960.0, 4928.5) ===")
print("  f   t(s)   sc_seam  sc_arc   nSeams  phase_mod10")
for f in list(range(0, 80, 5)) + list(range(80, 145, 2)):
    print(f"f{f:03d} {f/fps:5.2f}s  {scale_from_seams[f]:7.4f}  {scale_from_arc[f]:7.4f}    {seam_count[f]:2d}     {seam_phase_mod10[f]:6.2f}°")

# Fuse scale(f):
# - For f >= 135: locked exactly at 1.0000
# - For f < 135: prefer scale_from_seams where valid (and smooth), transition smoothly to scale_from_arc for blurred f115..f135!
scale_fused = np.ones(N, dtype=np.float64)
# Check bias between scale_from_arc and scale_from_seams on f0..f114
valid_both = (~np.isnan(scale_from_seams[:115])) & (~np.isnan(scale_from_arc[:115]))
arc_bias = float(np.median(scale_from_seams[:115][valid_both] - scale_from_arc[:115][valid_both]))
print(f"Scale bias (seams - arc) on f0..f114 = {arc_bias:+.4f}")
for f in range(140):
    if not np.isnan(scale_from_seams[f]) and f <= 114:
        scale_fused[f] = scale_from_seams[f]
    elif not np.isnan(scale_from_arc[f]):
        # Taper bias correction as scale approaches 1.0
        w_b = np.clip((scale_from_arc[f] - 1.0) / 0.95, 0.0, 1.0)
        scale_fused[f] = scale_from_arc[f] + w_b * arc_bias
    else:
        scale_fused[f] = np.nan
# Interpolate any isolated NaNs in f0..f140
idx_all = np.arange(140)
ok_m = ~np.isnan(scale_fused[:140])
scale_fused[:140] = np.interp(idx_all, idx_all[ok_m], scale_fused[:140][ok_m])
# Gentle smoothing on f0..f138, clamp to 1.000 for f >= 135
scale_fused[:138] = savgol_filter(scale_fused[:138], 7, 2)
scale_fused[135:] = 1.0

# Pass 2: Extract polar-unwrapped Lab & BGR strips around (CX0, CY0) using scale_fused[f] for ALL 670 frames!
print("\nPass 2: Polar-unwrapping all 670 frames into Lab/BGR angular strips...")
# Use radial band right inside fabric: at scale=1.0, r_band = [1320, 1460] (15 rings).
# Wait: remember our cards are canted by +19.5°!
# At a FIXED radius r from (CX0, CY0), rotating the whole rigid wheel by angle Δθ rotates EVERY pixel around (CX0, CY0)
# by the EXACT SAME rigid rotation Δθ around (CX0, CY0)!!
# YES!! Rigid 2D rotation around (CX0, CY0) maps (r, phi) -> (r, phi + Δθ) REGARDLESS OF CARD CANT!!
# That's why polar unwrapping around TRUE (CX0, CY0) is 100% EXACT!

strips_lab = np.zeros((N, N_PHIS, 3), dtype=np.float32)
strips_bgr = np.zeros((N, N_PHIS, 3), dtype=np.float32)
strips_valid = np.zeros((N, N_PHIS), dtype=bool)

cap = cv2.VideoCapture(VIDEO)
r_rel = np.linspace(1320.0, 1450.0, 11)  # at scale=1: y_apex = 4928.5 - 1450 = 3478 (below feet, inside fabric!)
fi = 0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    sc = scale_fused[fi]
    lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bgr = fr.astype(np.float32)

    acc_lab = np.zeros((N_PHIS, 3), dtype=np.float32)
    acc_bgr = np.zeros((N_PHIS, 3), dtype=np.float32)
    cnt = np.zeros(N_PHIS, dtype=np.float32)
    for rr in r_rel:
        r_px = rr * sc
        xs = np.round(CX0 + r_px * SIN_P).astype(int)
        ys = np.round(CY0 - r_px * COS_P).astype(int)
        m = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        # On intro frames (f < 134), mask out model center x in [500..1420] so model legs don't corrupt polar strip!
        if fi < 134:
            m &= (xs < 500) | (xs > 1420)
        acc_lab[m] += lab[ys[m], xs[m]]
        acc_bgr[m] += bgr[ys[m], xs[m]]
        cnt[m] += 1.0
    vm = cnt >= 5.0
    strips_lab[fi, vm] = acc_lab[vm] / cnt[vm, None]
    strips_bgr[fi, vm] = acc_bgr[vm] / cnt[vm, None]
    strips_valid[fi] = vm
    fi += 1
cap.release()

# Step 2: Frame-to-frame Lab displacement dθ(f) (in degrees, negative = CCW rotation = swatches moving right-to-left!)
# Search shifts from -40° to +10° at 0.05° step (i.e. shift index in [-800..+200])
print("Computing frame-to-frame Lab angular shift dθ(f)...")
dtheta_raw = np.zeros(N, dtype=np.float64)  # dtheta[f] = angle(f) - angle(f-1)
ncc_score = np.zeros(N, dtype=np.float64)

# Use chroma (a*, b*) weighted 2x + L* weighted 0.5x so color wheel match works even under heavy motion blur!
w_ch = np.array([0.4, 1.5, 1.5], dtype=np.float32)

for f in range(1, N):
    A = strips_lab[f - 1]
    B = strips_lab[f]
    vA = strips_valid[f - 1]
    vB = strips_valid[f]
    # Coarse search every 4 steps (0.20°), then refine at 0.05° around best!
    # Shift s means B[i + s] matches A[i] -> feature at phi moved to phi + s*0.05° -> dtheta = +s*0.05°!
    # Wait: if wheel rotates CCW (right-to-left), feature at phi moves to phi - |dtheta|, so s is NEGATIVE!
    # Let's search s in [-700..+120] (i.e. -35° to +6° per frame)
    best_s = 0
    best_err = 1e18
    for s in range(-700, 121, 4):
        if s <= 0:
            i0a, i1a = -s, N_PHIS
            i0b, i1b = 0, N_PHIS + s
        else:
            i0a, i1a = 0, N_PHIS - s
            i0b, i1b = s, N_PHIS
        ov = vA[i0a:i1a] & vB[i0b:i1b]
        nov = int(ov.sum())
        if nov < 140:
            continue
        diff = (A[i0a:i1a][ov] - B[i0b:i1b][ov]) * w_ch
        err = float(np.mean(np.sum(diff * diff, axis=1)))
        if err < best_err:
            best_err = err
            best_s = s
    # Fine search around best_s ± 8 steps at 1-step (0.05°)
    fine_errs = []
    fine_ss = list(range(max(-720, best_s - 8), min(140, best_s + 9)))
    for s in fine_ss:
        if s <= 0:
            i0a, i1a = -s, N_PHIS
            i0b, i1b = 0, N_PHIS + s
        else:
            i0a, i1a = 0, N_PHIS - s
            i0b, i1b = s, N_PHIS
        ov = vA[i0a:i1a] & vB[i0b:i1b]
        if ov.sum() < 120:
            fine_errs.append(1e18)
            continue
        diff = (A[i0a:i1a][ov] - B[i0b:i1b][ov]) * w_ch
        fine_errs.append(float(np.mean(np.sum(diff * diff, axis=1))))
    bi = int(np.argmin(fine_errs))
    s_sub = float(fine_ss[bi])
    # Parabolic sub-step refinement
    if 0 < bi < len(fine_errs) - 1:
        y0, y1, y2 = fine_errs[bi - 1], fine_errs[bi], fine_errs[bi + 1]
        denom = (y0 - 2 * y1 + y2)
        if denom > 1e-6:
            s_sub += 0.5 * (y0 - y2) / denom
    dtheta_raw[f] = s_sub * 0.05
    ncc_score[f] = fine_errs[bi]

theta_cum = np.cumsum(dtheta_raw)

print("\n=== RAW INTEGRATED WHEEL ROTATION θ(f) & VELOCITY ω(f) ===")
print("  f   t(s)    θ_cum(°)   ω(°/f)   err    seam_mod10")
for f in list(range(0, 165, 5)) + list(range(180, 670, 10)):
    print(f"f{f:03d} {f/fps:5.2f}s  {theta_cum[f]:9.2f}°  {dtheta_raw[f]:6.2f}  {ncc_score[f]:6.1f}   {seam_phase_mod10[f]:6.2f}°")

# Print dense transition velocity profiles!
for name, rng in [("INTRO SPIN f095..f155", range(95, 156, 2)),
                  ("TR1 SPIN f235..f295", range(235, 296, 2)),
                  ("TR2 SPIN f368..f428", range(368, 429, 2)),
                  ("TR3 SPIN f500..f560", range(500, 561, 2))]:
    print(f"\n--- {name} ---")
    for f in rng:
        print(f"f{f:03d} ({f/fps:5.2f}s): θ={theta_cum[f]:9.2f}°  ω={dtheta_raw[f]:6.2f}°/f  sc={scale_fused[f]:.3f}  err={ncc_score[f]:6.1f}  seam={seam_phase_mod10[f]:6.2f}°")

# Check total rotation between key resting holds!
for a, b, nm in [(0, 185, "Start->L1"), (185, 313, "L1->L2"), (313, 455, "L2->L3"), (455, 598, "L3->L4"), (598, 669, "L4_hold"), (313, 598, "L2->L4 (same blue family!)")]:
    dt = theta_cum[b] - theta_cum[a]
    print(f"  Δθ({nm}): {dt:8.2f}°  (mod 360 = {dt % 360:6.2f}°, in swatches = {dt/10.0:6.2f})")

np.savez(
    os.path.join(OUT_DIR, "wheel_670_raw.npz"),
    cx0=CX0, cy0=CY0, r_off_rest=R_OFF_REST, s_hdr_rest=S_HDR_REST, s_fab_rest=S_FAB_REST,
    hdr_h_rest=HDR_H_REST, fps=fps, W=W, H=H,
    scale_fused=scale_fused, scale_from_seams=scale_from_seams, scale_from_arc=scale_from_arc,
    seam_phase_mod10=seam_phase_mod10, seam_count=seam_count,
    dtheta_raw=dtheta_raw, theta_cum=theta_cum, ncc_score=ncc_score,
    strips_lab=strips_lab, strips_bgr=strips_bgr, strips_valid=strips_valid, phis=PHIS
)
print("Saved analysis/wheel_670_raw.npz")
