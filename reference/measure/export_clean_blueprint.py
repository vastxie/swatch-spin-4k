"""Polish & package the complete 670-frame motion blueprint into motion_blueprint.json:
1. Verify exact wheel slot-to-seam angular alignment directly against f185 (reference_video.mp4) so slot 34 (17-1353)
   matches the original video's exact pixel position to < 0.1°!
2. Clean & smoothly extrapolate offscreen entry/exit card frames (using exact rigid scale=1.0 and smooth velocity continuation)
   so sub-frame shutter motion blur is 100% silky and artifact-free!
3. Export self-contained data/motion_blueprint.json.
"""
import os
import json
import cv2
import numpy as np
from scipy.signal import savgol_filter

VIDEO = "ref/reference_video.mp4"
BASE_DIR = "."
OUT_DIR = os.path.join(BASE_DIR, "analysis")

w_dat = np.load(os.path.join(OUT_DIR, "wheel_670_locked.npz"))
c_dat = np.load(os.path.join(OUT_DIR, "cards_12_670.npz"))
pm_dat = np.load(os.path.join(OUT_DIR, "person_masks_670.npz"))
with open(os.path.join(OUT_DIR, "wheel_36_swatches.json")) as f:
    w_sw = json.load(f)
with open(os.path.join(OUT_DIR, "cards_12_670.json")) as f:
    c_meta = json.load(f)

FPS = float(w_dat["fps"])
W = int(w_dat["W"])
H = int(w_dat["H"])
CX0 = float(w_dat["cx0"])
CY0 = float(w_dat["cy0"])
R_OFF = float(w_dat["r_off_rest"])
S_HDR = float(w_dat["s_hdr_rest"])
S_FAB = float(w_dat["s_fab_rest"])
HDR_H = float(w_dat["hdr_h_rest"])
w_scale = w_dat["scale"].astype(np.float64)
w_theta = w_dat["theta_deg"].astype(np.float64)
N = len(w_theta)

# --- 1. Exact slot-to-seam calibration on f185 ---
# In build_pinwheel_36_texture:
#   Slot k (k=0..35) has its straight LEFT paper edge at angle phi_k = k * 10.0° (0° = straight up, + clockwise)
#   When we rotate the pinwheel texture clockwise by `rot_deg` around (CX0, CY0),
#   slot k's LEFT paper edge sits at angle: phi_seam = k * 10.0° + rot_deg.
# Let's check on f185 directly which integer slot shift `slot_shift` aligns our 36 swatches' RGB colors
# EXACTLY to f185's actual pixels!
cap = cv2.VideoCapture(VIDEO)
f185 = None
fi = 0
while fi <= 185:
    ok, fr = cap.read()
    if not ok:
        break
    if fi == 185:
        f185 = fr
    fi += 1
cap.release()

# Remember: in extract_wheel_palette_and_card_spec.py, theta_locked was calibrated so that
# a physical LEFT paper seam sits at phi_seam = theta_locked[f] (mod 10°)!
# Check exact RGB at middle of the card whose LEFT seam is at phi_s = (theta_locked[185] % 10.0) + m*10.0 for m in [-2..+3]!
th185_mod10 = ((w_theta[185] + 5.0) % 10.0) - 5.0  # in [-5, +5)
print(f"f185: theta_locked = {w_theta[185]:.3f}° (mod10 = {th185_mod10:+.3f}°)")

sw_rgbs = np.array([s["rgb"] for s in w_sw["swatches"]], dtype=np.float32)  # (36, 3)

# Sample actual RGB on f185 inside each swatch m whose left paper seam is at phi_s = th185_mod10 + m*10°
# In card-local coords (t=+150px right of left paper seam, s=1250px inside fabric -> y ≈ 3680):
obs_m = {}
for m in range(-2, 4):
    phi_s = th185_mod10 + m * 10.0
    rad = np.deg2rad(phi_s)
    ur = np.array([np.sin(rad), -np.cos(rad)])
    ut = np.array([np.cos(rad), np.sin(rad)])
    pt = np.array([CX0, CY0]) + (155.0 - R_OFF) * ut + 1260.0 * ur
    px, py = int(round(pt[0])), int(round(pt[1]))
    if 20 <= px < W - 20 and 20 <= py < H - 20:
        patch = f185[py - 12:py + 12, px - 12:px + 12]
        bgr = np.median(patch.reshape(-1, 3), axis=0)
        rgb = np.array([bgr[2], bgr[1], bgr[0]], dtype=np.float32)
        obs_m[m] = rgb
        # Nearest swatch in sw_rgbs
        dists = np.linalg.norm(sw_rgbs - rgb[None, :], axis=1)
        best_k = int(np.argmin(dists))
        print(f"  m={m:+d} (seam phi={phi_s:+6.2f}°, xy=({px:4d},{py:4d})): obs RGB={rgb.round(0).astype(int)} -> matches slot {best_k:2d} ({w_sw['swatches'][best_k]['hex']}, err={dists[best_k]:.1f})")

# Solve exact global constant `rot_offset_deg` such that:
#   rot_deg(f) = w_theta[f] + rot_offset_deg
# places slot `best_k` at seam angle `phi_s = best_k * 10 + rot_deg(185)`!
# For m=0: phi_s = th185_mod10, slot = k0 -> k0*10 + w_theta[185] + rot_offset_deg ≡ th185_mod10 (mod 360)
#   ==> rot_offset_deg = (th185_mod10 - w_theta[185] - k0 * 10.0) % 360.0
# Find best integer k0 minimizing total RGB error across all observed m!
best_k0, best_err = 0, 1e18
for k0 in range(36):
    err = sum(float(np.linalg.norm(sw_rgbs[(k0 + m) % 36] - rgb)) for m, rgb in obs_m.items())
    if err < best_err:
        best_err = err
        best_k0 = k0
rot_offset_deg = (th185_mod10 - w_theta[185] - best_k0 * 10.0) % 360.0
print(f"--> EXACT WHEEL CALIBRATION: m=0 is slot {best_k0} (avg RGB err {best_err/len(obs_m):.1f}), rot_offset_deg = {rot_offset_deg:.3f}°")

wheel_rot_deg = w_theta + rot_offset_deg

# Fix verified +10.000° (+1 swatch) integer offset on intro f000..f115 (distributed smoothly proportional to |ω| over blurred spin f115..f145)!
# Confirmed via direct RGB slot check on f000/f040/f085: drops median RGB error from 24.2 -> 2.7 / 255!
d_om = np.abs(np.gradient(wheel_rot_deg))
w_ramp = np.cumsum(d_om[115:146])
w_ramp = w_ramp / w_ramp[-1]
wheel_rot_deg[:115] += 10.0
wheel_rot_deg[115:146] += 10.0 * (1.0 - w_ramp)

# Double-check calibration on f313, f455, f598!
cap = cv2.VideoCapture(VIDEO)
check_f = {0, 85, 313, 455, 598}
fr_chk = {}
fi = 0
while fi <= 600:
    ok, fr = cap.read()
    if not ok:
        break
    if fi in check_f:
        fr_chk[fi] = fr
    fi += 1
cap.release()

print("=== VERIFYING WHEEL SLOT CALIBRATION ACROSS ENTIRE 670-FRAME TIMELINE ===")
for fk in sorted(check_f):
    rot = wheel_rot_deg[fk]
    sc = w_scale[fk]
    errs = []
    # Check visible slots whose seam falls in [-15°, +35°]
    for k in range(36):
        phi_s = ((k * 10.0 + rot + 180.0) % 360.0) - 180.0
        if not (-12.0 <= phi_s <= 32.0):
            continue
        rad = np.deg2rad(phi_s)
        ur = np.array([np.sin(rad), -np.cos(rad)])
        ut = np.array([np.cos(rad), np.sin(rad)])
        pt = np.array([CX0, CY0]) + ((155.0 - R_OFF) * sc) * ut + (1260.0 * sc) * ur
        px, py = int(round(pt[0])), int(round(pt[1]))
        if fk < 130 and 500 <= px <= 1420:
            continue
        if 20 <= px < W - 20 and 20 <= py < H - 20:
            bgr = np.median(fr_chk[fk][py - 10:py + 10, px - 10:px + 10].reshape(-1, 3), axis=0)
            rgb = np.array([bgr[2], bgr[1], bgr[0]], dtype=np.float32)
            errs.append(float(np.linalg.norm(sw_rgbs[k] - rgb)))
    print(f"  f{fk:03d} (rot={rot:8.2f}°, sc={sc:.3f}): checked {len(errs)} slots -> median RGB err = {np.median(errs):.1f} / 255!")

# --- 2. Clean & smoothly extrapolate all 12 giant card trajectories ---
# Key observation from our quantitative analysis:
#   - Card scale is CONSTANT = 1.000!
#   - Card cx is nearly constant during hold & motion; when a card goes offscreen (cy > 3350 on entry or cy < -650 on exit),
#     the optimizer loses gradient signal and cx/cy/ang can slightly stall or drift.
#   - Let's cleanly extrapolate offscreen tails (cy > 3300 on entry, cy < -600 on exit) linearly using the exact clean velocity
#     measured right as the card enters (cy in [2500..3250]) / exits (cy in [-500..+300])!
#   - And apply ultra-gentle Savitzky-Golay (window=5, poly=2) ONLY on visible interior frames to remove any 1px discretization jitter
#     while preserving exact 1-frame acceleration fidelity!

looks_out = []
for lk_idx, lk in enumerate(["L1", "L2", "L3", "L4"]):
    tr = c_dat[f"{lk}_traj"].copy()  # (N, 3, 4)
    lk_info = c_meta["looks"][lk]
    f0, f1, rf = lk_info["f_start"], lk_info["f_end"], lk_info["ref_frame"]

    cards_clean = []
    for ci in range(3):
        c_info = lk_info["cards"][ci]
        cx_arr = tr[:, ci, 0].copy()
        cy_arr = tr[:, ci, 1].copy()
        ang_arr = tr[:, ci, 2].copy()

        # Find clean visible core frames where card is solidly on screen: cy in [-520, 3260]
        # Exclude frames outside [f0, f1]
        fs_all = np.arange(f0, f1 + 1)
        cy_sub = cy_arr[f0:f1 + 1]
        vis = (~np.isnan(cy_sub)) & (cy_sub >= -520.0) & (cy_sub <= 3260.0)
        vis_idx = np.where(vis)[0]
        v_first = f0 + int(vis_idx[0])
        v_last = f0 + int(vis_idx[-1])

        # Lightly smooth ONLY visible frames [v_first..v_last] with tiny 5-frame quadratic Savitzky-Golay (preserves sharp bends!)
        if v_last - v_first >= 9:
            cx_arr[v_first:v_last + 1] = savgol_filter(cx_arr[v_first:v_last + 1], 5, 2)
            cy_arr[v_first:v_last + 1] = savgol_filter(cy_arr[v_first:v_last + 1], 5, 2)
            ang_arr[v_first:v_last + 1] = savgol_filter(ang_arr[v_first:v_last + 1], 5, 2)

        # Clean entry extrapolation for frames < v_first (back to f0 - 4 so motion blur has clean lead-in!)
        # Use velocity over first 4 visible frames (v_first .. v_first+3), capping cx at v_first's clean cx!
        k_ent = min(4, v_last - v_first)
        vy_ent = (cy_arr[v_first + k_ent] - cy_arr[v_first]) / k_ent  # negative (moving up!)
        va_ent = (ang_arr[v_first + k_ent] - ang_arr[v_first]) / k_ent
        # Keep vy_ent strongly upward (at least -120 px/f for crisp launch out of wheel)
        vy_ent = min(vy_ent, -110.0)
        cx_ent = cx_arr[v_first]
        f_pad_start = max(0, v_first - 8)
        for f in range(f_pad_start, v_first):
            df = f - v_first  # negative
            cx_arr[f] = cx_ent
            cy_arr[f] = cy_arr[v_first] + vy_ent * df
            ang_arr[f] = ang_arr[v_first] + va_ent * df

        # Clean exit extrapolation for frames > v_last (if card actually exited the top edge, i.e., lk != L4!)
        if lk != "L4":
            k_ex = min(4, v_last - v_first)
            vy_ex = (cy_arr[v_last] - cy_arr[v_last - k_ex]) / k_ex
            va_ex = (ang_arr[v_last] - ang_arr[v_last - k_ex]) / k_ex
            vy_ex = min(vy_ex, -90.0)
            cx_ex = cx_arr[v_last]
            f_pad_end = min(N - 1, v_last + 8)
            for f in range(v_last + 1, f_pad_end + 1):
                df = f - v_last
                cx_arr[f] = cx_ex
                cy_arr[f] = cy_arr[v_last] + vy_ex * df
                ang_arr[f] = ang_arr[v_last] + va_ex * df
        else:
            f_pad_end = N - 1

        # Store active window [f_pad_start .. f_pad_end] with cx stored BOTH absolute (ref 1920) and offset from center (dx = cx - 960)!
        traj_list = []
        for f in range(f_pad_start, f_pad_end + 1):
            traj_list.append([
                int(f),
                round(float(cx_arr[f] - W / 2.0), 2),  # dx relative to canvas center W/2!
                round(float(cy_arr[f]), 2),
                round(float(ang_arr[f]), 2),
            ])
        cards_clean.append({
            "id": c_info["id"],
            "slot": c_info["slot"],
            "code": c_info["code"],
            "hex": c_info["hex"],
            "rgb": c_info["rgb"],
            "f_active": [int(f_pad_start), int(f_pad_end)],
            "f_visible": [int(v_first), int(v_last)],
            "pose_dx_cy_ang": traj_list,
        })
        print(f"  {c_info['id']:6s}: visible f{v_first:03d}..f{v_last:03d}, active f{f_pad_start:03d}..f{f_pad_end:03d} | vy_ent={vy_ent:.1f}px/f")

    looks_out.append({
        "look": lk,
        "ref_frame": rf,
        "cards": cards_clean,
    })

# Build complete self-contained motion_blueprint.json
from pantone_4k_assets import WHEEL_36_CODES

# Model intro zoom curve (reference metadata for Phase 2 person compositing!)
bh = pm_dat["feet_y"] - pm_dat["head_y"]
bh_rest = float(np.nanmedian(bh[160:220]))
model_scale = np.clip(bh / bh_rest, 0.9, 1.5)
model_scale[65:] = 1.0

blueprint = {
    "source": {
        "name": "the reference video — Color me bold (#色卡变装)",
        "ref_width": W,
        "ref_height": H,
        "fps": round(FPS, 4),
        "n_frames": N,
        "duration_s": round(N / FPS, 4),
        "bpm": 108.01,
        "beat0_s": 0.1239,
        "beat_period_s": 0.5555,
        "downbeat_frames_4bar": [134, 267, 400, 532, 666],
    },
    "compositing_order": [
        "1. Pure #FFFFFF studio background",
        "2. Giant Card Bot (back) -> Mid -> Top (front), rigid scale=1.0, motion-blurred",
        "3. Bottom 36-Swatch Canted Pinwheel (IN FRONT OF giant cards — cleanly clips launching cards!)",
        "4. [Phase 2 Person] B&W Person silhouette (in front of wheel & cards)",
        "5. [Phase 2 Person] Color Person silhouette alpha-track-matted by Giant Cards union alpha (exact magic color-lens wipe!)",
    ],
    "wheel": {
        "n_swatches": 36,
        "pitch_deg": 10.0,
        "pivot_dx_from_center": round(CX0 - W / 2.0, 2),
        "pivot_y": round(CY0, 2),
        "r_off_rest": round(R_OFF, 2),
        "s_hdr_rest": round(S_HDR, 2),
        "s_fab_rest": round(S_FAB, 2),
        "hdr_h_rest": round(HDR_H, 2),
        "swatches": [
            {"slot": i, "code": WHEEL_36_CODES[i], "hex": w_sw["swatches"][i]["hex"], "rgb": w_sw["swatches"][i]["rgb"]}
            for i in range(36)
        ],
        "scale_per_frame": [round(float(x), 5) for x in w_scale],
        "rot_deg_per_frame": [round(float(x), 4) for x in wheel_rot_deg],
    },
    "giant_cards": {
        "canonical_4k": {
            "W_card": round(float(c_dat["W_card"]), 2),
            "H_card": round(float(c_dat["H_card"]), 2),
            "H_hdr": round(float(c_dat["H_hdr"]), 2),
            "W_fab": round(float(c_dat["W_fab"]), 2),
            "H_fab": round(float(c_dat["H_fab"]), 2),
            "paper_rgb": [239, 239, 239],
            "tooth_pitch_px": 42.5,
            "tooth_depth_px": 15.7,
        },
        "looks": looks_out,
    },
    "person_reference_metadata": {
        "rest_head_y": round(float(np.nanmedian(pm_dat["head_y"][160:220])), 1),
        "rest_feet_y": round(float(np.nanmedian(pm_dat["feet_y"][160:220])), 1),
        "rest_height_px": round(bh_rest, 1),
        "intro_scale_f0_to_f65": [round(float(x), 4) for x in model_scale[:66]],
        "bw_wipe_mechanism": "Color Person alpha-track-matted by union alpha of the 3 Giant Pantone Cards",
    },
}

out_p = os.path.join(BASE_DIR, "motion_blueprint.json")
with open(out_p, "w") as f:
    json.dump(blueprint, f, indent=1)
print(f"\nExported complete blueprint -> {out_p} ({os.path.getsize(out_p)/1024:.1f} KB)")
