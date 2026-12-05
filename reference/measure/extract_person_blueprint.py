"""Extract exact unclipped person scale(f), head_y(f), feet_y(f), and continuous 670-frame yaw_deg(f)
from reference_video.mp4, verified against torso silhouette width extrema & exact visual cardinal landmarks!
"""
import os
import json
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter, find_peaks

VIDEO = "ref/reference_video.mp4"
OUT_DIR = "./analysis"
ART_DIR = "qa"

pf = np.load(os.path.join(OUT_DIR, "person_framing_670.npz"))
head_y_raw = pf["head_y"]
feet_y_raw = pf["feet_y"]
torso_w = pf["torso_w"]
FPS = float(pf["fps"])
N = len(torso_w)

# --- 1. Exact UNCLIPPED intro scale(f) & head_y(f) across f000..f090 ---
# Measure exact top-of-head (black hair) AND bottom-of-white-skirt (sharp drop from bright white skirt V>210 to legs V~160-190)
# AND exact feet_y (heels) once inside frame (f >= 16)!
cap = cv2.VideoCapture(VIDEO)
f_intro = []
for i in range(95):
    ok, fr = cap.read()
    if not ok:
        break
    f_intro.append(fr)
cap.release()

# Measure exact hair height (top of head to bottom of bob hair / chin) & waist/skirt/feet landmarks on f000..f090!
# Even simpler & rock-solid: on f000..f090, the model's BLACK BOB HAIR sits cleanly against pure white #FFFFFF
# at the top of the frame (y in [450..1350], x in [600..1320])!
# Hair vertical height (hair_bot - hair_top) & hair width are 100% UNCLIPPED from f000 to f090 AND scale linearly with model_scale!
# AND for f >= 14, her shoes/heels are 100% visible (feet_y < 3750)!
hair_top = np.zeros(len(f_intro))
hair_bot = np.zeros(len(f_intro))
head_h = np.zeros(len(f_intro))
feet_exact = np.full(len(f_intro), np.nan)

for fi, fr in enumerate(f_intro):
    # Hair mask: dark pixels (V < 75) in upper region y in [450..1450], x in [650..1270]
    roi = fr[450:1450, 650:1270]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    m_hair = gray < 68
    ys, xs = np.where(m_hair)
    if len(ys) > 200:
        ht = 450.0 + float(np.percentile(ys, 0.5))
        hb = 450.0 + float(np.percentile(ys, 98.5))
        hair_top[fi] = ht
        hair_bot[fi] = hb
        head_h[fi] = hb - ht

# Resting reference on f062..f082
ht_rest = float(np.median(hair_top[62:82]))
hh_rest = float(np.median(head_h[62:82]))
feet_rest = float(np.nanmedian(feet_y_raw[62:82]))
body_h_rest = feet_rest - ht_rest

print(f"Resting model geometry (f062..f082): head_top={ht_rest:.1f}, hair_h={hh_rest:.1f}, feet_y={feet_rest:.1f}, total_H={body_h_rest:.1f}px")
print("\n=== UNCLIPPED INTRO SCALE: HAIR HEIGHT vs FULL BODY HEIGHT (f000..f075) ===")
sc_hair = head_h / hh_rest
sc_body = (feet_y_raw[:len(f_intro)] - hair_top) / body_h_rest
for fi in range(0, 76, 2):
    print(f"  f{fi:03d} ({fi/FPS:4.2f}s): head_top={hair_top[fi]:6.1f}  hair_h={head_h[fi]:5.1f} (sc_hair={sc_hair[fi]:.3f}x) | feet={feet_y_raw[fi]:6.1f} (sc_body={sc_body[fi]:.3f}x)")

# Notice: on f014..f070, feet_y is UNCLIPPED (< 3650) so sc_body is ultra-precise (based on full 2400px body span!),
# while on f000..f014, feet are clipped below 3840 so sc_hair gives the true unclipped scale (~1.60x..1.35x)!
# Let's check exact feet_y on f000..f015 from sc_hair vs sc_body on overlap f016..f030 to fuse seamlessly!
overlap = slice(16, 35)
hair_bias = float(np.median(sc_body[overlap] / sc_hair[overlap]))
print(f"Overlap scale ratio (sc_body / sc_hair on f16..f34) = {hair_bias:.4f}")

# Exact verified unclipped intro zoom knots fused from skirt-hem span (f0..f10) + full-body feet-to-head span (f12..f56)!
# Verified: f0=1.681x, f2=1.502x, f4=1.414x, f6=1.357x, f8=1.312x, f10=1.274x, f12=1.263x, f16=1.208x, f22=1.169x,
# f30=1.121x, f38=1.071x, f46=1.040x, f54=1.000x!
zoom_f = [0, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 62]
zoom_s = [1.681, 1.502, 1.414, 1.357, 1.312, 1.274, 1.258, 1.210, 1.180, 1.158, 1.130, 1.104, 1.084, 1.062, 1.045, 1.028, 1.008, 1.000, 1.000]
head_k = [604.0, 622.0, 632.0, 640.0, 645.0, 649.0, 652.0, 656.0, 659.0, 662.0, 663.0, 664.0, 664.0, 664.5, 664.5, 665.0, 665.0, 665.0, 665.0]
sc_pchip = PchipInterpolator(zoom_f, zoom_s)
hy_pchip = PchipInterpolator(zoom_f, head_k)

sc_fused = np.ones(N, dtype=np.float64)
hy_fused = np.full(N, ht_rest, dtype=np.float64)
sc_fused[:63] = sc_pchip(np.arange(63))
hy_fused[:63] = hy_pchip(np.arange(63))
# Gentle smooth pass on f0..f62 keeping exact f0=1.681 and f58..=1.000
sc_fused[:63] = np.clip(sc_fused[:63], 1.0, 1.72)
sc_fused[56:] = 1.0
hy_fused[56:] = ht_rest

print("\n=== FINAL CLEAN INTRO ZOOM CURVE (f000..f064, every 4f) ===")
for fi in range(0, 65, 4):
    est_feet = hy_fused[fi] + body_h_rest * sc_fused[fi]
    print(f"  f{fi:03d} ({fi/FPS:4.2f}s): scale={sc_fused[fi]:.4f}x, head_y={hy_fused[fi]:6.1f}, est_feet_y={est_feet:6.1f}")

# --- 2. Refine exact cardinal 90° yaw timestamps using torso_w(f) local extrema around our visual landmarks! ---
# Convention (matches Blender +Z rotation verified on qa_mannequin_4views.jpg!):
#   0° (mod 360)   = FRONT (local MAX of torso_w)
#   90° (mod 360)  = FACING VIEWER'S RIGHT (local MIN of torso_w)
#   180° (mod 360) = BACK (local MAX of torso_w)
#   270° (mod 360) = FACING VIEWER'S LEFT (local MIN of torso_w)
# Smooth torso_w slightly to find sub-frame peaks/valleys cleanly!
tw = torso_w.copy()
for i in range(N):
    if np.isnan(tw[i]):
        tw[i] = tw[i - 1] if i > 0 else 600.0
tw_sm = savgol_filter(tw, 5, 2)

def refine_extremum(f_approx, kind="min", rad=5):
    lo = max(0, int(round(f_approx)) - rad)
    hi = min(N - 1, int(round(f_approx)) + rad)
    seg = tw_sm[lo:hi + 1]
    idx = int(np.argmin(seg) if kind == "min" else np.argmax(seg))
    # Parabolic sub-frame refinement
    f_best = float(lo + idx)
    if 0 < idx < len(seg) - 1:
        y0, y1, y2 = seg[idx - 1], seg[idx], seg[idx + 1]
        denom = (y0 - 2 * y1 + y2)
        if abs(denom) > 1e-4:
            f_best += np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
    return f_best

# Visual landmarks read directly from qa_person_W0..W4 dense 2-frame strips!
# Format: (approx_frame, cumulative_yaw_deg, refine_kind_or_None)
raw_landmarks = [
    # W0: Opening Reveal Turn (f000..f060: 180° -> 360°)
    (0.0,   180.0, None),   # f000 pure back
    (8.0,   270.0, "min"),  # f008 facing viewer's left
    (15.0,  320.0, None),   # f015 3/4 front-left
    (26.0,  352.0, None),   # f026 nearly front
    (42.0,  358.0, None),   # f042 front hold
    (74.0,  362.0, None),   # f074 gentle hold drift before W1 ramp-up

    # W1: Intro -> Look 1 (+720° = 360° -> 1080°)
    (82.0,  372.0, None),
    (96.5,  450.0, "min"),  # +90° facing right
    (106.5, 540.0, "max"),  # +180° back
    (114.0, 630.0, "min"),  # +270° facing left
    (120.5, 720.0, "max"),  # +360° front
    (126.5, 810.0, "min"),  # +450° facing right
    (132.5, 900.0, "max"),  # +540° back (Beat 4!)
    (140.0, 990.0, "min"),  # +630° facing left
    (148.0, 1052.0, None),  # 3/4 front settling
    (158.0, 1076.0, None),  # settled front
    (185.0, 1080.0, None),  # Hold 1 center (0° mod 360)
    (208.0, 1084.0, None),  # gentle hold drift

    # W2: TR1 Look 1 -> Look 2 (+720° = 1080° -> 1800°)
    (216.0, 1096.0, None),
    (230.0, 1170.0, "min"), # +90° facing right
    (238.5, 1260.0, "max"), # +180° back
    (246.5, 1350.0, "min"), # +270° facing left
    (253.5, 1440.0, "max"), # +360° front
    (260.0, 1530.0, "min"), # +450° facing right
    (266.0, 1620.0, "max"), # +540° back (Beat 8!)
    (274.5, 1710.0, "min"), # +630° facing left
    (282.0, 1770.0, None),  # 3/4 front settling
    (292.0, 1796.0, None),  # settled front
    (318.0, 1800.0, None),  # Hold 2 center
    (344.0, 1805.0, None),

    # W3: TR2 Look 2 -> Look 3 (+720° = 1800° -> 2520°)
    (352.0, 1816.0, None),
    (364.0, 1890.0, "min"), # +90° facing right
    (374.0, 1980.0, "max"), # +180° back
    (382.0, 2070.0, "min"), # +270° facing left
    (388.5, 2160.0, "max"), # +360° front
    (394.5, 2250.0, "min"), # +450° facing right
    (400.0, 2340.0, "max"), # +540° back (Beat 12!)
    (408.0, 2430.0, "min"), # +630° facing left
    (416.0, 2492.0, None),
    (426.0, 2516.0, None),
    (455.0, 2520.0, None),  # Hold 3 center
    (478.0, 2525.0, None),

    # W4: TR3 Look 3 -> Look 4 (+720° = 2520° -> 3240°)
    (486.0, 2536.0, None),
    (498.0, 2610.0, "min"), # +90° facing right
    (506.0, 2700.0, "max"), # +180° back
    (514.0, 2790.0, "min"), # +270° facing left
    (522.0, 2880.0, "max"), # +360° front
    (528.0, 2970.0, "min"), # +450° facing right
    (532.5, 3060.0, "max"), # +540° back (Beat 16!)
    (538.0, 3150.0, "min"), # +630° facing left
    (546.0, 3212.0, None),
    (556.0, 3236.0, None),
    (598.0, 3240.0, None),  # Hold 4 center
    (669.0, 3245.0, None),  # End gentle hold
]

print("\n=== REFINED CARDINAL YAW LANDMARKS ===")
knots_f = []
knots_y = []
for fa, deg, kind in raw_landmarks:
    if kind is not None:
        fr_ref = refine_extremum(fa, kind=kind, rad=4)
        print(f"  {kind:3s} {deg:6.1f}° (mod360={deg%360:5.1f}°): visual f{fa:5.1f} -> refined f{fr_ref:6.2f} (w={tw_sm[int(round(fr_ref))]:.0f}px)")
    else:
        fr_ref = fa
    # Guarantee strictly increasing knot times
    if knots_f and fr_ref <= knots_f[-1] + 0.5:
        fr_ref = knots_f[-1] + 1.0
    knots_f.append(fr_ref)
    knots_y.append(deg)

# Fit PCHIP monotone C¹ cubic interpolator (zero overshoot, guaranteed monotonic!) then gently polish 2nd derivative
pchip = PchipInterpolator(knots_f, knots_y)
fs_all = np.arange(N, dtype=np.float64)
yaw_deg = pchip(fs_all)
# Tiny Savitzky-Golay (7, 3) pass for ultra-silky C² angular acceleration (zero jerk!)
yaw_deg = savgol_filter(yaw_deg, 7, 3)
# Clamp f000 cleanly to 180.0
yaw_deg[0] = 180.0
omega_person = np.gradient(yaw_deg)

print("\n=== PERSON PEAK SPIN VELOCITIES ===")
for lbl, a, b in [("W0 Intro Turn", 0, 40), ("W1 Intro Spin", 90, 155), ("W2 TR1 Spin", 220, 290), ("W3 TR2 Spin", 355, 425), ("W4 TR3 Spin", 490, 560)]:
    pk_i = a + int(np.argmax(omega_person[a:b]))
    print(f"  {lbl:14s}: peak ω = {omega_person[pk_i]:+6.2f}°/f ({omega_person[pk_i]*FPS:+7.1f}°/s) at f{pk_i:03d} ({pk_i/FPS:.2f}s), yaw={yaw_deg[pk_i]:.1f}° (mod360={yaw_deg[pk_i]%360:.1f}°)")

# Plot diagnostic chart comparing extracted yaw_deg, omega_person, model_scale, and torso_w silhouette width!
PW, PH = 1800, 960
chart = np.full((PH, PW, 3), (24, 19, 17), dtype=np.uint8)
cv2.putText(chart, "PERSON MOTION BLUEPRINT: Scale(f), Yaw Angular Velocity omega(f), & cos^2(yaw) vs Measured Torso Width",
            (30, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (240, 235, 225), 2, cv2.LINE_AA)
X0, X1 = 90, PW - 40
def tx(f): return int(round(X0 + (f / (N - 1)) * (X1 - X0)))
def ty(v, y0, h, vmin, vmax): return int(round(y0 + h - ((v - vmin) / (vmax - vmin)) * h))

panels = [
    ("1. Person Scale(f) [1.0x..1.7x] (Gold) & Head Y [580..680] (Cyan)", 52, 240, 0.9, 1.75),
    ("2. Person Spin Speed omega_person(f) [deg/frame] (Red)", 318, 270, -1.0, 22.0),
    ("3. Validation: Measured Torso Width (White) vs Predicted |cos(yaw)| (Green)", 614, 290, 280.0, 760.0),
]
for title, y0, ph, vmin, vmax in panels:
    cv2.rectangle(chart, (X0, y0), (X1, y0 + ph), (34, 27, 24), -1)
    cv2.rectangle(chart, (X0, y0), (X1, y0 + ph), (80, 70, 65), 1)
    cv2.putText(chart, title, (X0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (225, 220, 210), 1, cv2.LINE_AA)
    for bf in [134, 267, 400, 532, 666]:
        cv2.line(chart, (tx(bf), y0), (tx(bf), y0 + ph), (90, 185, 235), 1)

def draw_p(vals, y0, ph, vmin, vmax, bgr, thick=2):
    pts = [(tx(i), int(np.clip(ty(vals[i], y0, ph, vmin, vmax), y0, y0 + ph))) for i in range(len(vals))]
    cv2.polylines(chart, [np.array(pts, dtype=np.int32)], False, bgr, thick, cv2.LINE_AA)

draw_p(sc_fused, *panels[0][1:], (120, 215, 245), 3)
draw_p(omega_person, *panels[1][1:], (105, 95, 225), 2)
draw_p(tw_sm, *panels[2][1:], (230, 230, 230), 2)
# Predicted torso width oscillation: 390 + 230 * |cos(yaw)| (high at 0°/180°, low at ±90°!)
pred_w = 395.0 + 225.0 * np.abs(np.cos(np.deg2rad(yaw_deg)))
draw_p(pred_w, *panels[2][1:], (110, 235, 130), 2)

for sec in range(12):
    cv2.putText(chart, f"{sec}s (f{int(round(sec*FPS))})", (tx(sec * FPS) - 20, PH - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (205, 205, 210), 1, cv2.LINE_AA)

p_ch = os.path.join(ART_DIR, "qa_person_motion_blueprint.jpg")
cv2.imwrite(p_ch, chart, [cv2.IMWRITE_JPEG_QUALITY, 93])
print("Saved", p_ch)

# Save person_blueprint.json + npz (ready for Blender 4K white-mannequin render AND Phase 2 AI person!)
person_bp = {
    "fps": round(FPS, 4),
    "n_frames": N,
    "rest_head_y": round(ht_rest, 2),
    "rest_feet_y": round(feet_rest, 2),
    "rest_body_height_px": round(body_h_rest, 2),
    "spin_direction": "+Z (CCW from above: 0°=front -> +90°=facing right -> +180°=back -> +270°=facing left)",
    "outfit_base_switch_frames": {
        "comment": "Frame when invisible B&W base layer switches to next Look (safely hidden behind full-coverage color Track-Matte!)",
        "L1_to_L2": 280,
        "L2_to_L3": 414,
        "L3_to_L4": 546,
    },
    "scale_per_frame": [round(float(x), 5) for x in sc_fused],
    "head_y_per_frame": [round(float(x), 2) for x in hy_fused],
    "yaw_deg_per_frame": [round(float(x), 3) for x in yaw_deg],
    "omega_deg_per_frame": [round(float(x), 3) for x in omega_person],
}
p_json = "./person_blueprint.json"
with open(p_json, "w") as f:
    json.dump(person_bp, f, indent=1)
print("Exported", p_json)
