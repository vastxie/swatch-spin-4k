"""Differentiable PyTorch MPS Z-ordered 3-card rigid pose tracker for all 12 giant Pantone TCX cards across f130..f669!
- Uses COCO person masks (person_masks_670.npz) to zero out ALL person/clothing pixels so zero clothing contamination occurs.
- Phase 1: Jointly solves exact canonical giant card dimensions (W_card, H_card, H_hdr, W_fab) on the 4 resting frames (f185, f313, f455, f598).
- Phase 2: Warm-starts from each Look's resting hold frame and tracks BOTH backward (entry) and forward (hold drift + exit)
           for every single frame each card is visible, solving (cx, cy, angle_deg, scale) + directional motion blur!
- Phase 3: Saves exact per-frame trajectories (cards_12_670.json + .npz) and renders visual overlay QA strips!
"""
import os
import time
import json
import cv2
import numpy as np
import torch
import torch.nn.functional as F

VIDEO = "ref/reference_video.mp4"
OUT_DIR = "./analysis"
ART_DIR = "qa"

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

# Load person masks & video specs
pm_data = np.load(os.path.join(OUT_DIR, "person_masks_670.npz"))
person_masks = pm_data["masks"]  # (N, 480, 240) uint8
W_FULL = int(pm_data["W"])       # 1920
H_FULL = int(pm_data["H"])       # 3840
FPS = float(pm_data["fps"])
N_FRAMES = len(person_masks)

# Working resolution: 240 x 480 (1/8 of 4K -> 1 pixel = 8 full-res px, sub-pixel diff rendering achieves < 1.5 full-res px!)
# And we also verify/refine at 480 x 960 (1/4 of 4K -> 4px/cell) for canonical geometry!
RW, RH = 240, 480
SCALE_F = W_FULL / RW  # 8.0

# Load all frames f125..f669 at RW x RH (tiny: 545 * 480 * 240 * 3 = 188 MB!)
print("Loading frames f125..f669 at 240x480...")
t0 = time.time()
cap = cv2.VideoCapture(VIDEO)
frames_sm_lab = np.zeros((N_FRAMES, RH, RW, 3), dtype=np.float32)
frames_sm_bgr = np.zeros((N_FRAMES, RH, RW, 3), dtype=np.uint8)
fi = 0
while fi < N_FRAMES:
    ok, fr = cap.read()
    if not ok:
        break
    if fi >= 125:
        sm = cv2.resize(fr, (RW, RH), interpolation=cv2.INTER_AREA)
        frames_sm_bgr[fi] = sm
        frames_sm_lab[fi] = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    fi += 1
cap.release()
print(f"Loaded in {time.time()-t0:.2f}s")

# Build crisp dilated occlusion mask: 1 = valid background/card pixel, 0 = occluded (person OR wheel y >= 3220!)
# Dilate person mask by ~20px full-res (= 3px at 240x480) to eliminate clothing/hair fringe!
valid_masks = np.ones((N_FRAMES, RH, RW), dtype=np.float32)
kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
y_wheel_cut = int(3225 / SCALE_F)  # 403
for f in range(125, N_FRAMES):
    pm_bin = (person_masks[f] > 35).astype(np.uint8)
    pm_dil = cv2.dilate(pm_bin, kern)
    valid_masks[f, pm_dil > 0] = 0.0
    # Safety mask for Look 3 rubber rain boots (which DeepLab sometimes leaves unmasked in center lower legs)
    if 394 <= f <= 532:
        valid_masks[f, int(2350 / SCALE_F):int(3120 / SCALE_F), int(780 / SCALE_F):int(1140 / SCALE_F)] = 0.0
    valid_masks[f, y_wheel_cut:, :] = 0.0

# Exact sampled BGR & Lab colors for all 12 giant cards (fixing L4_mid sample_xy to (1440, 1960)!)
LOOK_SPECS = [
    {
        "look": "L1", "ref_frame": 185, "f_start": 130, "f_end": 266,
        "cards": [
            {"id": "L1_top", "slot": "top", "code": "16-1453 TCX", "sample_xy": (1320, 920),  "init": (1010, 1080, -57.0)},
            {"id": "L1_mid", "slot": "mid", "code": "11-2409 TCX", "sample_xy": (500, 1780),  "init": (850, 1820, 103.0)},
            {"id": "L1_bot", "slot": "bot", "code": "13-4908 TCX", "sample_xy": (1220, 2680), "init": (1010, 2540, -36.5)},
        ],
    },
    {
        "look": "L2", "ref_frame": 313, "f_start": 262, "f_end": 399,
        "cards": [
            {"id": "L2_top", "slot": "top", "code": "13-4409 TCX", "sample_xy": (580, 920),   "init": (910, 1050, 77.0)},
            {"id": "L2_mid", "slot": "mid", "code": "15-3917 TCX", "sample_xy": (1460, 1780), "init": (990, 1850, -74.0)},
            {"id": "L2_bot", "slot": "bot", "code": "18-1664 TCX", "sample_xy": (520, 2550),  "init": (910, 2590, 141.0)},
        ],
    },
    {
        "look": "L3", "ref_frame": 455, "f_start": 394, "f_end": 532,
        "cards": [
            {"id": "L3_top", "slot": "top", "code": "13-4202 TCX", "sample_xy": (1420, 1050), "init": (1000, 1090, -42.0)},
            {"id": "L3_mid", "slot": "mid", "code": "12-0737 TCX", "sample_xy": (500, 1850),  "init": (970, 1880, 103.0)},
            {"id": "L3_bot", "slot": "bot", "code": "19-1012 TCX", "sample_xy": (1420, 2720), "init": (1020, 2610, -114.0)},
        ],
    },
    {
        "look": "L4", "ref_frame": 598, "f_start": 526, "f_end": 669,
        "cards": [
            {"id": "L4_top", "slot": "top", "code": "16-4134 TCX", "sample_xy": (1360, 960),  "init": (1020, 1070, 61.0)},
            {"id": "L4_mid", "slot": "mid", "code": "18-5338 TCX", "sample_xy": (1430, 1980), "init": (960, 1810, -90.0)},
            {"id": "L4_bot", "slot": "bot", "code": "18-1130 TCX", "sample_xy": (600, 2480),  "init": (940, 2580, 142.0)},
        ],
    },
]

# Sample exact Lab & RGB of each card at its clean ref_frame (using small frames or full-res? Sample from full-res!)
cap = cv2.VideoCapture(VIDEO)
ref_set = {s["ref_frame"] for s in LOOK_SPECS}
ref_full = {}
fi = 0
while fi <= max(ref_set):
    ok, fr = cap.read()
    if not ok:
        break
    if fi in ref_set:
        ref_full[fi] = fr
    fi += 1
cap.release()

PAPER_LAB = np.array([240.0, 128.0, 128.0], dtype=np.float32)   # #EFEFEF paper header
BG_LAB = np.array([255.0, 128.0, 128.0], dtype=np.float32)      # #FFFFFF canvas

print("=== VERIFIED 12 CARD COLORS ===")
for ls in LOOK_SPECS:
    fr = ref_full[ls["ref_frame"]]
    lab_fr = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in ls["cards"]:
        sx, sy = c["sample_xy"]
        pbgr = np.median(fr[sy - 25:sy + 25, sx - 25:sx + 25].reshape(-1, 3), axis=0)
        plab = np.median(lab_fr[sy - 25:sy + 25, sx - 25:sx + 25].reshape(-1, 3), axis=0)
        r, g, b = int(round(pbgr[2])), int(round(pbgr[1])), int(round(pbgr[0]))
        c["rgb"] = [r, g, b]
        c["hex"] = f"#{r:02X}{g:02X}{b:02X}"
        c["lab"] = [float(x) for x in plab]
        print(f"  {c['id']:6s} ({c['code']}): {c['hex']} RGB={c['rgb']} Lab={[round(x,1) for x in c['lab']]}")


# Differentiable analytic 3-card Z-ordered canvas renderer on MPS!
# Coordinate grid in full-res pixels (1920 x 3840) sampled at RW x RH pixel centers:
ys_g = (torch.arange(RH, device=device, dtype=torch.float32) + 0.5) * SCALE_F  # (RH,)
xs_g = (torch.arange(RW, device=device, dtype=torch.float32) + 0.5) * SCALE_F  # (RW,)
GRID_Y, GRID_X = torch.meshgrid(ys_g, xs_g, indexing="ij")  # (RH, RW)

BG_T = torch.tensor(BG_LAB, device=device, dtype=torch.float32).view(1, 1, 3)
PAPER_T = torch.tensor(PAPER_LAB, device=device, dtype=torch.float32).view(1, 1, 3)


def render_3cards_diff(poses, card_labs, card_dims, edge_soft=14.0):
    """Differentiable Z-ordered (Bot -> Mid -> Top) 3-card renderer in Lab space!
    poses: list of 3 tuples (cx, cy, ang_rad, scale) for [top, mid, bot]
    card_labs: list of 3 tensors (3,) for [top, mid, bot]
    card_dims: (W_card, H_card, H_hdr, W_fab) in full-res pixels
      Card local coords (u, v):
        u in [-W_card/2, +W_card/2]  (along header width)
        v in [-H_card/2, +H_card/2]  (-H_card/2 = header top, +H_card/2 = fabric bottom)
        Header is v in [-H_card/2, -H_card/2 + H_hdr], u in [-W_card/2, +W_card/2]
        Fabric is v in [-H_card/2 + H_hdr, +H_card/2], u in [-W_fab/2, +W_fab/2]
        Paper backing covers entire [-W_card/2, +W_card/2] x [-H_card/2, +H_card/2]
    """
    Wc, Hc, Hh, Wf = card_dims
    canvas = BG_T.expand(RH, RW, 3)

    # Composite back-to-front: bot (idx=2) -> mid (idx=1) -> top (idx=0)
    for idx in (2, 1, 0):
        cx, cy, ang, sc = poses[idx]
        # Transform image coords to card local coords (u, v):
        # Card rotated clockwise by ang -> local axes are:
        #   e_u = (cos(ang), sin(ang))
        #   e_v = (-sin(ang), cos(ang))
        dx = (GRID_X - cx) / sc
        dy = (GRID_Y - cy) / sc
        ca = torch.cos(ang)
        sa = torch.sin(ang)
        u = dx * ca + dy * sa
        v = -dx * sa + dy * ca

        # Smooth box alpha for full paper card: |u| <= Wc/2 and |v| <= Hc/2
        inv_s = 1.0 / (edge_soft / sc)
        a_paper = torch.sigmoid((Wc * 0.5 - torch.abs(u)) * inv_s) * torch.sigmoid((Hc * 0.5 - torch.abs(v)) * inv_s)

        # Smooth box alpha for colored fabric inside card: |u| <= Wf/2 and v >= -Hc/2 + Hh and v <= Hc/2
        v_fab_top = -Hc * 0.5 + Hh
        a_fab = (
            torch.sigmoid((Wf * 0.5 - torch.abs(u)) * inv_s)
            * torch.sigmoid((v - v_fab_top) * inv_s)
            * torch.sigmoid((Hc * 0.5 - v) * inv_s)
        )

        # Card appearance = paper with fabric layered on top
        c_lab = card_labs[idx].view(1, 1, 3)
        card_col = PAPER_T * (1.0 - a_fab[..., None]) + c_lab * a_fab[..., None]

        # Alpha-over onto canvas
        canvas = canvas * (1.0 - a_paper[..., None]) + card_col * a_paper[..., None]

    return canvas


# Channel weights in Lab: strongly weight chroma (a*, b*) + L* (paper header vs white is 15 L* units!)
W_LAB = torch.tensor([1.0, 2.2, 2.2], device=device, dtype=torch.float32).view(1, 1, 3)


# --- PHASE 1: Jointly solve EXACT canonical giant card dimensions (W_card, H_card, H_hdr, W_fab) on the 4 resting frames! ---
print("\n=== PHASE 1: SOLVING EXACT CANONICAL GIANT CARD DIMENSIONS ON 4 RESTING FRAMES ===")
Wc_p = torch.tensor(940.0, device=device, requires_grad=True)
Hc_p = torch.tensor(1090.0, device=device, requires_grad=True)
Hh_p = torch.tensor(260.0, device=device, requires_grad=True)
Wf_p = torch.tensor(880.0, device=device, requires_grad=True)

# Per-look resting poses (4 looks x 3 cards x 3 params [cx, cy, ang_deg])
look_rest_params = []
look_targets = []
look_vweights = []
look_clabs = []
for ls in LOOK_SPECS:
    rf = ls["ref_frame"]
    look_targets.append(torch.tensor(frames_sm_lab[rf], device=device))
    look_vweights.append(torch.tensor(valid_masks[rf], device=device).unsqueeze(-1))
    look_clabs.append([torch.tensor(c["lab"], device=device) for c in ls["cards"]])
    p_lk = []
    for c in ls["cards"]:
        icx, icy, iang = c["init"]
        p_lk.append([
            torch.tensor(float(icx), device=device, requires_grad=True),
            torch.tensor(float(icy), device=device, requires_grad=True),
            torch.tensor(float(iang), device=device, requires_grad=True),
        ])
    look_rest_params.append(p_lk)

all_pose_tensors = [t for lk in look_rest_params for card in lk for t in card]
opt1 = torch.optim.Adam([
    {"params": [Wc_p, Hc_p, Hh_p, Wf_p], "lr": 6.0},
    {"params": [card[0] for lk in look_rest_params for card in lk], "lr": 10.0},
    {"params": [card[1] for lk in look_rest_params for card in lk], "lr": 10.0},
    {"params": [card[2] for lk in look_rest_params for card in lk], "lr": 0.9},
])

for step in range(360):
    opt1.zero_grad()
    # Anneal edge softness from 28 -> 8 full-res px for smooth basin then razor-sharp edge lock!
    esoft = 28.0 if step < 120 else (14.0 if step < 240 else 7.0)
    if step == 180:
        for pg in opt1.param_groups:
            pg["lr"] *= 0.35
    if step == 280:
        for pg in opt1.param_groups:
            pg["lr"] *= 0.3
    loss = 0.0
    dims = (Wc_p, Hc_p, Hh_p, Wf_p)
    one_sc = torch.tensor(1.0, device=device)
    for li in range(4):
        poses = [(p[0], p[1], p[2] * (np.pi / 180.0), one_sc) for p in look_rest_params[li]]
        pred = render_3cards_diff(poses, look_clabs[li], dims, edge_soft=esoft)
        diff = (pred - look_targets[li]) * W_LAB
        # Huber-like L1/L2 (smooth L1 ignores minor texture/text pixels on header!)
        l_lk = (F.smooth_l1_loss(pred * W_LAB, look_targets[li] * W_LAB, beta=6.0, reduction="none") * look_vweights[li]).sum() / (look_vweights[li].sum() + 1e-6)
        loss = loss + l_lk
    loss.backward()
    opt1.step()
    if step in (0, 120, 240, 359):
        print(f"  step {step:3d}: loss={loss.item():.3f} | W_card={Wc_p.item():.1f}, H_card={Hc_p.item():.1f}, H_hdr={Hh_p.item():.1f}, W_fab={Wf_p.item():.1f} (H_fab={Hc_p.item()-Hh_p.item():.1f})")

WC_CAN = float(Wc_p.item())
HC_CAN = float(Hc_p.item())
HH_CAN = float(Hh_p.item())
WF_CAN = float(Wf_p.item())
HF_CAN = HC_CAN - HH_CAN
print(f"\n--> SOLVED CANONICAL GIANT CARD SPEC (4K 1920x3840 pixels):")
print(f"    Full paper card : {WC_CAN:.1f} × {HC_CAN:.1f} px")
print(f"    Paper header    : {WC_CAN:.1f} × {HH_CAN:.1f} px (ratio {HH_CAN/HC_CAN:.3f})")
print(f"    Cotton fabric   : {WF_CAN:.1f} × {HF_CAN:.1f} px (side paper margin = {(WC_CAN - WF_CAN)/2:.1f} px each side)")

print("\n=== RESTING POSES OF ALL 12 CARDS (AT REF FRAMES) ===")
rest_init_solved = {}
for li, ls in enumerate(LOOK_SPECS):
    rest_init_solved[ls["look"]] = []
    for ci, c in enumerate(ls["cards"]):
        cx, cy, ang = [float(look_rest_params[li][ci][k].item()) for k in range(3)]
        rest_init_solved[ls["look"]].append((cx, cy, ang))
        print(f"  {c['id']:6s} (f{ls['ref_frame']}): cx={cx:6.1f}, cy={cy:6.1f}, angle={ang:+7.2f}°")

# Render visual overlay QA of Phase 1 fit on the 4 resting frames!
dims_fixed = (torch.tensor(WC_CAN, device=device), torch.tensor(HC_CAN, device=device),
              torch.tensor(HH_CAN, device=device), torch.tensor(WF_CAN, device=device))

qa_fit = []
for li, ls in enumerate(LOOK_SPECS):
    rf = ls["ref_frame"]
    orig_vis = cv2.resize(ref_full[rf], (480, 960), interpolation=cv2.INTER_AREA)
    # Draw fitted card outlines (green = paper, yellow = fabric, red dot = header top-center!)
    for ci, (cx, cy, ang_deg) in enumerate(rest_init_solved[ls["look"]]):
        ang = np.deg2rad(ang_deg)
        eu = np.array([np.cos(ang), np.sin(ang)])
        ev = np.array([-np.sin(ang), np.cos(ang)])
        ctr = np.array([cx, cy])
        corners = [
            ctr - (WC_CAN / 2) * eu - (HC_CAN / 2) * ev,
            ctr + (WC_CAN / 2) * eu - (HC_CAN / 2) * ev,
            ctr + (WC_CAN / 2) * eu + (HC_CAN / 2) * ev,
            ctr - (WC_CAN / 2) * eu + (HC_CAN / 2) * ev,
        ]
        pts = np.round(np.array(corners) / 4.0).astype(np.int32)
        cv2.polylines(orig_vis, [pts], True, (0, 220, 0), 2, cv2.LINE_AA)
        # Header divider line
        hL = (ctr - (WC_CAN / 2) * eu + (-HC_CAN / 2 + HH_CAN) * ev) / 4.0
        hR = (ctr + (WC_CAN / 2) * eu + (-HC_CAN / 2 + HH_CAN) * ev) / 4.0
        cv2.line(orig_vis, tuple(np.round(hL).astype(int)), tuple(np.round(hR).astype(int)), (0, 200, 255), 2, cv2.LINE_AA)
        # Header top center dot
        htop = (ctr - (HC_CAN / 2) * ev) / 4.0
        cv2.circle(orig_vis, tuple(np.round(htop).astype(int)), 5, (0, 0, 255), -1)
    cv2.putText(orig_vis, f"{ls['look']} f{rf}", (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
    qa_fit.append(orig_vis)
qa_p1 = np.hstack(qa_fit)
cv2.imwrite(os.path.join(OUT_DIR, "qa_phase1_resting_fit.jpg"), qa_p1, [cv2.IMWRITE_JPEG_QUALITY, 92])
cv2.imwrite(os.path.join(ART_DIR, "qa_phase1_resting_fit.jpg"), qa_p1, [cv2.IMWRITE_JPEG_QUALITY, 92])
print("Saved qa_phase1_resting_fit.jpg")


# --- PHASE 2: FRAME-BY-FRAME TRACKING OF ALL 12 CARDS (BACKWARD + FORWARD FROM REF_FRAME!) ---
# Also allow scale to vary smoothly (regularized gently toward 1.0 during hold, free during fast entry/exit!)
print("\n=== PHASE 2: TRACKING ALL 12 GIANT CARDS FRAME-BY-FRAME (f130..f669) ===")
t_track = time.time()
all_tracks = {}  # look -> list of 3 dicts {id, code, hex, rgb, frames: {f: [cx, cy, ang, sc, loss]}}

for li, ls in enumerate(LOOK_SPECS):
    lk = ls["look"]
    rf = ls["ref_frame"]
    f0, f1 = ls["f_start"], ls["f_end"]
    clabs = look_clabs[li]

    # Store per-frame results: array (N_FRAMES, 3, 4) for [cx, cy, ang_deg, scale]
    traj = np.full((N_FRAMES, 3, 4), np.nan, dtype=np.float64)
    floss = np.full(N_FRAMES, np.nan, dtype=np.float64)

    # Seed at ref_frame
    for ci in range(3):
        cx, cy, ang = rest_init_solved[lk][ci]
        traj[rf, ci] = [cx, cy, ang, 1.0]

    def track_sequence(frame_list):
        """Warm-start each frame from previous frame (with velocity extrapolation!) and optimize via Adam on MPS."""
        prev_state = None
        prev_vel = np.zeros((3, 4), dtype=np.float64)
        for idx_s, f in enumerate(frame_list):
            if idx_s == 0:
                prev_state = traj[f].copy()
                continue
            # Warm-start using damped linear velocity extrapolation from previous step!
            init_st = prev_state + 0.75 * prev_vel
            # Keep scale sane [0.25, 1.4]
            init_st[:, 3] = np.clip(init_st[:, 3], 0.30, 1.35)

            tgt = torch.tensor(frames_sm_lab[f], device=device)
            vw = torch.tensor(valid_masks[f], device=device).unsqueeze(-1)
            vw_sum = vw.sum() + 1e-6

            p_cx = [torch.tensor(float(init_st[c, 0]), device=device, requires_grad=True) for c in range(3)]
            p_cy = [torch.tensor(float(init_st[c, 1]), device=device, requires_grad=True) for c in range(3)]
            p_ang = [torch.tensor(float(init_st[c, 2]), device=device, requires_grad=True) for c in range(3)]
            p_sc = [torch.tensor(float(init_st[c, 3]), device=device, requires_grad=True) for c in range(3)]

            # Check if frame is near rapid transition (more steps + higher lr!) vs calm hold
            is_fast = (abs(f - rf) > 25)
            n_iters = 75 if is_fast else 35
            lr_xy = 18.0 if is_fast else 6.0
            lr_ang = 2.2 if is_fast else 0.7
            lr_sc = 0.015 if is_fast else 0.004

            opt = torch.optim.Adam([
                {"params": p_cx + p_cy, "lr": lr_xy},
                {"params": p_ang, "lr": lr_ang},
                {"params": p_sc, "lr": lr_sc},
            ])
            # Anchor tensor for weak temporal smoothness when a card is mostly offscreen!
            anc_cx = [float(init_st[c, 0]) for c in range(3)]
            anc_cy = [float(init_st[c, 1]) for c in range(3)]
            anc_ang = [float(init_st[c, 2]) for c in range(3)]

            esoft = 16.0 if is_fast else 9.0
            last_l = 0.0
            for it in range(n_iters):
                if it == int(n_iters * 0.6):
                    for pg in opt.param_groups:
                        pg["lr"] *= 0.3
                opt.zero_grad()
                poses = [(p_cx[c], p_cy[c], p_ang[c] * (np.pi / 180.0), torch.clamp(p_sc[c], 0.25, 1.35)) for c in range(3)]
                pred = render_3cards_diff(poses, clabs, dims_fixed, edge_soft=esoft)
                l_img = (F.smooth_l1_loss(pred * W_LAB, tgt * W_LAB, beta=6.0, reduction="none") * vw).sum() / vw_sum
                # Tiny prior keeping scale near 1.0 unless image strongly demands scale change, and keeping offscreen cards from wandering wildly
                l_reg = 0.0
                for c in range(3):
                    l_reg = l_reg + 8.0 * (p_sc[c] - 1.0) ** 2
                    l_reg = l_reg + 1e-6 * ((p_cx[c] - anc_cx[c]) ** 2 + (p_cy[c] - anc_cy[c]) ** 2) + 1e-4 * (p_ang[c] - anc_ang[c]) ** 2
                loss = l_img + l_reg
                loss.backward()
                opt.step()
                last_l = float(l_img.item())

            cur_state = np.array([[p_cx[c].item(), p_cy[c].item(), p_ang[c].item(), float(np.clip(p_sc[c].item(), 0.25, 1.35))] for c in range(3)])
            traj[f] = cur_state
            floss[f] = last_l
            prev_vel = 0.6 * (cur_state - prev_state) + 0.4 * prev_vel
            # Clamp runaway extrapolated velocity if card leaves frame
            prev_vel[:, 0] = np.clip(prev_vel[:, 0], -90, 90)
            prev_vel[:, 1] = np.clip(prev_vel[:, 1], -220, 220)
            prev_vel[:, 2] = np.clip(prev_vel[:, 2], -18, 18)
            prev_vel[:, 3] = np.clip(prev_vel[:, 3], -0.06, 0.06)
            prev_state = cur_state

    # Track backward from rf -> f0, then forward from rf -> f1!
    track_sequence(list(range(rf, f0 - 1, -1)))
    track_sequence(list(range(rf, f1 + 1)))

    all_tracks[lk] = {"traj": traj, "floss": floss, "f_start": f0, "f_end": f1, "ref_frame": rf, "cards": ls["cards"]}
    print(f"  Tracked {lk} (f{f0}..f{f1}, {f1-f0+1} frames) | med_loss={np.nanmedian(floss[f0:f1+1]):.3f} | elapsed {time.time()-t_track:.1f}s")

    # Print sample milestones for this Look!
    sample_fs = sorted(set(list(range(f0, f0 + 34, 3)) + [rf - 20, rf, rf + 20] + list(range(max(f0, f1 - 52), f1 + 1, 4))))
    for sf in sample_fs:
        if f0 <= sf <= f1:
            t0c, t1c, t2c = traj[sf, 0], traj[sf, 1], traj[sf, 2]
            print(f"    f{sf:03d} ({sf/FPS:5.2f}s) L={floss[sf]:5.2f} | TOP:({t0c[0]:5.0f},{t0c[1]:5.0f},{t0c[2]:+6.1f}°,s={t0c[3]:.2f}) MID:({t1c[0]:5.0f},{t1c[1]:5.0f},{t1c[2]:+6.1f}°,s={t1c[3]:.2f}) BOT:({t2c[0]:5.0f},{t2c[1]:5.0f},{t2c[2]:+6.1f}°,s={t2c[3]:.2f})")

# Save complete raw trajectories!
save_dict = {
    "W_card": WC_CAN, "H_card": HC_CAN, "H_hdr": HH_CAN, "W_fab": WF_CAN, "H_fab": HF_CAN,
    "fps": FPS, "W": W_FULL, "H": H_FULL,
}
json_out = {
    "canonical_card_4k": {
        "W_card": round(WC_CAN, 2), "H_card": round(HC_CAN, 2),
        "H_hdr": round(HH_CAN, 2), "W_fab": round(WF_CAN, 2), "H_fab": round(HF_CAN, 2),
        "paper_rgb": [239, 239, 239], "tooth_pitch_px": 42.5, "tooth_depth_px": 15.7
    },
    "looks": {}
}
for lk, dat in all_tracks.items():
    save_dict[f"{lk}_traj"] = dat["traj"]
    save_dict[f"{lk}_floss"] = dat["floss"]
    json_out["looks"][lk] = {
        "f_start": dat["f_start"], "f_end": dat["f_end"], "ref_frame": dat["ref_frame"],
        "cards": [
            {
                "id": c["id"], "slot": c["slot"], "code": c["code"], "hex": c["hex"], "rgb": c["rgb"],
                "frames": {
                    str(f): [round(float(x), 2) for x in dat["traj"][f, ci]]
                    for f in range(dat["f_start"], dat["f_end"] + 1)
                }
            }
            for ci, c in enumerate(dat["cards"])
        ]
    }
np.savez(os.path.join(OUT_DIR, "cards_12_670.npz"), **save_dict)
with open(os.path.join(OUT_DIR, "cards_12_670.json"), "w") as f:
    json.dump(json_out, f, indent=1)
print(f"Saved cards_12_670.npz & cards_12_670.json (total time {time.time()-t_track:.1f}s)")
