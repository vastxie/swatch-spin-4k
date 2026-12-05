"""Measure exact B&W <-> Color vertical/diagonal wipe timing & slope inside the person silhouette across all 670 frames!"""
import os
import json
import cv2
import numpy as np

VIDEO = "ref/reference_video.mp4"
OUT_DIR = "./analysis"

pm = np.load(os.path.join(OUT_DIR, "person_masks_670.npz"))
masks = pm["masks"]  # (670, 480, 240)
W_FULL = int(pm["W"])
H_FULL = int(pm["H"])
FPS = float(pm["fps"])
N = len(masks)

# Sample mean HSV saturation of person pixels in 32 vertical bands from y=640..3080 (full-res)
N_BANDS = 32
y_edges = np.linspace(640, 3080, N_BANDS + 1)
sat_grid = np.full((N, N_BANDS), np.nan, dtype=np.float32)
sat_mean_person = np.zeros(N, dtype=np.float32)

cap = cv2.VideoCapture(VIDEO)
fi = 0
while fi < N:
    ok, fr = cap.read()
    if not ok:
        break
    sm = cv2.resize(fr, (240, 480), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1].astype(np.float32)
    m_p = masks[fi] > 160
    if m_p.sum() > 100:
        sat_mean_person[fi] = float(np.mean(S[m_p]))
        for bi in range(N_BANDS):
            y0 = int(y_edges[bi] / 8.0)
            y1 = int(y_edges[bi + 1] / 8.0)
            mb = m_p[y0:y1, :]
            if mb.sum() >= 15:
                sat_grid[fi, bi] = float(np.mean(S[y0:y1, :][mb]))
    fi += 1
cap.release()

# For each transition wipe window, find the exact y_wipe(f) boundary where person transitions between B&W (S < 9) and Color (S > 18)!
print("=== PERSON COLOR <-> B&W WIPE TIMING (mean person S & wipe frontier y) ===")
windows = [
    ("INTRO B&W -> L1 COLOR", range(128, 156)),
    ("L1 COLOR -> B&W EXIT",  range(218, 260)),
    ("TR1 B&W -> L2 COLOR",   range(262, 286)),
    ("L2 COLOR -> B&W EXIT",  range(352, 396)),
    ("TR2 B&W -> L3 COLOR",   range(396, 420)),
    ("L3 COLOR -> B&W EXIT",  range(488, 530)),
    ("TR3 B&W -> L4 COLOR",   range(528, 554)),
]
wipe_summary = {}
for title, rng in windows:
    print(f"\n--- {title} ---")
    pts = []
    for f in rng:
        row = sat_grid[f]
        # Colored bands: S > 16.0 (pure B&W has S < 3..5!)
        is_col = row > 14.0
        n_col = int(np.sum(is_col))
        # Find boundary y between colored and B&W bands
        if "-> L" in title:
            # Color rising from bottom UP: highest colored band
            idx = np.where(is_col)[0]
            y_front = float(y_edges[idx[0]]) if len(idx) > 0 else 3080.0
        else:
            # B&W rising from bottom UP: lowest colored band
            idx = np.where(is_col)[0]
            y_front = float(y_edges[idx[-1] + 1]) if len(idx) > 0 else 640.0
        pts.append((f, float(sat_mean_person[f]), n_col, y_front))
        if f % 2 == 0:
            bar = "".join("#" if c else "." for c in is_col)
            print(f"  f{f:03d} ({f/FPS:5.2f}s): S_avg={sat_mean_person[f]:5.1f}  y_front={y_front:6.0f}px  [top->{bar}<-bot]")
    wipe_summary[title] = pts

np.savez(os.path.join(OUT_DIR, "wipe_timing_670.npz"), sat_grid=sat_grid, sat_mean_person=sat_mean_person, y_edges=y_edges, fps=FPS)
print("\nSaved analysis/wipe_timing_670.npz")
