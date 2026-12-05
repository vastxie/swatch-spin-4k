#!/usr/bin/env python3
"""Forensic 60fps Frame-by-Frame Motion & Geometry Extractor for the reference video 'Color me bold'."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import butter, filtfilt

PROJ = Path(".")
REF_MP4 = PROJ / "ref" / "reference_video.mp4"
OUT_DIR = PROJ / "analysis"
ART_DIR = Path("qa")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(REF_MP4))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_small = []  # 480x960 (1/4 scale = exact 4x downscale)
    SW, SH = W // 4, H // 4
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        frames_small.append(cv2.resize(rgb, (SW, SH), interpolation=cv2.INTER_AREA))
    cap.release()
    N = len(frames_small)
    print(f"Loaded {N} frames ({W}x{H} @ {fps:.3f}fps, analysis res={SW}x{SH})", flush=True)

    # 1. Build 48-frame (6x8) full timeline contact sheet
    idxs = np.linspace(0, N - 1, 48).round().astype(int)
    tw, th = 180, 360
    sheet = Image.new("RGB", (8 * (tw + 4) + 12, 6 * (th + 24) + 12), (18, 18, 22))
    dr = ImageDraw.Draw(sheet)
    for k, fi in enumerate(idxs):
        r, c = divmod(k, 8)
        ox = 8 + c * (tw + 4)
        oy = 8 + r * (th + 24)
        sheet.paste(Image.fromarray(frames_small[fi]).resize((tw, th), Image.Resampling.LANCZOS), (ox, oy + 18))
        dr.text((ox + 4, oy + 2), f"f{fi:03d} ({fi/fps:.2f}s)", fill=(255, 225, 95))
    p_ov = ART_DIR / "qa_orig_timeline_48.jpg"
    sheet.save(p_ov, quality=88)
    sheet.save(OUT_DIR / "qa_orig_timeline_48.jpg", quality=88)
    print(f"Saved 48-frame overview -> {p_ov}", flush=True)

    # 2. Audio analysis (exact BPM + strongest transients)
    sr = 48000
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(REF_MP4), "-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1"])
    y = np.frombuffer(raw, dtype=np.float32)
    hop = int(round(sr / fps))
    n_ah = min(N, len(y) // hop)
    a_rms = np.array([float(np.sqrt(np.mean(y[i*hop:(i+1)*hop]**2))) for i in range(n_ah)])
    b_lo, a_lo = butter(3, [45/(sr/2), 170/(sr/2)], btype="band")
    y_lo = filtfilt(b_lo, a_lo, y)
    h10 = sr // 100
    nf10 = len(y) // h10
    env_lo = np.sqrt(np.mean(y_lo[:nf10*h10].reshape(nf10, h10)**2, axis=1))
    env_all = np.sqrt(np.mean(y[:nf10*h10].reshape(nf10, h10)**2, axis=1))
    odf = np.maximum(0.0, np.diff(env_lo, prepend=env_lo[0]))
    odf_a = np.maximum(0.0, np.diff(env_all, prepend=env_all[0]))
    comb = 0.6 * (odf / (odf.max() + 1e-9)) + 0.4 * (odf_a / (odf_a.max() + 1e-9))
    ac = np.correlate(comb, comb, mode="full")[len(comb)-1:]
    lags = np.arange(38, 66)
    bl = lags[int(np.argmax(ac[lags]))]
    best_sc, best_p, best_off = -1.0, 0.5, 0.0
    dur = len(y) / sr
    for p in np.linspace((bl-1.5)*0.01, (bl+1.5)*0.01, 301):
        for off in np.linspace(0, p, int(p/0.004)+1, endpoint=False):
            bi = np.round((off + np.arange(int((dur-off)/p))*p) / 0.01).astype(int)
            bi = bi[bi < len(comb)]
            sc = float(comb[bi].mean())
            if sc > best_sc:
                best_sc, best_p, best_off = sc, p, off
    print(f"Audio: dur={dur:.3f}s | BPM={60.0/best_p:.2f} | beat_p={best_p:.4f}s | beat0={best_off:.4f}s", flush=True)

    # 3. Frame-by-frame structural detectors on 480x960 (multiply x4 for 1920x3840)
    wheel_edge_y = np.zeros(N, dtype=np.float32)
    wheel_center_y = np.zeros(N, dtype=np.float32)
    model_head_y = np.zeros(N, dtype=np.float32)
    card_chroma_area = np.zeros(N, dtype=np.float32)
    frame_diff = np.zeros(N, dtype=np.float32)

    for fi, rgb in enumerate(frames_small):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[..., 1]
        val = hsv[..., 2]
        colored = (sat > 30) & (val > 35)

        edge_cols = np.concatenate([colored[:, 5:35], colored[:, SW-35:SW-5]], axis=1)
        ys_edge = np.where(edge_cols.any(axis=1))[0]
        ys_edge = ys_edge[ys_edge > 400]
        wheel_edge_y[fi] = float(ys_edge.min()) * 4.0 if len(ys_edge) else float(H)

        mid_col = colored[480:, SW//2 - 40 : SW//2 + 40]
        ys_mid = np.where(mid_col.any(axis=1))[0]
        wheel_center_y[fi] = float(480 + ys_mid.min()) * 4.0 if len(ys_mid) else float(H)

        dark_hair = (val[20:420, 170:310] < 110) & (sat[20:420, 170:310] < 90)
        ys_h = np.where(dark_hair.any(axis=1))[0]
        model_head_y[fi] = float(20 + ys_h.min()) * 4.0 if len(ys_h) else -1.0

        y_cut = max(100, int(wheel_edge_y[fi] / 4.0) - 40)
        card_zone = np.concatenate([colored[:y_cut, 25:155], colored[:y_cut, 325:455]], axis=1)
        card_chroma_area[fi] = float(card_zone.mean())

        if fi > 0:
            frame_diff[fi] = float(np.abs(rgb.astype(np.float32) - frames_small[fi-1].astype(np.float32)).mean())

    print("\n=== Key Structural Milestones (sampled every 15 frames = 0.25s) ===")
    print(f"{'f':>4s} {'t(s)':>6s} {'headY':>7s} {'whlEdgeY':>8s} {'whlCtrY':>8s} {'cardArea':>9s} {'fDiff':>6s}")
    for fi in range(0, N, 15):
        print(f"{fi:4d} {fi/fps:6.2f} {model_head_y[fi]:7.0f} {wheel_edge_y[fi]:8.0f} {wheel_center_y[fi]:8.0f} {card_chroma_area[fi]:9.3f} {frame_diff[fi]:6.2f}")

    np.savez(
        OUT_DIR / "signals_671.npz",
        fps=fps, W=W, H=H,
        wheel_edge_y=wheel_edge_y,
        wheel_center_y=wheel_center_y,
        model_head_y=model_head_y,
        card_chroma_area=card_chroma_area,
        frame_diff=frame_diff,
        a_rms=a_rms,
    )
    print(f"\nSaved signals -> {OUT_DIR / 'signals_671.npz'}", flush=True)


if __name__ == "__main__":
    main()
