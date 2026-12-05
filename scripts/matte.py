#!/usr/bin/env python3
"""第 1 步：抠图。把即梦生成的转身视频逐帧抠成带透明通道的 PNG。

    python scripts/matte.py --videos L1=assets/turntables/L1_seedance25_4k_5s.mp4 --out-root turntables
    # 输出 turntables/L1/rgba_frames/f_XXXX_rgba.png

  - 模型：ZhengPeng7/BiRefNet_HR-matting（MIT，首次运行自动从 Hugging Face 下载），按 --infer-res（默认 1536）推理，
    得到发丝级的软边 alpha；
  - 前景去污：PhotoRoom 的两段式 FB blur fusion，去掉白底在发丝边缘留下的白边；
  - 有 CUDA 用 CUDA，Mac 用 MPS（都用 FP16），否则 CPU。逐帧流式读视频，--skip-existing 可断点续跑。
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

DEFAULT_MODEL_ID = "ZhengPeng7/BiRefNet_HR-matting"


def fb_blur_fusion_step(
    image: np.ndarray, F: np.ndarray, B: np.ndarray, alpha: np.ndarray, r: int = 90
) -> tuple[np.ndarray, np.ndarray]:
    blurred_alpha = cv2.blur(alpha, (r, r))[:, :, None]
    blurred_FA = cv2.blur(F * alpha, (r, r))
    blurred_F = blurred_FA / (blurred_alpha + 1e-5)
    blurred_B1A = cv2.blur(B * (1.0 - alpha), (r, r))
    blurred_B = blurred_B1A / ((1.0 - blurred_alpha) + 1e-5)
    F_new = blurred_F + alpha * (image - alpha * blurred_F - (1.0 - alpha) * blurred_B)
    return np.clip(F_new, 0.0, 1.0), blurred_B


def refine_foreground_bgr(bgr_u8: np.ndarray, alpha_u8: np.ndarray) -> np.ndarray:
    """PhotoRoom dual-stage foreground decontamination directly in BGR uint8 -> BGRA uint8."""
    h, w = bgr_u8.shape[:2]
    r1 = 120 if h > 1500 else 90
    r2 = 8 if h > 1500 else 6
    img_np = bgr_u8.astype(np.float32) / 255.0
    alpha_np = (alpha_u8.astype(np.float32) / 255.0)[:, :, None]
    F, blur_B = fb_blur_fusion_step(img_np, img_np, img_np, alpha_np, r=r1)
    F_final, _ = fb_blur_fusion_step(img_np, F, blur_B, alpha_np, r=r2)
    out_bgr = np.clip(F_final * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_bgr[alpha_u8 <= 2] = 0
    return np.concatenate([out_bgr, alpha_u8[:, :, None]], axis=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True, help="List of LOOK=MP4_PATH pairs, e.g. L1=/path/L1.mp4")
    ap.add_argument("--out-root", required=True, help="Root output dir; writes <out-root>/<LOOK>/rgba_frames/f_XXXX_rgba.png")
    ap.add_argument("--infer-res", type=int, default=1536, help="BiRefNet square inference res (32-divisible, default 1536)")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    use_fp16 = device in ("cuda", "mps")
    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    model = AutoModelForImageSegmentation.from_pretrained(DEFAULT_MODEL_ID, trust_remote_code=True)
    model.to(device)
    model.eval()
    if use_fp16:
        model.half()
    print(f"Loaded {DEFAULT_MODEL_ID} on {device} (fp16={use_fp16}) in {time.time() - t0:.2f}s", flush=True)

    res = (args.infer_res, args.infer_res)
    transform = transforms.Compose([
        transforms.Resize(res, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    for spec in args.videos:
        lk, mp4_path = spec.split("=", 1)
        out_dir = Path(args.out_root) / lk / "rgba_frames"
        out_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(mp4_path)
        n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"\n[{lk}] Matting {mp4_path} ({w}x{h}, ~{n_est}f) @ infer={args.infer_res} -> {out_dir}", flush=True)

        tk0 = time.time()
        fi = 0
        done_new = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            out_p = out_dir / f"f_{fi:04d}_rgba.png"
            if args.skip_existing and out_p.exists() and out_p.stat().st_size > 10000:
                fi += 1
                continue

            rgb_pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            inp = transform(rgb_pil).unsqueeze(0).to(device)
            if use_fp16:
                inp = inp.half()
            with torch.no_grad():
                pred = model(inp)[-1].sigmoid().float().cpu()[0].squeeze().numpy()

            alpha_u8 = cv2.resize(
                np.clip(pred * 255.0 + 0.5, 0, 255).astype(np.uint8),
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )
            bgra = refine_foreground_bgr(bgr, alpha_u8)
            cv2.imwrite(str(out_p), bgra, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            done_new += 1
            fi += 1

            if fi % 20 == 0 or fi == n_est:
                dt = time.time() - tk0
                rate = done_new / max(dt, 1e-3)
                print(f"  [{lk}] {fi:3d}/{n_est} frames ({dt:.1f}s, {rate:.2f} f/s)", flush=True)
                if device == "mps":
                    torch.mps.empty_cache()
                elif device == "cuda":
                    torch.cuda.empty_cache()

        cap.release()
        print(f"[{lk}] Finished {fi} frames in {time.time() - tk0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
