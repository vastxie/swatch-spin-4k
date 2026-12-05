"""RIFE v4.25 的 RGBA 版插帧（7 通道：白底 RGB + 预乘前景 RGB + Alpha），用来在两张转身源帧之间补出任意角度。

  - 白底 RGB 喂给光流估计，保证输入在 RIFE 的训练分布内；
  - 预乘前景 RGB 和 Alpha 用同一套光流和遮挡掩码 warp，抠图边缘不会出黑边白边。
模型结构与 Practical-RIFE 的 IFNet_HDv3 一致，权重放在 weights/rife_v4.25/flownet.pkl（MIT，见 NOTICE.md）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

RIFE_DIR = Path(__file__).resolve().parent.parent / "weights" / "rife_v4.25"
W, H = 1080, 1920


# --- Self-contained MPS-safe warp + RIFE v4.25 IFNet (exact architecture from IFNet_HDv3.py) ---
_GRID_CACHE: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}


def warp_mps(tenInput: torch.Tensor, tenFlow: torch.Tensor) -> torch.Tensor:
    b, _, h, w = tenFlow.shape
    key = (h, w, str(tenFlow.device), tenFlow.dtype)
    if key not in _GRID_CACHE:
        tenHor = torch.linspace(-1.0, 1.0, w, device=tenFlow.device, dtype=tenFlow.dtype).view(1, 1, 1, w).expand(1, -1, h, -1)
        tenVer = torch.linspace(-1.0, 1.0, h, device=tenFlow.device, dtype=tenFlow.dtype).view(1, 1, h, 1).expand(1, -1, -1, w)
        _GRID_CACHE[key] = torch.cat([tenHor, tenVer], 1)
    grid = _GRID_CACHE[key]
    flow_norm = torch.cat([
        tenFlow[:, 0:1, :, :] / ((w - 1.0) / 2.0),
        tenFlow[:, 1:2, :, :] / ((h - 1.0) / 2.0),
    ], 1)
    g = (grid + flow_norm).permute(0, 2, 3, 1)
    return F.grid_sample(
        input=tenInput,
        grid=g,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, bias=True),
        nn.LeakyReLU(0.2, True),
    )


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, c, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes, c=64):
        super().__init__()
        self.conv0 = nn.Sequential(conv(in_planes, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, flow=None, scale=1.0):
        orig_hw = (x.shape[2], x.shape[3])
        if scale != 1.0:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if flow is not None:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (1.0 / scale)
        if flow is not None:
            x = torch.cat((x, flow), 1)
        feat = self.convblock(self.conv0(x))
        tmp = self.lastconv(feat)
        if tmp.shape[2:] != orig_hw:
            tmp = F.interpolate(tmp, size=orig_hw, mode="bilinear", align_corners=False)
        return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]


class IFNetRGBA(nn.Module):
    def __init__(self):
        super().__init__()
        self.block0 = IFBlock(7 + 8, c=192)
        self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
        self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
        self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
        self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
        self.encode = Head()

    @torch.inference_mode()
    def interpolate_rgba(
        self,
        t0: torch.Tensor,
        t1: torch.Tensor,
        timestep: float,
        scale_list: Tuple[float, ...] = (16.0, 8.0, 4.0, 2.0, 1.0),
    ) -> torch.Tensor:
        """t0, t1: (1, 7, H, W) float32 in [0, 1] -> returns (1, 7, H, W)."""
        ts = torch.full((1, 1, t0.shape[2], t0.shape[3]), float(timestep), device=t0.device, dtype=t0.dtype)
        f0 = self.encode(t0[:, :3])
        f1 = self.encode(t1[:, :3])
        warped0, warped1 = t0, t1
        flow, mask, feat = None, None, None
        blocks = (self.block0, self.block1, self.block2, self.block3, self.block4)
        for i, blk in enumerate(blocks):
            if flow is None:
                flow, mask, feat = blk(torch.cat((t0[:, :3], t1[:, :3], f0, f1, ts), 1), None, scale=scale_list[i])
            else:
                wf0 = warp_mps(f0, flow[:, :2])
                wf1 = warp_mps(f1, flow[:, 2:4])
                fd, mask, feat = blk(
                    torch.cat((warped0[:, :3], warped1[:, :3], wf0, wf1, ts, mask, feat), 1),
                    flow,
                    scale=scale_list[i],
                )
                flow = flow + fd
            warped0 = warp_mps(t0, flow[:, :2])
            warped1 = warp_mps(t1, flow[:, 2:4])
        m = torch.sigmoid(mask)
        return warped0 * m + warped1 * (1.0 - m)


def load_rife_model(device: torch.device) -> IFNetRGBA:
    model = IFNetRGBA()
    ckpt = torch.load(RIFE_DIR / "flownet.pkl", map_location="cpu")
    clean = {k.replace("module.", ""): v for k, v in ckpt.items()}
    missing, unexpected = model.load_state_dict(clean, strict=False)
    print(f"Loaded RIFE v4.25 on {device} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    if missing:
        print("  WARNING missing keys:", missing[:5], flush=True)
    model.eval().to(device)
    return model


def rgba_to_7ch_tensor(rgba_np: np.ndarray, device: torch.device) -> torch.Tensor:
    """rgba_np: (H, W, 4) uint8 -> (1, 7, H, W) float32 on device."""
    arr = rgba_np.astype(np.float32) / 255.0
    rgb = arr[:, :, :3]
    a = arr[:, :, 3:4]
    rgb_white = rgb * a + (1.0 - a)  # clean white studio view for optical flow
    rgb_premul = rgb * a             # premultiplied foreground for halo-free warping
    packed = np.concatenate([rgb_white, rgb_premul, a], axis=2)  # (H, W, 7)
    return torch.from_numpy(packed).permute(2, 0, 1).unsqueeze(0).to(device)


def tensor7_to_rgba_np(t7: torch.Tensor) -> np.ndarray:
    """(1, 7, H, W) float32 -> (H, W, 4) uint8 cleanly un-premultiplied."""
    arr = t7[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    rgb_pre = arr[:, :, 3:6]
    a = arr[:, :, 6:7]
    # Un-premultiply cleanly where alpha is non-trivial
    safe_a = np.where(a > 1e-3, a, 1.0)
    rgb = np.where(a > 1e-3, rgb_pre / safe_a, 0.0)
    rgb = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    a8 = np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return np.concatenate([rgb, a8], axis=2)
