"""背景层：按运动蓝图逐帧画出 12 张巨幅色卡和底部 36 色扇轮（GPU，带快门运动模糊）。

  - 读 data/motion_blueprint.json：每张卡每帧的位置、角度、前后层级，扇轮的缩放和转角。
  - 卡片和扇轮的贴图来自 cards.py（渲染脚本会优先读 tex_cache/ 里烘焙好的贴图）。
"""
import os
import sys
import math
import json
import time
import argparse
import subprocess
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .cards import render_giant_card_rgba, build_pinwheel_36_texture, WHEEL_36_CODES


def rgba_u8_to_premul_mps(rgba_u8: np.ndarray, device: torch.device, dtype=torch.float16) -> torch.Tensor:
    """Convert (H, W, 4) uint8 RGBA -> (1, 4, H, W) premultiplied [R*a, G*a, B*a, a] tensor on MPS."""
    arr = rgba_u8.astype(np.float32) / 255.0
    a = arr[:, :, 3:4]
    premul = np.concatenate([arr[:, :, 0:3] * a, a], axis=2)  # (H, W, 4)
    t = torch.from_numpy(premul).permute(2, 0, 1).unsqueeze(0).contiguous()
    return t.to(device=device, dtype=dtype)


def interp_series(arr: np.ndarray, f_float: float) -> float:
    n = len(arr)
    if f_float <= 0.0:
        return float(arr[0])
    if f_float >= n - 1:
        return float(arr[-1])
    i0 = int(math.floor(f_float))
    frac = f_float - i0
    return float(arr[i0] * (1.0 - frac) + arr[i0 + 1] * frac)


def build_card_pose_table(card_entry: dict, n_frames: int) -> tuple:
    """Return (f_start, f_end, dx_arr, cy_arr, ang_arr) indexed by frame 0..n_frames-1."""
    f0, f1 = card_entry["f_active"]
    dx = np.full(n_frames, np.nan, dtype=np.float64)
    cy = np.full(n_frames, np.nan, dtype=np.float64)
    ang = np.full(n_frames, np.nan, dtype=np.float64)
    for row in card_entry["pose_dx_cy_ang"]:
        fi, dxi, cyi, angi = row
        dx[fi] = dxi
        cy[fi] = cyi
        ang[fi] = angi
    return f0, f1, dx, cy, ang


class BackgroundRenderer:
    def __init__(
        self,
        blueprint: dict,
        width: int = 1920,
        height: int = 3840,
        palette_override: dict = None,
        wheel_shutter: float = 0.85,
        card_shutter: float = 0.75,
        tex_scale_wheel: float = 1.65,
    ):
        self.bp = blueprint
        self.W = width
        self.H = height
        self.s_out = height / float(blueprint["source"]["ref_height"])
        self.fps = float(blueprint["source"]["fps"])
        self.N = int(blueprint["source"]["n_frames"])
        self.wheel_shutter = wheel_shutter
        self.card_shutter = card_shutter

        self.device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        # 默认全程 float32（和成片在 CUDA 上的渲染一致）。MPS 上用 float16 会让 5682 px 扇轮贴图的取样坐标
        # 偏差约 3 px，卡头文字边缘出锯齿；只想快速预览时可设 COLORCARD_FP16=1。
        self.dtype = torch.float16 if (self.device.type == "mps" and os.environ.get("COLORCARD_FP16") == "1") else torch.float32
        print(f"[BackgroundRenderer] {self.W}x{self.H} (s_out={self.s_out:.3f}) @ {self.fps:.4f}fps, {self.N}f on {self.device} ({self.dtype})")

        # 1. Pre-bake 36-swatch canted pinwheel texture ONCE
        t0 = time.time()
        w_spec = blueprint["wheel"]
        sw_rgbs = [tuple(s["rgb"]) for s in w_spec["swatches"]]
        sw_codes = [s["code"] for s in w_spec["swatches"]]
        if palette_override and "wheel_swatches" in palette_override:
            sw_rgbs = [tuple(s["rgb"]) for s in palette_override["wheel_swatches"]]
            sw_codes = [s["code"] for s in palette_override["wheel_swatches"]]

        self.w_px = self.W * 0.5 + float(w_spec["pivot_dx_from_center"]) * self.s_out
        self.w_py = float(w_spec["pivot_y"]) * self.s_out
        self.w_scale = np.array(w_spec["scale_per_frame"], dtype=np.float64)
        self.w_rot = np.array(w_spec["rot_deg_per_frame"], dtype=np.float64)

        # Adapt wheel texture resolution to output scale so preview renders are even faster
        eff_tex_sc = tex_scale_wheel * min(1.0, self.s_out)
        if self.s_out >= 0.99:
            eff_tex_sc = tex_scale_wheel
        w_rgba, _, self.w_half_rest = build_pinwheel_36_texture(
            sw_rgbs, sw_codes,
            r_off_rest=float(w_spec["r_off_rest"]),
            s_hdr_rest=float(w_spec["s_hdr_rest"]),
            hdr_h_rest=float(w_spec["hdr_h_rest"]),
            tex_scale=eff_tex_sc,
        )
        self.w_tex = rgba_u8_to_premul_mps(w_rgba, self.device, dtype=self.dtype)
        del w_rgba
        print(f"  Baked 36-swatch pinwheel texture {tuple(self.w_tex.shape)} in {time.time()-t0:.2f}s")

        # 2. Pre-bake all 12 giant swatch cards ONCE
        t1 = time.time()
        can = blueprint["giant_cards"]["canonical_4k"]
        self.Wc = float(can["W_card"])
        self.Hc = float(can["H_card"])
        self.Hh = float(can["H_hdr"])
        self.pad_c = 24
        self.Wc_tot = self.Wc + 2 * self.pad_c
        self.Hc_tot = self.Hc + 2 * self.pad_c

        # Optional custom 4-look palette override: {"L1": [{"rgb":..., "code":...}, ...], ...}
        self.card_tracks = []  # ordered list of looks, each with [top, mid, bot] dicts
        for lk_obj in blueprint["giant_cards"]["looks"]:
            lk_name = lk_obj["look"]
            ov_lk = palette_override.get("looks", {}).get(lk_name) if palette_override else None
            lk_cards = []
            for ci, c_entry in enumerate(lk_obj["cards"]):
                rgb = tuple(ov_lk[ci]["rgb"]) if ov_lk else tuple(c_entry["rgb"])
                code = ov_lk[ci]["code"] if ov_lk else c_entry["code"]
                c_rgba = render_giant_card_rgba(
                    rgb=rgb, code=code,
                    W_card=int(round(self.Wc)),
                    H_card=int(round(self.Hc)),
                    H_hdr=int(round(self.Hh)),
                    margin_outer=2.0,
                    tooth_depth=float(can["tooth_depth_px"]),
                    tooth_pitch=float(can["tooth_pitch_px"]),
                    paper_rgb=(242, 242, 242),
                    pad=self.pad_c,
                )
                # Downscale texture if rendering preview at s_out < 0.75 (saves memory/bandwidth)
                if self.s_out < 0.75:
                    nw = max(64, int(round(c_rgba.shape[1] * self.s_out)))
                    nh = max(64, int(round(c_rgba.shape[0] * self.s_out)))
                    c_rgba = cv2.resize(c_rgba, (nw, nh), interpolation=cv2.INTER_AREA)
                tex = rgba_u8_to_premul_mps(c_rgba, self.device, dtype=self.dtype)
                f0, f1, dx_a, cy_a, ang_a = build_card_pose_table(c_entry, self.N)
                fr0, fr1 = c_entry.get("f_render", [f0, f1])  # 卡片从 f_render 起才画（之前的位姿只供运动模糊）
                lk_cards.append({
                    "id": c_entry["id"], "slot": c_entry["slot"],
                    "f0": f0, "f1": f1, "fr0": fr0, "fr1": fr1, "dx": dx_a, "cy": cy_a, "ang": ang_a,
                    "tex": tex,
                })
            self.card_tracks.append({"look": lk_name, "cards": lk_cards})
        print(f"  Baked 12 giant 4K swatch cards in {time.time()-t1:.2f}s")

        # Pre-allocate full-frame pixel coordinate vectors on MPS
        self.xs_1d = torch.arange(self.W, device=self.device, dtype=torch.float32) + 0.5
        self.ys_1d = torch.arange(self.H, device=self.device, dtype=torch.float32) + 0.5

    def _composite_card(self, canvas: torch.Tensor, card: dict, f: int):
        f0, f1 = card["f0"], card["f1"]
        if f < card["fr0"] or f > card["fr1"]:
            return
        dx_a, cy_a, ang_a = card["dx"], card["cy"], card["ang"]
        if np.isnan(cy_a[f]):
            return

        # Estimate instantaneous speed to pick adaptive shutter sub-sample count K!
        fp = min(f1, f + 1)
        fm = max(f0, f - 1)
        dt = max(1, fp - fm)
        vy = abs(cy_a[fp] - cy_a[fm]) / dt if not (np.isnan(cy_a[fp]) or np.isnan(cy_a[fm])) else 0.0
        va = abs(ang_a[fp] - ang_a[fm]) / dt if not (np.isnan(ang_a[fp]) or np.isnan(ang_a[fm])) else 0.0
        # Card corner tangential motion from rotation: R_corner * d_rad (~700px * d_rad)
        v_eff = vy + 700.0 * math.radians(va)

        if v_eff < 5.0 or self.card_shutter <= 0.0:
            K = 1
            us = [0.0]
        else:
            # Dense silky shutter sampling: 1 sub-sample per ~4.5px travel, up to 45 samples (zero text strobing!)
            K = int(np.clip(math.ceil(v_eff * self.card_shutter / 4.5), 7, 45))
            us = np.linspace(-0.5 * self.card_shutter, 0.5 * self.card_shutter, K).tolist()

        # Gather valid sub-frame poses
        poses = []
        for u in us:
            fu = float(np.clip(f + u, f0, f1))
            i0 = int(math.floor(fu))
            i1 = min(f1, i0 + 1)
            fr = fu - i0
            if np.isnan(cy_a[i0]) or np.isnan(cy_a[i1]):
                continue
            cx_u = self.W * 0.5 + (dx_a[i0] * (1.0 - fr) + dx_a[i1] * fr) * self.s_out
            cy_u = (cy_a[i0] * (1.0 - fr) + cy_a[i1] * fr) * self.s_out
            ang_u = ang_a[i0] * (1.0 - fr) + ang_a[i1] * fr
            poses.append((cx_u, cy_u, ang_u))
        if not poses:
            return

        # Compute tight ROI covering all sub-frame poses (card bounding radius = hypot(Wc_tot, Hc_tot)/2 * s_out)
        R_card = 0.5 * math.hypot(self.Wc_tot, self.Hc_tot) * self.s_out + 4.0
        x0 = max(0, int(math.floor(min(p[0] for p in poses) - R_card)))
        x1 = min(self.W, int(math.ceil(max(p[0] for p in poses) + R_card)))
        y0 = max(0, int(math.floor(min(p[1] for p in poses) - R_card)))
        y1 = min(self.H, int(math.ceil(max(p[1] for p in poses) + R_card)))
        if x1 <= x0 or y1 <= y0:
            return

        xs = self.xs_1d[x0:x1]  # (Rw,)
        ys = self.ys_1d[y0:y1]  # (Rh,)
        gy_m, gx_m = torch.meshgrid(ys, xs, indexing="ij")  # (Rh, Rw)
        inv_hw = 2.0 / (self.Wc_tot * self.s_out)
        inv_hh = 2.0 / (self.Hc_tot * self.s_out)

        acc = None
        tex = card["tex"]
        for cx_u, cy_u, ang_u in poses:
            rad = math.radians(ang_u)
            ca, sa = math.cos(rad), math.sin(rad)
            dx_g = gx_m - cx_u
            dy_g = gy_m - cy_u
            u_norm = (dx_g * ca + dy_g * sa) * inv_hw
            v_norm = (-dx_g * sa + dy_g * ca) * inv_hh
            grid = torch.stack([u_norm, v_norm], dim=-1).unsqueeze(0).to(dtype=self.dtype)
            samp = F.grid_sample(tex, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            acc = samp if acc is None else (acc + samp)

        acc = acc / float(len(poses))
        rgb_p = acc[:, 0:3, :, :]
        alpha = acc[:, 3:4, :, :]
        dst = canvas[:, :, y0:y1, x0:x1]
        canvas[:, :, y0:y1, x0:x1] = dst * (1.0 - alpha) + rgb_p

    def _composite_wheel(self, canvas: torch.Tensor, f: int):
        # Estimate angular velocity & scale rate for adaptive shutter supersampling
        fp = min(self.N - 1, f + 1)
        fm = max(0, f - 1)
        dt = max(1, fp - fm)
        om = abs(self.w_rot[fp] - self.w_rot[fm]) / dt
        dsc = abs(self.w_scale[fp] - self.w_scale[fm]) / dt
        # Outer rim tangential pixel motion = 1680 * scale * d_rad
        v_rim = 1680.0 * self.w_scale[f] * math.radians(om) + 1680.0 * dsc

        if v_rim < 5.0 or self.wheel_shutter <= 0.0:
            K = 1
            us = [0.0]
        else:
            # Dense silky rotational shutter sampling: up to 59 samples during peak 18°/f whip-spins!
            K = int(np.clip(math.ceil(v_rim * self.wheel_shutter / 4.5), 7, 59))
            us = np.linspace(-0.5 * self.wheel_shutter, 0.5 * self.wheel_shutter, K).tolist()

        # Max scale across shutter determines top ROI y0
        sc_list = [interp_series(self.w_scale, f + u) for u in us]
        rot_list = [interp_series(self.w_rot, f + u) for u in us]
        max_sc = max(sc_list)
        R_max = self.w_half_rest * max_sc * self.s_out + 8.0
        y0 = max(0, int(math.floor(self.w_py - R_max)))
        if y0 >= self.H:
            return

        xs = self.xs_1d
        ys = self.ys_1d[y0:self.H]
        gy_m, gx_m = torch.meshgrid(ys, xs, indexing="ij")
        dx_g = gx_m - self.w_px
        dy_g = gy_m - self.w_py

        acc = None
        for sc_u, rot_u in zip(sc_list, rot_list):
            rad = math.radians(rot_u)
            ca, sa = math.cos(rad), math.sin(rad)
            inv_r = 1.0 / (self.w_half_rest * sc_u * self.s_out)
            u_norm = (dx_g * ca + dy_g * sa) * inv_r
            v_norm = (-dx_g * sa + dy_g * ca) * inv_r
            grid = torch.stack([u_norm, v_norm], dim=-1).unsqueeze(0).to(dtype=self.dtype)
            samp = F.grid_sample(self.w_tex, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            acc = samp if acc is None else (acc + samp)

        acc = acc / float(len(us))
        rgb_p = acc[:, 0:3, :, :]
        alpha = acc[:, 3:4, :, :]
        dst = canvas[:, :, y0:self.H, :]
        canvas[:, :, y0:self.H, :] = dst * (1.0 - alpha) + rgb_p

    @torch.no_grad()
    def render_frame_rgb(self, f: int) -> np.ndarray:
        """Render frame f (0..N-1) -> (H, W, 3) uint8 RGB."""
        # Layer 1: Pure #FFFFFF studio background
        canvas = torch.ones((1, 3, self.H, self.W), device=self.device, dtype=self.dtype)

        # Layer 2: Giant Pantone TCX Cards (back-to-front: Bot -> Mid -> Top for every active Look!)
        for lk_obj in self.card_tracks:
            cards = lk_obj["cards"]
            # Check quickly if any card in this look is active on frame f
            for ci in (2, 1, 0):  # Bot (2) -> Mid (1) -> Top (0)
                if cards[ci]["f0"] <= f <= cards[ci]["f1"]:
                    self._composite_card(canvas, cards[ci], f)

        # Layer 3: Bottom 36-Swatch Canted Pinwheel (IN FRONT OF giant cards!)
        self._composite_wheel(canvas, f)

        rgb = torch.clamp(canvas[0].permute(1, 2, 0) * 255.0 + 0.5, 0.0, 255.0).to(torch.uint8).cpu().numpy()
        return rgb
