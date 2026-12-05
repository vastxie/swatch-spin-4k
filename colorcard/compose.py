"""人物层合成：四套转身素材按蓝图的转角、缩放、头顶位置贴到背景上，并用「色卡即遮罩」完成黑白 → 彩色换装。

  - CalibratedRifeTurntable：一套转身素材（标定过每帧真实朝向角）+ RIFE 插帧，可以取任意角度的人物。
  - composite_multilook_frame：一帧的完整合成（黑白底层 + 色卡窗口里的彩色层 + 背面换头）。
"""
import os
import sys
import math
import json
import time
import argparse
import subprocess
from collections import OrderedDict
import cv2
import numpy as np
import torch

from . import rife_rgba as rr
from .card_matte import CardTrackMatteMPS


class CalibratedRifeTurntable:
    """Angle-indexed 360° real-person turntable sharing one RIFE v4.25 model across looks."""
    def __init__(self, calib_json: str, stab_dir: str, device: torch.device, rife_model):
        with open(calib_json) as f:
            self.cal = json.load(f)
        self.look_name = self.cal.get("look_name", "L?")
        self.N = int(self.cal["n_frames"])
        self.raw_dir = str(self.cal.get("spin_direction_raw", "CW")).upper()
        theta_key = "theta_raw_per_frame" if "theta_raw_per_frame" in self.cal else "theta_cw_per_frame"
        self.theta_raw = np.array(self.cal[theta_key], dtype=np.float64)
        self.src_idx_grid = np.arange(self.N, dtype=np.float64)
        self.y_head_src = float(self.cal["y_head_norm"])
        self.h_src = float(self.cal["h_norm"])
        self.stab_dir = stab_dir
        self.device = device
        self.rife = rife_model

        # Probe canonical frame size once and use bounded LRU caches (zero-swap on 16GB Macs even at 1408x2816 4K!)
        s0 = cv2.imread(os.path.join(stab_dir, "s_0000.png"), cv2.IMREAD_UNCHANGED)
        self.src_h, self.src_w = s0.shape[:2]
        self.is_hi_res = self.src_h >= 2000
        self.rife_scales = (32.0, 16.0, 8.0, 4.0, 2.0) if self.is_hi_res else (16.0, 8.0, 4.0, 2.0, 1.0)

        self._rgba_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._t7_cache: OrderedDict[int, torch.Tensor] = OrderedDict()
        self._pm_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._max_rgba = 28 if self.is_hi_res else 125
        self._max_t7 = 6 if self.is_hi_res else 16
        self._max_pm = 22 if self.is_hi_res else 32

    def _get_rgba(self, idx: int) -> np.ndarray:
        idx = idx % (self.N - 1)
        if idx in self._rgba_cache:
            self._rgba_cache.move_to_end(idx)
            return self._rgba_cache[idx]
        im_bgra = cv2.imread(os.path.join(self.stab_dir, f"s_{idx:04d}.png"), cv2.IMREAD_UNCHANGED)
        rgba = cv2.cvtColor(im_bgra, cv2.COLOR_BGRA2RGBA)
        self._rgba_cache[idx] = rgba
        if len(self._rgba_cache) > self._max_rgba:
            self._rgba_cache.popitem(last=False)
        return rgba

    def clear_caches(self):
        self._rgba_cache.clear()
        self._t7_cache.clear()
        self._pm_cache.clear()

    def _get_t7(self, idx: int) -> torch.Tensor:
        idx = idx % (self.N - 1)
        if idx in self._t7_cache:
            self._t7_cache.move_to_end(idx)
            return self._t7_cache[idx]
        t7 = rr.rgba_to_7ch_tensor(self._get_rgba(idx), self.device)
        self._t7_cache[idx] = t7
        if len(self._t7_cache) > self._max_t7:
            self._t7_cache.popitem(last=False)
        return t7

    def _get_premul(self, idx: int) -> np.ndarray:
        idx = idx % (self.N - 1)
        if idx in self._pm_cache:
            self._pm_cache.move_to_end(idx)
            return self._pm_cache[idx]
        arr = self._get_rgba(idx).astype(np.float32) / 255.0
        a = arr[:, :, 3:4]
        pm = np.concatenate([arr[:, :, :3] * a, a], axis=2)
        self._pm_cache[idx] = pm
        if len(self._pm_cache) > self._max_pm:
            self._pm_cache.popitem(last=False)
        return pm

    def yaw_ccw_to_src_frame(self, yaw_ccw_deg: float) -> float:
        y_mod = yaw_ccw_deg % 360.0
        if self.raw_dir == "CCW":
            t_target = y_mod
        else:
            t_target = (360.0 - y_mod) % 360.0
        return float(np.interp(t_target, self.theta_raw, self.src_idx_grid))

    def sample_rife_rgba(self, yaw_ccw_deg: float) -> np.ndarray:
        sf = self.yaw_ccw_to_src_frame(yaw_ccw_deg)
        i0 = int(math.floor(sf))
        frac = sf - i0
        i0_c = i0 % (self.N - 1)
        i1_c = (i0 + 1) % (self.N - 1)
        if frac < 0.03:
            return self._get_rgba(i0_c)
        if frac > 0.97:
            return self._get_rgba(i1_c)
        t0 = self._get_t7(i0_c)
        t1 = self._get_t7(i1_c)
        out7 = self.rife.interpolate_rgba(t0, t1, frac, scale_list=self.rife_scales)
        return rr.tensor7_to_rgba_np(out7)

    def sample_premul_linear(self, yaw_ccw_deg: float) -> np.ndarray:
        sf = self.yaw_ccw_to_src_frame(yaw_ccw_deg)
        i0 = int(math.floor(sf))
        frac = sf - i0
        i0_c = i0 % (self.N - 1)
        i1_c = (i0 + 1) % (self.N - 1)
        if frac < 1e-4:
            return self._get_premul(i0_c)
        return self._get_premul(i0_c) * (1.0 - frac) + self._get_premul(i1_c) * frac

    def sample_frame_adaptive(self, yaw_arr: np.ndarray, fi: int, shutter_frames: float = 0.56) -> np.ndarray:
        """Continuous Dual-Regime Sampling with smooth ramp across omega in [2.2, 6.5] deg/f
        AND dynamic fast-spin shutter boost (0.56 -> 0.72 across omega in [7.5, 14.0] deg/f, Fix #5B)
        to cohesively match giant cards' 0.75 shutter during peak whip-spins!
        Returns (H, W, 4) uint8 BGRA ready for premultiplied compositing.
        """
        N_tot = len(yaw_arr)
        fp = min(N_tot - 1, fi + 1)
        fm = max(0, fi - 1)
        omega = abs(yaw_arr[fp] - yaw_arr[fm]) / max(1, fp - fm)

        if omega <= 2.2 or shutter_frames <= 0.0:
            rgba = self.sample_rife_rgba(float(yaw_arr[fi]))
            return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)

        # Smooth Hermite ease-in from 0.0 at omega=2.2 to 1.0 at omega=6.5
        t_ramp = float(np.clip((omega - 2.2) / (6.5 - 2.2), 0.0, 1.0))
        w_blur = t_ramp * t_ramp * (3.0 - 2.0 * t_ramp)
        # Fix #5B: Smoothly scale shutter up to 0.72 during fast whip-spins (omega 7.5..14.0 deg/f)
        t_fast = float(np.clip((omega - 7.5) / (14.0 - 7.5), 0.0, 1.0))
        sh_target = shutter_frames + (0.72 - shutter_frames) * (t_fast * t_fast * (3.0 - 2.0 * t_fast))
        sh_eff = sh_target * w_blur

        K = int(np.clip(math.ceil(omega * max(sh_eff, 0.15) / 1.3), 5, 19))
        us = np.linspace(-0.5 * sh_eff, 0.5 * sh_eff, K)
        acc = None
        for u in us:
            fu = float(np.clip(fi + u, 0.0, N_tot - 1.0))
            j0 = int(math.floor(fu))
            j1 = min(N_tot - 1, j0 + 1)
            fr = fu - j0
            y_u = float(yaw_arr[j0] * (1.0 - fr) + yaw_arr[j1] * fr)
            pm = self.sample_premul_linear(y_u)
            acc = pm if acc is None else (acc + pm)
        acc = acc / float(K)

        # In the transition band (2.2 < omega < 6.5), seamlessly blend crisp RIFE center frame -> shutter blur!
        if w_blur < 0.999:
            rife_u8 = self.sample_rife_rgba(float(yaw_arr[fi])).astype(np.float32) / 255.0
            ra = rife_u8[:, :, 3:4]
            rife_pm = np.concatenate([rife_u8[:, :, :3] * ra, ra], axis=2)
            acc = rife_pm * (1.0 - w_blur) + acc * w_blur

        a = np.clip(acc[:, :, 3:4], 0.0, 1.0)
        safe_a = np.where(a > 1e-3, a, 1.0)
        rgb = np.where(a > 1e-3, np.clip(acc[:, :, :3] / safe_a, 0.0, 1.0), 0.0)
        rgba = np.concatenate([
            np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8),
            np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8),
        ], axis=2)
        return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)


def make_editorial_bw_bgr(color_bgr_f32: np.ndarray) -> np.ndarray:
    """Fashion-editorial warm red-channel B&W mixer (0.45R + 0.44G + 0.11B).
    Matches the reference video's high-key intro cardigan (~116 vs 119) while keeping porcelain skin creamy & 3D!
    """
    luma = 0.45 * color_bgr_f32[:, :, 2] + 0.44 * color_bgr_f32[:, :, 1] + 0.11 * color_bgr_f32[:, :, 0]
    luma = np.clip((luma - 0.5) * 1.05 + 0.535, 0.0, 1.0)
    return np.repeat(luma[:, :, None], 3, axis=2)


def _shift_top_rows(arr: np.ndarray, dx: float, dy: float, y_cut: int) -> np.ndarray:
    """Fast sub-pixel translation of only the top y_cut rows (head region) for 0.0px head co-registration."""
    if abs(dx) < 0.05 and abs(dy) < 0.05:
        return arr
    out = arr.copy()
    yc = min(arr.shape[0], max(4, int(y_cut)))
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    warped = cv2.warpAffine(
        arr[:yc], M, (arr.shape[1], yc),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    if arr.ndim == 3 and warped.ndim == 2:
        warped = warped[:, :, None]
    out[:yc] = warped
    return out


def resize_crop_premul(person_bgra: np.ndarray, nw: int, nh: int, sx0: int, sy0: int, cw: int, ch: int, r: float,
                       place=None):
    """Resize premultiplied BGRA cleanly (zero dark halo) and return (premul_bgr, alpha) float32 in [0, 1].

    place=(r, ox, oy)：亚像素模式。人物画布左上角落在 ROI 坐标 (ox, oy)（浮点），按精确比例 r 贴图，
    不再把尺寸与位置取整（缩放连续变化时取整会让人物逐帧来回跳半像素）。r>1 直接 Lanczos 仿射；
    r≤1 先按旧路径 INTER_AREA 缩到整数尺寸（保持停留段原有质感），再用 Lanczos 补上不足一像素的位置与比例差。"""
    interp = cv2.INTER_LANCZOS4 if r > 1.0 else cv2.INTER_AREA
    arr = person_bgra.astype(np.float32) / 255.0
    a_src = arr[:, :, 3:4]
    pm_src = np.concatenate([arr[:, :, :3] * a_src, a_src], axis=2)
    if place is not None:
        r_, ox, oy = place
        h_s, w_s = pm_src.shape[:2]
        if r_ > 1.0:
            src, rx, ry = pm_src, r_, r_
        else:
            nw_i, nh_i = max(4, int(round(w_s * r_))), max(4, int(round(h_s * r_)))
            src = cv2.resize(pm_src, (nw_i, nh_i), interpolation=cv2.INTER_AREA)
            rx, ry = w_s * r_ / nw_i, h_s * r_ / nh_i
        # 像素中心约定与 cv2.resize 一致：源像素 i 的中心 → 目标 ox + (i + 0.5)·rx − 0.5
        M = np.float32([[rx, 0.0, ox + 0.5 * rx - 0.5], [0.0, ry, oy + 0.5 * ry - 0.5]])
        patch = cv2.warpAffine(src, M, (cw, ch), flags=cv2.INTER_LANCZOS4,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        alpha = np.clip(patch[:, :, 3:4], 0.0, 1.0)
        premul_bgr = np.clip(patch[:, :, :3], 0.0, 1.0)
        return premul_bgr, alpha
    rsz_pm = cv2.resize(pm_src, (nw, nh), interpolation=interp)
    patch = rsz_pm[sy0:sy0 + ch, sx0:sx0 + cw]
    alpha = np.clip(patch[:, :, 3:4], 0.0, 1.0)
    premul_bgr = np.clip(patch[:, :, :3], 0.0, 1.0)
    return premul_bgr, alpha


def get_base_look(fi: int, sw: dict) -> str:
    if fi < int(sw["L1_to_L2"]):
        return "L1"
    if fi < int(sw["L2_to_L3"]):
        return "L2"
    if fi < int(sw["L3_to_L4"]):
        return "L3"
    return "L4"


def composite_multilook_frame(
    bg_bgr: np.ndarray,
    turntables: dict,
    yaws: np.ndarray,
    matte_engine: CardTrackMatteMPS,
    fi: int,
    base_look: str,
    head_y_dst: float,
    scale_f: float,
    rest_body_h: float,
    subpixel: bool = False,
) -> tuple[np.ndarray, str]:
    H_out, W_out = bg_bgr.shape[:2]
    s_out = H_out / 3840.0

    tt_base = turntables[base_look]
    y_head_src = tt_base.y_head_src
    h_src = tt_base.h_src
    r = (rest_body_h * scale_f * s_out) / h_src

    sh, sw = tt_base.src_h, tt_base.src_w
    place = None
    if subpixel:
        # 亚像素：人物画布（尺寸 sw·r × sh·r）左上角在 (x0f, y0f)，不取整；ROI 取覆盖它的整数像素框。
        # 下游的 sx0 / sy0 / nw 变成浮点（ROI 原点在人物画布里的坐标），各区域公式不变。
        nw, nh = sw * r, sh * r
        x0f = W_out * 0.5 - nw * 0.5
        y0f = head_y_dst * s_out - y_head_src * r
        dx0, dy0 = max(0, int(math.floor(x0f))), max(0, int(math.floor(y0f)))
        cw = min(W_out, int(math.ceil(x0f + nw))) - dx0
        ch = min(H_out, int(math.ceil(y0f + nh))) - dy0
        sx0, sy0 = dx0 - x0f, dy0 - y0f
        place = (r, x0f - dx0, y0f - dy0)
    else:
        nw = max(4, int(round(sw * r)))
        nh = max(4, int(round(sh * r)))

        x_dst0 = int(round(W_out * 0.5 - nw * 0.5))
        y_dst0 = int(round(head_y_dst * s_out - y_head_src * r))

        sx0, sy0 = max(0, -x_dst0), max(0, -y_dst0)
        dx0, dy0 = max(0, x_dst0), max(0, y_dst0)
        cw = min(nw - sx0, W_out - dx0)
        ch = min(nh - sy0, H_out - dy0)
    if cw <= 0 or ch <= 0:
        return bg_bgr, base_look

    # Disjoint look windows matching the background giant cards' exact natural upward entry from 0px
    # (zero 1-frame pop-on!) while preventing exiting Look k-1 from overlapping entering Look k.
    LOOK_MATTE_WINDOWS = {
        "L1": (125, 259),
        "L2": (260, 393),
        "L3": (394, 526),
        "L4": (527, 669),
    }
    # Fix #3A: During the first 10 frames of each Look's fast entry, crop the 168.4px white PANTONE
    # paper header strip from the Track Matte (ramping smoothly back to 0.0 over frames +10..+16) so
    # invisible white paper against the white studio backdrop NEVER air-colors shoes (f129-131 / f395-397)
    # while preserving 100% full-card coverage during every hold segment!
    header_crop_by_look = {}
    for lk, (f_in, f_out) in LOOK_MATTE_WINDOWS.items():
        if f_in <= fi <= f_in + 16:
            if fi <= f_in + 10:
                header_crop_by_look[lk] = 1.0
            else:
                t_rel = (fi - (f_in + 10)) / 6.0
                header_crop_by_look[lk] = float(1.0 - t_rel * t_rel * (3.0 - 2.0 * t_rel))

    # During Beat 4 initial shoe entry (f125..f132), omit near-white pale blush Card 1
    # (11-2409 TCX, RGB 247,224,228 — visually invisible over white when motion-blurred!) so ONLY bold
    # Orange Card 0 triggers shoe/sock colorization -> 0% air-coloring on f130-f132!
    skip_card_indices_by_look = {"L1": {1}} if fi <= 132 else None

    raw_mattes = matte_engine.render_look_matte_roi(
        fi, dx0, dy0, dx0 + cw, dy0 + ch,
        header_crop_by_look=header_crop_by_look,
        skip_card_indices_by_look=skip_card_indices_by_look,
    )
    mattes = {
        lk: m_a for lk, m_a in raw_mattes.items()
        if lk in LOOK_MATTE_WINDOWS and LOOK_MATTE_WINDOWS[lk][0] <= fi <= LOOK_MATTE_WINDOWS[lk][1]
    }

    # Sample base look -> premultiplied B&W layer
    base_bgra = tt_base.sample_frame_adaptive(yaws, fi)
    base_pm_col, base_a = resize_crop_premul(base_bgra, nw, nh, sx0, sy0, cw, ch, r, place)
    safe_ba = np.where(base_a > 1e-3, base_a, 1.0)
    base_unpremul_col = np.where(base_a > 1e-3, np.clip(base_pm_col / safe_ba, 0.0, 1.0), 0.0)
    base_bw = make_editorial_bw_bgr(base_unpremul_col)
    fg_pm_bgr = base_bw * base_a
    fg_a = base_a.copy()

    # Vertical coordinate relative to full stabilized canvas (head_top=y_head_src*r, body_h=h_src*r)
    ys_src = (np.arange(ch, dtype=np.float32) + sy0)
    # Strictly separate collar-free back-of-head swap zone (0.115..0.148*h -> NEVER touches
    # shoulders or collars!) from face colorization zone (0.145..0.188*h -> covers chin/neck smoothly).
    y_hswap_hi = (y_head_src + 0.115 * h_src) * r
    y_hswap_lo = (y_head_src + 0.148 * h_src) * r
    head_swap_zone = np.clip((y_hswap_lo - ys_src) / max(1.0, y_hswap_lo - y_hswap_hi), 0.0, 1.0)[:, None, None]

    y_neck_hi = (y_head_src + 0.145 * h_src) * r
    y_neck_lo = (y_head_src + 0.188 * h_src) * r
    head_color_zone = np.clip((y_neck_lo - ys_src) / max(1.0, y_neck_lo - y_neck_hi), 0.0, 1.0)[:, None, None]

    active_tag = f"{base_look}(BW)"
    # Razor-clean 1-frame head handoff right at pure ~180° peak-blur back-of-head!
    # Eliminates all translucent double-crown hair halos (f532-533) & double-shoulder shelves (f265, f399-405)!
    HEAD_SWAP_FRAME = {
        "L2": 266,  # 186.2° pure back of black bob hair (12.1°/f blur)
        "L3": 400,  # 183.0° pure back of black bob hair (12.9°/f blur)
        "L4": 533,  # 193.2° pure back of black bob hair (18.0°/f blur)
    }
    for lk in ("L1", "L2", "L3", "L4"):
        if lk not in mattes or lk not in turntables:
            continue
        m3 = np.clip(mattes[lk], 0.0, 1.0)[..., None]

        # Entry-ONLY Face-Color Cohesion Lead-In (gated to fi <= f_in + 32 so exiting cards
        # at f524-526 NEVER leave scarf/collar colored in white air!) + gentler 3-frame warm-up ramp [0.10..0.62]!
        f_in_lk = LOOK_MATTE_WINDOWS[lk][0]
        m_col = m3
        if fi <= f_in_lk + 32:
            y_fc0 = (y_head_src + 0.075 * h_src) * r
            y_fc1 = (y_head_src + 0.165 * h_src) * r
            r_fc = (ys_src >= y_fc0) & (ys_src <= y_fc1)
            if r_fc.any():
                x_c = nw * 0.5 - sx0
                x_hw = 0.095 * h_src * r
                c0 = max(0, int(round(x_c - x_hw)))
                c1 = min(cw, int(round(x_c + x_hw)))
                if c1 > c0:
                    face_cov = float(m3[r_fc, c0:c1, 0].mean())
                    t_fc = float(np.clip((face_cov - 0.10) / (0.62 - 0.10), 0.0, 1.0))
                    m_face_lead = t_fc * t_fc * (3.0 - 2.0 * t_fc)
                    if m_face_lead > 1e-3:
                        m_col = np.maximum(m3, head_color_zone * m_face_lead)

        if lk == base_look:
            col_pm, col_a = base_pm_col, base_a
            active_tag = f"{lk}(Color)"
            fg_pm_bgr = fg_pm_bgr * (1.0 - m_col) + col_pm * m_col
            fg_a = fg_a * (1.0 - m3) + col_a * m3
        else:
            lk_bgra = turntables[lk].sample_frame_adaptive(yaws, fi)
            col_pm, col_a = resize_crop_premul(lk_bgra, nw, nh, sx0, sy0, cw, ch, r, place)
            active_tag = f"{base_look}->{lk}(Wipe)"
            # B&W version of incoming lk (used for collar-free 180° head handoff & L3->L4 lower-leg silhouette prep)
            safe_la = np.where(col_a > 1e-3, col_a, 1.0)
            lk_unpremul = np.where(col_a > 1e-3, np.clip(col_pm / safe_la, 0.0, 1.0), 0.0)
            lk_bw_pm = make_editorial_bw_bgr(lk_unpremul) * col_a

            head_w = np.zeros_like(head_swap_zone)
            if lk in HEAD_SWAP_FRAME and fi >= HEAD_SWAP_FRAME[lk]:
                head_w = head_swap_zone
                fg_pm_bgr = fg_pm_bgr * (1.0 - head_swap_zone) + lk_bw_pm * head_swap_zone
                fg_a      = fg_a      * (1.0 - head_swap_zone) + col_a    * head_swap_zone

            # For L3->L4 (f529+ while base_look == L3), L3's wide asymmetric rain boots
            # are 2x wider & ~90px off-axis from L4's slender heels. Switching the B&W base lower-leg
            # silhouette cleanly below L3's gray wrap skirt (y > 0.56*h) at peak 17.7°/f blur (f529)
            # eliminates split boots (f529), triple-boot ghost (f530), & floating black socks (f531)
            # while keeping the diagonal blue-card color wipe & upper skirt transformation 100% intact!
            leg_sw = np.zeros_like(head_swap_zone)
            if lk == "L4" and base_look == "L3" and fi >= 529:
                y_leg_hi = (y_head_src + 0.545 * h_src) * r
                y_leg_lo = (y_head_src + 0.585 * h_src) * r
                leg_sw = np.clip((ys_src - y_leg_hi) / max(1.0, y_leg_lo - y_leg_hi), 0.0, 1.0)[:, None, None]
                fg_pm_bgr = fg_pm_bgr * (1.0 - leg_sw) + lk_bw_pm * leg_sw
                fg_a      = fg_a      * (1.0 - leg_sw) + col_a    * leg_sw

            # Fix #3B: Crisp S-curve silhouette wipe for cross-look swaps (lk != base_look)
            t_sw = np.clip((m3 - 0.25) / (0.75 - 0.25), 0.0, 1.0)
            m_sil = t_sw * t_sw * (3.0 - 2.0 * t_sw)

            # On L1->L2 f265, prevent the rising card from slicing ONLY the bottom fringe
            # of L2's wide denim culottes (hem reaches ~0.798*h) into floating horizontal wings beside L1's narrow calves!
            if lk == "L2" and base_look == "L1" and fi == 265:
                y_hem_hi = (y_head_src + 0.818 * h_src) * r
                y_hem_lo = (y_head_src + 0.842 * h_src) * r
                below_hem = np.clip((ys_src - y_hem_hi) / max(1.0, y_hem_lo - y_hem_hi), 0.0, 1.0)[:, None, None]
                m_sil = m_sil * below_hem

            # Where base silhouette already matches lk (head_w or leg_sw), use smooth m_col / m3 for colorization!
            same_sil = np.maximum(head_w, leg_sw)
            m_eff = m_sil * (1.0 - same_sil) + m_col * same_sil
            fg_pm_bgr = fg_pm_bgr * (1.0 - m_eff) + col_pm * m_eff
            fg_a = fg_a * (1.0 - m_sil) + col_a * m_sil

    out = bg_bgr.copy()
    # Fix #5A: Ultra-whisper studio depth shadow (0.07 -> 0.03 so feet/legs have zero gray halo on pure white!)
    sh_ox, sh_oy = int(round(10 * s_out)), int(round(14 * s_out))
    a_sm = cv2.resize(fg_a[:, :, 0], (max(4, cw // 4), max(4, ch // 4)), interpolation=cv2.INTER_AREA)
    a_bl = cv2.GaussianBlur(a_sm, (0, 0), sigmaX=max(1.5, 5.5 * s_out))
    a_sh = cv2.resize(a_bl, (cw, ch), interpolation=cv2.INTER_LINEAR)
    sdx0, sdy0 = max(0, dx0 + sh_ox), max(0, dy0 + sh_oy)
    ssx0, ssy0 = max(0, -(dx0 + sh_ox)), max(0, -(dy0 + sh_oy))
    scw, sch = min(cw - ssx0, W_out - sdx0), min(ch - ssy0, H_out - sdy0)
    if scw > 0 and sch > 0:
        sh_w = a_sh[ssy0:ssy0 + sch, ssx0:ssx0 + scw, None] * 0.03
        roi_s = out[sdy0:sdy0 + sch, sdx0:sdx0 + scw].astype(np.float32)
        out[sdy0:sdy0 + sch, sdx0:sdx0 + scw] = np.clip(roi_s * (1.0 - sh_w), 0, 255).astype(np.uint8)

    roi = out[dy0:dy0 + ch, dx0:dx0 + cw].astype(np.float32)
    comp = roi * (1.0 - fg_a) + fg_pm_bgr * 255.0
    out[dy0:dy0 + ch, dx0:dx0 + cw] = np.clip(comp + 0.5, 0, 255).astype(np.uint8)
    return out, active_tag
