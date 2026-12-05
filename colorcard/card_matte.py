"""「色卡即遮罩」：每一帧把当前这一套的 3 张巨幅色卡（带运动模糊）的透明通道取并集，当作彩色人物层的窗口。

色卡飞到人物身后哪里，哪里就显出彩色；色卡离开，那一块就退回黑白。不需要手画任何擦除斜线。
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

class CardTrackMatteMPS:
    """Fast GPU (MPS) sub-frame motion-blurred union-alpha rasterizer for each Look's 3 giant Pantone cards."""
    def __init__(self, bp: dict, width: int, height: int, card_shutter: float = 0.75):
        self.W = width
        self.H = height
        self.s_out = height / float(bp["source"]["ref_height"])
        self.N = int(bp["source"]["n_frames"])
        self.card_shutter = card_shutter
        self.device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

        can = bp["giant_cards"]["canonical_4k"]
        self.Wc = float(can["W_card"])
        self.Hc = float(can["H_card"])
        self.Hh = float(can.get("H_hdr", 168.43))

        self.looks = []
        for lk_obj in bp["giant_cards"]["looks"]:
            lk_cards = []
            for c_e in lk_obj["cards"]:
                f0, f1 = c_e["f_active"]
                dx = np.full(self.N, np.nan, dtype=np.float64)
                cy = np.full(self.N, np.nan, dtype=np.float64)
                ang = np.full(self.N, np.nan, dtype=np.float64)
                for row in c_e["pose_dx_cy_ang"]:
                    fi, dxi, cyi, angi = row
                    dx[fi], cy[fi], ang[fi] = dxi, cyi, angi
                fr0, fr1 = c_e.get("f_render", [f0, f1])  # 卡片从 f_render 起才计入遮罩
                lk_cards.append({"f0": f0, "f1": f1, "fr0": fr0, "fr1": fr1, "dx": dx, "cy": cy, "ang": ang})
            self.looks.append({"look": lk_obj["look"], "cards": lk_cards})

    @torch.no_grad()
    def render_look_matte_roi(
        self,
        f: int,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        header_crop_by_look: dict = None,
        skip_card_indices_by_look: dict = None,
    ) -> dict:
        """Compute exact motion-blurred giant-card union alpha ONLY inside mannequin ROI [y0:y1, x0:x1].
        header_crop_by_look: optional dict {look_name: frac in [0, 1]} excluding the white PANTONE header
        strip (top H_hdr px of each card) during fast entry so white paper never air-colors shoes!
        skip_card_indices_by_look: optional dict {look_name: set of card indices} to omit pale/near-white
        leading cards during early entry frames (e.g. L1 pale blush card[1] before bold orange hits shoes).
        Returns dict {look_name: (H_roi, W_roi) float32 numpy array in [0, 1]} for any Look active on frame f!
        """
        rh, rw = y1 - y0, x1 - x0
        if rh <= 0 or rw <= 0:
            return {}

        # Compute at half ROI res (still ~2px 4K precision, 4x faster!) then bilinear upscale
        sh_r = max(4, rh // 2)
        sw_r = max(4, rw // 2)
        ys = torch.linspace(y0 + 0.5, y1 - 0.5, sh_r, device=self.device, dtype=torch.float32)
        xs = torch.linspace(x0 + 0.5, x1 - 0.5, sw_r, device=self.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")

        hw = 0.5 * self.Wc * self.s_out
        hh = 0.5 * self.Hc * self.s_out
        hh_hdr = self.Hh * self.s_out
        aa_px = max(2.0, 4.0 * self.s_out)

        out_mattes = {}
        for lk_obj in self.looks:
            lk = lk_obj["look"]
            cards = lk_obj["cards"]
            if not any(c["fr0"] <= f <= c["fr1"] for c in cards):
                continue

            h_crop = float(header_crop_by_look.get(lk, 0.0)) if header_crop_by_look else 0.0
            skip_idx = skip_card_indices_by_look.get(lk, set()) if skip_card_indices_by_look else set()
            v_min = -hh + h_crop * hh_hdr
            v_max = hh

            union_a = torch.zeros((sh_r, sw_r), device=self.device, dtype=torch.float32)
            any_hit = False
            for ci, c in enumerate(cards):
                if ci in skip_idx:
                    continue
                f0, f1 = c["f0"], c["f1"]
                if not (c["fr0"] <= f <= c["fr1"]) or np.isnan(c["cy"][f]):
                    continue
                fp, fm = min(f1, f + 1), max(f0, f - 1)
                dt = max(1, fp - fm)
                vy = abs(c["cy"][fp] - c["cy"][fm]) / dt if not (np.isnan(c["cy"][fp]) or np.isnan(c["cy"][fm])) else 0.0
                va = abs(c["ang"][fp] - c["ang"][fm]) / dt if not (np.isnan(c["ang"][fp]) or np.isnan(c["ang"][fm])) else 0.0
                v_eff = vy + 700.0 * math.radians(va)
                if v_eff < 5.0 or self.card_shutter <= 0.0:
                    us = [0.0]
                else:
                    K = int(np.clip(math.ceil(v_eff * self.card_shutter / 10.0), 5, 19))
                    us = np.linspace(-0.5 * self.card_shutter, 0.5 * self.card_shutter, K).tolist()

                card_a_acc = torch.zeros((sh_r, sw_r), device=self.device, dtype=torch.float32)
                n_u = 0
                for u in us:
                    fu = float(np.clip(f + u, f0, f1))
                    i0 = int(math.floor(fu))
                    i1 = min(f1, i0 + 1)
                    fr = fu - i0
                    if np.isnan(c["cy"][i0]) or np.isnan(c["cy"][i1]):
                        continue
                    cx_u = self.W * 0.5 + (c["dx"][i0] * (1.0 - fr) + c["dx"][i1] * fr) * self.s_out
                    cy_u = (c["cy"][i0] * (1.0 - fr) + c["cy"][i1] * fr) * self.s_out
                    ang_u = math.radians(c["ang"][i0] * (1.0 - fr) + c["ang"][i1] * fr)
                    ca, sa = math.cos(ang_u), math.sin(ang_u)
                    dx_g = gx - cx_u
                    dy_g = gy - cy_u
                    u_loc = dx_g * ca + dy_g * sa
                    v_loc = -dx_g * sa + dy_g * ca
                    # Crisp anti-aliased signed-distance box alpha (optionally excluding white top header strip)
                    ax = torch.clamp((hw - torch.abs(u_loc)) / aa_px + 0.5, 0.0, 1.0)
                    if h_crop > 1e-4:
                        ay = torch.clamp((v_loc - v_min) / aa_px + 0.5, 0.0, 1.0) * torch.clamp((v_max - v_loc) / aa_px + 0.5, 0.0, 1.0)
                    else:
                        ay = torch.clamp((hh - torch.abs(v_loc)) / aa_px + 0.5, 0.0, 1.0)
                    card_a_acc = card_a_acc + (ax * ay)
                    n_u += 1
                if n_u > 0:
                    ca_avg = card_a_acc / float(n_u)
                    union_a = union_a + ca_avg * (1.0 - union_a)
                    any_hit = True

            if any_hit:
                m_np = union_a.cpu().numpy()
                if float(m_np.max()) > 1e-3:
                    out_mattes[lk] = cv2.resize(m_np, (rw, rh), interpolation=cv2.INTER_LINEAR)
        return out_mattes
