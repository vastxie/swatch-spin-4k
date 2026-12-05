"""渲染成片：背景色卡 + 四套转身人物 + 色卡即遮罩，输出 2160×3840 / 1080×1920，60000/1001 fps，670 帧。

和最终成片用的是同一套代码和参数（平滑运动蓝图、人物亚像素定位、非周期棉布纹、卡头 COLOR / #HEX）。

常用命令（在仓库根目录执行）：
  抽几帧看看     python scripts/render.py --png 180,300,598 --png-dir out/png
  整片（4K+1080） python scripts/render.py --dense-dir out/dense --out-4k out/4k.mp4 --out-1080 out/1080.mp4 --audio assets/music/bgm_lyria35_L2_108bpm.m4a
  分段渲染       python scripts/render.py --frames 0:168 --dense-dir out/dense --out-4k out/seg0.mp4
  先建密集表     python scripts/render.py --build-dense L1,L2,L3,L4 --dense-dir out/dense

说明：
  - 人物：先用 RIFE 把每套转身补成 0.5° 一张的密集表，清晰帧取准确角度，运动模糊在密集表上按快门积分。
    给了 --dense-dir 会把密集表存成磁盘文件（每套约 11 GB，四套约 45 GB），整片渲染建议这样做；
    不给就只在内存里缓存，适合抽帧检查。
  - 设备：有 CUDA 用 CUDA，Mac 上用 MPS，否则 CPU。整片 4K 在 Colab L4 上约 15 分钟（4 段并行）。
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BP_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, BP_DIR)

from colorcard import cards as pa  # noqa: E402
from colorcard import background as rb  # noqa: E402
from colorcard import compose as m1  # noqa: E402
from colorcard.card_matte import CardTrackMatteMPS  # noqa: E402

rr = m1.rr
FPS_NUM, FPS_DEN = 60000, 1001
TEX_CACHE = os.path.join(BP_DIR, "tex_cache")


# ---------------------------------------------------------------- 贴图缓存（卡面字体只在本机，Colab 读缓存）
def _cached(fn, name):
    def wrap(*a, **k):
        src = (a, sorted(k.items())) if pa.FABRIC_STYLE == "twill_v1" else (pa.FABRIC_STYLE, pa.FABRIC_GAIN, a, sorted(k.items()))
        if pa.LABEL_BRAND is not None:   # 换了卡头文字的另起键；原样 PANTONE 的键不变，旧缓存照用
            src = (src, "label", pa.LABEL_BRAND, sorted(pa.LABEL_NAMES.items()))
        key = hashlib.sha1(repr(src).encode()).hexdigest()[:16]
        p = os.path.join(TEX_CACHE, f"{name}_{key}.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            items = [z[f"a{i}"] for i in range(len(z.files))]
            items = [x.item() if x.ndim == 0 else x for x in items]
            return items[0] if len(items) == 1 else tuple(items)
        r = fn(*a, **k)
        os.makedirs(TEX_CACHE, exist_ok=True)
        rs = r if isinstance(r, tuple) else (r,)
        np.savez_compressed(p, **{f"a{i}": np.asarray(x if x is not None else 0) for i, x in enumerate(rs)})
        return r
    return wrap


rb.render_giant_card_rgba = _cached(pa.render_giant_card_rgba, "card")
rb.build_pinwheel_36_texture = _cached(pa.build_pinwheel_36_texture, "wheel")


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- 密集转台
class DenseTurntable:
    """把 CalibratedRifeTurntable 补成等角度密集表（node k ↔ yaw_ccw = k·step），提供按快门积分的采样。"""

    def __init__(self, tt, step, dense_dir=None, gpu_cache=96, readonly=False, min_src_step=2.5):
        self.tt = tt
        # 源帧抽稀：相邻保留帧至少相差 min_src_step 度。Seedance 转台在正面附近会「停住」（L1 正面 ±3° 挤了 15 帧，
        # 0.25°/帧），以及每 5 帧一张近乎重复的帧；按角度取帧时这些帧里的微小晃动会被逐帧放出来（停留时头部发颤）。
        # 去掉后由 RIFE 在保留帧之间补，转角映射仍用实测 theta。实测 2.5° 阈值下，
        # L1 停留段头部逐帧位移二阶差中位从 0.46 降到 0.10–0.15 px（L2–L4 持平或更低）；最大间隔约 9° 处 RIFE 中间帧无重影。
        th = np.asarray(tt.theta_raw, np.float64)
        keep = [0]
        for i in range(1, len(th)):
            if th[i] - th[keep[-1]] >= min_src_step or i == len(th) - 1:
                keep.append(i)
        self.keep = np.array(keep, np.int64)
        self.th_keep = th[self.keep]
        self.min_src_step = float(min_src_step)
        self.step = float(step)
        self.M = int(round(360.0 / self.step))
        self.H, self.W = tt.src_h, tt.src_w
        self.dev = tt.device
        # composite_multilook_frame 需要的属性
        self.y_head_src, self.h_src, self.src_h, self.src_w = tt.y_head_src, tt.h_src, tt.src_h, tt.src_w
        self.look = tt.look_name
        self.readonly = readonly
        self.mm, self.done = None, np.zeros(self.M, bool)
        if dense_dir:
            os.makedirs(dense_dir, exist_ok=True)
            p = os.path.join(dense_dir, f"{self.look}_step{self.step:g}_min{self.min_src_step:g}.npy")
            self.done_path = p + ".done.npy"
            if os.path.exists(p):
                self.mm = np.load(p, mmap_mode="r" if readonly else "r+")
                assert self.mm.shape == (self.M, self.H, self.W, 4)
                if os.path.exists(self.done_path):
                    self.done = np.load(self.done_path)
            elif not readonly:
                self.mm = np.lib.format.open_memmap(p, mode="w+", dtype=np.uint8, shape=(self.M, self.H, self.W, 4))
        self.mem = OrderedDict()           # 无磁盘表时的内存缓存
        self.gpu = OrderedDict()           # node → (4,H,W) uint8 RGBA on device
        self.gpu_max = gpu_cache
        self.shutter_scale = None          # 可选：fi → 快门系数（仅用于开场甩转）

    def save_done(self):
        if self.mm is not None and not self.readonly:
            self.mm.flush()
            np.save(self.done_path, self.done)

    def src_pair(self, yaw_ccw):
        """yaw → (源帧 a, 源帧 b, 插值比例)，只在抽稀后的保留帧之间插。"""
        tt = self.tt
        y = float(yaw_ccw) % 360.0
        t_target = y if tt.raw_dir == "CCW" else (360.0 - y) % 360.0
        p = float(np.interp(t_target, self.th_keep, np.arange(len(self.keep), dtype=np.float64)))
        j0 = int(math.floor(p))
        j1 = min(j0 + 1, len(self.keep) - 1)
        n = tt.N - 1
        return int(self.keep[j0]) % n, int(self.keep[j1]) % n, p - j0

    def rife_at(self, yaw_ccw):
        """准确角度上的 RIFE 帧（RGBA uint8）。不吸附原帧。"""
        tt = self.tt
        a, b, fr = self.src_pair(yaw_ccw)
        if fr < 1e-3 or a == b:
            return tt._get_rgba(a)
        if fr > 1 - 1e-3:
            return tt._get_rgba(b)
        out7 = tt.rife.interpolate_rgba(tt._get_t7(a), tt._get_t7(b), fr, scale_list=tt.rife_scales)
        return rr.tensor7_to_rgba_np(out7)

    def node(self, k):
        k %= self.M
        if self.mm is not None and self.done[k]:
            return self.mm[k]
        if k in self.mem:
            return self.mem[k]
        rgba = self.rife_at(k * self.step)
        if self.mm is not None and not self.readonly:
            self.mm[k] = rgba
            self.done[k] = True
        else:
            self.mem[k] = rgba
            if len(self.mem) > 64:
                self.mem.popitem(last=False)
        return rgba

    def node_gpu(self, k):
        k %= self.M
        if k in self.gpu:
            self.gpu.move_to_end(k)
            return self.gpu[k]
        t = torch.from_numpy(np.ascontiguousarray(self.node(k))).to(self.dev).permute(2, 0, 1).contiguous()
        self.gpu[k] = t
        if len(self.gpu) > self.gpu_max:
            self.gpu.popitem(last=False)
        return t

    def build_all(self, log_every=60):
        t0 = time.time()
        todo = [k for k in range(self.M) if not self.done[k]]
        # 按源帧顺序走，RIFE 的 7 通道缓存命中最高
        todo.sort(key=lambda k: self.tt.yaw_ccw_to_src_frame(k * self.step))
        for i, k in enumerate(todo):
            self.node(k)
            if (i + 1) % log_every == 0:
                self.save_done()
                print(f"  [{self.look}] dense {i + 1}/{len(todo)}  {(time.time() - t0) / (i + 1):.3f}s/node", flush=True)
        self.save_done()
        return time.time() - t0

    @staticmethod
    def _premul(t_u8):
        x = t_u8.float() / 255.0
        a = x[3:4]
        return torch.cat([x[:3] * a, a], 0)

    @torch.no_grad()
    def sample_frame_adaptive(self, yaw_arr, fi, shutter_frames=0.56):
        """与 CalibratedRifeTurntable 相同的接口与快门参数；返回 BGRA uint8。"""
        n_tot = len(yaw_arr)
        fp, fm = min(n_tot - 1, fi + 1), max(0, fi - 1)
        omega = abs(yaw_arr[fp] - yaw_arr[fm]) / max(1, fp - fm)
        crisp = self.rife_at(float(yaw_arr[fi]))
        if omega <= 2.2 or shutter_frames <= 0.0:
            return cv2.cvtColor(crisp, cv2.COLOR_RGBA2BGRA)
        t_ramp = float(np.clip((omega - 2.2) / (6.5 - 2.2), 0.0, 1.0))
        w_blur = t_ramp * t_ramp * (3.0 - 2.0 * t_ramp)
        t_fast = float(np.clip((omega - 7.5) / (14.0 - 7.5), 0.0, 1.0))
        sh_target = shutter_frames + (0.72 - shutter_frames) * (t_fast * t_fast * (3.0 - 2.0 * t_fast))
        sh_eff = sh_target * w_blur
        if self.shutter_scale is not None:
            sh_eff *= float(self.shutter_scale(fi))
        # 快门内角度轨迹在密集表上积分：细分到每 1/4 格一个采样点，线性分到相邻两个节点
        span = omega * sh_eff
        kt = int(np.clip(math.ceil(span / (self.step * 0.25)) + 1, 3, 600))
        weights = {}
        for u in np.linspace(-0.5 * sh_eff, 0.5 * sh_eff, kt):
            fu = float(np.clip(fi + u, 0.0, n_tot - 1.0))
            j0 = int(math.floor(fu))
            j1 = min(n_tot - 1, j0 + 1)
            fr = fu - j0
            y_u = float(yaw_arr[j0] * (1.0 - fr) + yaw_arr[j1] * fr) % 360.0
            x = y_u / self.step
            k0 = int(math.floor(x))
            a = x - k0
            weights[k0 % self.M] = weights.get(k0 % self.M, 0.0) + (1.0 - a)
            weights[(k0 + 1) % self.M] = weights.get((k0 + 1) % self.M, 0.0) + a
        wsum = sum(weights.values())
        acc = None
        for k, w in weights.items():
            if w <= 1e-6:
                continue
            pm = self._premul(self.node_gpu(k)) * (w / wsum)
            acc = pm if acc is None else acc + pm
        if w_blur < 0.999:
            c_t = torch.from_numpy(np.ascontiguousarray(crisp)).to(self.dev).permute(2, 0, 1)
            acc = self._premul(c_t) * (1.0 - w_blur) + acc * w_blur
        a = acc[3:4].clamp(0, 1)
        rgb = torch.where(a > 1e-3, (acc[:3] / a.clamp_min(1e-3)).clamp(0, 1), torch.zeros_like(acc[:3]))
        out = torch.cat([rgb, a], 0).mul(255.0).add(0.5).clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        return cv2.cvtColor(out, cv2.COLOR_RGBA2BGRA)

    def clear_caches(self):
        self.gpu.clear()
        self.mem.clear()
        self.tt.clear_caches()


# ---------------------------------------------------------------- 编码
def ffmpeg_enc(path, w, h, crf, level, maxrate=None, preset="slow"):
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    vf = ("scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p,"
          "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", f"{FPS_NUM}/{FPS_DEN}", "-i", "-", "-vf", vf,
           "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-profile:v", "high", "-level:v", level,
           "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    if maxrate:
        cmd += ["-maxrate", maxrate, "-bufsize", str(int(maxrate.rstrip("M")) * 2) + "M"]
    cmd += ["-movflags", "+faststart", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def load_all(args, device, need_turntables=True, dense_looks=None):
    bp = json.load(open(args.blueprint))
    pbp = json.load(open(args.person_bp))
    rife = rr.load_rife_model(device) if need_turntables else None
    tts = {}
    if need_turntables:
        for lk in ("L1", "L2", "L3", "L4"):
            sub = args.stab_subdir
            if not os.path.isdir(os.path.join(args.turntables_dir, lk, sub)):
                raise SystemExit(f"缺少转身帧：{os.path.join(args.turntables_dir, lk, sub)}（见 README「准备转身帧」）")
            tt = m1.CalibratedRifeTurntable(os.path.join(args.turntables_dir, lk, "calib.json"),
                                            os.path.join(args.turntables_dir, lk, sub), device, rife)
            # 建表时只打开本进程负责的那几套的磁盘表（并行建表时互不覆盖）
            ddir = args.dense_dir if (dense_looks is None or lk in dense_looks) else None
            tts[lk] = DenseTurntable(tt, args.step, ddir, gpu_cache=args.gpu_cache, readonly=args.readonly_dense,
                                     min_src_step=args.min_src_step)
    return bp, pbp, tts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blueprint", default=os.path.join(BP_DIR, "data", "motion_blueprint.json"))
    ap.add_argument("--person-bp", default=os.path.join(BP_DIR, "data", "person_blueprint.json"))
    ap.add_argument("--turntables-dir", default=os.path.join(BP_DIR, "turntables"))
    ap.add_argument("--rife-dir", default=None, help="含 flownet.pkl 的目录（默认 weights/rife_v4.25）")
    ap.add_argument("--dense-dir", default=None)
    ap.add_argument("--readonly-dense", action="store_true")
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--min-src-step", type=float, default=2.5, help="源帧抽稀阈值（度），0 = 不抽稀")
    ap.add_argument("--gpu-cache", type=int, default=96)
    ap.add_argument("--width", type=int, default=2160)
    ap.add_argument("--height", type=int, default=3840)
    ap.add_argument("--build-dense", default=None, help="L1/L2/L3/L4，可逗号分隔")
    ap.add_argument("--bake-textures", action="store_true")
    ap.add_argument("--frames", default=None, help="a:b（左闭右开）")
    ap.add_argument("--out-4k", default=None)
    ap.add_argument("--out-1080", default=None)
    ap.add_argument("--png", default=None, help="逗号分隔帧号：只出 PNG 小样")
    ap.add_argument("--png-dir", default="out/png", help="PNG 小样输出目录（默认 out/png）")
    ap.add_argument("--log-json", default=None)
    ap.add_argument("--audio", default=None, help="整片渲完后混入的音轨（如 assets/music/bgm_lyria35_L2_108bpm.m4a）")
    ap.add_argument("--subpixel", action=argparse.BooleanOptionalAction, default=True, help="人物亚像素定位（默认开；--no-subpixel 关）")
    ap.add_argument("--fabric", default="cotton_v2", choices=["twill_v1", "cotton_v2"], help="色卡布面纹理样式（默认非周期棉布纹 cotton_v2）")
    ap.add_argument("--fabric-gain", type=float, default=1.0, help="非周期棉布纹理强度")
    ap.add_argument("--label-brand", default="COLOR", help="卡头第一行文字，第二行固定是色值 #RRGGBB")
    ap.add_argument("--label-names", default=None, help="JSON：{色号: 第一行文字}，按卡单独起名（可选，配合 --label-brand）")
    ap.add_argument("--open-shutter-scale", type=float, default=1.0,
                    help="开场甩转（f<24，f24–30 渐回 1）的运动模糊快门系数（默认 1.0）")
    ap.add_argument("--stab-subdir", default="frames",
                    help="turntables/<套>/ 下的素材子目录：默认 frames（成片用的、已校正和调色的转身帧）")
    args = ap.parse_args()

    if args.rife_dir:
        rr.RIFE_DIR = Path(args.rife_dir)
    pa.FABRIC_STYLE = args.fabric
    pa.FABRIC_GAIN = args.fabric_gain
    if args.label_brand is not None:
        pa.LABEL_BRAND = args.label_brand
        if args.label_names:
            pa.LABEL_NAMES = json.load(open(args.label_names, encoding="utf-8"))
    device = pick_device()
    print(f"device={device}  torch={torch.__version__}", flush=True)

    if args.bake_textures:
        bp = json.load(open(args.blueprint))
        rb.BackgroundRenderer(bp, width=args.width, height=args.height)
        print("贴图缓存 →", TEX_CACHE, sorted(os.listdir(TEX_CACHE)))
        return

    if args.build_dense:
        looks = args.build_dense.split(",")
        bp, pbp, tts = load_all(args, device, dense_looks=set(looks))
        for lk in looks:
            dt = tts[lk].build_all()
            print(f"DENSE_DONE {lk} {tts[lk].M} nodes {dt / 60:.1f} min", flush=True)
        return

    bp, pbp, tts = load_all(args, device)
    if args.open_shutter_scale != 1.0:
        k = float(args.open_shutter_scale)
        fn = lambda fi: k if fi < 24 else (1.0 if fi >= 30 else k + (1.0 - k) * (fi - 24) / 6.0)
        for t in tts.values():
            t.shutter_scale = fn
    yaws = np.array(pbp["yaw_deg_per_frame"], np.float64)
    scales, head_ys = pbp["scale_per_frame"], pbp["head_y_per_frame"]
    rest_h = float(pbp["rest_body_height_px"])
    sw_map = pbp["outfit_base_switch_frames"]
    N = int(bp["source"]["n_frames"])
    W, H = args.width, args.height
    renderer = rb.BackgroundRenderer(bp, width=W, height=H)
    matte = CardTrackMatteMPS(bp, width=W, height=H, card_shutter=0.75)

    def frame(fi):
        bg = cv2.cvtColor(renderer.render_frame_rgb(fi), cv2.COLOR_RGB2BGR)
        bl = m1.get_base_look(fi, sw_map)
        comp, tag = m1.composite_multilook_frame(bg, tts, yaws, matte, fi, bl, head_ys[fi], scales[fi], rest_h,
                                                 subpixel=args.subpixel)
        return comp, tag

    if args.png:
        os.makedirs(args.png_dir, exist_ok=True)
        for fi in [int(x) for x in args.png.split(",")]:
            t0 = time.time()
            comp, tag = frame(fi)
            cv2.imwrite(os.path.join(args.png_dir, f"f{fi:03d}.png"), comp)
            print(f"  f{fi} {tag} {time.time() - t0:.1f}s", flush=True)
        for t in tts.values():
            t.save_done()
        return

    a, b = (int(x) for x in (args.frames or f"0:{N}").split(":"))
    b = min(b, N)
    p4 = ffmpeg_enc(args.out_4k, W, H, 14, "5.2") if args.out_4k else None
    p1 = ffmpeg_enc(args.out_1080, 1080, 1920, 16, "4.2", maxrate="30M") if args.out_1080 else None
    t0 = time.time()
    tags = {}
    last_look = None
    for fi in range(a, b):
        comp, tag = frame(fi)
        tags[fi] = tag
        if p4:
            p4.stdin.write(comp.tobytes())
        if p1:
            p1.stdin.write(cv2.resize(comp, (1080, 1920), interpolation=cv2.INTER_AREA).tobytes())
        bl = m1.get_base_look(fi, sw_map)
        if last_look and bl != last_look:
            tts[last_look].clear_caches()   # 上一套已不再出现，释放显存/内存
        last_look = bl
        if (fi - a + 1) % 20 == 0 or fi == b - 1:
            dt = time.time() - t0
            print(f"DONE_SEG frames {a}:{fi + 1}  {dt:.0f}s  {(fi - a + 1) / dt:.2f} fps", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps":
                torch.mps.empty_cache()
    for p in (p4, p1):
        if p:
            p.stdin.close()
            if p.wait() != 0:
                raise SystemExit("ffmpeg 编码失败")
    if args.audio:
        for out in (args.out_4k, args.out_1080):
            if not out:
                continue
            tmp = out + ".noaudio.mp4"
            os.replace(out, tmp)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-i", args.audio, "-map", "0:v:0", "-map", "1:a:0",
                            "-c", "copy", "-shortest", "-movflags", "+faststart", out], check=True)
            os.remove(tmp)
    if args.log_json:
        if os.path.dirname(args.log_json):
            os.makedirs(os.path.dirname(args.log_json), exist_ok=True)
        json.dump({"frames": [a, b], "seconds": round(time.time() - t0, 1), "device": str(device), "tags": tags},
                  open(args.log_json, "w"), ensure_ascii=False)
    print(f"SEG_FINISHED {a}:{b} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
