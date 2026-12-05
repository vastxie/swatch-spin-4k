"""色卡贴图：12 张巨幅色卡与底部 36 色扇轮的程序化绘制（棉布纹理、锯齿边、卡头文字）。

卡头默认写「COLOR / #RRGGBB」。卡的编号沿用从参考视频里读到的色号，只作为内部标识和纹理随机种子，
不会画到画面上。
"""
import os
import math
import zlib
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import os as _os


def _pick_font():
    """卡头字体。成片用的是 macOS 自带的 Helvetica Neue Bold；仓库里的 tex_cache/ 已经烘焙好成片用的全部贴图，
    渲染默认直接读缓存，不需要这个字体。只有改了色卡或卡头文字、需要重新烘焙时才会用到。
    可用环境变量 COLORCARD_FONT=/path/to/font.ttf[:index] 指定。"""
    env = _os.environ.get("COLORCARD_FONT")
    if env:
        path, _, idx = env.partition(":")
        return path, int(idx or 0)
    for path, idx in (("/System/Library/Fonts/HelveticaNeue.ttc", 1),
                      ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
                      ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0)):
        if _os.path.exists(path):
            return path, idx
    return "DejaVuSans-Bold.ttf", 0   # 交给 Pillow 自己找


FONT_PATH, FONT_BOLD_IDX = _pick_font()

# Authentic 36-swatch Pantone TCX codes mapped directly to slots 0..35 read from the reference video.
# (identifiers only; labels are rendered as COLOR / #HEX)
WHEEL_36_CODES = [
    "17-1654 TCX",  # 00 crimson rose  (read from f185)
    "18-1655 TCX",  # 01 berry red     (read from f185)
    "18-2043 TCX",  # 02 magenta rose  (read from f085/f100)
    "18-2333 TCX",  # 03 vivid fuchsia
    "18-2527 TCX",  # 04 orchid pink
    "18-2929 TCX",  # 05 bright magenta
    "18-3230 TCX",  # 06 radiant orchid
    "18-3331 TCX",  # 07 violet purple
    "18-3531 TCX",  # 08 royal purple
    "18-3633 TCX",  # 09 deep violet
    "18-3838 TCX",  # 10 ultra violet
    "18-3943 TCX",  # 11 indigo violet (read tail '...43 TCX' f313)
    "18-3949 TCX",  # 12 deep indigo   (read from f313)
    "18-3945 TCX",  # 13 cobalt blue   (read from f313/f598)
    "18-4143 TCX",  # 14 royal blue    (read from f313/f598)
    "17-4139 TCX",  # 15 cerulean blue (read from f313/f598)
    "16-4526 TCX",  # 16 sky cyan      (read from f313/f598)
    "15-4720 TCX",  # 17 turquoise     (read from f313/f598)
    "15-4825 TCX",  # 18 teal cyan     (read from f313/f598)
    "14-5125 TCX",  # 19 aqua mint     (read from f598)
    "15-5519 TCX",  # 20 seafoam green (read prefix '15-55...' f598)
    "15-5728 TCX",  # 21 mint emerald
    "15-5829 TCX",  # 22 kelly mint
    "15-6123 TCX",  # 23 spring green
    "15-6340 TCX",  # 24 vivid green
    "15-6442 TCX",  # 25 grass green
    "14-0156 TCX",  # 26 bright leaf
    "14-0244 TCX",  # 27 fresh lime
    "14-0452 TCX",  # 28 lime punch    (read from f455)
    "14-0446 TCX",  # 29 yellow green  (read from f455)
    "13-0643 TCX",  # 30 chartreuse    (read from f455)
    "15-0646 TCX",  # 31 mustard olive (read from f185/f455)
    "16-1054 TCX",  # 32 ochre gold    (read from f185/f455)
    "16-1140 TCX",  # 33 caramel       (read from f000/f185/f455)
    "17-1353 TCX",  # 34 terracotta    (read from f085/f185/f455)
    "17-1452 TCX",  # 35 brick coral   (read from f085/f185)
]


# 布面纹理样式：twill_v1 = 早期周期斜纹（±2 级正弦 + 噪声）；
# cotton_v2 = 默认非周期棉布纹（按原片 1:1 实测：中间调相对起伏约 2.8%、浅色约 0.7%，1–4 px 细纤维为主 + 竹节，不出摩尔纹）。
FABRIC_STYLE = "twill_v1"
FABRIC_GAIN = 1.0          # cotton_v2 的整体强度（按渲染、编码后的实测校准）
FABRIC_CARD_GAIN = 1.8     # 巨卡额外增益：巨卡贴图 1:1、渲染时旋转重采样把细纹削掉约一半（扇轮贴图 1.65 倍密度，不需要）
# 卡头文字（默认使用通用标签避免商标争议）。None = 原样「PANTONE® / 色号」；字符串 = 第一行换成这个词、第二行换成色值 #RRGGBB，
# 不画 ®。LABEL_NAMES 可按色号给第一行单独起名（如中文色名），没给的用 LABEL_BRAND。第一行含非 ASCII 字符时用冬青黑体 W6。
LABEL_BRAND = "COLOR"   # 卡头第一行文字，第二行是色值 #RRGGBB
LABEL_NAMES = {}
CJK_FONT = tuple(_os.environ.get("COLORCARD_CJK_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc:2").rsplit(":", 1))
CJK_FONT = (CJK_FONT[0], int(CJK_FONT[1]))   # 卡头写中文时才用


def _unit(x):
    x = x - x.mean()
    return x / (x.std() + 1e-6)


def _make_cotton_v2(w: int, h: int, rgb: tuple, seed_str: str, pxs: float = 1.0, gain: float = 1.0) -> np.ndarray:
    """非周期棉布纹理。pxs = 贴图像素 / 屏幕像素（巨卡 1.0，扇轮 tex_scale），纹理尺度按屏幕像素定义。"""
    seed = zlib.crc32((seed_str + "_cotton_v2").encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)

    def blur_noise(sx, sy):
        n = rng.standard_normal((h, w)).astype(np.float32)
        return _unit(cv2.GaussianBlur(n, (0, 0), sigmaX=max(0.3, sx * pxs), sigmaY=max(0.3, sy * pxs)))

    speck = blur_noise(0.5, 0.5)        # 细颗粒杂斑（原片橙卡的「混色」感）
    warp = blur_noise(0.45, 1.6)        # 经纱细纤维（竖向拉长）
    weft = blur_noise(1.6, 0.45)        # 纬纱细纤维
    slub = blur_noise(1.0, 6.0)         # 竹节：沿经纱方向的粗细不匀
    heather = blur_noise(5.0, 5.0)      # 很淡的混色
    n = _unit(0.55 * speck + 0.55 * warp + 0.45 * weft + 0.25 * slub + 0.20 * heather)

    base = np.array(rgb, dtype=np.float32)
    lum = float(0.299 * base[0] + 0.587 * base[1] + 0.114 * base[2])
    # 原片实测：中间调（L≈130）相对起伏约 2.8%，浅色（L≈230）编码后几乎是平的 → 浅色端压到约 0.15%
    rel = float(np.clip(0.0015 + 0.026 * (233.0 - lum) / 100.0, 0.0015, 0.05)) * FABRIC_GAIN * gain
    grad = np.linspace(1.6, -1.6, h, dtype=np.float32)[:, None, None]       # 柔和的上下打光渐变
    tex = base[None, None, :] * (1.0 + rel * n[..., None]) + grad
    return np.clip(tex + 0.5, 0, 255).astype(np.uint8)


def _make_cotton_twill(w: int, h: int, rgb: tuple, seed_str: str, pxs: float = 1.0) -> np.ndarray:
    """Generate crisp, fine matte woven cotton canvas/twill texture matching 1:1 4K Pantone TCX fabric (zero blotchiness!)."""
    if FABRIC_STYLE == "cotton_v2":
        return _make_cotton_v2(w, h, rgb, seed_str, pxs, gain=1.0 if pxs != 1.0 else FABRIC_CARD_GAIN)
    seed = zlib.crc32(seed_str.encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Crisp fine woven canvas/twill threads (authentic uniform textile micro-structure)
    twill = np.sin(2.0 * np.pi * (xx * 0.72 + yy * 0.72) / 4.2) * 2.2
    warp = np.sin(2.0 * np.pi * xx / 3.0) * 2.1
    weft = np.sin(2.0 * np.pi * yy / 3.2) * 2.1

    # Very subtle yarn-level micro grain + whisper-light shading (NO blotchy low-freq clouds!)
    low = rng.normal(0.0, 0.55, (max(8, h // 24), max(8, w // 24))).astype(np.float32)
    low = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
    micro = rng.normal(0.0, 2.4, (h, w)).astype(np.float32)

    # Gentle top-to-bottom studio lighting falloff (±2.0 lum)
    grad = np.linspace(1.6, -1.6, h, dtype=np.float32)[:, None]

    delta = (twill + warp + weft + low + micro + grad)[..., None]
    base = np.array(rgb, dtype=np.float32)[None, None, :]
    tex = np.clip(base + delta, 0, 255).astype(np.uint8)
    return tex


def _make_zigzag_fabric_mask(w: int, h: int, margin_outer: float, tooth_depth: float, tooth_pitch: float, ss: int = 2) -> np.ndarray:
    """2x-supersampled crisp pinking-shear zigzag mask (alpha 0..255 uint8) along left & right vertical edges.
    Straight cut at top (y=0) and bottom (y=h).
    margin_outer: distance from card paper edge to outer tooth tips.
    """
    W2, H2 = int(round(w * ss)), int(round(h * ss))
    m_out = margin_outer * ss
    td = tooth_depth * ss
    tp = max(4.0, tooth_pitch * ss)

    n_teeth = max(4, int(round(H2 / tp)))
    step = H2 / n_teeth

    # Build polygon clockwise: top-left -> top-right -> right zigzag down -> bottom-right -> bottom-left -> left zigzag up
    pts = []
    # Top edge (left to right)
    pts.append((m_out + td * 0.5, 0.0))
    pts.append((W2 - m_out - td * 0.5, 0.0))

    # Right zigzag going down from y=0 to H2
    for i in range(n_teeth):
        y0 = i * step
        ym = (i + 0.5) * step
        y1 = (i + 1.0) * step
        pts.append((W2 - m_out, ym))            # outer tip
        pts.append((W2 - m_out - td, y1))       # inner valley

    # Bottom edge (right to left)
    pts.append((m_out + td, H2))

    # Left zigzag going up from y=H2 to 0
    for i in range(n_teeth - 1, -1, -1):
        y0 = i * step
        ym = (i + 0.5) * step
        pts.append((m_out, ym))                 # outer tip
        pts.append((m_out + td, y0))            # inner valley

    mask2 = np.zeros((H2, W2), dtype=np.uint8)
    poly = np.round(np.array(pts, dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(mask2, [poly], 255, lineType=cv2.LINE_AA)
    mask = cv2.resize(mask2, (w, h), interpolation=cv2.INTER_AREA)
    return mask


def _draw_label_header(img_pil, code, rgb, x0, y0, hdr_h, font_size):
    """LABEL_BRAND 模式：第一行自有词（或 LABEL_NAMES[code]），第二行色值 #RRGGBB；排版同原卡头。"""
    draw = ImageDraw.Draw(img_pil)
    t1 = LABEL_NAMES.get(code, LABEL_BRAND)
    t2 = "#%02X%02X%02X" % tuple(int(v) for v in rgb[:3])
    f1 = (ImageFont.truetype(CJK_FONT[0], font_size, index=CJK_FONT[1]) if any(ord(ch) > 127 for ch in t1)
          else ImageFont.truetype(FONT_PATH, font_size, index=FONT_BOLD_IDX))
    f2 = ImageFont.truetype(FONT_PATH, font_size, index=FONT_BOLD_IDX)
    ink = (18, 18, 18, 255)
    b1 = draw.textbbox((0, 0), t1, font=f1)
    b2 = draw.textbbox((0, 0), t2, font=f2)
    h1, h2 = b1[3] - b1[1], b2[3] - b2[1]
    gap = int(round(font_size * 0.24))
    top = y0 + int(round((hdr_h - (h1 + gap + h2)) * 0.50))
    draw.text((x0, top - b1[1]), t1, font=f1, fill=ink)
    draw.text((x0, top + h1 + gap - b2[1]), t2, font=f2, fill=ink)


def _draw_pantone_header(img_pil: Image.Image, code: str, x0: int, y0: int, hdr_h: int, font_size: int, rgb=None):
    """Draw crisp authentic two-line Helvetica Neue Bold 'PANTONE® / XX-XXXX TCX' on paper header."""
    if LABEL_BRAND is not None:
        return _draw_label_header(img_pil, code, rgb, x0, y0, hdr_h, font_size)
    draw = ImageDraw.Draw(img_pil)
    font_main = ImageFont.truetype(FONT_PATH, font_size, index=FONT_BOLD_IDX)
    font_reg = ImageFont.truetype(FONT_PATH, max(12, int(round(font_size * 0.44))), index=FONT_BOLD_IDX)
    ink = (18, 18, 18, 255)

    # Measure line heights to vertically center inside hdr_h
    b1 = draw.textbbox((0, 0), "PANTONE", font=font_main)
    b2 = draw.textbbox((0, 0), code, font=font_main)
    h1 = b1[3] - b1[1]
    h2 = b2[3] - b2[1]
    gap = int(round(font_size * 0.24))
    total_h = h1 + gap + h2
    ty1 = y0 + int(round((hdr_h - total_h) * 0.50)) - b1[1]
    ty2 = y0 + int(round((hdr_h - total_h) * 0.50)) + h1 + gap - b2[1]

    draw.text((x0, ty1), "PANTONE", font=font_main, fill=ink)
    # Superscript ® right after PANTONE
    w_pan = b1[2] - b1[0]
    draw.text((x0 + w_pan + int(round(font_size * 0.04)), ty1 + int(round(b1[1] * 0.7))), "®", font=font_reg, fill=ink)
    draw.text((x0, ty2), code, font=font_main, fill=ink)


def render_giant_card_rgba(
    rgb: tuple,
    code: str,
    W_card: int = 860,
    H_card: int = 1120,
    H_hdr: int = 178,
    margin_outer: float = 2.0,
    tooth_depth: float = 16.0,
    tooth_pitch: float = 42.5,
    paper_rgb: tuple = (242, 242, 242),
    pad: int = 24,
) -> np.ndarray:
    """Render one ultra-crisp 4K giant Pantone TCX cotton swatch card as premultiplied-ready RGBA uint8 (H+2*pad, W+2*pad, 4).
    Note: padding of `pad` pixels on all 4 sides holds clean anti-aliased edge + ultra-subtle contact shadow!
    """
    W_tot = W_card + 2 * pad
    H_tot = H_card + 2 * pad
    out = np.zeros((H_tot, W_tot, 4), dtype=np.uint8)

    # 1. Paper base (#EFEFEF + subtle studio grain)
    seed = zlib.crc32((code + "_paper").encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    grain = rng.normal(0.0, 1.1, (H_card, W_card, 1)).astype(np.float32)
    paper = np.clip(np.array(paper_rgb, dtype=np.float32)[None, None, :] + grain, 0, 255).astype(np.uint8)

    # 2. Cotton twill fabric patch + pinking-shear zigzag mask
    H_fab = H_card - H_hdr
    fab_rgb = _make_cotton_twill(W_card, H_fab, rgb, code)
    fab_alpha = _make_zigzag_fabric_mask(W_card, H_fab, margin_outer=margin_outer, tooth_depth=tooth_depth, tooth_pitch=tooth_pitch, ss=2)

    # Micro contact shadow of cotton fabric resting on paper card (1.5px offset, 3px blur, 15% opacity)
    sh = cv2.GaussianBlur(fab_alpha.astype(np.float32) / 255.0, (0, 0), sigmaX=1.6)
    sh_shift = np.zeros_like(sh)
    sh_shift[2:, :] = sh[:-2, :]
    paper_sub = paper[H_hdr:, :, :].astype(np.float32)
    paper_sub *= (1.0 - 0.14 * sh_shift[..., None])

    # Composite cotton fabric over paper
    fa = (fab_alpha.astype(np.float32) / 255.0)[..., None]
    comp_bot = paper_sub * (1.0 - fa) + fab_rgb.astype(np.float32) * fa
    card_rgb = paper.copy()
    card_rgb[H_hdr:, :, :] = np.clip(comp_bot, 0, 255).astype(np.uint8)

    # 3. Crisp typography on paper header
    card_rgba = np.dstack([card_rgb, np.full((H_card, W_card), 255, dtype=np.uint8)])
    pil_card = Image.fromarray(card_rgba, mode="RGBA")
    # Font size proportional to header height (measured ~52px on 175px header in 4K!)
    fsize = int(round(H_hdr * 0.275))
    x_inset = int(round(W_card * 0.048))
    _draw_pantone_header(pil_card, code, x0=x_inset, y0=0, hdr_h=H_hdr, font_size=fsize, rgb=rgb)
    card_rgba = np.array(pil_card)

    # 4. Place inside padded canvas with ultra-subtle card contact shadow (only 7% opacity, 10px blur!)
    card_mask = np.zeros((H_tot, W_tot), dtype=np.float32)
    card_mask[pad:pad + H_card, pad:pad + W_card] = 1.0
    sh_card = cv2.GaussianBlur(card_mask, (0, 0), sigmaX=7.0)
    # Shadow only outside card (dark neutral gray, 7% max alpha)
    sh_alpha = np.clip(sh_card * 0.075 * 255.0, 0, 255).astype(np.uint8)
    out[:, :, 0:3] = 20
    out[:, :, 3] = sh_alpha
    # Stamp crisp card on top
    out[pad:pad + H_card, pad:pad + W_card] = card_rgba
    return out


def render_wheel_swatch_rgba(
    rgb: tuple,
    code: str,
    w_px: int,
    h_px: int,
    hdr_h: int,
    tex_scale: float = 1.65,
    paper_rgb: tuple = (244, 244, 244),
) -> np.ndarray:
    """Render one high-res full-size wheel swatch card (858x1093 rest px -> scaled by tex_scale)."""
    seed = zlib.crc32((code + "_w").encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    grain = rng.normal(0.0, 0.9, (h_px, w_px, 1)).astype(np.float32)
    paper = np.clip(np.array(paper_rgb, dtype=np.float32)[None, None, :] + grain, 0, 255).astype(np.uint8)

    h_fab = h_px - hdr_h
    fab_rgb = _make_cotton_twill(w_px, h_fab, rgb, code + "_wheel", pxs=tex_scale)
    # Tooth proportions in rest-4K pixels scaled directly by tex_scale:
    # Measured from f040/f060/f185 1:1 4K crops: pitch=39.2px, depth=22.0px, crisp left margin=2.5px
    fab_alpha = _make_zigzag_fabric_mask(
        w_px, h_fab,
        margin_outer=2.5 * tex_scale,
        tooth_depth=22.0 * tex_scale,
        tooth_pitch=39.2 * tex_scale,
        ss=2,
    )
    sh = cv2.GaussianBlur(fab_alpha.astype(np.float32) / 255.0, (0, 0), sigmaX=max(1.0, 1.5 * tex_scale))
    sh_s = np.zeros_like(sh)
    off_y = max(1, int(round(2 * tex_scale)))
    sh_s[off_y:, :] = sh[:-off_y, :]
    p_sub = paper[hdr_h:, :, :].astype(np.float32) * (1.0 - 0.14 * sh_s[..., None])
    fa = (fab_alpha.astype(np.float32) / 255.0)[..., None]
    card_rgb = paper.copy()
    card_rgb[hdr_h:, :, :] = np.clip(p_sub * (1.0 - fa) + fab_rgb.astype(np.float32) * fa, 0, 255).astype(np.uint8)

    card_rgba = np.dstack([card_rgb, np.full((h_px, w_px), 255, dtype=np.uint8)])
    pil_c = Image.fromarray(card_rgba, mode="RGBA")
    fsize = int(round(hdr_h * 0.285))
    x_in = int(round(24.0 * tex_scale))
    _draw_pantone_header(pil_c, code, x0=x_in, y0=0, hdr_h=hdr_h, font_size=fsize, rgb=rgb)
    return np.array(pil_c)


def build_pinwheel_36_texture(
    swatches_rgb: list,
    swatches_codes: list = None,
    r_off_rest: float = 562.0,
    s_hdr_rest: float = 1583.0,
    hdr_h_rest: float = 168.0,
    s_bot_rest: float = 490.0,
    w_card_rest: float = 858.0,
    tex_scale: float = 1.65,
) -> tuple:
    """Pre-bake the ENTIRE 36-swatch canted pinwheel as one ultra-sharp RGBA texture!
    EXACT verified geometry from f040/f060/f185 1:1 4K forensic crops:
      - 36 identical full-size Pantone TCX cards (858 x 1093 rest px) at exact 10.000° pitch!
      - Card k's straight LEFT paper edge is at angle phi_k = k * 10.0° offset by -r_off_rest (-562px)
      - Card k spans s in [s_bot_rest=490.0 .. s_hdr_rest=1583.0] -> exact 90° crisp inner spiral cut at s=490px!
      - Mathematically EXACT cyclic shingle Z-order (k+1 ALWAYS over k mod 36 everywhere around 360°)
        via 4-quadrant opposite-seam compositing (zero slot-0 scissor overlap bug!).
    Returns: (rgba_uint8 [T, T, 4], tex_scale, half_size_rest_px)
    """
    if swatches_codes is None:
        swatches_codes = WHEEL_36_CODES
    assert len(swatches_rgb) == 36

    R_max_rest = math.hypot(r_off_rest + 40.0, s_hdr_rest + 30.0)  # ~1725 px
    half_px = int(math.ceil(R_max_rest * tex_scale))
    T = 2 * half_px

    h_rest = s_hdr_rest - s_bot_rest  # 1093.0 px!
    w_px = int(round(w_card_rest * tex_scale))
    h_px = int(round(h_rest * tex_scale))
    hdr_px = int(round(hdr_h_rest * tex_scale))

    cx_t = float(half_px)
    cy_t = float(half_px)
    r_off_t = r_off_rest * tex_scale
    s_hdr_t = s_hdr_rest * tex_scale

    # Left & bottom drop-shadow apron on each swatch card (casts subtle crisp shadow onto underlying card k-1!)
    sh_pad_l = int(round(18 * tex_scale))
    sh_pad_b = int(round(18 * tex_scale))

    # Pre-render all 36 padded cards + warp bounding boxes once!
    warped_cards = []
    for k in range(36):
        card = render_wheel_swatch_rgba(swatches_rgb[k], swatches_codes[k], w_px, h_px, hdr_px, tex_scale=tex_scale)
        ch_c, cw_c = card.shape[:2]

        # Build padded card with crisp subtle left & bottom drop shadow
        padded = np.zeros((ch_c + sh_pad_b, cw_c + sh_pad_l, 4), dtype=np.uint8)
        # Left shadow
        xs_sh = np.arange(sh_pad_l, dtype=np.float32)
        sh_l = np.exp(-((sh_pad_l - xs_sh) / (4.8 * tex_scale)) ** 1.5) * 0.13
        padded[:ch_c, :sh_pad_l, 0:3] = 25
        padded[:ch_c, :sh_pad_l, 3] = np.clip(sh_l * 255.0, 0, 255).astype(np.uint8)[None, :]
        # Bottom shadow
        ys_sh = np.arange(sh_pad_b, dtype=np.float32)
        sh_b = np.exp(-((ys_sh + 1.0) / (5.2 * tex_scale)) ** 1.4) * 0.16
        padded[ch_c:, sh_pad_l:, 0:3] = 25
        padded[ch_c:, sh_pad_l:, 3] = np.clip(sh_b * 255.0, 0, 255).astype(np.uint8)[:, None]
        # Bottom-left corner shadow blend
        bl_sh = (sh_l[None, :] * sh_b[:, None]) / 0.16
        padded[ch_c:, :sh_pad_l, 0:3] = 25
        padded[ch_c:, :sh_pad_l, 3] = np.clip(bl_sh * 255.0, 0, 255).astype(np.uint8)
        # Crisp card itself
        padded[:ch_c, sh_pad_l:, :] = card

        phi = math.radians(k * 10.0)
        cp, sp = math.cos(phi), math.sin(phi)
        p0x = cx_t - r_off_t * cp + s_hdr_t * sp - sh_pad_l * cp
        p0y = cy_t - r_off_t * sp - s_hdr_t * cp - sh_pad_l * sp

        pw, ph = padded.shape[1], padded.shape[0]
        corners = np.array([
            [p0x, p0y],
            [p0x + pw * cp, p0y + pw * sp],
            [p0x - ph * sp, p0y + ph * cp],
            [p0x + pw * cp - ph * sp, p0y + pw * sp + ph * cp],
        ])
        x0 = max(0, int(math.floor(corners[:, 0].min())) - 2)
        y0 = max(0, int(math.floor(corners[:, 1].min())) - 2)
        x1 = min(T, int(math.ceil(corners[:, 0].max())) + 2)
        y1 = min(T, int(math.ceil(corners[:, 1].max())) + 2)
        rw, rh = x1 - x0, y1 - y0
        M = np.array([[cp, -sp, p0x - x0], [sp, cp, p0y - y0]], dtype=np.float32)
        warped = cv2.warpAffine(padded, M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        warped_cards.append((x0, y0, x1, y1, warped))

    # Composite with MATHEMATICALLY EXACT CYCLIC SHINGLE Z-ORDER in 4 quadrants!
    # In each quadrant (T/2 x T/2), pick k_start on the EXACT opposite side of the wheel (180° away),
    # so for EVERY pair of overlapping cards inside that quadrant, (k+1 mod 36) is ALWAYS drawn AFTER k!
    final_rgba = np.zeros((T, T, 4), dtype=np.uint8)
    quads = [
        # (qx0, qy0, qx1, qy1, k_start_opposite)
        # Top-Left (phi ~ -45°): opposite is +135° -> slot ~14
        (0, 0, half_px, half_px, 14),
        # Top-Right (phi ~ +45°): opposite is -135° (+225°) -> slot ~23
        (half_px, 0, T, half_px, 23),
        # Bot-Right (phi ~ +135°): opposite is -45° (+315°) -> slot ~32
        (half_px, half_px, T, T, 32),
        # Bot-Left (phi ~ -135°): opposite is +45° -> slot ~5
        (0, half_px, half_px, T, 5),
    ]

    for qx0, qy0, qx1, qy1, k_start in quads:
        qw, qh = qx1 - qx0, qy1 - qy0
        q_rgb = np.zeros((qh, qw, 3), dtype=np.float32)
        q_a = np.zeros((qh, qw), dtype=np.float32)

        for step in range(36):
            k = (k_start + step) % 36
            cx0, cy0, cx1, cy1, w_img = warped_cards[k]
            # Intersect card bbox with quadrant bbox
            ix0 = max(qx0, cx0)
            iy0 = max(qy0, cy0)
            ix1 = min(qx1, cx1)
            iy1 = min(qy1, cy1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            sub = w_img[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0]
            wa = sub[:, :, 3].astype(np.float32) / 255.0
            wrgb = sub[:, :, 0:3].astype(np.float32)

            dy0, dy1 = iy0 - qy0, iy1 - qy0
            dx0, dx1 = ix0 - qx0, ix1 - qx0
            dst_a = q_a[dy0:dy1, dx0:dx1]
            dst_rgb = q_rgb[dy0:dy1, dx0:dx1]

            out_a = wa + dst_a * (1.0 - wa)
            safe_a = np.maximum(out_a, 1e-6)
            q_rgb[dy0:dy1, dx0:dx1] = (wrgb * wa[..., None] + dst_rgb * (dst_a * (1.0 - wa))[..., None]) / safe_a[..., None]
            q_a[dy0:dy1, dx0:dx1] = out_a

        final_rgba[qy0:qy1, qx0:qx1, 0:3] = np.clip(q_rgb, 0, 255).astype(np.uint8)
        final_rgba[qy0:qy1, qx0:qx1, 3] = np.clip(q_a * 255.0, 0, 255).astype(np.uint8)

    return final_rgba, tex_scale, half_px / tex_scale
