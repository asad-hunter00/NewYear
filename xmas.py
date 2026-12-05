"""
ASCII Yangi yil archasi (v2) -- referens videodagi kabi.
numpy + Pillow (+ ffmpeg video uchun).

    python -m pip install numpy pillow
    python xmas.py --preview            # bitta kadr -> preview.png
    python xmas.py --preview --time 3   # boshqa vaqtdagi kadr
    python xmas.py                      # xmas.mp4 (720x1280, 14 s)
"""
import argparse
import os
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ───────────── Sozlamalar ─────────────
COLS, ROWS = 180, 256            # mayda belgilar to'ri
CW, CH = 4, 5                    # bitta belgi katagi (piksel)
W, H = COLS * CW, ROWS * CH      # 720 x 1280
FPS = 30
ASPECT = CH / CW
SW, SH = float(COLS), ROWS * ASPECT   # sahna: 180 x 320 (kvadrat birlik)
CX = SW / 2
GROUND = 262.0
TREE_TOP, TREE_BOT = 74.0, 306.0
STAR_Y = 64.0

CANDIDATES = " .,;:`'~-_=+*^!ilIjtfrxnuvczsLCoO08#%&@$"
FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono-Bold.ttf",
    "C:/Windows/Fonts/consolab.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/Library/Fonts/Courier New Bold.ttf",
]


def build_atlas():
    font = None
    for p in FONT_PATHS:
        if os.path.exists(p):
            try:
                font = ImageFont.truetype(p, 34)
                break
            except Exception:
                pass
    if font is None:
        try:
            font = ImageFont.load_default(size=34)
        except Exception:
            font = ImageFont.load_default()
    bw, bh = CW * 6, CH * 6
    glyphs = []
    for ch in CANDIDATES:
        im = Image.new("L", (bw, bh), 0)
        if ch != " ":
            ImageDraw.Draw(im).text((bw / 2, bh / 2), ch, fill=255, font=font, anchor="mm")
        small = im.resize((CW, CH), Image.BOX)
        glyphs.append(np.asarray(small, dtype=np.float32) / 255.0)
    order = np.argsort([g.mean() for g in glyphs])      # zichlik bo'yicha tartib
    atlas = np.stack([glyphs[i] for i in order])
    return atlas / atlas.max()


# ───────────── Koordinatalar va yordamchilar ─────────────
Yg, Xg = np.mgrid[0:ROWS, 0:COLS]
X = (Xg + 0.5).astype(np.float32)
Y = ((Yg + 0.5) * ASPECT).astype(np.float32)


def sm(t, a, b):
    return float(np.clip((t - a) / (b - a), 0, 1))


def bounds(cx, cy, r):
    c0, c1 = max(int(cx - r), 0), min(int(cx + r) + 1, COLS)
    r0, r1 = max(int((cy - r) / ASPECT), 0), min(int((cy + r) / ASPECT) + 1, ROWS)
    return r0, r1, c0, c1


def stamp(img, cx, cy, sigma, color, k=1.0):
    """Yumshoq yorug' nuqta (additiv)."""
    r0, r1, c0, c1 = bounds(cx, cy, sigma * 3)
    if c0 >= c1 or r0 >= r1:
        return
    d2 = (X[r0:r1, c0:c1] - cx) ** 2 + (Y[r0:r1, c0:c1] - cy) ** 2
    g = np.exp(-d2 / (2 * sigma * sigma)) * k
    img[r0:r1, c0:c1] += g[..., None] * np.asarray(color, np.float32)


def sphere(img, cx, cy, R, color, soft=1.0, alpha=1.0, grain=0.0, t=0.0):
    """Soyali shar (soft katta bo'lsa xira, fokusdan tashqari)."""
    if R <= 0.1 or alpha <= 0:
        return
    ext = R + soft * 2 + 2
    r0, r1, c0, c1 = bounds(cx, cy, ext)
    if c0 >= c1 or r0 >= r1:
        return
    dx, dy = X[r0:r1, c0:c1] - cx, Y[r0:r1, c0:c1] - cy
    d = np.hypot(dx, dy)
    a = np.clip((R - d) / max(soft, 0.3) + 0.5, 0, 1) * alpha
    z = np.sqrt(np.clip(1 - (d / R) ** 2, 0, 1))
    lam = np.clip((-0.4 * dx - 0.5 * dy) / R * 0.8 + 0.75 * z, 0, 1)
    sh = 0.30 + 0.85 * lam
    if grain > 0:
        g = 0.5 + 0.5 * np.sin(dx * 1.9 + t * 2.0) * np.cos(dy * 1.7 - t * 1.6)
        sh = sh * (1 - grain + grain * g)
    col = np.asarray(color, np.float32) * sh[..., None]
    spec = np.exp(-((dx + 0.35 * R) ** 2 + (dy + 0.4 * R) ** 2) / (2 * (0.2 * R) ** 2)) * 0.55 / (1 + soft * 0.3)
    col = col + spec[..., None]
    sub = img[r0:r1, c0:c1]
    sub[:] = sub * (1 - a[..., None]) + col * a[..., None]


def tree_hw(y):
    s = np.asarray(y, dtype=np.float32) - TREE_TOP
    return np.where(s > 0, 0.285 * s * (1 - 0.045 * ((s / 42) % 1)), 0.0)


# ───────────── Oldindan hisoblanadigan statik qatlamlar ─────────────
rng = np.random.RandomState(11)


def bars(lo, hi, wmin, wmax):
    h = np.zeros(COLS, np.float32)
    x = 0
    while x < COLS:
        w = rng.randint(wmin, wmax + 1)
        h[x:x + w] = rng.uniform(lo, hi)
        x += w
    return h


# osmon
_k = (Y / GROUND) ** 2.5
SKY = (np.array([0.0, 0.008, 0.03]) + np.array([0.03, 0.10, 0.27]) * _k[..., None]).astype(np.float32)

# shahar siluet + yer
HFAR, HNEAR = bars(20, 62, 2, 5), bars(8, 38, 2, 5)
CITY_C = np.zeros((ROWS, COLS, 3), np.float32)
CITY_M = np.zeros((ROWS, COLS), np.float32)
win = (np.sin(X * 1.7) * np.sin(Y * 1.4) > 0.25).astype(np.float32)
for H_, base, bright in ((HFAR, 0.6, 0.8), (HNEAR, 0.95, 1.2)):
    top = GROUND - H_[None, :]
    m = (Y >= top) & (Y <= GROUND + 2)
    edge = 1 - np.clip((Y - top) / 7, 0, 1)
    tex = base * (0.55 + 0.45 * win) + 0.5 * edge * bright
    col = np.array([0.10, 0.34, 0.95], np.float32) * tex[..., None]
    CITY_C = np.where(m[..., None], col, CITY_C)
    CITY_M = np.where(m, 1.0, CITY_M)
# yer: to'r (setka)
fl = Y >= GROUND
grid = np.maximum(
    (np.abs(((X - CX) * (1 + (Y - GROUND) / 45)) % 9 - 4.5) > 4.1).astype(np.float32),
    (np.sin(Y * 1.15) > 0.82).astype(np.float32),
)
fcol = np.array([0.06, 0.26, 0.80], np.float32) * (0.30 + 0.70 * grid)[..., None]
fcol = fcol * (1.1 - 0.5 * np.clip((Y - GROUND) / 60, 0, 1))[..., None]
CITY_C = np.where(fl[..., None], fcol, CITY_C)
CITY_M = np.where(fl, 1.0, CITY_M)

# archa
_hw = tree_hw(Y)
TREE_M = (np.clip(_hw - np.abs(X - CX) + 0.5, 0, 1) * (Y >= TREE_TOP) * (Y <= TREE_BOT)).astype(np.float32)
_frac = ((Y - TREE_TOP) / 42) % 1
_side = (X - CX) / np.maximum(_hw, 1)
_tex = 0.80 + 0.20 * np.sin(Y * 2.2)
_shade = (0.82 - 0.18 * _side) * (0.70 + 0.30 * _frac)
TREE_C = (np.array([0.10, 0.95, 0.28]) * (_tex * _shade)[..., None]).astype(np.float32)
SPARK_PH = rng.rand(ROWS, COLS).astype(np.float32) * 6.28

# gul tasmalari (oltin)
GARL = np.zeros((ROWS, COLS, 3), np.float32)
for j in range(3):
    for s in np.linspace(0, 1, 260):
        y = 82 + s * 195
        x = CX + float(tree_hw(y)) * 0.86 * np.sin(s * (15 + j * 2) + j * 2.1)
        stamp(GARL, x, y, 0.7, (1.0, 0.78, 0.22), 1.0)
GARL = np.clip(GARL, 0, 1)

# bezaklar va chiroqlar
ORN_COLORS = [(1, .2, .25), (1, 1, 1), (1, .8, .3), (.3, .9, 1), (1, .5, .8), (.6, .5, 1)]
ORN = []
for i in range(52):
    y = rng.uniform(96, 272)
    x = CX + (rng.rand() * 2 - 1) * float(tree_hw(y)) * 0.80
    ORN.append((x, y, rng.uniform(2.0, 3.3), ORN_COLORS[i % 6], 3.0 + rng.rand() * 3.5))
LIGHTS = []
for i in range(80):
    y = rng.uniform(90, 276)
    x = CX + (rng.rand() * 2 - 1) * float(tree_hw(y)) * 0.85
    LIGHTS.append((x, y, rng.rand() * 6.28))
LIGHT_COLORS = [(1, .3, .4), (1, .85, .3), (.3, .8, 1), (.7, .5, 1), (.5, 1, .7)]

# qor
SNOW = rng.rand(480, 5)   # x0, y0, tezlik, faza, o'lcham

# katta suzuvchi sharlar: x0, y, R, rang, tezlik, xiralik, alpha
ORBS = [
    (140, 110, 17, (1.00, 0.90, 0.55), -9, 1.5, 1.00),
    (22, 150, 21, (0.85, 0.20, 0.22), -7, 7.0, 0.80),
    (160, 175, 25, (0.25, 0.50, 1.00), 6, 10.0, 0.75),
    (60, 58, 12, (1.00, 0.60, 0.20), -12, 1.8, 1.00),
    (110, 205, 15, (0.88, 0.88, 0.95), 8, 3.0, 0.90),
    (95, 25, 9, (0.80, 0.40, 0.95), 10, 5.0, 0.70),
]

GIFTS = [  # x0, x1, y0, y1, quti, lenta, vaqt
    (2, 36, 292, 320, (0.90, 0.12, 0.18), (1.0, 0.82, 0.25), 2.6),
    (38, 58, 302, 320, (0.20, 0.45, 1.00), (0.95, 0.95, 1.0), 2.9),
    (126, 158, 296, 320, (0.60, 0.28, 0.90), (1.0, 0.82, 0.25), 3.2),
    (160, 180, 304, 320, (0.12, 0.75, 0.65), (1.0, 1.0, 1.0), 3.5),
]


# ───────────── Sahna ─────────────
def scene(t):
    img = SKY.copy()

    # shahar
    ca = sm(t, 1.3, 2.6)
    cm = (CITY_M * ca)[..., None]
    img = img * (1 - cm) + CITY_C * cm

    # kichik osilgan shar (yuqori chapda)
    if t > 1.0:
        sphere(img, 15, 40, 5.5, (0.75, 0.88, 1.0), 0.8, sm(t, 1.0, 2.0), grain=0.35, t=t)

    # katta suzuvchi sharlar
    for ox, oy, R, col, sp, soft, al in ORBS:
        enter = sm(t, 1.8, 3.4)
        M = R + 40
        x = ((ox + sp * t + M) % (SW + 2 * M)) - M
        y = oy + 5 * np.sin(t * 0.7 + ox)
        stamp(img, x, y, R * 1.0, col, 0.22 * al * enter)
        sphere(img, x, y, R, col, soft, al * enter, grain=0.5, t=t)

    # archa
    ta = sm(t, 0.6, 2.0)
    sp = np.clip(np.sin(t * 5 + SPARK_PH * 3) * 4 - 3, 0, 1) * TREE_M * ta
    tm = (TREE_M * ta)[..., None]
    img = img * (1 - tm) + TREE_C * tm
    img += sp[..., None] * 0.8

    # gul tasmalari
    if t > 3.5:
        rev = 80 + (t - 3.5) * 85
        gm = (Y <= rev).astype(np.float32)
        tw = 0.75 + 0.25 * np.sin(t * 5 + Y * 0.35)
        img += GARL * (gm * tw)[..., None] * TREE_M[..., None] * 1.1

    # bezaklar
    for ox, oy, r0_, col, ta_ in ORN:
        if t < ta_:
            continue
        p = sm(t, ta_, ta_ + 0.4)
        s = p * (1 + 0.35 * np.sin(p * np.pi))
        sphere(img, ox, oy, r0_ * s, col, 0.7, 1.0)

    # chiroqlar
    if t > 3.6:
        for i, (lx, ly, ph) in enumerate(LIGHTS):
            ap = sm(t, 3.6 + ly / 120, 4.1 + ly / 120)
            pulse = 0.5 + 0.5 * np.sin(t * 6 + ph)
            c = LIGHT_COLORS[(i + int(t * 2)) % 5]
            stamp(img, lx, ly, 1.3, c, 1.3 * pulse * ap)

    # sovg'alar
    for x0, x1, y0, y1, c, rc, st in GIFTS:
        if t < st:
            continue
        p = sm(t, st, st + 0.4)
        top = y1 - (y1 - y0) * p
        m = (X >= x0) & (X <= x1) & (Y >= top) & (Y <= y1)
        mx = (x0 + x1) / 2
        col = np.where(m[..., None], np.array(c, np.float32), 0)
        rib = m & ((np.abs(X - mx) <= 2.0) | (np.abs(Y - (top + y1) / 2) <= 2.0))
        col = np.where(rib[..., None], np.array(rc, np.float32), col)
        col = col * (1 - 0.3 * ((X - x0) / max(x1 - x0, 1)))[..., None]
        img = np.where(m[..., None], col, img)

    # yulduz
    if t > 6.0:
        p = sm(t, 6.0, 7.0)
        dx, dy = X - CX, Y - STAR_Y
        ang = np.arctan2(dy, dx) - np.pi / 2
        r = np.hypot(dx, dy)
        sr = 11.0 * p * (0.40 + 0.60 * np.abs(np.cos(2.5 * ang)))
        a = np.clip(sr - r + 0.5, 0, 1)
        pulse = 0.85 + 0.15 * np.sin(t * 6)
        img = img * (1 - a[..., None]) + np.array([1.0, 0.85, 0.30], np.float32) * (a * pulse)[..., None]
        stamp(img, CX, STAR_Y, 12 + 2 * np.sin(t * 4), (1.0, 0.8, 0.3), 0.55 * p)
        rays = (np.exp(-(dy ** 2) / 0.8) * np.exp(-np.abs(dx) / 16) + np.exp(-(dx ** 2) / 0.8) * np.exp(-np.abs(dy) / 16)) * 0.6 * p * pulse
        img += rays[..., None] * np.array([1.0, 0.9, 0.5], np.float32)

    # qor (eng ustida)
    sa = sm(t, 0.8, 2.2)
    for x0, y0, spd, ph, size in SNOW:
        x = (x0 * SW + np.sin(t * 0.7 + ph * 6.28) * 3.0) % SW
        y = (y0 * SH + t * (9 + size * 22)) % SH
        sg = 0.42 + size * 0.55
        stamp(img, x, y, sg, (1, 1, 1), (0.9 + 0.5 * size) * sa * (0.6 + 0.4 * spd))

    return img * sm(t, 0.15, 0.9)


# ───────────── Rasterizatsiya ─────────────
def render_frame(t, frame_no, atlas):
    img = np.clip(scene(t), 0, 1.5)
    L = len(atlas)
    lum = img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    x = np.clip(lum, 0, 1.2) ** 0.62
    noise = np.random.RandomState(frame_no // 2).rand(ROWS, COLS)
    idx = np.clip(x * (L - 1) + (noise - 0.5) * 3.0 * (x > 0.06), 0, L - 1).astype(np.int32)

    mx = img.max(axis=-1, keepdims=True)
    color = np.clip(img / np.maximum(mx, 0.35), 0, 1)
    glyph = atlas[idx]                                   # (R, C, CH, CW)
    k = 0.06 + 0.94 * glyph
    out = color[:, :, None, None, :] * k[..., None]
    out = out.transpose(0, 2, 1, 3, 4).reshape(H, W, 3)
    u8 = (np.clip(out, 0, 1) * 255).astype(np.uint8)

    # yorug'lik (bloom)
    im = Image.fromarray(u8)
    blur = im.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2.2)).resize((W, H), Image.BILINEAR)
    res = u8.astype(np.float32) + 0.9 * np.asarray(blur, dtype=np.float32)
    return np.clip(res, 0, 255).astype(np.uint8)


def find_ffmpeg():
    """Tizimdagi ffmpeg yoki pip orqali o'rnatilgan imageio-ffmpeg."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="xmas.mp4")
    ap.add_argument("--seconds", type=float, default=14)
    ap.add_argument("--preview", action="store_true", help="faqat preview.png")
    ap.add_argument("--time", type=float, default=9.0, help="preview vaqti (s)")
    args = ap.parse_args()

    atlas = build_atlas()

    if args.preview:
        fr = render_frame(args.time, int(args.time * FPS), atlas)
        Image.fromarray(fr).save("preview.png")
        print("preview.png saqlandi")
        return

    total = int(args.seconds * FPS)
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        os.makedirs("frames", exist_ok=True)
        print("ffmpeg topilmadi -> kadrlar frames/ papkasiga PNG qilib saqlanadi")
        print("Video uchun:  python -m pip install imageio-ffmpeg   va qayta ishga tushiring")
        for f in range(total):
            Image.fromarray(render_frame(f / FPS, f, atlas)).save(f"frames/f_{f:04d}.png")
            if f % 15 == 0:
                print(f"{f}/{total}", end="\r", flush=True)
        return

    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", args.out,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(total):
        p.stdin.write(render_frame(f / FPS, f, atlas).tobytes())
        if f % 15 == 0:
            print(f"{f}/{total}", end="\r", flush=True)
    p.stdin.close()
    p.wait()
    print(f"\nTayyor: {args.out}")


if __name__ == "__main__":
    main()
