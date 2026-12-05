"""
3D aylanuvchi ASCII Yangi yil archasi  (numpy + Pillow + tkinter)

    python xmas3d.py                 # OYNA ochiladi, archa jonli aylanadi
    python xmas3d.py --preview       # bitta kadr -> preview3d.png
    python xmas3d.py --video         # xmas3d.mp4 (oyna o'lchamida, 24 s)
    python xmas3d.py --video --vertical   # 720x1280 vertikal video

Oynada:  Esc = chiqish,  Space = to'xtatish,  S = rasmni saqlash
4-soniyada archa yonidan raketa otiladi va tepada 2027 yoziladi; 8-soniyadan boshqa salyutlar.
"""
import argparse
import os
import shutil
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ───────────── Belgilar atlasi ─────────────
CANDIDATES = " .,;:`'~-_=+*^!ilIjtfrxnuvczsLCoO08#%&@$"
FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono-Bold.ttf",
    "C:/Windows/Fonts/consolab.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/Library/Fonts/Courier New Bold.ttf",
]


def build_atlas(cw, ch):
    font = None
    for p in FONT_PATHS:
        if os.path.exists(p):
            try:
                font = ImageFont.truetype(p, 40)
                break
            except Exception:
                pass
    if font is None:
        try:
            font = ImageFont.load_default(size=40)
        except Exception:
            font = ImageFont.load_default()
    bw, bh = cw * 6, ch * 6
    glyphs = []
    for c in CANDIDATES:
        im = Image.new("L", (bw, bh), 0)
        if c != " ":
            ImageDraw.Draw(im).text((bw / 2, bh / 2), c, fill=255, font=font, anchor="mm")
        glyphs.append(np.asarray(im.resize((cw, ch), Image.BOX), dtype=np.float32) / 255.0)
    order = np.argsort([g.mean() for g in glyphs])
    atlas = np.stack([glyphs[i] for i in order])
    return atlas / atlas.max()


# ───────────── 3D nuqtalar bulutini yasash ─────────────
rng = np.random.RandomState(5)
TWO_PI = 2 * np.pi

TIERS = [  # y0, y1, pastki radius, nuqtalar soni
    (6, 46, 46, 9000),
    (30, 70, 38, 7000),
    (54, 92, 29, 5000),
    (76, 108, 20, 3500),
    (94, 124, 12, 2000),
]


def env(y):
    """Berilgan balandlikda archaning tashqi radiusi."""
    y = np.asarray(y, dtype=np.float64)
    out = np.zeros_like(y)
    for y0, y1, rb, _ in TIERS:
        r = rb * (1 - (y - y0) / (y1 - y0))
        r = np.where((y >= y0) & (y <= y1), r, 0)
        out = np.maximum(out, r)
    return out


def drift_h(x, z):
    """Qor yuzasining yumshoq to'lqinlari (balandlik)."""
    return 0.9 * np.sin(x * 0.23 + 1.3) * np.cos(z * 0.19) + 0.6 * np.sin(z * 0.31 + x * 0.13 + 2.0)


class Cloud:
    def __init__(self):
        self.pos, self.nrm, self.col = [], [], []
        self.em, self.spec, self.t0, self.ph = [], [], [], []

    def add(self, pos, nrm, col, em=0.0, spec=0.0, t0=0.0):
        n = len(pos)
        self.pos.append(np.asarray(pos, np.float32))
        nrm = np.asarray(nrm, np.float32)
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        self.nrm.append(nrm)
        self.col.append(np.asarray(col, np.float32))
        self.em.append(np.broadcast_to(np.asarray(em, np.float32), (n,)).copy())
        self.spec.append(np.broadcast_to(np.asarray(spec, np.float32), (n,)).copy())
        self.t0.append(np.broadcast_to(np.asarray(t0, np.float32), (n,)).copy())
        self.ph.append(rng.rand(n).astype(np.float32) * TWO_PI)
        return n

    def finish(self):
        cat = lambda a: np.concatenate(a, axis=0)
        return (cat(self.pos), cat(self.nrm), cat(self.col), cat(self.em),
                cat(self.spec), cat(self.t0), cat(self.ph))


# ───────────── Salyut ─────────────
FW_SLOTS, FW_GAP, FW_START = 12, 0.9, 8.0     # nechta raketa, orasi (s), boshlanishi (s)  <- "2027" dan keyin boshlanadi
FW_PER, FW_TRAIL = 260, 9                     # portlashdagi zarralar, raketa izi
FW_PERIOD = FW_SLOTS * FW_GAP

# ── Birinchi raketa: archa yonidan otiladi, tepada portlaydi va "2027" yozadi ──
YEAR_TEXT = "2027"
INTRO_T0 = 4.0            # raketa otilgan payt (s)
INTRO_RISE = 1.5          # ko'tarilish davomiyligi (s)  -> portlash = INTRO_T0 + INTRO_RISE
TXT_EXPAND, TXT_HOLD, TXT_FADE = 0.9, 3.1, 1.4   # "2027": yoyilish, turish, so'nish (s)
INTRO_TRAIL, INTRO_SPARKS, INTRO_TXT = 26, 200, 1500
INTRO_N = INTRO_TRAIL + INTRO_SPARKS + INTRO_TXT
INTRO_VIEW_X, INTRO_VIEW_Z = 64.0, 8.0   # otilish joyi: ekranda archaning o'ng yonida
INTRO_TOP_Y = 152.0       # portlash balandligi
TXT_WIDTH, TXT_ZOFF = 74.0, 30.0         # yozuv kengligi, yulduz oldiga chiqarish


def yaw_at(t):
    return 0.5 + t * 0.42


_y0 = yaw_at(INTRO_T0)
INTRO_L = np.array([INTRO_VIEW_X * np.cos(_y0) - INTRO_VIEW_Z * np.sin(_y0), 1.0,
                    INTRO_VIEW_X * np.sin(_y0) + INTRO_VIEW_Z * np.cos(_y0)], np.float32)
INTRO_B = np.array([0.0, INTRO_TOP_Y, 0.0], np.float32)

TEXT_FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/consolab.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Menlo.ttc",
] + FONT_PATHS


def _year_points():
    """'2027' yozuvini nuqtalarga aylantiradi (tekislikdagi u, v koordinatalar)."""
    font = None
    for p in TEXT_FONT_PATHS:
        if os.path.exists(p):
            try:
                font = ImageFont.truetype(p, 220)
                break
            except Exception:
                pass
    if font is None:
        try:
            font = ImageFont.load_default(size=220)
        except Exception:
            font = ImageFont.load_default()
    cv = Image.new("L", (1000, 320), 0)
    ImageDraw.Draw(cv).text((500, 160), YEAR_TEXT, fill=255, font=font, anchor="mm")
    ys, xs = np.nonzero(np.asarray(cv) > 128)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    k = TXT_WIDTH / max(x1 - x0, 1)
    g = np.random.RandomState(2027)
    pick = g.randint(0, len(xs), INTRO_TXT)
    u = (xs[pick] - (x0 + x1) / 2 + g.uniform(-0.5, 0.5, INTRO_TXT)) * k
    v = -(ys[pick] - (y0 + y1) / 2 + g.uniform(-0.5, 0.5, INTRO_TXT)) * k
    return u.astype(np.float32), v.astype(np.float32)


TXT_U, TXT_V = _year_points()
_gi = np.random.RandomState(31)
TXT_R = _gi.rand(INTRO_TXT).astype(np.float32)
TXT_WHITE = _gi.rand(INTRO_TXT) < 0.3
SP_DIR = _gi.randn(INTRO_SPARKS, 3)
SP_DIR /= np.linalg.norm(SP_DIR, axis=1, keepdims=True)
SP_SPD = 0.5 + 0.5 * _gi.rand(INTRO_SPARKS)
SP_WHITE = _gi.rand(INTRO_SPARKS) < 0.5
TRAIL_JIT = (_gi.randn(INTRO_TRAIL, 3) * 0.6).astype(np.float32)

FW_N = FW_SLOTS * (FW_PER + FW_TRAIL) + INTRO_N
_rd = np.random.RandomState(21)
FW_DIR = _rd.randn(FW_SLOTS, FW_PER, 3)
FW_DIR /= np.linalg.norm(FW_DIR, axis=2, keepdims=True)
FW_SPD = 0.72 + 0.28 * _rd.rand(FW_SLOTS, FW_PER)
FW_MIX = _rd.rand(FW_SLOTS, FW_PER) < 0.4
FW_COLORS = np.array([(1.0, 0.30, 0.30), (1.0, 0.85, 0.30), (0.40, 0.70, 1.0),
                      (0.80, 0.40, 1.0), (0.50, 1.0, 0.60), (1.0, 0.55, 0.90)], np.float32)


def intro_state(t, yaw):
    """Birinchi raketa (archa yonidan) va tepada paydo bo'ladigan '2027' yozuvi."""
    pos = np.zeros((INTRO_N, 3), np.float32)
    col = np.zeros((INTRO_N, 3), np.float32)
    alp = np.zeros(INTRO_N, np.float32)
    tl = t - INTRO_T0
    if tl < 0:
        return pos, col, alp
    L, B = INTRO_L, INTRO_B
    if tl < INTRO_RISE:                                    # raketa ko'tarilmoqda
        for j in range(INTRO_TRAIL):
            s = max(tl - j * 0.03, 0.0) / INTRO_RISE
            se = 1 - (1 - s) ** 2
            pos[j] = L + (B - L) * se + TRAIL_JIT[j] * (0.3 + 0.12 * j)
            col[j] = (1.0, 0.85, 0.5) if j else (1.0, 1.0, 0.9)
            alp[j] = (1 - j / INTRO_TRAIL) ** 1.3
        return pos, col, alp

    tau = tl - INTRO_RISE                                  # portlashdan beri o'tgan vaqt
    a0 = INTRO_TRAIL
    # portlash uchqunlari
    SLIFE = 1.5
    if tau < SLIFE:
        disp = (1 - np.exp(-1.8 * tau)) / 1.8
        p = SP_DIR * (SP_SPD * 60.0 * disp)[:, None]
        p[:, 1] -= 0.5 * 14.0 * tau * tau
        pos[a0:a0 + INTRO_SPARKS] = p + B
        fl = 0.8 + 0.2 * np.sin(t * 40 + np.arange(INTRO_SPARKS))
        alp[a0:a0 + INTRO_SPARKS] = np.clip((1 - tau / SLIFE) ** 0.7 * fl, 0, 1)
        col[a0:a0 + INTRO_SPARKS] = np.where(SP_WHITE[:, None], (1.0, 0.95, 0.8), (1.0, 0.75, 0.25))
    # "2027" yozuvi: markazdan yoyilib, kameraga qarab turadi
    b0 = a0 + INTRO_SPARKS
    cy_, sy_ = np.cos(yaw), np.sin(yaw)
    T = B + np.stack([TXT_U * cy_ - TXT_ZOFF * sy_, TXT_V, TXT_U * sy_ + TXT_ZOFF * cy_], 1)
    e = np.clip(tau / (TXT_EXPAND * (0.6 + 0.4 * TXT_R)), 0, 1)
    e = 1 - (1 - e) ** 3
    p = B + (T - B) * e[:, None]
    total = TXT_EXPAND + TXT_HOLD + TXT_FADE
    if tau < total:
        d = max(tau - (TXT_EXPAND + TXT_HOLD), 0.0)
        p[:, 1] -= 0.5 * 6.0 * d * d * (0.5 + TXT_R)       # so'nayotganda yumshoq tushadi
        fl = 0.80 + 0.20 * np.sin(t * 30 + np.arange(INTRO_TXT))
        pos[b0:] = p
        alp[b0:] = np.clip(1 - d / TXT_FADE, 0, 1) * fl
        col[b0:] = np.where(TXT_WHITE[:, None], (1.0, 0.95, 0.75), (1.0, 0.78, 0.22))
    return pos, col, alp


def fw_state(t, yaw=None):
    """Har kadrda salyut zarralarining joyi, rangi va yorqinligini hisoblaydi."""
    if yaw is None:
        yaw = yaw_at(t)
    M = FW_PER + FW_TRAIL
    pos = np.zeros((FW_SLOTS, M, 3), np.float32)
    col = np.zeros((FW_SLOTS, M, 3), np.float32)
    alp = np.zeros((FW_SLOTS, M), np.float32)
    RISE, LIFE, DRAG, GRAV = 0.85, 2.4, 1.6, 14.0
    for k in range(FW_SLOTS):
        local = t - FW_START - k * FW_GAP
        if local < 0:
            continue
        cyc = int(local // FW_PERIOD)
        tl = local - cyc * FW_PERIOD
        rs = np.random.RandomState(1000 + k * 977 + cyc * 131)
        ang, rad = rs.uniform(0, TWO_PI), rs.uniform(55, 105)
        cx, cz, yb = rad * np.cos(ang), rad * np.sin(ang), rs.uniform(96, 136)
        c1, c2 = FW_COLORS[rs.choice(len(FW_COLORS), 2, replace=False)]
        s0 = rs.uniform(62, 82)
        if tl < RISE:                                   # raketa ko'tarilmoqda
            for j in range(FW_TRAIL):
                s = max(tl - j * 0.035, 0.0) / RISE
                pos[k, FW_PER + j] = (cx, yb * (1 - (1 - s) ** 2), cz)
                col[k, FW_PER + j] = (1.0, 0.85, 0.5)
                alp[k, FW_PER + j] = 1 - j / FW_TRAIL
        elif tl < RISE + LIFE:                          # portlash
            tau = tl - RISE
            disp = (1 - np.exp(-DRAG * tau)) / DRAG
            p = FW_DIR[k] * (FW_SPD[k] * s0 * disp)[:, None]
            p[:, 1] -= 0.5 * GRAV * tau * tau
            pos[k, :FW_PER] = p + np.array([cx, yb, cz])
            flick = 0.80 + 0.20 * np.sin(t * 40 + k * 7 + np.arange(FW_PER))
            alp[k, :FW_PER] = np.clip((1 - tau / LIFE) ** 0.7 * flick, 0, 1)
            col[k, :FW_PER] = np.where(FW_MIX[k][:, None], c2, c1)
    ip, ic, ia = intro_state(t, yaw)
    return (np.concatenate([pos.reshape(-1, 3), ip]),
            np.concatenate([col.reshape(-1, 3), ic]),
            np.concatenate([alp.reshape(-1), ia]))


def make_gift(gen, ang, dist, size, bc, rc, per=230, rib_w=1.3):
    """Bitta sovg'a qutisi (lenta bilan) nuqtalari."""
    w, h, d = size
    pts, nrms, cols = [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            p = (gen.rand(per, 3) - 0.5) * np.array([w, h, d])
            nn = np.zeros((per, 3)); nn[:, axis] = sign
            p[:, axis] = sign * (w, h, d)[axis] / 2
            pts.append(p); nrms.append(nn)
            col = np.tile(bc, (per, 1)).astype(np.float64)
            other = [k for k in range(3) if k != axis]
            rib = (np.abs(p[:, other[0]]) < rib_w) | (np.abs(p[:, other[1]]) < rib_w)
            col[rib] = rc
            cols.append(col)
    pts = np.concatenate(pts); nrms = np.concatenate(nrms); cols = np.concatenate(cols)
    ca, sa = np.cos(ang * 2.1), np.sin(ang * 2.1)        # qutini o'z o'qida buramiz
    rot = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    pts = pts @ rot.T; nrms = nrms @ rot.T
    pts = pts + np.array([dist * np.cos(ang), h / 2, dist * np.sin(ang)])
    return pts, nrms, cols


def build_scene():
    c = Cloud()

    # 1) archa (o'sib chiqadi)
    for y0, y1, rb, n in TIERS:
        u = 1 - np.sqrt(rng.rand(n))
        y = y0 + (y1 - y0) * u
        rr = rb * (1 - u)
        rho = 0.80 + 0.20 * rng.rand(n)
        r = rr * rho
        a = rng.rand(n) * TWO_PI
        y = y - 6 * (r / rb) ** 2 * (0.4 + 0.6 * rng.rand(n))      # shoxlar salqiligi
        x = r * np.cos(a) + rng.randn(n) * 0.7
        z = r * np.sin(a) + rng.randn(n) * 0.7
        nrm = np.stack([np.cos(a), np.full(n, 0.45), np.sin(a)], 1)
        g = rng.rand(n)
        col = np.stack([0.06 + 0.08 * g, 0.55 + 0.45 * g, 0.12 + 0.10 * g], 1) * (0.65 + 0.35 * rho)[:, None]
        c.add(np.stack([x, y, z], 1), nrm, col, t0=0.0)
    n_tree = sum(len(p) for p in c.pos)

    # 2) tana
    n = 500
    a = rng.rand(n) * TWO_PI
    y = rng.rand(n) * 10
    c.add(np.stack([4 * np.cos(a), y, 4 * np.sin(a)], 1),
          np.stack([np.cos(a), np.zeros(n), np.sin(a)], 1),
          np.tile([0.40, 0.25, 0.12], (n, 1)), t0=0.0)
    n_tree += n

    # 3) oppoq qor taglik (yumshoq to'lqinsimon uyumlar bilan)
    n = 5200
    a = rng.rand(n) * TWO_PI
    r = 64 * np.sqrt(rng.rand(n))
    gx, gz = r * np.cos(a), r * np.sin(a)
    edge = np.clip((64 - r) / 10, 0, 1)                      # chetida tekis tushadi
    gy = -0.5 + drift_h(gx, gz) * edge
    e_ = 0.5
    dhx = (drift_h(gx + e_, gz) - drift_h(gx - e_, gz)) / (2 * e_)
    dhz = (drift_h(gx, gz + e_) - drift_h(gx, gz - e_)) / (2 * e_)
    col = np.tile([0.98, 0.99, 1.0], (n, 1)) * (0.97 + 0.03 * rng.rand(n))[:, None]
    c.add(np.stack([gx, gy, gz], 1), np.stack([-dhx * edge, np.ones(n), -dhz * edge], 1), col, t0=0.3)
    n = 900
    a = rng.rand(n) * TWO_PI
    y = -rng.rand(n) * 4
    c.add(np.stack([64 * np.cos(a), y, 64 * np.sin(a)], 1),
          np.stack([np.cos(a), np.zeros(n), np.sin(a)], 1),
          np.tile([0.82, 0.88, 0.96], (n, 1)), t0=0.3)

    # 4) sovg'alar (qutilar)
    gifts = [  # burchak, masofa, (w,h,d), quti rangi, lenta rangi
        (0.4, 47, (14, 12, 14), (0.55, 0.25, 0.85), (1.0, 0.85, 0.3)),
        (1.3, 52, (16, 10, 12), (0.15, 0.65, 0.25), (0.95, 0.95, 1.0)),
        (2.3, 46, (12, 14, 12), (0.9, 0.12, 0.18), (1.0, 0.85, 0.3)),
        (3.3, 50, (15, 11, 15), (0.20, 0.40, 0.95), (0.95, 0.95, 1.0)),
        (4.3, 45, (13, 9, 13), (0.95, 0.55, 0.15), (0.2, 0.7, 0.3)),
        (5.4, 51, (15, 12, 14), (0.85, 0.15, 0.25), (1.0, 0.85, 0.3)),
    ]
    for gi, (ang, dist, size, bc, rc) in enumerate(gifts):
        pts, nrms, cols = make_gift(rng, ang, dist, size, bc, rc)
        c.add(pts, nrms, cols, t0=3.0 + 0.35 * gi)

    # 5) bezak sharlari
    palette = np.array([(1, .15, .2), (1, .8, .25), (.25, .5, 1), (.75, .35, .95),
                        (1, .45, .75), (1, .55, .15), (.3, .9, .7)])
    for i in range(90):
        y = rng.uniform(16, 106)
        a = rng.rand() * TWO_PI
        rad = float(env(y)) * 0.98 + 1.5
        cen = np.array([rad * np.cos(a), y, rad * np.sin(a)])
        R = rng.uniform(3.0, 4.8)
        n = 110
        v = rng.randn(n, 3); v /= np.linalg.norm(v, axis=1, keepdims=True)
        col = np.tile(palette[i % len(palette)], (n, 1))
        c.add(cen + v * R, v, col, spec=0.9, t0=3.4 + rng.rand() * 5.5)

    # 6) gul tasmalari (qizil va oltin spiral)
    for turns, n, y_hi, y_lo, color, off in ((7.0, 1500, 106, 12, (0.95, 0.08, 0.14), 0.0),
                                             (5.0, 1100, 100, 16, (1.0, 0.80, 0.25), 1.7)):
        s = rng.rand(n)
        y = y_hi - s * (y_hi - y_lo)
        a = s * turns * TWO_PI + off
        rad = env(y) * 1.03 + 1.2 + rng.randn(n) * 0.35
        y = y + rng.randn(n) * 0.5
        c.add(np.stack([rad * np.cos(a), y, rad * np.sin(a)], 1),
              np.stack([np.cos(a), np.full(n, 0.3), np.sin(a)], 1),
              np.tile(color, (n, 1)), em=0.15, t0=3.0 + (y_hi - y) / (y_hi - y_lo) * 3.5)

    # 7) miltillovchi chiroqlar
    n = 150
    y = rng.uniform(12, 112, n)
    a = rng.rand(n) * TWO_PI
    rad = env(y) * 1.0 + 1.2
    lc = np.array([(1, .3, .4), (1, .85, .3), (.3, .8, 1), (.7, .5, 1), (.5, 1, .7)])
    c.add(np.stack([rad * np.cos(a), y, rad * np.sin(a)], 1),
          np.stack([np.cos(a), np.full(n, 0.3), np.sin(a)], 1),
          lc[rng.randint(0, 5, n)], em=1.0, t0=3.6 + rng.rand(n) * 3)

    # 8) yulduz (ikki kesishgan tekislik: har tomondan yulduz bo'lib ko'rinadi)
    for plane in (0, 1):
        n = 900
        a = rng.rand(n) * TWO_PI
        rmax = 10.5 * (0.40 + 0.60 * np.abs(np.cos(2.5 * (a - np.pi / 2))))
        r = rmax * np.sqrt(rng.rand(n))
        z = (rng.rand(n) - 0.5) * 2.0
        u = r * np.cos(a)
        if plane == 0:
            p = np.stack([u, 130 + r * np.sin(a), z], 1)
            nn = np.stack([np.zeros(n), np.zeros(n), np.sign(z) + 1e-3], 1)
        else:
            p = np.stack([z, 130 + r * np.sin(a), u], 1)
            nn = np.stack([np.sign(z) + 1e-3, np.zeros(n), np.zeros(n)], 1)
        c.add(p, nn, np.tile([1.0, 0.82, 0.25], (n, 1)), em=0.9, t0=7.0)

    # 8b) bo'sh joylarga: kichik sovg'alar, qor uyumlari va yaltiroq qor
    g2 = np.random.RandomState(77)
    small_gifts = [  # burchak, masofa, (w,h,d), quti rangi, lenta rangi
        (1.85, 57, (9, 8, 9), (0.95, 0.35, 0.55), (0.95, 0.95, 1.0)),
        (3.85, 56, (10, 7, 10), (0.20, 0.75, 0.80), (1.0, 0.85, 0.3)),
        (5.95, 57, (9, 9, 9), (0.95, 0.80, 0.20), (0.85, 0.15, 0.25)),
    ]
    for i, (ang, dist, size, bc, rc) in enumerate(small_gifts):
        pts, nrms, cols = make_gift(g2, ang, dist, size, bc, rc, per=140, rib_w=1.0)
        c.add(pts, nrms, cols, t0=4.0 + 0.3 * i)

    mounds = [  # burchak, masofa, radius
        (0.85, 55, 8.0), (2.80, 57, 7.0), (4.85, 55, 8.0),
        (1.50, 60, 4.5), (3.10, 60, 4.0), (4.55, 61, 4.5), (0.10, 59, 5.0),
        (2.35, 61, 3.5), (5.45, 60, 3.5),
    ]
    for ang, dist, R in mounds:
        n = int(60 * R)
        v = g2.randn(n, 3); v /= np.linalg.norm(v, axis=1, keepdims=True)
        v[:, 1] = np.abs(v[:, 1])
        ax = np.array([R, R * 0.55, R])
        cen = np.array([dist * np.cos(ang), -0.3, dist * np.sin(ang)])
        col = np.tile([0.98, 0.99, 1.0], (n, 1)) * (0.97 + 0.03 * g2.rand(n))[:, None]
        c.add(cen + v * ax, v / ax, col, t0=0.5)

    n = 600                                               # yaltiroq qor kristallari
    a = g2.rand(n) * TWO_PI
    r = 62 * np.sqrt(g2.rand(n))
    gx, gz = r * np.cos(a), r * np.sin(a)
    gy = -0.5 + drift_h(gx, gz) * np.clip((64 - r) / 10, 0, 1) + 0.3
    c.add(np.stack([gx, gy, gz], 1), np.tile([0, 1, 0], (n, 1)),
          np.tile([1.0, 1.0, 1.0], (n, 1)), em=1.0, t0=0.6)

    # 9) qor (har kadrda joyi qayta hisoblanadi)
    n_snow = 420
    c.add(np.zeros((n_snow, 3)), np.tile([0, 1, 0], (n_snow, 1)),
          np.tile([0.85, 0.9, 1.0], (n_snow, 1)), em=0.4, t0=0.8)
    # 10) salyut (har kadrda joyi qayta hisoblanadi)
    c.add(np.zeros((FW_N, 3)), np.tile([0, 0, 1], (FW_N, 1)),
          np.ones((FW_N, 3)), em=1.0, t0=0.0)
    P, N, C, EM, SPEC, T0, PH = c.finish()
    total = len(P)
    return dict(P=P, N=N, C=C, EM=EM, SPEC=SPEC, T0=T0, PH=PH, n_tree=n_tree,
                snow=slice(total - FW_N - n_snow, total - FW_N), n_snow=n_snow,
                fw=slice(total - FW_N, total))


SC = build_scene()
SNOW_SEED = np.random.RandomState(9).rand(SC["n_snow"], 4)


def snow_pos(t):
    s = SNOW_SEED
    x = (s[:, 0] * 2 - 1) * 105 + np.sin(t * 0.8 + s[:, 3] * 6.28) * 3
    z = (s[:, 1] * 2 - 1) * 105
    y = ((s[:, 2] * 190 - t * (12 + s[:, 3] * 18)) % 190) - 20
    return np.stack([x, y, z], 1).astype(np.float32)


# ───────────── Renderer ─────────────
class Renderer:
    def __init__(self, cols, rows, cw=6, ch=8):
        self.cols, self.rows, self.cw, self.ch = cols, rows, cw, ch
        self.W, self.H = cols * cw, rows * ch
        self.atlas = build_atlas(cw, ch)
        self.f = 1000.0 * min(self.W / 660.0, self.H / 720.0)
        self.light = np.array([-0.45, 0.55, 0.70], np.float32)
        self.light /= np.linalg.norm(self.light)
        hv = self.light + np.array([0, 0, 1], np.float32)
        self.half = (hv / np.linalg.norm(hv)).astype(np.float32)

    def points(self, t, yaw, fw_pos):
        P = SC["P"].copy()
        nt = SC["n_tree"]
        g = float(np.clip((t - 0.2) / 2.8, 0, 1))
        g = g * g * (3 - 2 * g)
        P[:nt] *= 0.15 + 0.85 * g
        P[SC["snow"]] = snow_pos(t)
        P[SC["fw"]] = fw_pos
        N = SC["N"]

        cy, sy_ = np.cos(yaw), np.sin(yaw)
        pitch = 0.24
        cp, sp = np.cos(pitch), np.sin(pitch)

        def view(v, shift=0.0):
            x = v[:, 0] * cy + v[:, 2] * sy_
            z = -v[:, 0] * sy_ + v[:, 2] * cy
            y = v[:, 1] - shift
            return x, y * cp - z * sp, y * sp + z * cp

        x, y, z = view(P, 62.0)
        nx, ny, nz = view(N)
        return x, y, z, nx, ny, nz

    def render(self, t, yaw=None, frame_no=0):
        cols, rows, cw, ch = self.cols, self.rows, self.cw, self.ch
        if yaw is None:
            yaw = yaw_at(t)
        fw_pos, fw_col, fw_alp = fw_state(t, yaw)
        x, y, z, nx, ny, nz = self.points(t, yaw, fw_pos)
        L, Hh = self.light, self.half
        lam = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
        shade = 0.45 + 0.85 * lam
        spec = SC["SPEC"] * np.clip(nx * Hh[0] + ny * Hh[1] + nz * Hh[2], 0, 1) ** 24 * 0.9
        tw = 0.45 + 0.55 * np.sin(t * 6 + SC["PH"])
        em = SC["EM"] * np.where(SC["EM"] > 0.95, tw, 1.0)
        fade = np.clip((t - SC["T0"]) / 0.6, 0, 1)
        fade[SC["fw"]] = (fw_alp > 0.01)
        cue = 0.78 + 0.22 * np.clip((z + 60) / 120, 0, 1)

        col = SC["C"] * (shade * cue)[:, None]
        col = col + SC["C"] * em[:, None] * 0.9 + spec[:, None]
        col = col * fade[:, None]
        col[SC["fw"]] = fw_col * (fw_alp[:, None] * 2.6)

        zc = 330.0 - z
        sx = self.W / 2 + self.f * x / zc
        sy = self.H * 0.60 - self.f * y / zc
        ci = np.floor(sx / cw).astype(np.int32)
        ri = np.floor(sy / ch).astype(np.int32)
        ok = (fade > 0) & (ci >= 0) & (ci < cols) & (ri >= 0) & (ri < rows)
        idx = (ri * cols + ci)[ok]
        d = zc[ok]
        zb = np.full(rows * cols, np.inf, np.float32)
        np.minimum.at(zb, idx, d)
        win = d <= zb[idx] + 0.02
        img = np.zeros((rows * cols, 3), np.float32)
        img[idx[win]] = col[ok][win]
        img = img.reshape(rows, cols, 3)

        # belgi tanlash
        atlas = self.atlas
        Ln = len(atlas)
        lum = img @ np.array([0.299, 0.587, 0.114], np.float32)
        xx = np.clip(lum, 0, 1.2) ** 0.62
        noise = np.random.RandomState(frame_no // 2).rand(rows, cols)
        gi = np.clip(xx * (Ln - 1) * 1.1 + (noise - 0.5) * 3.0 * (xx > 0.05), 0, Ln - 1).astype(np.int32)
        mx = img.max(axis=-1, keepdims=True)
        color = np.clip(img / np.maximum(mx, 0.30), 0, 1)
        glyph = atlas[gi]
        out = color[:, :, None, None, :] * (0.04 + 0.96 * glyph)[..., None]
        out = out.transpose(0, 2, 1, 3, 4).reshape(self.H, self.W, 3)
        u8 = (np.clip(out, 0, 1) * 255).astype(np.uint8)

        im = Image.fromarray(u8)
        blur = im.resize((self.W // 4, self.H // 4), Image.BILINEAR) \
                 .filter(ImageFilter.GaussianBlur(2.0)).resize((self.W, self.H), Image.BILINEAR)
        res = u8.astype(np.float32) + 0.8 * np.asarray(blur, dtype=np.float32)
        return np.clip(res, 0, 255).astype(np.uint8)


# ───────────── Oyna (tkinter) ─────────────
def run_window(r):
    import tkinter as tk
    from PIL import ImageTk

    root = tk.Tk()                       # <-- OYNA SHU YERDA OCHILADI
    root.title("Christmas Tree")
    root.geometry("1400x900")
    root.configure(bg="black")
    root.resizable(True, True)
    label = tk.Label(root, bd=0, bg="black")
    label.pack()

    st = {"paused": False, "t": 0.0, "last": time.time(), "n": 0, "img": None}

    def tick():
        now = time.time()
        if not st["paused"]:
            st["t"] += now - st["last"]
        st["last"] = now
        frame = r.render(st["t"], frame_no=st["n"])
        st["n"] += 1
        st["img"] = ImageTk.PhotoImage(Image.fromarray(frame))
        label.configure(image=st["img"])
        root.after(1, tick)

    def toggle(_e=None):
        st["paused"] = not st["paused"]

    def save(_e=None):
        Image.fromarray(r.render(st["t"], frame_no=st["n"])).save("screenshot.png")
        print("screenshot.png saqlandi")

    root.bind("<Escape>", lambda e: root.destroy())
    root.bind("<space>", toggle)
    root.bind("<s>", save)
    tick()
    root.mainloop()


# ───────────── Video ─────────────
def find_ffmpeg():
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def make_video(r, seconds, out):
    total = int(seconds * 30)
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        os.makedirs("frames3d", exist_ok=True)
        print("ffmpeg topilmadi -> kadrlar frames3d/ ga PNG qilib saqlanadi")
        print("Video uchun:  python -m pip install imageio-ffmpeg")
        for f in range(total):
            Image.fromarray(r.render(f / 30, frame_no=f)).save(f"frames3d/f_{f:04d}.png")
        return
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{r.W}x{r.H}", "-r", "30", "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(total):
        p.stdin.write(r.render(f / 30, frame_no=f).tobytes())
        if f % 15 == 0:
            print(f"{f}/{total}", end="\r", flush=True)
    p.stdin.close()
    p.wait()
    print(f"\nTayyor: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--time", type=float, default=7.5)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--vertical", action="store_true", help="720x1280 vertikal")
    ap.add_argument("--seconds", type=float, default=24)
    ap.add_argument("--out", default="xmas3d.mp4")
    a = ap.parse_args()

    r = Renderer(120, 160) if a.vertical else Renderer(110, 90, cw=8, ch=9)

    if a.preview:
        Image.fromarray(r.render(a.time, frame_no=int(a.time * 30))).save("preview3d.png")
        print("preview3d.png saqlandi")
    elif a.video:
        make_video(r, a.seconds, a.out)
    else:
        run_window(r)


if __name__ == "__main__":
    main()