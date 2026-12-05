"""
3D aylanuvchi ASCII Yangi yil archasi  (numpy + Pillow + tkinter)

    python xmas3d.py                 # OYNA ochiladi, archa jonli aylanadi
    python xmas3d.py --preview       # bitta kadr -> preview3d.png
    python xmas3d.py --video         # xmas3d.mp4 (oyna o'lchamida, 16 s)
    python xmas3d.py --video --vertical   # 720x1280 vertikal video

Oynada:  Esc = chiqish,  Space = to'xtatish,  S = rasmni saqlash
Salyutlar 4-soniyadan boshlab o'zi otilib turadi.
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
FW_SLOTS, FW_GAP, FW_START = 12, 0.9, 4.0     # nechta raketa, orasi (s), boshlanishi (s)
FW_PER, FW_TRAIL = 260, 9                     # portlashdagi zarralar, raketa izi
FW_PERIOD = FW_SLOTS * FW_GAP
FW_N = FW_SLOTS * (FW_PER + FW_TRAIL)
_rd = np.random.RandomState(21)
FW_DIR = _rd.randn(FW_SLOTS, FW_PER, 3)
FW_DIR /= np.linalg.norm(FW_DIR, axis=2, keepdims=True)
FW_SPD = 0.72 + 0.28 * _rd.rand(FW_SLOTS, FW_PER)
FW_MIX = _rd.rand(FW_SLOTS, FW_PER) < 0.4
FW_COLORS = np.array([(1.0, 0.30, 0.30), (1.0, 0.85, 0.30), (0.40, 0.70, 1.0),
                      (0.80, 0.40, 1.0), (0.50, 1.0, 0.60), (1.0, 0.55, 0.90)], np.float32)


def fw_state(t):
    """Har kadrda salyut zarralarining joyi, rangi va yorqinligini hisoblaydi."""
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
    return pos.reshape(-1, 3), col.reshape(-1, 3), alp.reshape(-1)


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

    # 3) oq aylana taglik
    n = 5200
    a = rng.rand(n) * TWO_PI
    r = 64 * np.sqrt(rng.rand(n))
    ring = 0.72 + 0.28 * (np.sin(r * 1.15) > 0)
    col = np.stack([0.80 * ring, 0.85 * ring, 0.92 * ring], 1)
    c.add(np.stack([r * np.cos(a), np.full(n, -0.5), r * np.sin(a)], 1),
          np.tile([0, 1, 0], (n, 1)), col, t0=0.3)
    n = 900
    a = rng.rand(n) * TWO_PI
    y = -rng.rand(n) * 4
    c.add(np.stack([64 * np.cos(a), y, 64 * np.sin(a)], 1),
          np.stack([np.cos(a), np.zeros(n), np.sin(a)], 1),
          np.tile([0.55, 0.60, 0.68], (n, 1)), t0=0.3)

    # 4) sovg'alar (qutilar)
    gifts = [  # burchak, masofa, (w,h,d), quti rangi, lenta rangi
        (0.4, 47, (14, 12, 14), (0.55, 0.25, 0.85), (1.0, 0.85, 0.3)),
        (1.3, 52, (16, 10, 12), (0.15, 0.65, 0.25), (0.95, 0.95, 1.0)),
        (2.3, 46, (12, 14, 12), (0.9, 0.12, 0.18), (1.0, 0.85, 0.3)),
        (3.3, 50, (15, 11, 15), (0.20, 0.40, 0.95), (0.95, 0.95, 1.0)),
        (4.3, 45, (13, 9, 13), (0.95, 0.55, 0.15), (0.2, 0.7, 0.3)),
        (5.4, 51, (15, 12, 14), (0.85, 0.15, 0.25), (1.0, 0.85, 0.3)),
    ]
    for gi, (ang, dist, (w, h, d), bc, rc) in enumerate(gifts):
        pts, nrms, cols = [], [], []
        per = 230
        for axis in range(3):
            for sign in (-1, 1):
                p = (rng.rand(per, 3) - 0.5) * np.array([w, h, d])
                nn = np.zeros((per, 3)); nn[:, axis] = sign
                p[:, axis] = sign * (w, h, d)[axis] / 2
                pts.append(p); nrms.append(nn)
                col = np.tile(bc, (per, 1)).astype(np.float64)
                other = [k for k in range(3) if k != axis]
                rib = (np.abs(p[:, other[0]]) < 1.3) | (np.abs(p[:, other[1]]) < 1.3)
                col[rib] = rc
                cols.append(col)
        pts = np.concatenate(pts); nrms = np.concatenate(nrms); cols = np.concatenate(cols)
        ca, sa = np.cos(ang * 2.1), np.sin(ang * 2.1)        # qutini o'z o'qida buramiz
        rot = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
        pts = pts @ rot.T; nrms = nrms @ rot.T
        pts = pts + np.array([dist * np.cos(ang), h / 2, dist * np.sin(ang)])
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
        self.f = 1150.0 * min(self.W / 660.0, self.H / 720.0)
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
            yaw = 0.5 + t * 0.42
        fw_pos, fw_col, fw_alp = fw_state(t)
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
        sy = self.H * 0.50 - self.f * y / zc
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
    ap.add_argument("--time", type=float, default=11.0)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--vertical", action="store_true", help="720x1280 vertikal")
    ap.add_argument("--seconds", type=float, default=16)
    ap.add_argument("--out", default="xmas3d.mp4")
    a = ap.parse_args()

    r = Renderer(120, 160) if a.vertical else Renderer(140, 90, cw=8, ch=9)

    if a.preview:
        Image.fromarray(r.render(a.time, frame_no=int(a.time * 30))).save("preview3d.png")
        print("preview3d.png saqlandi")
    elif a.video:
        make_video(r, a.seconds, a.out)
    else:
        run_window(r)


if __name__ == "__main__":
    main()