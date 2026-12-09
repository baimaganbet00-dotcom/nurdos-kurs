import json, math, subprocess, sys, functools
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

SRC = sys.argv[1]
AUDIO = sys.argv[2]
OUT = sys.argv[3]
PREVIEW = sys.argv[4] if len(sys.argv) > 4 else None  # comma list of times -> stills

W, H, FPS = 1080, 1920, 30
TOTAL = 27.0
SRC_DUR = 23.49
CUTS = [4.0, 15.733, 20.2]

FD = '/usr/share/fonts/opentype/inter/'
FONT = {
    'black': FD + 'InterDisplay-Black.otf',
    'blackit': FD + 'InterDisplay-BlackItalic.otf',
    'xbold': FD + 'InterDisplay-ExtraBold.otf',
    'bold': FD + 'InterDisplay-Bold.otf',
    'medit': FD + 'InterDisplay-MediumItalic.otf',
    'boldit': FD + 'InterDisplay-BoldItalic.otf',
    'semi': FD + 'InterDisplay-SemiBold.otf',
}

@functools.lru_cache(None)
def font(k, s):
    return ImageFont.truetype(FONT[k], s)

# ---------------- timing -----------------
words = json.load(open('words.json'))
ANCH = [(0, 0), (0.28, 0.37), (10.74, 10.8), (11.2, 11.53), (12.56, 12.56),
        (15.6, 15.71), (19.86, 20.3), (22.38, 22.45)]

def remap(g):
    for (a0, b0), (a1, b1) in zip(ANCH, ANCH[1:]):
        if g <= a1:
            return b0 + (g - a0) * (b1 - b0) / (a1 - a0)
    return g

def T(i, lead=0.05):
    return remap(words[i]['start']) - lead

# ---------------- easing -----------------
def cl(x, a=0.0, b=1.0):
    return max(a, min(b, x))
def eo_cubic(p): return 1 - (1 - p) ** 3
def eo_expo(p): return 1 if p >= 1 else 1 - 2 ** (-10 * p)
def eo_back(p, s=1.9):
    p -= 1
    return 1 + (s + 1) * p ** 3 + s * p ** 2
def eio(p): return p * p * (3 - 2 * p)

# ---------------- colors -----------------
YELLOW = ((255, 244, 92), (255, 206, 0))
PINK = ((255, 110, 238), (232, 22, 196))
WHITE = ((255, 255, 255), (255, 255, 255))

def gradient(w, h, c):
    a = np.array(c[0], float); b = np.array(c[1], float)
    t = np.linspace(0, 1, h)[:, None]
    g = a * (1 - t) + b * t
    g = np.repeat(g[:, None, :], w, axis=1)
    return Image.fromarray(g.astype(np.uint8), 'RGB')

# ---------------- text layers -----------------
def render_runs(runs, strike=0.0, strike_col=PINK):
    """runs: list of (text, fontkey, size, color). Returns RGBA layer (with shadow), center = anchor."""
    maxs = max(r[2] for r in runs)
    pad = int(maxs * 0.45)
    items = []
    x = 0
    asc = max(font(r[1], r[2]).getmetrics()[0] for r in runs)
    desc = max(font(r[1], r[2]).getmetrics()[1] for r in runs)
    for ri, (txt, fk, sz, col) in enumerate(runs):
        f = font(fk, sz)
        track = -0.035 * sz if fk in ('black', 'blackit', 'xbold') else -0.015 * sz
        for ch in txt:
            items.append((x, ch, f, ri))
            x += f.getlength(ch) + track
        x -= track
        if ri < len(runs) - 1:
            x += sz * 0.22
    tw = int(x) + 1
    th = asc + desc
    cw, ch_ = tw + 2 * pad, th + 2 * pad
    base = pad + asc
    color = Image.new('RGB', (cw, ch_), (255, 255, 255))
    mask = Image.new('L', (cw, ch_), 0)
    for ri, (txt, fk, sz, col) in enumerate(runs):
        m = Image.new('L', (cw, ch_), 0)
        d = ImageDraw.Draw(m)
        for (xx, c, f, r) in items:
            if r == ri:
                d.text((pad + xx, base), c, font=f, fill=255, anchor='ls')
        bb = m.getbbox()
        if bb:
            gh = bb[3] - bb[1]
            g = gradient(cw, max(gh, 1), col)
            gi = Image.new('RGB', (cw, ch_), col[1])
            gi.paste(g, (0, bb[1]))
            color.paste(gi, (0, 0), m)
        mask = Image.fromarray(np.maximum(np.array(mask), np.array(m)))
    if strike > 0:
        bb = mask.getbbox()
        sx0, sx1 = bb[0] - maxs * 0.06, bb[0] + (bb[2] - bb[0] + maxs * 0.12) * strike - maxs * 0.06
        ym = base - asc * 0.36
        hh = maxs * 0.06
        sm = Image.new('L', (cw, ch_), 0)
        ImageDraw.Draw(sm).polygon([(sx0, ym - hh / 2 + 6), (sx1, ym - hh / 2 - 6 * strike),
                                    (sx1, ym + hh / 2 - 6 * strike), (sx0, ym + hh / 2 + 6)], fill=255)
        color.paste(Image.new('RGB', (cw, ch_), strike_col[1]), (0, 0), sm)
        mask = Image.fromarray(np.maximum(np.array(mask), np.array(sm)))
    # soft shadow for readability on snow
    sh = mask.filter(ImageFilter.GaussianBlur(maxs * 0.09))
    sh = Image.fromarray((np.array(sh) * 0.55).astype(np.uint8))
    shadow = Image.new('RGBA', (cw, ch_), (0, 0, 0, 0))
    off = int(maxs * 0.05)
    shm = Image.new('L', (cw, ch_), 0); shm.paste(sh.crop((0, 0, cw, ch_ - off)), (0, off))
    shadow.paste(Image.new('RGBA', (cw, ch_), (10, 8, 20, 255)), (0, 0), shm)
    txt = color.convert('RGBA'); txt.putalpha(mask)
    return Image.alpha_composite(shadow, txt)

LAYER_CACHE = {}
def layer_for(key, runs, strike=0.0, scol=PINK):
    k = (key, round(strike, 2))
    if k not in LAYER_CACHE:
        LAYER_CACHE[k] = render_runs(runs, strike, scol)
    return LAYER_CACHE[k]

def motion_blur(arr, dx, dy):
    n = int(min(14, max(abs(dx), abs(dy))))
    if n < 2:
        return arr
    acc = np.zeros_like(arr, dtype=np.float32)
    for i in range(n):
        f = i / (n - 1) - 0.5
        acc += np.roll(np.roll(arr, int(round(dx * f)), 1), int(round(dy * f)), 0)
    return (acc / n).astype(np.uint8)

def place(frame, lay, cx, cy, scale=1.0, alpha=1.0, blur=0.0, mbx=0.0, mby=0.0):
    if alpha <= 0.01 or scale <= 0.02:
        return
    if abs(scale - 1) > 0.004:
        lay = lay.resize((max(1, int(lay.width * scale)), max(1, int(lay.height * scale))), Image.BICUBIC)
    if blur > 0.4:
        lay = lay.filter(ImageFilter.GaussianBlur(blur))
    if abs(mbx) >= 2 or abs(mby) >= 2:
        a = np.array(lay)
        pw = int(abs(mbx)) + 2; ph = int(abs(mby)) + 2
        a = np.pad(a, ((ph, ph), (pw, pw), (0, 0)))
        lay = Image.fromarray(motion_blur(a, mbx, mby), 'RGBA')
    if alpha < 0.999:
        a = np.array(lay); a[..., 3] = (a[..., 3] * alpha).astype(np.uint8); lay = Image.fromarray(a, 'RGBA')
    x = int(round(cx - lay.width / 2)); y = int(round(cy - lay.height / 2))
    frame.alpha_composite(lay, (x, y)) if (x >= 0 and y >= 0 and x + lay.width <= W and y + lay.height <= H) else _safe_comp(frame, lay, x, y)

def _safe_comp(frame, lay, x, y):
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + lay.width), min(H, y + lay.height)
    if x1 <= x0 or y1 <= y0:
        return
    frame.alpha_composite(lay.crop((x0 - x, y0 - y, x1 - x, y1 - y)), (x0, y0))

# ---------------- elements -----------------
class E:
    def __init__(s, t0, t1, runs, x, y, anim='pop', dur=None, strike_t=None, scol=PINK,
                 idle=0.035, echo=False, out='blur', align='c'):
        s.t0, s.t1, s.runs, s.x, s.y, s.anim, s.strike_t, s.scol = t0, t1, runs, x, y, anim, strike_t, scol
        s.idle, s.echo, s.out, s.align = idle, echo, out, align
        s.dur = dur or {'pop': 0.34, 'blur': 0.38, 'slideL': 0.42, 'slideR': 0.42, 'slideU': 0.36,
                        'drop': 0.38, 'stamp': 0.22}[anim]
        s.key = id(s)

    def draw(s, frame, t):
        OUTD = 0.2
        if t < s.t0 or t > s.t1 + OUTD:
            return
        st = 0.0
        if s.strike_t is not None and t >= s.strike_t:
            st = round(cl((t - s.strike_t) / 0.2) * 10) / 10
            st = eo_cubic(st) if st < 1 else 1
        lay = layer_for(s.key, tuple(s.runs), st, s.scol)
        p = cl((t - s.t0) / s.dur)
        sc, al, bl, dx, dy, mbx, mby = 1, 1, 0, 0, 0, 0, 0
        a = s.anim
        if a == 'pop':
            sc = 0.3 + 0.7 * eo_back(p); al = cl(p * 2.6); bl = (1 - p) ** 2 * 9
        elif a == 'blur':
            sc = 1.28 - 0.28 * eo_cubic(p); al = eo_cubic(p); bl = (1 - p) ** 1.6 * 20
        elif a in ('slideL', 'slideR'):
            sg = -1 if a == 'slideL' else 1
            dx = sg * 320 * (1 - eo_expo(p)); al = cl(p * 3)
            v = sg * 320 * (eo_expo(cl(p + 0.05)) - eo_expo(p))
            mbx = -v * 2.2
        elif a == 'slideU':
            dy = 110 * (1 - eo_expo(p)); al = cl(p * 3)
            mby = -110 * (eo_expo(cl(p + 0.06)) - eo_expo(p)) * 2.2
        elif a == 'drop':
            dy = -130 * (1 - eo_back(p, 1.4)); al = cl(p * 3); bl = (1 - p) * 5
        elif a == 'stamp':
            sc = 2.4 - 1.4 * eo_cubic(p); al = cl(p * 2.2); bl = (1 - p) * 16
        # idle drift
        life = max(0.5, s.t1 - s.t0)
        sc *= 1 + s.idle * cl((t - s.t0) / life)
        # exit
        if t > s.t1:
            q = cl((t - s.t1) / OUTD)
            al *= 1 - q; bl += q * 14; sc *= 1 + 0.12 * q; dy -= 40 * q
        x = s.x + dx
        if s.align == 'l':
            x = s.x + lay.width * sc / 2 + dx
        elif s.align == 'r':
            x = s.x - lay.width * sc / 2 + dx
        if s.echo and t - s.t0 < 1.3 and t >= s.t0 + 0.12:
            for k in range(2):
                q = ((t - s.t0 - 0.12) / 0.55 + k * 0.5) % 1.0
                place(frame, lay, x, s.y + dy, sc * (1 + 0.55 * q), al * 0.38 * (1 - q) ** 1.5, 3 + 10 * q)
        place(frame, lay, x, s.y + dy, sc, al, bl, mbx, mby)

# ---------------- timeline -----------------
EL = []
def add(*a, **k):
    e = E(*a, **k); EL.append(e); return e

# G1  (wide shot, text above the head)
g1e = T(11) - 0.12
add(T(0), g1e, [('У тебя есть', 'bold', 66, WHITE)], 540, 250, 'drop')
add(T(3), g1e, [('БИЗНЕС', 'black', 200, YELLOW)], 540, 385, 'pop')
add(T(7), g1e, [('громко', 'blackit', 150, PINK)], 540, 1010, 'pop', echo=True)
add(T(8), g1e, [('заявить о себе?', 'medit', 72, WHITE)], 540, 1125, 'slideU')
# G2
add(T(11), 4.22, [('Тогда тебе', 'medit', 72, WHITE)], 540, 960, 'blur')
add(3.55, 4.22, [('к нам', 'black', 190, YELLOW)], 540, 1100, 'pop')
# G3 brand stack (top)
g3e = T(21) - 0.1
add(T(15), g3e, [('Контент', 'xbold', 104, WHITE)], 470, 215, 'slideL')
add(T(16), g3e, [('КРИЭЙТОР', 'black', 150, PINK)], 560, 320, 'slideR')
add(T(17), g3e, [('агентство', 'blackit', 118, YELLOW)], 520, 428, 'blur')
add(T(19), g3e, [('к вашим', 'medit', 64, WHITE), ('услугам', 'boldit', 64, WHITE)], 540, 1000, 'slideU')
# G4 "no more need" list
g4e = T(34) - 0.1
add(T(21), g4e, [('Больше не надо', 'xbold', 70, WHITE)], 540, 880, 'pop')
add(T(24), T(26) - 0.12, [('заморачиваться', 'blackit', 108, PINK)], 540, 1000, 'blur',
    strike_t=T(24) + 0.6, scol=YELLOW)
add(T(26), g4e, [('идеей', 'medit', 62, WHITE), ('РЕКЛАМЫ', 'black', 100, YELLOW)], 540, 1000, 'slideL',
    strike_t=T(28) - 0.05, scol=PINK)
add(T(28), g4e, [('искать', 'medit', 62, WHITE), ('АКТЕРОВ', 'black', 100, PINK)], 540, 1112, 'slideR',
    strike_t=T(30), scol=YELLOW)
add(T(32), g4e, [('услуги', 'medit', 58, WHITE), ('МОБИЛОГРАФА', 'black', 86, YELLOW)], 540, 1220, 'slideL',
    strike_t=T(33) + 0.55, scol=PINK)
# G5 spectrum -> именно МЫ
g5a = T(38) - 0.1
add(T(34), g5a, [('Весь этот', 'bold', 66, WHITE)], 540, 890, 'drop')
add(T(36), g5a, [('СПЕКТР', 'black', 200, YELLOW)], 540, 1030, 'pop')
add(T(37), g5a, [('услуг', 'blackit', 112, WHITE)], 540, 1165, 'blur')
g5e = T(41) - 0.15
add(T(38), g5e, [('предоставляем', 'medit', 70, WHITE)], 540, 900, 'blur')
add(T(39), g5e, [('именно', 'xbold', 92, WHITE)], 540, 1005, 'slideU')
add(T(40), g5e, [('МЫ', 'black', 320, PINK)], 540, 1190, 'stamp')
# G6 process bar
g6e = 20.08
add(T(43), g6e, [('весь', 'medit', 70, WHITE)], 540, 880, 'blur')
add(T(44), g6e, [('ПРОЦЕСС', 'black', 150, WHITE)], 540, 1000, 'pop')
add(T(45), g6e, [('от', 'medit', 56, WHITE), ('идеи', 'blackit', 74, YELLOW)], 120, 1150, 'slideL', align='l')
add(T(47), g6e, [('до', 'medit', 56, WHITE), ('готового', 'blackit', 74, WHITE)], 960, 1150, 'slideR', align='r')
add(T(49), g6e, [('ВИДЕОРОЛИКА', 'black', 108, PINK)], 540, 1335, 'pop')
BAR = (T(45), T(49) + 0.05, g6e)  # start, full, end
# G7 final call
g7e = 22.75
add(T(52), g7e, [('Развивайте', 'medit', 80, WHITE)], 540, 195, 'blur')
add(T(53), g7e, [('свой', 'bold', 74, WHITE)], 540, 300, 'drop')
add(T(54), g7e, [('БИЗНЕС', 'black', 190, YELLOW)], 540, 445, 'pop')
add(T(55), g7e, [('вместе', 'blackit', 96, PINK), ('с нами', 'blackit', 96, PINK)], 540, 595, 'slideU')

# punch-in keyword impulses for camera
PUNCH = [T(3), T(7), 3.55, T(16), T(24), T(36), T(44), T(49), T(54)]
STAMP = T(40)
END0 = 22.6

# ---------------- camera -----------------
faces = json.load(open('faces.json'))
def face_anchor(t):
    pts = [f for f in faces if len(f) == 5 and 90 <= f[3] <= 240 and 360 <= f[2] <= 800 and 280 <= f[1] <= 760]
    # shot-specific
    shot = sum(t >= c for c in CUTS)
    lo = [0] + CUTS; hi = CUTS + [99]
    sel = [f for f in pts if lo[shot] <= f[0] < hi[shot]]
    if shot == 3 or not sel:
        return (540, 720)
    near = sorted(sel, key=lambda f: abs(f[0] - t))[:5]
    xs = sorted(f[1] + f[3] / 2 for f in near); ys = sorted(f[2] + f[3] / 2 for f in near)
    return (xs[len(xs) // 2] * W / 1072, ys[len(ys) // 2])

# precompute smoothed anchors
AN = []
for i in range(int(TOTAL * FPS) + 1):
    AN.append(face_anchor(min(i / FPS, SRC_DUR - 0.05)))
AN = np.array(AN, float)
k = 9
sm = np.copy(AN)
for i in range(len(AN)):
    t = i / FPS
    shot = sum(t >= c for c in CUTS)
    lo = ([0] + CUTS)[shot]; hi = (CUTS + [99])[shot]
    idx = [j for j in range(i - k, i + k + 1) if 0 <= j < len(AN) and lo <= j / FPS < hi]
    sm[i] = AN[idx].mean(0)
AN = sm

# jump reframes inside the long shot (base zoom per segment)
REFRAME = [(0, 1.0), (CUTS[0], 1.0), (T(21) - 0.03, 1.13), (T(28) - 0.03, 1.02), (T(32) - 0.03, 1.09),
           (T(34) - 0.03, 1.16), (T(38) - 0.03, 1.04), (CUTS[1], 1.0), (T(45) - 0.03, 1.1), (CUTS[2], 1.0)]

def cam(t):
    base = 1.0
    seg0 = 0
    for tt, z in REFRAME:
        if t >= tt:
            base, seg0 = z, tt
    s = base * (1 + 0.012 * (t - seg0))  # slow push
    for pt in PUNCH:
        d = t - pt
        if 0 <= d < 0.9:
            s *= 1 + 0.035 * eo_cubic(cl(d / 0.12)) * (1 - eio(cl((d - 0.12) / 0.78)))
    d = t - STAMP
    ox = oy = 0
    if 0 <= d < 0.5:
        s *= 1 + 0.07 * (1 - eo_cubic(cl(d / 0.5)))
        amp = 14 * (1 - d / 0.5)
        ox = amp * math.sin(d * 90); oy = amp * math.cos(d * 70)
    return s, ox, oy

def zoom_img(img, s, ax, ay, ox=0, oy=0):
    a = 1 / s
    return img.transform((W, H), Image.AFFINE, (a, 0, ax - ax * a - ox * a, 0, a, ay - ay * a - oy * a),
                         Image.BILINEAR)

def trans_amount(t):
    """returns (extra zoom, blur strength) around cuts"""
    for c in CUTS:
        d = t - c
        if -0.17 <= d < 0:
            q = (d + 0.17) / 0.17
            return 1 + 0.22 * q * q, q
        if 0 <= d < 0.27:
            q = 1 - eo_cubic(d / 0.27)
            return 1 + 0.22 * q, q
    return 1.0, 0.0

# ---------------- special drawings -----------------
def draw_bar(frame, t):
    b0, b1, be = BAR
    if t < b0 or t > be + 0.2:
        return
    al = cl((t - b0) / 0.2) * (1 - cl((t - be) / 0.2))
    x0, x1, y = 130, 950, 1240
    p = eio(cl((t - b0 - 0.1) / (b1 - b0 - 0.1)))
    lay = Image.new('RGBA', (W, 120), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    cy = 60
    # shadow
    d.rounded_rectangle((x0, cy - 9, x1, cy + 9), 9, fill=(0, 0, 0, 90))
    lay = lay.filter(ImageFilter.GaussianBlur(6))
    d = ImageDraw.Draw(lay)
    d.rounded_rectangle((x0, cy - 6, x1, cy + 6), 6, fill=(255, 255, 255, 80))
    xe = x0 + (x1 - x0) * p
    if xe > x0 + 12:
        g = gradient(int(xe - x0) + 1, 12, ((255, 230, 0), (255, 60, 220)))
        # horizontal gradient yellow -> pink
        ga = np.array(g)
        hx = np.linspace(0, 1, ga.shape[1])[None, :, None]
        ga = (np.array((255, 225, 0)) * (1 - hx * (xe - x0) / (x1 - x0)) +
              np.array((255, 50, 215)) * (hx * (xe - x0) / (x1 - x0)))
        ga = np.repeat(ga, 12, 0).astype(np.uint8)
        m = Image.new('L', (int(xe - x0) + 1, 12), 0)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, int(xe - x0), 11), 6, fill=255)
        lay.paste(Image.fromarray(ga, 'RGB'), (x0, cy - 6), m)
    for xx, col, on in ((x0, (255, 225, 0), True), (x1, (255, 50, 215), p >= 0.999)):
        r = 15 if on else 11
        d.ellipse((xx - r, cy - r, xx + r, cy + r), fill=col + (255,) if on else (255, 255, 255, 120))
    # moving glow head
    if 0 < p < 1:
        d.ellipse((xe - 12, cy - 12, xe + 12, cy + 12), fill=(255, 255, 255, 255))
    if al < 1:
        a = np.array(lay); a[..., 3] = (a[..., 3] * al).astype(np.uint8); lay = Image.fromarray(a)
    frame.alpha_composite(lay, (0, y - 60))

EMOJI = ImageFont.truetype('/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf', 109)
def phone_icon(col):
    s = 112
    ic = Image.new('RGBA', (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(ic)
    g = gradient(s, s, col)
    m = Image.new('L', (s, s), 0); ImageDraw.Draw(m).ellipse((0, 0, s - 1, s - 1), fill=255)
    ic.paste(g, (0, 0), m)
    e = Image.new('RGBA', (140, 140), (0, 0, 0, 0))
    ImageDraw.Draw(e).text((70, 70), '\U0001F4DE', font=EMOJI, embedded_color=True, anchor='mm')
    e = e.resize((66, 66), Image.LANCZOS)
    ic.alpha_composite(e, ((s - 66) // 2, (s - 66) // 2))
    return ic

NUMS = [('+7 707 360 7822', YELLOW), ('+7 778 332 6855', PINK)]
CARD = {}
def number_card(i):
    if i in CARD:
        return CARD[i]
    txt, col = NUMS[i]
    pw, ph = 960, 170
    lay = Image.new('RGBA', (pw + 80, ph + 80), (0, 0, 0, 0))
    sh = Image.new('L', lay.size, 0)
    ImageDraw.Draw(sh).rounded_rectangle((40, 52, 40 + pw, 52 + ph), 85, fill=120)
    sh = sh.filter(ImageFilter.GaussianBlur(18))
    lay.paste(Image.new('RGBA', lay.size, (0, 0, 0, 255)), (0, 0), sh)
    pill = Image.new('L', lay.size, 0)
    ImageDraw.Draw(pill).rounded_rectangle((40, 40, 40 + pw, 40 + ph), 85, fill=255)
    glass = Image.new('RGBA', lay.size, (255, 255, 255, 34))
    lay.paste(Image.alpha_composite(lay, glass), (0, 0), pill)
    ImageDraw.Draw(lay).rounded_rectangle((40, 40, 40 + pw, 40 + ph), 85, outline=(255, 255, 255, 110), width=3)
    lay.alpha_composite(phone_icon(col), (40 + 29, 40 + 29))
    CARD[i] = lay
    return lay

DIG = {}
def digit_layer(ch, col):
    k = (ch, col)
    if k not in DIG:
        DIG[k] = render_runs([(ch, 'black', 84, col)])
    return DIG[k]

def draw_endcard(frame, t):
    if t < END0 + 0.25:
        return
    for i, (txt, col) in enumerate(NUMS):
        t0 = END0 + 0.3 + i * 0.35
        if t < t0:
            continue
        p = cl((t - t0) / 0.5)
        sg = -1 if i == 0 else 1
        dx = sg * 700 * (1 - eo_expo(p))
        v = sg * 700 * (eo_expo(cl(p + 0.04)) - eo_expo(p))
        cy = 860 + i * 230
        card = number_card(i)
        place(frame, card, 540 + dx, cy, 1.0, cl(p * 2.5), 0, -v * 1.6, 0)
        # digits typed in with per-char drop + blur
        f = font('black', 84)
        x = 540 - 480 + 165 + dx
        for j, c in enumerate(txt):
            adv = f.getlength(c) - 0.035 * 84
            if c != ' ':
                tc = t0 + 0.25 + j * 0.035
                q = cl((t - tc) / 0.28)
                if q > 0:
                    cc = col if j < 2 else WHITE
                    dl = digit_layer(c, cc)
                    place(frame, dl, x + adv / 2, cy + 2 - 50 * (1 - eo_back(q, 1.6)), 1.0, cl(q * 2.5), (1 - q) * 8)
            x += adv
    # subtle top/bottom accent lines
    p = cl((t - END0 - 0.9) / 0.5)
    if p > 0:
        d = ImageDraw.Draw(frame)
        w = 260 * eo_expo(p)
        d.rounded_rectangle((540 - w, 676, 540 + w, 684), 4, fill=(255, 225, 0, int(230 * p)))
        d.rounded_rectangle((540 - w, 1316, 540 + w, 1324), 4, fill=(255, 50, 215, int(230 * p)))

# ---------------- main loop -----------------
def src_reader():
    cmd = ['ffmpeg', '-v', 'error', '-i', SRC, '-vf',
           'scale=1080:1934:flags=lanczos,crop=1080:1920,eq=contrast=1.07:saturation=1.14:gamma=0.97,'
           'colorbalance=rs=0.03:gs=0.0:bs=-0.02:rm=0.02:bm=-0.02,unsharp=5:5:0.4',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-r', str(FPS), '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield Image.frombuffer('RGB', (W, H), b, 'raw', 'RGB', 0, 1)

HOLD_I = int(22.93 * FPS)
_hold = [None]
def frames():
    for i, f in enumerate(src_reader()):
        if i == HOLD_I:
            _hold[0] = f
        yield f if i <= HOLD_I else _hold[0]

def render_frame(src, t, i):
    s, ox, oy = cam(t)
    tz, tb = trans_amount(t)
    ax, ay = AN[min(i, len(AN) - 1)]
    if tb > 0.02:
        n = 7
        acc = np.zeros((H, W, 3), np.float32)
        for k in range(n):
            acc += np.asarray(zoom_img(src, s * tz * (1 + 0.022 * tb * k), ax, ay, ox, oy), np.float32)
        fr = Image.fromarray((acc / n).astype(np.uint8))
    else:
        fr = zoom_img(src, s, ax, ay, ox, oy)
    if t >= END0:
        q = eio(cl((t - END0) / 0.55))
        small = fr.resize((270, 480), Image.BILINEAR).filter(ImageFilter.GaussianBlur(1 + 5 * q))
        bl = small.resize((W, H), Image.BICUBIC)
        fr = Image.blend(fr, bl, q)
        fr = Image.fromarray((np.asarray(fr, np.float32) * (1 - 0.5 * q)).astype(np.uint8))
    fr = fr.convert('RGBA')
    for e in EL:
        e.draw(fr, t)
    draw_bar(fr, t)
    draw_endcard(fr, t)
    if t > TOTAL - 0.35:
        q = cl((t - (TOTAL - 0.35)) / 0.35)
        fr = Image.fromarray((np.asarray(fr.convert('RGB'), np.float32) * (1 - q)).astype(np.uint8)).convert('RGBA')
    return fr.convert('RGB')

def main():
    nframes = int(TOTAL * FPS)
    if PREVIEW:
        times = [float(x) for x in PREVIEW.split(',')]
        want = {int(round(x * FPS)): x for x in times}
        last = None
        for i, src in enumerate(frames()):
            last = src
            if i in want:
                render_frame(src, i / FPS, i).save('prev_%05.2f.jpg' % want[i], quality=88)
        for fi, x in want.items():
            if fi >= i:
                render_frame(last, fi / FPS, fi).save('prev_%05.2f.jpg' % x, quality=88)
        return
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                            '-r', str(FPS), '-i', '-', '-i', AUDIO, '-filter_complex',
                            '[0:v]vignette=angle=PI/5:mode=forward,noise=alls=3:allf=t,format=yuv420p[v];'
                            '[1:a]afade=t=out:st=23.1:d=0.38,apad[a]',
                            '-map', '[v]', '-map', '[a]', '-t', str(TOTAL), '-c:v', 'libx264', '-preset', 'slow',
                            '-crf', '17', '-profile:v', 'high', '-c:a', 'aac', '-b:a', '192k',
                            '-movflags', '+faststart', OUT], stdin=subprocess.PIPE)
    last = None
    i = 0
    for src in frames():
        last = src
        enc.stdin.write(render_frame(src, i / FPS, i).tobytes()); i += 1
        if i % 60 == 0:
            print('frame', i, flush=True)
    while i < nframes:
        enc.stdin.write(render_frame(last, i / FPS, i).tobytes()); i += 1
    enc.stdin.close(); enc.wait()
    print('done', i)

main()
