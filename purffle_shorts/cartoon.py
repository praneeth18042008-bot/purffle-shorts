import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter

W, H, FPS = 720, 1280, 24
BW, BH = 900, 1600  # backgrounds are larger than the frame so the camera can move
HAIR, SKIN, COAT, SCARF, LEG, BOOT = (
    (205, 82, 45),
    (255, 226, 205),
    (240, 176, 48),
    (38, 142, 112),
    (58, 50, 78),
    (112, 66, 48),
)
INK = (35, 26, 40)


def ease(t):
    t = min(max(t, 0), 1)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def shaded(canvas, pts=None, color=(0, 0, 0), ell=None, line=None, width=0, rim=(255, 200, 150), bevel=None):
    """Draw one shape with volume: a soft height field gives diffuse light, shadow side and rim light."""
    if line:
        xs, ys = zip(*line)
        box = (min(xs) - width, min(ys) - width, max(xs) + width, max(ys) + width)
    elif ell:
        box = ell
    else:
        xs, ys = zip(*pts)
        box = (min(xs), min(ys), max(xs), max(ys))
    pad = 6
    x0, y0 = int(box[0]) - pad, int(box[1]) - pad
    w, h = int(box[2] - box[0]) + pad * 2 + 2, int(box[3] - box[1]) + pad * 2 + 2
    m = Image.new("L", (w * 2, h * 2))
    d = ImageDraw.Draw(m)

    def T(x, y):
        return ((x - x0) * 2, (y - y0) * 2)

    if line:
        d.line([T(*p) for p in line], fill=255, width=int(width * 2), joint="curve")
        for p in (line[0], line[-1]):
            cx, cy = T(*p)
            d.ellipse((cx - width, cy - width, cx + width, cy + width), fill=255)
    elif ell:
        d.ellipse((*T(ell[0], ell[1]), *T(ell[2], ell[3])), fill=255)
    else:
        d.polygon([T(*p) for p in pts], fill=255)
    m = m.resize((w, h), Image.LANCZOS)
    r = bevel or max(3, min(w, h) * 0.16)
    hm = gaussian_filter(np.asarray(m, np.float32), r) / 255 * r * 2.4
    gy, gx = np.gradient(hm)
    n = np.sqrt(gx * gx + gy * gy + 1)
    lit = np.clip((gx * 0.55 + gy * 0.65 + 0.62) / n, 0, 1)  # key light from upper left
    rimv = np.clip((-gx * 0.9 + gy * 0.1) / n, 0, 1) ** 2  # coloured rim from the right
    rgb = (
        np.array(color, np.float32) * (0.48 + 0.72 * lit)[..., None]
        + np.array(rim, np.float32) * (rimv * 0.55)[..., None]
    )
    a = np.asarray(m, np.float32)
    edge = np.asarray(m.filter(ImageFilter.MaxFilter(5)), np.float32)
    base = Image.new("RGBA", (w, h), (*INK, 0))
    base.putalpha(Image.fromarray((edge * 0.7).astype(np.uint8)))
    top = Image.fromarray(np.dstack([np.clip(rgb, 0, 255), a]).astype(np.uint8), "RGBA")
    base.alpha_composite(top)
    canvas.alpha_composite(base, (max(x0, 0), max(y0, 0)), (max(-x0, 0), max(-y0, 0)))


def soft(canvas, ell, color, alpha, blur):
    pad = int(blur * 3)
    w, h = int(ell[2] - ell[0]) + pad * 2, int(ell[3] - ell[1]) + pad * 2
    g = Image.new("RGBA", (w, h), (*color, 0))
    m = Image.new("L", (w, h))
    ImageDraw.Draw(m).ellipse((pad, pad, w - pad, h - pad), fill=alpha)
    g.putalpha(m.filter(ImageFilter.GaussianBlur(blur)))
    x, y = int(ell[0]) - pad, int(ell[1]) - pad
    canvas.alpha_composite(g, (max(x, 0), max(y, 0)), (max(-x, 0), max(-y, 0)))


def limb(origin, a1, l1, a2, l2):
    """Two-segment limb; angles in degrees from straight down, positive = to screen right."""
    x, y = origin
    j = (x + l1 * math.sin(math.radians(a1)), y + l1 * math.cos(math.radians(a1)))
    return [origin, j, (j[0] + l2 * math.sin(math.radians(a2)), j[1] + l2 * math.cos(math.radians(a2)))]


def character(
    t,
    walk=0.0,
    phase=0.0,
    turn=0.0,
    back=False,
    arm_l=(-22, -8),
    arm_r=(22, 8),
    blink=0.0,
    shock=0.0,
    sad=False,
    rim=(255, 180, 120),
):
    """One design for every shot. turn: -1 (left) .. 1 (right)."""
    im = Image.new("RGBA", (600, 860))
    S = math.sin(phase)
    bob = -abs(math.cos(phase)) * 14 * walk + math.sin(t * 2.2) * 3
    cx = 300
    hip = 600 + bob
    sh = 445 + bob
    tx = turn * 14
    for side in (-1, 1):
        sw = S * side * 30 * walk
        knee = max(0, math.cos(phase) * side) * 38 * walk
        leg = limb((cx + side * 36, hip), sw, 75, sw - knee * (1 if turn >= 0 else -1), 75)
        shaded(im, line=leg, width=34, color=LEG, rim=rim)
        fx, fy = leg[-1]
        shaded(im, ell=(fx - 30 + turn * 16, fy - 14, fx + 34 + turn * 16, fy + 27), color=BOOT, rim=rim)

    def arm(side, a):
        sw = -S * side * 24 * walk
        p = limb((cx + side * 62 + tx, sh), a[0] + sw, 82, a[1] + sw, 76)
        shaded(im, line=p, width=36, color=COAT, rim=rim)
        hx, hy = p[-1]
        shaded(im, ell=(hx - 22, hy - 22, hx + 22, hy + 22), color=SKIN, rim=rim)
        shaded(im, ell=(hx - side * 20 - 9, hy - 12, hx - side * 20 + 9, hy + 10), color=SKIN, rim=rim)

    raised = [abs(arm_l[1]) > 95, abs(arm_r[1]) > 95]
    for side, a, up in ((-1, arm_l, raised[0]), (1, arm_r, raised[1])):
        if not up:
            arm(side, a)
    flare = S * 14 * walk
    shaded(
        im,
        [
            (cx - 70 + tx, 405 + bob),
            (cx + 70 + tx, 405 + bob),
            (cx + 112 - flare, 635 + bob),
            (cx + 40, 652 + bob),
            (cx - 40, 652 + bob),
            (cx - 112 - flare, 635 + bob),
        ],
        COAT,
        rim=rim,
        bevel=22,
    )
    soft(im, (cx - 70 + tx, 405 + bob, cx + 70 + tx, 465 + bob), (60, 25, 20), 150, 12)  # chin shadow on the coat
    if not back:
        for y in (485, 535, 585):
            shaded(im, ell=(cx + tx * 1.6 - 9, y + bob - 9, cx + tx * 1.6 + 9, y + bob + 9), color=(90, 52, 40))
    hx = cx + tx + math.sin(t * 1.3) * 4
    hy = 245 + bob * 1.15
    shaded(im, ell=(hx - 175, hy - 165, hx + 175, hy + 168), color=HAIR, rim=rim, bevel=48)
    if back:
        for k in (-80, 0, 80):
            ImageDraw.Draw(im).arc((hx + k - 70, hy - 100, hx + k + 70, hy + 150), 60, 120, fill=(150, 52, 34), width=5)
    else:
        fx = hx + turn * 42
        shaded(im, ell=(fx - 145, hy - 128, fx + 145, hy + 158), color=SKIN, rim=rim, bevel=55)
        for side in (-1, 1):
            soft(im, (fx + side * 92 - 28, hy + 54, fx + side * 92 + 28, hy + 82), (240, 95, 95), 130, 9)
            ex = fx + side * 62 * (1 - abs(turn) * 0.2) + turn * 16
            ey = hy + 18
            ew = (20 + 13 * shock) * (1 - max(0, -side * turn) * 0.25)
            eh = (29 + 8 * shock) * (1 - blink)
            d = ImageDraw.Draw(im)
            if eh < 5:
                d.arc((ex - 22, ey - 14, ex + 22, ey + 10), 20, 160, fill=INK, width=7)
            else:
                if shock > 0.3:
                    d.ellipse((ex - ew, ey - eh, ex + ew, ey + eh), fill=(255, 255, 255), outline=INK, width=5)
                pw = lerp(ew, 11, shock)
                ph = lerp(eh, min(14, eh), shock)
                look = turn * 6
                d.ellipse((ex - pw + look, ey - ph, ex + pw + look, ey + ph), fill=INK)
                d.ellipse((ex - pw * 0.55 + look, ey - ph * 0.65, ex + look, ey - ph * 0.1), fill=(255, 255, 255))
            by = ey - 50 - 24 * shock
            slant = side * (10 if sad else 8 * shock)
            d.line((ex - 24, by - slant, ex + 24, by + slant), fill=(120, 45, 30), width=8)
        d = ImageDraw.Draw(im)
        mx = fx + turn * 20
        my = hy + 92
        if shock > 0.3:
            d.ellipse(
                (mx - 14 - 6 * shock, my - 10 * shock, mx + 14 + 6 * shock, my + 26 * shock),
                fill=(100, 30, 45),
                outline=INK,
                width=4,
            )
        elif sad:
            d.arc((mx - 20, my + 2, mx + 20, my + 30), 215, 325, fill=INK, width=6)
        else:
            d.arc((mx - 24, my - 22, mx + 24, my + 12), 35, 145, fill=INK, width=6)
        nose = fx + turn * 34
        d.arc((nose - 8, hy + 48, nose + 8, hy + 64), 20, 160, fill=(205, 140, 120), width=4)
        # fringe, same swept shape in every shot
        pts = [
            (hx + 175 * math.cos(a), hy + 165 * math.sin(a)) for a in np.linspace(math.pi * 1.03, math.pi * 1.97, 24)
        ]
        pts += [(fx + 140, hy - 42), (fx + 70, hy - 70), (fx + 25, hy - 48), (fx - 40, hy - 78), (fx - 145, hy - 30)]
        shaded(im, pts, HAIR, rim=rim, bevel=20)
    shaded(im, ell=(cx + tx - 95, 385 + bob, cx + tx + 95, 440 + bob), color=SCARF, rim=rim, bevel=16)
    e = math.sin(t * 4) * 10 + walk * -24
    side = -1 if back else 1
    shaded(
        im,
        [
            (cx + side * 40, 420 + bob),
            (cx + side * 88, 425 + bob),
            (cx + side * 105 + e, 545 + bob),
            (cx + side * 55 + e, 540 + bob),
        ],
        SCARF,
        rim=rim,
        bevel=10,
    )
    for side, a, up in ((-1, arm_l, raised[0]), (1, arm_r, raised[1])):
        if up:
            arm(side, a)
    return im


def place(frame, spr, x, foot_y, scale, shadow=True):
    s = spr.resize((int(spr.width * scale), int(spr.height * scale)), Image.LANCZOS)
    if shadow:
        soft(
            frame,
            (x - 130 * scale, foot_y - 22 * scale, x + 130 * scale, foot_y + 26 * scale),
            (10, 8, 20),
            170,
            12 * scale,
        )
    px, py = int(x - 300 * scale), int(foot_y - 775 * scale)
    frame.alpha_composite(s, (max(px, 0), max(py, 0)), (max(-px, 0), max(-py, 0)))


# ---------- scenery ----------
def gradient(stops):
    ys = np.arange(BH) / BH
    col = np.stack([np.interp(ys, [s[0] for s in stops], [s[1][c] for s in stops]) for c in range(3)], 1)
    a = np.repeat(col[:, None, :], BW, 1)
    return Image.fromarray(a.astype(np.uint8)).convert("RGBA")


def clouds(im, y0, y1, color, seed):
    r = np.random.default_rng(seed)
    for _ in range(26):
        x, y = r.integers(-100, BW), r.integers(y0, y1)
        w = r.integers(120, 380)
        soft(im, (x, y, x + w, y + w * 0.13), color, int(r.integers(40, 110)), 14)


def ridge(im, base, amp, color, seed, blur):
    r = np.random.default_rng(seed)
    hills = Image.new("RGBA", (BW, BH))
    pts = [(0, base)] + [(x, base - r.integers(10, amp)) for x in range(0, BW + 90, 90)] + [(BW, base)]
    ImageDraw.Draw(hills).polygon(pts, fill=(*color, 255))
    im.alpha_composite(hills.filter(ImageFilter.GaussianBlur(blur)))


def water(im, horizon, far, near, glint, gx, seed):
    a = np.linspace(0, 1, BH - horizon)[:, None, None]
    band = np.array(far) * (1 - a) + np.array(near) * a
    im.paste(Image.fromarray(np.repeat(band, BW, 1).astype(np.uint8)), (0, horizon))
    r = np.random.default_rng(seed)
    d = ImageDraw.Draw(im, "RGBA")
    for _ in range(650):
        k = r.random() ** 1.6
        y = horizon + k * (BH - horizon)
        near_g = r.random() < 0.45
        x = gx + r.normal(0, 30 + 150 * k) if near_g else r.random() * BW
        d.line((x, y, x + 8 + 60 * k * r.random(), y), fill=(*glint, int(170 if near_g else 45)), width=1 + int(3 * k))


def sunset_bg():
    im = gradient(
        [
            (0, (38, 40, 92)),
            (0.3, (122, 82, 140)),
            (0.47, (250, 145, 105)),
            (0.55, (255, 206, 130)),
            (1, (255, 206, 130)),
        ]
    )
    clouds(im, 120, 640, (255, 170, 140), 3)
    soft(im, (470, 710, 800, 1040), (255, 190, 110), 170, 70)
    soft(im, (575, 815, 695, 935), (255, 238, 190), 255, 3)
    ridge(im, 900, 190, (128, 86, 128), 5, 5)
    ridge(im, 905, 100, (76, 56, 100), 8, 3)
    water(im, 900, (214, 128, 122), (30, 42, 78), (255, 210, 140), 635, 4)
    return im


def pier_layer():
    im = Image.new("RGBA", (BW, BH))
    d = ImageDraw.Draw(im, "RGBA")
    d.rectangle((0, 1190, BW, BH), fill=(104, 68, 60))
    r = np.random.default_rng(9)
    for i in range(-14, 15):  # planks in perspective
        x0, x1 = BW / 2 + i * 75, BW / 2 + (i + 1) * 75
        c = int(r.integers(-14, 14))
        d.polygon(
            [(x0, 1190), (x1, 1190), (BW / 2 + (i + 1) * 190, BH), (BW / 2 + i * 190, BH)],
            fill=(112 + c, 72 + c, 60 + c),
            outline=(48, 30, 34),
        )
    d.rectangle((0, 1186, BW, 1204), fill=(185, 116, 86))
    for x in (60, 350, 640, 880):
        shaded(im, line=[(x, 1080), (x, 1200)], width=34, color=(98, 66, 60), rim=(255, 170, 100))
    for x in (60, 350, 640):
        d.arc((x, 1050, x + 290, 1150), 20, 160, fill=(150, 112, 82), width=7)
    shaded(im, line=[(165, 1190), (165, 790)], width=16, color=(52, 42, 60))
    soft(im, (100, 720, 230, 850), (255, 195, 100), 170, 26)
    shaded(im, ell=(140, 760, 190, 815), color=(255, 218, 135))
    return im


def night_bg(lit):
    im = gradient([(0, (8, 12, 38)), (0.45, (34, 48, 98)), (0.56, (82, 96, 142)), (1, (82, 96, 142))])
    d = ImageDraw.Draw(im, "RGBA")
    r = np.random.default_rng(2)
    for _ in range(230):
        x, y = r.random() * BW, r.random() * 700
        s = r.random() * 2.4
        d.ellipse((x, y, x + s, y + s), fill=(235, 238, 255, int(r.integers(90, 255))))
    soft(im, (85, 200, 295, 410), (150, 180, 240), 90, 45)
    shaded(im, ell=(140, 255, 240, 355), color=(230, 232, 245), rim=(160, 190, 255))
    clouds(im, 380, 760, (130, 145, 195), 11)
    ridge(im, 900, 110, (44, 56, 100), 21, 4)
    water(im, 900, (66, 82, 130), (8, 14, 36), (255, 225, 150) if lit else (150, 175, 230), 540 if lit else 190, 6)
    for p in (
        [(350, 935), (390, 865), (470, 830), (610, 838), (690, 882), (735, 935)],
        [(300, 948), (355, 900), (430, 925), (460, 955)],
    ):
        shaded(im, p, (48, 46, 70), rim=(120, 150, 230), bevel=18)
    shaded(im, [(498, 850), (520, 500), (580, 500), (604, 850)], (222, 218, 224), rim=(120, 150, 230), bevel=30)
    for y in (570, 700):
        k = (y - 500) / 350
        shaded(
            im,
            [(520 - 22 * k, y), (580 + 24 * k, y), (583 + 24 * k, y + 55), (517 - 22 * k, y + 55)],
            (165, 55, 68),
            rim=(120, 150, 230),
            bevel=20,
        )
    shaded(im, [(505, 490), (595, 490), (595, 510), (505, 510)], (60, 52, 76))
    shaded(im, [(525, 430), (575, 430), (575, 492), (525, 492)], (255, 226, 120) if lit else (48, 52, 80), bevel=5)
    shaded(im, [(512, 434), (550, 388), (588, 434)], (128, 45, 62), rim=(120, 150, 230))
    if lit:
        soft(im, (490, 400, 610, 520), (255, 220, 130), 190, 28)
    return im


def camera(layer, zoom, cx, cy):
    w, h = W / zoom, H / zoom
    x = min(max(cx - w / 2, 0), BW - w)
    y = min(max(cy - h / 2, 0), BH - h)
    return layer.resize((W, H), Image.BICUBIC, box=(x, y, x + w, y + h))


def blink_at(t, times):
    """0 = eyes open, 1 = closed, for a short blink around each of the given times."""
    return max(max(0, 1 - abs(t - b) / 0.1) for b in times)