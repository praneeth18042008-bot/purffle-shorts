"""Forty-second cartoon story: "Three Blinks". Narration, captions and action share one timeline.

Run from the repository root:
    python -m purffle_shorts.cartoon_story --models DIR --out three_blinks.mp4
Needs requirements-cartoon.txt, ffmpeg, the DejaVu fonts and the two Kokoro model files (see docs/cartoon.md).
This story is hand-authored. It is not connected to the topic or script generator.
"""

import argparse
import math
import multiprocessing
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import cartoon as c
from .cartoon import BH, BW, FPS, H, W, blink_at, camera, character, ease, lerp, place, shaded, soft

TOTAL = 40.0
HOOK = 10.0
SR = 24000
FRAMES = int(TOTAL * FPS)
FONTS = Path(os.environ.get("CARTOON_FONT_DIR", "/usr/share/fonts/truetype/dejavu"))

# Each shot is spoken phrase by phrase, so every caption starts and ends exactly with its audio.
STORY = [
    ("blinks", ["Three blinks."]),
    ("signal", ["That was Grandpa's", "secret signal."]),
    ("alone", ["But Grandpa", "died last winter."]),
    ("shadow", ["So who", "is up there?"]),
    ("boat", ["Mira grabbed a boat,", "and rowed into the dark."]),
    ("door", ["The locked door", "was hanging open."]),
    ("stairs", ["Halfway up,", "something started ticking."]),
    ("room", ["No one.", "Just Grandpa's old coat,", "turning on a clock."]),
    ("letter", ["Under it", "lay a letter."]),
    ("read", ["Three blinks means", "I love you.", "Happy tenth birthday,", "little keeper."]),
    ("end", ["Now every night,", "Mira blinks back."]),
]
HOOK_SHOTS = 4


def paint():
    lit = c.night_bg(True)
    a = dict(
        sun=c.sunset_bg().filter(ImageFilter.GaussianBlur(2)),
        pier=c.pier_layer(),
        dark=c.night_bg(False),
        lit=lit,
        bokeh=lit.filter(ImageFilter.GaussianBlur(9)),
    )
    # boat hull
    hull = Image.new("RGBA", (520, 230))
    shaded(hull, [(15, 45), (505, 45), (440, 185), (90, 185)], (128, 76, 52), rim=(130, 170, 255), bevel=30)
    shaded(hull, line=[(20, 48), (500, 48)], width=24, color=(165, 105, 70), rim=(130, 170, 255))
    for y in (95, 135):
        ImageDraw.Draw(hull).line((55, y, 465, y), fill=(70, 40, 35), width=4)
    a["hull"] = hull
    # door wall (painted larger than the frame), with and without the doorway light
    wall = c.gradient([(0, (70, 72, 104)), (1, (38, 38, 62))])
    d = ImageDraw.Draw(wall)
    r = np.random.default_rng(4)
    for row, y in enumerate(range(0, 1180, 74)):
        for x in range(-(row % 2) * 80, BW, 160):
            k = int(r.integers(-9, 10))
            shaded(
                wall,
                [(x + 4, y + 4), (x + 154, y + 4), (x + 154, y + 68), (x + 4, y + 68)],
                (92 + k, 90 + k, 116 + k),
                rim=(120, 150, 230),
                bevel=8,
            )
    d.ellipse((205, 330, 695, 800), fill=(30, 24, 40))
    d.rectangle((205, 565, 695, 1180), fill=(30, 24, 40))
    d.rectangle((0, 1180, BW, BH), fill=(48, 44, 62))
    for y in (1180, 1255, 1350, 1470):
        d.line((0, y, BW, y), fill=(24, 22, 36), width=8)
    d.ellipse((230, 355, 670, 780), fill=(255, 205, 120))
    d.rectangle((230, 565, 670, 1180), fill=(255, 205, 120))
    soft(wall, (300, 520, 600, 1150), (255, 240, 190), 230, 70)
    a["wall"] = wall
    door = Image.new("RGBA", (440, 825))
    q = ImageDraw.Draw(door)
    q.ellipse((0, 0, 440, 420), fill=(104, 66, 52))
    q.rectangle((0, 210, 440, 825), fill=(104, 66, 52))
    for x in range(0, 441, 88):
        q.line((x, 20, x, 825), fill=(62, 38, 36), width=6)
    for y in (260, 650):
        q.rectangle((0, y, 440, y + 34), fill=(58, 50, 64))
    q.ellipse((350, 455, 390, 495), fill=(215, 170, 90))
    mask = Image.new("L", door.size)
    m = ImageDraw.Draw(mask)
    m.ellipse((0, 0, 440, 420), fill=255)
    m.rectangle((0, 210, 440, 825), fill=255)
    door.putalpha(mask)
    a["door"] = door
    # stairwell: tall stone tower with a spiral of steps
    st = c.gradient([(0, (255, 214, 135)), (0.22, (150, 104, 96)), (1, (24, 22, 44))])
    d = ImageDraw.Draw(st, "RGBA")
    for y in range(0, BH, 70):
        d.arc((-200, y - 90, BW + 200, y + 90), 0, 180, fill=(20, 14, 30, 90), width=4)
        for x in range((y // 70 % 2) * 75, BW, 150):
            d.line((x, y + 75, x, y + 140), fill=(20, 14, 30, 70), width=4)
    for i in range(16):
        x = 40 + i * 52
        y = 1500 - i * 82
        shaded(st, [(x, y), (x + 190, y), (x + 190, y + 34), (x, y + 34)], (150, 112, 92), rim=(255, 200, 120), bevel=9)
        shaded(st, line=[(x + 170, y), (x + 170, y - 90)], width=9, color=(60, 46, 60))
    a["stairs"] = st
    # lamp room: windows onto the night, great lamp, table
    room = a["lit"].filter(ImageFilter.GaussianBlur(5)).copy()
    d = ImageDraw.Draw(room)
    for x in (0, 215, 450, 685, 880):
        shaded(room, line=[(x, 0), (x, 1190)], width=24, color=(58, 48, 66))
    shaded(room, line=[(0, 330), (BW, 330)], width=28, color=(58, 48, 66))
    d.rectangle((0, 1150, BW, BH), fill=(72, 52, 54))
    for x in range(0, BW, 110):
        d.line((x, 1150, x - 60, BH), fill=(44, 30, 38), width=5)
    soft(room, (260, 430, 640, 900), (255, 215, 130), 210, 80)
    shaded(room, [(370, 930), (530, 930), (575, 1150), (325, 1150)], (92, 74, 86))
    shaded(room, ell=(330, 500, 570, 940), color=(255, 224, 140), rim=(255, 255, 220), bevel=60)
    for y in range(560, 900, 48):
        d.arc((334, y - 30, 566, y + 34), 10, 170, fill=(190, 130, 70), width=6)
    shaded(room, [(320, 488), (580, 488), (555, 532), (345, 532)], (150, 100, 60))
    shaded(room, [(610, 1000), (880, 1000), (880, 1042), (610, 1042)], (138, 86, 58))
    for x in (630, 850):
        shaded(room, line=[(x, 1040), (x, 1220)], width=24, color=(100, 62, 48))
    shaded(room, [(640, 976), (735, 968), (742, 1000), (646, 1003)], (244, 232, 205), bevel=5)
    a["room"] = room
    # letter
    paper = c.gradient([(0, (70, 44, 36)), (1, (42, 26, 28))])
    shaded(paper, [(150, 330), (755, 305), (780, 1250), (125, 1265)], (232, 214, 176), rim=(255, 210, 140), bevel=26)
    d = ImageDraw.Draw(paper)
    f = ImageFont.truetype(FONTS / "DejaVuSerif.ttf", 44)
    for i, line in enumerate(
        [
            "My dear Mira,",
            "",
            "Three blinks means",
            "I love you.",
            "If you see them,",
            "my clock still works.",
            "",
            "Happy tenth birthday,",
            "little keeper.",
            "",
            "Love, Grandpa",
        ]
    ):
        d.text((215, 365 + i * 58), line, font=f, fill=(82, 48, 42))
    a["paper"] = paper
    return a


def clock(f, x, y, r, t):
    shaded(f, ell=(x - r, y - r, x + r, y + r), color=(178, 126, 62))
    d = ImageDraw.Draw(f)
    d.ellipse((x - r * 0.78, y - r * 0.78, x + r * 0.78, y + r * 0.78), fill=(246, 236, 210))
    tick = math.floor(t * 2)
    for ang, size, w in ((-1.6, 0.45, 6), (tick * math.pi / 15, 0.66, 3)):
        d.line((x, y, x + r * size * math.sin(ang), y - r * size * math.cos(ang)), fill=c.INK, width=w)


def boat(a, u, d, t):
    k = ease(u / d)
    f = camera(a["lit"], 1.05 + 0.3 * k, lerp(330, 520, k), lerp(880, 720, k))
    bob = math.sin(t * 3.1) * 12
    x = lerp(160, 430, k)
    y = lerp(1090, 960, k)
    s = lerp(0.95, 0.68, k)
    row = math.sin(t * 3.6)
    spr = character(
        t,
        turn=0.35,
        blink=blink_at(u, [1.4]),
        rim=(255, 215, 140),
        arm_l=(-42 + row * 18, 35 + row * 30),
        arm_r=(42 + row * 18, -35 + row * 30),
    )
    place(f, spr, x + row * 9 * s, y + 95 * s + bob + abs(row) * 7, s, shadow=False)
    h = a["hull"].resize((int(520 * s), int(230 * s)), Image.LANCZOS)
    f.alpha_composite(h, (int(x - 260 * s), int(y - 90 * s + bob)))
    o = ImageDraw.Draw(f)
    for side in (-1, 1):
        hx, hy = x + side * 75 * s, y - 105 * s + bob + row * 12
        ex, ey = x + side * (300 + row * side * 35) * s, y + 100 * s + bob - row * 30
        o.line((hx, hy, ex, ey), fill=(150, 98, 62), width=int(14 * s))
        o.ellipse((ex - 22 * s, ey - 12 * s, ex + 22 * s, ey + 30 * s), fill=(150, 98, 62))
    for i in range(3):
        rr = (t * 0.7 + i / 3) % 1
        o.arc(
            (x - (230 + 170 * rr) * s, y + (80 - 20 * rr) * s, x + (230 + 170 * rr) * s, y + (150 + 60 * rr) * s),
            10,
            170,
            fill=(150, 185, 235),
            width=3,
        )
    return f


def door(a, u, d, t):
    k = ease(u / d)
    wall = a["wall"].copy()
    openness = ease((u - 0.25) / 1.3)
    w = max(16, int(440 * (1 - 0.82 * openness)))
    wall.alpha_composite(a["door"].resize((w, 825), Image.LANCZOS), (230, 355))
    f = camera(wall, 1.0 + 0.32 * k, 450, lerp(850, 780, k))
    e = ease(u / d * 1.15)
    spr = character(t, walk=1 - ease((u - d * 0.75) / 0.4), phase=e * math.pi * 4, back=True, rim=(255, 210, 140))
    place(f, spr, lerp(120, 330, e), lerp(1300, 1150, e), lerp(0.98, 0.8, e))
    soft(f, (250, 500, 560, 1100), (255, 200, 120), int(45 * openness), 90)
    return f


def stairs(a, u, d, t):
    k = u / d
    cy = lerp(1200, 520, ease(k))
    f = camera(a["stairs"], 1.22, lerp(330, 560, k), cy)
    z = 1.22
    x0 = min(max(lerp(330, 560, k) - W / z / 2, 0), BW - W / z)
    y0 = min(max(cy - H / z / 2, 0), BH - H / z)
    q = k * 7
    i = 2.5 + math.floor(q) + ease((q % 1) * 1.5)  # settle on every step
    sx = 40 + i * 52 + 100
    sy = 1500 - i * 82 - math.sin(math.pi * min((q % 1) * 1.5, 1)) * 22
    spr = character(
        t, walk=0.9, phase=i * math.pi, turn=0.75, blink=blink_at(u, [1.1, 2.6]), rim=(255, 200, 120), arm_r=(48, 70)
    )
    place(f, spr, (sx - x0) * z, (sy - y0) * z + 10, 0.72)
    soft(f, (0, -200, W, 330), (255, 215, 140), int(90 + 90 * k), 110)
    return f


def room(a, u, d, t):
    r = a["room"].copy()
    clock(r, 790, 930, 68, t)
    coat(r, 250, 640, t)
    soft(r, (300, 470, 600, 920), (255, 230, 160), int(60 + 40 * math.sin(t * 2.4)), 50)
    to_coat = ease((u - d * 0.2) / (d * 0.22))
    to_clock = ease((u - d * 0.66) / (d * 0.3))
    f = camera(r, 1.04 + 0.26 * ease((u - d * 0.3) / (d * 0.7)), lerp(lerp(430, 330, to_coat), 640, to_clock), 870)
    if u < d * 0.62:
        e = ease(u / (d * 0.4))
        walk = 1 - ease((u - d * 0.33) / 0.4)
        turn = math.sin(max(0, u - d * 0.36) * 3.2) * 0.9 if u > d * 0.36 else 0.6  # looks left and right
        spr = character(
            t, walk=walk, phase=e * math.pi * 4, turn=turn, blink=blink_at(u, [d * 0.5]), rim=(255, 220, 150)
        )
        fade = 1 - ease((u - d * 0.5) / (d * 0.12))
        layer = Image.new("RGBA", (W, H))
        place(layer, spr, lerp(-90, 235, e) - ease((u - d * 0.45) / (d * 0.17)) * 200, 1120, 0.74)
        layer.putalpha(layer.getchannel("A").point(lambda v: int(v * fade)))
        f.alpha_composite(layer)
    return f


def letter(a, u, d, t):
    k = ease(u / d)
    f = camera(a["paper"], 1.0 + 0.2 * k, 450, lerp(850, 790, k))
    soft(f, (-100, -200, 500, 500), (255, 205, 130), int(70 + 20 * math.sin(t * 9) * math.sin(t * 4)), 120)
    rise = ease(u / 0.8)
    for side, x in ((-1, 100), (1, 620)):
        y = lerp(1400, 1085, rise) + math.sin(t * 2 + side) * 5
        shaded(f, line=[(x + side * 150, y + 290), (x + side * 25, y + 45)], width=100, color=c.COAT)
        shaded(f, ell=(x - 55, y - 50, x + 55, y + 55), color=c.SKIN)
        shaded(f, line=[(x - side * 15, y - 15), (x - side * 75, y - 45)], width=40, color=c.SKIN)
    return f


def read(a, u, d, t):
    k = ease(u / d)
    f = camera(a["room"].filter(ImageFilter.GaussianBlur(9)), 1.15 + 0.12 * k, lerp(500, 420, k), 760)
    hold = ease((u - d * 0.72) / 0.6)  # reads, then hugs the letter
    turn = math.sin(u * 1.3) * 0.16 * (1 - hold)
    spr = character(
        t,
        turn=turn,
        blink=max(blink_at(u, [0.9, 2.7]), ease((u - d * 0.78) / 0.3)),
        rim=(255, 210, 140),
        arm_l=(lerp(-35, -25, hold), lerp(80, 105, hold)),
        arm_r=(lerp(35, 25, hold), lerp(-80, -105, hold)),
    )
    s = 1.32 + 0.22 * k
    bottom = 1420 + 40 * k
    place(f, spr, 360, bottom, s, shadow=False)
    px, py = 360, bottom - (775 - lerp(520, 480, hold)) * s
    shaded(
        f, [(px - 90, py - 55), (px + 90, py - 62), (px + 95, py + 70), (px - 86, py + 76)], (244, 232, 205), bevel=8
    )
    o = ImageDraw.Draw(f)
    for i in range(4):
        o.line((px - 60, py - 28 + i * 25, px + 55 - i * 9, py - 30 + i * 25), fill=(130, 95, 80), width=4)
    for side in (-1, 1):
        shaded(f, ell=(px + side * 88 - 24, py - 5, px + side * 88 + 24, py + 43), color=c.SKIN)
    tear = ease((u - d * 0.6) / 1.4)
    if tear > 0:
        ex = 360 + (-62 + turn * 16 + turn * 42) * s
        ey = bottom - (775 - 295 - 65 * tear) * s
        soft(f, (ex - 9, ey - 12, ex + 9, ey + 14), (170, 215, 255), 235, 1.5)
    return f


def end(a, u, d, t):
    k = ease(u / d)
    f = camera(a["room"], lerp(1.3, 1.04, k), lerp(430, 450, k), lerp(720, 850, k))
    lever = ease((u - 0.5) / 0.6)
    wave = ease((u - d * 0.6) / 0.5)
    turn = lerp(0.6, 0, ease((u - 1.2) / 0.6))
    spr = character(
        t,
        turn=turn,
        blink=blink_at(u, [1.9, 3.1]),
        rim=(255, 225, 150),
        arm_r=(lerp(115, lerp(55, 100, wave), lever), lerp(135, lerp(20, 165 + math.sin(t * 10) * 18, wave), lever)),
    )
    place(f, spr, 250, 1150, 0.86)
    soft(f, (150, 150, 580, 800), (255, 225, 140), int(170 * lever * (1 - 0.5 * k)), 110)
    return f


def coat(im, x, y, t):
    """Grandpa's coat and cap on a slowly turning clockwork arm."""
    sway = math.sin(t * 1.7) * 28
    shaded(im, line=[(x, 1190), (x, y - 60)], width=20, color=(70, 52, 50))
    shaded(im, line=[(x, y - 40), (x + sway, y)], width=16, color=(150, 105, 62))
    x += sway
    shaded(im, [(x - 70, y), (x + 70, y), (x + 100, y + 290), (x - 100, y + 290)], (48, 66, 104), bevel=26)
    for side in (-1, 1):
        shaded(im, line=[(x + side * 62, y + 20), (x + side * 112, y + 190)], width=36, color=(48, 66, 104))
    shaded(im, ell=(x - 58, y - 72, x + 58, y - 8), color=(38, 48, 80))
    shaded(im, line=[(x - 72, y - 16), (x + 72, y - 16)], width=18, color=(30, 36, 62))


def flash_level(t, times):
    return max((max(0.0, 1 - (t - q) / 0.32) if t >= q else 0.0) for q in times)


FLASHES = (0.0, 0.42, 0.84)


def blinks(a, u, d, t):
    """Frame one: the dead lighthouse slams on, three times."""
    on = flash_level(u, FLASHES) if u < 1.2 else 1.0
    bg = Image.blend(a["dark"], a["lit"], min(1, on * 1.6))
    zoom = 1.75 + 0.16 * on + 0.25 * ease(u / d)
    shake = math.sin(u * 70) * 14 * flash_level(u, FLASHES)
    f = camera(bg, zoom, 550 + shake, 560)
    if on > 0:
        soft(f, (110, 130, 610, 630), (255, 232, 160), int(150 * on), 90)
    spr = character(t, back=True, rim=(255, 215, 140) if on > 0.3 else (130, 165, 255))
    place(f, spr, 215, 1520 + 10 * on, 1.05, shadow=False)
    return f


def rainfall(f, t, alpha):
    rain = ImageDraw.Draw(f, "RGBA")
    for x, y in np.random.default_rng(7).random((110, 2)):
        yy = (y * H + t * 1500) % H
        rain.line((x * W, yy, x * W - 8, yy + 34), fill=(190, 205, 245, alpha), width=2)


def signal(a, u, d, t):
    """Extreme close-up, then a second jolt: she realises what the blinks mean."""
    beat = ease((u - d * 0.5) / 0.18)
    f = camera(a["bokeh"], 1.5 + 0.25 * beat, 540, 640)
    punch = max(1 - ease(u / 0.22), beat * (1 - ease((u - d * 0.5 - 0.18) / 0.3)))
    spr = character(
        t,
        shock=1 - 0.4 * ease((u - d * 0.25) / 0.25) * (1 - beat),
        blink=blink_at(u, [d * 0.42]),
        turn=lerp(0.3, 0, beat),
        rim=(255, 215, 130),
        arm_l=(lerp(-22, -48, beat), lerp(-8, 146, beat)),
        arm_r=(lerp(22, 48, beat), lerp(8, -146, beat)),
    )
    zoom = 1.62 + 0.42 * beat + 0.2 * punch + 0.12 * ease(u / d)
    place(f, spr, 360 + math.sin(u * 55) * 12 * punch, lerp(1580, 1760, beat), zoom, shadow=False)
    sweep = -500 + 1400 * ((u * 0.75) % 1)
    soft(f, (sweep, -100, sweep + 260, 1400), (255, 232, 170), 75, 80)
    return f


def alone(a, u, d, t):
    """Start tight on Grandpa's cap in her hands, then tilt up to her face."""
    f = camera(a["bokeh"], 1.3, 400, 760)
    spr = character(
        t,
        turn=0.1 * math.sin(u),
        blink=ease((u - d * 0.72) / 0.3),
        rim=(160, 185, 255),
        sad=True,
        arm_l=(-30, 92),
        arm_r=(30, -92),
    )
    place(f, spr, 360, 1250, 1.42, shadow=False)
    cx, cy = 360, 1250 - (775 - 525) * 1.42
    shaded(f, ell=(cx - 105, cy - 85, cx + 105, cy + 25), color=(48, 66, 110), rim=(170, 195, 255), bevel=30)
    shaded(f, line=[(cx - 118, cy + 12), (cx + 118, cy + 12)], width=34, color=(28, 34, 62))
    shaded(f, ell=(cx - 17, cy - 40, cx + 17, cy - 6), color=(225, 180, 80))
    for side in (-1, 1):
        shaded(f, ell=(cx + side * 118 - 34, cy - 14, cx + side * 118 + 34, cy + 54), color=c.SKIN)
    f.alpha_composite(Image.new("RGBA", (W, H), (20, 30, 70, 60)))
    rainfall(f, t, 85)
    tilt = ease((u - d * 0.3) / (d * 0.45))
    zoom = lerp(1.75, 1.08, tilt)
    w, h = W / zoom, H / zoom
    x = min(max(cx - w / 2, 0), W - w)
    y = min(max(lerp(cy, 700, tilt) - h / 2, 0), H - h)
    return f.resize((W, H), Image.BICUBIC, box=(x, y, x + w, y + h))


def shadow(a, u, d, t):
    """Push into the lamp window: somebody moves inside."""
    k = ease(u / d)
    big = a["window"].copy()
    glass = Image.new("RGBA", (360, 500))
    x = lerp(-90, 205, ease((u - 0.15) / (d * 0.6)))
    g = ImageDraw.Draw(glass)
    dark = (45, 25, 35, 245)
    g.polygon([(x - 70, 250), (x + 70, 250), (x + 115, 500), (x - 115, 500)], fill=dark)
    g.ellipse((x - 55, 150, x + 55, 265), fill=dark)
    g.ellipse((x - 72, 135, x + 72, 185), fill=dark)
    g.line((180, 0, 180, 500), fill=(70, 45, 55, 255), width=16)
    g.line((0, 250, 360, 250), fill=(70, 45, 55, 255), width=16)
    big.alpha_composite(glass.filter(ImageFilter.GaussianBlur(3)), (270, 520))
    return camera(big, 1.05 + 0.5 * k, 450, 770)


def window_art():
    im = c.gradient([(0, (10, 14, 40)), (1, (40, 54, 100))])
    shaded(im, [(190, 300), (710, 300), (790, 1600), (110, 1600)], (214, 210, 218), rim=(120, 150, 230), bevel=90)
    shaded(im, [(160, 1180), (740, 1180), (760, 1330), (140, 1330)], (165, 55, 68), rim=(120, 150, 230), bevel=30)
    shaded(im, [(245, 1030), (655, 1030), (655, 1075), (245, 1075)], (70, 58, 82))
    shaded(im, ell=(245, 400, 655, 760), color=(72, 56, 82))
    shaded(im, [(245, 580), (655, 580), (655, 1040), (245, 1040)], (72, 56, 82), bevel=16)
    soft(im, (210, 470, 690, 1080), (255, 210, 110), 160, 60)
    d = ImageDraw.Draw(im)
    d.ellipse((270, 430, 630, 720), fill=(255, 220, 125))
    d.rectangle((270, 575, 630, 1020), fill=(255, 220, 125))
    return im


SHOTS = dict(
    blinks=blinks,
    signal=signal,
    alone=alone,
    shadow=shadow,
    boat=boat,
    door=door,
    stairs=stairs,
    room=room,
    letter=letter,
    read=read,
    end=end,
)


def make_audio(models, wav_path):
    """Synthesise the narration and effects. Returns (shots, captions) measured from the real audio."""
    import soundfile as sf
    from kokoro_onnx import Kokoro

    voice = Kokoro(str(models / "kokoro-v1.0.onnx"), str(models / "voices-v1.0.bin"))

    def say(text):
        x, _ = voice.create(text, voice="af_heart", speed=1.0, lang="en-us")
        loud = np.flatnonzero(np.abs(x) > 0.01)
        return x[loud[0] : loud[-1] + 1]

    spoken = [[say(p) for p in phrases] for _, phrases in STORY]
    pause = 0.08
    lengths = [sum(len(x) for x in xs) / SR + pause * (len(xs) - 1) for xs in spoken]
    n = int(TOTAL * SR)
    mix = np.zeros(n)
    tt = np.arange(n) / SR
    rng = np.random.default_rng(1)

    def add(x, at):
        i = int(at * SR)
        x = x[: max(0, n - i)]
        mix[i : i + len(x)] += x

    def tone(freq, dur, decay, amp):
        y = np.arange(int(dur * SR)) / SR
        return amp * np.exp(-decay * y) * np.sin(2 * np.pi * freq * y)

    shots, captions, cursor = [], [], 0.0
    for part, total in ((range(HOOK_SHOTS), HOOK), (range(HOOK_SHOTS, len(STORY)), TOTAL - HOOK)):
        gap = (total - sum(lengths[i] for i in part)) / len(part)
        if gap < 0.2:
            raise SystemExit(f"narration does not fit: {sum(lengths[i] for i in part):.1f}s in {total}s")
        for i in part:
            name, phrases = STORY[i]
            dur = lengths[i] + gap
            shots.append((name, cursor, dur))
            at = cursor + (0.12 if i < HOOK_SHOTS else gap * 0.45)
            for text, x in zip(phrases, spoken[i], strict=True):
                add(x, at)
                captions.append((at, at + len(x) / SR, text))
                at += len(x) / SR + pause
            cursor += dur

    start = {name: (s, d) for name, s, d in shots}
    sea = np.convolve(rng.standard_normal(n), np.ones(48) / 48, "same") * (0.04 + 0.028 * np.sin(2 * np.pi * tt / 3.4))
    mix += sea * (1 - 0.75 * (tt > start["stairs"][0]))
    for q in FLASHES:
        add(tone(55, 0.6, 6, 0.4) + tone(880, 0.6, 7, 0.07), q)
    y = np.arange(int(HOOK * SR)) / SR
    add((np.sin(2 * np.pi * 55 * y) + np.sin(2 * np.pi * 58.3 * y)) * 0.035 * (y / HOOK), 0)  # rising drone
    for q in np.arange(start["alone"][0], HOOK - 0.3, 0.75):
        add(tone(62, 0.2, 22, 0.22), q)  # heartbeat
    add(tone(1244, 1.2, 3, 0.07) + tone(1318, 1.2, 3, 0.07), start["shadow"][0] + 0.3)
    chords = [(220, 261.6, 329.6), (174.6, 220, 261.6), (196, 246.9, 293.7), (220, 277.2, 329.6)]
    for i in range(10):
        y = np.arange(int(4.2 * SR)) / SR
        pad = sum(np.sin(np.pi * f * y) for f in chords[i % 4])
        add(pad * np.sin(np.pi * y / 4.2) ** 2 * 0.011, HOOK + i * 3)
    s, d = start["boat"]
    for q in np.arange(s + 0.3, s + d, 1.75):
        splash = np.convolve(rng.standard_normal(SR // 2), np.ones(12) / 12, "same")
        add(splash * np.sin(np.linspace(0, np.pi, SR // 2)) ** 2 * 0.16, q)
    s, d = start["stairs"]
    for i in range(7):
        add(tone(130, 0.14, 35, 0.17), s + (i + 0.6) * d / 7)
    for name in ("stairs", "room", "letter"):
        s, d = start[name]
        for i, q in enumerate(np.arange(s + (d * 0.4 if name == "stairs" else 0), s + d, 0.5)):
            add(tone(2100 if i % 2 else 1600, 0.05, 110, 0.08), q)
    add(tone(659, 2, 2, 0.09) + tone(988, 2, 2, 0.05), start["end"][0] + 0.9)
    mix *= np.clip((TOTAL - tt) / 0.8, 0, 1)
    sf.write(wav_path, mix / max(1, np.abs(mix).max() / 0.95), SR)
    return shots, captions


def draw_caption(img, text):
    """Bold white caption, wrapped to at most 600 px so it can never clip."""
    draw = ImageDraw.Draw(img)
    size = 46
    font = ImageFont.truetype(FONTS / "DejaVuSans-Bold.ttf", size)
    lines = [""]
    for word in text.split():
        trial = f"{lines[-1]} {word}".strip()
        if lines[-1] and draw.textlength(trial, font=font) > 600:
            lines.append(word)
        else:
            lines[-1] = trial
    for i, line in enumerate(lines):
        y = 950 + (i - (len(lines) - 1) / 2) * size * 1.25
        draw.text((W / 2, y), line, font=font, anchor="mm", fill="white", stroke_width=5, stroke_fill=(18, 12, 26))


@lru_cache(maxsize=1)
def assets():
    a = paint()
    a["window"] = window_art()
    return a


@lru_cache(maxsize=1)
def vignette():
    yy, xx = np.mgrid[0:H, 0:W]
    fall = ((xx / W - 0.5) ** 2 * 1.6 + (yy / H - 0.5) ** 2 * 1.3) * 1.8 - 0.12
    return (1 - 0.34 * np.clip(fall, 0, 1))[..., None]


def render_frame(n, shots, captions):
    a, t, fade = assets(), n / FPS, 0.4

    def render(i):
        name, s, d = shots[i]
        return SHOTS[name](a, min(max(t - s, 0), d), d, t)

    img = None
    for i in range(HOOK_SHOTS + 1, len(shots)):  # the hook uses hard cuts; the rest cross-fades
        cut = shots[i][1]
        if abs(t - cut) < fade / 2:
            img = Image.blend(render(i - 1), render(i), ease((t - cut) / fade + 0.5))
            img = img.filter(ImageFilter.GaussianBlur((1 - abs(t - cut) / (fade / 2)) * 4))
    if img is None:
        img = render(max(i for i, q in enumerate(shots) if t >= q[1]))
    out = np.asarray(img.convert("RGB"), np.float32) * vignette() * min(1, (TOTAL - t) / 0.5)
    img = Image.fromarray(out.astype(np.uint8))
    for s, e, text in captions:
        if s <= t < e + 0.06:
            draw_caption(img, text)
            break
    return img


def render_part(job):
    path, first, last, shots, captions = job
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for n in range(first, last):
        proc.stdin.write(render_frame(n, shots, captions).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg failed while encoding frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, required=True, help="folder with the two Kokoro model files")
    parser.add_argument("--out", type=Path, default=Path("output_videos/cartoon/three_blinks.mp4"))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shots, captions = make_audio(args.models, work / "audio.wav")
        step = 96  # four seconds per part
        jobs = [(work / f"part_{i:04d}.mp4", i, min(i + step, FRAMES), shots, captions) for i in range(0, FRAMES, step)]
        with multiprocessing.Pool(args.workers) as pool:
            pool.map(render_part, jobs, chunksize=1)
        (work / "list.txt").write_text("".join(f"file '{j[0].name}'\n" for j in jobs))
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(work / "list.txt"),
                "-i",
                str(work / "audio.wav"),
                "-c:v",
                "copy",
                "-af",
                "loudnorm=I=-15:TP=-1.5",
                "-ar",
                "48000",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-t",
                str(TOTAL),
                "-movflags",
                "+faststart",
                str(args.out),
            ],
            check=True,
        )
    for name, s, d in shots:
        print(f"{name:8s} {s:5.2f}s  +{d:.2f}s")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()