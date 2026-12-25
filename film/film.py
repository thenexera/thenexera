"""The film at the top of my profile: one string, followed from source code down to bits.

    pip install pillow numpy
    python film.py                 draw every frame and save the film
    python film.py --at 5.0 a.png  draw one moment

The bits on the wall are real. They are what Python makes when it compiles print("Nexera"),
and the row that lights up is where my name sits inside them.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS, SECONDS, K = 1280, 640, 20, 13.0, 2          # K: draw at twice the size, then shrink
FRAMES = int(FPS * SECONDS)
MONO = "C:/Windows/Fonts/CascadiaMono.ttf"

INK, TEXT, DIM = (29, 23, 66), (245, 242, 255), (92, 82, 156)
GOLD, CORAL, AQUA, LILAC, PUNCT = (255, 203, 92), (255, 112, 134), (98, 226, 214), (184, 160, 255), (150, 142, 212)

NAME = "Nexera"
# Python 3.11's marshal.dumps(compile('print("Nexera")', 'nexera.py', 'exec')), bytes 4 to 123
CODE = bytes.fromhex(
    "0000000000000000000300000000000000f31c0000009700020065006400a6010000ab01000000000000000001006401"
    "53002902da064e65786572614e2901da057072696e74a900f300000000fa096e65786572612e7079fa083c6d6f64756c"
    "653e7206000000010000007316000000f003010101d80005")
ROWS, ROW_H, COL, LEFT = 20, 32, 25, 40                   # six bytes to a row, one letter wide each
HOME = CODE.find(NAME.encode()) // 6                      # the row that holds my name

LANGUAGES = [  # name, colour, code before the string, code after it
    ("Python", GOLD, [("print", AQUA), ("(", PUNCT)], [(")", PUNCT)]),
    ("C", LILAC, [("puts", AQUA), ("(", PUNCT)], [(");", PUNCT)]),
    ("C++", LILAC, [("std", LILAC), ("::", PUNCT), ("cout", TEXT), (" << ", CORAL)], [(";", PUNCT)]),
    ("JavaScript", GOLD, [("console", LILAC), (".", PUNCT), ("log", AQUA), ("(", PUNCT)], [(");", PUNCT)]),
    ("Java", CORAL, [("System", LILAC), (".out.", PUNCT), ("println", AQUA), ("(", PUNCT)], [(");", PUNCT)]),
    ("C#", AQUA, [("Console", LILAC), (".", PUNCT), ("WriteLine", AQUA), ("(", PUNCT)], [(");", PUNCT)]),
    ("Python", GOLD, [("print", AQUA), ("(", PUNCT)], [(")", PUNCT)]),
]
T_CODE, STEP = 3.0, .68                                   # when the code appears, and time per language
T_SPLIT = T_CODE + .35 + STEP * len(LANGUAGES)            # when the string breaks into bytes
T_WALL = T_SPLIT + 2.0                                    # when the whole program appears


def ease(a, b, x):
    x = min(max((x - a) / (b - a), 0.0), 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def mix(a, b, t):
    return tuple(int(round(p + (q - p) * t)) for p, q in zip(a, b))


@lru_cache(None)
def font(size, weight=400):
    f = ImageFont.truetype(MONO, int(size * K))
    f.set_variation_by_axes([weight])
    return f


@lru_cache(None)
def big_name():
    """The name as a mask. Each letter is exactly as wide as the eight bits of its byte."""
    size = 100
    while font(size, 700).getlength("N") < COL * 8 * K:
        size += 1
    im = Image.new("L", (W * K, H * K), 0)
    ImageDraw.Draw(im).text((LEFT * K, 402 * K), NAME, 255, font(size, 700), anchor="ls")
    return im


@lru_cache(None)
def order():
    """When each cell of the wall turns on: outwards from the row with the name, a little uneven."""
    r, c = np.mgrid[0:ROWS, 0:50]
    d = np.abs(r - HOME) / ROWS + .10 * np.random.default_rng(5).random((ROWS, 50))
    return d / d.max()


def kind(byte):
    """Colour a byte by what it is: empty, readable text, or instructions and markers."""
    return DIM if byte == 0 else AQUA if 32 <= byte < 127 else CORAL


def behind(r, t):
    """How strongly row r glows behind the code. Rows step aside where something is written."""
    a = ease(2.1, 3.0, t) * .46
    talk = 1 - ease(T_SPLIT - .1, T_SPLIT + .4, t)
    gone = talk if 7 <= r <= 13 else 0
    gone = max(gone, (1 - talk) * (1 - ease(T_WALL, T_WALL + .5, t)) if 2 <= r <= 10 else 0)
    return a * (1 - gone)


def wall(im, t):
    """The compiled program as bits, with my name cut out of it."""
    closing = t < T_CODE + 1
    show = 1 - ease(2.1, 3.0, t) if closing else ease(T_WALL, T_WALL + 1.2, t)
    title = max(1 - ease(1.9, 2.7, t), ease(T_WALL + .7, T_WALL + 1.7, t))
    back, front = Image.new("RGB", im.size, INK), Image.new("RGB", im.size, GOLD)
    b, f, small = ImageDraw.Draw(back), ImageDraw.Draw(front), font(24, 600)
    read = (t / SECONDS * 3 % 1) * (ROWS * 6 + 6)          # the byte being read; three passes per loop
    for r in range(ROWS):
        rest = behind(r, t)
        for c in range(48):
            i = r * 6 + c // 8
            on = show if closing else min(max(show * 1.25 - order()[r, c], 0) * 4, 1)
            on = max(on, rest)
            if r == HOME and t >= T_WALL:
                on = 1
            if on <= 0:
                continue
            bit = CODE[i] >> (7 - c % 8) & 1
            x, y = (LEFT + (c + .5) * COL) * K, (r + .5) * ROW_H * K
            glow = max(0, 1 - abs(i - read) / 2.5)
            tone = mix(INK, kind(CODE[i]), .80 if bit else .42)
            tone = mix(tone, TEXT, glow * (.8 if bit else .45))
            if r == HOME and t >= T_WALL:
                tone = mix(tone, mix(INK, GOLD, 1 if bit else .72), 1 - title)
            b.text((x, y), str(bit), mix(INK, tone, on), small, anchor="mm")
            if title > 0:
                f.text((x, y), str(bit), mix(GOLD, INK, .92 if bit else .46), small, anchor="mm")
    if title > 0:
        d = ImageDraw.Draw(back)
        words, face = "Automation, AI/ML, reverse engineering", font(35, 500)
        half, y0, y1 = 18 * COL * K, 14 * ROW_H * K, 16 * ROW_H * K
        strip = back.crop((int(W * K / 2 - half), y0, int(W * K / 2 + half), y1))
        back.paste(Image.blend(strip, Image.new("RGB", strip.size, INK), title), (int(W * K / 2 - half), y0))
        d.text((W * K / 2, (y0 + y1) / 2), words, mix(INK, TEXT, title), face, anchor="mm")
        back = Image.composite(front, back, big_name().point(lambda v: int(v * title)))
    return back


def code(im, t):
    """The same line in six languages. The string never moves; the language around it changes."""
    a = ease(T_CODE - .1, T_CODE + .35, t) * (1 - ease(T_SPLIT - .05, T_SPLIT + .35, t))
    if a <= 0:
        return
    d = ImageDraw.Draw(im)
    face, cw = font(52, 500), font(52, 500).getlength("0")
    n = min(max(int((t - T_CODE - .1) / STEP), 0), len(LANGUAGES) - 1)
    u = (t - T_CODE - .1) - n * STEP                       # time since this language arrived
    name, colour, before, after = LANGUAGES[n]
    total = sum(len(s) for s, _ in before)
    x0, y = 652 * K, 300 * K
    typed = 1 if n == 0 else min(u / .24, 1)
    k = total
    for s, tone in reversed(before):                       # written outwards from the string
        for ch in reversed(s):
            k -= 1
            if (total - k) <= typed * total + .001:
                d.text((x0 - (total - k) * cw, y), ch, mix(INK, tone, a), face, anchor="ls")
    x = x0 + 8 * cw
    for s, tone in after:
        d.text((x, y), s, mix(INK, tone, a * typed), face, anchor="ls")
        x += len(s) * cw
    d.text((x0 + 7 * cw, y), '"', mix(INK, GOLD, a), face, anchor="ls")
    d.text((x0, y), '"', mix(INK, GOLD, a), face, anchor="ls")
    d.text((W * K / 2, 420 * K), name, mix(INK, mix(INK, colour, .92), a), font(46, 400), anchor="ms")


def split(im, t):
    """Each letter, the byte that stores it, and the eight bits of that byte."""
    a = ease(T_CODE - .1, T_CODE + .35, t)
    out = ease(T_WALL + .1, T_WALL + .8, t)
    if a <= 0 or out >= 1:
        return
    d = ImageDraw.Draw(im)
    cw = font(52, 500).getlength("0")
    home_y = (HOME + .5) * ROW_H
    for i, ch in enumerate(NAME):
        go = ease(T_SPLIT + .04 * i, T_SPLIT + .75 + .04 * i, t)
        cx = LEFT + (i + .5) * COL * 8
        x = 652 + (i + 1.5) * cw / K
        size = 52 + 44 * go
        d.text(((x + (cx - x) * go) * K, (300 + (170 - 300) * go) * K), ch, mix(INK, GOLD, a * (1 - out)), font(round(size), 500), anchor="ms")
        hx = ease(T_SPLIT + .55 + .05 * i, T_SPLIT + .95 + .05 * i, t)
        if hx > 0:
            d.text((cx * K, (238 + 10 * (1 - hx)) * K), f"{ord(ch):02X}", mix(INK, CORAL, hx * (1 - out)), font(50, 500), anchor="ms")
        for j in range(8):
            q = ease(T_SPLIT + .95 + .05 * i + .02 * j, T_SPLIT + 1.25 + .05 * i + .02 * j, t)
            if 0 < q and t < T_WALL:
                bit = ord(ch) >> (7 - j) & 1
                bx, by = (LEFT + (i * 8 + j + .5) * COL) * K, (home_y - 12 * (1 - q)) * K
                tone = mix(INK, GOLD, 1 if bit else .72)
                d.text((bx, by), str(bit), mix(INK, tone, q), font(24, 600), anchor="mm")


def draw(t):
    im = wall(Image.new("RGB", (W * K, H * K), INK), t)
    code(im, t)
    split(im, t)
    return im.resize((W, H), Image.LANCZOS)


def frame(f):
    return np.asarray(draw(f / FPS))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--at"]:
        for t, path in zip(a[1::2], a[2::2]):
            draw(float(t)).save(path)
    else:
        with ProcessPoolExecutor(8) as pool:
            ims = [Image.fromarray(x) for x in pool.map(frame, range(FRAMES), chunksize=6)]
        out = lambda name: os.path.join(HERE, name)
        ims[0].save(out("film.avif"), save_all=True, append_images=ims[1:], duration=1000 // FPS, quality=76, speed=5)
        small = [im.resize((W * 3 // 4, H * 3 // 4), Image.LANCZOS) for im in ims[::2]]
        small[0].save(out("film.webp"), save_all=True, append_images=small[1:], duration=2000 // FPS, loop=0, quality=60, method=4)
        ims[0].save(out("still.webp"), quality=90, method=6)
        for name in ("film.avif", "film.webp", "still.webp"):
            print(name, os.path.getsize(out(name)) // 1024, "KB")
