"""The film at the top of my profile, made from start to finish by this script.

    pip install numpy pillow
    python film.py                  trains the network, draws every frame, saves film.webp
    python film.py --at 9.5 a.png   draws one moment, to look at it

1. Six bytes are decoded with an XOR key. They spell my name.
2. A small neural network learns to draw avatar.jpg from nothing. What you see
   is its real output, one checkpoint for each frame.
3. The script reports what it did, and the title comes up.
"""

import math
import os
import sys
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).parent
CACHE = HERE / ".cache"
FONTS = Path("C:/Windows/Fonts")

W, H, FPS = 1280, 548, 15
DECODE, LEARN, CREDITS = 6.0, 7.0, 8.0  # length of each scene, in seconds
FRAMES = round((DECODE + LEARN + CREDITS) * FPS)
LEARN_FRAMES = round(LEARN * FPS)
WORKERS = 6

# Every colour is picked from the avatar: its sky, dry grass and felt.
NIGHT, SLATE = (20, 27, 33), (72, 88, 99)
STRAW, FELT = (222, 196, 142), (240, 226, 211)

SECRET, KEY = bytes.fromhex("444f524f584b"), 0x2A
NAME = bytes(b ^ KEY for b in SECRET).decode()

STEPS = 3000


# ---------------------------------------------------------------- the network


def features(xy, freqs):
    angle = 2 * np.pi * xy @ freqs.T
    return np.concatenate([np.sin(angle), np.cos(angle)], axis=1)


def forward(params, x):
    """Three hidden layers. Returns the colours and what backpropagation needs."""
    layers = [x]
    for i in range(0, len(params) - 2, 2):
        x = np.maximum(x @ params[i] + params[i + 1], 0)
        layers.append(x)
    return 1 / (1 + np.exp(-(x @ params[-2] + params[-1]))), layers


def train():
    """Learn (x, y) -> colour. Keeps one checkpoint for each frame of the scene."""
    saved = CACHE / "network.npz"
    if saved.exists():
        return
    CACHE.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    photo = np.asarray(Image.open(HERE / "avatar.jpg").convert("RGB"), np.float32) / 255
    size = photo.shape[0]

    # Half the inputs see broad shapes, half see fine detail.
    freqs = np.concatenate([rng.normal(0, 2.5, (80, 2)), rng.normal(0, 11, (112, 2))]).astype(np.float32)
    widths = [2 * len(freqs), 160, 160, 160, 3]
    params = []
    for a, b in zip(widths, widths[1:]):
        params += [(rng.normal(0, 1, (a, b)) * math.sqrt(2 / a)).astype(np.float32), np.zeros(b, np.float32)]
    # Begin at the photo's average colour, so the first guess is a dark evening.
    average = photo.mean((0, 1))
    params[-2] *= 0.4
    params[-1] += np.log(average / (1 - average))

    # Slow at first, when every step changes the picture, then faster and faster.
    marks, last = [], -1
    for k in range(LEARN_FRAMES):
        last = max(last + 1, round(STEPS * (k / (LEARN_FRAMES - 1)) ** 3.2))
        marks.append(last)

    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    started = time.time()
    cells = (np.arange(size, dtype=np.float32) + 0.5) / size
    everywhere = features(np.stack(np.meshgrid(cells, cells), -1).reshape(-1, 2), freqs)
    photo = photo.reshape(-1, 3)
    checkpoints = []
    for step in range(STEPS + 1):
        if step in marks:
            checkpoints.append([p.copy() for p in params])
        some = rng.integers(0, len(photo), 2048)
        target = photo[some]
        out, layers = forward(params, everywhere[some])

        grad = (out - target) * out * (1 - out) * (2 / len(some))
        grads = [None] * len(params)
        for i in range(len(params) - 2, -1, -2):
            x = layers[i // 2]
            grads[i], grads[i + 1] = x.T @ grad, grad.sum(0)
            grad = (grad @ params[i].T) * (x > 0)

        rate = 4e-3 * 0.05 ** (step / STEPS)
        for p, g, a, b in zip(params, grads, m, v):
            a += 0.1 * (g - a)
            b += 0.001 * (g * g - b)
            p -= rate * (a / (1 - 0.9 ** (step + 1))) / (np.sqrt(b / (1 - 0.999 ** (step + 1))) + 1e-8)

    error = float(np.mean((out - target) ** 2))
    print(f"trained {STEPS:,} steps in {time.time() - started:.0f}s, {-10 * math.log10(error):.1f} dB")
    stacked = {f"p{i}": np.stack([c[i] for c in checkpoints]) for i in range(len(params))}
    np.savez(saved, freqs=freqs, marks=np.array(marks), **stacked)


@lru_cache(1)
def network():
    data = np.load(CACHE / "network.npz")
    return {k: data[k] for k in data.files}


def paint(k, window):
    """What the network draws at checkpoint k, seen through a window of the photo.

    The window is (left, top, width) in photo widths and may reach past the photo's
    left side. There the evening sky simply goes on.
    """
    net = network()
    left, top, width = window
    w, h = W // 2, H // 2
    xs = left + (np.arange(w) + 0.5) / w * width
    ys = top + (np.arange(h) + 0.5) / w * width
    params = [net[f"p{i}"][k] for i in range(8)]

    def draw(xs):
        gx, gy = np.meshgrid(xs, ys)
        xy = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
        parts = [forward(params, features(part, net["freqs"]))[0] for part in np.array_split(xy, 12)]
        return np.concatenate(parts).reshape(h, len(xs), 3)

    frame = np.zeros((h, w, 3), np.float32)
    inside = xs > 0
    frame[:, inside] = draw(xs[inside])
    if xs[0] < 0.2:
        sky = draw(np.linspace(0.01, 0.1, 8)).mean(1)
        pad = np.pad(sky, ((24, 24), (0, 0)), mode="edge")
        sky = np.stack([np.convolve(pad[:, c], np.ones(49) / 49, "valid") for c in range(3)], 1)[:, None]
        edge = np.clip(xs / 0.2, 0, 1)
        edge = (edge * edge * (3 - 2 * edge))[None, :, None]
        frame = frame * edge + sky * (1 - edge)
    image = Image.fromarray((np.clip(frame, 0, 1) * 255).astype(np.uint8))
    return image.resize((W, H), Image.BICUBIC)


# ------------------------------------------------------------------ drawing


@lru_cache(None)
def mono(size, weight=500):
    font = ImageFont.truetype(str(FONTS / "CascadiaMono.ttf"), size)
    font.set_variation_by_axes([weight])
    return font


@lru_cache(None)
def sans(size, bold=True):
    return ImageFont.truetype(str(FONTS / ("Candarab.ttf" if bold else "Candara.ttf")), size)


def ease(t, start, length):
    t = min(max((t - start) / length, 0), 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def write(image, xy, text, font, colour, alpha=1.0, anchor="ls", shadow=False):
    if alpha <= 0:
        return
    layer = Image.new("L", image.size, 0)
    ImageDraw.Draw(layer).text(xy, text, font=font, fill=round(255 * alpha), anchor=anchor)
    if shadow:
        image.paste((8, 11, 14), (0, 0), layer.filter(ImageFilter.GaussianBlur(7)).point(lambda v: min(255, v * 2)))
    image.paste(colour, (0, 0), layer)


def subtitle(image, t, start, end, text):
    if start <= t < end:
        write(image, (W / 2, H - 46), text, sans(44), FELT, anchor="ms", shadow=True)


# ------------------------------------------------------------------- scenes


def decode_scene(t):
    image = Image.new("RGB", (W, H), NIGHT)
    d = ImageDraw.Draw(image)
    close = ease(t, 4.1, 0.7)
    gone = 1 - ease(t, 3.9, 0.4)
    pitch = 172 + (112 - 172) * close
    big, base = mono(150, 600), 292 + 18 * close

    code = "bytes(b ^ 0x2a for b in data)"
    typed = code[: int(max(0, t - 0.5) * 26)]
    write(image, (W / 2 - mono(34).getlength(code) / 2, 104), typed, mono(34), mix(SLATE, FELT, 0.45), gone)

    for i, byte in enumerate(SECRET):
        x = W / 2 + (i - 2.5) * pitch
        if t < i * 0.08:
            continue
        begin = 1.9 + i * 0.3
        roll = ease(t, begin + 0.2, 0.3)

        # The byte rolls away and the letter it was hiding takes its place.
        slot = Image.new("RGB", (172, 190), NIGHT)
        s = ImageDraw.Draw(slot)
        if roll < 1:
            s.text((86, 140 - 190 * roll), f"{byte:02x}", font=mono(112, 400), fill=mix(SLATE, FELT, 0.25), anchor="ms")
        if roll > 0:
            s.text((86, 140 + 190 * (1 - roll)), chr(byte ^ KEY), font=big, fill=STRAW, anchor="ms")
        box = (round(x - pitch / 2), round(base - 140))
        crop = round((172 - pitch) / 2)
        image.paste(slot.crop((crop, 0, 172 - crop, 190)), box)

        # Its eight bits. The key flips three of them.
        for bit in range(8):
            mask = 1 << (7 - bit)
            flip = ease(t, begin + bit * 0.02, 0.16) if KEY & mask else 0
            now = byte ^ KEY if flip >= 0.5 else byte
            tall = 15 * abs(1 - 2 * flip)
            colour = STRAW if KEY & mask and flip >= 0.5 else mix(SLATE, FELT, 0.35)
            bx, by = x - 70 + bit * 18, 372
            if now & mask:
                d.rectangle((bx, by - tall / 2, bx + 13, by + tall / 2), fill=mix(NIGHT, colour, gone))
            else:
                d.rectangle((bx, by - tall / 2, bx + 13, by + tall / 2), outline=mix(NIGHT, colour, gone), width=2)

    subtitle(image, t, 0.5, 3.0, "I take programs apart")
    subtitle(image, t, 3.0, DECODE - 0.2, "to see what they really say.")
    return image


CLOSE_UP, WIDE = (0.235, 0.235, 0.53), (-1.325, 0.0, 2.325)


def learn_scene(t):
    k = min(int(t * FPS + 0.5), LEARN_FRAMES - 1)
    pull = ease(t, 3.6, 3.3)
    # Zooming is multiplying, so the width moves on a curve and not on a line.
    width = CLOSE_UP[2] * (WIDE[2] / CLOSE_UP[2]) ** pull
    along = (width - CLOSE_UP[2]) / (WIDE[2] - CLOSE_UP[2])
    window = tuple(a + (b - a) * along for a, b in zip(CLOSE_UP[:2], WIDE[:2])) + (width,)
    image = paint(k, window)
    step = int(network()["marks"][k])
    write(image, (56, 76), f"step {step:,}", mono(34), FELT, 0.9, shadow=True)
    subtitle(image, t, 0.3, 2.9, "I train neural networks.")
    subtitle(image, t, 2.9, LEARN, "This one is learning to draw me.")
    return image


@lru_cache(1)
def portrait():
    return paint(LEARN_FRAMES - 1, WIDE)


def grass(image, t):
    """Dry stalks in the wind, in front of the sky on the left."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    rng = np.random.default_rng(12)
    for i in range(64):
        x = -20 + 13 * i + rng.uniform(-9, 9)
        # Low under the title, taller where the photo's own grass begins.
        tall = rng.uniform(30, 105) * (1 + 0.9 * ease(x, 600, 150))
        rise = ease(t, 0.004 * abs(760 - x) / 10, 1.1)
        lean, phase, near = rng.uniform(-0.18, 0.3), rng.uniform(0, 6.28), rng.uniform(0.25, 1)
        # Whole turns within the scene, so the wind has no jump in it.
        wind = 0.09 * math.sin(2 * math.pi * 3 * t / CREDITS + phase + x / 190)
        points = []
        for j in range(13):
            u = j / 12
            points.append((x + tall * (lean + wind) * u ** 1.8, H + 6 - tall * rise * u))
        colour = mix((24, 28, 27), (112, 99, 72), near * 0.7)
        d.line(points, fill=colour + (255,), width=2 if near < 0.7 else 3, joint="curve")
        if tall > 68 and rise > 0:
            for j in range(9):
                u = 0.72 + 0.035 * j
                px, py = x + tall * (lean + wind) * u ** 1.8, H + 6 - tall * rise * u
                r = 3.3 * math.sin(math.pi * (j + 1.2) / 10.5) + 0.8
                d.ellipse((px - r, py - r * 1.7, px + r, py + r * 1.7), fill=mix(colour, STRAW, 0.1) + (255,))
    image.paste(layer.filter(ImageFilter.GaussianBlur(0.7)), (0, 0), layer.filter(ImageFilter.GaussianBlur(0.7)))


def blink(image, shut):
    """Close both eyes with felt taken from the forehead between them."""
    if shut <= 0:
        return
    scale = W / WIDE[2]
    for ex, ey in ((0.418, 0.339), (0.583, 0.341)):
        x, y = round((ex - WIDE[0]) * scale), round((ey - WIDE[1]) * scale)
        rx, ry = 19, 21
        skin = image.crop((round((0.5 - WIDE[0]) * scale) - rx, y - ry, round((0.5 - WIDE[0]) * scale) + rx, y + ry))
        mask = Image.new("L", skin.size, 0)
        m = ImageDraw.Draw(mask)
        m.ellipse((2, 2, 2 * rx - 2, 2 * ry - 2), fill=255)
        m.rectangle((0, 2 * ry * shut, 2 * rx, 2 * ry), fill=0)
        image.paste(skin, (x - rx, y - ry), mask.filter(ImageFilter.GaussianBlur(1.6)))
        if shut < 0.6:
            continue
        lid = y - ry + 2 * ry * min(shut, 0.72)
        ImageDraw.Draw(image).arc((x - 13, lid - 9, x + 13, lid + 5), 20, 160, fill=(38, 28, 25), width=3)


def credits_scene(t):
    image = portrait().copy()
    grass(image, t)
    for at in (1.5, 4.6, 6.6):
        blink(image, 1 - abs(ease(t, at, 0.36) * 2 - 1) if at <= t <= at + 0.36 else 0)

    report = [
        "python film.py",
        f"decoded {len(SECRET)} bytes",
        f"trained {STEPS:,} steps",
        f"drew {FRAMES} frames",
        "saved film.webp",
    ]
    fade = 1 - ease(t, 3.1, 0.3)
    for i, line in enumerate(report):
        if t >= 0.35 + i * 0.42:
            write(image, (92, 150 + i * 50), line, mono(34), FELT if i == 0 else STRAW, fade, shadow=True)
    subtitle(image, t, 0.3, 3.1, "And I automate the rest.")

    rise = ease(t, 3.5, 0.6)
    write(image, (86, 262), "Nexera", sans(158), FELT, rise, shadow=True)
    write(image, (94, 326), "Automation, AI/ML, reverse engineering", sans(36, False), FELT, ease(t, 3.9, 0.6), shadow=True)
    write(image, (94, 376), "Python, with C and C++", sans(36, False), STRAW, ease(t, 4.2, 0.6), shadow=True)
    return image


def frame(n):
    t = n / FPS
    if t < DECODE:
        return decode_scene(t)
    if t < DECODE + LEARN:
        return learn_scene(t - DECODE)
    return credits_scene(t - DECODE - LEARN)


def draw(n):
    path = CACHE / f"{n:04d}.png"
    frame(n).save(path, compress_level=1)
    return path


def main():
    train()
    if "--at" in sys.argv:
        i = sys.argv.index("--at")
        frame(round(float(sys.argv[i + 1]) * FPS)).save(sys.argv[i + 2])
        return
    os.environ["OPENBLAS_NUM_THREADS"] = "2"  # the workers share the processor
    started = time.time()
    with Pool(WORKERS) as pool:
        paths = pool.map(draw, range(FRAMES), chunksize=4)
    print(f"drew {FRAMES} frames in {time.time() - started:.0f}s")
    started = time.time()
    first, *rest = [Image.open(p) for p in paths]
    first.save(HERE / "film.webp", save_all=True, append_images=rest, duration=round(1000 / FPS), loop=0, quality=84, method=3)
    Image.open(paths[-1]).save(HERE / "still.webp", quality=88)
    print(f"saved film.webp, {(HERE / 'film.webp').stat().st_size / 1e6:.1f} MB in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
