"""Draws the terminal at the top of my profile.

    pip install pillow
    python terminal.py                 save terminal.avif, terminal.webp and still.webp
    python terminal.py --at 7.5 a.png  draw one moment
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, K, FPS = 846, 226, 2, 20
SIZE, LINE, LEFT, TOP = 22, 28, 22, 15
BACK, EDGE = (22, 27, 34), (48, 54, 61)
PROMPT, TYPED, OUTPUT = (125, 146, 130), (190, 196, 203), (139, 146, 155)
FONT = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", SIZE * K)

SESSION = [
    ("whoami", "thenexera"),
    ("cat about.txt", "Automation, AI/ML and reverse engineering"),
    ("printf Nexera | xxd", "00000000: 4e65 7865 7261                           Nexera"),
]
HOLD, KEY, REPLY, PAUSE = 6.0, .07, .25, .65              # seconds: finished screen, a key, the answer, a breath


def schedule():
    """When each command starts being typed and when its answer appears."""
    t, plan = HOLD + .6, []
    for command, _ in SESSION:
        done = t + len(command) * KEY
        plan.append((t, done + REPLY))
        t = done + REPLY + PAUSE
    return plan, t


PLAN, SECONDS = schedule()
FRAMES = round(SECONDS * FPS)


def draw(t):
    im = Image.new("RGBA", (W * K, H * K), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, W * K - 1, H * K - 1], 6 * K, BACK, EDGE, K)
    cw = FONT.getlength("0")
    row, col = 0, 0

    def put(r, c, words, colour):
        d.text((LEFT * K + c * cw, (TOP + r * LINE + LINE / 2) * K), words, colour, FONT, anchor="lm")

    for (command, answer), (start, reply) in zip(SESSION, PLAN):
        typed = len(command) if t < HOLD else min(max(int((t - start) / KEY), 0), len(command))
        put(row, 0, "$", PROMPT)
        put(row, 2, command[:typed], TYPED)
        col = 2 + typed
        if HOLD <= t < reply:
            break
        put(row + 1, 0, answer, OUTPUT)
        row, col = row + 2, 2
    else:
        put(row, 0, "$", PROMPT)
    if t >= HOLD or t % 1.2 < .7:
        x, y = LEFT * K + col * cw, (TOP + row * LINE + 4) * K
        d.rectangle([x, y, x + cw - K, y + (LINE - 8) * K], fill=OUTPUT)
    return im


if __name__ == "__main__":
    if sys.argv[1:2] == ["--at"]:
        draw(float(sys.argv[2])).save(sys.argv[3])
    else:
        ims = [draw(f / FPS) for f in range(FRAMES)]
        out = lambda name: os.path.join(HERE, name)
        ims[0].save(out("terminal.avif"), save_all=True, append_images=ims[1:], duration=1000 // FPS, quality=80, speed=5)
        ims[0].save(out("terminal.webp"), save_all=True, append_images=ims[1:], duration=1000 // FPS, loop=0, quality=80, method=4)
        ims[0].save(out("still.webp"), quality=92, method=6)
        for name in ("terminal.avif", "terminal.webp", "still.webp"):
            print(name, os.path.getsize(out(name)) // 1024, "KB")
        print(FRAMES, "frames", round(SECONDS, 1), "seconds")
