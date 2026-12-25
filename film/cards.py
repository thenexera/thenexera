"""The project pictures: each one is a hex dump of a sentence about the project.

    python cards.py      draw all three into ../cards
"""
import os

from PIL import Image, ImageDraw

from film import AQUA, CORAL, DIM, HERE, INK, K, LILAC, TEXT, font, mix

W, H = 960, 720
CARDS = {
    "emberhelm": (CORAL, "Make a Minecraft server in your browser, press Start and play."),
    "surfshark-panel": (AQUA, "VPN connections and separate Chrome sessions on one screen."),
    "yt-veloce": (LILAC, "A desktop app for yt-dlp that shows you every command it runs."),
}


def card(name, colour, words):
    im = Image.new("RGB", (W * K, H * K), INK)
    d = ImageDraw.Draw(im)
    title, face = font(90, 700), font(37, 500)
    cw = face.getlength("0")
    left = (W * K - 39 * cw) / 2
    d.rectangle([0, 0, W * K, 158 * K], fill=colour)
    d.text((left, 112 * K), name, INK, title, anchor="ls")
    data = words.encode()
    for r in range(8):
        y = (229 + r * 61) * K
        d.text((left, y), f"{r * 8:04X}", mix(INK, DIM, .95), face, anchor="ls")
        for c, byte in enumerate(data[r * 8:r * 8 + 8]):
            space = byte == 32
            d.text((left + (6 + c * 3) * cw, y), f"{byte:02X}", mix(INK, DIM, .95) if space else mix(INK, colour, .92), face, anchor="ls")
            d.text((left + (31 + c) * cw, y), chr(byte), TEXT, face, anchor="ls")
    return im.resize((W, H), Image.LANCZOS)


if __name__ == "__main__":
    out = os.path.join(HERE, "..", "cards")
    os.makedirs(out, exist_ok=True)
    for name, (colour, words) in CARDS.items():
        assert len(words.encode()) <= 64, name
        card(name, colour, words).save(os.path.join(out, name + ".webp"), quality=90, method=6)
