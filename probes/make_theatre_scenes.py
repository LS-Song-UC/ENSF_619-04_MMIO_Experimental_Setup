"""Draw the two probe scenes into runs/theatre_probe/scenes/. Needs only Pillow."""
from pathlib import Path

from PIL import Image, ImageDraw

W, H, K = 672, 448, 3  # both multiples of 28 (Qwen patches); drawn at K x size, then reduced
INK, SKIN = (45, 45, 50), (232, 190, 155)
RED, BLUE = (210, 35, 40), (35, 85, 210)
GREEN, YELLOW = (40, 150, 70), (245, 205, 40)
OUT = Path(__file__).resolve().parent.parent / "runs/theatre_probe/scenes"


class Pen:
    def __init__(self):
        self.img = Image.new("RGB", (W * K, H * K), (250, 247, 240))
        self.d = ImageDraw.Draw(self.img)
        self.d.rectangle([0, 360 * K, W * K, H * K], fill=(196, 160, 120))

    def poly(self, pts, fill):
        self.d.polygon([(x * K, y * K) for x, y in pts], fill=fill, outline=INK, width=2 * K)

    def oval(self, x0, y0, x1, y1, fill, line=2):
        self.d.ellipse([v * K for v in (x0, y0, x1, y1)], fill=fill, outline=INK, width=line * K)

    def box(self, x0, y0, x1, y1, fill, r=0):
        self.d.rounded_rectangle([v * K for v in (x0, y0, x1, y1)], radius=r * K, fill=fill,
                                 outline=INK, width=2 * K)

    def limb(self, pts, fill, w):
        p = [(x * K, y * K) for x, y in pts]
        for width, c in ((w + 4, INK), (w, fill)):
            self.d.line(p, fill=c, width=width * K, joint="curve")
            for x, y in (p[0], p[-1]):
                r = width * K / 2
                self.d.ellipse([x - r, y - r, x + r, y + r], fill=c)

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        self.img.resize((W, H), Image.LANCZOS).save(OUT / name)


def person(p, x, woman, hand=None):
    """Front-facing figure centred at x. `hand` is where the holding arm ends."""
    hair = (95, 55, 30) if woman else (50, 40, 35)
    top = (150, 110, 170) if woman else (110, 125, 135)
    side = 1 if hand and hand[0] > x else -1
    if woman:
        p.box(x - 37, 78, x + 37, 175, hair, 28)  # long hair behind the head
    for s in (-1, 1):
        p.limb([(x + s * 15, 290), (x + s * 15, 392)], SKIN if woman else (70, 75, 95), 15)
        p.oval(x + s * 15 - 15, 388, x + s * 15 + 15, 404, INK)
    p.limb([(x - side * 34, 185), (x - side * 48, 275)], top, 15)
    p.oval(x - side * 48 - 9, 272, x - side * 48 + 9, 290, SKIN)
    if woman:
        p.poly([(x - 32, 168), (x + 32, 168), (x + 58, 325), (x - 58, 325)], top)
    else:
        p.box(x - 36, 168, x + 36, 300, top, 10)
    if hand:
        p.limb([(x + side * 30, 187), hand], top, 15)
    else:
        p.limb([(x + 34, 185), (x + 48, 275)], top, 15)
        p.oval(x + 39, 272, x + 57, 290, SKIN)
    p.box(x - 9, 148, x + 9, 174, SKIN, 3)
    p.oval(x - 29, 84, x + 29, 156, SKIN)
    p.d.pieslice([(x - 31) * K, 78 * K, (x + 31) * K, 140 * K], 180, 360, fill=hair)
    for s in (-1, 1):
        p.oval(x + s * 11 - 3, 117, x + s * 11 + 3, 123, INK)
    p.d.arc([(x - 10) * K, 126 * K, (x + 10) * K, 142 * K], 20, 160, fill=INK, width=2 * K)


def scarf(p, x, y, colour):
    p.poly([(x - 14, y), (x + 14, y), (x + 20, y + 125), (x - 8, y + 125)], colour)
    p.poly([(x - 14, y), (x + 14, y), (x - 6, y + 105), (x - 32, y + 100)], colour)
    for i in range(4):
        p.limb([(x - 3 + i * 7, y + 127), (x - 3 + i * 7, y + 135)], colour, 3)
    p.oval(x - 12, y - 12, x + 12, y + 12, SKIN)


def table_box(p, x, colour):
    for s in (-1, 1):
        p.box(x + s * 42 - 4, 300, x + s * 42 + 4, 395, (140, 95, 60))
    p.box(x - 55, 290, x + 55, 303, (165, 115, 75))
    p.box(x - 35, 235, x + 35, 290, colour)
    p.box(x - 40, 222, x + 40, 240, colour)


if __name__ == "__main__":
    p = Pen()
    person(p, 190, True, (268, 205)); scarf(p, 268, 205, BLUE)
    person(p, 482, False, (404, 205)); scarf(p, 404, 205, RED)
    p.save("s1_scarf.png")
    p = Pen()
    person(p, 90, False); table_box(p, 250, GREEN); table_box(p, 422, YELLOW); person(p, 582, True)
    p.save("s2_box.png")
    print("wrote", OUT)
    p = Pen()  # s3: two balls, for the plain-instruction lines
    for x in (250, 422):
        table_box(p, x, YELLOW)
        p.d.rectangle([(x - 42) * K, 218 * K, (x + 42) * K, 289 * K], fill=(250, 247, 240))
        p.oval(x - 27, 236, x + 27, 290, RED if x == 250 else BLUE)
    person(p, 90, False); person(p, 582, True)
    p.save("s3_balls.png")
