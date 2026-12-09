"""The move on a game board: the half pitch seen in perspective, every player a board-game pawn.

A pinhole camera looks at the pitch from behind the attack.  The grass, the lines, the shadows and the vision cones are
drawn flat on a top-down texture and warped onto the board, so they lie on the ground in true perspective; the pawns
and the ball are sprites stood on their spots, scaled by depth and drawn back to front.

World axes: X = -u (so u > 0, the attack's left, is on the left of the screen), Y up, Z = d (metres from the goal).
"""
import math

import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFilter

import demo_minimap as dm
from demo_minimap import BALL, GREEN, GREY, INK, RED, WHITE, ZONE, D0, D1, U0, U1, bgr

TEX_S = 24                                            # texture pixels per metre
PAWN_H, PAWN_R = 2.5, 0.78                            # a pawn's height and base radius, metres (bigger than life, to read)
BALL_R = 0.42


# ------------------------------------------------------------------ sprites
def _shade(rgba, col, light=(-0.55, -0.35)):
    """Give a flat sprite a lit, glossy look: brighter on the light side, darker on the far side, a soft highlight."""
    a = np.asarray(rgba).astype(np.float32)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - w / 2) / (w / 2)
    k = 0.78 + 0.42 * np.clip(-xn * 0.9 + 0.15, -1, 1)
    out = a.copy()
    for c in range(3):
        out[..., c] = np.clip(a[..., c] * k, 0, 255)
    return out


GK_COL = (10, 120, 96)                                   # the defending goalkeeper: a darker green


def pawn_sprite(col, hi=None, scale=4):
    """A board-game pawn: a wide base, a waisted body, a collar and a round head.  RGBA, 200 x 320 at scale 1."""
    W, H = 200 * scale, 320 * scale
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    s = scale; cx = W // 2
    dark = tuple(int(c * 0.55) for c in col)
    mid = tuple(int(c * 0.8) for c in col)
    # base: a short cylinder with an elliptic top
    d.ellipse((cx - 96 * s, 262 * s, cx + 96 * s, 312 * s), fill=(*dark, 255))
    d.rectangle((cx - 96 * s, 262 * s, cx + 96 * s, 287 * s), fill=(*dark, 255))
    d.ellipse((cx - 96 * s, 238 * s, cx + 96 * s, 288 * s), fill=(*mid, 255))
    # body: a waisted cone from the base up to the collar
    body = []
    for i in range(41):
        y = 262 - i * (262 - 112) / 40
        f = i / 40
        r = 70 - 46 * f + 10 * math.sin(math.pi * f) * -1
        body.append((cx + r * s, y * s))
    d.polygon(body + [(2 * cx - x, y) for x, y in body[::-1]], fill=(*col, 255))
    d.ellipse((cx - 70 * s, 244 * s, cx + 70 * s, 280 * s), fill=(*col, 255))
    # collar
    d.ellipse((cx - 44 * s, 100 * s, cx + 44 * s, 126 * s), fill=(*mid, 255))
    # head
    d.ellipse((cx - 50 * s, 10 * s, cx + 50 * s, 110 * s), fill=(*col, 255))
    if hi is not None:                                  # a ring round the base: the player on the ball
        d.ellipse((cx - 99 * s, 240 * s, cx + 99 * s, 314 * s), outline=(*hi, 255), width=9 * s)
    a = _shade(im, col)
    im = Image.fromarray(a.astype(np.uint8), 'RGBA')
    # glossy highlights on the head and the body
    g = Image.new('RGBA', (W, H), (0, 0, 0, 0)); gd = ImageDraw.Draw(g)
    gd.ellipse((cx - 30 * s, 24 * s, cx - 4 * s, 50 * s), fill=(255, 255, 255, 150))
    gd.ellipse((cx - 40 * s, 150 * s, cx - 26 * s, 236 * s), fill=(255, 255, 255, 60))
    g = g.filter(ImageFilter.GaussianBlur(5 * s))
    im = Image.alpha_composite(im, g)
    im = im.resize((200 * 2, 320 * 2), Image.LANCZOS)
    return np.asarray(im)


def ball_sprite(scale=4):
    W = 120 * scale
    im = Image.new('RGBA', (W, W), (0, 0, 0, 0)); d = ImageDraw.Draw(im); s = scale
    d.ellipse((4 * s, 4 * s, 116 * s, 116 * s), fill=(*BALL, 255), outline=(*INK, 255), width=5 * s)
    g = Image.new('RGBA', (W, W), (0, 0, 0, 0)); gd = ImageDraw.Draw(g)
    gd.ellipse((26 * s, 20 * s, 60 * s, 50 * s), fill=(255, 255, 255, 190))
    g = g.filter(ImageFilter.GaussianBlur(6 * s))
    im = Image.alpha_composite(im, g).resize((240, 240), Image.LANCZOS)
    return np.asarray(im)


def paste(img, spr, cx, by, h):
    """Alpha-blend an RGBA sprite on a BGR image: centred on cx, its bottom at by, h pixels tall."""
    w = max(2, int(round(spr.shape[1] * h / spr.shape[0]))); h = max(2, int(round(h)))
    s = cv2.resize(spr, (w, h), interpolation=cv2.INTER_AREA)
    x0, y0 = int(round(cx - w / 2)), int(round(by - h))
    X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + w, img.shape[1]), min(y0 + h, img.shape[0])
    if X1 <= X0 or Y1 <= Y0:
        return
    s = s[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0].astype(np.float32)
    a = s[..., 3:4] / 255.0
    roi = img[Y0:Y1, X0:X1].astype(np.float32)
    img[Y0:Y1, X0:X1] = (roi * (1 - a) + s[..., 2::-1] * a).astype(np.uint8)


# ------------------------------------------------------------------ the camera
class Camera:
    def __init__(self, W, H, focus=(0.0, 16.0), dist=58.0, height=36.0, fov=40.0, ox=0, oy=0):
        self.W, self.H, self.ox, self.oy = W, H, ox, oy
        tx, tz = -focus[0], focus[1]
        self.C = np.array([tx, height, tz + dist])
        T = np.array([tx, 0.0, tz])
        f = T - self.C; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
        self.f, self.r, self.up = f, r, np.cross(r, f)
        self.F = (W / 2) / math.tan(math.radians(fov / 2))

    def project(self, u, d, h=0.0):
        v = np.array([-u, h, d]) - self.C
        z = v @ self.f
        return (self.ox + self.W / 2 + self.F * (v @ self.r) / z, self.oy + self.H / 2 - self.F * (v @ self.up) / z), z

    def px(self, u, d, h=0.0):
        (x, y), _ = self.project(u, d, h)
        return int(round(x)), int(round(y))

    def ground_H(self, P):
        """Homography from the top-down texture (drawn with Pitch P) to the screen."""
        src, dst = [], []
        for u, d in ((U1, D0), (U0, D0), (U0, D1), (U1, D1)):
            src.append(P.px(u, d)); dst.append(self.project(u, d)[0])
        return cv2.getPerspectiveTransform(np.float32(src), np.float32(dst))


def lerp_cam(a, b, k):
    return tuple(x + (y - x) * k for x, y in zip(a, b))


# ------------------------------------------------------------------ the board
class Board:
    def __init__(self, W, H, ox=0, oy=0):
        self.W, self.H, self.ox, self.oy = W, H, ox, oy
        self.P = dm.Pitch(0, 0, TEX_S)
        tex = np.zeros((self.P.ph, self.P.pw, 3), np.uint8)
        self.P.grass(tex)
        self.tex = tex
        self.sprites = {k: pawn_sprite(c) for k, c in (('red', RED), ('green', GREEN), ('other', (120, 128, 140)))}
        self.sprites['gk'] = pawn_sprite(GK_COL); self.sprites['ref'] = pawn_sprite((52, 56, 66))
        self.sprites_hi = {k: pawn_sprite(c, hi=BALL) for k, c in (('red', RED), ('green', GREEN), ('other', (120, 128, 140)))}
        self.ball = ball_sprite()

    def ground(self, cam, layer, img):
        """Warp a texture layer on the board, with a thick board edge under the near side."""
        Hm = cam.ground_H(self.P)
        # the board's edge: a dark slab under the near side and the sides
        c = [cam.project(u, d)[0] for u, d in ((U1, D0), (U0, D0), (U0, D1), (U1, D1))]
        th = 26
        slab = np.int32([c[3], c[2], (c[2][0], c[2][1] + th), (c[3][0], c[3][1] + th)])
        cv2.fillPoly(img, [slab], (28, 34, 30), cv2.LINE_AA)
        for a_, b_ in ((c[0], c[3]), (c[1], c[2])):
            side = np.int32([a_, b_, (b_[0], b_[1] + th), (a_[0], a_[1] + th)])
            cv2.fillPoly(img, [side], (22, 28, 25), cv2.LINE_AA)
        w = cv2.warpPerspective(layer, Hm, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR)
        m = cv2.warpPerspective(np.full(layer.shape[:2], 255, np.uint8), Hm, (img.shape[1], img.shape[0]))
        m = cv2.GaussianBlur(m, (3, 3), 0).astype(np.float32)[..., None] / 255
        img[:] = (img * (1 - m) + w * m).astype(np.uint8)

    def pawn_h(self, cam, u, d, hgt):
        (x0, y0), z = cam.project(u, d, 0); (x1, y1), _ = cam.project(u, d, hgt)
        return x0, y0, y0 - y1, z
