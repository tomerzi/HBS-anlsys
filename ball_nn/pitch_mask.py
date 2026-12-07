"""Is a candidate ball on the pitch?  (moving Veo camera, daylight -> sunset -> floodlights)

A full pitch polygon is not reliable here: sunlit evening grass has the same colour as the
trees behind the fence, and the shaded half of the pitch is darker than the tree tops.
Instead we look at what is *around the candidate*: a ball on the running track, the wall or
against the night sky has (almost) no grass around it; a ball on the pitch is surrounded by
grass in every lighting. "Grass" is a broad, lighting-independent rule (green-ish hue,
saturated), so it does not need per-frame calibration.

    g = GrassMap(frame_bgr)        # once per frame, ~1 ms
    g.frac(x, y)                   # fraction of grass in a ring around (x, y), 0..1
"""
import cv2
import numpy as np

MW, MH = 480, 270                  # working resolution (1920x1080 / 4)
R_IN, R_OUT = 2, 9                 # ring around the ball, in working pixels (= 8..36 px full-res)


def grass_binary(img_bgr):
    small = cv2.resize(img_bgr, (MW, MH), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # worn / floodlit grass: hue 36-48 with low saturation (down to ~25); running track is reddish
    # (hue < 26) or bluish (> 120); sunlit evening grass reaches down to hue ~28 but is very saturated
    g = ((h >= 30) & (h <= 95) & (s >= 22)) | ((h >= 25) & (h < 30) & (s >= 60))
    return (g & (v >= 25)).astype(np.uint8)


class GrassMap:
    def __init__(self, img_bgr):
        self.H, self.W = img_bgr.shape[:2]
        self.g = grass_binary(img_bgr)
        self.ii = cv2.integral(self.g)                      # (MH+1, MW+1)

    def _box(self, x0, y0, x1, y1):
        x0, x1 = max(x0, 0), min(x1, MW); y0, y1 = max(y0, 0), min(y1, MH)
        if x1 <= x0 or y1 <= y0:
            return 0, 0
        ii = self.ii
        return int(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]), (x1 - x0) * (y1 - y0)

    def frac(self, x, y):
        cx, cy = int(x * MW / self.W), int(y * MH / self.H)
        so, ao = self._box(cx - R_OUT, cy - R_OUT, cx + R_OUT + 1, cy + R_OUT + 1)
        si, ai = self._box(cx - R_IN, cy - R_IN, cx + R_IN + 1, cy + R_IN + 1)
        return (so - si) / max(ao - ai, 1)
