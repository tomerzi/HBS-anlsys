"""Scene context for choosing the right ball (moving Veo camera):

PitchMask  - is a point inside the pitch?  The running track / wall / trees are horizontal bands,
             players are narrow: grass is blurred horizontally (players disappear, the track band
             stays), the largest grass region is kept, and each column is filled between its
             top and bottom so players do not leave holes.
CameraMotion - similarity transform between consecutive frames (pan / zoom), from optical flow on
             background features with RANSAC (players are outliers). Lets us tell a ball that is
             resting on the ground (moves only with the camera) from a ball in play.
"""
import cv2
import numpy as np

from pitch_mask import grass_binary, MW, MH


class PitchMask:
    def __init__(self, img_bgr, grass=None):
        self.H, self.W = img_bgr.shape[:2]
        g = (grass if grass is not None else grass_binary(img_bgr)).astype(np.float32)
        gh = cv2.blur(g, (41, 3))                                      # wide horizontal blur
        m = (gh >= 0.45).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 4)
        self.mask = np.zeros((MH, MW), np.uint8)
        if n < 2:
            self.ok = False
            return
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        self.ok = st[big, cv2.CC_STAT_AREA] > 0.1 * MW * MH
        comp = lab == big
        rows = np.arange(MH)[:, None]
        has = comp.any(0)
        top = np.where(has, np.argmax(comp, 0), MH)
        bot = np.where(has, MH - 1 - np.argmax(comp[::-1], 0), -1)
        self.mask = ((rows >= top[None]) & (rows <= bot[None])).astype(np.uint8)
        self.top, self.bot = top, bot

    def inside(self, x, y, margin=3):
        """1 inside, 0 outside, -1 unknown (no pitch found).
        margin (mask rows, 1 row = 4 px full-res): a ball lying right on the grass edge - typically a spare
        ball on the running track next to the touchline - counts as outside."""
        if not self.ok:
            return -1
        ix = int(np.clip(x * MW / self.W, 0, MW - 1)); iy = int(np.clip(y * MH / self.H, 0, MH - 1))
        return int(self.top[ix] + margin <= iy <= self.bot[ix] - margin)


class CameraMotion:
    """update(frame) -> 2x3 matrix mapping full-res points of the previous frame into this frame"""
    def __init__(self):
        self.prev = None

    def update(self, img_bgr):
        g = cv2.cvtColor(cv2.resize(img_bgr, (MW, MH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        M, n_in = None, 0
        if self.prev is not None:
            p0 = cv2.goodFeaturesToTrack(self.prev, 400, 0.01, 6)
            if p0 is not None and len(p0) >= 12:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None, winSize=(21, 21), maxLevel=3)
                ok = st[:, 0] == 1
                if ok.sum() >= 12:
                    A, inl = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=1.0)
                    if A is not None:
                        n_in = int(inl.sum())
                        s = 1920 / MW                                   # to full resolution (same scale both axes)
                        M = A.copy(); M[:, 2] *= s
        self.prev = g
        if M is None:
            M = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
        return M, n_in
