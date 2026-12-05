"""Full pinhole camera (K, R, t) for one frame, from the frame's homography image -> pitch (metres).

The homography only knows the grass plane (z = 0).  A pinhole camera K [R | t] seen through that plane is
G = K [r1 r2 t] (up to scale), with G = inverse(homography).  r1 and r2 are columns of a rotation, so they are
perpendicular and equally long; with square pixels and the principal point in the image centre that pins the
focal length f, and then R and t follow.  With the camera known, a ball at any height can be projected.

World axes: X = u (along the goal line, metres), Y = d (into the field), Z = up.
"""
import numpy as np

CX, CY = 960.0, 540.0


def focal(G):
    g1, g2 = G[:, 0], G[:, 1]
    a1, b1, c1 = g1[0] - CX * g1[2], g1[1] - CY * g1[2], g1[2]
    a2, b2, c2 = g2[0] - CX * g2[2], g2[1] - CY * g2[2], g2[2]
    est = []
    if abs(c1 * c2) > 1e-12:                       # r1 . r2 = 0
        f2 = -(a1 * a2 + b1 * b2) / (c1 * c2)
        if f2 > 0:
            est.append(f2)
    if abs(c1 * c1 - c2 * c2) > 1e-12:             # |r1| = |r2|
        f2 = -((a1 * a1 + b1 * b1) - (a2 * a2 + b2 * b2)) / (c1 * c1 - c2 * c2)
        if f2 > 0:
            est.append(f2)
    return float(np.sqrt(np.mean(est))) if est else None


def camera(H, f):
    """H: image -> world homography; f: focal length in px.  Returns P (3x4), K, R, t, C (camera centre)."""
    G = np.linalg.inv(H)
    K = np.array([[f, 0, CX], [0, f, CY], [0, 0, 1.0]])
    M = np.linalg.inv(K) @ G
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    r1, r2, t = lam * M[:, 0], lam * M[:, 1], lam * M[:, 2]
    if t[2] < 0:                                   # the pitch is in front of the camera
        r1, r2, t = -r1, -r2, -t
    R = np.stack([r1, r2, np.cross(r1, r2)], 1)
    U, _, Vt = np.linalg.svd(R); R = U @ Vt        # nearest true rotation
    C = -R.T @ t
    if C[2] < 0:                                   # camera above the grass: flip the Z axis of the world
        R[:, 2] *= -1; C = -R.T @ t
    P = K @ np.hstack([R, t[:, None]])
    return P, K, R, t, C


def project(P, X):
    X = np.atleast_2d(X); h = (P @ np.hstack([X, np.ones((len(X), 1))]).T).T
    return h[:, :2] / h[:, 2:3]
