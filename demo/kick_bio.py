"""The shooter's body, from the run-up to the follow-through: 2D joint angles from the pose keypoints.

The pose model (YOLO11 pose, 17 COCO keypoints) ran on the shooter on every frame of the sharpened clip
(kick_pose.py).  Angles are measured in the picture: the camera sees the shooter roughly side-on, so they are close to
the real knee and hip angles but not equal to them (a single camera; a 3D angle would need a second view).
Frames where the body came out much shorter than its neighbours (a missed or merged skeleton) are dropped.

Forces come from the ball, not the body: the ball (0.43 kg) left the foot at the fitted speed, and a kick's foot-ball
contact lasts about 10 ms (8-12 ms in studies of instep kicks), so the average force is m v / 0.010; the ball leaves
about 1.25 times faster than the foot that hits it (Lees & Nolan 1998), which gives the foot speed.
"""
import math

import numpy as np

L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK, L_SH, R_SH = 11, 12, 13, 14, 15, 16, 5, 6
CONTACT_S = 0.010
BALL_FOOT = 1.25


def angle(a, b, c):
    v1, v2 = a - b, c - b
    return math.degrees(math.acos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1)))


def analyse(POSE, ball_px, k_contact, fps, m_ball=0.43, v_ball=None):
    """POSE: {k: dict(kp=17x3, ...)}; ball_px(k) -> ball pixel; k_contact: the frame of the kick."""
    good = {}
    Hs = {k: np.linalg.norm((p['kp'][L_SH, :2] + p['kp'][R_SH, :2]) / 2 - (p['kp'][L_ANK, :2] + p['kp'][R_ANK, :2]) / 2)
          for k, p in POSE.items()}
    for k, p in POSE.items():
        near = [Hs[j] for j in range(k - 6, k + 7) if j in Hs and j != k]
        if near and abs(Hs[k] - np.median(near)) < 0.2 * np.median(near) and p['kp'][[11, 12, 13, 14, 15, 16], 2].min() > 0.3:
            good[k] = p
    # the kicking leg: the ankle that comes closest to the ball and moves fastest around the kick
    score = {}
    for side, ank in (('L', L_ANK), ('R', R_ANK)):
        d = [np.linalg.norm(good[k]['kp'][ank, :2] - ball_px(k)) / Hs[k] for k in good if abs(k - k_contact) <= 2]
        v = [np.linalg.norm(good[k]['kp'][ank, :2] - good[k - 1]['kp'][ank, :2]) / Hs[k]
             for k in good if k - 1 in good and k_contact - 5 <= k <= k_contact]
        score[side] = (min(d) if d else 9) - 0.5 * (max(v) if v else 0)
    kick = min(score, key=score.get)
    H_, K_, A_ = (L_HIP, L_KNEE, L_ANK) if kick == 'L' else (R_HIP, R_KNEE, R_ANK)
    pH, pK, pA = (R_HIP, R_KNEE, R_ANK) if kick == 'L' else (L_HIP, L_KNEE, L_ANK)
    series = []
    for k in sorted(good):
        kp = good[k]['kp'][:, :2]
        sh, hp = (kp[L_SH] + kp[R_SH]) / 2, (kp[L_HIP] + kp[R_HIP]) / 2
        series.append(dict(k=k, knee=angle(kp[H_], kp[K_], kp[A_]), hip=angle(sh, kp[H_], kp[K_]),
                           plant_knee=angle(kp[pH], kp[pK], kp[pA]),
                           lean=abs(math.degrees(math.atan2(sh[0] - hp[0], -(sh[1] - hp[1])))),
                           foot=np.linalg.norm(kp[A_] - ball_px(k)) / Hs[k], plant=np.linalg.norm(kp[pA] - ball_px(k)) / Hs[k]))
    S = {r['k']: r for r in series}
    ks = sorted(S)
    near = lambda k: min(ks, key=lambda j: abs(j - k))
    pre = [k for k in ks if k_contact - 7 <= k < k_contact]
    back = min(pre, key=lambda k: S[k]['knee']) if pre else near(k_contact - 3)
    contact = near(k_contact)
    plant_k = min([k for k in ks if k_contact - 3 <= k <= k_contact] or [contact], key=lambda k: S[k]['plant'])
    phases = [('ריצת הכנה', near(k_contact - 15)), ('הצעד האחרון', near(k_contact - 8)), ('הנפה לאחור', back),
              ('מגע בכדור', contact), ('המשך התנועה', near(k_contact + 6))]
    out = dict(kick=kick, series=series, phases=phases, good=good, H=Hs, ids=(H_, K_, A_, pH, pK, pA),
               back_knee=S[back]['knee'], contact_knee=S[contact]['knee'], plant_knee=S[plant_k]['plant_knee'],
               lean=float(np.mean([S[k]['lean'] for k in ks if k_contact - 4 <= k <= k_contact] or [0])),
               plant_dist=S[plant_k]['plant'])
    # knee extension speed into the kick (deg/s) from the backswing to contact
    if contact > back:
        out['knee_speed'] = (S[contact]['knee'] - S[back]['knee']) / ((contact - back) / fps)
    if v_ball:
        out['force'] = m_ball * v_ball / CONTACT_S
        out['foot_speed'] = v_ball / BALL_FOOT
        out['energy'] = 0.5 * m_ball * v_ball ** 2
        out['impulse'] = m_ball * v_ball
    return out


def foot_part(kmh, launch, rpm, side_rpm):
    """Which part of the foot, from what the ball did (the keypoints have no toes or laces)."""
    if kmh >= 60 and side_rpm >= 250:
        return 'החלק הפנימי של גב כף הרגל', 'מכה חזקה עם סיבוב צד: הכדור נפגע מעט מחוץ למרכזו'
    if kmh >= 55 and side_rpm < 250:
        return 'גב כף הרגל (השרוכים)', 'מהירות גבוהה וכמעט בלי סיבוב צד: מכה ישרה דרך מרכז הכדור'
    if side_rpm >= 250 and kmh < 75:
        return 'פנים כף הרגל', 'סיבוב צד חזק: הכדור "מסובב" כמו בבעיטה מסולסלת'
    if kmh < 40:
        return 'פנים כף הרגל (מסירה)', 'מהירות נמוכה: מכה מדויקת ולא חזקה'
    return 'גב כף הרגל', 'מכה חזקה'
