"""Every ball position a person labelled or approved by hand, in one list.

Sources (all in 1920x1080 video pixels, frame = round(t * 29.97)):
  truth   results/ball_models/ball_truth_labels.csv  funnel review rounds 1-3: ok / cand / point = ball at x, y;
                                                     none = no game ball in the frame
  seq     results/ball_models/ball_seq_labels.csv    sequence labelling (round 4+): ok / point = ball at x, y;
                                                     none / out = no game ball
  review  ball_review/ball_review_labels.csv         "correct / wrong" on the tracker's circle (65 red attacks):
                                                     correct + circle = ball at x, y; correct + no circle = no ball;
                                                     wrong = the ball is NOT at x, y (true place unknown)

Kinds: 'ball' (x, y = where the ball is), 'none' (no game ball visible), 'not_here' (x, y = where it is NOT).
The first two sources were used to train the network (except the validation blocks, see data.is_val); the review
labels were made later on another branch and the network has never seen them.
"""
import csv
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
FPS = 30000 / 1001
PATHS = {
    'truth': os.path.join(ROOT, 'results', 'ball_models', 'ball_truth_labels.csv'),
    'seq': os.path.join(ROOT, 'results', 'ball_models', 'ball_seq_labels.csv'),
    'review': os.path.join(ROOT, 'ball_review', 'ball_review_labels.csv'),
}


def _f(v):
    return float(v) if v not in (None, '') else None


def load_labels(sources=('truth', 'seq', 'review'), skip_uncertain=True):
    """[dict(src, frame, t, kind, x, y, extra)] - one row per labelled frame and source.
    skip_uncertain: drop review rows within 3 frames of a correct/wrong switch (marked while the video played)."""
    out = []
    if 'truth' in sources and os.path.exists(PATHS['truth']):
        for r in csv.DictReader(open(PATHS['truth'])):
            v = r['verdict']
            if not r['frame'] or v == 'skip':
                continue
            if v == 'none':
                out.append(dict(src='truth', frame=int(r['frame']), t=float(r['t']), kind='none', x=None, y=None, extra=''))
            elif v in ('ok', 'cand', 'point') and r['x']:
                out.append(dict(src='truth', frame=int(r['frame']), t=float(r['t']), kind='ball',
                                x=float(r['x']), y=float(r['y']), extra=''))
    if 'seq' in sources and os.path.exists(PATHS['seq']):
        for r in csv.DictReader(open(PATHS['seq'])):
            v = r['verdict']
            if v in ('none', 'out'):
                out.append(dict(src='seq', frame=int(r['frame']), t=float(r['t']), kind='none', x=None, y=None, extra=''))
            elif v in ('ok', 'point') and r['x']:
                out.append(dict(src='seq', frame=int(r['frame']), t=float(r['t']), kind='ball',
                                x=float(r['x']), y=float(r['y']), extra=r.get('height', '')))
    if 'review' in sources and os.path.exists(PATHS['review']):
        for r in csv.DictReader(open(PATHS['review'])):
            if skip_uncertain and r['near_verdict_change'] == '1':
                continue
            kind = {'ball_at_xy': 'ball', 'no_ball_visible': 'none'}.get(r['truth'], 'not_here')
            x, y = _f(r['x']), _f(r['y'])
            if kind == 'not_here' and x is None:
                continue                      # tracker said "no ball" and was wrong: the ball is somewhere, unknown
            out.append(dict(src='review', frame=int(r['video_frame']), t=float(r['t']), kind=kind, x=x, y=y,
                            extra=f"{r['tracker']}:{r['tracker_state']}:{r['verdict']}"))
    return out
