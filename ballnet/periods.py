"""When the match is actually played (seconds of video).  Everything outside is left out of training, labelling and
the network's output: the line-up and warm-up before the kick-off, half time, and after the final whistle.  In those
times the scene is different (people walking all over the pitch, warm-up balls) and there is no game ball.

Checked by eye on the video: kick-off at about 1:30, second half from 1:01:30, players leave the pitch at about 1:54:10.
"""
PLAY = ((90.0, 2910.0), (3690.0, 6850.0))


def in_play(t):
    return any(a <= t <= b for a, b in PLAY)
