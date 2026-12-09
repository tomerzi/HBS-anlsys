# Fused ball tracker (held-out labels only)

44111 analysed frames in play (10 fps), 954 hand-labelled anchor frames.

States: detected 23254, out 9094, predicted 5378, lost 4403, held 1100, label 882

Implausible steps (> 150 px in 0.1 s after camera compensation, no hand label involved): 27

| labels | method | ball frames hit | no-ball frames right |
|---|---|---|---|
| ball_review (never anchored) | fused tracker | 491/555 (88%) | 8/38 (21%) |
| ball_review (never anchored) | YOLO best box | 432/555 (78%) | 11/38 (29%) |
| ball_review (never anchored) | ball network run1 | 459/555 (83%) | 7/38 (18%) |
| validation blocks | fused tracker | 207/233 (89%) | 12/12 (100%) |
| validation blocks | YOLO best box | 177/233 (76%) | 12/12 (100%) |
| validation blocks | ball network run1 | 205/233 (88%) | 11/12 (92%) |

Ball frames by tracker state: detected/hit 640, detected/wrong 1, held/hit 2, lost/miss 19, out/miss 14, predicted/hit 56, predicted/wrong 56
