# Fused ball tracker (held-out labels only)

44111 analysed frames in play (10 fps), 954 hand-labelled anchor frames.

States: detected 24366, out 8690, predicted 5328, lost 3462, held 1383, label 882

Implausible steps (> 150 px in 0.1 s after camera compensation, no hand label involved): 0

| labels | method | ball frames hit | no-ball frames right |
|---|---|---|---|
| ball_review (never anchored) | fused tracker | 527/555 (95%) | 7/38 (18%) |
| ball_review (never anchored) | YOLO best box | 432/555 (78%) | 11/38 (29%) |
| ball_review (never anchored) | ball network run1 | 459/555 (83%) | 7/38 (18%) |
| validation blocks | fused tracker | 219/233 (94%) | 12/12 (100%) |
| validation blocks | YOLO best box | 177/233 (76%) | 12/12 (100%) |
| validation blocks | ball network run1 | 205/233 (88%) | 11/12 (92%) |

Ball frames by tracker state: detected/hit 670, detected/wrong 1, held/hit 2, lost/miss 2, out/miss 14, predicted/hit 74, predicted/wrong 25
