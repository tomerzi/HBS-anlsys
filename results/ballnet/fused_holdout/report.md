# Fused ball tracker (held-out labels only)

44111 analysed frames in play (10 fps), 954 hand-labelled anchor frames.

States: detected 30934, predicted 5442, lost 4308, out 2545, label 882

| labels | method | ball frames hit | no-ball frames right |
|---|---|---|---|
| ball_review (never anchored) | fused tracker | 610/674 (91%) | 0/46 (0%) |
| ball_review (never anchored) | YOLO best box | 510/674 (76%) | 14/46 (30%) |
| ball_review (never anchored) | ball network run1 | 576/674 (85%) | 8/46 (17%) |
| validation blocks | fused tracker | 220/233 (94%) | 10/12 (83%) |
| validation blocks | YOLO best box | 177/233 (76%) | 12/12 (100%) |
| validation blocks | ball network run1 | 205/233 (88%) | 11/12 (92%) |

Ball frames by tracker state: detected/hit 667, detected/wrong 29, label/hit 117, label/wrong 2, predicted/hit 46, predicted/wrong 46
