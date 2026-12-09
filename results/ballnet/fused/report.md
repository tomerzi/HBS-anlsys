# Fused ball tracker

44111 analysed frames in play (10 fps), 1748 hand-labelled anchor frames.

States: detected 23371, out 9136, predicted 5058, lost 3871, label 1619, held 1056

Implausible steps (> 150 px in 0.1 s after camera compensation, no hand label involved): 10

| labels | method | ball frames hit | no-ball frames right |
|---|---|---|---|
| all labels (anchored: sanity check) | fused tracker | 1890/1901 (99%) | 117/131 (89%) |
| all labels (anchored: sanity check) | YOLO best box | 1234/1901 (65%) | 74/131 (56%) |
| all labels (anchored: sanity check) | ball network run1 | 1738/1901 (91%) | 83/131 (63%) |

Ball frames by tracker state: label/hit 1890, label/wrong 4, out/miss 7
