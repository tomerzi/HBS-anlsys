# Fused ball tracker

44111 analysed frames in play (10 fps), 1748 hand-labelled anchor frames.

States: detected 22652, out 9179, predicted 5256, lost 4327, label 1619, held 1078

Implausible steps (> 150 px in 0.1 s after camera compensation, no hand label involved): 25

| labels | method | ball frames hit | no-ball frames right |
|---|---|---|---|
| all labels (anchored: sanity check) | fused tracker | 1890/1901 (99%) | 115/131 (88%) |
| all labels (anchored: sanity check) | YOLO best box | 1234/1901 (65%) | 74/131 (56%) |
| all labels (anchored: sanity check) | ball network run1 | 1738/1901 (91%) | 83/131 (63%) |

Ball frames by tracker state: label/hit 1890, label/wrong 4, out/miss 7
