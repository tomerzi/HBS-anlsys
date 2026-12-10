# Fused ball tracker

59219 analysed frames in play (10 fps), 1748 hand-labelled anchor frames.

States: detected 33337, out 10226, predicted 7286, lost 5083, held 1668, label 1619

Implausible steps (> 150 px in 0.1 s after camera compensation, no hand label involved): 5

| labels | method | ball frames hit | no-ball frames right |
|---|---|---|---|
| all labels (anchored: sanity check) | fused tracker | 1890/1901 (99%) | 106/131 (81%) |
| all labels (anchored: sanity check) | YOLO best box | 1234/1901 (65%) | 74/131 (56%) |
| all labels (anchored: sanity check) | ball network run1 | 1738/1901 (91%) | 83/131 (63%) |

Ball frames by tracker state: label/hit 1890, label/wrong 4, out/miss 7
