# Fused ball tracker

44111 analysed frames in play (10 fps), 1748 hand-labelled anchor frames.

States: detected 30167, predicted 5350, lost 4236, out 2739, label 1619

| labels | method | ball frames hit | no-ball frames right |
|---|---|---|---|
| all labels (anchored: sanity check) | fused tracker | 1891/1901 (99%) | 76/131 (58%) |
| all labels (anchored: sanity check) | YOLO best box | 1234/1901 (65%) | 74/131 (56%) |
| all labels (anchored: sanity check) | ball network run1 | 1738/1901 (91%) | 83/131 (63%) |

Ball frames by tracker state: label/hit 1890, label/wrong 4, out/miss 5, predicted/hit 1, predicted/wrong 1
