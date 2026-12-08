# Ball network vs hand labels

weights `results/ballnet/run1/best.pt`, threshold 0.5, hit = within 18 px in 1920x1080.

## Summary
- never trained on (ball_review, made on main): ball frames 576/674 (85%), no-ball frames 8/46 (17%)
- validation blocks (held out in training): ball frames 205/233 (88%), no-ball frames 11/12 (92%)
- training frames (seen in training): ball frames 957/994 (96%), no-ball frames 64/73 (88%)

## By source and split
| group | frames | hit | miss | wrong place | right (no ball) | fooled | unknown |
|---|---|---|---|---|---|---|---|
| review / review (never trained on) | 1068 | 576 | 55 | 81 | 8 | 19 | 329 |
| seq / train | 524 | 488 | 14 | 19 | 3 | 0 | 0 |
| seq / validation | 172 | 152 | 16 | 4 | 0 | 0 | 0 |
| truth / train | 543 | 469 | 2 | 11 | 61 | 0 | 0 |
| truth / validation | 73 | 53 | 5 | 4 | 11 | 0 | 0 |

## By kind (all sources)
| group | frames | hit | miss | wrong place | right (no ball) | fooled | unknown |
|---|---|---|---|---|---|---|---|
| ball | 1901 | 1738 | 92 | 71 | 0 | 0 | 0 |
| none | 131 | 0 | 0 | 48 | 83 | 0 | 0 |
| not_here | 348 | 0 | 0 | 0 | 0 | 19 | 329 |

## Network vs tracker on the review frames
The tracker verdict comes from the label itself (correct / wrong).

| tracker | tracker verdict | network verdict | frames |
|---|---|---|---|
| v1 | correct | hit | 411 |
| v1 | correct | miss | 26 |
| v1 | correct | right | 8 |
| v1 | correct | wrong | 57 |
| v1 | wrong | fooled | 19 |
| v1 | wrong | unknown | 325 |
| v2 | correct | hit | 165 |
| v2 | correct | miss | 29 |
| v2 | correct | wrong | 24 |
| v2 | wrong | unknown | 4 |
