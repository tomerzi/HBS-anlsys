# Next ball position from the hand labels only

1626 labelled ball positions; 1111 windows (4 positions -> the next) in 40 runs of consecutive labels (10 fps). Camera motion removed with the per-frame homography.

## 5-fold by run (every window predicted by a model that never saw its run)

| model | result |
|---|---|
| last | median  14.2 px | within 18 px 59.3% | 90th pct   53.1 px |
| velocity | median   3.6 px | within 18 px 93.3% | 90th pct   14.0 px |
| accel | median   3.9 px | within 18 px 86.0% | 90th pct   23.3 px |
| net | median   3.8 px | within 18 px 89.6% | 90th pct   18.4 px |

Without camera compensation (same windows, raw pixels):

| model | result |
|---|---|
| last | median  11.9 px | within 18 px 66.9% | 90th pct   35.1 px |
| velocity | median   3.6 px | within 18 px 93.7% | 90th pct   13.6 px |
| accel | median   3.8 px | within 18 px 86.3% | 90th pct   23.0 px |

## Labels to re-check
13 labels are > 60 px from the predicted position (a hard kick, a deflection, or a labelling slip): `check_labels.csv`.
