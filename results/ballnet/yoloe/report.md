# YOLOE (free, local open-vocabulary detector, prompt "soccer ball") as a second ball detector

Ultralytics' hosted VLM needs a Platform API key (not available in this session), and Hugging Face models
(Florence-2, Moondream) are blocked by the session's network; YOLOE-11L runs locally (~6 s/frame on CPU).

On 164 labelled frames (`eval_boxes.csv`; a box counts within 18 px of the label):

| frames | n | YOLOE top box at the ball | any YOLOE box at the ball | ... with conf >= 0.3 | wrong boxes >= 0.3 |
|---|---|---|---|---|---|
| YOLO (model A) missed | 105 | 19 | 44 | 25 | 57 |
| YOLO hit | 59 | 40 | 48 | 34 | 8 |

As extra tracker candidates (`fuse_track.py --vlm boxes.csv`, YOLOE run on +-0.5 s around every held-out
label the tracker missed): held-out review 539/555, validation 223/233 - the same with and without YOLOE.
Where it saw the ball the tracker either had it already, or had the ball "out" (out-of-play rules decide).
The real gain in this round came from the tracker: a search window that grows with the ball's speed
(review 95% -> 97%, validation 94% -> 96%).
