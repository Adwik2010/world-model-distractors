# Does retrieval depend on the T or the blue pusher?

Exploratory controls on the same 128 locked PushT scenes. Each scene has ten equally weighted schedules. All 1,280 branches made contact. The median within-scene maximum separation between T endpoints was 6.18 units on the 512-unit canvas and 2.34° in orientation. The corresponding pusher separation was 5.60 units.

## Reproduce

From `transfer/` in the confirmation environment, put the local runtime on `PYTHONPATH` if needed. Pass the completed directory containing `primary.json`, `scene_hashes.csv` and `confirm.csv`, a fresh output path and the pinned local weights. No downloads or training.

```sh
python -B -m ablation.components LOCKED OUT --weights WEIGHTS
python -B -m ablation.check LOCKED OUT
```

Omit `--weights` to skip model inference and use only the archive. The replay checks the locked source hashes and all 128 original scene digests at seed 2026122907. With weights it also checks all 1,536 archived rows for identical RGB labels, answers, hits and assignment signs. The second script recomputes scores from label strings and splits archived pair diagnostics.

## What changes

At each terminal state, remove only the pusher shape or both T shapes before drawing, without advancing physics. Keep the fixed green goal, walls, renderer and resize. First-occurrence indices identify byte-identical images within each scene. All 485 RGB classes map unambiguously to each isolated component. The 475 T classes and 270 pusher classes are counted across scenes.

* **Coarsening** keeps the archived RGB choice. Count a hit if its isolated component matches the target component. The `lo` and `hi` columns would bound credit for ambiguous RGB choices. Both coincide here.
* **Direct** keeps RGB history and the same predictions and replaces only the candidate bank with isolated images. The frozen encoder and distance rule are unchanged. This is an out-of-distribution target shift. A drop can reflect a mismatch between prediction and candidate appearance.

Each entry shows ordered versus pooled hits out of 1,280, followed by the gain in percentage points.

| Scoring rule | push | latent |
|---|---:|---:|
| Original RGB | 588 vs 350 (+18.59) | 697 vs 410 (+22.42) |
| Coarsen to T | 604 vs 361 (+18.98) | 716 vs 426 (+22.66) |
| Coarsen to pusher | 899 vs 580 (+24.92) | 1,040 vs 608 (+33.75) |
| Direct T | 430 vs 390 (+3.13) | 494 vs 450 (+3.44) |
| Direct pusher | 573 vs 572 (+0.08) | 546 vs 542 (+0.31) |

## Shortcut and pair checks

The controller shortcut integrates only pusher displacement from rest using the known PD law. It adds that displacement to the first RGB frame’s blue centroid and chooses the nearest blue centroid in the full RGB bank. Use pixels with blue minus red above 100 and first-index ties. Terminal states serve only to verify integration. Ordered versus pooled hits were 892 vs 552 on RGB and 914 vs 571 on T. Randomizing the selected branch uniformly among branches with that same isolated pusher image gives 883.17 vs 572.67 expected RGB hits. Occlusion can affect observed blue pixels. A high T score alone cannot show that the predictor models T dynamics.

Of 5,760 within-scene schedule pairs, 1,742 have identical RGB. Among unequal pairs, 860 differ only in isolated T, 54 only in pusher, 3,096 in both and eight in neither. The last eight retain distinct composite images. On the 860 T-only pairs, ordered RGB assignment wins were 404 and 326 for push and latent, against 3,078 and 3,074 on the 3,096 pairs differing in both. Pair counts weight scenes unequally and share endpoints. These are descriptive comparisons.

## Outputs

* `scenes.csv` records component labels, conflicts, pairs, shortcuts, maximum endpoint separations and minimum travel from history. `modal`, `last_bit` and `given_agent` count oracle hits using the most frequent class per scene, per last pulse bit or per isolated pusher class respectively.
* `scores.csv` records answers and hits by scene, checkpoint and mode. Read all ten-digit fields as text. `summary.json` aggregates counts and physical ranges.
* `pairs.csv` splits the original RGB assignment signs by which isolated components differ. A win favors the correct pairing over swapping the two targets. The mean scene win rate includes only scenes with such pairs. This differs from ten-way retrieval.
