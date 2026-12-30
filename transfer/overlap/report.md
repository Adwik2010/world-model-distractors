# A crossover with exactly the same alternative T

[Local protocol](PROTOCOL.md) · [Lock](LOCK.json) · [Scene audit](results/scenes.csv) · [Scores](results/cells.csv) · [Sensitivity](results/sensitivity.csv)

**The pusher cue became available, yet neither frozen system changed which T it chose on any query.** All 128 new scenes had the required exact object poses and isolated T images. Seven lacked distinct rendered pusher positions. Among the remaining 121, seven exceeded the primary 64-pixel limit. That left 114 scenes and 456 of 1,280 possible query units (35.625%). No model score determined inclusion.

| System | M credit / 456 | X credit / 456 | Improved | Worsened | Unchanged |
|---|---:|---:|---:|---:|---:|
| Official LeWM | 228 | 228 | 0 | 0 | 456 |
| torch-world | 228 | 228 | 0 | 0 | 456 |
| Blue centroid, last bit | 228 | 456 | 456 | 0 | 0 |
| Slate centroid, first bit | 456 | 456 | 0 | 0 | 456 |

The blue rule selected the candidate whose pusher was farther from the initial blue center for a final idle and nearer for a final pulse. Every M comparison tied for this rule and received half credit. The slate rule used the corresponding T centroid and selected farther for a pulse in the first slot, nearer otherwise. There were no other ties. [Query changes](results/transitions.csv) are descriptive additions to the fixed scoring plan.

The primary changed-pixel counts ranged from 750 to 1,030 for M and 807 to 1,090 for X. The increment was 46–64 pixels (median 58), or 4.51–8.00% of the M count. Within each scene the four comparisons had identical T displacement and angular separation. Across scenes those values spanned 7.54–9.25 canvas units and 1.68°–4.86°. The table below gives query mass under separate sensitivity filters applied to all 121 exact rectangles. Every nonempty filter gave the same four systems' accuracy rates as the primary subset. The 100-pixel bin test therefore retains 216 queries across 54 scenes while holding the object poses fixed exactly.

| Filter | Thresholds or widths in changed pixels | Query mass in the same order |
|---|---|---|
| Maximum increment | 0, 32, 48, 56, 64, 80, unlimited | 0, 0, 28, 176, 456, 484, 484 |
| Shared bin from zero | 50, 64, 100, 128, 150, 200 | 0, 40, 216, 240, 288, 364 |

All primary scene-level gains and their model differences were zero. Every resample therefore gave zero. The planned percentile intervals [0, 0] cannot rule out rare changes in other scenes. A post hoc check counts a scene once if either model changes any query's credit. For independent draws conditional on eligibility, zero such scenes in 114 gives a one-sided 95% binomial upper limit of 1 − 0.05^(1/114) = 2.59% on that event probability. This also bounds each model's absolute expected gain by 2.59 percentage points under the same sampling assumption.

### Post hoc checks

The [additional diagnostics](results/diagnostics.csv) show that each model's wrong-minus-correct squared-distance margin changed on all 456 queries. Both always preferred the T associated with a later first pulse, slot 2, in M and X. The channel check also found exact agreement between the composite and the relevant isolated RGB values at all changed locations in each of the 121 exact rectangles.

We then paired the two candidates within each row below. The correct image stays fixed and the alternative now differs only in the pusher. Both models scored near half. Counts of both, one and neither correct refer to the two orientations of each of the 228 pairs. There were no ties. These descriptive percentile intervals use the same scene bootstrap as the primary result.

| System | Credit | Accuracy | 95% interval | Both | One | Neither |
|---|---:|---:|---:|---:|---:|---:|
| Official LeWM | 234/456 | 51.32% | 50.22–52.63% | 6 | 222 | 0 |
| torch-world | 232/456 | 50.88% | 50.00–51.97% | 4 | 224 | 0 |

## How to hold both object poses fixed

A coasting T can keep moving after the first pulse while the second changes the pusher without catching the T. Take one pulse in slot 1 or 2, and another in slot 4 or 5. Of the ten schedules, this gives a rectangle of four actual outcomes.

| First pulse | Second in slot 4 | Second in slot 5 |
|---|---|---|
| Slot 1 | 10010 | 10001 |
| Slot 2 | 01010 | 01001 |

Each query keeps its command, prediction and correct composite image. In M use the other row in the same column as the alternative. In X use the other row in the other column. Each of the four queries contributes one unit in each test. Each image is also used as an alternative once in each. No new distractors are drawn or composited. The isolated images serve only to audit the construction. Predictions use all ten ordered schedules without alternatives, IDs or competing commands as inputs.

Require the two T poses in each row to agree exactly in recorded position and angle, with identical isolated T images. Require two distinct T images across rows, two distinct pusher images across columns and constant pusher image within a column. This fixes the **entire wrong T** for each query. M also holds the last three bits constant within each pair. Hence an observer given just those three flags, scene and unordered candidates has exactly 50% accuracy by symmetry on M. The final bit suffices for a lookup on X. The first bit suffices for a lookup on both. These are finite support statements.

On admitted scenes, let T and P be the binary change masks for the isolated object and pusher. Pixel-level checks require disjoint masks, the full M mask equal to T, and the full X mask equal to their union. Changing the wrong candidate alone must flip exactly P. The count difference is therefore the positive size of P. Exact equality of the two counts would force a visually identical pusher and is impossible under these checks. The primary estimate bounds this difference by 64 changed locations and 10% of the M count. The narrower bin comparisons are separate sensitivity analyses. They preserve the same exact object pair. Any scorer that uses only the isolated T for candidate encoding would assign exactly the same distances in both tests for a given prediction.

## Dynamics and scope

The original simulator damps away block velocity and controls the pusher with a proportional–derivative rule. The modified simulator sets Pymunk space damping to 0.1 per second after reset. A kinematic servo uses the mean of the current and immediately preceding 10 ms command, scaled by 400. It operates through both history blocks and the future. The response to a pulse of length 0.5 is 19 canvas units during that slot and one more unit at the next substep. Quantization may hide the difference, which disqualifies that rectangle. History, initial positions and contact offsets, T angle, obliquity, ten equal-budget schedules, collision shapes and the original rendering follow the existing generator. Direction varies across scenes. Contact time changes with the first pulse. No scene is replaced.

This is a stress test under a changed simulator law. The contrast concerns changing only the wrong image's pusher at evaluation. It cannot identify a network's internal representation, planning quality or equal perceptual difficulty. The first pulse and final pulse resolve different components on this subset, so success need not require processing the whole plan. The maximal possible mass for this particular four-query construction is 512 of 1,280. No optimality is claimed over other designs.

## Development history

The dynamics and thresholds were informed by small unscored pilots. On the first eight scenes from seed 7001, a search over possible four-query pairings found no shared 100-pixel, 1-unit, 0.5-degree cell with zero damping, 0.000001 damping or 0.001 damping. It found four contributing scenes at 0.01 and three at 0.1. A smaller actuator lag at 0.01 also gave three. The first search did not require exact T equality. On twelve scenes from seed 7002, the fixed rectangle above yielded 11 exact object comparisons at 0.1 and a typical pusher increment near 6%. We also explored 0.01, 0.03 and 0.2 damping, lag weights 0.52 and 0.6, and a gain of 42 instead of 40 displacement units per unit command. In the [final pilot](pilot.csv), seed 7003, 23 of 24 scenes satisfied exact isolation, nine also shared a 100-pixel bin. These pilots used no model outputs. Results on the new panel are conditional on these development choices.

## Replay

Run from the transfer directory. The first command needs NumPy and the supplied files. It checks the locked source hashes, all four selected composite and isolated images per scene, recorded poses and contacts, fixed comparisons, both controls, intervals and sensitivity tables. It conditions on the recorded latent distances. The other two commands regenerate raw evidence and scores into a fresh directory using the original simulator environment and local weights.

    python -B overlap/replay.py
    python -B overlap/generate.py WEIGHTS FRESH_DIR
    python -B overlap/replay.py FRESH_DIR --write

The generation run used CPU, three Torch threads and batches of eight. The local lock covers the protocol, generator, simulator modification and prior transfer lock. The independent NumPy implementation followed the lock. Its extra channels column checks whether RGB values on the two masks agree with the corresponding isolated renderings. This diagnostic does not affect admission. In render.npz the four-image order is 10010, 01010, 10001, 01001. Full ten-way distances and states follow the original combination order. All sensitivity table values are fractions. Each interval is a descriptive paired percentile bootstrap over eligible scenes, using 20,000 draws. Different subsets can contain different scenes.
