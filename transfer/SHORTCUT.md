# A two-command rule and the cost of excluding it

**Sharp coverage tradeoff.** [The re-pairing proof](FRONTIER.md) shows that matching summaries reaches the largest possible mass at chance for the entire restricted observer class, including designs that mix unequal summaries. This extension is post hoc.

**Post hoc falsification on both panels.** These diagnostics were designed after both 128-scene runs. They do not inherit either lock. Their purpose is to challenge the interpretation of the earlier model comparisons. The [fixed-exposure experiment](SWITCH.md) found large score changes when only the competing image changed. The construction below shows how a simple observer can exploit that difference.

## An explicit observer

Use only the first context frame, the two candidate images and two flags indicating pulses in the last two slots. Find the center of the blue pixels in the first frame (blue minus red above 100). For each candidate, take the mean coordinates of the two exact slate colors given in SWITCH.md. Measure the Euclidean distance R of that center from the original blue center. All distances are in 224 by 224 pixel coordinates. See **radial.choose** for a stand-alone decision function. It uses no fitted parameters, simulator state, scene ID, competing command, heading or test flag. The features and cutoff were selected with exposed outcomes.

- If the two distances differ by more than one pixel, select the farther candidate for a final idle and the closer candidate for a final pulse.
- Otherwise select the farther one only for two final pulses and the closer one in all other cases.

The radius is also the norm of the first two centroid coordinates in the orthonormal local frame saved in visual/features.npy and replication/features.npy (columns 1 and 2 after area). This identity enables an offline check without a simulator. No direction input is required by the rule.

| Quantity | First panel | Second panel |
|---|---:|---:|
| Largest absolute difference on M | 0.60431 px | 0.84386 px |
| Smallest distance for idle minus pulse on X | 1.36543 px | 1.31884 px |
| M accuracy at maximum common mass | 67.50–68.75% | 69.57–70.65% |
| X accuracy, every possible pair | 100% | 100% |
| Minimum M advantage over A / B | 12.92 / 15.83 points | 14.49 / 17.75 points |
| Minimum X advantage over A / B | 20.42 / 11.25 points | 17.03 / 11.96 points |

Each X pair admits a perfect response with a **single** query-specific bit. Always pick the farther candidate for a final idle and the closer one for a pulse. This gets 6,144 of 6,144 decisions on each X panel. On M, the final bit agrees within a pair, forcing exactly half for this one-bit observer. The two-bit rule above additionally exploits M pairs. It beats both pretrained systems for every allowed maximum-common-mass design on each panel. The fitted pilot control still satisfies the reversal reported in SWITCH.md. A better response on X eliminates its loss to B. Ranking conclusions depend on the competing systems as well as on the pairing policy.

**Why this works here.** The visual separation of the candidate pairs has disjoint support. On the first panel M changes 13–373 canvas pixels at 224 resolution, X changes 718–992. On the second these ranges are 7–383 and 734–977. Even within each contributing scene, the smallest X change exceeds the largest M change by at least 440 and 444 pixels respectively. There is no way to equalize this distance on the current support. The experiment identifies a change due to the alternative selection policy, with no separate identification of visual difficulty, last-bit cues or an internal representation.

## Restrict one further bit

Keep M and require the same penultimate flag as well. This fixes both of the query-specific flags available to the rule. Its answer is the same for either orientation, which gives exactly 50%. The following table counts query weight before normalization, out of 1,280 per panel. For each row compute M alone, then require the same query exposure in X. Each original query has unit capacity. More stringent matching changes which cases qualify.

| Matched within M | First M | First common | Next M | Next common |
|---|---:|---:|---:|---:|
| Pusher and last flag | 546 | 240 | 578 | 276 |
| Pusher and last two | 249 | 50 | 283 | 60 |
| Pusher and last three | 132 | 20 | 154 | 16 |
| Pusher and last four | 0 | 0 | 0 | 0 |

The last four bits identify the first because every plan has exactly two pulses. The two-bit control reduces the common test to 12 and 15 scenes. Relative to the original 1,280 query units, coverage is 3.91% and 4.69%. At those maxima A gains 18–29 and 16.67–38.33 points on X, B gains 24–32 and 30.83–43.33. Narrow overlap limits inference about other cases. No conclusion that earlier actions are useless follows. Report the whole curve when assessing a restriction, including rules that leave no evaluable cases.

## Exposure history and sensitivity

The investigation moved from a direction-dependent projected centroid, through a one-pixel split based on projected distance and the penultimate pulse, to the radius rule. Both panels were already inspected. The projection check appears in visual/bit.csv. The stricter tests explore every subset of the five flags. In visual/views32.csv each one in the observed field marks a slot held fixed within M. T_oracle is the T-label lookup count conditional on scene, pusher class and those flags in the complete ten-way task, not the two-choice ceiling. The remaining columns describe full M, with the two common columns recording the additional X constraint. Zero coverage produces undefined accuracy. See visual/radial_ranges.csv, visual/radial_switch.csv (A columns denote the radius rule, B columns the named competitor), visual/strict.csv and replication/scales.csv.

As an additional sensitivity check, drop one evaluation scene at a time and recompute the sharp minimum of the original pilot control minus B on common M. Eleven of 128 first-panel deletions remove the strictly positive margin. None of the 128 second-panel deletions do. See visual/delete_scene.csv. The leave-one-pilot-scene sensitivity is separate.

## Reproduction

Run **python -B replay.py** for offline verification. The command checks all new bounds including the independent assignment and flow methods for the original comparison. The image-level tests here used the additional commands below in the original simulator environment. Use new empty output directories. The first regenerates both panels' color sums. The second regenerates the second panel's complete pair separation table. The first panel's equivalent is generated by visualprobe.py. These commands replay existing observations only.

    python -B bitcontrol.py --generate --out DIR1
    python -B scales.py --generate --out DIR2
    python -B radial.py --out DIR3

For an unrelated test, define the view first, choose admissible pairs without reference to performance and run [the utility](utility/README.md). Do not transfer the one-pixel threshold without independent testing.
