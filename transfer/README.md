# Which errors can a benchmark expose?

**Sharp coverage tradeoff.** [The re-pairing proof](FRONTIER.md) shows that matching summaries reaches the largest possible mass at chance for the entire restricted observer class, including designs that mix unequal summaries. This extension is post hoc.

**Falsification check.** A [two-command pixel rule](SHORTCUT.md) beats both frozen systems across every maximum common design on both panels. Holding both flags fixed within the matched test reduces common coverage below 5%. This check arose after both panels were exposed.

Read [the distractor switch and replication](SWITCH.md) first. The following sections cover the first panel, the original confirmation and other environments.

Local AI-generated technical evidence, 29 December 2026. The two comparisons in [the local protocol](CONFIRM.md) are the only primary confirmatory tests. The initial switch analysis was exploratory. The new separate development replication used its own local lock. No manuscript or human checks claimed.

## What changed with frozen checkpoints

A is the [LeWM PushT release](https://huggingface.co/quentinll/lewm-pusht). B is the [torch-world training run](https://huggingface.co/latenthorizon/lewm-pusht-pymunk). They are two fits from one model family. Each sees three RGB frames and their outgoing actions, with five future commands in the last block. It predicts a 192-dimensional vector. We choose the closest actual candidate encoded by the same checkpoint, by mean squared distance. Ten plans per scene share one direction, two 0.5-unit pulses and three idle steps. Each candidate gets credit for any exactly identical RGB target. Commands are equally likely. The bank contains duplicate images. The models have no access to candidate identities during prediction. The score concerns the complete prediction-plus-retrieval system.

**Locked comparison.** After inspecting a 24-scene pilot, the requester approved a 128-scene local protocol and delegated final implementation details. The code and lock were saved in a separate frozen archive before generation. All 128 generated scenes and 1,280 branches entered each comparison. The two-sided bounded-mean intervals cover both effects simultaneously with at least 95% probability under the stated independent generator assumptions. The public weights, near-contact generator and adapters are fixed. The seed was used once for inference and reused only for replay and post hoc diagnostics. No public preregistration or external timestamp.

| System | Original commands | Replace by mean | Gain, points | Individual 97.5% interval | Scenes better / equal / worse |
|---|---:|---:|---:|---:|---:|
| A | 588/1280 | 350/1280 | 18.59 | 12.12 to 24.81 | 84 / 42 / 2 |
| B | 697/1280 | 410/1280 | 22.42 | 15.53 to 29.48 | 94 / 31 / 3 |

Replacing pulses by their mean changes amplitudes. Shuffling the ten predictions uniformly within scene preserves the pulse distribution and gives expected 31.41% and 33.94% compared with 45.94% and 54.45% ordered. **Preserve just the last pulse bit in this shuffle and the expected scores reach 46.21% and 55.15%.** These are averages over permutations including fixed points, with identical targets credited. This is a loss of evidence for earlier steps, not an equivalence test or a neural mechanism claim. The saved mode called last actually ablates visual history while retaining all future commands. On the pilot A and B got 88 and 142 of 240 on timing versus 234 and 240 on simpler direction controls. The controls also change motion, contact, separation and numbers of duplicate images. See PLAN.md, arena/README.md, summaries/paired.csv and summaries/timing.csv. The latter two include every model ablation and auxiliary 5,000-draw percentile intervals using matched whole scenes.

## What a high score could miss

Across these 128 scenes an oracle that sees scene and count but no order gets 621/1280. It must miss 659, because identical inputs map to different labels. Adding the final bit allows 973/1280, leaving 307 unavoidable errors under that restriction. The full-action lookup on this deterministic panel has no conflicts. These limits give no per-error attribution for a model with richer inputs.

If duplicate counts are visible, use the most frequent distinct image for an idle final step and the second most frequent for a pulse. A common tie order per scene gives 795 to 952 hits, with expected 873.8 under uniform tie breaks. This diagnostic was designed after seeing data. The models' MSE rule does not count duplicates. Hiding multiplicities removes the rule. The last bit is constant inside every scene-specific RGB class. Thus holding each scene-class mass fixed leaves this rule's score unchanged for a fixed bank. Any system can get at most the mass of classes it ever answered correctly. The corresponding upper counts are 705 and 773. **Even the least favorable tie order beats both systems for every such reweighting.** See balanced/counts.csv. Independently, a known pusher controller and blue pixel centroids get 892/1280 without solving block dynamics. See [component controls](ablation/README.md) for occlusion and altered-target cautions.

## Redesign under an explicit coverage constraint

[Proof and instructions](PAIRING.md). Compare two distinct candidates. Cap usage of every original query at its original weight before normalization. Maximize retained weight and then compute the sharp ranges over **all** ways to pair at this coverage. Do not use an oracle label lookup for predictions. The table uses single-query retrieval with frozen prediction vectors and both query orientations. Bracketed numbers are ranges of finite scores in percent. These ranges give no sampling uncertainty.

| Pair restriction | Mass used / 1,280 | A range | B range | Gap A minus B, points |
|---|---:|---:|---:|---:|
| Same scene, unequal RGB | 1,144 | 63.11 to 76.14 | 71.07 to 83.48 | −15.56 to −0.09 |
| Same scene and final bit, unequal RGB | 606 | 48.35 to 51.82 | 47.52 to 50.50 | −2.15 to +4.29 |
| Same scene and pusher image, unequal T | 546 | 47.44 to 51.28 | 47.25 to 50.18 | −2.75 to +4.03 |

The last line uses the **same original RGB targets** at scoring time. Three scenes have no qualifying pair. The maximum retained mass is 42.66%. From the 860 eligible pairs without any usage constraint, equally weighting pairs gives 852/1720 and 843/1720. Both observations concern small terminal differences on the same exposed panel. A first-order alternative explanation is that the controlled task has weaker visual signal. The retrieval test cannot distinguish weak encoding from a poor dynamics prediction. A new distribution or a different evaluation resolution can change all these conclusions.

## Does the test still have power elsewhere?

In [Gymnasium Pendulum](pendulum/README.md), one prior position resolves all eight masked velocities on the exact grid. With the plan, a current position allows 1040/2016 quadrant hits, both positions allow 2016. With speed but only action count, prefix and timing sum, the ceiling is 1772/2016. There are exactly 244 conflicting pairs. On their 488 endpoints, four [released neural dynamics models](continuous/README.md) score 113, 260, 212 and 295 in naive, geometric, unstructured and structured order. All have full state and all controls. The last system clears the restricted 244-hit ceiling. On the checkpoint authors' continuous reference, 232 conflicting pairs remain and its score is 437/464. These two 2-second tests share predictions and differ in 810 of 2,016 reference labels. Quadrants, velocity clipping and observation precision matter.

On previously exposed [ContextWorld Action Delay](https://arxiv.org/abs/2612.01530), the unadapted [TwoRoom release](https://huggingface.co/quentinll/lewm-tworooms) gets 1/6 on repeated commands, below the three-frame optimum 11/36. On the auxiliary four-plan task it gets 283/1350 versus a 29/54 ceiling. Repeating the current image gives the same aggregate scores. A no-delay control gets 761/1800 with proxy normalization, 572/1800 with raw commands and 1061/1800 with zero mean and 0.5 standard deviation. These are shifted-input probes. They do not measure training with hidden delays.

## Other evidence and replay

The older timing study shows that combining two summaries can defeat separate controls. A second diagnostic here varies how plans are assigned to scenes without changing the candidate sets. The A minus B gap of −8.52 points can reach +14.80 at half to double uniform probabilities while preserving every scene and plan frequency. Further preserving within-scene target and slot frequencies limits it to −4.00. Dropping the weight bounds in this last problem permits +0.51, but a tie requires a largest-to-smallest density ratio of at least 667/13. That reversal fails in the pilot. All these optimizations use the scores themselves. See couplings/, fairrank.py, breakpoint.py and the transfer notes.

Run **python -B checks.py** here with Python 3.12 and NumPy 2.6.0. This recalculates the claims from saved predictions and proofs, not from model weights. Use **python -B matchtest.py balanced/gym.csv** for a dependency-free example. Locked results appear in confirmed/ and a literal lock in LOCK.json. Run **python -B fetch_weights.py WEIGHTS** only for a public download, then **python -B confirm.py WEIGHTS FRESH_OUTPUT** for a fresh replay of the same inputs. Keep all files byte-exact. See PROVENANCE.md for adapter assumptions and the subdirectory guides for simulator replay.
