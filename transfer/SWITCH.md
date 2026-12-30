# Changing which images compete

**Sharp coverage tradeoff.** [The re-pairing proof](FRONTIER.md) shows that matching summaries reaches the largest possible mass at chance for the entire restricted observer class, including designs that mix unequal summaries. This extension is post hoc.

**Falsification check.** A [two-command pixel rule](SHORTCUT.md) beats both frozen systems across every maximum common design on both panels. Holding both flags fixed within the matched test reduces common coverage below 5%. This check arose after both panels were exposed.

Technical evidence index for the local evaluation. The original [two primary comparisons](CONFIRM.md) used all ten candidates and 128 scenes. The experiments below ask different questions of those same cases. A separate 128-scene development replication followed a [fixed local protocol](REPLICA.md). All model predictions precede presentation of any answer choices. The first panel informed the hypotheses, the exact solver design and the pixel controls. The locked comparisons and pilot-fitted baseline used no second-panel tuning. The later radius rule, matching refinements and coverage curve were designed after both panels were exposed. The requester authorized autonomous follow-up work. No new public registration or separate human review of the follow-up.

## The same observations support two different tests

Each query is a scene and one of ten plans. Pair it with another query from that same scene. Show the two full RGB targets in random order, with no index, plan labels or multiplicity information, and ask for the target of a randomly chosen one of the plans. Compute both orientations by comparing each prediction's distance to its true and competing image separately. No new images are generated to serve as distractors. The model does not get the other command. The score counts individual correct choices. See [one-panel pairing proof](PAIRING.md) for the distinct two-query assignment diagnostic.

- M pairs two plans with the same **isolated rendering** of the pusher and different isolated T renderings. The candidates shown are the original composites. See ablation/ for the decomposition and different isolated-target experiments.
- X pairs plans with opposite final pulse bits. Every such pair differs in both isolated images on these two panels. All eligible choices have distinct full RGB and no distance ties.
- Match the weight of each query exactly across M and X. Give it at most one unit before normalizing in either. Each pair is weighted symmetrically. Hence the weighted distributions of the scene, plan, correct target, predicted vector and wrong target individually are all identical between the tests for a given design. Their joint distributions can change. Maximize the total common mass first and report exact extrema over all fractional designs attaining it. No fixed rule for tie-breaking between optima. Different extrema need not be simultaneous.

**Information effect.** Consider an oracle restricted to the scene, the unordered candidate images and the final action bit. On M both queries share these inputs and the correct answer differs. A decision always choosing one of the images has accuracy exactly one half. On X, the same restricted observer can achieve 100% by lookup because the final bit is a function of scene and RGB class in these panels. It can match the query bit to exactly one of the two images. This is an empirical finite-table ceiling. On M, knowing the entire plan also permits a perfect lookup. The information price of omitting the earlier commands is therefore 50 points in M and zero in X despite matching every per-query weight. Neither lookup was supplied to the tested predictors.

**What this establishes.** Under this view and these distributions the test itself determines whether the earlier plan is necessary for a perfect score. A frozen model with five commands may fail for reasons unrelated to missing information. The switch cannot identify which pixels caused an error, how much a network internally represents, or how a model would perform in open-loop generation or planning.

## Evidence map

A denotes the official LeWM PushT checkpoint. B denotes the separately trained torch-world checkpoint. Each uses its own latent distance and the same RGB correctness rule. Entries are sharp bounds in percentage points on the two fixed panels. An independent integer assignment routine reproduces the LP bounds for the nine model contrasts.

| Quantity | First 128 | Next 128 |
|---|---:|---:|
| Common mass / 1280, contributing scenes | 240, 51 | 276, 58 |
| A gain from M to X | +15.00 to +33.33 | +14.49 to +36.59 |
| B gain from M to X | +29.17 to +41.67 | +28.62 to +41.30 |
| A minus B on M | −5.00 to +6.67 | −6.52 to +9.06 |
| A minus B on X | −18.75 to −1.67 | −19.20 to +2.54 |
| Change in A minus B | −25.00 to +2.50 | −26.45 to +5.80 |
| Pixel rule minus B on M | +0.42 to +38.75 | +2.17 to +43.12 |
| Pixel rule minus B on X | −59.58 to −15.83 | −55.80 to −13.41 |

See visual/switch.csv, replication/switch.csv, switch_scenes.csv and the paired primal and dual data in each switch.json. The positive minimum gains repeated. Neither system's gain is uniformly the larger. On X the first panel always favored B. **This ordering did not persist for every admissible second-panel design.** The two pretrained systems have no replicated robust reversal. The fixed simple pixel rule versus B does reverse across all admitted joint maximum-mass designs in both panels. This comparison is between complete decision systems. Only B is a learned latent world model.

**Coverage.** Symmetric M pairings within each final bit have maximal masses m₀,m₁. The maximum joint mass per scene is 2 min(m₀,m₁). Necessity follows from equal masses on either side of X. Attain it by scaling an optimal M design on the heavier side down to the smaller side and coupling the two resulting exposure vectors across bits. Every cross edge is allowed here. A scene with either maximum zero contributes no weight. Both maxima can be computed by summing min(n,2(n−m)) over isolated-pusher classes, using T as label. The [generic solver](utility/README.md) requires no complete bipartite assumption. Duplicate items in two layers, tie the residual capacities of the copies via a single slack edge and symmetrize a supported assignment. The code independently verifies integer dual prices. The research LP uses nonnegative pair weights per test, common incidence equalities, unit caps and the fixed total mass. Dual upper bounds and primal values agree exactly after rational reconstruction for all 18 contrasts in each scene.

**Final-bit benchmark.** Draw a prediction from a uniformly random plan of the same scene and same final bit. This retains the physical direction and common context but no earlier query-specific bit. Compute expected correctness against the original two candidates. Its M score is 50% by symmetry. On X, A reaches 73.51–74.58% and B 84.10–85.24% in the first panel, then 74.67–76.21% and 82.70–83.39% in the second. It can retain a large score and model difference without the earlier actions. A dataset of such pairs alone would offer little evidence that matching earlier steps was necessary.

## Is the matched comparison solvable from pixels?

In each full candidate take the centroid of the two exact slate colors (119,136,153) and (143,163,184) and project it on the known direction of travel. For each plan, estimate the sign of its mean difference from other plans sharing its last bit, using only the original 24 pilot scenes. Choose the larger of the two candidate projections for a positive sign and the smaller otherwise. The ten signs in combination order are **− − + − + − − − − +**. The common origin used in the implementation cancels. This baseline is a hand-designed, action-conditioned two-choice rule. It uses both candidate images in the decision. It has no simulator at inference, receives no alternative plan and does not predict a latent rollout. The broader six-feature pilot rule is retained in visual/controls.csv. The simpler rule was selected for replication after seeing both on the first panel.

| Maximum M coverage without X constraints | First 128 | Next 128 |
|---|---:|---:|
| Eligible pairs, contributing scenes | 860, 125 | 916, 125 |
| Query mass out of 1280 | 546 | 578 |
| A accuracy | 47.44–51.28% | 46.71–52.42% |
| B accuracy | 47.25–50.18% | 47.23–50.35% |
| Pixel rule | 66.12–72.16% | 66.09–73.18% |
| Smallest pixel advantage over A / B | 15.02 / 16.12 points | 14.36 / 15.74 points |

See visual/controls.csv, balanced/pairing.csv and replication/pairs.json. The first-panel two-query counts on all 860 eligible pairs are 43 both right, 51 both wrong and 766 same choice for A. B gives 31, 48 and 781. See balanced/matched.csv. The model can give different distances to both candidates and still choose the same one twice. The pilot-fitted rule demonstrates usable signal with these decision inputs. Its color thresholds and directional template are specific to this renderer.

**Stress test.** Deleting a pilot scene and refitting changes a sign in nine of 24 cases. The pixel rule retains a positive guaranteed advantage over both models on full M under all 24 deletions on both panels. The more specific advantage over B on the smaller common-M test is fragile. Four deletions allow it to reverse on the first panel. See visual/deletion.csv and visual/switch_deletion.csv. In the first panel the median T displacement between eligible M images is just 0.046 units on a 512-unit canvas, and the median rotation is 0.030°. The 70-pixel median difference is at 224 by 224. The 3,096 pairs differing in both components have median displacement 5.93 and median 865.5 changed pixels. This latter group includes the 3,072 opposite-bit pairs. X and M change physical separation as well as the visible cue. No conclusion about downstream control follows from resolving tiny raster changes.

## Scope of originality and checks

The finite Bayes ceiling, pairing, fractional weights and optimization over assignments have close antecedents in [the priority review](PRIOR.md). The specific contribution under evaluation is a controlled world-model comparison with the same exposure to every query and image, exact sensitivity over all coverage-maximizing designs, and a falsifiable check using a fitted shortcut. There is no universal novelty or venue outcome claim.

Use **python -B replay.py** from this folder for offline verification including both solvers, the stored distances and additional sensitivities. Use the standard-library **utility/fixed_switch.py** on new CSV files. [Source and replay details](SOURCES.md) give the optional raw paths. The research replication code is locked verbatim. Its internal switch routine assumes positive total common mass, and it only rejects ties on eligible contributing comparisons. The external verifier checks all edges, hashes and per-scene masses. Both panels satisfy the assumptions. Use the generic utility, which returns undefined for zero mass, for arbitrary benchmarks. Exactness is conditional on recorded numeric arrays, not on implementations of floating-point dynamics.
