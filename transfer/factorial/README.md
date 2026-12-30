# Changing one rendered component of the wrong answer

This exploratory diagnostic revisits panel 3. Read the [analysis plan](PLAN.md) for selection and scoring. The analysis uses 54 of 128 scenes and four queries per selected scene. The first eligible quartet in each scene determines one common-exposure design. This preserves the rival and true image frequencies between the two unmodified tests in that quartet. Mixing the two rivals' components changes the distribution of rival composites.

| Code | Rival T | Rival disk | Source |
|---|---|---|---|
| MM | M | M | Original M rival |
| MX | M | X | Edited simulator state |
| XM | X | M | Edited simulator state |
| XX | X | X | Original X rival |

The simulator resets to the original start and runs the schedule of the rival that provides the T. For a hybrid rival only the terminal disk position changes. We reindex the disk shape and redraw without another physics step. The generator checks both isolated image layers against their donors byte for byte. Changing disk position can expose or obscure block pixels in the composite. Every prediction uses the true plan and real context. All four comparisons reuse the same true embedding and predicted vector.

For the 216 queries, hit counts in MM, MX, XM, XX order are 108, 140, 163, 168 for checkpoint A and 105, 173, 173, 190 for B. Neither ties. Changing only the M rival's disk yields gains of 14.81 and 31.48 percentage points. With the X block instead, the same change yields 2.31 and 7.87 points. These contrasts can include changes in visibility and visual separation. They cannot be added as independent explanations.

**Post hoc symmetry check.** MX and XM preserve the same hybrid rival multiset relative to each other. In a quartet ordered i, j, k, l, exchanging i with l and j with k swaps the M and X donors. Each MX rival equals the reversed query's XM rival byte for byte. Switching from MX to XM improves 59 decisions and harms 36 for A, a gain of 10.65 points. For B it improves 41 and harms 41. Zero net change therefore coexists with 82 differing choices. Unlike MM versus XX, the hybrid rivals need not themselves be the correct answers for any original query. The symmetry contrast is an additional diagnostic, added after inspection.

Signed penetration depth in simulator units equals the disk radius minus the minimum signed distance from its center to either block polygon. Positive values indicate overlap. The original controller permits penetration during contact. These hybrid composites may be physically impossible. Their results describe changes in the scoring system under a rendering intervention. They do not isolate action understanding or causal behavior of a physically reachable trajectory.

## Replay

Run from `transfer/`. The offline check uses only Python and NumPy. Regeneration requires the original simulator and model dependencies, the pinned weights, and a fresh output directory.

```sh
python -B factorial/replay.py
python -B factorial/generate.py WEIGHTS NEW5
python -B factorial/replay.py NEW5 --write
```

In [distances.npz](results/distances.npz), `ids` gives scene, true schedule, M rival, X rival. `depth` gives penetration in MM, MX, XM, XX order. The `push` and `latent` arrays give the true distance followed by four rival distances in the same order. The [RGB bank](results/images.npz) uses this five-column layout. Distances use float64 arithmetic on frozen float32 embeddings. The generator reuses encoded duplicate images in batches of eight. The offline replay checks original distance agreement, choice signs and quartet selection before recomputing the contrasts. The replay receives saved hybrid renders and distances. Isolated-layer and upstream model verification require regeneration.

[Counts and accuracy](results/scores.csv) · [Paired changes](results/changes.csv) · [Geometry](results/geometry.csv)

