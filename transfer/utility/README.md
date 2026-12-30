# Switch the distractor at fixed exposure

Use this when changing which answers compete could change a two-choice score. Two tests M (within) and X (cross) may allow different pairs. Each item can contribute at most one unit, and its contribution must be identical in M and X. The tool maximizes common query mass, then finds the sharp range of each score and paired contrast at that mass. These ranges describe feasible designs on the input panel. They carry no sampling uncertainty estimate.

## Run

Python 3.10+ suffices for the CSV tool and tests. Run from this directory.

```sh
python fixed_switch.py example.csv --witness pairs.csv
python -B test_fixed_switch.py
```

Use exactly the header `scene,test,i,j,A,B`. Each row permits an unordered pair in M or X. IDs are local to a scene. Supply both models' **mean scores across the two equally likely query directions**, as integers, decimals or fractions. Omit forbidden pairs. Loops and repeated pairs within a test are errors. Items without any permitted edge have zero exposure and need no rows. Only scenes represented in the CSV count toward the reported input scene count.

The example keeps two units of mass. A can score 1/4 to 3/4 in M and 1/2 to 1 in X. It gains **exactly 1/4**. The two tests must use the same proportions of b and c, so subtracting separately optimized endpoints would give impossible gains.

The summary CSV goes to standard output. `scenes` counts scenes with positive common mass. Divide the reported mass by the original number of items, including isolated items, for coverage. A zero total yields undefined scores. Gains are X minus M, gaps are A minus B, and gap change is the X gap minus the M gap. Each endpoint has its own design. The optional new witness CSV gives positive undirected pair weights for each metric and bound. For one endpoint and test, sample a pair proportional to weight and flip a fair coin for its query. These score-selected extremes are sensitivity checks.

## Replay a saved PushT panel

Install NumPy for this adapter. Supply matching files from one panel in the same scene order. Example with `transfer` relative to the current directory, adjusting paths as needed.

```sh
python fixed_switch.py --pusht transfer/ablation/results/scenes.csv transfer/ordered_d.npz --verify transfer/visual/switch.csv
python fixed_switch.py --pusht other/scenes.csv other/ordered_d.npz
```

The adapter uses zero-based consecutive scenes, ten-character `agent_labels`, `T_labels` and `rgb_labels`, and distance arrays `push` (A) and `latent` (B) indexed by scene, query and candidate. Plan order is lexicographic over pairs of pulse positions among five. M holds the pusher label fixed and changes T. X changes the final bit. The adapter checks that X changes both labels, that permitted pairs have different RGB answers, and that comparisons have no distance ties. The files must correspond by construction, since the distance arrays carry no scene IDs. Verification checks the nine model rows including both endpoints, counts and mass. On the original 128-scene panel, 51 scenes contribute 240 query units per test.

## Why assignment is exact

1. For each scene, create M and X copies of every item. Place allowed edges inside their respective layers. Join each item only to its own other copy with a slack edge. For common item exposure dᵢ, put 1 − dᵢ on its slack edge. This makes every weighted degree one. Conversely, degree one forces both copies to have the same non-slack exposure.
2. The symmetric weighted adjacency matrix is doubly stochastic. On the same permitted support, any doubly stochastic matrix can be averaged with its transpose to recover a feasible symmetric matrix. This preserves every symmetric linear objective. By the Birkhoff–von Neumann theorem an optimum is attained by symmetrizing a permutation on this support. Each internal directed arc contributes 1/2 to its undirected pair, so every selected arc contributes its pair mean once to the score sum. Each layer has the same number of internal arcs, equal to common query mass.
3. Clear denominators. For each signed objective, subtract its largest allowed internal coefficient from all internal arc costs. For N copies and coefficient span R, a slack cost of 1 + NR dominates all possible differences in internal cost. Minimizing first maximizes mass, then optimizes the signed score at that mass. Integer Hungarian assignments are checked for dual feasibility and tightness on every selected arc. Scene optima add because there are no constraints between scenes. Divide by total common mass for the panel mean.

This allows fractional use and a fair query flip. Requiring disjoint whole pairs, specifying item exposures in advance, or imposing extra constraints across scenes changes the optimization problem.
