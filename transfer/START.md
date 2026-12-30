# Where to start

Research evidence only. No public submission or human scientific verification is claimed. All tables are fixed. The two experimental locks are separate from every later post hoc challenge.

- [The sharp coverage result](FRONTIER.md) gives an exact answer for an entire class of observers. It asks what happens when more controls make fewer trials usable.
- [The exposure switch](SWITCH.md) reports what changes when every query and image keeps its individual frequency across two tests. Read [the shortcut challenge](SHORTCUT.md) with it.
- [The ten-way comparison](README.md) is the narrower mean-replacement question the requester approved before the initial 128-scene run.
- [Original sources and weight replay](SOURCES.md) describe optional reconstruction. [Prior art](PRIOR.md) explains why the general ingredients are familiar.

## Offline verification

Use Python 3.12 with NumPy and assertions enabled in this directory. Run **python -B replay.py**. It checks both assignment and linear programming certificates, the two separate panels, earlier controls, shorter views and the coverage curves. No network or model calls.

The independent program **python -B direct.py** additionally requires SciPy. It directly optimizes Bayes error over observable cells. No matching objective or production solver is imported. It checks the exact dual and primal inequalities at the supporting lines and interior examples. The same envelopes can be obtained without SciPy by running **python -B utility/frontier.py visual/first_two.csv** and then supplying visual/second_two.csv.

These curves apply to the finite data with the stated eligibility and equal weights in both orientations. Requiring at most chance for every observer covering a summary is different from making one known rule perform poorly. Maximum common weights at chance are 50 and 60 out of 1280. Pairing only items with equal summaries is one optimal construction. There are others.

## Reuse

Use **python -B utility/fixed_switch.py utility/example.csv --witness pairs.csv** for model comparisons with arbitrary admissible alternatives and exact score bounds. See [the solver guide](utility/README.md). Give each item a stable identifier, withhold order and pair metadata from the decision process and measure coverage against the full original test including items that cannot be paired. Choose a new experiment's restrictions and readout before examining scores. A candidate-aware classifier and a world model are different decision systems.
