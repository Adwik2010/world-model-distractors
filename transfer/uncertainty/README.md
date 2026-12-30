# Pairing choice, sampling uncertainty and attrition

Run from `transfer/` with unmodified input files. The example uses Python 3.10+.
The audit additionally uses NumPy. Neither command loads checkpoints.

```sh
python -B uncertainty/example.py
python -B uncertainty/audit.py
```

The audit checks the shipped tables by default. Pass `--out DIRECTORY` to
write regenerated tables elsewhere, or `--first-two` to omit panel three.
To regenerate the optional physics measurements, use the simulation dependencies
listed in [SOURCES.md](../SOURCES.md) and run
`python -B uncertainty/geometry.py --out geometry_replay.csv`.
Compare the resulting file to `uncertainty/geometry.csv`. Each script accepts
`--root PATH` pointing to `transfer/`.

## Four queries

Each item a, b, c, d has capacity one, a distinct image and a distinct object
label. Assign group and bit 0 to a and b, group and bit 1 to c and d.
M allows same-group different-object edges. X allows opposite-bit edges. One
unit on an undirected edge gives each of its endpoints one unit of exposure.
A row in [four.csv](four.csv) stores average accuracy for each system over
the two possible query directions.

At common mass four, each query must be saturated in both tests. M is forced
to have weights ab = cd = 1. The X degree equations give ac = bd = t,
ad = bc = 1 − t, with 0 ≤ t ≤ 1. A and B score half each on M. In X both
score one on ac and bd, while A scores half and B zero on ad and bc. Thus X
accuracy is (1 + t)/2 for A and t for B. At t = 1/4 these give 5/8 and 1/4.
Subtracting separate bars gives [−1/2, 1], but the feasible gap (1 − t)/2
only spans [0, 1/2]. The tiny solver in [example.py](example.py) enumerates
the two extreme points and compares to the [general solver](../utility/README.md).

## What is optimized in each bootstrap draw?

[bootstrap.csv](bootstrap.csv) has one row per finite-panel endpoint. All gains
are X minus M and all gaps are A minus B, in fractions of one. The two
`estimate` entries for a metric (also given as exact fractions) are its sharp
pairing extrema. Each separately receives a pointwise 95% scene-bootstrap
percentile interval, `lo95` and `hi95`. These are descriptive assessments of
generator variability under independent scene sampling. They do not adjust for
multiple endpoints, prior selection of rules or changes to the simulator.

Resample 128 whole scenes with replacement 10,000 times within each panel,
including all zero-contribution scenes. Keep each repeated copy distinct. Use
the same resamples for the one- and two-flag restrictions and every metric.
A draw with zero total eligible mass has undefined scores and contributes to
`zero_mass` instead of the percentiles. The all-slack design is always feasible.

The following block computation solves the two optimization stages exactly
for every resample. For scene s let k(s) be its maximal mass and n(s) the
extreme correct or contrast numerator at that mass. There are no constraints
linking scenes. With multiplicity c(s), any feasible mass is at most
Σ c(s) k(s), attained by concatenating the scene solutions. Equality requires
every copy to attain its own maximum. The secondary objective then separates
over exactly those solutions, so the optimal numerator is Σ c(s) n(s) for
each endpoint separately. Divide by the newly optimized mass. This reuses
exact integer subproblem values. Averaging scene accuracies or fixing the
original panel denominator would give a different statistic. A fresh solve
of all copied scene subproblems without caching on the first draw of every
panel and restriction checks both optimizations and every endpoint.

## Cost of two-flag control

[image_cells.csv](image_cells.csv) groups items by scene and full RGB class.
Replay requires zero within-cell disagreements in isolated pusher class,
isolated T class and last bit. Disagreements in the two-flag summary are
allowed, since an image can correspond to several command histories.

[vertices.csv](vertices.csv) has exact upper boundary vertices for matched
query mass K and protected mass S. [curve.csv](curve.csv) evaluates the
smallest design-specific Bayes accuracy 1 − S/(2K) at each positive integer
mass. Coverage is K/1280. For interpolation between vertices use S, then
compute the accuracy. See [the proof](../FRONTIER.md).

[scene_contacts.csv](scene_contacts.csv) links the masses to rerender-free
physics measurements. `contact_x` is the signed first point of contact on
the T bar, in local 512-canvas units from its midpoint, averaged over ten
plans. We check every history is contact-free and every future first touches
the flat edge. `offset` is the initial pusher's lateral offset in this frame.
`heading_deg` is the pulse angle from the inward normal, positive toward
increasing local x. `contact_points` is mean accumulated collision point
count over the ten plans, and `angle_span_deg` is the range of final T angles.

[contacts.csv](contacts.csv) reports medians over scenes with equal scene
weights. Ineligible means neither common test has support, lost means support
under one flag only, and retained means support under both restrictions.
`outer30` and `outer40` count scenes with absolute contact location at least
30 and 40 units. The two-flag restriction leaves just one possible pulse-ending
suffix group with two or more items (10001, 01001, 00101). The single 00011
query can no longer be matched on M. The columns `no_idle_pair` and
`no_pulse_pair` count scenes where the corresponding type of M pair vanishes
or is already absent. These are exploratory descriptions of selection.
