# Frozen Pendulum dynamics under changes in plan distribution

Exploratory local CPU study. The trained models receive the complete native state and the next torque at each rollout step. They learn no new parameters. The test compares four released files from one project, one run per architecture. It cannot establish a general architecture ranking or whether models use observation history.

## Findings at two seconds

Each of eight angular velocities is crossed with all 252 balanced ten-slot plans. A plan holds each torque for four 50 ms updates. Each trajectory begins upright. In this section, the score is the fraction of correctly predicted terminal quadrants. The reference trajectories use either the model authors' simulator equations and integration procedure or Gymnasium Pendulum-v1. The same predictions are used in both columns.

| Predictor or restricted optimum | Source correct / 2,016 | Gymnasium correct / 2,016 | Source angular MAE | Gymnasium angular MAE |
|---|---:|---:|---:|---:|
| Naive neural ODE | 581 | 499 | 83.39° | 91.13° |
| Geometric baseline | 1,608 | 1,137 | 19.48° | 45.11° |
| Unstructured SymODEN | 1,205 | 950 | 40.75° | 56.68° |
| Structured SymODEN | 1,894 | 1,208 | 7.02° | 43.92° |
| Present position and plan | 1,094 | 1,040 | — | — |
| Velocity and count | 598 | 642 | — | — |
| Velocity, count, first five actions and time moment | 1,784 | 1,772 | — | — |

The displayed scores weight the balanced plans and the eight velocities independently and uniformly. At two seconds the structured model matches the Gymnasium optimum given velocity and the first five actions at 1,208/2,016. Equality of aggregate counts says nothing about which inputs the model used.

Source and Gymnasium labels differ on 810 cases. The source continuous equations integrated by unbounded semi-implicit Euler instead change 290 quadrants relative to the source. Applying Gymnasium velocity clipping plus float32 observation rounding changes 628 relative to that intermediate reference. These changes overlap. On 1,054 cases the speed bound is reached. The Gymnasium mismatch grows from 22 to 184 to 810 changed labels at 0.5, 1 and 2 seconds. A finer numerical check of the source using eight RK4 substeps per update changes zero balanced quadrants. Its maximum 2 s angular discrepancy is below 0.000010 rad. All 6,048 balanced Gymnasium angles matched the separate native implementation exactly here. The maximum field discrepancy from a NumPy finite-difference check over 32 other states was below 0.000017. Values may vary with CPU, numerical libraries and batch shape. The smallest model quadrant margin at 2 s on the balanced grid was about 0.000023 rad.

## Post hoc sensitivity of the top two models

We wrote PLAN.md before running the four models. After inspecting those scores we studied broader plan mixtures. Each column below holds fixed the uniform, plan-independent velocity law, balanced ten-slot plans, 50/50 torque at every slot and the two-second horizon. The variable is a single probability vector over plans. All restrictions preserve the indicated distribution under the original uniform law. The prefix consists of the first five bits. Moment is the sum of 1-indexed locations of positive torques. Separate matching fixes both histograms. Joint matching fixes the frequency of every prefix and moment combination.

| Additional restrictions | Source geometric minus structured, pp | Min TV to tie | Gymnasium gap, pp | Min TV to tie |
|---|---:|---:|---:|---:|
| None | −50.00 to +25.00 | 24.50% | −50.00 to +25.00 | 5.40% |
| Prefix | −34.57 to +8.83 | 34.13% | −24.65 to +17.26 | 6.75% |
| Moment | −39.73 to +9.33 | 31.08% | −32.49 to +19.79 | 6.15% |
| Separate | −32.04 to +3.47 | 43.12% | −22.92 to +14.83 | 7.26% |
| Joint | −17.91 to −10.47 | Impossible | −6.45 to −0.60 | Impossible |

Uniform gaps are −14.19 and −3.52 percentage points. With separate matching the sharp minimum total variation distances from uniform to a tie are 163/378 and 32/441. Strict reversal can be obtained arbitrarily close above either distance by mixing a tying law with a positive-gap law. Joint matching keeps all six model pairs in the same fixed-quadrant order under either reference. Finite test labels are inputs to the optimization. Extremal laws are deliberately chosen using those labels.

A source separate-matching maximizer gives geometric 3,655/4,032 versus structured 3,515/4,032. The weights are integer multiples of 1/504 over 54 plans. This is a weighted result on the original grid. The geometric MAE is worse at 17.63° versus 6.68°. In fact under separate matching no source law can place geometric ahead under success within 15°, rotation-averaged quadrants or negative MAE. The respective maximum gaps are −18.55 pp, −7.78 pp and −6.40°. On Gymnasium even joint matching can admit positive gaps for those three metrics. The apparent security of the ordering depends on the score.

Other contrasts show why the distinction matters. On equal constant ±2 inputs at two seconds against the source, naive beats unstructured 8/16 versus 1/16, and the order flips on uniform balanced plans. The reversal persists over almost every rotation and under MAE. These laws have the same slot marginals but different torque-count distributions. On the balanced grid, splitting at four switches leaves the source ranking unchanged. Against Gymnasium at 0.5 s geometric beats structured 2,010 to 1,993, yet geometric has larger MAE (2.36° versus 1.20°) and leads on only 22.03% of quadrant rotations.

## Reproduction

From this directory, these two checks use standard Python 3.12 libraries and the saved angular endpoints. Keep assertions enabled. The thresholds and law analyses used these same cases for development.

    python -B verify.py
    python -B distance.py

For each discrete LP, let c be the vector of per-plan geometric minus structured scores, or another named pair. Let A be the stacked indicators for normalization, all slots and the relevant groups. The uniform vector is u. A lower-bound certificate consists of x ≥ 0 with Ax = Au and prices d with Aᵀd ≤ c. Equality of cᵀx and dᵀAu proves sharpness. Upper bounds use −c. The verifier independently rebuilds the discrete labels and constraint columns and checks 140 extremal claims by integer arithmetic. For distance to a tie, add cᵀx = 0 and minimize the sum of nonnegative excesses over u. The additional dual prices lie in [−1,0]. The eight TV certificates are checked exactly. Continuous objectives use floating-point LP checks only. These guarantees apply after fixing the saved floating-point labels.

Rebuild scores or solve again with NumPy 2.6.0 and SciPy 1.18.1. Commands create tables in the selected output directory. A different LP solver version can choose different optimizing witnesses. Save the original copies before replacing them.

    python -B score.py --out replay
    python -B sensitivity.py --out replay
    python -B laws.py --out replay
    python -B verify.py --directory replay --convert

For a fresh TV solve place endpoints.csv in the selected directory, then run distance.py --directory replay --solve. For a full dynamics replay also use PyTorch 2.9.1+cpu. Provide local weight files, or include the explicit download option to retrieve missing files from the pinned public repository. Supply --native PATH pointing to the companion directory to require agreement with its three native CSV files.

    python -B rollout.py --weights ../weights --download --out replay_endpoints.csv
    python -B score.py --input replay_endpoints.csv --out replay

See sources.csv for the four download URLs, original file lengths and SHA-256 hashes. The rollouts used about 107 CPU seconds excluding imports. No external computation or training. Only model tensors are loaded with weights_only=True after checking file sizes and SHA-256. The weights and the authors' code are excluded from this module.

## Files and definitions

* endpoints.csv has 6,208 raw rows. Angles in radians, initial angular velocity in ninths, model endpoint speed and position-vector norm. Hold 0 denotes one .05 s step on the five constant levels. Other holds denote updates per slot over all ten slots. Keep plans as strings. Codes u-2 through u+2 denote constant torques.
* scores.csv and bounds.csv report counts except the degree MAE and rotation-mean fraction. Tolerance is 15° inclusive on the circle. The present position is identical across velocities. The restricted optima sum the largest target count per visible group. On constant-action controls the sum of torques uniquely identifies the level. The challenge comprises the companion's two strongest equal-summary Gymnasium pairs, chosen on the same labels. The source and Gymnasium structured scores are 32/32 and 24/32, versus joint optima of 20 and 16. This is an outcome-selected example.
* checks.csv compares the four references and diagnoses radial drift. No projection back to the unit circle is performed. rotations.csv integrates rankings exactly up to floating arithmetic over one quadrant of common rotations. Column LR is the fraction of origins giving a left-model win under law A and a right-model win under B. T means tie. The event sweep uses every true and predicted angle modulo π/2. A separate check enforces the mean hit rate max(1 − error/(π/2), 0) averaged over circular errors.
* laws.csv and witnesses.npz hold the general plan-law extrema and numerical primal and dual coefficients. proof.json stores the discrete rational certificates as a common denominator and integer vector, minimum then maximum, each with primal then dual. In row23 the second primal gives the displayed separate-matching source example. Plans are in lexicographic order. distance.json holds analogous tying probabilities and the equality and inequality prices.
* complements.csv and envelopes.csv are secondary analyses under the stronger requirement of equal probability for each plan and its bitwise complement. Each of 126 pairs contributes 16 rows. Within any group of pairs sharing a required summary, mass may be reassigned freely. Move mass to the minimum or maximum gap to attain the endpoints. To reach zero at minimum TV, take the largest improvements first, fractionally on the last pair. For moment-only matching the group index is min(moment, 55 − moment). For joint matching the representative starts with zero so its complement is unambiguous.

## Primary sources

[Zhong, Dey and Chakraborty, ICLR 2020](https://openreview.net/forum?id=ryxmb1rKDS) provide the [training scripts and checkpoint pointers](https://github.com/Physics-aware-AI/Symplectic-ODENet/tree/9ccc0bbea143920e5c6f1e1d0cca24e99e254e9a/experiment-single-embed), [state equations](https://github.com/Physics-aware-AI/Symplectic-ODENet/blob/9ccc0bbea143920e5c6f1e1d0cca24e99e254e9a/symoden.py), [network definitions](https://github.com/Physics-aware-AI/Symplectic-ODENet/blob/9ccc0bbea143920e5c6f1e1d0cca24e99e254e9a/nn_models.py) and [simulator](https://github.com/Physics-aware-AI/Symplectic-ODENet/blob/9ccc0bbea143920e5c6f1e1d0cca24e99e254e9a/myenv/pendulum.py). Inputs are raw cosine, sine, angular velocity and torque. The training script uses constant torque levels 0, ±1 and ±2 over 20 samples. Switching controls and two-second horizons are transfer tests. The pinned simulator calls solve_ivp with SciPy defaults at each step. We use one [torchdiffeq-style fixed RK4](https://github.com/rtqichen/torchdiffeq/blob/657943acefa826ef04c025ebeb1ff5e9d60dc268/torchdiffeq/_impl/fixed_grid.py) 3/8 step per model update. Historical solver versions may vary. [Gymnasium Pendulum](https://github.com/Farama-Foundation/Gymnasium/blob/289e35fe0893bcf05a4a98d60467ca8c6ac09a7c/gymnasium/envs/classic_control/pendulum.py) updates velocity first, clips to ±8 then advances angle. All tests keep torques within ±2.

