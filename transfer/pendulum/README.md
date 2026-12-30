# Does a timing sum still suffice for a pendulum?

With gravity set to zero, the initial speed, count and timing sum determine the final angle exactly on this grid. Under standard Pendulum-v1 dynamics, **two command schedules with the same first half, count and timing sum can end more than 76° apart at every tested starting speed**. Both conclusions use the same torque alphabet, horizon and finite grid. The experiment changes the reset and observation contract. It tests prediction of terminal position. It does not score the environment's swing-up reward or imply that history is necessary when the native velocity input is available.

This is exploratory. The [development plan](PLAN.md) predates generation of the terminal tables. The four-plan challenge was selected from the resulting table. Input quantization and the speed-limit breakdown were added after inspecting outcomes.

## One position, eight possible speeds

The [Gymnasium task description](https://gymnasium.farama.org/environments/classic_control/pendulum/) gives the position as cosine and sine of the angle from upright, and separately supplies angular velocity. We retain the [version 1.4.0 dynamics](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/classic_control/pendulum.py) and mask velocity. In radians, with time step h = 0.05 s, one step updates

    v_new = clip(v + h (1.5 g sin(x) + 3 u), −8, 8)
    x_new = x + h v_new .

Let j be uniform over ±1, ±3, ±5, ±7. To reach angle zero at speed v = j/9, set the preceding angle to a = −hv and preceding speed to v − 1.5gh sin(a). These states fall inside the usual reset bounds. We deliberately inject them and apply zero torque for one transition. All eight yield exactly the same current position (1,0), without angle binning. The prior positions differ. Knowing the prior angle on this grid recovers j by rounding −180a, where 180 = 9/h. The signal is small. Neighboring prior positions differ by 1/90 radian, about 0.637°. Full native current observation also identifies j.

Independently choose one of the 252 ten-bit strings containing five ones, initially uniformly. A zero means −2 torque and a one means +2. Each slot repeats its action for four native steps, giving 2 s total after the common upright position. **Every command executes.** The label is the quadrant of the terminal position, numbered 0 through 3 by ⌊(atan2(sin x, cos x) mod 2π)/(π/2)⌋ using the returned float32 coordinates. The horizon, shared label vocabulary and finite distribution are public. Predict one label per example. No other row, identities, order metadata or hidden inputs are provided.

## What a perfect restricted predictor can do

For each visible input, sum the weights of each answer and take the largest sum. Adding those maxima and dividing by total mass gives the highest possible accuracy. A lookup attains it. Randomization cannot increase it. In the table each entry counts correct answers out of the stated mass. “Present” means the current position plus the complete plan. The last five columns each include both positions and the known total of five positive torques. They add nothing, the timing sum T = Σ i pᵢ with indices 1–10, the first five bits, both summaries, or all ten bits respectively.

| Dynamics and law | Mass | Constant | Present | Count | T | First five | Both | Full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 s, uniform | 2,016 | 596 | 1,040 | 642 | 818 | 1,208 | 1,772 | 2,016 |
| 2 s, selected four | 32 | 10 | 12 | 14 | 16 | 16 | 16 | 32 |
| 1 s, uniform | 2,016 | 729 | 982 | 942 | 1,246 | 1,790 | 2,002 | 2,016 |
| 0.5 s, uniform | 2,016 | 1,008 | 1,274 | 1,750 | 1,968 | 1,948 | 2,014 | 2,016 |
| 2 s, uniform, g = 0 | 2,016 | 538 | 948 | 584 | 2,016 | 1,192 | 2,016 | 2,016 |

The shorter trials repeat commands for two and one native steps. They change the physical duration and impulse per slot together. As a prior check, weighting positive speeds three times more heavily than negative ones raises the 2 s present ceiling from 1,040/2,016 to 2,243/4,032. The history ceilings remain unchanged as fractions under this particular tilt by the symmetry of flipping all torques and reversing the initial speed. The prior is part of the claim.

### Why four plans attain a sharp bound

Fixing the first five bits, total and T leaves at most two suffixes. For two remaining ones the only pair ambiguities in local positions are {1,4} versus {2,3}, {1,5} versus {2,4}, and {2,5} versus {3,4}. Complementation handles three ones. All other counts are unambiguous. Across the 252 plans there are 132 singletons and 60 pairs. For pairs p,q let d(p,q) count the starting speeds with different quadrants. For any independent plan masses w and uniform speeds, the optimal joint error is

    Σ_pairs min(w(p),w(q)) d(p,q) / 8 .

This follows by losing the lighter plan once in each conflicting cell. Under uniform plans there are 244 conflicts out of 480 pair-speed comparisons. Each costs one row of 2,016. Since each cell contains at most two possibilities, no law over these plans can force joint accuracy below 1/2. Exactly two pairs have d = 8.

| p | q | T | Minimum circular separation |
|---|---|---:|---:|
| 0011001101 | 0011010011 | 32 | 76.916° |
| 1100101100 | 1100110010 | 23 | 76.916° |

Putting equal weight on these four plans attains 1/2. Present and count also score at most 1/2, so this law minimizes the largest of the three ceilings. For example at j = −7 the first pair ends at 0.304 and 3.050 radians. On each selected pair four of the eight comparisons have neither trajectory touch the speed limit. In the full grid there are 90 conflicts among 228 such comparisons. The split by speed saturation is descriptive and determined after rollout.

Passing 1/2 on the exact selected law rules out the stated alternatives individually. It cannot establish use of every command. With the first half known, just the sixth bit distinguishes these pairs. A finite lookup, or a model given native velocity instead of past positions, can also succeed.

### Physical and measurement checks

* **Negative control.** At g = 0 and r ≤ 4 steps per slot, |v| ≤ 7/9 + 5r·0.3 < 8. Summing each velocity increment over its remaining integration steps weights each slot by an affine function of its index. Since Σ(2pᵢ−1) = 0, the constant cancels. The unwrapped terminal angle is (r/2)v − 0.015r²(2T−55). At r = 4 the gravity-free predictor gets all 2,016 control quadrants right and only 534 on the default system. Computing the default dynamics from the two positions and full plan gets all 2,016 right. These are known-equation predictors.
* **Different targets.** On the uniform 2 s law, joint ceilings for two sectors, eight sectors and quadrants rotated 45° are 1,854, 1,686 and 1,762 out of 2,016. A continuous prediction succeeds within 15° of truth if a 30° arc centered at it covers the target. The best covered mass in each cell is found by sliding the arc until its left endpoint is a target. The joint ceiling is 1,710/2,016 at 2 s and **perfect** at 0.5 and 1 s. The selected four give 16/32 at 2 s even with this tolerance, because all pair separations exceed 30°. For two sectors the selected ceiling rises to 18/32.
* **Terminal uncertainty.** In the uniform 2 s grid, 58 endpoints lie within 1° of a quadrant boundary, 226 within 5°, and none within 0.01°. Of the 244 conflicts, 206 have both endpoints farther than 5° from a boundary. Even arbitrary terminal angle errors bounded by 5° leave those 206 disagreements, hence a joint ceiling at most 1,810/2,016. The selected four retain at least 14 of 16 conflicts under that perturbation. This statement fixes the inputs and changes only the labels.
* **Input precision.** Separately, quantize the previous angle to the nearest multiple of 0.5°, 1°, 2° or 5°, with zero as bin center. There are 8, 5, 3 and 1 distinct histories. With the entire plan the respective ceilings are 2,016, 1,644, 1,400 and 1,040 out of 2,016. This is a deterministic sensor example, without a pixel renderer or a noise distribution. The masked-history claim does not transfer to arbitrary noisy measurements.

## Reproduce offline

Run in a working copy. Both commands rewrite tables. Python 3.12.15, Gymnasium 1.4.0 and NumPy 2.6.0 were used to generate the inputs. The second command alone uses only the Python standard library and the shipped CSVs.

    python -B native.py
    python -B check.py

[native.py](native.py) branches the unwrapped Gymnasium engine from the verified common-position step. No time limit binds. [history.csv](history.csv) stores the two positions and native velocity for identification. The terminal exports [native.csv](native.csv), [native1.csv](native1.csv), [native2.csv](native2.csv) and [zero.csv](zero.csv) use signed ninths of a radian per second, ten-character plan, signed terminal angle in radians and quadrant. Keep leading zeros on input.

[check.py](check.py) checks the full rectangular grids with a scalar math implementation, mirror symmetry, the gravity-free expression, all labels and independent pair counts for the joint scores. The maximum circular discrepancy from Gymnasium across all four grids was below 4.1 × 10⁻⁸ radian. The combinatorial counts are exact for the exported labels. This is a numerical cross-check of a discrete simulator, without a proof for continuous dynamics. [scores.csv](scores.csv) reports masses, [pairs.csv](pairs.csv) each ambiguous pair, [physics.csv](physics.csv) forward checks, [margins.csv](margins.csv) target margins and [sensor.csv](sensor.csv) input quantization.
