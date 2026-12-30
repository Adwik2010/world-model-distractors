# Evidence and replay guide

Run `python -B verify.py` from the project root without optimization. The offline checks leave the archived observations unchanged. The lightweight CSV tools require the standard library. The full replay uses NumPy and SciPy. To preserve local protocol locks, retain the original file bytes.

## Map from the paper to the data

| Claim or check | Evidence | Replay from `transfer/` |
|---|---|---|
| Opening example | [Panel 1 distances](transfer/ordered_d.npz) and [separations](transfer/visual/separations.csv) | `python -B ../verify.py` and, with simulator dependencies and Pillow, `python -B ../paper/example_images.py` |
| Fixed exposure, paired gap | [Definition](transfer/SWITCH.md), [toy table](transfer/uncertainty/four.csv) | `python -B uncertainty/example.py` |
| Sharp two-flag ceiling | [Proof](transfer/FRONTIER.md), [vertices](transfer/uncertainty/vertices.csv) | `python -B direct.py` for panels 1–2, `python -B uncertainty/audit.py` for all three |
| Table 1 and Figure 2 | [Scene bootstrap](transfer/uncertainty/bootstrap.csv), [contact selection](transfer/uncertainty/contacts.csv), [curve](transfer/uncertainty/curve.csv) | `python -B uncertainty/audit.py` |
| Table 2 | [Rules and protocol](transfer/third/PLAN.md), [unique images and weights](transfer/third/bank.csv), [edge decisions](transfer/third/pairs.csv), [bounds](transfer/third/results.csv) | `python -B third/run.py` |
| Table 3 | [Matched stress protocol](transfer/overlap/PROTOCOL.md), [sensitivity](transfer/overlap/results/sensitivity.csv), [transitions](transfer/overlap/results/transitions.csv) | `python -B overlap/replay.py` |
| Table 4 | [Linked exposure programs](transfer/exposure.py), [widths as fractions](transfer/exposure.csv) | `python -B exposure.py` |
| Table 5 | [Rendering diagnostic](transfer/factorial/README.md), [paired changes](transfer/factorial/results/changes.csv) | `python -B factorial/replay.py` |
| Mean-input comparison | [Original protocol](transfer/CONFIRM.md), [counts and intervals](transfer/confirmed/primary.json) | `python -B replay.py` |
| Supplementary controls | [Pendulum](transfer/pendulum/README.md), [continuous model outputs](transfer/continuous/endpoints.csv) | `python -B ../extra_checks.py` |

The earlier [transfer notes](transfer/README.md) refer to the first two panels and related development experiments. The original visual pilot had 24 scenes. Only the panel 1 ten-way ordered versus mean-input test was the original human-approved primary comparison. The switch was exploratory there. [Panel 2](transfer/REPLICA.md), panel 3 and the changed-controller panel each used separate local protocols. Hash files record the chosen inputs and do not establish independent preregistration. The shared-exposure and rendering analyses were additional checks on observed data.

## New simulator runs

Use Python 3.12. The reference platform was Windows with CPU PyTorch. Install `requirements-simulation.txt` in an isolated environment, using the corresponding PyTorch CPU wheel. For an illustrated-frame check add Pillow. The following is a PowerShell example from the project root. Use fresh output directories. Downloading weights requires internet access and is unnecessary for the offline verifier.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
Set-Location transfer
python -B fetch_weights.py WEIGHTS
python -B third/run.py --generate WEIGHTS --out NEW3
python -B third/run.py --out NEW3
python -B overlap/generate.py WEIGHTS NEW4
python -B overlap/replay.py NEW4 --write
python -B factorial/generate.py WEIGHTS NEW5
python -B factorial/replay.py NEW5 --write
```

The last run revisits panel 3. NEW5 is a directory name, not a fifth independent draw. Compare the resulting CSVs to the corresponding checked-in tables. Compare the arrays inside NumPy archives because compression and timestamps can vary. The reference runs used four CPU threads for the standard panels and three for the stress and synthetic checks. Rendering libraries and hardware can affect comparisons near ties.

[First and second panel generation](transfer/SOURCES.md) uses the same pinned weight registry. [Sensor and controller code](transfer/arena/build.py) and [checkpoint adapter provenance](transfer/PROVENANCE.md) document the local implementation. The secondary room and pendulum materials are separate development results. Only the pendulum diagnostic appears in the paper. Run the original scripts that write tables in a disposable copy.

## Interpreting uncertainty

An endpoint of the admissible pairing range is a deterministic calculation on a finite table. A scene bootstrap interval instead summarizes variation of that endpoint over resampled scenes. The two optimizations are separable by scene. Resampling the stored optimal numerators and masses exactly re-solves the problem on each draw, including repeated copies of a scene. See [the verification and zero-mass counts](transfer/uncertainty/README.md). The stress and hybrid probes fix their pairings in advance of computing scores, so their resampling procedures have no matching step.

