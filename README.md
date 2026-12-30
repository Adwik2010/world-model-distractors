# How Much Does the Wrong Answer Change a World-Model Score?

**[Read the research record (PDF)](paper/main.pdf)** · [Editable LaTeX](paper/main.tex) · [Try the exact solver](transfer/utility/README.md) · [Evidence guide](EVIDENCE.md)

This is an **AI-authored research record**. A human proposed the research question and authorized the work. AI agents designed and carried out the studies, developed the proofs and code, analyzed the results, reviewed the evidence, and wrote and typeset the record. Its official LaTeX style automatically displays review text. **There has been no submission, human peer review or acceptance.** The public repository identifies its owner.

## One prediction, two possible scores

A frozen model has already predicted where a disk and a T-shaped block will end up. Which of two images is the true outcome of command `00011`? Only the rival changes.

| Same final command (M) | Opposite final command (X) |
|:---:|:---:|
| ![True](paper/figures/target-9.png) ![M rival](paper/figures/target-3.png) | ![True](paper/figures/target-9.png) ![X rival](paper/figures/target-0.png) |
| Both models choose the rival | Both models choose the true image |

Here the correct answer is on the left for illustration. The recorded experiment scores both query orientations. See [Figure 1](paper/main.pdf) for the distance margins.

Across each paired test, the frequency of every query, true image, forecast and rival image is identical between M and X. A restricted observer given the scene, two candidates and final bit has a ceiling of **50% in M and 100% in X**. That ceiling applies to the specified inputs and scene tables. Both learned models receive the entire command sequence.

## How large is the change?

Each panel contains 128 simulated PushT scenes with ten orders of two equal pulses. The entries below are the smallest and largest possible X minus M gains in percentage points across maximum-mass designs. Changing designs can change which queries are retained. [Fixing those weights across designs as well](transfer/exposure.csv) narrows the ranges.

| Panel | Query mass retained | Official LeWM | Latent Horizon LeWM |
|---|---:|---:|---:|
| 1 · exploratory switch | 240 / 1,280 | 15.00–33.33 | 29.17–41.67 |
| 2 · local replication | 276 / 1,280 | 14.49–36.59 | 28.62–41.30 |
| 3 · frozen shortcut rules | 248 / 1,280 | 15.73–34.68 | 35.08–48.39 |

The original comparisons also change physical and pixel separation. On a [fresh stress panel](transfer/overlap/report.md), the rival block was identical across the two tests. Each model scored 228/456 in both. Neither changed which block it selected. The controller and scene selection changed, and the disk still added 46–64 changed pixels. The [separate synthetic rendering check](transfer/factorial/README.md) under the original controller shows that changing just the rival disk can matter. Its composite images can violate contact geometry. Both models are from the same family. These tests measure retrieval, with no claim about planning success or which commands a network represents.

## Try it locally

The toy example requires only Python 3.10 or later. From the repository root run

```sh
python -B transfer/uncertainty/example.py
python -B transfer/utility/fixed_switch.py transfer/uncertainty/four.csv --witness witness.csv
python -B transfer/utility/frontier.py transfer/visual/first_two.csv --mass 100
```

The first check gives a joint gap from zero to one half. The last command returns `5/8`, the smallest attainable two-flag ceiling at 100 query units. For other datasets, supply your own [edge or item table](transfer/utility/README.md).

To verify the recorded results in a clean Python 3.12 environment, install the numerical dependencies once, then run the offline checks.

```sh
python -m pip install -r requirements.txt
python -B verify.py
```

The verifier uses saved distances, class labels, simulator outputs and exact certificates. Full regeneration with the original frozen models is separate. See [environment and replay](EVIDENCE.md), [model sources](transfer/SOURCES.md) and [paper build instructions](paper/README.md). No model weights, private reviews or internal version history are bundled. The [110-study reading ledger](literature.csv) contains AI-generated research notes. It predates the targeted literature checks for this record.

The simulator adaptation includes its [upstream MIT notice](transfer/arena/LICENSE.swm.txt). Original third-party terms continue to apply to upstream materials.
