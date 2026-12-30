# PushT branch bank

This is a controlled simulation for a one-block, five-step forecast. It uses 24 sampled starts, two fixed history blocks per start, and two sets of ten candidate commands. No model or training data is needed to construct the bank.

## Reproduction

Run `python -B build.py` next to this file to generate `scenes.npz` and `manifest.json`. Run `python -B verify.py` to check the resulting archive. The recorded environment used Python 3.12, numpy 2.6.0, pygame-ce 2.5.9, pymunk 6.11.1 and OpenCV 5.1.0. The generator takes about eight process CPU seconds in this environment. The scripts recognize the local runtime directory in the original workspace and also work with the dependencies installed on the regular Python path. No GUI, network, pickle, checkpoint or accelerator is involved.

Load with `np.load("scenes.npz", allow_pickle=False)`. Indices are ordered by scene, arm (0 order test, 1 direction control), and candidate wherever applicable.

| Key | Shape | Meaning |
|---|---|---|
| context | 24 × 3 × 224 × 224 × 3 | HWC RGB uint8 at reset and after 5 and 10 primitive commands |
| history | 24 × 2 × 5 × 2 | Raw xy commands connecting those frames |
| commands | 24 × 2 × 10 × 5 × 2 | Raw candidate xy commands leaving frame 3 |
| target | 24 × 2 × 10 × 224 × 224 × 3 | RGB after the fifth candidate step |
| context_state | 24 × 3 × 7 | Reference state at each context frame |
| state | 24 × 2 × 10 × 7 | Reference state at the target frame |
| contacts | 24 × 2 × 10 | Accumulated pusher contact points over the last 50 physics substeps |
| program, control_program | 10 each | Five-character binary strings and clockwise headings in degrees |
| rgb_class | 24 × 2 × 10 | First index in this scene and arm with byte-identical final RGB |

The reference state is [agent x, agent y, T origin x, T origin y, T angle modulo 2π, agent velocity x, agent velocity y]. Angles use radians in state arrays. Coordinates use the 512-unit square canvas, x to the right and y down. Position and velocity trace checks are separate from scoring. The input adapter should receive pixels and normalized actions only.

## Design

NumPy's default random generator with seed 261229 selects the T angle, origin, side, lateral offset, approach drift and pulse obliquity for each scene. The generator defines all starts before simulating them. Initial origins lie within [176, 336]². In local T coordinates the agent starts 78 units above the bar, 12 to 48 units to either side of its center. It approaches at 0.125 for five commands, then 0.145 for five commands, reversing a small lateral drift. No approach makes contact. Every branch is simulated from reset with the same history, and equality of the final history state is asserted.

* Arm 0 uses all ten orderings of two equal pushes and three idles. Each push has magnitude 0.50 and is within 0.27 radians of the bar normal. An idle sets the desired position to the current position, leaving the PD controller active. All ten raw vector sums are equal within a scene. All 240 branches contact the T.
* Arm 1 uses five equal commands of magnitude 0.20 in each of ten absolute directions, starting at +x and rotating clockwise by 36° each time. Its sum of command lengths also equals 1.0. Direction, speed profile, net displacement and contact rate differ across arms. This arm checks basic directional sensitivity. It cannot isolate the effect of order.

The 240 primary endpoints form 89 distinct scene-specific RGB classes, ranging from three to six per scene. Most variation comes from whether a push occurs at the very end. Small changes of subpixel position may be invisible, or change a few rounded edge pixels. Exact RGB equivalence defines observational ties at this resolution. It does not imply indistinguishability at all resolutions or equality of latent physical state. An independent uniform command guess with full equivalent-RGB credit would average 38.33% for arm 0 and 10% for arm 1. For each scene compute the sum of squared class proportions before averaging across scenes. Candidate-level observations within a scene share history and dynamics.

## Fidelity and limits

The local implementation adapts the MIT-licensed [PushT environment](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/envs/pusht/env.py) and [drawing primitives](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/envs/utils.py) from GalilAI-group. Keep the included license alongside this code. It uses the explicit Pymunk 6 collision handler equivalent of the newer API. A radius-15 kinematic pusher drives a mass-1 dynamic T. The two T rectangles share the reference centroid rule and the reference's repeated bar inertia. The space uses zero gravity and zero damping coefficient. Shapes retain default friction. The green goal is a visual overlay centered at (256, 256) with angle π/4. A 512-square pygame surface is resized to 224 by OpenCV linear interpolation.

Each primitive sets a new fixed target at current position plus 100 times its xy command. Over 10 steps of 0.01 seconds the controller computes acceleration as 100 times position error minus 20 times current velocity, updates velocity, then advances physics. The generator uses explicit starting states, skips the unrelated random goal-state reset, and omits rewards, termination and Gym wrappers. It is a local reproduction of the dynamics and renderer with designed near-contact starts. It has no demonstrated upstream pixel parity or equivalence to the distribution of expert trajectories.

The verifier checks all 480 actuator trajectories independently by vectorized integration, validates all exact image labels and replays three commands per arm in each scene. The 144 replayed branches matched saved states and RGB bytes exactly. The state integrator matched all final pusher positions and velocities to within 1e-10.
