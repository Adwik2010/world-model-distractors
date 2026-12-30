# Transfer replay and limitations

AI-generated experiment record. Source and model checks on 29 December 2026. This is a local offline evaluation after downloading public sources, without upstream training code execution. See [the exact registry](fetch_weights.py) and [adapter sources](PROVENANCE.md). Pilot data are synthetic local branches, rendered from the pinned simulator adaptation with included MIT notice. The checkpoint authors have not endorsed the protocol.

## Software

Windows, Python 3.12.15, PyTorch 2.9.1+cpu, NumPy 2.6.0, SciPy 1.18.1, Requests 2.34.2, pygame-ce 2.5.9, Pymunk 6.11.1, cffi 2.1.1, opencv-python-headless 5.1.0.95, safetensors 0.8.0, Gymnasium 1.4.0. Optional ONNX 1.24.0, onnxruntime-directml 1.24.4. Use an isolated Python environment. Set OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=1. CPU reference uses four PyTorch threads for visual models. BLAS, thread count and platforms can cause small numerical changes. Run without -O. Keep line endings intact.

The [LeWM official repository](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac) and the [architecture implementation](https://github.com/galilai-group/stable-worldmodel/blob/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/wm/lewm/module.py) specify the path for the two MIT checkpoint cards. The [other PushT run](https://huggingface.co/latenthorizon/lewm-pusht-pymunk/tree/06f440d1487ebd5ac3bf3adb6053ce10cf333251) lists Apache-2.0. Its [independent codebase](https://github.com/latent-horizon/pytorch-world/tree/1c7e3c14a64054df397c6a2af94c4901bdec77b1/torch_world) uses different position embeddings and conditional normalization. Source inspection preceded the actual downloads. We checked the bytes against SHA-256, loaded weights only, and tested the adapter against separately reconstructed float64 equations on three commands from pilot scene zero. Maximum absolute discrepancy between float64 output paths was below 4.82e−13. On PushT the full production float32 path differed from the double computation by at most 2.01e−6 on that fixture. The checks do not establish exact parity with upstream preprocessing, training statistics, pixel streams or real data.

[SymODEN](continuous/README.md) has four additional source-weight links and hashes. Public availability alone does not establish a redistribution license. No checkpoint archives, original training datasets or third-party code bundles are included. See the license notes and source lists in the earlier benchmark folders as well.

## Rebuilding visual results

Run from transfer on a working copy. WEIGHTS, PILOT, DELAY, OUT, OUT2 and REPLAY represent local directory arguments. Use different empty output paths. The download commands contact public hosts only. The numerical replay does not require a network once the relevant data have been cached.

    python -B fetch_weights.py WEIGHTS
    python -B arena/verify.py
    python -B push.py WEIGHTS arena/scenes.npz PILOT
    python -B confirm.py WEIGHTS OUT
    python -B -m ablation.components OUT OUT2 --weights WEIGHTS
    python -B -m ablation.check OUT OUT2
    python -B distances.py WEIGHTS replay_distances.npz
    python -B visualprobe.py --generate --out REPLAY
    python -B replicate.py SECOND --generate WEIGHTS

The pilot archive is included. To regenerate it use arena/build.py in a scratch copy. Different archive compression may change its digest. Copy the original back before a byte-locked run. Compare the three OUT files to confirmed/, OUT2 to ablation/results/, REPLAY to visual/ and SECOND to replication/. Compare arrays numerically, including nearest decisions. The secondary seed is already exposed. Do not replace the locked results with a new seed.

For exposed TwoRoom cases, run the first two commands below. DELAY/delay refers to the directory containing individual hashed files. To rescore after encoding, add --from-cache to the second command and use the same local output directory. Delay cases include the exact image-equivalence table from the original Action Delay audit. The upcoming replacement schedules are analytic consequences of the stated ideal actuator, not newly collected transitions.

    python -B ../bench/fetch.py DELAY
    python -B room.py WEIGHTS DELAY/delay ROOMOUT

For the optional accelerator pilot use separate working directories as needed. The predictor itself stays on CPU. The profiler recorded 69 DirectML executions for each 552-frame image pass. The timing is for the exported image batches only. An embedding check used the first 24 frames. Minimum cosine similarity exceeded 0.9999998. The two timing arms returned A 88 and B 143 correct on this hybrid path, versus A 88 and B 142 with all CPU. B's positive assignment count changed from 651 to 650 of 740. Keep precision and hardware fixed when making discrete comparisons.

    python -B directml.py WEIGHTS arena/scenes.npz push GPU --all
    python -B directml.py WEIGHTS arena/scenes.npz latent GPU --all
    python -B push.py WEIGHTS arena/scenes.npz HYBRID --gpu GPU

## Additional plan laws

Use **python -B transport.py --verify** and **python -B breakpoint.py --verify** to check all archived scene-plan extrema with rational arithmetic. For another complete table use **python -B fairrank.py couplings/confirmation.csv new.json --match both --box 1/2 2**. Add --verify to check a proof. Use a fresh file to solve. Inputs are scene, plan, label and paired higher-is-better rational scores a,b for every cell. Each data row's mass is x divided by the number of rows. The solver fixes scene and plan totals and optionally outcome totals within scene or per-slot pulse totals within scene. All reported ranks are conditional on fixed predictions and a fixed bank. Rows are sorted lexicographically by the two string keys. At the uniform reference x=1.

For minimization over Bx=b with box bounds, equality prices y give a lower bound bᵀy plus the sum of the component minima of (c−Bᵀy)·x over the box. Primal equality proves optimality. For a tie, impose zero gap. To minimize total variation, write x=1+u−v with nonnegative u,v and minimize the sum of u divided by row count. To minimize max(x)/min(x), set z=x/max(x) and k=mean(z), impose Bz=kb and maximize r with r≤z≤1. At positive optimum the minimum ratio is 1/r. Ties impossible even with zero weights are flagged separately. The two costs can have different optimizing weights. All proofs use exact rational reconstruction followed by feasibility and objective checks. Reject failed reconstruction. The free upper bound of ten follows from each row's mass. With all extra matches, the earlier pilot cannot reverse.

## Pendulum specialization

[See the full plan study](continuous/README.md). In moments.py, fixing the prefix, count and timing sum leaves groups of size at most two because the remaining suffix has five binary slots. For count two, sums 5, 6 and 7 each have two possibilities, count three gives their complements. Orient the pair with lexicographically larger string first. Its difference in indicator vectors is one of (1,−1,−1,1,0), (1,−1,0,−1,1), (0,1,−1,−1,1). These are linearly independent by inspection of coordinates 3, 1 and 2. On the 252-plan grid there are 132 singletons and 20 pairs in each class. Each paired mass takes weights (1±a)/252. Fixing all slot frequencies requires the a values to sum to zero within each class. For a common bound |a|≤r the sharp deviation of a fixed score gap from uniform is r/252 times the sum, over all pairs, of absolute differences between that pair's oriented gap difference and its class median. Subtracting the median yields the upper bound. Set the top ten weights to +r and bottom ten to −r to attain it. Reversing signs attains the negative. The restriction max/min ≤ L corresponds to r=(L−1)/(L+1). All 18 joint rows agree with the separate linear programs. Original runs used independent initial speed and plan. The guarantee can fail with dependent starts. In the two-plan cells give both units of each velocity to the first plan at the top four velocities ranked by within-pair advantage, and to the second at the bottom four. This keeps every plan marginal and all speed-by-summary masses while moving the Gymnasium geometric-minus-structured gap from −71 to +48 out of 2016. See the supplied dependence check.
