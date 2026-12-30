# Prior work on maximum-coverage paired tests

29 December 2026 · Targeted priority review of the transfer README and PAIRING notes. Local results are taken as reported. Recent arXiv citations refer to the linked preprints.

**The strongest challenge is that prior work already maximizes contrast-set size, scores paired futures, and tests sensitivity to the choice of matches.** I found no single source combining all three in the rendered PushT setting. That supports a narrow application claim. It does not establish priority.

## Closest benchmark designs

* [Balepur & Rudinger (2024), §§2–2.2, 4.2](https://aclanthology.org/2024.knowllm-1.2.pdf#page=2) mine the largest disjoint set of question pairs by maximum graph matching. Both questions use the same two choices with opposite answers. They compare model rankings on the resulting set and the original benchmark. A claim to the first maximum-coverage paired shortcut test would fail here.
* [ContextWorld, An et al. (2026), §3.4, Eqs. 2–3](https://arxiv.org/pdf/2612.01530#page=5) already averages both own-versus-other latent future decisions and proves a 50% ceiling for history-blind deterministic predictions, counting ties as failures. It fixes current observation and future actions while varying histories. [Wu et al. (2026), §3.2 and Table S6](https://arxiv.org/pdf/2611.28350#page=4) branch different actions from the same restored state for training and separately probe PushT agent and block positions.
* [Zhou & Xiang (2026), §§2.1–2.2](https://arxiv.org/pdf/2610.23248#page=2) give the auxiliary joint assignment score exactly with negative distance as compatibility and half credit for ties. Their cancellation theorem covers additive shortcuts. The primary PushT score averages two individual decisions.
* [Dancette et al. (2021), §3.2, Fig. 3](https://arxiv.org/pdf/2104.03149#page=5) identify predictive combinations of words and objects. [SugarCrepe (2023), Algorithm 1](https://arxiv.org/pdf/2306.14610#page=5) balances joint bins of two shortcut scores by retaining the smaller count on each side. Separate marginal checks cannot rule out combinations such as candidate multiplicity plus final pulse.

## Why the optimization is familiar

* [Suwa & Todo (2010), Eqs. 1–2, 9–10](https://arxiv.org/pdf/1007.2262#page=3) minimize diagonal flow under equal marginals. Taking label counts as weights gives unavoidable agreement max(0, 2m−n). Its complement in n is exactly the coverage formula. [Suwa, Fig. 1 and pp. 3–4](https://arxiv.org/pdf/2208.03935#page=3) gives the periodic shift and optimal half-turn. With odd n, averaging the two neighboring integer shifts implements that turn on unit intervals.
* [Brualdi & Cao, Lemma 1, first assertion and proof](https://arxiv.org/pdf/1712.03129#page=3) give the symmetrized permutation representation. Forbidding entries and maximizing retained mass restrict the polytope to faces. Its linear score extrema therefore still have permutation witnesses.
* [Zubizarreta et al. (2014), §2.1](https://arxiv.org/pdf/1404.3584#page=7) maximize sample size subject to balance. [Noor-E-Alam & Rudin, pp. 8–9](https://optimization-online.org/wp-content/uploads/2015/03/4821.pdf#page=9) explicitly take extrema over all optimally fitting assignments. [Morucci & Rudin, Formulation 2, Eq. 9](https://arxiv.org/pdf/2009.02776#page=19) bound a difference at fixed match count. In ML, [Li (2026), §§3.3, 4.4](https://arxiv.org/pdf/2611.34645#page=6) optimizes average accuracy over all 8! object/background assignments, then checks rankings on a selected pairing.

## Defensible result

The useful question is whether **every maximum-mass fractional design gives the same ordering**. On this panel, optimizing A minus B on the same pairs yields a scene-only upper endpoint of −1/1,144. Matching isolated pusher pixels while requiring different T images retains 546/1,280 of the query mass and allows either sign (−2.75 to +4.03 points). Full RGB is still scored. These exploratory ranges describe design sensitivity. They neither quantify sampling uncertainty nor identify which cues a model uses. Fractional coverage permits half-weight triangles, so a sign change need not be achievable with disjoint pairs.
