# How much must be dropped to keep a short view at chance?

This is a post hoc mathematical and computational extension on the same two exposed finite tables. It asks a question left open by [the two-command stress test](SHORTCUT.md). Enforcing equal flags inside every matched pair suffices to hold all two-flag observers to chance. Could one keep more cases by mixing unequal-flag pairs so their cues cancel? Under the conditions below, **no**. This necessity result concerns an entire class of observers. A single particular rule could be made inaccurate by other means.

## Finite decision contract

Each scene contains items of capacity one, with an exact answer image, an eligibility group, a target label, a bit and an observed summary. The image within its scene must determine the group, label and bit, but need not determine the summary. For PushT these are the RGB class, isolated pusher class, isolated T class, final pulse and a suffix of the pulse flags. Repeated images can come from distinct commands. The observer gets scene, the query summary and the **unordered pair of answer images**. It knows the sampling law. No command indices, competing command or pair weights are passed as side information.

Within a scene the matched test M allows every pair with equal group and distinct target. The comparison X permits opposite bits. Both use nonnegative undirected pair mass, symmetric queries and equal exposure per item across tests. Let K be total retained query mass per test, twice the undirected weight, with no item above one. K need not be maximal. Fix a law in advance of scoring. A restricted oracle chooses one displayed image for each observable input. Its best accuracy on M is C. Study the minimum possible C over all designs at that K. The observer is allowed to adapt to each design.

## Re-pairing lemma

Let S(K) be the largest possible M query mass on edges joining **equal summaries** across all feasible paired designs at K. Then

    min C = 1 − S(K)/(2K)      for 0 < K ≤ Kmax.

**Proof.** For each scene and unordered image bank {a,b}, collect the endpoint weights for image a by summary h into u_h and for b into v_h. An edge of mass w contributes w to each of its two endpoints. These totals are equal after summing over h. The maximum correct mass at this bank is Σ_h max(u_h,v_h), so its minimum error mass is Σ_h min(u_h,v_h). Any same-summary edge accounts for at most its own contribution to that sum, and the total mass of such edges is bounded by the sum.

Conversely, redistribute M weight between the items of image a and those of b **within this bank**. For each h first match mass min(u_h,v_h) from the two sides using exactly the available item weights. Couple residuals in any order. Residual summary supports are disjoint. This preserves the bank-specific incidence of every item, hence all unit caps, X, the exposure equalities and K. Every replacement edge remains allowed because eligibility is constant on the observed image classes. The resulting same-summary edge weight equals the original error mass bank by bank. Maximizing over designs gives S(K)/2. Divide by K and subtract from one.

Thus chance for **every** rule choosing between the images is attainable exactly when S(K)=K. The largest such K equals the maximum under the explicit same-summary restriction. The argument would fail for hidden incompatibilities between items with the same displayed image or an observer that receives a branch identifier. The construction targets the oracle error. It need not preserve the score of a system with richer inputs. A lower bound on the best observer's accuracy is not a lower bound for each model.

## Computing the sharp curve

Use the two-layer weighted assignment construction from [the generic solver](utility/README.md). A matched-layer arc contributes (1,1) for equal summaries, (1,0) otherwise. A comparison-layer or slack arc contributes (0,0). Symmetrization and permutation decomposition identify the attainable pairs (K,S) with the convex hull of permutation totals, including the all-slack origin. A linear assignment maximizes any integer linear form uK+vS with exact dual checks. First maximize (n+1)K+S for n original items, then refine chords on the upper boundary. For endpoints (a,b),(c,d), maximize (b−d)K+(c−a)S. If no point lies above that chord it is sharp. Otherwise a supported point strictly between its endpoints splits the problem. Concavity and the supported endpoints exclude maximizers outside that interval when there is strict improvement. Integer abscissae give termination. Across independent scenes, take the available segments in decreasing slope order, splitting the last segment as needed. Within each scene slopes are already nonincreasing. This attains the global upper envelope because transferring available mass from a lower to a higher slope cannot hurt. Interpolate S, never the accuracy ratio, between vertices.

| Panel | Upper boundary vertices (K,S) for the final two flags | Minimum attainable ceiling at maximum K |
|---|---|---:|
| First | (0,0), (50,50), (238,144), (240,144) | 7/10 |
| Second | (0,0), (60,60), (272,166), (276,166) | 193/276 |

For example, the first panel can retain at most 50 of 1,280 query units at chance. At mass 100, S=75, so even the most restrictive design at that mass permits a 62.5% two-flag oracle. At maximum common coverage, every admissible design permits at least 70% on the first panel and 69.93% on the second. The corresponding unavoidable errors for the oracle are at most 30% and 30.07%. The two-flag radius rule can fall below this number. On the second panel its range of 192/276 to 195/276 straddles 193/276. The latter is a minimum over design-specific optima. It is not a performance bound for every individual heuristic. These findings characterize the fixed panels, without population confidence claims.

## Cancellation is possible

The conclusion about necessity concerns the **achievable weight**. Some optimal designs mix unequal summaries and still give exactly chance. In the first panel, scene 126, give M edges (11000,10010) and (00110,10100) weight 1/2 each and (10001,00101) weight 1. In X connect each of the first two items to 10001 and each of the next two to 00101 with weight 1/2. The endpoint exposures agree and K=4. Each visible input ties. The unequal-summary edges can be replaced by (11000,10100) and (00110,10010), still with weights 1/2. This shows why cancellation and the optimality of equal-summary pairing are compatible.

An independent direct check puts one error variable under the two endpoint totals for each observable cell. Under the maximum chance weight, the largest total exposure that can be allocated to unequal-summary edges is 19 of 50 and 22 of 60, respectively. This remaining flexibility does not increase either chance maximum. Run **python -B direct.py** with SciPy for a separate implementation checking primal and dual optimality by integer arithmetic.

## Reproduce

From transfer/ run **python -B utility/frontier.py visual/first_two.csv**. Add **--mass 100** to query the bound. Input columns are scene,id,image,group,target,bit,view as defined above. The tool requires the standard library and sibling fixed_switch.py. The view is the complete summary. Include the bit in that field when it is visible, it is not added automatically. A zero-coverage problem returns undefined. The CLI rejects inputs that fail image-class eligibility or bit invariance. See visual/tradeoff.csv for suffixes of length 1–5 and the indicator of command 00011 (coded as width 0). The indicator gives the same first-panel curve. On the second panel the curves agree through K = 272 and differ above it. Earlier two-bit, phase and visual rules used both panels for development, and no additional primary outcomes are implied.
