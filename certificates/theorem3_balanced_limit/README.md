# Balanced-state limiting coefficient certificate

This certificate covers the L=2 case of Theorem 3 (“Action reversal at balance”). Section A.2 of [Online Resource 1](../../supplementary/Online_Resource_1.pdf) gives the proof. The exact inputs, quadrature and stopping-envelope predicates below certify limiting coefficients only. They do not certify finite-budget action gaps.

## Files and inputs

The frozen scripts retain their historical filenames. Paths below are relative to this directory. The [repository checksum list](../../SHA256SUMS) uses paths relative to the repository root.

- `source/commit_boundary_coefficient.py`: frozen rational interval implementation of the one-read coefficient, including successor paid replacement and early acceptance.
- `source/quality_risk.py`: its frozen rational Gaussian probability primitives. The coefficient script imports its functions directly.
- `source/observe_first_classification.py`: exact rational predicates connecting the coefficients to the proved adaptive stopping envelope.
- `coefficient_input.json`, SHA-256 `7e7ddb1f79a8be216414d043e38090047c1084bf15faf90fa92b2fe2737a1c3f`: immutable original coefficient report.
- `classification_reference.json`: immutable reference classification.
- `coefficient/report.json` and `classification/report.json` contain the archived quadrature and exact predicate results, respectively. Their `command` fields record the original invocations.
- `primitive_and_envelope_tests.log`: seven targeted tests (primitive diagnostics, input guards, variance identity and exact integer envelope).

The frozen profile uses λ=1/4, θ=1/2, D=0 and normalized means x=0 and x=3. The paper writes ℓ for the code field `lambda`, w₁ and w₂ for the screening variances v₁ and v₂, and k₂ and A₂ for the coefficient K and slope A below. Radii are a_j=√(1/2+j), j=0,1,2. The screening variances are η=4, v₁=4/5 and v₂=4/9. A concrete finite r, H and target are not inputs to this limiting calculation.

## Reproduction

From this directory, choose output directories that do not already exist:

```sh
python3 source/commit_boundary_coefficient.py --cells 1000 --output replay_new
python3 source/observe_first_classification.py --input coefficient_input.json --output classification_new
cd source
python3 -B -m unittest -v test_commit_boundary_coefficient.PrimitiveTests test_observe_first_classification
```

Both scripts refuse existing output directories. The classification script deliberately checks the original input digest. A fresh report has new provenance fields and must first be compared against the original report's `cases`. Arithmetic and result fields must agree. Timestamps, command paths and environments need not.

## Integral, rounding and tail map

Write p_a(z)=Pr(|z+Z|≤a), Z standard normal. `masses_and_direction` computes integrated Gaussian-window union masses U_j and their directional derivatives μ_j as defined in “Two spare readings” in Section A.2. Its two overlap terms are

- J=2∫ from b to ∞ p_a(z)p_c(z) dz, where a=a₀, b=a₁, c=a₂.
- The directional derivative of that integral, with integrand explicitly given by `jdot` in the same function.

The code integrates whole-cell interval enclosures from b.upper to 8, using 1,000 cells per integral. The omitted irrational-endpoint strip [b.lower,b.upper] is bounded separately. For q_a=Φ(a.upper−8) and q_c=Φ(c.upper−8), the tail bounds are

```text
J tail <= 4 a.upper q_a
|J directional tail| <= 4 [
  phi(8-a.upper) + (2 a.upper + 1/a.lower) q_a
  + phi(8-c.upper) + (2 c.upper + 1/c.lower) q_c
]
```

All inputs are Fractions. Signed products take all four endpoint products. Interval division rejects any denominator containing zero. Basic operations round outward to denominator 10^14. Radius square roots use denominator 10^10. Gaussian primitives and normalization use finer rational enclosures. Exponentials use alternating series after range reduction. Normal probabilities use the frozen exact series, π and square-root bounds. The output's decimal/float displays are for reading only. Sign tests use rational endpoints.

`threshold` brackets each positive screening root on [0,8] and performs 32 separately signed bisection steps for each endpoint. The analytic threshold argument in Section A.2 supplies the crossing structure. Interval signs enclose its location.

`_coefficient_from_masses` implements the two-stage successor Bellman recursion F₀,F₁,F₂ and its sensitivities g_j=∂F₂/∂U_j. Its nonnegative conditional-normal integrands are integrated on [0,h_outer.lower], with the remaining threshold strip enclosed. The returned coefficient is K=Σ g_j μ_j.

## Output fields and mathematical scope

| JSON field | Meaning |
|---|---|
| `mass_data.radii/mass/direction` | a_j, U_j, μ_j |
| `mass_data.union_overlap_integral` | J enclosure |
| `mass_data.union_overlap_direction_integral` | directional J enclosure |
| `mass_data.derivative_tail_absolute_upper` | absolute derivative tail bound |
| `first_screen_threshold/terminal_screen_threshold/outer_screen_threshold` | positive root brackets |
| `sensitivities` | g₀,g₁,g₂ |
| `coefficient_enclosure` | one-read S²-scale coefficient K |
| classification `slope_strict_lower_bound` | A ≥ 4 g₀/a₀ > 0 |
| classification `zero_lt_K_lt_slope/K_strictly_negative` | exact sign and envelope predicates |

The coefficient intervals are [0.05394693604366,0.05585544940712] at x=0 and [−0.04369767987646,−0.04293272843397] at x=3. Together with the adaptive-stopping proof, 0<K(0)<A(0) and K(3)<0 make the maximizing forced-read count equal to one in the integer envelope qK−Aq(q−1)/2. This justifies the full observe-first limiting comparison. A negative one-read coefficient alone would not justify it.

This replay shares the original arithmetic implementation. It is not an independent implementation audit, a finite-r cutoff, a finite mean-interval width, a global Bellman solution or a novelty certification. The analytic uniform expansion, far-count bounds and adapted stopping estimates remain separate proof obligations in the paper.

The archived reports match `coefficient_input.json` and `classification_reference.json` in all 206 coefficient-case leaf fields and all 30 classification-case leaf fields, respectively, including their rational enclosures and sign predicates. The `source_sha256` entries match the five files in `source/`. The field counts include descriptive and display fields and do not count independent mathematical claims.
