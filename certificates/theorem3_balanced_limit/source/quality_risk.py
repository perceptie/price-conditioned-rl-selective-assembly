"""Rational certificates for the individual AND group voltage quality rule.

This is a conditional independent-Gaussian calculation, not an ARIAC rollout.
All probability enclosures use rational arithmetic, including pi, square roots,
normal CDF remainders, bin masses, and discrete convolutions. Floats are display
values only. Truncated-normal convolution and interval bounds are not new methods.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
DEN = 10**20
INDIVIDUAL = F(1, 5)
TOTAL = F(3, 20)
PRIOR_VARIANCE = F(1, 100)
NOISE_VARIANCE = F(1, 400)
POST_VARIANCE = F(1, 500)


@dataclass(frozen=True)
class Bounds:
    lower: F
    upper: F

    def __post_init__(self):
        if self.lower > self.upper:
            raise ValueError("Reversed enclosure")

    @property
    def width(self):
        return self.upper - self.lower

    def probability(self):
        return Bounds(max(F(0), self.lower), min(F(1), self.upper))


def outward(bounds: Bounds, denominator: int = DEN) -> Bounds:
    """Round OUTWARD onto a common rational grid, never using floating point."""
    if denominator <= 0:
        raise ValueError("Positive denominator required")
    lo = bounds.lower.numerator * denominator // bounds.lower.denominator
    hi = -((-bounds.upper.numerator * denominator) // bounds.upper.denominator)
    return Bounds(F(lo, denominator), F(hi, denominator))


def atan_bounds(x: F, tolerance: F) -> Bounds:
    if not 0 < x < 1 or tolerance <= 0:
        raise ValueError("Require 0 < x < 1 and positive tolerance")
    total, power, n = F(0), x, 0
    while True:
        total += (-1 if n % 2 else 1) * power / (2*n+1)
        power *= x*x
        n += 1
        remainder = power / (2*n+1)
        if remainder <= tolerance:
            other = total + (-1 if n % 2 else 1) * remainder
            return Bounds(min(total, other), max(total, other))


@lru_cache(None)
def pi_bounds() -> Bounds:
    """Machin identity plus two exact alternating-series enclosures."""
    eps = F(1, 10**50)
    a, b = atan_bounds(F(1, 5), eps), atan_bounds(F(1, 239), eps)
    return Bounds(16*a.lower-4*b.upper, 16*a.upper-4*b.lower)


def sqrt_bounds(x: F, denominator: int = 10**40) -> Bounds:
    if x < 0 or denominator <= 0:
        raise ValueError("Nonnegative radicand and positive denominator required")
    scaled_numerator = x.numerator * denominator**2
    root = isqrt(scaled_numerator // x.denominator)
    lower = F(root, denominator)
    upper = lower if root*root*x.denominator == scaled_numerator else F(root+1, denominator)
    return Bounds(lower, upper)


def integral_series_bounds(u: F, tolerance: F = F(1, 10**40)) -> Bounds:
    """Enclose integral_0^1 exp(-u*t*t/2) dt.

    The integrated Taylor term is (-u/2)^n / (n! (2n+1)). We stop
    only after the remaining magnitudes decrease and the first omitted term
    is small. The exact partial sum and that term bracket the infinite sum.
    """
    if u < 0 or tolerance <= 0:
        raise ValueError("Nonnegative u and positive tolerance required")
    if u == 0:
        return Bounds(F(1), F(1))
    total, magnitude, n = F(1), F(1), 0
    while True:
        following = magnitude * u * (2*n+1) / (2*(n+1)*(2*n+3))
        # The ratio of every later pair is <= u / (2*(n+2)).
        if following <= tolerance and u <= 2*(n+2):
            other = total + (-1 if (n+1) % 2 else 1) * following
            return Bounds(min(total, other), max(total, other))
        n += 1
        magnitude = following
        total += (-1 if n % 2 else 1) * magnitude


@lru_cache(None)
def normal_cdf(delta: F, variance: F) -> Bounds:
    """Enclose P(N(0, variance) <= delta), rounded outward to DEN.

    For delta^2/variance <= 100 use exact integrated Taylor bounds and
    Machin/isqrt normalization. Beyond that, a Chernoff upper tail bound
    exp(-u/2) <= (1+u/(2m))^-m, m=4096, gives a valid wider enclosure.
    No claim that every tail enclosure has the same prescribed width.
    """
    delta, variance = F(delta), F(variance)
    if variance <= 0:
        raise ValueError("Positive variance required")
    if delta < 0:
        positive = normal_cdf(-delta, variance)
        return Bounds(1-positive.upper, 1-positive.lower)
    if delta == 0:
        return Bounds(F(1, 2), F(1, 2))
    u = delta*delta/variance
    if u > 100:
        m = 4096
        tail = (1 + u/(2*m))**(-m)
        return outward(Bounds(1-tail, F(1))).probability()
    series = integral_series_bounds(u)
    pi = pi_bounds()
    root_lower = sqrt_bounds(2*pi.lower*variance).lower
    root_upper = sqrt_bounds(2*pi.upper*variance).upper
    if root_lower <= 0 or series.lower <= 0:
        raise ArithmeticError("Insufficient rational normalization precision")
    result = Bounds(F(1, 2) + delta*series.lower/root_upper,
                    F(1, 2) + delta*series.upper/root_lower)
    return outward(result).probability()


def normal_interval(mean: F, variance: F, left: F, right: F) -> Bounds:
    if left > right:
        raise ValueError("Reversed interval")
    a, b = normal_cdf(left-mean, variance), normal_cdf(right-mean, variance)
    return Bounds(max(F(0), b.lower-a.upper), min(F(1), b.upper-a.lower))


def independent_product(bounds) -> Bounds:
    lower = upper = F(1)
    for b in bounds:
        if b.lower < 0:
            raise ValueError("Nonnegative factors required")
        lower *= b.lower
        upper *= b.upper
    return Bounds(lower, upper)


def posterior(sample_mean: F, count: int = 1) -> tuple[F, F]:
    if count < 1:
        raise ValueError("At least one valid independent observation required")
    variance = 1/(1/PRIOR_VARIANCE + count/NOISE_VARIANCE)
    return variance*count*sample_mean/NOISE_VARIANCE, variance


def analytic_quality(means: tuple[F, ...], variances: tuple[F, ...]) -> dict:
    """Union/intersection bounds; exact source rule includes BOTH thresholds."""
    if not means or len(means) != len(variances):
        raise ValueError("Nonempty matched marginal parameters required")
    individual = tuple(normal_interval(m, v, -INDIVIDUAL, INDIVIDUAL)
                       for m, v in zip(means, variances))
    mass = independent_product(individual)
    summed = normal_interval(sum(means, F(0)), sum(variances, F(0)), -TOTAL, TOTAL)
    lower = max(F(0), summed.lower - sum((1-p.lower for p in individual), F(0)))
    upper = min(summed.upper, mass.upper)
    return {"means": means, "variances": variances, "sum_mean": sum(means, F(0)),
            "sum_variance": sum(variances, F(0)), "sum_only": summed,
            "individual_probabilities": individual, "all_individual_mass": mass,
            "quality": Bounds(lower, upper)}


def integer_convolution(a: list[int], b: list[int]) -> list[int]:
    result = [0]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            result[i+j] += x*y
    return result


def grid_quality(means: tuple[F, ...], variances: tuple[F, ...], step: F,
                 total_limit: F = TOTAL) -> dict:
    """Certified midpoint-bin enclosure of the UNNORMALIZED clipped convolution.

    Each legal cell lies within step/2 of its bin midpoint. For k cells,
    eta=k*step/2. Center sums inside [-b+eta,b-eta] certify success, while
    center sums outside [-b-eta,b+eta] certify failure. Bin masses are interval
    CDF differences on DEN; integer convolution never introduces rounding.
    """
    if not means or len(means) != len(variances) or step <= 0 or total_limit < 0:
        raise ValueError("Invalid group or grid")
    bins = 2*INDIVIDUAL/step
    if bins.denominator != 1:
        raise ValueError("Grid must exactly partition the individual legal interval")
    bins = int(bins)
    lower, upper = [1], [1]
    for mean, variance in zip(means, variances):
        lo, hi = [], []
        for j in range(bins):
            left = -INDIVIDUAL+j*step
            mass = normal_interval(mean, variance, left, left+step)
            l, u = mass.lower*DEN, mass.upper*DEN
            if l.denominator != 1 or u.denominator != 1:
                raise ArithmeticError("CDF mass is not on the declared integer grid")
            lo.append(int(l))
            hi.append(int(u))
        lower = integer_convolution(lower, lo)
        upper = integer_convolution(upper, hi)
    k = len(means)
    denominator = DEN**k
    eta = k*step/2
    origin = k*(-INDIVIDUAL+step/2)
    lower_success = sum(p for j, p in enumerate(lower)
                        if abs(origin+j*step)+eta <= total_limit)
    upper_success = sum(p for j, p in enumerate(upper)
                        if abs(origin+j*step) <= total_limit+eta)
    return {"step": step, "bins_per_cell": bins, "group_bins": len(lower),
            "rounding_radius": eta, "mass": Bounds(F(sum(lower), denominator),
                                                      min(F(1), F(sum(upper), denominator))),
            "quality": Bounds(F(lower_success, denominator),
                               min(F(1), F(upper_success, denominator))),
            "bin_probability_denominator": DEN}


def intersect(a: Bounds, b: Bounds) -> Bounds:
    return Bounds(max(a.lower, b.lower), min(a.upper, b.upper))


def encode(value):
    if isinstance(value, Bounds):
        return {"lower": str(value.lower), "upper": str(value.upper),
                "width": str(value.width),
                "display": {"lower": float(value.lower), "upper": float(value.upper)}}
    if isinstance(value, F):
        return str(value)
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(v) for v in value]
    return value


def save(path: Path, value):
    path.write_text(json.dumps(encode(value), ensure_ascii=False, indent=2)+"\n")


def make_report() -> dict:
    a_means = (F(0),)*4
    b_means = (F(9, 50), -F(9, 50))*2
    a = analytic_quality(a_means, (POST_VARIANCE,)*4)
    b = analytic_quality(b_means, (POST_VARIANCE,)*4)
    separation = a["quality"].lower-b["quality"].upper
    if a["sum_only"] != b["sum_only"] or separation <= F(7017, 10000):
        raise ArithmeticError("The exact rational counterexample did not certify")
    # Genuine one-step routing comparison: the SAME current N(0,.002) cell
    # completes either one of two three-cell groups. No claim about later orders.
    route_a = a
    route_b = analytic_quality((F(9, 50), -F(9, 50), F(0), F(0)), (POST_VARIANCE,)*4)
    if route_a["sum_only"] != route_b["sum_only"] or route_a["quality"].lower <= route_b["quality"].upper:
        raise ArithmeticError("One-step route ranking did not certify")
    grids = []
    definitions = (("A", a_means, (POST_VARIANCE,)*4),
                   ("B", b_means, (POST_VARIANCE,)*4),
                   ("unselected_prior", a_means, (PRIOR_VARIANCE,)*4))
    for name, means, variances in definitions:
        analytic = analytic_quality(means, variances)
        for step in (F(1, 100), F(1, 200)):
            grid = grid_quality(means, variances, step)
            combined = intersect(analytic["quality"], grid["quality"])
            grids.append({"group": name, "analytic": analytic, "grid": grid,
                          "combined_quality": combined,
                          "sum_only_overstatement_lower": max(F(0), analytic["sum_only"].lower-combined.upper)})
    prior = grids[-1]
    if prior["sum_only_overstatement_lower"] <= 0:
        raise ArithmeticError("The prior group bias was not separated at the prescribed resolution")
    return {"status": "CONDITIONAL_GAUSSIAN_QUALITY_CORRECTNESS_CERTIFICATE_NOT_NOVEL_METHOD",
            "counterexample": {"A": a, "B": b, "sum_distributions_identical": True,
                               "quality_separation_lower": separation,
                               "required_separation": F(7017, 10000)},
            "one_step_route": {"A": route_a, "B": route_b, "sum_scores_identical": True,
                               "certified_choice": "A", "advantage_lower": route_a["quality"].lower-route_b["quality"].upper,
                               "scope": "same current cell; either group has three placed cells; quality reward for this completion only; equal costs and no future cells in this decision"},
            "grid_cases": grids, "pi_enclosure": outward(pi_bounds(), 10**40),
            "certificate_arithmetic": "all comparisons and enclosures use integers/Fraction; display decimals are not certificate inputs"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("quality_risk.py", "test_quality_risk.py"):
        shutil.copy2(ROOT/name, args.output/name)
    started = perf_counter()
    test = subprocess.run([sys.executable, "-B", "-m", "unittest", "-v", "test_quality_risk"],
                          cwd=ROOT, capture_output=True, text=True)
    (args.output/"tests.log").write_text(test.stdout+test.stderr)
    if test.returncode:
        raise RuntimeError("Quality-certificate tests failed; output retained")
    contract = {"prior_variance": PRIOR_VARIANCE, "independent_noise_variance": NOISE_VARIANCE,
                "one_valid_sample_posterior_variance": POST_VARIANCE,
                "posterior_mean_factor": F(4, 5), "individual_limit": INDIVIDUAL, "four_sum_limit": TOTAL,
                "source": "ARIAC 2025.1.0 voltage parameters/rule only; commit d16c7b9240675f96f266b8e95411d2b9771af33c",
                "assumptions": ["independent cell priors with known parameters", "independent effective noise draws across cells and samples",
                                "no shared offset, seed-alignment shortcut or stale/duplicate cache", "placed cells are not remeasured or revealed",
                                "voltage subrule only; other quality conditions are outside this diagnostic"],
                "scope": "conditional analytic posterior states, not an observed native rollout or platform-calibrated risk",
                "representation": "unnormalized convolution of cell posterior restricted to individual legal interval; not normalized conditional-success densities",
                "CDF_certificate": "Machin pi bounds; integer-square-root bounds; integrated exponential alternating series for squared standardized distance <=100; rational Chernoff bound otherwise; outward rational-grid rounding",
                "grid_certificate": "CDF interval bin masses; exact nonnegative integer convolutions; midpoint error radius k*h/2; no Monte Carlo",
                "literature_boundary": {"truncated_convolution": "https://doi.org/10.1016/j.cie.2015.12.014",
                                        "state_aggregation": "https://cs.brown.edu/people/tdean/publications/archive/GivanetalAIJ-03.pdf"},
                "claims_excluded": ["new convolution or aggregation theorem", "smaller exact parameter dimension", "policy or throughput improvement",
                                    "native ROS measurement validity", "practical or numerical-performance advantage"]}
    save(args.output/"contract.json", contract)
    report = make_report()
    save(args.output/"report.json", report)
    save(args.output/"environment.json", {"python": sys.version, "platform": platform.platform(),
         "command": sys.argv, "completed_utc": datetime.now(timezone.utc).isoformat(),
         "tests_exit_code": test.returncode, "elapsed_including_tests_seconds": perf_counter()-started,
         "random_seeds": "not applicable; exact rational deterministic enclosures"})
    save(args.output/"hashes.json", {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.iterdir()) if p.is_file()})
    print(json.dumps({"output": str(args.output), "counterexample_separation_lower":
                      float(report["counterexample"]["quality_separation_lower"]),
                      "one_step_route": report["one_step_route"]["certified_choice"],
                      "prior_sum_only_overstatement_lower": float(report["grid_cases"][-1]["sum_only_overstatement_lower"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
