"""Derive exact center-state predicates for the adaptive stopping limit.

This reads an already sealed rational coefficient report. It does not certify
a finite-r cutoff or solve a finite-r Bellman equation. Transfer to adaptive
actions depends on the separately proved stopping-envelope theorem.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parent
EXPECTED_REPORT_SHA256 = "7e7ddb1f79a8be216414d043e38090047c1084bf15faf90fa92b2fe2737a1c3f"


def envelope(k, slope, minimum=0):
    """Exact supremum of q*k-slope*q*(q-1)/2 over integer q>=minimum."""
    if not isinstance(k, F) or not isinstance(slope, F):
        raise TypeError("Exact Fraction coefficients required")
    if slope <= 0 or type(minimum) is not int or minimum < 0:
        raise ValueError("Positive slope and nonnegative integer minimum required")
    ratio = k / slope
    floor = ratio.numerator // ratio.denominator
    candidates = sorted({minimum, max(minimum, floor), max(minimum, floor + 1)})
    values = {q: q*k - slope*q*(q-1)/2 for q in candidates}
    best = max(values.values())
    return {"value": best, "maximizers": [q for q in candidates if values[q] == best]}


def derive(data, digest):
    if digest != EXPECTED_REPORT_SHA256:
        raise ValueError("Unexpected sealed coefficient report")
    cases = data["cases"]
    if [c["mean_over_sigma"] for c in cases] != ["0", "3"]:
        raise ValueError("Unexpected normalized means")
    rows = []
    for case in cases:
        if case["theta"] != "1/2" or case["lambda"] != "1/4" or case["D"] != 0:
            raise ValueError("Unexpected coefficient profile")
        k = case["coefficient_enclosure"]
        lo, hi = F(k["lower"]), F(k["upper"])
        if lo > hi:
            raise ValueError("Reversed coefficient enclosure")
        g0_lower = F(case["sensitivities"][0]["lower"])
        a0_upper = F(case["mass_data"]["radii"][0]["upper"])
        if g0_lower <= 0 or a0_upper <= 0:
            raise ValueError("Positive sensitivity and radius required")
        # U0=2*a0. A=dK_D/dD=2*sum_j g_j*sum_l Uj_a_l/a_l.
        # Every omitted summand is positive, so 4*g0/a0 is a strict lower bound.
        slope_lower = 4*g0_lower/a0_upper
        if lo > 0 and hi < slope_lower:
            status = "OBSERVE_STRICTLY_BETTER_EVENTUALLY"
            leading_forced_reads = 1
            adaptive_coefficient = (lo, hi)
            total_coefficient = (lo, hi)
        elif hi < 0:
            status = "COMMIT_STRICTLY_BETTER_THAN_ALL_OBSERVE_FIRST_EVENTUALLY"
            leading_forced_reads = 1
            adaptive_coefficient = (lo, hi)
            total_coefficient = (F(0), F(0))
        else:
            status = "UNRESOLVED"
            leading_forced_reads = None
            adaptive_coefficient = None
            total_coefficient = None
        rows.append({
            "mean_over_sigma": case["mean_over_sigma"],
            "coefficient": (lo, hi), "slope_strict_lower_bound": slope_lower,
            "zero_lt_K_lt_slope": lo > 0 and hi < slope_lower,
            "K_strictly_negative": hi < 0,
            "status": status, "forced_read_leading_maximizing_count": leading_forced_reads,
            "adaptive_forced_read_coefficient_enclosure": adaptive_coefficient,
            "unrestricted_value_minus_commit_coefficient_enclosure": total_coefficient,
            "open_mean_neighborhood_exists_by_continuity": status != "UNRESOLVED",
            "explicit_neighborhood_width": None, "computable_r_cutoff": None})
    return rows


def encode(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    return value


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data_bytes = args.input.read_bytes()
    digest = sha256(data_bytes).hexdigest()
    rows = derive(json.loads(data_bytes), digest)
    names = ("observe_first_classification.py", "test_observe_first_classification.py")
    sources = {name: (ROOT/name).read_bytes() for name in names}
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot = args.output/"source_snapshot"
    snapshot.mkdir()
    for name, content in sources.items():
        (snapshot/name).write_bytes(content)
    (args.output/"coefficient_input.json").write_bytes(data_bytes)
    if any((ROOT/name).read_bytes() != content for name, content in sources.items()):
        raise RuntimeError("Source changed during derivation")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ADAPTIVE_STOPPING_LIMIT_PREDICATES_CERTIFIED_PROOF_DEPENDENT",
        "cases": rows, "input_sha256": digest,
        "source_sha256": {name: sha256(content).hexdigest() for name, content in sources.items()},
        "environment": {"python": sys.version, "platform": platform.platform()},
        "command": sys.argv, "seed": "not applicable: exact rational predicates",
        "scope": {
            "requires_adaptive_stopping_envelope_theorem": True,
            "independent_coefficient_quadrature": False, "finite_r_numeric_gap": False,
            "all_means_stopping_boundary": False, "finite_r_exact_read_count_policy": False,
            "field_originality_pass": False}}
    (args.output/"report.json").write_text(json.dumps(encode(report), indent=2)+"\n")
    print(json.dumps(encode(rows), indent=2))


if __name__ == "__main__":
    main()
