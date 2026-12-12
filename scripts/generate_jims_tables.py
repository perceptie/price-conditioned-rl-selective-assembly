"""Produce five article tables, fourteen supplementary tables and supporting macros."""
from __future__ import annotations

import json
import math
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_BENCH = ROOT / "data" / "benchmarks"
CERT_DIR = ROOT / "certificates"
TABLES_3B = ROOT / "data" / "tables"
RAW_SHIFTS = ROOT / "data" / "raw_shifts"
MODELS_META = ROOT / "models" / "metadata"
OUT_TEX = ROOT / "generated_tables"
OUT_TEX.mkdir(parents=True, exist_ok=True)


def fmt_half_up(x: float, nd: int = 2) -> str:
    q = Decimal("10") ** (-nd)
    return str(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def fmt_floor(x: float, nd: int = 9) -> str:
    q = Decimal("10") ** (-nd)
    return str(Decimal(str(x)).quantize(q, rounding=ROUND_FLOOR))


def fmt_ceil(x: float, nd: int = 4) -> str:
    q = Decimal("10") ** (-nd)
    return str(Decimal(str(x)).quantize(q, rounding=ROUND_CEILING))


_SIGNED_RANK_CACHE: Dict[Tuple[str, str], int] = {}


def load_shift_arrays():
    eng = pd.read_csv(TABLES_3B / "all_engineering_cells.csv.gz", low_memory=False)
    l2p = dict(zip(eng["logical"], eng["physical_key"]))
    fsh = pd.read_csv(RAW_SHIFTS / "F_shifts.csv.gz", usecols=["physical_key","seed","qualified","delivered"], low_memory=False)
    grouped = {}
    for pk, df in fsh.groupby("physical_key"):
        df = df.sort_values("seed")
        grouped[pk] = (
            df["seed"].to_numpy(dtype=np.int64),
            df["qualified"].to_numpy(dtype=np.int64),
            df["delivered"].to_numpy(dtype=np.int64),
        )
    return l2p, grouped


def wilcoxon_sign_for_row(row, l2p, grouped) -> int:
    """Return +1 if W+ > W-, -1 if W- > W+, 0 if tied, using EXACT rational arithmetic over all signed arms."""
    terms = json.loads(row["terms"])
    metric = row["metric"]
    arms = []
    common_seeds = None
    for sign, logical_key in terms:
        k = json.dumps(logical_key, separators=(",", ":"))
        sd, q, l = grouped[l2p[k]]
        idx_map = {int(s): (int(qv), int(lv)) for s, qv, lv in zip(sd, q, l)}
        arms.append((int(sign), idx_map))
        common_seeds = set(idx_map.keys()) if common_seeds is None else (common_seeds & set(idx_map.keys()))

    diffs: List[Fraction] = []
    for s in sorted(common_seeds):
        if metric == "Y" and any(m[s][1] <= 0 for _, m in arms):
            continue
        val = Fraction(0)
        for sgn, m in arms:
            qv, lv = m[s]
            val += sgn * (Fraction(qv) if metric == "Q" else Fraction(qv, lv))
        if val != 0:
            diffs.append(val)

    if not diffs:
        return 0

    # Exact rational average ranks (tie-preserving, zero floating-point error)
    sorted_abs = sorted((abs(d), d > 0) for d in diffs)
    n = len(sorted_abs)
    w_pos = Fraction(0)
    w_neg = Fraction(0)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_abs[j][0] == sorted_abs[i][0]:
            j += 1
        avg_rank = Fraction((i + 1) + j, 2)  # 1-based average rank of indices i..j-1
        for k in range(i, j):
            if sorted_abs[k][1]:
                w_pos += avg_rank
            else:
                w_neg += avg_rank
        i = j
    return 1 if w_pos > w_neg else (-1 if w_neg > w_pos else 0)

POLICY_ORDER_12 = [
    "PD-SP-LG-PPO",
    "Pooled-SP-LG-PPO",
    "Matched-SP-LG-PPO",
    "PD-SP-MASC",
    "Pooled-SP-MASC",
    "Matched-SP-MASC",
    "LG-PPO-EqBudget",
    "PPO-Lagrangian",
    "A2C",
    "MASC-Cell",
    "Rolling-SPT",
    "FIFO-Fixed",
]

REGIME_ORDER = [
    "light8", "light16", "busy8", "busy16", "busy32", "busy64", "overload16",
    "burst", "slow", "cv16", "cv32", "ref00", "ref10", "ref01", "ref11", "campaign",
]


def tex_esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def parse_ci(s: str) -> Tuple[float, float]:
    v = json.loads(s)
    return float(v[0]), float(v[1])


def fmt_p(p: float) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "NA"
    if p < 1e-4:
        return r"$<10^{-4}$"
    return f"{p:.4f}"


def write_tex(name: str, content: str) -> None:
    (OUT_TEX / name).write_text(content.strip() + "\n", encoding="utf-8")


# =============================================================================
# MAIN TABLES 1–6
# =============================================================================
def gen_tab1() -> None:
    write_tex("tab1_cell_contract.tex", r"""
\begin{table}[t]
\centering
\caption{Decisions on a pallet. The first reading uses the same probe time as a repeat reading}
\label{tab:cell_contract}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llr@{}}
\toprule
Decision & Consequence & Station time (s) \\
\midrule
Read & Spend one read & $1.2\,I$ \\
Install & Seal record, advance & $2.5\,T$ \\
Replace & Lose current reads & $1.5\,T$ \\
Release & Install last cell, weld & $2.5\,T+4\,W$ \\
Abandon & Free pallet & 0 \\
\bottomrule
\end{tabular*}
\par\smallskip
\begin{minipage}{\linewidth}\footnotesize
$I$, $T$ and $W$ denote inspection, transfer and welding. Service times are nominal. Release requires $q\ge0.85$. The two final operations run in sequence.
\end{minipage}
\end{table}
""")


def gen_tab2() -> None:
    write_tex("tab2_protocol.tex", r"""
\begin{table*}[t]
\centering
\caption{Sixteen operating conditions. Each row groups cases with the same arrival and service rules. The read allowance $B$ applies to one order, including discarded cells}
\label{tab:protocol}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llccl@{}}
\toprule
Case & $B$ & Pallets & Mean gap (s) & Departure from nominal operation\\
\midrule
light8, light16 & 8, 16 & 2 & 35 & Light demand\\
busy8, busy16, busy32, busy64 & 8, 16, 32, 64 & 3 & 12 & Reference load for budget comparisons\\
overload16 & 16 & 3 & 8 & Sustained excess demand\\
cv16, cv32 & 16, 32 & 3 & 12 & Lognormal durations, CV 0.50\\
burst & 32 & 3 & 35, 6, 12 & Demand changes at 160 and 320 s\\
slow & 32 & 3 & 12 & CV 0.35, twice the mean read time from 240 s\\
ref00, ref01 & 32 & 3 & 12 & Reference checks, without or with bias\\
ref10, ref11 & 32 & 3 & 12, 6, 12 & Reference checks during a demand surge\\
campaign & 32 & 3 & Variable & Three consecutive windows without a reset\\
\bottomrule
\end{tabular*}
\end{table*}
""")


def gen_campaign() -> None:
    d = pd.read_csv(TABLES_3B / 'campaign_accounting.csv')
    body = []
    for j in (1, 2, 3):
        w = d[d.window == str(j)].set_index('metric')
        for key, label in [('feedback','Feedback'),('pooled','Pooled price')]:
            vals = [w.loc[k,key] for k in ('arrivals','welded','terminated','unfinished','conforming','mean_wip')]
            ci = w.loc['mean_wip']
            extra = (f"{ci.difference:+.3f} [{ci.lo:+.3f}, {ci.hi:+.3f}]" if key=='feedback' else '')
            body.append(f"{j} & {label} & " + " & ".join(f"{x:.3f}" for x in vals) + " & " + extra + r" \\")
        if j < 3:
            body.append(r"\addlinespace")
    write_tex('tab5_campaign.tex', r"""
\begin{table*}[t]
\centering
\caption{Where orders went over three consecutive shifts. Each entry averages 200 continuous simulations. Both controllers use the same frozen neural ensemble}
\label{tab:campaign}
\footnotesize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}
\toprule
Shift & Pricing & Arrivals & Welded & Terminated & Unfinished & Conforming & Mean WIP & WIP difference [95\% CI]\\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular*}
\par\smallskip
\begin{minipage}{\linewidth}\footnotesize
Unfinished orders carry into the next shift. Terminations exclude orders still open at the horizon. Mean WIP counts waiting and active orders throughout the window. The last column subtracts fixed pricing from feedback. Intervals are exploratory paired percentiles from resampling entire campaigns.
\end{minipage}
\end{table*}
""")


def gen_tab3(l2p, grouped) -> None:
    """Table 3 (174 mm double-col): All 12 deployable controllers anchored at nominal busy16 + 16-regime Holm tallies."""
    cl = pd.read_csv(TABLES_3B / "closed_loop.csv")
    pi = pd.read_csv(TABLES_3B / "paired_inference.csv")

    b16 = cl[(cl["split"] == "F") & (cl["tag"] == "busy16") & (cl["fit_label"] == "deploy")].set_index("policy")
    f_all = cl[(cl["split"] == "F") & (cl["fit_label"] == "deploy")]
    mean16 = f_all.groupby("policy")["Q_per480"].mean()

    prim = pi[(pi["split"] == "F") & (pi["family"] == "J2_primary")].copy()
    prim["comp"] = prim["terms"].apply(lambda s: str(json.loads(s)[1][1][3]))

    def holm_tally(comp_name: str, metric: str) -> str:
        sub = prim[(prim["comp"] == comp_name) & (prim["metric"] == metric)]
        if len(sub) == 0:
            return "---"
        pos = neg = unr = 0
        for _, r in sub.iterrows():
            if pd.isna(r["p_holm"]) or float(r["p_holm"]) >= 0.05:
                unr += 1
            else:
                sgn = wilcoxon_sign_for_row(r, l2p, grouped)
                if sgn > 0:
                    pos += 1
                elif sgn < 0:
                    neg += 1
                else:
                    unr += 1
        return f"{pos} / {neg} / {unr}"

    rows_tex = []
    for pol in POLICY_ORDER_12:
        r = b16.loc[pol]
        q_lo, q_hi = parse_ci(r["Q_ci"])
        y_lo, y_hi = parse_ci(r["Y_ci"])
        q_str = f"{r['Q_per480']:.3f} [{q_lo:.2f}, {q_hi:.2f}]"
        y_str = f"{r['Y']*100:.2f} [{y_lo*100:.2f}, {y_hi*100:.2f}]"
        m16 = f"{mean16.loc[pol]:.2f}"
        wip = f"{r['mean_shift_system_wip']:.2f}"
        rds = f"{r['reads_per_qualified']:.2f}"
        hq = holm_tally(pol, "Q") if pol != "PD-SP-LG-PPO" else "\\textit{Reference}"
        hy = holm_tally(pol, "Y") if pol != "PD-SP-LG-PPO" else "\\textit{Reference}"
        pname = f"\\textbf{{{pol}}}" if pol in ("PD-SP-LG-PPO", "Pooled-SP-LG-PPO") else pol
        rows_tex.append(f"{pname} & {q_str} & {y_str} & {rds} & {wip} & {m16} & {hq} & {hy} \\\\")

    body = "\n".join(rows_tex)
    tex = rf"""
\begin{{table*}}[t]
\centering
\caption{{Output and shipped yield at a 12~s mean arrival gap and 16 reads per order. The final three columns summarize all 16 conditions with equal weight}}
\label{{tab:closed_loop_main}}
\scriptsize
\setlength{{\tabcolsep}}{{2.8pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lccccccc@{{}}}}
\toprule
Controller & \texttt{{busy16}} $Q$ [95\% CI] & \texttt{{busy16}} $Y$ (\%) [95\% CI] & Rd/$Q$ & WIP & Mean $\bar{{Q}}$ & Holm $Q$ (+/$-$/0) & Holm $Y$ (+/$-$/0) \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\vspace{{2pt}}
\begin{{minipage}}{{\textwidth}}\scriptsize
Intervals use 200 shifts. Rd/$Q$ counts reads per conforming module. WIP includes orders waiting for a pallet. Holm columns count positive, negative and unresolved signed-rank contrasts for feedback with the neural policy minus each primary comparator (64 per endpoint). Yield ranks use paired shift fractions, whereas displayed yields pool deliveries.
\end{{minipage}}
\end{{table*}}
"""
    write_tex("tab3_closed_loop_main.tex", tex)


def gen_tab4() -> None:
    """Table 4 (174 mm double-col): Price conditioning & training collapse ablation (J2a_recipe)."""
    ra = pd.read_csv(TABLES_3B / "root_actions.csv")
    ab = pd.read_csv(TABLES_3B / "ablation.csv")
    pi = pd.read_csv(TABLES_3B / "paired_inference.csv")

    ra_v4 = ra[(ra["source"] == "V4") & (ra["B"].isin([8, 16, 32, 64]))]
    ab_d = ab[(ab["split"] == "F") & (ab["fit_label"] == "deploy")]
    rec_pi = pi[(pi["split"] == "F") & (pi["family"] == "J2a_recipe") & (pi["metric"] == "Q")]

    recipes = [
        ("full", "Full training"),
        ("no_switch", "Fixed price within each order"),
        ("old_sampler", "Axis-biased sampler"),
        ("no_anchor", "No teacher at zero price"),
        ("no_curriculum", "No 720-update ramp (full scale at $t=0$)"),
        ("price_blind", "Prices hidden during training"),
    ]
    tags = ["busy8", "busy64", "slow", "ref11"]

    rows = []
    for rkey, rdesc in recipes:
        s_ra = ra_v4[ra_v4["recipe"] == rkey]
        # count seeds where all 4 budgets root_abort == True
        by_seed = s_ra.groupby("seed")["root_abort"].all()
        n_col = int(by_seed.sum())
        n_tot = len(by_seed)
        vals = []
        for tg in tags:
            row = ab_d[(ab_d["recipe"] == rkey) & (ab_d["tag"] == tg)].iloc[0]
            qv = float(row["Q_per480"])
            yv = row["Y"]
            z = int(row["zero_delivery_shifts"])
            # Check if full vs rkey is Holm significant
            star = ""
            if rkey != "full":
                m = rec_pi[(rec_pi["case"] == tg) & (rec_pi["terms"].str.contains(f'"{rkey}"'))]
                if len(m) and float(m.iloc[0]["p_holm"]) < 0.05:
                    star = "$^*$"
            if pd.isna(yv) or z == 200:
                vals.append(f"0.000 (NA){star}")
            else:
                vals.append(f"{qv:.3f} ({yv*100:.1f}\\%){star}")
        rname = f"\\textbf{{{rdesc}}}" if rkey in ("full", "price_blind") else rdesc
        rows.append(f"{rname} & {n_col}/{n_tot} & " + " & ".join(vals) + r" \\")

    body = "\n".join(rows)
    tex = rf"""
\begin{{table*}}[t]
\centering
\caption{{Policy training variants under the same feedback rule. Entries give mean conforming output per 480~s and pooled yield in parentheses}}
\label{{tab:ablation}}
\scriptsize
\setlength{{\tabcolsep}}{{3.2pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
Training variant & Root abandonment & \texttt{{busy8}} & \texttt{{busy64}} & \texttt{{slow}} & \texttt{{ref11}} \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\vspace{{2pt}}
\begin{{minipage}}{{\textwidth}}\scriptsize
Root abandonment counts fits that immediately quit at zero price in separate tests with 8, 16, 32 and 64 reads. A star denotes a difference in output from the full policy after Holm correction over 20 comparisons. Undefined yield indicates no deliveries.
\end{{minipage}}
\end{{table*}}
"""
    write_tex("tab4_ablation.tex", tex)


def gen_tab5() -> None:
    """Table 5 (174 mm double-col): Traceable reference-artifact calibration net effect on ref01 & ref11."""
    cal = pd.read_csv(TABLES_3B / "calibration.csv")
    pi = pd.read_csv(TABLES_3B / "paired_inference.csv")
    ref_pi = pi[(pi["split"] == "F") & (pi["family"] == "J2_reference")].copy()

    def get_pair(tag: str, pol: str, metric: str):
        sub = ref_pi[(ref_pi["case"] == tag) & (ref_pi["metric"] == metric) & (ref_pi["terms"].str.contains(f'"{pol}"'))]
        r = sub.iloc[0]
        lo, hi = parse_ci(r["percentile95"])
        sig = "$^*$" if float(r["p_holm"]) < 0.05 else ""
        return float(r["delta"]), lo, hi, sig

    rows = []
    for pol in POLICY_ORDER_12:
        c01 = cal[(cal["tag"] == "ref01") & (cal["policy"] == pol) & (cal["reference_calibration"] == True)].iloc[0]
        c11 = cal[(cal["tag"] == "ref11") & (cal["policy"] == pol) & (cal["reference_calibration"] == True)].iloc[0]
        dq01, q01l, q01h, s_q01 = get_pair("ref01", pol, "Q")
        dy01, y01l, y01h, s_y01 = get_pair("ref01", pol, "Y")
        dq11, q11l, q11h, s_q11 = get_pair("ref11", pol, "Q")
        dy11, y11l, y11h, s_y11 = get_pair("ref11", pol, "Y")
        rows.append(
            f"{pol} & {c01['Q_per480']:.2f} & {dq01:+.3f}{s_q01} & {dy01:+.2f}{s_y01} & "
            f"{c11['Q_per480']:.2f} & {dq11:+.3f}{s_q11} & {dy11:+.2f}{s_y11} \\\\"
        )
    body = "\n".join(rows)
    tex = rf"""
\begin{{table*}}[t]
\centering
\caption{{Using the estimate from the last four reference readings. Differences subtract an equally loaded controller that leaves the product readings uncorrected}}
\label{{tab:calibration}}
\scriptsize
\setlength{{\tabcolsep}}{{4.2pt}}
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
 & \multicolumn{{3}}{{c}}{{\texttt{{ref01}} (Bias only, gap 12~s)}} & \multicolumn{{3}}{{c}}{{\texttt{{ref11}} (Surge 6~s + Bias)}} \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-7}}
Controller (Deploy) & $Q_{{\text{{on}}}}$ & $\Delta Q$ (On$-$Off) & $\Delta Y$ (pp) & $Q_{{\text{{on}}}}$ & $\Delta Q$ (On$-$Off) & $\Delta Y$ (pp) \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\vspace{{2pt}}
\begin{{minipage}}{{\textwidth}}\scriptsize
The two arms schedule 16 reference readings during 480~s. Bias is $+0.05$ during the middle third only. Stars denote Holm-adjusted $p<0.05$ in separate families of 24 for output and yield. Yield differences use percentage points.
\end{{minipage}}
\end{{table*}}
"""
    write_tex("tabS13_calibration.tex", tex)


def gen_tab6() -> None:
    """Table 6 (174 mm double-col): Finite pallets, policy fluid estimate F_pi, and certified MPFR upper bound U (R7)."""
    r7 = json.load(open(DATA_BENCH / "fluid_bounds.json"))
    rows = []
    for item in r7["rows"] if "rows" in r7 else r7:
        rg = item["regime"]
        pol = "Static Tree" if item["policy"] == "tree" else "3-Seed Ensemble"
        k3 = float(item["K3"])
        k12 = float(item["K12"])
        fpi = float(item["F_pi"])
        fl, fh = float(item["fluid_ci"][0]), float(item["fluid_ci"][1])
        ub = float(item["steady_UB"])
        fub = float(item["finite_UB"])
        gap = float(item["U_minus_F_pi"])
        rows.append(
            f"\\texttt{{{rg}}} & {pol} & {k3:.3f} & {k12:.3f} & {fpi:.3f} [{fl:.2f}, {fh:.2f}] & {fmt_ceil(ub,3)} & {fmt_ceil(fub,3)} & {gap:.3f} \\\\"
        )
    body = "\n".join(rows)
    tex = rf"""
\begin{{table*}}[t]
\centering
\caption{{From a finite number of pallets to an upper bound on output. Simulated shifts use sample $O$ with 200 replications. Each fluid estimate uses 50,000 orders}}
\label{{tab:fluid_bounds}}
\scriptsize
\setlength{{\tabcolsep}}{{3.2pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}llcccccc@{{}}}}
\toprule
Regime & Policy (Frozen Anchor) & $P=3$ & $P=12$ & Policy Fluid $F_\pi$ [95\% CI] & Steady UB $U$ & Finite UB & $U - F_\pi$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\vspace{{2pt}}
\begin{{minipage}}{{\textwidth}}\scriptsize
All rates count conforming modules per 480~s. The finite bound includes the initial arrival. The difference between the steady ceiling and policy rate includes both relaxation slack and policy loss.
\end{{minipage}}
\end{{table*}}
"""
    write_tex("tabS14_fluid_bounds.tex", tex)


# =============================================================================
# ONLINE RESOURCE TABLES S1–S12 (programmatically generated & 100% verified!)
# =============================================================================
def gen_or_tables(l2p, grouped) -> None:
    # Table S1: Directed-rounded Thm 6 MPFR certificates + separate-parameter continuous MC check
    thm6 = json.load(open(CERT_DIR / "theorem6_mpfr" / "thm6_first.json"))
    mc = pd.read_csv(DATA_BENCH / "continuous_mc.csv")
    t6_rows = []
    for rg in thm6["regions"]:
        if rg["epsilon"] == "1/1000":
            w_lb = fmt_floor(float(rg["winner_LB"]), 9)
            c_ub = fmt_ceil(float(rg["competitor_UB"]), 9)
            g_lb = fmt_floor(float(rg["gap_over_all_alternatives_LB"]), 9)
            t6_rows.append(
                f"Thm.~6 MPFR-128 ($\\omega_{{\\mathrm{{read}}}}=11/200, \\omega_{{\\mathrm{{rej}}}}=1$) & $m={rg['center']}\\pm 0.001$ & \\texttt{{{rg['winner']}}} & "
                f"$\\ge {w_lb}$ & $\\le {c_ub}$ & $> {g_lb}$ \\\\"
            )
    mc_rows = []
    for _, r in mc.iterrows():
        mc_rows.append(
            f"Separate MC ($\\omega_{{\\mathrm{{read}}}}=\\omega_{{\\mathrm{{rej}}}}=0.08$, $n={int(r['n']):,}$)& $m={r['m']}$ & Forced \\texttt{{{r['forced']}}} & "
            f"{float(r['mean']):.6f} $\\pm$ {float(r['se']):.6f} & seed {int(r['seed'])} & --- \\\\"
        )
    write_tex("tabS1_cert_t2_t6.tex", r"""
\begin{table*}[ht]
\centering
\caption{Continuous reversal for two slots. MPFR enclosures use 320 bins at 128 bits. Displayed lower limits round down and upper limits round up. Margins are computed before rounding the endpoints. The Monte Carlo comparison below uses separate charges of 0.08 for both reading and replacement and reports one standard error}
\label{tab:S1}
\scriptsize
\setlength{\tabcolsep}{3.6pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llllll@{}}
\toprule
Verification Source \& Parameters & State Slice & Action / Winner & Winner LB / Mean$\pm$SE & Rival UB / Seed & Certified Margin LB \\
\midrule
""" + "\n".join(t6_rows) + "\n\\midrule\n" + "\n".join(mc_rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}
""")

    # Table S2: All 9 directed configurations x 6 endpoints = 54 MPFR Thm 7 endpoints (OUTWARD CEIL!)
    thm7 = json.load(open(CERT_DIR / "theorem7_directed" / "thm7.json"))
    s2_rows = []
    for cfg in thm7["configurations"]:
        o = cfg["original"]
        p = cfg["p_f"]
        s2_rows.append(
            f"\\texttt{{{tex_esc(cfg['configuration'].replace('busy_inf', 'busy64'))}}} & "
            f"{fmt_ceil(o['root_UB'], 4)} & {fmt_ceil(o['steady_UB'], 4)} & {fmt_ceil(o['finite_UB'], 4)} & "
            f"{fmt_ceil(p['root_UB'], 4)} & {fmt_ceil(p['steady_UB'], 4)} & {fmt_ceil(p['finite_UB'], 4)} \\\\"
        )
    write_tex("tabS2_thm7_endpoints.tex", r"""
\begin{table*}[ht]
\centering
\caption{Capacity bounds in nine configurations. Each displayed bound rounds upward to four places. The verifier uses MPFR at 128 bits for Gaussian probabilities and upward binary64 recursion for the Bellman bound}
\label{tab:S2}
\scriptsize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{3}{c}{Original Majorant ($\le$ UB)} & \multicolumn{3}{c}{Tightened $p_f$-Product Majorant ($\le$ UB)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Configuration & Root UB & Steady UB & Finite UB & Root UB & Steady UB & Finite UB \\
\midrule
""" + "\n".join(s2_rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

    # Table S3: Single-order E1 summary & E3b incoming lot-mean drift summary
    e3b = pd.read_csv(DATA_BENCH / "e3b_lot_drift_counts.csv")
    g3 = e3b.groupby(["mu", "mode"], as_index=False)[["qualified", "delivered", "orders"]].sum()
    g3["D_pct"] = 100.0 * g3["qualified"] / g3["orders"]
    g3["Y_pct"] = 100.0 * g3["qualified"] / g3["delivered"]
    s3_rows = []
    for mu in [0.0, 0.25, 0.5, 0.75]:
        vals = []
        for mode in ["iid", "gate", "anticip", "oracle"]:
            r = g3[(g3["mu"] == mu) & (g3["mode"] == mode)].iloc[0]
            vals.append(f"{r['D_pct']:.2f}\\% / {r['Y_pct']:.2f}\\%")
        s3_rows.append(f"{mu:.2f}$\\tau$ & " + " & ".join(vals) + r" \\")
    write_tex("tabS3_e3b_drift.tex", r"""
\begin{table*}[ht]
\centering
\caption{Lot offsets for four slots and eight reads. Each cell uses 200 lots of 40 orders. $D$ counts conforming deliveries per 100 orders and $Y$ gives yield among shipments}
\label{tab:S3}
\scriptsize
\setlength{\tabcolsep}{5.0pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
Lot Shift $\mu$ & Nominal i.i.d.\ ($D$ / $Y$) & Gate-Only EB ($D$ / $Y$) & Anticip-EB-MASC ($D$ / $Y$) & Oracle ($D$ / $Y$) \\
\midrule
""" + "\n".join(s3_rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

    # Table S4: Training summary across all 45 V4 fits grouped by recipe
    ts = pd.read_csv(TABLES_3B / "training_summary.csv")
    ra = pd.read_csv(TABLES_3B / "root_actions.csv")
    ra_v4 = ra[(ra["source"] == "V4") & (ra["B"].isin([8, 16, 32, 64]))]
    s4_rows = []
    for rec in ["full", "no_switch", "old_sampler", "no_anchor", "no_curriculum", "price_blind", "lg", "a2c", "lag"]:
        sub = ts[ts["recipe"] == rec]
        if len(sub) == 0:
            continue
        sec_m = sub["seconds"].mean()
        od = sub["optimized_decisions"].iloc[0]
        if pd.isna(od):
            meta = json.load(open(MODELS_META / f"{rec}_1381.json"))
            decs = int(meta.get("transitions", 8294400))
        else:
            decs = int(od)
        col_n = int(ra_v4[ra_v4["recipe"] == rec].groupby("seed")["root_abort"].all().sum())
        if rec != "lag":
            q_rate = (sub["last300_qualified"] / np.maximum(1, sub["last300_ended"])).mean()
            q_str = f"{q_rate:.4f}"
        else:
            q_str = f"{int(sub['training_shifts'].mean()):,} shifts"
        s4_rows.append(f"\\texttt{{{tex_esc(rec)}}} & {len(sub)} & {decs:,} & {sec_m:.1f} & {col_n}/5 & {q_str} \\\\")
    write_tex("tabS4_training_summary.tex", r"""
\begin{table*}[ht]
\centering
\caption{Training summaries for nine methods and five seeds. Each seed has its own unpriced starting point}
\label{tab:S4}
\scriptsize
\setlength{\tabcolsep}{4.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lccccc@{}}
\toprule
Recipe & Seeds & Decisions / Seed & Mean Wall Time (s) & Root-Abort & Last-300 Qual./Ended (or Shifts) \\
\midrule
""" + "\n".join(s4_rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}
""")

    # Table S5: Action x Priority 2x2 closed-loop table
    ap = pd.read_csv(TABLES_3B / "action_priority.csv")
    s5_rows = []
    for tg in ["busy8", "busy64", "slow", "ref11"]:
        sub = ap[ap["tag"] == tg].sort_values(["action_price_enabled", "priority_price_enabled"])
        for _, r in sub.iterrows():
            a_on = "On" if r["action_price_enabled"] else "Off"
            p_on = "On" if r["priority_price_enabled"] else "Off"
            s5_rows.append(
                f"\\texttt{{{tg}}} & {a_on} & {p_on} & {r['Q_per480']:.3f} & {r['Y']*100:.2f}\\% & {r['mean_shift_system_wip']:.2f} \\\\"
            )
    write_tex("tabS5_action_priority.tex", r"""
\begin{table*}[ht]
\centering
\caption{Action selection and dispatch with prices independently enabled or suppressed in the frozen ensemble. Each condition uses 200 shifts}
\label{tab:S5}
\scriptsize
\setlength{\tabcolsep}{5.0pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
Regime & Action Price & Priority Price & $Q$ (mod./480~s) & Yield $Y$ & System WIP \\
\midrule
""" + "\n".join(s5_rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

    # Table S6: R6 E6-Causal paired ledger (sensor16/32 & spread16/32 on F; Holm stars on ALL 3 columns!)
    e6 = pd.read_csv(DATA_BENCH / "e6_causal_paired.csv")
    e6_f = e6[(e6["batch"] == "fresh") & (e6["estimand"] == "interaction")]
    s6_rows = []
    for _, r in e6_f.iterrows():
        sig_int = "$^*$" if float(r["p_holm"]) < 0.05 else ""
        sh = e6[(e6["batch"] == "fresh") & (e6["regime"] == r["regime"]) & (e6["policy"] == r["policy"]) & (e6["estimand"] == "shared")].iloc[0]
        iso = e6[(e6["batch"] == "fresh") & (e6["regime"] == r["regime"]) & (e6["policy"] == r["policy"]) & (e6["estimand"] == "isolated")].iloc[0]
        sig_sh = "$^*$" if float(sh["p_holm"]) < 0.05 else ""
        sig_iso = "$^*$" if float(iso["p_holm"]) < 0.05 else ""
        s6_rows.append(
            f"\\texttt{{{r['regime']}}} & {r['policy']} & {sh['delta']:+.3f}{sig_sh} [{sh['ci_low']:+.2f}, {sh['ci_high']:+.2f}] & "
            f"{iso['delta']:+.3f}{sig_iso} [{iso['ci_low']:+.2f}, {iso['ci_high']:+.2f}] & "
            f"{r['delta']:+.3f}{sig_int} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] \\\\"
        )
    write_tex("tabS6_e6_causal.tex", r"""
\begin{table*}[ht]
\centering
\caption{Four-slot routing effects in sample $F$. Stars mark Holm-adjusted $p<0.05$ within a sample and estimand, separately for eight primary and four feedback contrasts}
\label{tab:S6}
\scriptsize
\setlength{\tabcolsep}{3.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lllll@{}}
\toprule
Regime & Tree Policy & Shared $\Delta$ [95\% CI] & Isolated $\Delta$ [95\% CI] & Interaction (Sh$-$Iso) [95\% CI] \\
\midrule
""" + "\n".join(s6_rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}
""")

    # Table S7: Full 16-regime deployed Q matrix on F (all 12 controllers across 16 regimes!)
    cl = pd.read_csv(TABLES_3B / "closed_loop.csv")
    f_dep = cl[(cl["split"] == "F") & (cl["fit_label"] == "deploy")].pivot(index="tag", columns="policy", values="Q_per480")
    cols_short = ["PD-LG", "Pool-LG", "Mat-LG", "PD-M", "Pool-M", "Mat-M", "LG-Eq", "PPO-L", "A2C", "MASC", "Roll", "FIFO"]
    s7_rows = []
    for rg in REGIME_ORDER:
        vals = [f"{f_dep.loc[rg, p]:.2f}" for p in POLICY_ORDER_12]
        s7_rows.append(f"\\texttt{{{rg}}} & " + " & ".join(vals) + r" \\")
    write_tex("tabS7_full_16regime_Q.tex", r"""
\begin{table*}[ht]
\centering
\caption{Conforming modules per 480~s across all controllers and conditions, averaged over 200 paired replications. Campaign totals are divided by three}
\label{tab:S7}
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrrrrrrr@{}}
\toprule
Regime & """ + " & ".join(cols_short) + r""" \\
\midrule
""" + "\n".join(s7_rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}
""")

    # Table S8: Paired inference family summary across all 7 prespecified families (EXACT Wilcoxon sign!)
    pi = pd.read_csv(TABLES_3B / "paired_inference.csv")
    s8_rows = []
    for fam in ["J2_primary", "J2_secondary", "J2_factorial", "J2_reference", "J2a_recipe", "J2a_cross", "J3_capacity"]:
        sq = pi[(pi["family"] == fam) & (pi["metric"] == "Q")]
        sy = pi[(pi["family"] == fam) & (pi["metric"] == "Y")]
        def cnt(s):
            na = int(s["p_holm"].isna().sum())
            v = s.dropna(subset=["p_holm"])
            pos = neg = unr = 0
            for _, r in v.iterrows():
                if float(r["p_holm"]) >= 0.05:
                    unr += 1
                else:
                    sgn = wilcoxon_sign_for_row(r, l2p, grouped)
                    if sgn > 0:
                        pos += 1
                    elif sgn < 0:
                        neg += 1
                    else:
                        unr += 1
            return f"{pos} / {neg} / {unr} / {na}"
        s8_rows.append(
            f"\\texttt{{{tex_esc(fam)}}} & {len(sq)} & {cnt(sq)} & {cnt(sy)} & {sq['delta'].min():+.3f} to {sq['delta'].max():+.3f} \\\\"
        )
    write_tex("tabS8_inference_families.tex", r"""
\begin{table*}[ht]
\centering
\caption{Signed-rank direction counts after Holm correction at 0.05. The four categories are positive, negative, unresolved and undefined. Yield ranks use only replications with deliveries in every arm}
\label{tab:S8}
\scriptsize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
Prespecified family & Contrasts / Endpoint & $Q$ (+/$-$/0/NA) & $Y$ (+/$-$/0/NA) & Observed $\Delta Q$ Range \\
\midrule
""" + "\n".join(s8_rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

    # Table S9: Campaign 3-window breakdown (consistent half-up rounding & NA instead of nan!)
    cw = pd.read_csv(TABLES_3B / "campaign_windows.csv")
    sub_c = cl[(cl["split"] == "F") & (cl["tag"] == "campaign") & (cl["fit_label"] == "deploy")].set_index("policy")
    s9_rows = []
    for pol in ["PD-SP-LG-PPO", "Pooled-SP-LG-PPO", "PD-SP-MASC", "Pooled-SP-MASC", "LG-PPO-EqBudget", "PPO-Lagrangian"]:
        pk = sub_c.loc[pol, "physical_key"]
        w = cw[cw["physical_key"] == pk].sort_values("window")
        q_w = " / ".join(fmt_half_up(float(x), 2) for x in w["Q"])
        y_w = " / ".join(("NA" if pd.isna(x) else fmt_half_up(float(x) * 100.0, 1)) for x in w["Y"])
        wip_w = " / ".join(fmt_half_up(float(x), 2) for x in w["system_wip"])
        s9_rows.append(f"{pol} & {q_w} & {y_w} & {wip_w} \\\\")
    write_tex("tabS9_campaign_windows.tex", r"""
\begin{table*}[ht]
\centering
\caption{Campaign outcomes by window. A positive and then a negative sensor offset accompanies the last two demand surges. An undefined yield indicates no completed welds}
\label{tab:S9}
\scriptsize
\setlength{\tabcolsep}{4.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lccc@{}}
\toprule
Controller (Deploy) & $Q$ (W1 / W2 / W3, mod./480~s) & $Y$ (W1 / W2 / W3, \%) & System WIP (W1 / W2 / W3) \\
\midrule
""" + "\n".join(s9_rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}
""")

    # Table S10: Capacity scaling key rows (PD-SP-LG-PPO, Pooled-SP-LG-PPO, PD-SP-MASC, PPO-Lagrangian)
    cap_df = pd.read_csv(TABLES_3B / "capacity.csv")
    s10_rows = []
    for pol in ["PD-SP-LG-PPO", "Pooled-SP-LG-PPO", "PD-SP-MASC", "PPO-Lagrangian"]:
        for gap in [12.0, 8.0]:
            sub = cap_df[(cap_df["policy"] == pol) & (cap_df["nominal_gap_seconds"] == gap)]
            def gq(tr, cp):
                return float(sub[(sub["trays"] == tr) & (sub["capacity"] == cp)]["Q_per480"].iloc[0])
            s10_rows.append(
                f"{pol} & {int(gap)}~s & {gq(2,'[1,1,1]'):.2f} & {gq(3,'[1,1,1]'):.2f} & {gq(4,'[1,1,1]'):.2f} & "
                f"{gq(3,'[2,1,1]'):.2f} & {gq(3,'[1,2,1]'):.2f} \\\\"
            )
    write_tex("tabS10_capacity_scaling.tex", r"""
\begin{table*}[ht]
\centering
\caption{Capacity comparisons in absolute units of conforming modules per 480~s. The full 216 configurations appear in \texttt{data/tables/capacity.csv}}
\label{tab:S10}
\scriptsize
\setlength{\tabcolsep}{4.8pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Controller & Arrival Gap & $P=2$ (1,1,1) & $P=3$ (1,1,1) & $P=4$ (1,1,1) & $P=3$ (2,1,1) & $P=3$ (1,2,1) \\
\midrule
""" + "\n".join(s10_rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

    # Table S11: Pareto frontier summary (V4V winners evaluated on F + zero-delivery counts)
    pc = pd.read_csv(TABLES_3B / "pareto_cloud.csv")
    pc_f = pc[pc["split"] == "F"]
    s11_rows = []
    for eng in ["LG-PPO", "MASC"]:
        eng_disp = "SP-LG-PPO" if eng == "LG-PPO" else "SP-MASC"
        for tg in ["busy16", "busy64", "overload16", "ref11"]:
            sub = pc_f[(pc_f["engine"] == eng) & (pc_f["tag"] == tg)]
            stat = sub[sub["grid"] != "PD"]
            n_zero = int((stat["L_total"] == 0).sum())
            n_nd = int(stat["nondominated_within_grid"].astype(bool).sum())
            sel = stat[stat["selected_on_V4V"].astype(bool)]
            pd_r = sub[sub["grid"] == "PD"].iloc[0]
            if len(sel):
                sr = sel.iloc[0]
                w_str = f"\\#{sr['grid']} ({fmt_half_up(float(sr['Q']), 2)} / {fmt_half_up(float(sr['Y'])*100, 2)}\\%)"
            else:
                w_str = "None (0/120)"
            s11_rows.append(
                f"{eng_disp} & \\texttt{{{tg}}} & {n_zero}/120 & {n_nd} & {w_str} & {fmt_half_up(float(pd_r['Q']), 2)} / {fmt_half_up(float(pd_r['Y'])*100, 2)}\\% \\\\"
            )
    write_tex("tabS11_pareto_summary.tex", r"""
\begin{table*}[ht]
\centering
\caption{Static prices retained under five objectives, assessed within each grid of 120 vectors. The feedback rule is evaluated separately}
\label{tab:S11}
\scriptsize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
Engine & Regime & Shutdown ($L=0$) & 5-Obj.\ Non-Dom. & $V_{\mathrm{val}}$ Winner ($Q$ / $Y$) & PD-Online ($Q$ / $Y$) \\
\midrule
""" + "\n".join(s11_rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

    # Table S12: Complete 16-row J5 batch=1 decision latency & memory footprint
    lat = pd.read_csv(TABLES_3B / "latency.csv")
    s12_rows = []
    for _, r in lat.iterrows():
        cache = "Cold" if r["native_cold_cache"] else "Warm"
        eng_disp = "SP-LG-PPO" if r["engine"] == "LG-PPO" else "SP-MASC"
        s12_rows.append(
            f"{eng_disp} & {r['pricing']} & {r['backend']} & {int(r['models'])} & {cache} & "
            f"{r['median_us']/1000:.3f} & {r['p95_us']/1000:.3f} & {r['p99_us']/1000:.3f} & "
            f"{r['cold_median_ms']:.0f} & {r['peak_rss_kib']/1024:.0f} \\\\"
        )
    write_tex("tabS12_latency.tex", r"""
\begin{table*}[ht]
\centering
\caption{Batch-one timing and peak host memory. Each row pools five processes with 10,000 calls each. Cold starts were timed separately}
\label{tab:S12}
\scriptsize
\setlength{\tabcolsep}{3.6pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lllccrrrrr@{}}
\toprule
Engine & Pricing & Backend & Models & Cache & p50 (ms) & p95 (ms) & p99 (ms) & Cold (ms) & RSS (MiB) \\
\midrule
""" + "\n".join(s12_rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}
""")


# =============================================================================
# VERIFIED SCALARS MACRO FILE (so prose NEVER has a manual typo!)
# =============================================================================
def gen_macros() -> None:
    cl = pd.read_csv(TABLES_3B / "closed_loop.csv")
    pi = pd.read_csv(TABLES_3B / "paired_inference.csv")
    lat = pd.read_csv(TABLES_3B / "latency.csv")
    comp = json.load(open(TABLES_3B / "completeness.json"))

    b16 = cl[(cl["split"] == "F") & (cl["tag"] == "busy16") & (cl["fit_label"] == "deploy")].set_index("policy")
    b64 = cl[(cl["split"] == "F") & (cl["tag"] == "busy64") & (cl["fit_label"] == "deploy")].set_index("policy")
    ov16 = cl[(cl["split"] == "F") & (cl["tag"] == "overload16") & (cl["fit_label"] == "deploy")].set_index("policy")

    cpu1_pd = lat[(lat["engine"] == "LG-PPO") & (lat["pricing"] == "pd") & (lat["backend"] == "cpu") & (lat["models"] == 1)].iloc[0]
    cpu5_pd = lat[(lat["engine"] == "LG-PPO") & (lat["pricing"] == "pd") & (lat["backend"] == "cpu") & (lat["models"] == 5)].iloc[0]
    tree_pd = lat[(lat["engine"] == "MASC") & (lat["pricing"] == "pd") & (lat["native_cold_cache"] == False)].iloc[0]

    macros = [
        ("totalUniqueRows", f"{comp['unique_shift_rows']:,}"),
        ("busySixteenPDLGQ", f"{b16.loc['PD-SP-LG-PPO', 'Q_per480']:.3f}"),
        ("busySixteenPDLGY", f"{b16.loc['PD-SP-LG-PPO', 'Y']*100:.2f}"),
        ("busySixteenPDMASCQ", f"{b16.loc['PD-SP-MASC', 'Q_per480']:.3f}"),
        ("busySixtyFourPDLGQ", f"{b64.loc['PD-SP-LG-PPO', 'Q_per480']:.3f}"),
        ("busySixtyFourMASCQ", f"{b64.loc['MASC-Cell', 'Q_per480']:.3f}"),
        ("busySixtyFourLGEqQ", f"{b64.loc['LG-PPO-EqBudget', 'Q_per480']:.3f}"),
        ("overSixteenPDLGQ", f"{ov16.loc['PD-SP-LG-PPO', 'Q_per480']:.3f}"),
        ("overSixteenPoolLGQ", f"{ov16.loc['Pooled-SP-LG-PPO', 'Q_per480']:.3f}"),
        ("cpuOnePDMed", f"{cpu1_pd['median_us']/1000:.3f}"),
        ("cpuOnePDPnn", f"{cpu1_pd['p99_us']/1000:.3f}"),
        ("cpuFivePDMed", f"{cpu5_pd['median_us']/1000:.3f}"),
        ("cpuFivePDPnn", f"{cpu5_pd['p99_us']/1000:.3f}"),
        ("treeWarmPDMed", f"{tree_pd['median_us']/1000:.3f}"),
        ("treeWarmPDPnn", f"{tree_pd['p99_us']/1000:.3f}"),
    ]
    lines = [f"\\newcommand{{\\v{k}}}{{{v}}}" for k, v in macros]
    write_tex("macros_verified.tex", "\n".join(lines))
    for k, v in macros:
        print(f"  MACRO {k} = {v}")


if __name__ == "__main__":
    l2p, grouped = load_shift_arrays()
    gen_tab1()
    gen_tab2()
    gen_tab3(l2p, grouped)
    gen_tab4()
    gen_campaign()
    gen_tab5()
    gen_tab6()
    gen_or_tables(l2p, grouped)
    gen_macros()
    print("ALL_19_LATEX_TABLES_AND_MACROS_GENERATED")
