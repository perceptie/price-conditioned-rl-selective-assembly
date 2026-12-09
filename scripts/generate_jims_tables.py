"""Deterministic LaTeX table & macro generator for the JIMS manuscript and Online Resource 1.

Reads SHA-256-verified data & certificate files and emits:
  - tables/tab1_cell_contract.tex .. tab6_fluid_bounds.tex (6 main-paper tables)
  - tables/tabS1_cert_t2_t6.tex .. tabS12_latency.tex (12 Online Resource tables)
  - tables/macros_verified.tex (exact verified scalars for prose citation)
"""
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
    fsh = pd.read_csv(RAW_SHIFTS / "F_shifts.csv.gz", low_memory=False)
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
    """Table 1 (84 mm single-col): Physical actions, resource times, and scoring contract."""
    tex = r"""
\begin{table}[t]
\centering
\caption{Physical cell operations, nominal service durations, and quality accounting in the selective battery-module assembly simulator (nominal primitives: $M=4$ slots, $a_i=0.20$, $b=0.15$, $\tau_i=0.10$, $\sigma_i=0.05$, $\beta=0.85$, $P=3$ pallets, $(c_I,c_T,c_W)=(1,1,1)$, $T=480$~s).}
\label{tab:cell_contract}
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}llc>{\raggedright\arraybackslash}p{26mm}@{}}
\toprule
Action & Station & Time (s) & State \& accounting effect \\
\midrule
\texttt{OBS} & Insp.\ $I$ & 1.2 & Updates $(m,n)$; spends 1 credit \\
\texttt{COM} & Trans.\ $T$ & 2.5 & Locks $(m,v_n,p_f)$; opens next slot \\
\texttt{REJ} & Trans.\ $T$ & 1.5 & Discards cell; reads stay in $B$ \\
\texttt{ACC} & $T+W$ & $2.5+4.0$ & Gate $q\ge\beta$; welds; $+1$ to $L$ ($+1$ to $Q$ if conf.) \\
\texttt{ABT} & None & 0.0 & Ends order; frees pallet at once \\
Ref. & Insp.\ $I$ & 1.2 & Every 30~s (\texttt{ref*}); 4-read bias \\
\bottomrule
\end{tabular}

\vspace{2pt}
\noindent\begin{minipage}{\linewidth}\scriptsize
Notes: $A$ counts arriving orders, $L$ counts gate-cleared welded deliveries ($q\ge\beta$), and $Q\le L$ counts physically conforming deliveries ($|X_i|\le a_i$ and $|\sum_i X_i|\le b$, evaluated offline from hidden latent deviations). Conditional shipped yield is $Y=\sum Q/\sum L$ (NA when $\sum L=0$). In-flight orders at $T$ are right-censored and excluded from $L$ and $Q$.
\end{minipage}
\end{table}
"""
    write_tex("tab1_cell_contract.tex", tex)


def gen_tab2() -> None:
    """Table 2 (174 mm double-col): Experimental splits, study design, and verified shift denominators."""
    comp = json.load(open(TABLES_3B / "completeness.json"))
    inv = json.load(open(DATA_BENCH / "seed_inventory.json"))
    f_chron = json.load(open(TABLES_3B / "F_chronology.json"))

    pc = comp["phase_cells"]
    total_log = comp["logical_cells"]
    total_phys = comp["physical_cells"]
    total_rows = comp["unique_shift_rows"]

    tex = rf"""
\begin{{table*}}[t]
\centering
\caption{{Experimental splits, preregistered study phases, and verified run denominators across the evaluation suite (zero seed overlap across all splits; zero missing cells or conservation violations across {total_rows:,} deduplicated physical shift/campaign rows spanning $F$: 389,000, $V_{{\mathrm{{val}}}}$: 55,500, and $O/H$: 25,400 each).}}
\label{{tab:protocol}}
\scriptsize
\setlength{{\tabcolsep}}{{2.8pt}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}> {{\raggedright\arraybackslash}}p{{18mm}}> {{\raggedright\arraybackslash}}p{{24mm}}> {{\raggedright\arraybackslash}}p{{31mm}}> {{\raggedright\arraybackslash}}p{{27mm}}> {{\raggedright\arraybackslash}}p{{28mm}}@{{}}}}
\toprule
Split / Phase & Seed IDs / Scope & Purpose & Logical / Physical Cells & Verified Unit Count \\
\midrule
$O$ / $H$ (anchors) & 729100--729299 / 929100--929299 & Historical comparability \& causal routing & 11 regimes $\times$ 12 deploy (each) & 25,400 phys.\ rows each (+66,000 frozen) \\
$S$ / $V_{{\mathrm{{val}}}}$ & 1000000--1000019 / 1000100--1000149 & Parity checks; static price \& frontier selection & 20 / 50 shifts per candidate & 55,500 phys.\ rows ($V_{{\mathrm{{val}}}}$ frozen before $F$) \\
$F$ (confirmatory) & 1029100--1029299 (locked {f_chron['locked_at_utc'][:10]}) & Confirmation for J2--J4 \& causal routing & 16 regimes (J2), 18 (J3), 4 (J4) & 389,000 phys.\ rows (200 paired shifts/cell) \\
$T_{{\text{{lat}}}}$ & 1030100--1030149 (5 regimes) & Batch=1 real-time decision latency (J5) & 16 hardware/cache rows & $16 \times 10{{,}}000 \times 5 = 800{{,}}000$ calls \\
\midrule
J1 (training) & Seeds 1381, 2731, 4621, 6481, 8017 & 5 warm starts + 45 final fits & 6 SP recipes, LG, A2C, PPO-Lag & 8.29M transitions or decisions / seed \\
J2 (closed-loop) & 16 regimes ($F$) + 11 ($O,H$) & 12 deployable controllers + 30 indiv.\ fits & {pc['J2']} logical cells & 200 shifts/cell (8,400 3-shift campaigns) \\
J2a (mechanisms) & \texttt{{busy8, busy64, slow, ref01, ref11}} & 5 SP ablations, $2\times 2$ switches, ref.\ cal. & {pc['J2a_recipe']} / {pc['J2a_cross']} / {pc['J2a_cal']} cells & 200 paired shifts/cell on $F$ \\
J3 (capacity) & $P\in\{{2,3,4\}}\times(c_I,c_T,c_W)\times\{{12,8\}}$~s & Separate pallet vs.\ station bottlenecks & {pc['J3']} logical cells & 200 paired shifts/cell on $F$ \\
J4 (Pareto cloud) & 120 static 3D prices + PD $\times$ 2 engines & 5-obj.\ empirical frontier on 4 regimes & {pc['J4']} static + {pc['J4_PD']} PD cells & 50 ($V_{{\mathrm{{val}}}}$) + 200 ($F$) shifts/cell \\
\midrule
\multicolumn{{3}}{{@{{}}l}}{{\textbf{{Production total ($F+V_{{\mathrm{{val}}}}+O+H$, deduplicated by physical key)}}}} & \textbf{{{total_log:,} logical / {total_phys:,} physical}} & \textbf{{{total_rows:,} unique rows (0 violations)}} \\
\bottomrule
\end{{tabular}}}}
\end{{table*}}
"""
    write_tex("tab2_protocol.tex", tex)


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
\caption{{Closed-loop performance of all 12 deployable controllers on the locked confirmatory split $F$ ($n=200$ paired shifts per regime). Nominal \texttt{{busy16}} anchor metrics are shown alongside the 16-regime unweighted mean throughput and preregistered Holm-corrected win/loss/unresolved tallies of \texttt{{PD-SP-LG-PPO}} minus each primary comparator ($\alpha=0.05$, 64 tests per endpoint).}}
\label{{tab:closed_loop_main}}
\scriptsize
\setlength{{\tabcolsep}}{{2.8pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lccccccc@{{}}}}
\toprule
Controller (Deploy) & \texttt{{busy16}} $Q$ [95\% CI] & \texttt{{busy16}} $Y$ (\%) [95\% CI] & Rd/$Q$ & WIP & Mean $\bar{{Q}}$ & Holm $Q$ (+/$-$/0) & Holm $Y$ (+/$-$/0) \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\vspace{{2pt}}
\begin{{minipage}}{{\textwidth}}\scriptsize
Notes: Units of $Q$ are conforming modules per 480~s. Learning policies report frozen 5-seed ensemble deployment (\texttt{{fit\_label=deploy}}). The 16-regime deployed $Q$ matrix appears in Online Resource~1 Table~S7; full per-regime $Y$, CIs, and per-seed rows are archived in \texttt{{data/tables/closed\_loop.csv}}. Holm columns report exact two-sided paired Wilcoxon signed-rank tallies ($W^+>W^-$ / $W^->W^+$ / unresolved at $\alpha=0.05$) for \texttt{{PD-SP-LG-PPO}} minus each of the four primary comparators in family \texttt{{J2\_primary}} (for $Y$, signed-rank evaluates shift-level $Q_k/L_k$ pairs with $L_k>0$ in both arms, which can differ in sign from pooled $\Sigma Q/\Sigma L$, e.g., \texttt{{cv32}} vs.\ \texttt{{PPO-Lagrangian}}; full contrast rows are in \texttt{{data/tables/paired\_inference.csv}} and family totals in Table~S8).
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
        ("full", "Full SP-LG-PPO ($\\Gamma$-cube + switch + curr. + anchor)"),
        ("no_switch", "No intra-order switching (constant/order)"),
        ("old_sampler", "Legacy 1D-biased sampler (keep switch)"),
        ("no_anchor", "No zero-price teacher CE anchor"),
        ("no_curriculum", "No 720-update ramp (full scale at $t=0$)"),
        ("price_blind", "Price-blind actor/critic (priced reward only)"),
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
\caption{{Ablation of price conditioning and curriculum stabilization under \texttt{{PD-Online}} feedback on locked holdout $F$ ($n=200$ paired shifts per regime; 5-seed ensemble deployment). Cells report qualified throughput $Q$ (modules/480~s) and conditional yield $Y$ in parentheses; $^*$ marks Holm-significant difference from \texttt{{Full}} across the 20-test \texttt{{J2a\_recipe}} $Q$ family ($\alpha=0.05$).}}
\label{{tab:ablation}}
\scriptsize
\setlength{{\tabcolsep}}{{3.2pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
Training Recipe (5 paired seeds each) & Root-Abort & \texttt{{busy8}} & \texttt{{busy64}} & \texttt{{slow}} & \texttt{{ref11}} \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\vspace{{2pt}}
\begin{{minipage}}{{\textwidth}}\scriptsize
Notes: Root-Abort counts seeds choosing \texttt{{ABT}} at the zero-price root across all four common budgets $B\in\{{8,16,32,64\}}$. \texttt{{price\_blind}} collapses in 5/5 seeds (200/200 zero-delivery shifts across all four ablation regimes; $Y=\text{{NA}}$), confirming that explicit price conditioning is indispensable when penalties enter the reward. Training summaries for all 45 five-seed models appear in Online Resource~1 Table~S4; full five-seed and historical three-seed root-action audits are archived in \texttt{{data/tables/root\_actions.csv}}.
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
\caption{{Net paired effect of enabling the 4-reading moving-average reference bias estimator (\texttt{{Cal.\ On}} minus \texttt{{Cal.\ Off}}) under identical periodic reference workload (16 checks/shift = 19.2~s or 4.0\% of inspection capacity) on locked holdout $F$ ($n=200$ shifts). Step sensor zero-bias $d=+0.05$ ($1\sigma$) occurs during $t\in[160,320)$~s.}}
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
Notes: $^*$ denotes Holm-adjusted $p<0.05$ on exact paired per-shift signed-rank tests within each 24-test endpoint family (\texttt{{J2\_reference}}). Both arms execute the exact same scheduled reference measurements; $\Delta Q$ (mean) and $\Delta Y$ (pooled $\Sigma Q/\Sigma L$) isolate the net estimation-and-lag effect of applying the 4-reading bias correction. Across 24 contrasts per endpoint, 5 are significantly negative on $Q$ (worst $\Delta Q$: \texttt{{Matched-SP-LG-PPO}} on \texttt{{ref01}}, $-1.100$ [$-1.635,-0.560$]) and 5 on $Y$ (worst significant $\Delta Y$: \texttt{{Matched-SP-LG-PPO}} on \texttt{{ref11}}, $-3.25$~pp; on \texttt{{ref01}}, $-3.17$~pp) with 19 unresolved, reflecting the lag of unweighted 4-read averaging (90~s sample span; up to 120~s full refresh) across step changes.
\end{{minipage}}
\end{{table*}}
"""
    write_tex("tab5_calibration.tex", tex)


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
            f"\\texttt{{{rg}}} & {pol} & {k3:.3f} & {k12:.3f} & {fpi:.3f} [{fl:.2f}, {fh:.2f}] & {ub:.3f} & {fub:.3f} & {gap:.3f} \\\\"
        )
    body = "\n".join(rows)
    tex = rf"""
\begin{{table*}}[t]
\centering
\caption{{Bridging finite-pallet cell simulation ($P=3, 12$ trays on split $O$, $n=200$ shifts), single-policy fluid throughput $F_\pi$ (50,000 independent orders), and newly rebuilt MPFR 128-bit multi-resource upper bounds (Theorem~\ref{{th:bound}}).}}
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
Notes: All quantities are qualified modules per 480~s. Steady UB $U$ is the deterministic MPFR-certified fluid ceiling (\texttt{{p\_f.steady\_UB}} from fresh Linux replay of Theorem~\ref{{th:bound}}, matching all 54/54 endpoints); Finite UB adds the exact root startup term for a 480~s empty-start shift. The gap $U-F_\pi$ combines relaxation slack and policy suboptimality and should not be interpreted as directly recoverable physical capacity.
\end{{minipage}}
\end{{table*}}
"""
    write_tex("tab6_fluid_bounds.tex", tex)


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
\caption{Top block: Theorem~6 MPFR 128-bit continuous-state reversal certificates (320 bins, verified byte-identical across two clean Linux builds; full enclosures in \texttt{certificates/theorem6\_mpfr/thm6\_first.json}); all displayed lower bounds are rounded downward ($\ge, >$) and upper bounds upward ($\le$) to preserve certified direction. Bottom block: separate-parameter continuous Monte Carlo forced-action check ($\omega_{\mathrm{read}}=\omega_{\mathrm{rej}}=0.08$, $m\in\{0,1\}$, mean $\pm$ 1~SE).}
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
            f"\\texttt{{{tex_esc(cfg['configuration'])}}} & "
            f"{fmt_ceil(o['root_UB'], 4)} & {fmt_ceil(o['steady_UB'], 4)} & {fmt_ceil(o['finite_UB'], 4)} & "
            f"{fmt_ceil(p['root_UB'], 4)} & {fmt_ceil(p['steady_UB'], 4)} & {fmt_ceil(p['finite_UB'], 4)} \\\\"
        )
    write_tex("tabS2_thm7_endpoints.tex", r"""
\begin{table*}[ht]
\centering
\caption{Fresh Linux directed-rounding replay of all 54 Theorem~7 multi-resource upper-bound endpoints across 9 configurations (54/54 exact match to frozen reference in \texttt{certificates/theorem7\_directed/thm7.json}; normal primitives use MPFR-128 and Bellman upward recursion uses directed binary64). Every displayed entry is rounded strictly \emph{upward} at the 4th decimal place so every entry remains a valid upper bound (e.g., raw overload root bounds $4.62\times 10^{-5}$ and $9.15\times 10^{-6}$ display as $0.0001$).}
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
\caption{Incoming lot-mean drift experiment (E3b, \texttt{norm4}, $B=8$, 200 lots $\times$ 40 orders per cell, seed 604173): qualified deliveries per 100 orders ($D$) and conditional yield ($Y$).}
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
\caption{Summary of all 45 trained models (5 paired seeds per recipe, initialized from 5 independent stage-1 \texttt{cell-full} warm starts) on the shared Linux workstation (Xeon Platinum 8280L, RTX~4090 / RTX~2080~Ti).}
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
\caption{Full $2\times 2$ closed-loop action-price $\times$ priority-price decomposition for deployed 5-seed \texttt{PD-SP-LG-PPO} on locked holdout $F$ ($n=200$ shifts).}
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
\caption{E6-Causal same-order four-slot capacity intervention on fresh split $F$ (36 estimates across 12 regime--policy rows, $n=200$ paired shifts per cell; $^*$ marks Holm $p<0.05$ within each preregistered E6 family across all three columns; full 108-row $O/H/F$ ledger in \texttt{data/benchmarks/e6\_causal\_paired.csv} and visualized in Figure~S8).}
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
\caption{Full 16-regime deployed qualified throughput $Q$ (modules/480~s) across all 12 controllers on locked confirmatory split $F$ ($n=200$ shifts/regime; complete 936-row table with $Y$ and CIs in \texttt{data/tables/closed\_loop.csv}).}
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

    # Table S8: Paired inference family summary across all 7 preregistered families (EXACT Wilcoxon sign!)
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
\caption{Summary of all 7 preregistered Holm-corrected hypothesis families on locked split $F$ (552 total paired rows archived in \texttt{data/tables/paired\_inference.csv}; counts denote exact rational paired Wilcoxon signed-rank direction $W^+>W^-$ / $W^->W^+$ / unresolved / NA at Holm $\alpha=0.05$). Note that for $Y$, signed-rank tests operate on shift-level $Q_k/L_k$ combinations over shifts where all participating arms have $L_k>0$ (both arms for two-arm contrasts; all four arms for four-arm interaction contrasts), while reported $Y$ CIs use pooled $\Sigma Q/\Sigma L$ ratios.}
\label{tab:S8}
\scriptsize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
Preregistered Family & Contrasts / Endpoint & $Q$ (+/$-$/0/NA) & $Y$ (+/$-$/0/NA) & Observed $\Delta Q$ Range \\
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
\caption{Window-by-window breakdown of the 1,440~s continuous 3-shift \texttt{campaign} on $F$ ($n=200$ campaigns; W1 nominal, W2 surge + $d=+0.05$, W3 surge + $d=-0.05$; 4-read reference calibration active; NA indicates zero welded deliveries $L=0$ in that window).}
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
\caption{Selected capacity-scaling absolute throughput $Q$ (modules/480~s) on locked split $F$ ($n=200$ shifts/cell; full 216-row table across all 12 controllers in \texttt{data/tables/capacity.csv}).}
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
\caption{Summary of the empirical 120-price Pareto frontier on locked split $F$ (8 engine--regime rows, $n=200$ shifts/point; 4-read reference calibration active on \texttt{ref11}; full 1,936-row $V_{\mathrm{val}}+F$ cloud archived in \texttt{data/tables/pareto\_cloud.csv}).}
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
\caption{Complete 16-row batch=1 end-to-end decision latency and peak CPU RSS on the shared Linux workstation ($16\times 10{,}000\times 5 = 800{,}000$ timed decisions, 0 action parity mismatches, 0 calls $\ge 1,200$~ms; 10 cold launches per formal configuration; GPU VRAM and 440 shared-host load snapshots archived in \texttt{data/tables/latency.csv} and \texttt{data/tables/latency\_shared\_load.csv}).}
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
    gen_tab5()
    gen_tab6()
    gen_or_tables(l2p, grouped)
    gen_macros()
    print("ALL_18_LATEX_TABLES_AND_MACROS_GENERATED")
