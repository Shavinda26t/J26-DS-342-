"""
Step 16a: sensitivity of the matched ATT (12g) to unmeasured confounding.

Matching (12f) adjusts for the observed baseline: same date, same prior
error state, and nearest neighbour on drive age, temperature, workload and
activity counters (day before). An unobserved factor that raises both the
chance of a new error event and the chance of failure could still explain
the effect. This script quantifies how strong such a factor would have to
be, using the E-value (VanderWeele and Ding, 2017):

    E = RR + sqrt(RR * (RR - 1))      for RR > 1

E is the minimum risk ratio that an unmeasured confounder would need with
BOTH the treatment and the outcome, beyond the measured covariates, to
explain away the observed effect. It is computed for the point estimate
and for the lower 95% limit (the limit that would have to reach 1).

Effect measure: in 1:1 matched pairs the conditional (McNemar) odds ratio
is n10 / n01, with an exact interval from the Clopper-Pearson interval of
p = n10 / (n10 + n01). Failure is rare in these samples (< 15%), so the
odds ratio approximates the risk ratio. A conservative variant converts
OR to RR with sqrt(OR), as recommended when the outcome is not rare.
When n01 = 0 the point odds ratio is infinite; the point E-value then
uses the Haldane-Anscombe corrected ratio (n10 + 0.5) / (n01 + 0.5).

The script also reports covariate balance after matching (from 12f), so
the sensitivity result can be read next to what matching already removed.

Outputs: results/causal_effect/sensitivity/
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import beta


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TREATMENTS = ["treat_uncorrectable", "treat_reallocated", "treat_pending"]

OUTCOME = "failure_within_30d"

MATCHED_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "causal_effect"
    / "matched_risksets_refined"
)

BALANCE_FILE = (
    PROJECT_ROOT / "data" / "interim" / "riskset_matching_refined"
    / "history_corrected_balance_all.csv"
)

ATT_SUMMARY_FILE = (
    PROJECT_ROOT / "results" / "causal_effect" / "matched_att"
    / "matched_att_effect_summary.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "causal_effect" / "sensitivity"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05

SMD_THRESHOLD = 0.1


def e_value(rr):
    """E-value for a risk ratio; protective effects are inverted."""
    if rr is None or not np.isfinite(rr):
        return np.inf
    if rr < 1:
        rr = 1 / rr
    if rr == 1:
        return 1.0
    return float(rr + np.sqrt(rr * (rr - 1)))


def e_value_for_limit(lower):
    """E-value for the lower confidence limit: 1 if it already includes 1."""
    return 1.0 if lower <= 1 else e_value(lower)


def paired_odds_ratio_ci(n10, n01, alpha=ALPHA):
    """Exact CI for the conditional odds ratio n10 / n01."""
    n = n10 + n01
    if n == 0:
        return np.nan, np.nan
    p_low = 0.0 if n10 == 0 else beta.ppf(alpha / 2, n10, n01 + 1)
    p_high = 1.0 if n01 == 0 else beta.ppf(1 - alpha / 2, n10 + 1, n01)
    to_or = lambda p: np.inf if p >= 1 else p / (1 - p)
    return float(to_or(p_low)), float(to_or(p_high))


att = pd.read_csv(ATT_SUMMARY_FILE).set_index("treatment")
balance = pd.read_csv(BALANCE_FILE)

rows = []

for treatment in TREATMENTS:
    df = pd.read_parquet(
        MATCHED_ROOT / f"{treatment}_history_corrected_matched.parquet"
    )
    wide = df.pivot(
        index="match_set_id", columns="match_role", values=OUTCOME
    ).astype(int)

    n10 = int(((wide["treated"] == 1) & (wide["control"] == 0)).sum())
    n01 = int(((wide["treated"] == 0) & (wide["control"] == 1)).sum())
    n11 = int(((wide["treated"] == 1) & (wide["control"] == 1)).sum())
    n00 = int(((wide["treated"] == 0) & (wide["control"] == 0)).sum())
    pairs = len(wide)

    or_point = np.inf if n01 == 0 else n10 / n01
    or_corrected = (n10 + 0.5) / (n01 + 0.5)
    or_low, or_high = paired_odds_ratio_ci(n10, n01)

    point_for_e = or_corrected if not np.isfinite(or_point) else or_point

    outcome_risk = float(df[OUTCOME].mean())

    b = balance[balance["treatment"] == treatment]

    rows.append({
        "treatment": treatment,
        "matched_pairs": pairs,
        "n10_treated_only_failure": n10,
        "n01_control_only_failure": n01,
        "n11_both_failure": n11,
        "n00_neither_failure": n00,
        "att_percentage_points": float(
            att.loc[treatment, "att_risk_difference_percentage_points"]
        ),
        "outcome_risk_in_matched_sample": outcome_risk,
        "rare_outcome_assumption_holds": outcome_risk < 0.15,
        "paired_odds_ratio": or_point,
        "paired_odds_ratio_haldane": or_corrected,
        "paired_odds_ratio_ci95_low": or_low,
        "paired_odds_ratio_ci95_high": or_high,
        "e_value_point": e_value(point_for_e),
        "e_value_ci_lower": e_value_for_limit(or_low),
        "e_value_point_conservative_sqrt": e_value(np.sqrt(point_for_e)),
        "e_value_ci_lower_conservative_sqrt": e_value_for_limit(
            np.sqrt(or_low)
        ),
        "balance_covariates": int(len(b)),
        "max_abs_smd_before": float(b["abs_smd_before"].max()),
        "max_abs_smd_after": float(b["abs_smd_after_matching"].max()),
        "covariates_abs_smd_above_0_1_after": int(
            (b["abs_smd_after_matching"] > SMD_THRESHOLD).sum()
        ),
    })

result = pd.DataFrame(rows)
result.to_csv(OUTPUT_DIR / "matched_att_evalues.csv", index=False)


def jsonable(v):
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


summary = {
    "method": (
        "E-value (VanderWeele and Ding, 2017) on the conditional "
        "matched-pair odds ratio, used as an approximation to the risk "
        "ratio because failure is rare in the matched samples"
    ),
    "interpretation": (
        "Minimum risk ratio an unmeasured confounder would need with both "
        "the treatment and 30-day failure, beyond the measured covariates, "
        "to explain away the effect (point) or to move the lower 95% "
        "limit to no effect (ci_lower)."
    ),
    "measured_covariates_balanced": (
        "Matching balances 16 baseline covariates (day before the event), "
        "including drive age, temperature, read and write workload and "
        f"activity counters; |SMD| > {SMD_THRESHOLD} counts are reported."
    ),
    "treatments": [
        {k: jsonable(v) for k, v in r.items()} for r in rows
    ],
}

with open(OUTPUT_DIR / "matched_att_sensitivity_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print(result[[
    "treatment", "matched_pairs", "n10_treated_only_failure",
    "n01_control_only_failure", "paired_odds_ratio_ci95_low",
    "e_value_point", "e_value_ci_lower",
    "e_value_ci_lower_conservative_sqrt", "max_abs_smd_after",
]].to_string(index=False))
print("\nSaved to", OUTPUT_DIR)
