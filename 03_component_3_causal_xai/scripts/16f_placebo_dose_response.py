"""
Step 16f: placebo and dose-response checks for the matched ATT (12f, 12g).

The matched ATT says a drive's first new error event raises its 30-day
failure risk compared with a drive on the same date, in the same prior
error state and with the nearest baseline covariates. Two kinds of check
test whether that reading holds up.

1. Placebo treatment. For every real treated event, a drive with NO event
   is drawn at random from the same date and the same prior error state and
   labelled "treated". It is matched with the 12f procedure to another
   event-free drive. Repeated N_PLACEBO times. If the design itself
   produced effects (through the choice of dates, states, or matching with
   replacement), the placebo ATTs would sit away from zero and the exact
   McNemar test would reject more often than 5%.

2. Negative-control exposure. A first CRC (interface) error increase is
   matched exactly like a degradation event. CRC errors count failed
   transfers on the cable or backplane, not damage to the platters, so
   little or no effect on drive failure is expected. A large effect would
   point to drives with any SMART event being frailer in ways matching
   does not capture.

3. Dose-response. The matched pairs are split by the size of the event
   (how many errors or sectors appeared that day). A causal effect should
   grow with the dose. A one-sided permutation test checks the trend.

The matching is re-implemented here from 12f (same treated and control
rules, robust scaling fitted on eligible controls, 1:1 nearest neighbour
with replacement, exact date and exact prior state). The script first
re-matches the real treatments and checks that it reproduces the 12f pairs.

Outputs:
    results/causal_effect/placebo_dose_response/
        placebo_dose_response_summary.json
        placebo_replicates.csv
        dose_response.csv
        negative_control_pairs.csv
    figures/causal_effect/placebo_dose_response.png
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CAUSAL_FINAL_DIR = (
    PROJECT_ROOT / "data" / "processed" / "causal_final" / "ST12000NM0008_Q3_Q4"
)
COHORT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "causal_effect"
    / "pretreatment_failure_cohort.parquet"
)
MATCHED_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "causal_effect"
    / "matched_risksets_refined"
)
OUTPUT_DIR = PROJECT_ROOT / "results" / "causal_effect" / "placebo_dose_response"
FIGURE_FILE = PROJECT_ROOT / "figures" / "causal_effect" / "placebo_dose_response.png"

TARGET = "failure_within_30d"
RANDOM_STATE = 42
N_PLACEBO = 500
N_BOOTSTRAP = 5000
N_PERMUTATION = 10000

# Treatment -> daily change column in causal_final (stored as log1p).
TREATMENT_SOURCE = {
    "treat_uncorrectable": "reported_uncorrectable_increase_1d",
    "treat_reallocated": "reallocated_increase_1d",
    "treat_pending": "pending_sector_change_1d",
}
ISOLATED_FLAG = {
    "treat_uncorrectable": "isolated_uncorrectable_event",
    "treat_reallocated": "isolated_reallocated_event",
    "treat_pending": "isolated_pending_event",
}
LABEL = {
    "treat_uncorrectable": "Reported uncorrectable errors",
    "treat_reallocated": "Reallocated sectors",
    "treat_pending": "Pending sectors",
    "treat_crc": "CRC errors (negative control)",
}
NEGATIVE_CONTROL_SOURCE = "crc_error_increase_1d"

PRIOR_DAY_FLAGS = [
    "baseline_treat_reallocated_lag1",
    "baseline_treat_uncorrectable_lag1",
    "baseline_treat_pending_lag1",
]
# Same distance features as 12f, all measured on the day before.
MATCH_FEATURES = [
    "baseline_drive_age_hours_lag1",
    "baseline_temperature_lag1",
    "baseline_reallocated_sectors_lag1",
    "baseline_reported_uncorrectable_lag1",
    "baseline_pending_sectors_lag1",
    "baseline_crc_errors_lag1",
    "baseline_start_stop_activity_1d_lag1",
    "baseline_power_cycle_activity_1d_lag1",
    "baseline_poweroff_retract_activity_1d_lag1",
    "baseline_load_cycle_activity_1d_lag1",
    "baseline_write_workload_1d_lag1",
    "baseline_read_workload_1d_lag1",
]
STATE_FEATURES = [
    "baseline_reallocated_sectors_lag1",
    "baseline_reported_uncorrectable_lag1",
    "baseline_pending_sectors_lag1",
]

# Dose bins on the raw size of the event (errors or sectors that day).
# Reallocated and pending sectors move in steps of 8 on this drive model.
DOSE_BINS = {
    "treat_uncorrectable": [(1, 1, "1"), (2, 4, "2–4"), (5, np.inf, "5+")],
    "treat_reallocated": [(1, 8, "8"), (9, 63, "16–56"), (64, np.inf, "64+")],
    "treat_pending": [(1, 8, "8"), (9, np.inf, "16+")],
}
DOSE_UNIT = {
    "treat_uncorrectable": "new uncorrectable errors that day",
    "treat_reallocated": "new reallocated sectors that day",
    "treat_pending": "new pending sectors that day",
}


# ==========================================================
# DATA
# ==========================================================

def load_data() -> pd.DataFrame:
    sources = list(TREATMENT_SOURCE.values()) + [NEGATIVE_CONTROL_SOURCE]
    files = sorted(CAUSAL_FINAL_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No causal-final files in {CAUSAL_FINAL_DIR}")
    history = pd.concat(
        [pd.read_parquet(f, columns=["date", "serial_number"] + sources) for f in files],
        ignore_index=True,
    )
    history["date"] = pd.to_datetime(history["date"], errors="coerce")
    history = history.dropna(subset=["date", "serial_number"])
    history = history.sort_values(["serial_number", "date"]).reset_index(drop=True)

    # Same event definition as 12f: a positive change; NaN is not an event.
    for treatment, source in TREATMENT_SOURCE.items():
        values = pd.to_numeric(history[source], errors="coerce")
        history[f"history_{treatment}"] = (values > 0).astype("int8")
        history[f"dose_{treatment}"] = np.rint(np.expm1(values.fillna(0))).astype(int)
    crc = pd.to_numeric(history[NEGATIVE_CONTROL_SOURCE], errors="coerce")
    history["crc_event"] = (crc > 0).astype("int8")

    event_cols = [f"history_{t}" for t in TREATMENT_SOURCE]
    history["history_any_event"] = history[event_cols].max(axis=1).astype("int8")
    by_drive = history.groupby("serial_number", sort=False)
    for t in TREATMENT_SOURCE:
        col = f"history_{t}"
        history[f"history_prior_count_{t}"] = by_drive[col].cumsum() - history[col]
    history["history_prior_any_event_count"] = (
        by_drive["history_any_event"].cumsum() - history["history_any_event"]
    )
    history["crc_prior_count"] = by_drive["crc_event"].cumsum() - history["crc_event"]
    history = history.drop(columns=sources)

    cohort_cols = (
        ["date", "serial_number", TARGET]
        + list(TREATMENT_SOURCE)
        + list(ISOLATED_FLAG.values())
        + PRIOR_DAY_FLAGS
        + MATCH_FEATURES
    )
    cohort = pd.read_parquet(COHORT_FILE, columns=list(dict.fromkeys(cohort_cols)))
    cohort["date"] = pd.to_datetime(cohort["date"], errors="coerce")
    cohort = cohort.sort_values(["serial_number", "date"]).reset_index(drop=True)
    cohort = cohort.merge(
        history, on=["serial_number", "date"], how="left", validate="one_to_one"
    )
    if cohort["history_any_event"].isna().any():
        raise RuntimeError("Cohort rows without a full-history record.")
    for t in TREATMENT_SOURCE:
        if (cohort[t].astype("int8") != cohort[f"history_{t}"]).any():
            raise RuntimeError(f"{t} disagrees with the reconstructed history.")

    cohort["prior_day_clear"] = (cohort[PRIOR_DAY_FLAGS] == 0).all(axis=1)
    present = (cohort[STATE_FEATURES] > 0).astype(int)
    cohort["exact_state_key"] = (
        present.iloc[:, 0].astype(str) + "_"
        + present.iloc[:, 1].astype(str) + "_"
        + present.iloc[:, 2].astype(str)
    )
    return cohort


def treated_and_controls(cohort: pd.DataFrame, treatment: str):
    """12f rules: first observed isolated event vs drives with no event yet."""
    if treatment == "treat_crc":
        treated_mask = (
            (cohort["crc_event"] == 1)
            & (cohort["crc_prior_count"] == 0)
            & (cohort["history_any_event"] == 0)
            & (cohort["history_prior_any_event_count"] == 0)
            & cohort["prior_day_clear"]
        )
        control_extra = (cohort["crc_event"] == 0) & (cohort["crc_prior_count"] == 0)
    else:
        treated_mask = (
            (cohort[treatment] == 1)
            & (cohort[ISOLATED_FLAG[treatment]] == 1)
            & (cohort[f"history_prior_count_{treatment}"] == 0)
            & (cohort["history_prior_any_event_count"] == 0)
            & cohort["prior_day_clear"]
        )
        control_extra = True
    treated = cohort[treated_mask]
    control_mask = (
        cohort["date"].isin(treated["date"].unique())
        & (cohort["history_any_event"] == 0)
        & (cohort["history_prior_any_event_count"] == 0)
        & cohort["prior_day_clear"]
        & control_extra
    )
    return treated, cohort[control_mask]


def robust_center_scale(controls: pd.DataFrame):
    """Median and IQR/1.349 from eligible controls, with the 12f fallbacks."""
    centers, scales = [], []
    for feature in MATCH_FEATURES:
        values = controls[feature].to_numpy(dtype=np.float64)
        q25, q75 = np.quantile(values, [0.25, 0.75])
        scale = (q75 - q25) / 1.349
        if not np.isfinite(scale) or scale <= 0:
            scale = float(np.std(values))
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        centers.append(float(np.median(values)))
        scales.append(scale)
    return np.array(centers), np.array(scales)


class MatchPool:
    """Eligible controls grouped by (date, exact state), in cohort order."""

    def __init__(self, controls: pd.DataFrame, centers, scales):
        self.serial = controls["serial_number"].to_numpy()
        self.outcome = controls[TARGET].to_numpy(dtype=np.int8)
        self.x = (controls[MATCH_FEATURES].to_numpy(dtype=np.float64) - centers) / scales
        # groupby(...).indices keeps cohort order inside each group.
        self.groups = {
            (pd.Timestamp(date), key): np.asarray(positions)
            for (date, key), positions in controls.reset_index(drop=True)
            .groupby(["date", "exact_state_key"], sort=False).indices.items()
        }

    def nearest(self, x_row, serial, key, exclude=None):
        """Position of the nearest control, first one on ties (np.argmin)."""
        candidates = self.groups.get(key)
        if candidates is None:
            return None
        keep = self.serial[candidates] != serial
        if exclude is not None:
            keep &= ~np.isin(candidates, exclude)
        candidates = candidates[keep]
        if len(candidates) == 0:
            return None
        distance = np.sum((self.x[candidates] - x_row) ** 2, axis=1)
        return int(candidates[np.argmin(distance)])


def match_real(cohort: pd.DataFrame, treatment: str) -> pd.DataFrame:
    treated, controls = treated_and_controls(cohort, treatment)
    centers, scales = robust_center_scale(controls)
    pool = MatchPool(controls, centers, scales)
    tx = (treated[MATCH_FEATURES].to_numpy(dtype=np.float64) - centers) / scales
    dose_col = f"dose_{treatment}" if treatment in TREATMENT_SOURCE else None
    rows = []
    for i, (_, row) in enumerate(treated.iterrows()):
        position = pool.nearest(
            tx[i], row["serial_number"], (pd.Timestamp(row["date"]), row["exact_state_key"])
        )
        if position is None:
            continue
        rows.append({
            "date": row["date"],
            "treated_serial": row["serial_number"],
            "control_serial": pool.serial[position],
            "exact_state_key": row["exact_state_key"],
            "y_treated": int(row[TARGET]),
            "y_control": int(pool.outcome[position]),
            "dose": int(row[dose_col]) if dose_col else np.nan,
        })
    return pd.DataFrame(rows), treated, controls, pool


# ==========================================================
# STATISTICS
# ==========================================================

def mcnemar_p(y_t, y_c) -> float:
    n10 = int(np.sum((y_t == 1) & (y_c == 0)))
    n01 = int(np.sum((y_t == 0) & (y_c == 1)))
    if n10 + n01 == 0:
        return 1.0
    return float(binomtest(n10, n10 + n01, 0.5).pvalue)


def cluster_bootstrap_ci(pairs: pd.DataFrame, rng, n_boot=N_BOOTSTRAP):
    """Resample control-drive clusters with replacement, as 12h does."""
    if len(pairs) == 0:
        return (np.nan, np.nan)
    diff = (pairs["y_treated"] - pairs["y_control"]).to_numpy(dtype=float)
    codes, _ = pd.factorize(pairs["control_serial"])
    n_clusters = codes.max() + 1
    sum_diff = np.bincount(codes, weights=diff, minlength=n_clusters)
    size = np.bincount(codes, minlength=n_clusters).astype(float)
    weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=n_boot)
    att = (weights @ sum_diff) / (weights @ size)
    return tuple(float(v) for v in np.percentile(att, [2.5, 97.5]))


def effect_row(pairs: pd.DataFrame, rng) -> dict:
    y_t = pairs["y_treated"].to_numpy()
    y_c = pairs["y_control"].to_numpy()
    lo, hi = cluster_bootstrap_ci(pairs, rng)
    return {
        "pairs": int(len(pairs)),
        "treated_failures": int(y_t.sum()),
        "control_failures": int(y_c.sum()),
        "treated_failure_rate": float(y_t.mean()) if len(pairs) else np.nan,
        "att": float((y_t - y_c).mean()) if len(pairs) else np.nan,
        "ci_lower": lo,
        "ci_upper": hi,
        "mcnemar_p": mcnemar_p(y_t, y_c),
    }


def placebo_runs(treated: pd.DataFrame, pool: MatchPool, rng, n_rep=N_PLACEBO):
    """Draw event-free drives as fake treated on the real (date, state) slots.

    Each fake is matched to its nearest event-free drive in the same slot,
    excluding the fakes drawn in that run. Distances use the expanded form
    |a|^2 - 2ab + |b|^2 for speed; ties do not matter here.
    """
    slots = []
    for (date, key), need in treated.groupby(["date", "exact_state_key"]).size().items():
        group = pool.groups.get((pd.Timestamp(date), key))
        if group is None or len(group) < 2:
            continue
        xg = pool.x[group]
        slots.append((int(need), xg, np.einsum("ij,ij->i", xg, xg), pool.outcome[group]))

    results = []
    for rep in range(n_rep):
        y_t, y_c = [], []
        for need, xg, sq, outcome in slots:
            k = min(need, len(xg) - 1)
            fakes = rng.choice(len(xg), size=k, replace=False)
            distance = sq[fakes][:, None] - 2.0 * (xg[fakes] @ xg.T) + sq[None, :]
            distance[:, fakes] = np.inf  # a fake is never its own or another fake's control
            best = np.argmin(distance, axis=1)
            y_t.append(outcome[fakes])
            y_c.append(outcome[best])
        y_t, y_c = np.concatenate(y_t), np.concatenate(y_c)
        results.append({
            "pairs": len(y_t),
            "fake_treated_failures": int(y_t.sum()),
            "control_failures": int(y_c.sum()),
            "att": float((y_t - y_c).mean()),
            "mcnemar_p": mcnemar_p(y_t, y_c),
        })
        if (rep + 1) % 100 == 0:
            print(f"  placebo run {rep + 1}/{n_rep}", flush=True)
    return pd.DataFrame(results)


def dose_trend_p(pairs: pd.DataFrame, bins, rng, n_perm=N_PERMUTATION) -> float:
    """One-sided permutation test: does the paired difference rise with dose?"""
    level = np.full(len(pairs), -1)
    for i, (lo, hi, _) in enumerate(bins):
        level[(pairs["dose"] >= lo) & (pairs["dose"] <= hi)] = i
    diff = (pairs["y_treated"] - pairs["y_control"]).to_numpy(dtype=float)
    centred = level - level.mean()
    observed = float(centred @ diff)
    perms = np.array([centred @ rng.permutation(diff) for _ in range(n_perm)])
    return float((1 + np.sum(perms >= observed)) / (1 + n_perm))


# ==========================================================
# MAIN
# ==========================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)

    print("Loading cohort and full history...")
    cohort = load_data()
    print(f"Cohort rows: {len(cohort):,}")

    summary = {
        "design": "re-implementation of the 12f matching (exact date, exact prior "
                  "error state, 1:1 nearest neighbour with replacement)",
        "outcome": TARGET,
        "n_placebo": N_PLACEBO,
        "n_bootstrap": N_BOOTSTRAP,
        "n_permutation": N_PERMUTATION,
        "random_state": RANDOM_STATE,
        "treatments": {},
    }
    placebo_tables, dose_rows = [], []

    for treatment in TREATMENT_SOURCE:
        print(f"\n=== {treatment} ===")
        pairs, treated, _, pool = match_real(cohort, treatment)

        # Reproduction check against the 12f output.
        saved = pd.read_parquet(
            MATCHED_ROOT / f"{treatment}_history_corrected_matched.parquet",
            columns=["date", "serial_number", "match_set_id", "match_role", TARGET],
        )
        wide = saved.pivot_table(
            index="match_set_id", columns="match_role",
            values="serial_number", aggfunc="first",
        )
        wide["date"] = saved.groupby("match_set_id")["date"].first()
        saved_keys = set(zip(pd.to_datetime(wide["date"]), wide["treated"], wide["control"]))
        mine_keys = set(zip(pairs["date"], pairs["treated_serial"], pairs["control_serial"]))
        agreement = len(saved_keys & mine_keys) / max(len(saved_keys), 1)
        print(f"Pairs: {len(pairs)} (12f: {len(saved_keys)}), identical: {agreement:.1%}")
        if len(pairs) != len(saved_keys) or agreement < 1.0:
            raise RuntimeError(
                f"{treatment}: the re-implemented matching does not reproduce 12f "
                f"({agreement:.1%} identical pairs)."
            )

        real = effect_row(pairs, rng)
        print(f"Real ATT {real['att'] * 100:+.1f} pp")

        placebo = placebo_runs(treated, pool, rng)
        placebo["treatment"] = treatment
        placebo_tables.append(placebo)
        att = placebo["att"].to_numpy()
        placebo_summary = {
            "replicates": int(len(placebo)),
            "mean_pairs": float(placebo["pairs"].mean()),
            "mean_att": float(att.mean()),
            "att_2_5": float(np.percentile(att, 2.5)),
            "att_97_5": float(np.percentile(att, 97.5)),
            "max_att": float(att.max()),
            "share_mcnemar_p_below_0_05": float((placebo["mcnemar_p"] < 0.05).mean()),
            "share_att_at_least_real": float((att >= real["att"]).mean()),
            "permutation_p": float((1 + np.sum(att >= real["att"])) / (1 + len(att))),
        }
        print(
            f"Placebo ATT mean {placebo_summary['mean_att'] * 100:+.2f} pp, "
            f"95% range {placebo_summary['att_2_5'] * 100:+.2f} to "
            f"{placebo_summary['att_97_5'] * 100:+.2f} pp, "
            f"McNemar p<0.05 in {placebo_summary['share_mcnemar_p_below_0_05']:.1%}"
        )

        bins = DOSE_BINS[treatment]
        per_bin = []
        for lo, hi, label in bins:
            subset = pairs[(pairs["dose"] >= lo) & (pairs["dose"] <= hi)]
            row = {"treatment": treatment, "dose_bin": label, **effect_row(subset, rng)}
            per_bin.append(row)
            dose_rows.append(row)
            print(
                f"  dose {label:>5}: {row['treated_failures']}/{row['pairs']} treated "
                f"vs {row['control_failures']} control failures, "
                f"ATT {row['att'] * 100:+.1f} pp"
            )
        trend_p = dose_trend_p(pairs, bins, rng)
        print(f"  trend p (one-sided) = {trend_p:.4f}")

        summary["treatments"][treatment] = {
            "label": LABEL[treatment],
            "reproduces_12f_pairs": agreement == 1.0,
            "real": real,
            "placebo": placebo_summary,
            "dose_unit": DOSE_UNIT[treatment],
            "dose_response": [
                {k: v for k, v in r.items() if k != "treatment"} for r in per_bin
            ],
            "dose_trend_p_one_sided": trend_p,
        }

    print("\n=== negative control: first CRC error increase ===")
    nc_pairs, nc_treated, _, _ = match_real(cohort, "treat_crc")
    nc = effect_row(nc_pairs, rng)
    print(
        f"Pairs {nc['pairs']} ({nc_treated['serial_number'].nunique()} drives), "
        f"{nc['treated_failures']} vs {nc['control_failures']} failures, "
        f"ATT {nc['att'] * 100:+.2f} pp [{nc['ci_lower'] * 100:+.2f}, {nc['ci_upper'] * 100:+.2f}], "
        f"McNemar p {nc['mcnemar_p']:.3f}"
    )
    summary["negative_control"] = {
        "label": LABEL["treat_crc"],
        "exposure": "first observed CRC error increase, with no degradation event "
                    "that day or before; controls have no CRC or degradation event yet",
        **nc,
    }

    pd.concat(placebo_tables).to_csv(OUTPUT_DIR / "placebo_replicates.csv", index=False)
    pd.DataFrame(dose_rows).to_csv(OUTPUT_DIR / "dose_response.csv", index=False)
    nc_pairs.to_csv(OUTPUT_DIR / "negative_control_pairs.csv", index=False)
    with open(OUTPUT_DIR / "placebo_dose_response_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    make_figure(summary)
    print(f"\nSaved: {OUTPUT_DIR}\nFigure: {FIGURE_FILE}")


# ==========================================================
# FIGURE
# ==========================================================

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
TEXT, TEXT_2 = "#191919", "#666666"


def make_figure(summary: dict) -> None:
    plt.rcParams.update({"font.family": "Arial", "font.size": 9.5})
    fig, axes = plt.subplots(
        1, 3, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.5, 1, 1]}
    )

    # Panel A: real effect vs placebo range, plus the negative control.
    ax = axes[0]
    names = list(TREATMENT_SOURCE)
    y_positions = {name: len(names) - i for i, name in enumerate(names)}
    for name in names:
        t = summary["treatments"][name]
        y = y_positions[name]
        p = t["placebo"]
        ax.plot([p["att_2_5"] * 100, p["att_97_5"] * 100], [y - 0.15] * 2,
                color=GREY, lw=6, solid_capstyle="round", zorder=2)
        r = t["real"]
        ax.plot([r["ci_lower"] * 100, r["ci_upper"] * 100], [y + 0.15] * 2,
                color=BLUE, lw=2, zorder=3)
        ax.scatter(r["att"] * 100, y + 0.15, s=60, color=BLUE,
                   edgecolor="white", linewidth=1.5, zorder=4)
    nc = summary["negative_control"]
    ax.plot([nc["ci_lower"] * 100, nc["ci_upper"] * 100], [0, 0], color=ORANGE, lw=2, zorder=3)
    ax.scatter(nc["att"] * 100, 0, s=60, marker="D", color=ORANGE,
               edgecolor="white", linewidth=1.5, zorder=4)
    ax.axvline(0, color=TEXT_2, lw=0.8, zorder=1)
    ax.set_yticks([y_positions[n] for n in names] + [0])
    ax.set_yticklabels([LABEL[n] for n in names] + ["CRC errors\n(negative control)"])
    ax.set_xlabel("Effect on 30-day failure risk (percentage points)")
    ax.set_title("A. Real effect vs placebo and negative control", loc="left", color=TEXT)
    ax.scatter([], [], s=50, color=BLUE, label="Real event: ATT, 95% CI")
    ax.plot([], [], color=GREY, lw=6, label=f"Placebo: middle 95% of {summary['n_placebo']} runs")
    ax.scatter([], [], s=50, marker="D", color=ORANGE, label="Negative control: ATT, 95% CI")
    ax.legend(loc="lower right", fontsize=8, frameon=False)

    # Panels B, C: dose-response for the two treatments with enough events.
    for ax, name, title in [
        (axes[1], "treat_uncorrectable", "B. Dose-response: uncorrectable errors"),
        (axes[2], "treat_reallocated", "C. Dose-response: reallocated sectors"),
    ]:
        t = summary["treatments"][name]
        rows = t["dose_response"]
        x = np.arange(len(rows))
        att = np.array([r["att"] for r in rows]) * 100
        lo = np.array([r["ci_lower"] for r in rows]) * 100
        hi = np.array([r["ci_upper"] for r in rows]) * 100
        ax.vlines(x, lo, hi, color=BLUE, lw=2, zorder=2)
        ax.plot(x, att, color=BLUE, lw=2, marker="o", ms=7,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        for xi, r, a in zip(x, rows, att):
            ax.annotate(f"{r['treated_failures']}/{r['pairs']}", (xi, a),
                        xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT)
        ax.axhline(0, color=TEXT_2, lw=0.8, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([r["dose_bin"] for r in rows])
        ax.set_xlim(-0.5, len(rows) - 0.4)
        ax.set_xlabel(t["dose_unit"].capitalize())
        ax.set_ylabel("ATT (percentage points)")
        ax.set_title(title, loc="left", color=TEXT)
        ax.text(0.02, 0.97, f"trend p = {t['dose_trend_p_one_sided']:.3f} (one-sided)",
                transform=ax.transAxes, va="top", fontsize=8, color=TEXT_2)

    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x" if ax is axes[0] else "y", color="#e6e6e6", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    fig.text(0.01, 0.005,
             "Labels in B and C: treated drives that failed / matched pairs. "
             "Intervals: cluster bootstrap over matched control drives.",
             fontsize=7.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGURE_FILE, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
