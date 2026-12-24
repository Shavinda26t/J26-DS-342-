"""
Step 14b: operational performance report for the reference model.

Puts the baseline XGBoost results (09b) in terms that fit a rare-event
problem. The thesis uses the 30-day model only; 7- and 14-day models are
not reported.

  Part A, 30-day horizon, validation and test, using the deployed model:
    - PR-AUC as lift over the base rate (PR-AUC / prevalence)
    - 95% drive-cluster bootstrap CI for PR-AUC (serials are resampled,
      because rows from one drive are not independent)
    - daily alert-budget metrics: each day, flag the top-K drives by risk,
      then report row precision, lift, and drive-level detection of failing
      drives with their lead time before failure

  Part B, 30-day horizon: rolling-origin backtest.
    The 09b hyperparameters are retrained on an expanding window and scored
    on the next month, which gives three out-of-time months instead of one.
    The same rule as 08b applies: any drive with a positive label in the
    evaluation month is removed from the training months. The fold that
    trains on Aug-Sep and evaluates on Oct repeats the original 09b setup,
    so it checks that retraining reproduces 09b.
    This part is EVALUATION ONLY. The deployed model is not replaced, and
    the fold models are not saved.

Outputs: results/reference_model/operational_report/
"""

from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier


# ==========================================================
# SETTINGS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ID = "ST12000NM0008_Q3_Q4"

HORIZONS = [30]

EVAL_SPLITS = ["validation", "test"]

DAILY_ALERT_BUDGETS = [10, 25, 50, 100]

BOOTSTRAP_ITERATIONS = 500

RANDOM_STATE = 42

BACKTEST_HORIZON = 30

# (training months, evaluation month)
BACKTEST_FOLDS = [
    (["2025-08"], "2025-09"),
    (["2025-08", "2025-09"], "2025-10"),
    (["2025-08", "2025-09", "2025-10"], "2025-11"),
]

FEATURE_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "feature_leakage_audit"
    / "model_feature_manifest.csv"
)

SPLIT_ROOT = PROJECT_ROOT / "data" / "processed" / "splits" / DATASET_ID

MODEL_ROOT = PROJECT_ROOT / "models" / "reference_model"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "reference_model"
    / "operational_report"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ID_COLUMNS = ["date", "serial_number", "days_to_failure"]


# ==========================================================
# LOAD FEATURES
# ==========================================================

manifest = pd.read_csv(FEATURE_MANIFEST)

FEATURES = manifest.loc[
    manifest["approved_for_reference_model"] == True, "feature"
].tolist()

print("Approved features:", len(FEATURES))


def load_split(horizon, split_name, with_features=True):
    target = f"failure_within_{horizon}d"
    columns = ID_COLUMNS + [target]
    if with_features:
        columns = FEATURES + columns
    df = pd.read_parquet(
        SPLIT_ROOT / f"{horizon}d" / f"{split_name}.parquet",
        columns=columns,
    )
    df["serial_number"] = df["serial_number"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    df[target] = df[target].astype(int)
    return df


# ==========================================================
# METRIC HELPERS
# ==========================================================

def cluster_bootstrap_pr_auc(y, p, serials, iterations, seed):
    """95% CI for PR-AUC that resamples whole drives with replacement."""
    rng = np.random.default_rng(seed)
    codes, uniques = pd.factorize(serials)
    order = np.argsort(codes, kind="stable")
    boundaries = np.flatnonzero(np.diff(codes[order])) + 1
    groups = np.split(order, boundaries)
    n_groups = len(uniques)

    values = []
    for _ in range(iterations):
        picked = rng.integers(0, n_groups, n_groups)
        idx = np.concatenate([groups[g] for g in picked])
        yb = y[idx]
        if yb.sum() == 0:
            continue
        values.append(average_precision_score(yb, p[idx]))

    values = np.asarray(values)
    return (
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    )


def ranking_summary(y, p, serials, label):
    prevalence = float(y.mean())
    pr_auc = float(average_precision_score(y, p))
    roc_auc = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan
    ci_low, ci_high = cluster_bootstrap_pr_auc(
        y, p, serials, BOOTSTRAP_ITERATIONS, RANDOM_STATE
    )
    return {
        **label,
        "rows": int(len(y)),
        "positive_rows": int(y.sum()),
        "failing_drives": int(pd.Series(serials[y == 1]).nunique()),
        "drives": int(pd.Series(serials).nunique()),
        "prevalence": prevalence,
        "pr_auc": pr_auc,
        "pr_auc_ci95_low": ci_low,
        "pr_auc_ci95_high": ci_high,
        "pr_auc_lift": pr_auc / prevalence,
        "pr_auc_lift_ci95_low": ci_low / prevalence,
        "pr_auc_lift_ci95_high": ci_high / prevalence,
        "roc_auc": roc_auc,
    }


def alert_budget_rows(df, target, prob_col, label):
    """Each day, flag the top-K drives by predicted risk."""
    prevalence = df[target].mean()
    failing = set(df.loc[df[target] == 1, "serial_number"])
    drives_per_day = df.groupby("date").size().median()

    rank = df.groupby("date")[prob_col].rank(
        method="first", ascending=False
    )

    rows = []
    for k in DAILY_ALERT_BUDGETS:
        flagged = df[rank <= k]
        flagged_pos = flagged[flagged[target] == 1]

        precision = flagged[target].mean() if len(flagged) else 0.0
        detected = set(flagged_pos["serial_number"])
        flagged_drives = set(flagged["serial_number"])
        false_alarm_drives = flagged_drives - failing

        # Earliest catch per detected drive: the largest days_to_failure
        # among its flagged positive rows.
        lead = (
            flagged_pos.groupby("serial_number")["days_to_failure"].max()
            if len(flagged_pos)
            else pd.Series(dtype=float)
        )

        rows.append({
            **label,
            "daily_alert_budget_drives": k,
            "share_of_fleet_flagged_per_day": k / drives_per_day,
            "flagged_rows": int(len(flagged)),
            "row_precision": float(precision),
            "row_lift_over_base_rate": float(precision / prevalence),
            "row_recall": float(
                flagged[target].sum() / df[target].sum()
            ),
            "failing_drives": len(failing),
            "failing_drives_detected": len(detected),
            "drive_detection_rate": (
                len(detected) / len(failing) if failing else np.nan
            ),
            "median_lead_days_at_first_catch": (
                float(lead.median()) if len(lead) else np.nan
            ),
            "distinct_drives_flagged": len(flagged_drives),
            "false_alarm_drives": len(false_alarm_drives),
        })
    return rows


# ==========================================================
# PART A: DEPLOYED 30-DAY MODEL
# ==========================================================

start = time.time()

ranking_rows = []
budget_rows = []

for horizon in HORIZONS:
    target = f"failure_within_{horizon}d"
    model = joblib.load(MODEL_ROOT / f"{horizon}d" / "xgboost_reference.joblib")

    for split_name in EVAL_SPLITS:
        print(f"\n[Part A] {horizon}d / {split_name}")
        df = load_split(horizon, split_name)
        df["risk"] = model.predict_proba(df[FEATURES])[:, 1]
        df = df.drop(columns=FEATURES)

        label = {
            "horizon_days": horizon,
            "split": split_name,
            "month": df["date"].dt.strftime("%Y-%m").iloc[0],
        }

        ranking_rows.append(ranking_summary(
            df[target].to_numpy(),
            df["risk"].to_numpy(),
            df["serial_number"].to_numpy(),
            label,
        ))
        budget_rows.extend(alert_budget_rows(df, target, "risk", label))

        r = ranking_rows[-1]
        print(
            f"  PR-AUC {r['pr_auc']:.4f} "
            f"(CI {r['pr_auc_ci95_low']:.4f}-{r['pr_auc_ci95_high']:.4f}), "
            f"prevalence {r['prevalence']:.5f}, "
            f"lift {r['pr_auc_lift']:.0f}x, "
            f"failing drives {r['failing_drives']}"
        )

ranking_df = pd.DataFrame(ranking_rows)
budget_df = pd.DataFrame(budget_rows)

ranking_df.to_csv(OUTPUT_DIR / "lift_summary.csv", index=False)
budget_df.to_csv(OUTPUT_DIR / "daily_alert_budget.csv", index=False)


# ==========================================================
# PART B: ROLLING-ORIGIN BACKTEST (30d, EVALUATION ONLY)
# ==========================================================

target = f"failure_within_{BACKTEST_HORIZON}d"

print(f"\n[Part B] Loading all {BACKTEST_HORIZON}d split rows...")

full = pd.concat(
    [
        load_split(BACKTEST_HORIZON, s)
        for s in ["train", "validation", "test"]
    ],
    ignore_index=True,
)
full["month"] = full["date"].dt.strftime("%Y-%m")

reference = joblib.load(
    MODEL_ROOT / f"{BACKTEST_HORIZON}d" / "xgboost_reference.joblib"
)
base_params = reference.get_params()

backtest_rows = []
backtest_budget_rows = []

for train_months, eval_month in BACKTEST_FOLDS:

    fold_name = f"train {train_months[0]}..{train_months[-1]} -> {eval_month}"
    print(f"\n[Part B] {fold_name}")

    eval_df = full[full["month"] == eval_month]
    eval_positive_drives = set(
        eval_df.loc[eval_df[target] == 1, "serial_number"]
    )

    train_df = full[
        full["month"].isin(train_months)
        & ~full["serial_number"].isin(eval_positive_drives)
    ]

    positives = int(train_df[target].sum())
    negatives = int(len(train_df) - positives)

    params = dict(base_params)
    params["scale_pos_weight"] = negatives / positives
    params["random_state"] = RANDOM_STATE

    model = XGBClassifier(**params)

    t0 = time.time()
    model.fit(train_df[FEATURES], train_df[target])
    train_seconds = time.time() - t0

    scored = eval_df[ID_COLUMNS + [target]].copy()
    scored["risk"] = model.predict_proba(eval_df[FEATURES])[:, 1]

    label = {
        "fold": fold_name,
        "train_months": "+".join(train_months),
        "eval_month": eval_month,
        "train_rows": int(len(train_df)),
        "train_positive_rows": positives,
        "train_seconds": round(train_seconds, 1),
    }

    backtest_rows.append(ranking_summary(
        scored[target].to_numpy(),
        scored["risk"].to_numpy(),
        scored["serial_number"].to_numpy(),
        label,
    ))
    backtest_budget_rows.extend(
        alert_budget_rows(scored, target, "risk", label)
    )

    r = backtest_rows[-1]
    print(
        f"  PR-AUC {r['pr_auc']:.4f} "
        f"(CI {r['pr_auc_ci95_low']:.4f}-{r['pr_auc_ci95_high']:.4f}), "
        f"lift {r['pr_auc_lift']:.0f}x, "
        f"failing drives {r['failing_drives']}, "
        f"{train_seconds:.0f}s"
    )

    del model, train_df, scored

backtest_df = pd.DataFrame(backtest_rows)
backtest_budget_df = pd.DataFrame(backtest_budget_rows)

backtest_df.to_csv(OUTPUT_DIR / "rolling_backtest_30d.csv", index=False)
backtest_budget_df.to_csv(
    OUTPUT_DIR / "rolling_backtest_30d_alert_budget.csv", index=False
)


# ==========================================================
# SUMMARY
# ==========================================================

summary = {
    "bootstrap": {
        "iterations": BOOTSTRAP_ITERATIONS,
        "unit": "drive (serial_number)",
        "interval": "95% percentile",
    },
    "alert_budget_definition": (
        "Each day, the K drives with the highest predicted risk are "
        "flagged. A failing drive counts as detected if it was flagged on "
        "any day inside its failure horizon. Lead days are days_to_failure "
        "at the earliest such flag."
    ),
    "backtest": {
        "horizon_days": BACKTEST_HORIZON,
        "hyperparameters": "identical to 09b; scale_pos_weight recomputed per fold",
        "exclusion_rule": (
            "drives with a positive label in the evaluation month are "
            "removed from the training months (same rule as 08b)"
        ),
        "note": "Evaluation only; the deployed model is not replaced.",
        "pr_auc_mean": float(backtest_df["pr_auc"].mean()),
        "pr_auc_min": float(backtest_df["pr_auc"].min()),
        "pr_auc_max": float(backtest_df["pr_auc"].max()),
        "lift_mean": float(backtest_df["pr_auc_lift"].mean()),
    },
    "runtime_seconds": round(time.time() - start, 1),
}

with open(OUTPUT_DIR / "operational_report_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 60)
print("STEP 14B - OPERATIONAL REPORT COMPLETE")
print("=" * 60)
print(ranking_df[[
    "horizon_days", "split", "pr_auc", "pr_auc_ci95_low",
    "pr_auc_ci95_high", "pr_auc_lift", "failing_drives",
]].to_string(index=False))
print()
print(backtest_df[[
    "fold", "pr_auc", "pr_auc_ci95_low", "pr_auc_ci95_high",
    "pr_auc_lift", "failing_drives",
]].to_string(index=False))
print("\nOutputs saved to:")
print(OUTPUT_DIR)
