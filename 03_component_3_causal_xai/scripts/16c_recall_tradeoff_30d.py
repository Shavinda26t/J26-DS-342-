"""
Step 16c: recall / false-alarm trade-off for 30-day failure warnings.

Why: at its validation best-F1 threshold the reference model catches about
4 in 10 failing drives. This script asks how much of the missing recall is
a property of the data (drives that give no SMART warning) and how much is
a property of the model and its operating point.

Approaches compared, each flags a drive-day:
  - model   : reference XGBoost risk >= threshold, over a grid of thresholds
              (the deployed threshold is the validation best-F1 value);
  - rule    : a core error counter (reallocated sectors SMART 5, reported
              uncorrectable SMART 187, pending sectors SMART 197) changed
              within the trailing window (its rolling std over the window is
              above zero). Uses the same leak-free rolling features as the
              model, so it only looks at the past;
  - hybrid  : model >= deployed threshold OR rule.

Evaluation unit: drive-month. Within a month, a failing drive (any row with
failure_within_30d = 1) is CAUGHT if it is flagged on at least one of its
positive rows; a non-failing drive that is flagged on any day is a FALSE
ALARM. Drive precision = caught / (caught + false alarms). Lead time = days
to failure at the earliest flagged positive row.

Two settings:
  A. deployed 30d model, November test month (what the dashboard serves);
  B. pooled out-of-time months Sep, Oct, Nov: each month scored by a model
     trained only on earlier months (the 14b rolling-origin folds, same
     hyperparameters, scale_pos_weight recomputed, drives positive in the
     evaluation month removed from training). Fold models are not saved.

Also reports the "silent" failing drives: no change in any core error
counter in the 30-day window on any positive row. No SMART-based method
using these counters can catch them.

95% intervals: bootstrap over drives (1,000 resamples).

Outputs: results/reference_model/recall_tradeoff/
"""

from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ID = "ST12000NM0008_Q3_Q4"

HORIZON = 30

TARGET = f"failure_within_{HORIZON}d"

RANDOM_STATE = 42

BOOTSTRAP_ITERATIONS = 1000

THRESHOLD_GRID = [0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01,
                  0.005, 0.002, 0.001]

CORE_COUNTERS = {
    "smart_5_raw": "reallocated sectors",
    "smart_187_raw": "reported uncorrectable errors",
    "smart_197_raw": "current pending sectors",
}

RULE_WINDOWS = [30, 7]

BACKTEST_FOLDS = [
    (["2025-08"], "2025-09"),
    (["2025-08", "2025-09"], "2025-10"),
    (["2025-08", "2025-09", "2025-10"], "2025-11"),
]

FEATURE_MANIFEST = (
    PROJECT_ROOT / "data" / "interim" / "feature_leakage_audit"
    / "model_feature_manifest.csv"
)

SPLIT_ROOT = PROJECT_ROOT / "data" / "processed" / "splits" / DATASET_ID

MODEL_DIR = PROJECT_ROOT / "models" / "reference_model" / f"{HORIZON}d"

OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "reference_model" / "recall_tradeoff"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ID_COLUMNS = ["date", "serial_number", "days_to_failure"]


# ==========================================================
# LOAD
# ==========================================================

start = time.time()

manifest = pd.read_csv(FEATURE_MANIFEST)
FEATURES = manifest.loc[
    manifest["approved_for_reference_model"] == True, "feature"
].tolist()

RULE_FEATURES = [
    f"{counter}_std_{w}d" for counter in CORE_COUNTERS for w in RULE_WINDOWS
]
missing = set(RULE_FEATURES) - set(FEATURES)
if missing:
    raise RuntimeError(f"Rule features not in the feature set: {missing}")


def load_split(split_name):
    df = pd.read_parquet(
        SPLIT_ROOT / f"{HORIZON}d" / f"{split_name}.parquet",
        columns=FEATURES + ID_COLUMNS + [TARGET],
    )
    df["serial_number"] = df["serial_number"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    df[TARGET] = df[TARGET].astype(int)
    return df


full = pd.concat(
    [load_split(s).assign(split=s) for s in ["train", "validation", "test"]],
    ignore_index=True,
)
full["month"] = full["date"].dt.strftime("%Y-%m")

deployed = joblib.load(MODEL_DIR / "xgboost_reference.joblib")
with open(MODEL_DIR / "metadata.json") as f:
    DEPLOYED_THRESHOLD = float(json.load(f)["selected_threshold"])
print(f"Deployed threshold: {DEPLOYED_THRESHOLD:.4f}")


def rule_flags(df, window):
    cols = [f"{c}_std_{window}d" for c in CORE_COUNTERS]
    return (df[cols].fillna(0) > 0).any(axis=1).to_numpy()


# ==========================================================
# SCORE EACH SETTING
# ==========================================================

def score_month(df, risk, setting, month):
    """Per drive-day frame with every approach's flag."""
    out = df[ID_COLUMNS + [TARGET]].copy()
    out["setting"] = setting
    out["month"] = month
    out["risk"] = risk
    for w in RULE_WINDOWS:
        out[f"rule_{w}d"] = rule_flags(df, w)
    return out


scored = []

# A. deployed model, November
nov = full[full["month"] == "2025-11"]
scored.append(score_month(
    nov, deployed.predict_proba(nov[FEATURES])[:, 1],
    "A_deployed_nov", "2025-11",
))
print("Scored setting A (deployed, November)")

# B. pooled out-of-time months
base_params = deployed.get_params()
for train_months, eval_month in BACKTEST_FOLDS:
    eval_df = full[full["month"] == eval_month]
    positive_drives = set(eval_df.loc[eval_df[TARGET] == 1, "serial_number"])
    train_df = full[
        full["month"].isin(train_months)
        & ~full["serial_number"].isin(positive_drives)
    ]
    positives = int(train_df[TARGET].sum())
    params = dict(base_params)
    params["scale_pos_weight"] = (len(train_df) - positives) / positives
    params["random_state"] = RANDOM_STATE
    t0 = time.time()
    model = XGBClassifier(**params)
    model.fit(train_df[FEATURES], train_df[TARGET])
    scored.append(score_month(
        eval_df, model.predict_proba(eval_df[FEATURES])[:, 1],
        "B_pooled_out_of_time", eval_month,
    ))
    print(f"Scored setting B month {eval_month} ({time.time() - t0:.0f}s)")
    del model, train_df

scored = pd.concat(scored, ignore_index=True)
del full


# ==========================================================
# DRIVE-MONTH TABLE PER APPROACH
# ==========================================================

def approaches(frame):
    """name -> boolean flag per drive-day."""
    flags = {}
    for t in THRESHOLD_GRID + [DEPLOYED_THRESHOLD]:
        label = ("model @ deployed threshold"
                 if t == DEPLOYED_THRESHOLD else f"model @ {t:g}")
        flags[(label, "model", t)] = frame["risk"].to_numpy() >= t
    for w in RULE_WINDOWS:
        flags[(f"rule: core counter changed, {w}d", "rule", np.nan)] = (
            frame[f"rule_{w}d"].to_numpy()
        )
        flags[(f"hybrid: model @ deployed OR rule {w}d", "hybrid",
               DEPLOYED_THRESHOLD)] = (
            (frame["risk"].to_numpy() >= DEPLOYED_THRESHOLD)
            | frame[f"rule_{w}d"].to_numpy()
        )
    return flags


def drive_table(frame, flag):
    f = frame[["setting", "month", "serial_number", TARGET,
               "days_to_failure"]].copy()
    f["flag"] = flag
    f["flag_pos"] = f["flag"] & (f[TARGET] == 1)
    f["lead"] = np.where(f["flag_pos"], f["days_to_failure"], np.nan)
    return f.groupby(["setting", "month", "serial_number"]).agg(
        failing=(TARGET, "max"),
        flagged=("flag", "max"),
        caught=("flag_pos", "max"),
        lead=("lead", "max"),
    ).reset_index()


def summarise(drives):
    failing = drives["failing"] == 1
    caught = int(drives.loc[failing, "caught"].sum())
    n_fail = int(failing.sum())
    false_alarm = int(drives.loc[~failing, "flagged"].sum())
    n_healthy = int((~failing).sum())
    return {
        "failing_drive_months": n_fail,
        "caught": caught,
        "recall": caught / n_fail if n_fail else np.nan,
        "false_alarm_drive_months": false_alarm,
        "false_alarm_rate": false_alarm / n_healthy,
        "drive_precision": (caught / (caught + false_alarm)
                            if caught + false_alarm else np.nan),
        "median_lead_days": float(drives.loc[failing & drives["caught"],
                                             "lead"].median()),
    }


def bootstrap(drives, rng):
    """95% CI for recall and precision, resampling drives."""
    serials = drives["serial_number"].unique()
    groups = drives.groupby("serial_number").indices
    recalls, precisions = [], []
    arr_fail = drives["failing"].to_numpy() == 1
    arr_caught = drives["caught"].to_numpy().astype(bool)
    arr_flag = drives["flagged"].to_numpy().astype(bool)
    for _ in range(BOOTSTRAP_ITERATIONS):
        pick = rng.choice(serials, size=len(serials), replace=True)
        idx = np.concatenate([groups[s] for s in pick])
        fail = arr_fail[idx]
        c = (arr_caught[idx] & fail).sum()
        fa = (arr_flag[idx] & ~fail).sum()
        if fail.sum():
            recalls.append(c / fail.sum())
        if c + fa:
            precisions.append(c / (c + fa))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return q(recalls), q(precisions)


rng = np.random.default_rng(RANDOM_STATE)
rows = []
key_approaches = {
    "model @ deployed threshold",
    "rule: core counter changed, 30d",
    "hybrid: model @ deployed OR rule 30d",
}

for setting, frame in scored.groupby("setting"):
    for (label, kind, threshold), flag in approaches(frame).items():
        drives = drive_table(frame, flag)
        row = {"setting": setting, "approach": label, "kind": kind,
               "threshold": threshold, **summarise(drives)}
        if label in key_approaches:
            (rl, rh), (pl, ph) = bootstrap(drives, rng)
            row.update(recall_ci95_low=rl, recall_ci95_high=rh,
                       precision_ci95_low=pl, precision_ci95_high=ph)
        rows.append(row)

result = pd.DataFrame(rows)
result.to_csv(OUTPUT_DIR / "recall_tradeoff.csv", index=False)


# ==========================================================
# SILENT FAILING DRIVES
# ==========================================================

silent_rows = []
for setting, frame in scored.groupby("setting"):
    pos = frame[frame[TARGET] == 1]
    per_drive = pos.groupby(["month", "serial_number"]).agg(
        any_change=("rule_30d", "max")
    ).reset_index()
    model_caught = drive_table(
        frame, frame["risk"].to_numpy() >= DEPLOYED_THRESHOLD
    )
    model_caught = model_caught[model_caught["failing"] == 1][
        ["month", "serial_number", "caught"]
    ]
    per_drive = per_drive.merge(model_caught, on=["month", "serial_number"])
    n = len(per_drive)
    silent = int((~per_drive["any_change"]).sum())
    missed = per_drive[~per_drive["caught"]]
    silent_rows.append({
        "setting": setting,
        "failing_drive_months": n,
        "silent_no_core_counter_change": silent,
        "silent_share": silent / n,
        "max_recall_from_core_counters": (n - silent) / n,
        "model_missed": int(len(missed)),
        "model_missed_with_counter_change": int(missed["any_change"].sum()),
        "model_missed_silent": int((~missed["any_change"]).sum()),
    })

silent_df = pd.DataFrame(silent_rows)
silent_df.to_csv(OUTPUT_DIR / "silent_failures.csv", index=False)


# ==========================================================
# TWO-TIER ALERTING (what the dashboard serves)
# ==========================================================
# Tier 1 URGENT: model >= deployed threshold.
# Tier 2 WATCH : rule (core counter changed, 30d) but not URGENT.
# Each drive-month gets its highest tier. A failing drive's tier comes
# from its positive rows (as for "caught" above); a healthy drive's tier
# comes from every row of the month (as for "false alarm").

TIER_ORDER = ["URGENT", "WATCH", "NONE"]


def drive_tiers(frame):
    f = frame[["setting", "month", "serial_number", TARGET]].copy()
    f["urgent"] = frame["risk"].to_numpy() >= DEPLOYED_THRESHOLD
    f["rule"] = frame["rule_30d"].to_numpy()
    failing = f.groupby(["setting", "month", "serial_number"])[TARGET].transform("max") == 1
    # failing drives: only their positive rows count
    f = f[~failing | (f[TARGET] == 1)]
    d = f.groupby(["setting", "month", "serial_number"]).agg(
        failing=(TARGET, "max"), urgent=("urgent", "max"), rule=("rule", "max"),
    ).reset_index()
    d["tier"] = np.where(d["urgent"], "URGENT",
                         np.where(d["rule"], "WATCH", "NONE"))
    return d


tier_rows = []
for setting, frame in scored.groupby("setting"):
    d = drive_tiers(frame)
    n_fail = int((d["failing"] == 1).sum())
    n_healthy = int((d["failing"] == 0).sum())
    for tier in TIER_ORDER:
        t = d[d["tier"] == tier]
        failing = int((t["failing"] == 1).sum())
        healthy = int((t["failing"] == 0).sum())
        tier_rows.append({
            "setting": setting,
            "tier": tier,
            "drive_months": failing + healthy,
            "failing_drive_months": failing,
            "share_of_failing_drives": failing / n_fail,
            "healthy_drive_months": healthy,
            "share_of_healthy_drives": healthy / n_healthy,
            "precision": failing / (failing + healthy) if failing + healthy else np.nan,
        })

tier_df = pd.DataFrame(tier_rows)
tier_df.to_csv(OUTPUT_DIR / "two_tier_alerting.csv", index=False)


# ==========================================================
# SUMMARY
# ==========================================================

def pick(setting, approach):
    r = result[(result["setting"] == setting)
               & (result["approach"] == approach)].iloc[0]
    out = {k: (None if isinstance(v, float) and not np.isfinite(v)
               else (round(v, 4) if isinstance(v, float) else v))
           for k, v in r.items() if k not in ("setting", "approach", "kind")}
    return out


summary = {
    "horizon_days": HORIZON,
    "deployed_threshold": round(DEPLOYED_THRESHOLD, 4),
    "core_counters": CORE_COUNTERS,
    "unit": "drive-month",
    "definitions": {
        "caught": "failing drive flagged on at least one of its positive days",
        "false_alarm": "non-failing drive flagged on any day of the month",
        "drive_precision": "caught / (caught + false alarms)",
        "rule": "core counter rolling std over the window > 0 (it changed)",
    },
    "settings": {
        s: {a: pick(s, a) for a in sorted(key_approaches)}
        for s in result["setting"].unique()
    },
    "silent_failures": silent_df.round(4).to_dict(orient="records"),
    "two_tier": {
        "definition": {
            "URGENT": "model risk >= deployed threshold",
            "WATCH": "a core error counter changed in the last 30 days, model below threshold",
            "NONE": "neither",
        },
        "tiers": tier_df.round(4).to_dict(orient="records"),
    },
    "note": "Evaluation only; the deployed model and threshold are unchanged.",
    "runtime_seconds": round(time.time() - start, 1),
}

with open(OUTPUT_DIR / "recall_tradeoff_summary.json", "w") as f:
    json.dump(summary, f, indent=4,
              default=lambda v: v.item() if hasattr(v, "item") else str(v))

pd.set_option("display.width", 220)
cols = ["setting", "approach", "failing_drive_months", "caught", "recall",
        "false_alarm_drive_months", "false_alarm_rate", "drive_precision",
        "median_lead_days"]
print(result[cols].round(4).to_string(index=False))
print()
print(silent_df.round(3).to_string(index=False))
print()
print(tier_df.round(4).to_string(index=False))
print("\nSaved to", OUTPUT_DIR)
