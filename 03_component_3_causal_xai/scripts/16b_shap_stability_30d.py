"""
Step 16b: stability of SHAP explanations for the 30-day reference model.

Two questions, both on the November test month:

  Part A, across models: do the explanations depend on the particular
  training run? The deployed 30d model (09b) is compared with two groups
  of retrained models, all with the 09b hyperparameters:
    - seed group: the deployed setup (train split, Aug-Sep) retrained with
      three other random seeds. The model subsamples 80% of rows and
      columns per tree, so this isolates training randomness.
    - window group: the rolling-origin backtest models of 14b trained on
      Aug only and on Aug-Oct (scale_pos_weight recomputed, drives positive
      in the evaluation month removed from training). The Aug-Sep backtest
      fold is the deployed model itself (14b reproduces 09b exactly), so
      it is not repeated here.
  All models explain the same November rows: every positive row plus a
  fixed random sample of negative rows.

  Part B, across days: for the deployed model, how much does one drive's
  explanation change from one day to the next? Drives: every drive that
  fails within 30 days in November, plus every drive flagged by the
  25-drives-per-day alert budget (the operational setting of 14b).

Stability is measured at two levels:
  - feature level: the 176 model features;
  - factor level: features summed into their canonical factors
    (13b mapping). SHAP values are additive, so the factor value is the
    sum of its features' values. Correlated engineered features of the
    same SMART attribute often swap credit, so stability is judged at
    factor level. (13c's dashboard consensus aggregates differently: it
    adds the features' mean |SHAP|, so its ranks can differ slightly.)

Metrics:
  - Spearman rank correlation of global importance (mean |SHAP|);
  - overlap (Jaccard) of the top-10 features / top-5 factors;
  - per row or per consecutive day: agreement on the top-1 driver and
    Jaccard overlap of the top-5 drivers.

This is EVALUATION ONLY. No model is replaced and fold models are not
saved.

Outputs: results/shap/30d/stability/
"""

from itertools import combinations
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from xgboost import XGBClassifier


# ==========================================================
# SETTINGS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ID = "ST12000NM0008_Q3_Q4"

HORIZON = 30

TARGET = f"failure_within_{HORIZON}d"

RANDOM_STATE = 42

NEGATIVE_SAMPLE_SIZE = 5000

DAILY_ALERT_BUDGET = 25

TOP_FEATURES = 10

TOP_FACTORS = 5

TOP_LOCAL = 5

SEEDS = [7, 123, 2024]

# (training months, evaluation month); Aug-Sep -> Oct is the deployed model
WINDOW_FOLDS = [
    (["2025-08"], "2025-09"),
    (["2025-08", "2025-09", "2025-10"], "2025-11"),
]

DEPLOYED = "deployed (Aug-Sep, seed 42)"

EVAL_MONTH = "2025-11"

FEATURE_MANIFEST = (
    PROJECT_ROOT / "data" / "interim" / "feature_leakage_audit"
    / "model_feature_manifest.csv"
)

FACTOR_MAPPING = (
    PROJECT_ROOT / "data" / "interim" / "integrated_evidence"
    / "shap_feature_to_factor_mapping.csv"
)

SPLIT_ROOT = PROJECT_ROOT / "data" / "processed" / "splits" / DATASET_ID

MODEL_FILE = (
    PROJECT_ROOT / "models" / "reference_model" / f"{HORIZON}d"
    / "xgboost_reference.joblib"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "shap" / f"{HORIZON}d" / "stability"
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

mapping = pd.read_csv(FACTOR_MAPPING).set_index("original_feature")
missing = set(FEATURES) - set(mapping.index)
if missing:
    raise RuntimeError(f"Features without a factor: {sorted(missing)}")

feature_factor = mapping.loc[FEATURES, "factor_id"].to_numpy()
FACTORS = sorted(set(feature_factor))
# features x factors 0/1 matrix: shap @ M sums features into factors
FACTOR_MATRIX = np.stack(
    [(feature_factor == f).astype(float) for f in FACTORS], axis=1
)

print(f"Features: {len(FEATURES)}, factors: {len(FACTORS)}")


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

november = full[full["month"] == EVAL_MONTH].reset_index(drop=True)

deployed = joblib.load(MODEL_FILE)
base_params = deployed.get_params()


# ==========================================================
# HELPERS
# ==========================================================

def shap_values(model, X):
    values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(values, list):
        values = values[1]
    return np.asarray(values)


def top_k(matrix, k):
    """Indices of the k largest |values| per row."""
    return np.argsort(-np.abs(matrix), axis=1)[:, :k]


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def importance(matrix):
    return np.abs(matrix).mean(axis=0)


def global_agreement(imp_a, imp_b, k):
    rho = spearmanr(imp_a, imp_b).statistic
    top_a = np.argsort(-imp_a)[:k]
    top_b = np.argsort(-imp_b)[:k]
    return float(rho), float(jaccard(top_a, top_b))


def local_agreement(shap_a, shap_b, k):
    top1 = (top_k(shap_a, 1)[:, 0] == top_k(shap_b, 1)[:, 0]).mean()
    ta, tb = top_k(shap_a, k), top_k(shap_b, k)
    jac = np.array([jaccard(x, y) for x, y in zip(ta, tb)])
    return float(top1), float(np.median(jac)), float(jac.mean())


# ==========================================================
# PART A: ACROSS MODELS
# ==========================================================

rng = np.random.default_rng(RANDOM_STATE)

pos_idx = np.flatnonzero(november[TARGET].to_numpy() == 1)
neg_idx = np.flatnonzero(november[TARGET].to_numpy() == 0)
neg_pick = rng.choice(neg_idx, size=min(NEGATIVE_SAMPLE_SIZE, len(neg_idx)),
                      replace=False)
sample = november.iloc[np.concatenate([pos_idx, neg_pick])].reset_index(
    drop=True
)
X_sample = sample[FEATURES]
is_pos = sample[TARGET].to_numpy() == 1

print(f"\n[Part A] Explanation sample: {is_pos.sum()} positive rows, "
      f"{(~is_pos).sum()} negative rows (November)")

models = {DEPLOYED: deployed}
groups = {"seed": [DEPLOYED], "window": [DEPLOYED]}


def train(name, train_df, params, group):
    t0 = time.time()
    model = XGBClassifier(**params)
    model.fit(train_df[FEATURES], train_df[TARGET])
    models[name] = model
    groups[group].append(name)
    print(f"  trained {name} on {len(train_df):,} rows "
          f"({time.time() - t0:.0f}s)")


# seed group: same rows and settings as the deployed model, other seeds
deployed_train = full[full["split"] == "train"]
for seed in SEEDS:
    params = dict(base_params)
    params["random_state"] = seed
    train(f"Aug-Sep, seed {seed}", deployed_train, params, "seed")
del deployed_train

# window group: other training periods (14b backtest folds)
for train_months, eval_month in WINDOW_FOLDS:
    eval_positive_drives = set(
        full.loc[(full["month"] == eval_month) & (full[TARGET] == 1),
                 "serial_number"]
    )
    train_df = full[
        full["month"].isin(train_months)
        & ~full["serial_number"].isin(eval_positive_drives)
    ]
    positives = int(train_df[TARGET].sum())
    params = dict(base_params)
    params["scale_pos_weight"] = (len(train_df) - positives) / positives
    params["random_state"] = RANDOM_STATE
    window = ("Aug" if len(train_months) == 1
              else f"Aug-{pd.Timestamp(train_months[-1]).strftime('%b')}")
    train(f"{window}, seed {RANDOM_STATE}", train_df, params, "window")
    del train_df

feature_shap = {}
factor_shap = {}
for name, model in models.items():
    t0 = time.time()
    feature_shap[name] = shap_values(model, X_sample)
    factor_shap[name] = feature_shap[name] @ FACTOR_MATRIX
    print(f"  SHAP {name} ({time.time() - t0:.0f}s)")

# global importance per model
importance_rows = []
for name in models:
    for level, matrix, labels in [
        ("feature", feature_shap[name], FEATURES),
        ("factor", factor_shap[name], FACTORS),
    ]:
        imp = importance(matrix)
        imp_pos = importance(matrix[is_pos])
        order = np.argsort(-imp)
        rank = np.empty(len(imp), dtype=int)
        rank[order] = np.arange(1, len(imp) + 1)
        for i, label in enumerate(labels):
            importance_rows.append({
                "model": name, "level": level, "name": label,
                "mean_abs_shap": float(imp[i]),
                "mean_abs_shap_failure_rows": float(imp_pos[i]),
                "rank": int(rank[i]),
            })
importance_df = pd.DataFrame(importance_rows)
importance_df.to_csv(OUTPUT_DIR / "cross_model_importance.csv", index=False)

# pairwise agreement within each comparison group
pair_rows = []
for group, names in groups.items():
    for a, b in combinations(names, 2):
        for level, store, k in [
            ("feature", feature_shap, TOP_FEATURES),
            ("factor", factor_shap, TOP_FACTORS),
        ]:
            rho, top_jac = global_agreement(
                importance(store[a]), importance(store[b]), k
            )
            rho_pos, top_jac_pos = global_agreement(
                importance(store[a][is_pos]), importance(store[b][is_pos]), k
            )
            top1, jac_med, _ = local_agreement(
                store[a][is_pos], store[b][is_pos], TOP_LOCAL
            )
            pair_rows.append({
                "comparison": group, "model_a": a, "model_b": b,
                "level": level, "top_k": k,
                "global_spearman": rho,
                "global_topk_jaccard": top_jac,
                "failure_rows_spearman": rho_pos,
                "failure_rows_topk_jaccard": top_jac_pos,
                "failure_rows_top1_agreement": top1,
                f"failure_rows_top{TOP_LOCAL}_jaccard_median": jac_med,
            })
pair_df = pd.DataFrame(pair_rows)
pair_df.to_csv(OUTPUT_DIR / "cross_model_agreement.csv", index=False)

top_table = (
    importance_df[importance_df["rank"] <= np.where(
        importance_df["level"] == "feature", TOP_FEATURES, TOP_FACTORS)]
    .sort_values(["level", "model", "rank"])
)
top_table.to_csv(OUTPUT_DIR / "cross_model_top_drivers.csv", index=False)


# ==========================================================
# PART B: ACROSS CONSECUTIVE DAYS (DEPLOYED MODEL)
# ==========================================================

print("\n[Part B] Day-to-day stability, deployed model")

nov = november[ID_COLUMNS + [TARGET]].copy()
nov["risk"] = deployed.predict_proba(november[FEATURES])[:, 1]
rank = nov.groupby("date")["risk"].rank(method="first", ascending=False)

failing = set(nov.loc[nov[TARGET] == 1, "serial_number"])
flagged = set(nov.loc[rank <= DAILY_ALERT_BUDGET, "serial_number"])
drives = failing | flagged

track = november[november["serial_number"].isin(drives)].sort_values(
    ["serial_number", "date"]
).reset_index(drop=True)
print(f"  {len(drives)} drives ({len(failing)} failing, {len(flagged)} "
      f"flagged at K={DAILY_ALERT_BUDGET}), {len(track):,} drive-days")

track_feature = shap_values(deployed, track[FEATURES])
track_factor = track_feature @ FACTOR_MATRIX

serial = track["serial_number"].to_numpy()
dates = track["date"].to_numpy()
consecutive = np.flatnonzero(
    (serial[1:] == serial[:-1])
    & ((dates[1:] - dates[:-1]) == np.timedelta64(1, "D"))
)
prev_i, next_i = consecutive, consecutive + 1

day_rows = []
for level, matrix in [("feature", track_feature), ("factor", track_factor)]:
    a, b = matrix[prev_i], matrix[next_i]
    top1_same = top_k(a, 1)[:, 0] == top_k(b, 1)[:, 0]
    jac = np.array([
        jaccard(x, y) for x, y in zip(top_k(a, TOP_LOCAL), top_k(b, TOP_LOCAL))
    ])
    frame = pd.DataFrame({
        "level": level,
        "serial_number": serial[prev_i],
        "failing_drive": np.isin(serial[prev_i], list(failing)),
        "top1_same": top1_same,
        f"top{TOP_LOCAL}_jaccard": jac,
    })
    day_rows.append(frame)
day_df = pd.concat(day_rows, ignore_index=True)

# per drive first, then across drives, so long-lived drives do not dominate
per_drive = day_df.groupby(["level", "serial_number", "failing_drive"]).agg(
    top1_same=("top1_same", "mean"),
    top5_jaccard=(f"top{TOP_LOCAL}_jaccard", "mean"),
    day_pairs=("top1_same", "size"),
).reset_index()
per_drive.to_csv(OUTPUT_DIR / "day_to_day_per_drive.csv", index=False)

day_summary = []
for (level, group_name), g in per_drive.groupby(
    ["level", per_drive["failing_drive"].map(
        {True: "failing drives", False: "flagged, not failing"})]
):
    day_summary.append({
        "level": level, "drives": group_name, "n_drives": len(g),
        "day_pairs": int(g["day_pairs"].sum()),
        "top1_same_median_over_drives": float(g["top1_same"].median()),
        "top5_jaccard_median_over_drives": float(g["top5_jaccard"].median()),
    })
for level, g in per_drive.groupby("level"):
    day_summary.append({
        "level": level, "drives": "all", "n_drives": len(g),
        "day_pairs": int(g["day_pairs"].sum()),
        "top1_same_median_over_drives": float(g["top1_same"].median()),
        "top5_jaccard_median_over_drives": float(g["top5_jaccard"].median()),
    })
day_summary_df = pd.DataFrame(day_summary)
day_summary_df.to_csv(OUTPUT_DIR / "day_to_day_summary.csv", index=False)


# ==========================================================
# SUMMARY
# ==========================================================

def pair_stats(group, level):
    g = pair_df[(pair_df["comparison"] == group) & (pair_df["level"] == level)]
    return {
        "pairs": int(len(g)),
        "top_k": int(g["top_k"].iloc[0]),
        "global_spearman_min": round(float(g["global_spearman"].min()), 3),
        "global_spearman_median": round(
            float(g["global_spearman"].median()), 3),
        "global_topk_jaccard_min": round(
            float(g["global_topk_jaccard"].min()), 3),
        "global_topk_jaccard_median": round(
            float(g["global_topk_jaccard"].median()), 3),
        "failure_rows_top1_agreement_median": round(
            float(g["failure_rows_top1_agreement"].median()), 3),
        f"failure_rows_top{TOP_LOCAL}_jaccard_median": round(
            float(g[f"failure_rows_top{TOP_LOCAL}_jaccard_median"].median()),
            3),
    }


def top_list(model, level, k):
    g = importance_df[(importance_df["model"] == model)
                      & (importance_df["level"] == level)]
    return g.nsmallest(k, "rank")["name"].tolist()


summary = {
    "horizon_days": HORIZON,
    "evaluation_month": EVAL_MONTH,
    "explanation_sample": {
        "positive_rows": int(is_pos.sum()),
        "negative_rows": int((~is_pos).sum()),
    },
    "models_compared": list(models),
    "features": len(FEATURES),
    "factors": len(FACTORS),
    "comparison_groups": groups,
    "cross_model": {
        group: {
            "feature_level": pair_stats(group, "feature"),
            "factor_level": pair_stats(group, "factor"),
        }
        for group in groups
    },
    "top_factors_by_model": {
        m: top_list(m, "factor", TOP_FACTORS) for m in models
    },
    "day_to_day": {
        "drives": len(drives),
        "failing_drives": len(failing),
        "alert_budget_drives_per_day": DAILY_ALERT_BUDGET,
        "consecutive_day_pairs": int(len(consecutive)),
        "summary": day_summary_df.round(3).to_dict(orient="records"),
    },
    "note": "Evaluation only; no model is replaced.",
    "runtime_seconds": round(time.time() - start, 1),
}

with open(OUTPUT_DIR / "shap_stability_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 60)
print("STEP 16B - SHAP STABILITY COMPLETE")
print("=" * 60)
print(pair_df.round(3).to_string(index=False))
print()
print(day_summary_df.round(3).to_string(index=False))
print(json.dumps(summary["cross_model"], indent=2))
print(json.dumps(summary["top_factors_by_model"], indent=2))
print("\nSaved to", OUTPUT_DIR)
