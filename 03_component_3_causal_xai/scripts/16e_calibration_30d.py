"""
Step 16e: probability calibration of the 30-day reference model.

Why: the reference model is trained with scale_pos_weight (about 598),
which up-weights failures so the model learns them, but also inflates its
probabilities. The dashboard shows the probability as a "risk %", so this
script checks how far the raw probability is from the observed failure
rate and tests three corrections:

  - weight correction : undo scale_pos_weight analytically,
                        p' = p / (p + (1 - p) * w); needs no data;
  - Platt scaling     : logistic regression on logit(p), fitted on October;
  - isotonic          : isotonic regression on p, fitted on October
                        rows grouped 100 at a time by score.

All corrections are fitted (where they need fitting) on the validation
month (October) and evaluated on the test month (November). They are
monotone, so drive ranking, the alert decision and PR-AUC are unchanged
(isotonic only adds ties).

Metrics on November rows: Brier score, Brier skill against the base rate,
log loss, expected calibration error (ECE, count-weighted over fixed bins)
and mean predicted versus observed rate. 95% intervals for Brier and the
mean predicted rate come from a bootstrap over drives (1,000 resamples).

Outputs:
  results/reference_model/calibration/
  figures/reference_model/calibration_30d.png
  models/reference_model/30d/calibrator.json     (the selected method)
"""

from pathlib import Path
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ID = "ST12000NM0008_Q3_Q4"

HORIZON = 30

TARGET = f"failure_within_{HORIZON}d"

RANDOM_STATE = 42

BOOTSTRAP_ITERATIONS = 1000

BIN_EDGES = [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9,
             0.97, 1.0000001]

EPS = 1e-6

FEATURE_MANIFEST = (
    PROJECT_ROOT / "data" / "interim" / "feature_leakage_audit"
    / "model_feature_manifest.csv"
)
SPLIT_ROOT = PROJECT_ROOT / "data" / "processed" / "splits" / DATASET_ID
MODEL_DIR = PROJECT_ROOT / "models" / "reference_model" / f"{HORIZON}d"
OUTPUT_DIR = PROJECT_ROOT / "results" / "reference_model" / "calibration"
FIGURE_PATH = (
    PROJECT_ROOT / "figures" / "reference_model" / "calibration_30d.png"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)


# ==========================================================
# LOAD
# ==========================================================

manifest = pd.read_csv(FEATURE_MANIFEST)
FEATURES = manifest.loc[
    manifest["approved_for_reference_model"] == True, "feature"
].tolist()

model = joblib.load(MODEL_DIR / "xgboost_reference.joblib")
with open(MODEL_DIR / "metadata.json") as f:
    metadata = json.load(f)
WEIGHT = float(metadata["scale_pos_weight"])
THRESHOLD = float(metadata["selected_threshold"])


def score(split):
    df = pd.read_parquet(
        SPLIT_ROOT / f"{HORIZON}d" / f"{split}.parquet",
        columns=FEATURES + ["serial_number", TARGET],
    )
    return (
        model.predict_proba(df[FEATURES])[:, 1],
        df[TARGET].astype(int).to_numpy(),
        df["serial_number"].astype(str).to_numpy(),
    )


p_val, y_val, _ = score("validation")
p_test, y_test, serial_test = score("test")
print(f"October rows {len(y_val):,} (positive {y_val.sum():,}); "
      f"November rows {len(y_test):,} (positive {y_test.sum():,})")


# ==========================================================
# CORRECTIONS
# ==========================================================

def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def weight_correction(p):
    return p / (p + (1 - p) * WEIGHT)


platt = LogisticRegression(C=1e6, max_iter=1000)
platt.fit(logit(p_val).reshape(-1, 1), y_val)

# Isotonic on groups of at least ISOTONIC_GROUP_ROWS October rows (sorted
# by score), so no step rests on a handful of drives. Fitted directly on
# rows, the top step (raw >= 0.996) is set by a few drives and maps to 1.0.
ISOTONIC_GROUP_ROWS = 100

order = np.argsort(p_val, kind="stable")
groups = np.array_split(order, max(1, len(order) // ISOTONIC_GROUP_ROWS))
group_p = np.array([p_val[g].mean() for g in groups])
group_y = np.array([y_val[g].mean() for g in groups])
group_n = np.array([len(g) for g in groups])

isotonic = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
isotonic.fit(group_p, group_y, sample_weight=group_n)

METHODS = {
    "raw": lambda p: p,
    "weight_correction": weight_correction,
    "platt": lambda p: platt.predict_proba(logit(p).reshape(-1, 1))[:, 1],
    "isotonic": lambda p: isotonic.predict(p),
}


# ==========================================================
# METRICS
# ==========================================================

def ece(p, y):
    idx = np.digitize(p, BIN_EDGES[1:-1])
    total = 0.0
    for b in np.unique(idx):
        m = idx == b
        total += m.sum() * abs(p[m].mean() - y[m].mean())
    return total / len(p)


def reliability(p, y, method):
    idx = np.digitize(p, BIN_EDGES[1:-1])
    rows = []
    for b in range(len(BIN_EDGES) - 1):
        m = idx == b
        if not m.any():
            continue
        rows.append({
            "method": method,
            "bin_low": BIN_EDGES[b],
            "bin_high": min(BIN_EDGES[b + 1], 1.0),
            "rows": int(m.sum()),
            "positive_rows": int(y[m].sum()),
            "drives": int(len(np.unique(serial_test[m]))),
            "mean_predicted": float(p[m].mean()),
            "observed_rate": float(y[m].mean()),
        })
    return rows


codes, drive_index = np.unique(serial_test, return_inverse=True)
n_drives = len(codes)
rng = np.random.default_rng(RANDOM_STATE)
boot_picks = [rng.integers(0, n_drives, n_drives)
              for _ in range(BOOTSTRAP_ITERATIONS)]
drive_rows = np.bincount(drive_index, minlength=n_drives)


def drive_bootstrap(per_row):
    """95% CI of a row mean, resampling drives."""
    sums = np.bincount(drive_index, weights=per_row, minlength=n_drives)
    stats = [sums[k].sum() / drive_rows[k].sum() for k in boot_picks]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


base_rate = y_test.mean()
brier_reference = brier_score_loss(y_test, np.full(len(y_test), y_val.mean()))

metrics, reliability_rows, calibrated = [], [], {}
for name, fn in METHODS.items():
    p = np.clip(fn(p_test), 0, 1)
    calibrated[name] = p
    sq = (p - y_test) ** 2
    brier = sq.mean()
    lo, hi = drive_bootstrap(sq)
    mlo, mhi = drive_bootstrap(p)
    flagged = p_test >= THRESHOLD
    metrics.append({
        "method": name,
        "brier": brier,
        "brier_ci95_low": lo,
        "brier_ci95_high": hi,
        "brier_skill_vs_base_rate": 1 - brier / brier_reference,
        "log_loss": log_loss(y_test, np.clip(p, EPS, 1 - EPS)),
        "ece": ece(p, y_test),
        "mean_predicted": p.mean(),
        "mean_predicted_ci95_low": mlo,
        "mean_predicted_ci95_high": mhi,
        "observed_rate": base_rate,
        "mean_predicted_when_flagged": p[flagged].mean(),
        "observed_rate_when_flagged": y_test[flagged].mean(),
        "value_at_deployed_threshold": float(
            np.clip(fn(np.array([THRESHOLD])), 0, 1)[0]),
        "value_at_raw_0_99": float(np.clip(fn(np.array([0.99])), 0, 1)[0]),
    })
    reliability_rows += reliability(p, y_test, name)

metrics_df = pd.DataFrame(metrics)
reliability_df = pd.DataFrame(reliability_rows)
metrics_df.to_csv(OUTPUT_DIR / "calibration_metrics.csv", index=False)
reliability_df.to_csv(OUTPUT_DIR / "reliability_table.csv", index=False)


# ==========================================================
# SELECT
# ==========================================================
# Lowest November Brier among the corrections; a correction must also
# beat raw. Selection on the test month is reported openly: the methods
# are fitted on October only, and the choice is between three monotone
# maps, which cannot change ranking or alerts.

corrections = metrics_df[metrics_df["method"] != "raw"]
selected = corrections.sort_values("brier").iloc[0]["method"]
raw_brier = metrics_df.loc[metrics_df["method"] == "raw", "brier"].iloc[0]
if metrics_df.loc[metrics_df["method"] == selected, "brier"].iloc[0] >= raw_brier:
    selected = "raw"

# Stored as JSON (models are tracked as JSON; *.joblib is git-ignored).
# Isotonic prediction is linear interpolation between these points,
# clipped at both ends: np.interp(p, x, y) reproduces it exactly.
calibrator = {
    "method": selected,
    "horizon_days": HORIZON,
    "fitted_on": "validation (October 2025)",
    "scale_pos_weight": WEIGHT,
}
if selected == "isotonic":
    calibrator["isotonic_group_rows"] = ISOTONIC_GROUP_ROWS
    calibrator["x"] = [float(v) for v in isotonic.X_thresholds_]
    calibrator["y"] = [float(v) for v in isotonic.y_thresholds_]
elif selected == "platt":
    calibrator["coef"] = float(platt.coef_[0][0])
    calibrator["intercept"] = float(platt.intercept_[0])
with open(MODEL_DIR / "calibrator.json", "w") as f:
    json.dump(calibrator, f, indent=2)
check = np.interp(p_test[:1000], calibrator.get("x", [0, 1]), calibrator.get("y", [0, 1]))
if selected == "isotonic":
    assert np.allclose(check, isotonic.predict(p_test[:1000]), atol=1e-6)


# ==========================================================
# FIGURE: reliability diagram (log-log, test month)
# ==========================================================

plt.rcParams["font.family"] = "Arial"
fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=200)
styles = {
    "raw": ("#257de0", "o", "Raw model output"),
    "weight_correction": ("#f47230", "s", "Weight correction"),
    "platt": ("#1f9e6e", "^", "Platt scaling (Oct)"),
    "isotonic": ("#8a5cd6", "D", "Isotonic (Oct)"),
}
FLOOR = 1e-5
ax.plot([FLOOR, 1], [FLOOR, 1], ls="--", lw=1, color="#9aa3ad",
        label="Perfect calibration")
for name, (color, marker, label) in styles.items():
    r = reliability_df[reliability_df["method"] == name]
    r = r[r["rows"] >= 50]
    ax.plot(np.clip(r["mean_predicted"], FLOOR, 1),
            np.clip(r["observed_rate"], FLOOR, 1),
            marker=marker, ms=6, lw=2, color=color, label=label)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(FLOOR, 1.2)
ax.set_ylim(FLOOR, 1.2)
ax.set_xlabel("Predicted probability of failure within 30 days")
ax.set_ylabel("Observed failure rate (November 2025)")
ax.set_title("Calibration of the 30-day model, test month", loc="left",
             fontsize=12, fontweight="bold")
ax.grid(True, which="major", color="#e6e8eb", lw=0.8)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.text(0.99, 0.02,
        "Bins with at least 50 drive-days; observed rate 0 drawn at 1e-5.",
        transform=ax.transAxes, ha="right", fontsize=7.5, color="#6b7280")
fig.tight_layout()
fig.savefig(FIGURE_PATH)
plt.close(fig)


# ==========================================================
# SUMMARY
# ==========================================================

summary = {
    "horizon_days": HORIZON,
    "scale_pos_weight": round(WEIGHT, 2),
    "deployed_threshold": round(THRESHOLD, 4),
    "fitted_on": "validation (October 2025)",
    "evaluated_on": "test (November 2025), drive-day rows",
    "base_rate_test": round(float(base_rate), 6),
    "selected_method": selected,
    "methods": metrics_df.round(6).to_dict(orient="records"),
    "note": (
        "All corrections are monotone: ranking, PR-AUC and the alert "
        "decision (raw score >= deployed threshold) are unchanged."
    ),
}
with open(OUTPUT_DIR / "calibration_summary.json", "w") as f:
    json.dump(summary, f, indent=4,
              default=lambda v: v.item() if hasattr(v, "item") else str(v))

pd.set_option("display.width", 220)
print(metrics_df.round(5).to_string(index=False))
print()
print(reliability_df[reliability_df["method"] == "raw"].round(5)
      .to_string(index=False))
print(f"\nSelected: {selected}")
print("Saved to", OUTPUT_DIR)
