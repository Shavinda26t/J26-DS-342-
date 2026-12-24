"""
Step 16d: figure for the recall / false-alarm trade-off (reads 16c output).

Pooled out-of-time months (Sep-Nov 2025). x = share of healthy drives
flagged per month (log scale), y = share of failing drives caught.
The model is drawn as a threshold curve; the error-counter rules as points;
the dashed line is the most any rule on the core error counters can catch.

Output: figures/reference_model/recall_tradeoff_30d.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = PROJECT_ROOT / "results" / "reference_model" / "recall_tradeoff"

FIGURE_DIR = PROJECT_ROOT / "figures" / "reference_model"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

SETTING = "B_pooled_out_of_time"

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "Arial", "font.size": 10})

r = pd.read_csv(RESULT_DIR / "recall_tradeoff.csv")
r = r[r["setting"] == SETTING]
silent = pd.read_csv(RESULT_DIR / "silent_failures.csv")
ceiling = float(
    silent.loc[silent["setting"] == SETTING, "max_recall_from_core_counters"]
    .iloc[0]
)
n_fail = int(r["failing_drive_months"].iloc[0])

curve = r[(r["kind"] == "model")
          & (r["approach"] != "model @ deployed threshold")]
curve = curve.sort_values("false_alarm_rate")
deployed = r[r["approach"] == "model @ deployed threshold"].iloc[0]
rule30 = r[r["approach"] == "rule: core counter changed, 30d"].iloc[0]
rule7 = r[r["approach"] == "rule: core counter changed, 7d"].iloc[0]

fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)

ax.axhline(ceiling * 100, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(0.031, ceiling * 100 - 4.2,
        f"Ceiling for core error counters: {ceiling:.0%} "
        "(the rest show no counter change)",
        color=TEXT_2, fontsize=8.5, va="bottom")

ax.plot(curve["false_alarm_rate"] * 100, curve["recall"] * 100,
        color=BLUE, lw=2, marker="o", ms=5, zorder=3,
        markeredgecolor="white", markeredgewidth=1,
        label="XGBoost model, threshold varied")

ax.scatter(deployed["false_alarm_rate"] * 100, deployed["recall"] * 100,
           s=110, color=BLUE, edgecolor="white", linewidth=2, zorder=4)
ax.annotate(
    f"Deployed threshold (0.136)\n{deployed['recall']:.0%} caught, "
    f"{deployed['drive_precision']:.0%} of alerts real",
    (deployed["false_alarm_rate"] * 100, deployed["recall"] * 100),
    xytext=(0.62, 34), textcoords="data", fontsize=8.5, color=TEXT,
    arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.8),
)

for row, marker, label, offset in [
    (rule30, "D", "Rule: core counter changed in 30 days", (2.9, 88)),
    (rule7, "s", "Rule: core counter changed in 7 days", (0.38, 88)),
]:
    ax.scatter(row["false_alarm_rate"] * 100, row["recall"] * 100,
               s=70, marker=marker, color=ORANGE, edgecolor="white",
               linewidth=1.5, zorder=4, label=label)
    ax.annotate(
        f"{row['recall']:.0%} caught, {row['drive_precision']:.0%} of alerts real",
        (row["false_alarm_rate"] * 100, row["recall"] * 100),
        xytext=offset, textcoords="data", fontsize=8.5, color=TEXT,
        arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.8),
    )

for t, dx, dy in [(0.9, 1.15, -4.5), (0.01, 1.12, -4.5), (0.001, 0.8, -6)]:
    p = curve[curve["threshold"] == t].iloc[0]
    ax.text(p["false_alarm_rate"] * 100 * dx, p["recall"] * 100 + dy,
            f"t = {t:g}", fontsize=8, color=TEXT_2)

ax.set_xscale("log")
ax.set_xlim(0.02, 15)
ax.set_ylim(0, 100)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.set_xlabel("Healthy drives flagged per month (false-alarm rate, log scale)",
              color=TEXT)
ax.set_ylabel("Failing drives caught (recall)", color=TEXT)
ax.grid(True, which="major", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
for side in ["left", "bottom"]:
    ax.spines[side].set_color("#bfbfbf")
ax.tick_params(colors=TEXT_2)

ax.set_title(
    "Recall vs false alarms for 30-day failure warnings",
    loc="left", fontsize=12, fontweight="bold", color=TEXT, pad=22,
)
ax.text(0, 1.015,
        f"Pooled out-of-time months Sep-Nov 2025, {n_fail} failing "
        "drive-months, ST12000NM0008",
        transform=ax.transAxes, fontsize=9, color=TEXT_2)

legend = ax.legend(loc="lower right", frameon=False, fontsize=8.5)

fig.tight_layout()
out = FIGURE_DIR / "recall_tradeoff_30d.png"
fig.savefig(out, facecolor="white")
print("Saved", out)
