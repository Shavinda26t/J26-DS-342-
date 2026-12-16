
import pandas as pd

path = "02_component_2_digital_twin/results/digital_twin_state_v5.csv"
df = pd.read_csv(path)

df["date"] = pd.to_datetime(df["date"])
df["failure"] = pd.to_numeric(df["failure"], errors="coerce").fillna(0)

columns = [
    "smart_1_normalized",
    "smart_187_normalized",
    "smart_5_normalized",
    "smart_197_normalized",
    "smart_198_normalized",
]

failure_dates = (
    df[df["failure"] == 1]
    .groupby("serial_number")["date"]
    .min()
)

candidates = []

for serial, group in df.groupby("serial_number"):
    if serial not in failure_dates:
        continue

    group = group[group["date"] < failure_dates[serial]]
    group = group.sort_values("date")

    if len(group) < 30:
        continue

    valid = group[columns].notna().sum()
    changes = group[columns].nunique(dropna=True)

    if (
        valid["smart_1_normalized"] >= 30
        and valid["smart_187_normalized"] >= 30
        and changes["smart_1_normalized"] > 1
        and changes["smart_187_normalized"] > 1
    ):
        candidates.append({
            "serial": serial,
            "observations": len(group),
            "smart1_valid": valid["smart_1_normalized"],
            "smart187_valid": valid["smart_187_normalized"],
            "smart1_unique": changes["smart_1_normalized"],
            "smart187_unique": changes["smart_187_normalized"],
            "failure_date": failure_dates[serial],
        })

result = pd.DataFrame(candidates)

if result.empty:
    print("No candidates found.")
else:
    print(result.sort_values(
        "observations", ascending=False
    ).head(15).to_string(index=False))

print("\nSuitable candidates:", len(result))
