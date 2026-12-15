
import csv
import requests
from pathlib import Path

API_URL = "http://127.0.0.1:8000/api/v1/component2/twin/sync"

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CSV_PATH = (
    PROJECT_ROOT
    / "02_component_2_digital_twin"
    / "results"
    / "digital_twin_state_v5.csv"
)

SERIAL_NUMBER = "Z305DVS5"

SMART_COLUMNS = [
    "smart_1_normalized",
    "smart_5_normalized",
    "smart_187_normalized",
    "smart_197_normalized",
    "smart_198_normalized",
]


def main():
    observations = []

    with CSV_PATH.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["serial_number"] != SERIAL_NUMBER:
                continue

            if int(float(row["failure"] or 0)) != 0:
                continue

            if not row["smart_1_normalized"] or not row["smart_187_normalized"]:
                continue

            observation = {"date": row["date"]}

            for column in SMART_COLUMNS:
                value = row[column].strip()
                observation[column] = float(value) if value else None

            observations.append(observation)

    observations.sort(key=lambda item: item["date"])

    if len(observations) != 85:
        raise RuntimeError(
            f"Expected 85 observations, found {len(observations)}"
        )

    print(f"Drive: {SERIAL_NUMBER}")
    print(f"Observations: {len(observations)}")
    print(f"First date: {observations[0]['date']}")
    print(f"Last date: {observations[-1]['date']}")
    print("\nStarting chronological degradation replay...\n")

    for index, observation in enumerate(observations, start=1):
        payload = {
            "serial_number": SERIAL_NUMBER,
            "observation": observation,
        }

        response = requests.post(API_URL, json=payload, timeout=60)

        if response.status_code != 200:
            print(f"FAILED on observation {index}")
            print("Status:", response.status_code)
            print("Response:", response.text)
            return

        result = response.json()
        sync = result.get("sync", {})
        state = result.get("state", result)

        print(
            f"{index:02d}/85 | {observation['date']} | "
            f"accepted={sync.get('accepted')} | "
            f"duplicate={sync.get('duplicate')} | "
            f"state={state.get('adaptive_state_name')} | "
            f"RUL={state.get('predicted_rul_days')}"
        )

    print("\nDegradation replay completed.")
    print("Recorded failure date: 2023-03-27")


if __name__ == "__main__":
    main()
