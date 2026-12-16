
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

SERIAL_NUMBER = "2051E4E09F71"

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

            # Both mandatory SMART values must be present.
            if not row["smart_1_normalized"] or not row["smart_187_normalized"]:
                continue

            observation = {"date": row["date"]}

            for column in SMART_COLUMNS:
                value = row[column].strip()
                observation[column] = float(value) if value else None

            observations.append(observation)

    observations.sort(key=lambda item: item["date"])
    observations = observations[:30]

    if len(observations) != 30:
        raise RuntimeError(
            f"Expected 30 observations, found {len(observations)}"
        )

    print(f"Prepared {len(observations)} observations for {SERIAL_NUMBER}")
    print("Starting chronological replay...")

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

        print(
            f"{index:02d}/30 | {observation['date']} | "
            f"accepted={sync.get('accepted')} | "
            f"duplicate={sync.get('duplicate')}"
        )

    print("\nReplay completed.")
    print("Check the twin state using the GET endpoint.")


if __name__ == "__main__":
    main()
