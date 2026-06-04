"""Generate minimal cleaned data for CI when the Kaggle dataset is unavailable."""

import os

import numpy as np
import pandas as pd

OUTPUT_PATH = "data/cleaned_data.csv"
TARGET_COLUMN = "Credit_Score"

FEATURES = [
    "Age",
    "Annual_Income",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
    "Num_of_Delayed_Payment",
    "Credit_History_Age",
    "Monthly_Balance",
    "Num_Credit_Card",
    "Interest_Rate",
    "Delay_from_due_date",
]

PROFILE_TEMPLATES = {
    "Good": {
        "Age": 40,
        "Annual_Income": 150000,
        "Outstanding_Debt": 2000,
        "Credit_Utilization_Ratio": 12,
        "Num_of_Delayed_Payment": 0,
        "Credit_History_Age": 12,
        "Monthly_Balance": 18000,
        "Num_Credit_Card": 3,
        "Interest_Rate": 8,
        "Delay_from_due_date": 0,
    },
    "Standard": {
        "Age": 35,
        "Annual_Income": 65000,
        "Outstanding_Debt": 25000,
        "Credit_Utilization_Ratio": 45,
        "Num_of_Delayed_Payment": 3,
        "Credit_History_Age": 6,
        "Monthly_Balance": 9000,
        "Num_Credit_Card": 4,
        "Interest_Rate": 16,
        "Delay_from_due_date": 5,
    },
    "Poor": {
        "Age": 24,
        "Annual_Income": 18000,
        "Outstanding_Debt": 85000,
        "Credit_Utilization_Ratio": 92,
        "Num_of_Delayed_Payment": 14,
        "Credit_History_Age": 1.5,
        "Monthly_Balance": 600,
        "Num_Credit_Card": 7,
        "Interest_Rate": 34,
        "Delay_from_due_date": 28,
    },
}


def _build_rows(samples_per_class: int = 40) -> list[dict[str, float | int | str]]:
    """Create synthetic rows with clear separation between score bands."""
    rng = np.random.default_rng(42)
    rows: list[dict[str, float | int | str]] = []

    for label, template in PROFILE_TEMPLATES.items():
        for _ in range(samples_per_class):
            row = {feature: template[feature] for feature in FEATURES}
            for feature in FEATURES:
                value = row[feature]
                if isinstance(value, int):
                    row[feature] = int(max(0, value + rng.integers(-2, 3)))
                else:
                    row[feature] = float(max(0.0, value + rng.normal(0, 0.05 * max(value, 1))))
            row[TARGET_COLUMN] = label
            rows.append(row)

    return rows


def main() -> None:
    """Write a small cleaned dataset suitable for CI model training."""
    os.makedirs("data", exist_ok=True)
    rows = _build_rows()
    pd.DataFrame(rows).to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(rows)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
