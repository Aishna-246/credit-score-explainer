"""Data preprocessing pipeline for the Parisrohan Credit Score Classification dataset."""

import numpy as np
import pandas as pd

INPUT_PATH = "data/raw/train.csv"
OUTPUT_PATH = "data/cleaned_data.csv"

IRRELEVANT_COLUMNS = ["ID", "Customer_ID", "SSN", "Name", "Month"]

NUMERIC_COLUMNS = [
    "Age",
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Interest_Rate",
    "Num_of_Loan",
    "Delay_from_due_date",
    "Num_of_Delayed_Payment",
    "Changed_Credit_Limit",
    "Num_Credit_Inquiries",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
    "Total_EMI_per_month",
    "Amount_invested_monthly",
    "Monthly_Balance",
]

OUTLIER_COLUMNS = ["Annual_Income", "Outstanding_Debt"]


def _strip_underscore_artifacts(value: object) -> object:
    """Remove underscore typos from a single cell value before numeric conversion."""
    if pd.isna(value):
        return np.nan
    cleaned = str(value).strip().replace("_", "")
    if cleaned == "":
        return np.nan
    return cleaned


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV and replace string 'NA' with actual NaN."""
    df = pd.read_csv(filepath)
    df = df.replace("NA", np.nan)
    return df


def drop_irrelevant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop: ID, Customer_ID, SSN, Name, Month."""
    existing_columns = [col for col in IRRELEVANT_COLUMNS if col in df.columns]
    return df.drop(columns=existing_columns)


def fix_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip underscore artifacts, convert to float."""
    cleaned_df = df.copy()
    for column in NUMERIC_COLUMNS:
        if column not in cleaned_df.columns:
            continue
        cleaned_df[column] = cleaned_df[column].apply(_strip_underscore_artifacts)
        cleaned_df[column] = pd.to_numeric(cleaned_df[column], errors="coerce")
    return cleaned_df


def fix_age(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows where age < 18 or > 100."""
    valid_age_mask = df["Age"].between(18, 100, inclusive="both")
    return df.loc[valid_age_mask].copy()


def parse_credit_history_age(df: pd.DataFrame) -> pd.DataFrame:
    """Convert '22 Years and 4 Months' to float 22.33."""
    cleaned_df = df.copy()

    def _parse_history_age(value: object) -> float:
        if pd.isna(value):
            return np.nan
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)

        text = str(value).strip()
        if "Years and" in text:
            years_part, months_part = text.split(" Years and ")
            years = float(years_part.strip())
            months = float(months_part.replace("Months", "").replace("Month", "").strip())
            return round(years + months / 12, 2)

        numeric_value = pd.to_numeric(text, errors="coerce")
        if pd.isna(numeric_value):
            return np.nan
        return float(numeric_value)

    cleaned_df["Credit_History_Age"] = cleaned_df["Credit_History_Age"].apply(
        _parse_history_age
    )
    return cleaned_df


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill numeric NaN with median, categorical with mode."""
    filled_df = df.copy()
    numeric_columns = filled_df.select_dtypes(include=[np.number]).columns

    for column in numeric_columns:
        median_value = filled_df[column].median()
        filled_df[column] = filled_df[column].fillna(median_value)

    categorical_columns = filled_df.select_dtypes(include=["object"]).columns
    for column in categorical_columns:
        mode_values = filled_df[column].mode(dropna=True)
        if mode_values.empty:
            continue
        filled_df[column] = filled_df[column].fillna(mode_values.iloc[0])

    return filled_df


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """IQR method on Annual_Income and Outstanding_Debt."""
    filtered_df = df.copy()
    keep_mask = pd.Series(True, index=filtered_df.index)

    for column in OUTLIER_COLUMNS:
        if column not in filtered_df.columns:
            continue
        q1 = filtered_df[column].quantile(0.25)
        q3 = filtered_df[column].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        keep_mask &= filtered_df[column].between(lower_bound, upper_bound)

    return filtered_df.loc[keep_mask].copy()


def save_clean_data(df: pd.DataFrame, output_path: str) -> None:
    """Save cleaned dataframe and print summary stats."""
    df.to_csv(output_path, index=False)
    print(f"\nCleaned data saved to: {output_path}")
    print(f"Final shape: {df.shape}")
    print("\nSummary statistics:")
    print(df.describe(include="all").transpose())
    print("\nMissing values per column:")
    print(df.isna().sum())


def main() -> None:
    """Run full pipeline, print progress at each step."""
    print("Starting credit score data preprocessing pipeline...\n")

    print(f"[1/8] Loading data from {INPUT_PATH}")
    df = load_data(INPUT_PATH)
    print(f"Shape after load: {df.shape}")

    print("\n[2/8] Dropping irrelevant columns")
    print(f"Shape before: {df.shape}")
    df = drop_irrelevant_columns(df)
    print(f"Shape after: {df.shape}")

    print("\n[3/8] Fixing numeric columns")
    print(f"Shape before: {df.shape}")
    df = fix_numeric_columns(df)
    print(f"Shape after: {df.shape}")

    print("\n[4/8] Parsing credit history age")
    print(f"Shape before: {df.shape}")
    df = parse_credit_history_age(df)
    print(f"Shape after: {df.shape}")

    print("\n[5/8] Filtering invalid ages")
    print(f"Shape before: {df.shape}")
    df = fix_age(df)
    print(f"Shape after: {df.shape}")

    print("\n[6/8] Filling missing values")
    print(f"Shape before: {df.shape}")
    df = fill_missing_values(df)
    print(f"Shape after: {df.shape}")

    print("\n[7/8] Removing outliers")
    print(f"Shape before: {df.shape}")
    df = remove_outliers(df)
    print(f"Shape after: {df.shape}")

    print("\n[8/8] Saving cleaned data")
    save_clean_data(df, OUTPUT_PATH)

    print("\nCredit_Score class distribution:")
    print(df["Credit_Score"].value_counts(normalize=True).mul(100).round(2))
    print(df["Credit_Score"].value_counts())


if __name__ == "__main__":
    main()
