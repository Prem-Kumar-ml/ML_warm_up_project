from pathlib import Path
import pandas as pd

# Project root directory
ROOT = Path(__file__).resolve().parents[2]

# Data directory
RAW_DIR = ROOT / "data" / "raw"

# Dataset paths
RAW_XLSX = RAW_DIR / "Telco_customer_churn.xlsx"
CACHED_CSV = RAW_DIR / "telco_churn.csv"


def load_dataset() -> pd.DataFrame:

    # If cached CSV exists, load it
    if CACHED_CSV.exists():
        return pd.read_csv(CACHED_CSV)

    # Check whether original Excel file exists
    if not RAW_XLSX.exists():
        raise FileNotFoundError(
            f"Missing {RAW_XLSX}. "
            "Download the dataset and place it in data/raw/."
        )

    # Read original dataset
    df = pd.read_excel(RAW_XLSX)

    # Save CSV for future loading
    df.to_csv(CACHED_CSV, index=False)

    return df


if __name__ == "__main__":
    df = load_dataset()

    print("Succesfully Installed")