from pathlib import Path
import pandas as pd

RAW_XLSX = Path("data/raw/Telco_customer_churn.xlsx")
CACHED_CSV = Path("data/raw/telco_churn.csv")


def load_dataset() -> pd.DataFrame:
    if CACHED_CSV.exists():
        return pd.read_csv(CACHED_CSV)

    if not RAW_XLSX.exists():
        raise FileNotFoundError(
            f"Missing {RAW_XLSX}. Download the dataset from Kaggle and place it in data/raw/."
        )

    df = pd.read_excel(RAW_XLSX)
    df.to_csv(CACHED_CSV, index=False)
    return df


if __name__ == "__main__":
    df = load_dataset()
    print("Rows and columns:", df.shape)
    print("Columns:", list(df.columns))