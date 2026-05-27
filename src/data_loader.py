import os
import kagglehub
import pandas as pd


def fetch_sentinel_data():
    # 1. Define a local data directory path relative to this script
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local_data_dir = os.path.join(base_dir, "data")
    local_csv_path = os.path.join(local_data_dir, "UNSW_NB15_training-set.csv")

    # 2. Check if the file already exists locally in the project directory
    if os.path.exists(local_csv_path):
        print(f"Loading data from local project directory: {local_csv_path}")
        df = pd.read_csv(local_csv_path)
        print(f"Success! Loaded {len(df)} rows locally.")
        return df

    # 3. If not found locally, download it via KaggleHub
    print("Local file not found. Fetching from KaggleHub...")
    path = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")
    files = os.listdir(path)
    train_file = next((f for f in files if "training" in f.lower() and f.endswith(".csv")), None)

    if not train_file:
        raise FileNotFoundError(f"Could not find CSV. Files present: {files}")

    full_path = os.path.join(path, train_file)
    df = pd.read_csv(full_path)

    # 4. Save a copy into your local project directory for future use
    os.makedirs(local_data_dir, exist_ok=True)
    df.to_csv(local_csv_path, index=False)
    print(f"Saved a local copy to: {local_csv_path}")

    return df


if __name__ == "__main__":
    data = fetch_sentinel_data()