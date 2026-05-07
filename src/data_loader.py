import kagglehub
import pandas as pd
import os


def fetch_sentinel_data():
    # Switching to the more manageable UNSW-NB15 dataset
    print("Fetching the optimized UNSW-NB15 CSV files...")
    path = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")

    # Get list of files in the downloaded path
    files = os.listdir(path)

    # Target the training CSV specifically
    train_file = next((f for f in files if "training" in f.lower() and f.endswith(".csv")), None)

    if not train_file:
        raise FileNotFoundError(f"Could not find CSV. Files present: {files}")

    full_path = os.path.join(path, train_file)
    df = pd.read_csv(full_path)

    print(f"Success! Loaded {len(df)} rows from {train_file}")
    return df


if __name__ == "__main__":
    data = fetch_sentinel_data()
    print("\n--- Data Preview ---")
    print(data[['proto', 'service', 'state', 'label']].head())