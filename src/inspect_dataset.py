from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw")

files = list(DATA_DIR.rglob("*.csv"))

if not files:
    print("No CSV files found. Check the dataset location.")
else:
    for file in files:

        print("\n" + "=" * 60)
        print(f"DATASET: {file.name}")
        print("=" * 60)

        df = pd.read_csv(file, nrows=5)

        print("Columns:", len(df.columns))
        print("\nColumn names:")
        print(df.columns.tolist())

        print("\nData types:")
        print(df.dtypes)

        print("\nSample records:")
        print(df.head().to_string(index=False))

        print("\nFile size (MB):",
              round(file.stat().st_size / (1024**2), 2))