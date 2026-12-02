"""Build ecommerce.db from the CSV files in data/. Each file becomes one table."""

import sqlite3
from pathlib import Path

import pandas as pd

DB_NAME = Path("ecommerce.db")
DATA_DIR = Path("data")


def table_name(file: Path) -> str:
    """olist_customers_dataset.csv becomes customers."""
    return file.stem.removeprefix("olist_").removesuffix("_dataset")


def init_db() -> None:
    files = sorted(DATA_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV files in {DATA_DIR}/. Run: uv run python download_data.py")

    DB_NAME.unlink(missing_ok=True)
    connection = sqlite3.connect(DB_NAME)
    for file in files:
        frame = pd.read_csv(file)
        frame.to_sql(table_name(file), connection, index=False)
        print(f"  {file.name} -> {table_name(file)} ({len(frame)} rows)")
    connection.close()
    print(f"Built {DB_NAME} with {len(files)} tables.")


if __name__ == "__main__":
    init_db()
