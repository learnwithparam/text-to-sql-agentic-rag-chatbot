"""Download the Olist e-commerce data from Kaggle into data/. The CSV files take about 120 MB."""

import shutil
from pathlib import Path

import kagglehub

DATASET = "olistbr/brazilian-ecommerce"
DATA_DIR = Path("data")


def download_data() -> None:
    print(f"Downloading {DATASET} from Kaggle...")
    try:
        source = Path(kagglehub.dataset_download(DATASET))
    except Exception as error:
        raise SystemExit(
            f"The download failed: {error}\n"
            "Check that this computer can reach kaggle.com. "
            "To try the agent without Kaggle, run: make sample-data"
        ) from error

    DATA_DIR.mkdir(exist_ok=True)
    for file in sorted(source.glob("*.csv")):
        shutil.copy2(file, DATA_DIR / file.name)
        print(f"  copied {file.name}")
    print(f"All files saved in {DATA_DIR}/")


if __name__ == "__main__":
    download_data()
