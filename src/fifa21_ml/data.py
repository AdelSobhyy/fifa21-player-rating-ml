from __future__ import annotations

from pathlib import Path

import pandas as pd


KAGGLE_DATASET = "yagunnersya/fifa-21-messy-raw-dataset-for-cleaning-exploring"
DEFAULT_FILE_NAME = "fifa21_raw_data.csv"


def download_dataset() -> Path:
    """Download the raw FIFA 21 dataset with kagglehub and return its folder."""
    import kagglehub

    return Path(kagglehub.dataset_download(KAGGLE_DATASET))


def find_csv(dataset_dir: Path) -> Path:
    """Find the expected CSV file in a downloaded Kaggle dataset folder."""
    expected = dataset_dir / DEFAULT_FILE_NAME
    if expected.exists():
        return expected

    csv_files = sorted(dataset_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {dataset_dir}")
    return csv_files[0]


def load_raw_data(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load raw data from a local CSV or download it from Kaggle."""
    if data_path is None:
        data_path = find_csv(download_dataset())

    return pd.read_csv(Path(data_path), low_memory=False)
