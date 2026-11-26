import argparse
import csv
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np

from flow_ts.data.ett import ETT_FEATURES, prepare_ett_splits

BASE_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small"
DATASETS = ("etth1", "etth2")


def download_csv(name: str, raw_dir: Path) -> Path:
    path = raw_dir / f"{name}.csv"
    if path.exists():
        return path

    raw_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=raw_dir, suffix=".download", delete=False) as temporary:
        temporary_path = Path(temporary.name)

    try:
        filename = f"{name[:3].upper()}{name[3:]}.csv"
        url = f"{BASE_URL}/{filename}"
        with urlopen(url, timeout=60) as response, temporary_path.open("wb") as output:
            shutil.copyfileobj(response, output)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def read_csv(path: Path) -> np.ndarray:
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or any(
            feature not in reader.fieldnames for feature in ETT_FEATURES
        ):
            raise ValueError(f"{path} must contain the ETT feature columns {ETT_FEATURES}.")

        for row_number, row in enumerate(reader, start=2):
            try:
                rows.append([float(row[feature]) for feature in ETT_FEATURES])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid numeric data in {path} at row {row_number}.") from error

    values = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains non-finite feature values.")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare ETTh1/ETTh2 data.")
    parser.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    for name in datasets:
        values = read_csv(download_csv(name, args.raw_dir))
        splits = prepare_ett_splits(values)
        for split, data in splits.items():
            path = args.output_dir / f"{name}_{split}.npz"
            np.savez_compressed(
                path,
                channels=np.asarray(ETT_FEATURES),
                paths=data["paths"],
                mean=data["mean"],
                std=data["std"],
            )
            print(f"Saved {name} {split}: {data['paths'].shape} -> {path}")


if __name__ == "__main__":
    main()
