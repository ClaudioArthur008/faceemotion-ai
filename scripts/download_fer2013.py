"""Download FER2013 from KaggleHub into the local, git-ignored data folder."""

from pathlib import Path
import shutil
import tempfile

import kagglehub


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATASET_DIR = RAW_DATA_DIR / "fer2013"
DATASET_HANDLE = "msambare/fer2013"


def main() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATASET_DIR.exists():
        raise FileExistsError(
            f"{DATASET_DIR} already exists. Move or remove it before downloading again."
        )

    downloaded_path = Path(kagglehub.dataset_download(DATASET_HANDLE))
    print(f"KaggleHub cache: {downloaded_path}")

    # Stage the copy first so an interrupted copy does not leave a partial dataset.
    with tempfile.TemporaryDirectory(prefix="fer2013-", dir=RAW_DATA_DIR) as temp_dir:
        staged_dataset = Path(temp_dir) / "fer2013"
        shutil.copytree(downloaded_path, staged_dataset)
        staged_dataset.rename(DATASET_DIR)

    print(f"FER2013 ready at: {DATASET_DIR}")


if __name__ == "__main__":
    main()
