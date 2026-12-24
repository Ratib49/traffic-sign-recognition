"""Download GTSRB into data/gtsrb.  Run:  python -m src.download

The benchmark's home is https://benchmark.ini.rub.de. This script uses a GitHub
copy of the original files, fixed to one commit, because it is a single download
with the test labels included. The image counts are checked afterwards.
"""
import shutil
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "gtsrb"
COMMIT = "5e00417aaa59c478f7681216424f47a63374ad53"
URL = f"https://codeload.github.com/agonzalezhidalgo/dataset_ger/tar.gz/{COMMIT}"
EXPECTED = {"train": 39209, "test": 12630}


def count_images():
    return {part: sum(1 for _ in (DATA / part).rglob("*.ppm")) for part in EXPECTED}


def main():
    if count_images() == EXPECTED:
        print("Dataset is already there.")
        return
    DATA.parent.mkdir(exist_ok=True)
    archive = DATA.parent / "gtsrb.tar.gz"
    print("Downloading GTSRB (about 340 MB)...")
    with urllib.request.urlopen(URL) as response, open(archive, "wb") as f:
        shutil.copyfileobj(response, f)
    print("Unpacking...")
    tmp = DATA.parent / "tmp"
    with tarfile.open(archive) as tar:
        tar.extractall(tmp, filter="data")
    shutil.rmtree(DATA, ignore_errors=True)
    next(tmp.iterdir()).rename(DATA)
    tmp.rmdir()
    archive.unlink()
    found = count_images()
    if found != EXPECTED:
        raise RuntimeError(f"Expected {EXPECTED} images but found {found}. Delete data/gtsrb and try again.")
    print("Done:", found)


if __name__ == "__main__":
    main()
