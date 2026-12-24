"""Read GTSRB, resize to 32x32 and split it without leaking tracks."""
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from src.download import DATA, ROOT

SIZE = 32
SEED = 42
CACHE = ROOT / "data" / "gtsrb_32.npz"


def prepare_image(img):
    """The one preprocessing step shared by training, testing and the web app."""
    return np.array(img.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)


def load_index():
    """One row per image: path, original size, class, and (training only) track."""
    train = []
    for csv in sorted((DATA / "train" / "Images").glob("*/GT-*.csv")):
        d = pd.read_csv(csv, sep=";")
        d["path"] = [str(csv.parent / f) for f in d["Filename"]]
        # File names look like 00012_00029.ppm: photo 29 of physical sign 12.
        d["track"] = d["ClassId"].astype(str) + "_" + d["Filename"].str.split("_").str[0]
        train.append(d)
    if not train:
        raise FileNotFoundError("GTSRB not found. Run: python -m src.download")
    train = pd.concat(train, ignore_index=True)
    test = pd.read_csv(DATA / "test" / "GT-final_test.csv", sep=";")
    test["path"] = [str(DATA / "test" / "Images" / f) for f in test["Filename"]]

    for name, d in (("train", train), ("test", test)):
        if d.isna().any(axis=None) or not d["ClassId"].between(0, 42).all():
            raise ValueError(f"{name} labels contain missing or invalid values")
    return train, test


def load_arrays():
    """Images as uint8 arrays. The first call takes about a minute, then it is cached."""
    if CACHE.exists():
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    train, test = load_index()

    def read(paths):
        out = np.empty((len(paths), SIZE, SIZE, 3), dtype=np.uint8)
        for i, p in enumerate(paths):
            with Image.open(p) as img:
                out[i] = prepare_image(img)
        return out

    arrays = {
        "X_train": read(train["path"]), "y_train": train["ClassId"].to_numpy(),
        "groups": pd.factorize(train["track"])[0],
        "X_test": read(test["path"]), "y_test": test["ClassId"].to_numpy(),
    }
    np.savez(CACHE, **arrays)
    return arrays


def track_split(y, groups, n_splits=5, seed=SEED):
    """Train/validation indices with every track kept on one side.

    The training set holds about 30 near-identical frames of each physical sign.
    A plain random split puts some of them in validation, and the score then
    mostly measures memory.
    """
    folds = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    return next(folds.split(np.zeros(len(y)), y, groups))
