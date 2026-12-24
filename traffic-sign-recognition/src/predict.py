"""Classify a photo of a sign:  python -m src.predict path/to/sign.jpg"""
import sys
from functools import lru_cache

from PIL import Image, ImageOps

from src.classes import CLASS_NAMES
from src.data import prepare_image
from src.download import ROOT
from src.model import load_model, predict_proba


@lru_cache(maxsize=1)
def get_model():
    path = ROOT / "models" / "signnet.pt"
    if not path.exists():
        raise FileNotFoundError("No trained model found. Run: python -m src.train")
    return load_model(path)


def predict(img, top=3):
    x = prepare_image(ImageOps.exif_transpose(img))[None]
    p = predict_proba(get_model(), x)[0]
    return [{"class_id": int(i), "sign": CLASS_NAMES[i], "probability": round(float(p[i]), 4)}
            for i in p.argsort()[::-1][:top]]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with Image.open(sys.argv[1]) as image:
        for row in predict(image):
            print(f"{row['probability']:.1%}  {row['sign']}")
