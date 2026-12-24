"""These run without the dataset, using a drawn image."""
from io import BytesIO

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.main import app
from src.classes import CLASS_NAMES
from src.data import prepare_image, track_split
from src.model import SignNet, augment, load_model, save_model, to_tensor

client = TestClient(app)


def test_there_are_43_class_names():
    assert len(set(CLASS_NAMES)) == 43


def test_network_output_shape():
    x = to_tensor(np.random.randint(0, 255, (4, 32, 32, 3), dtype=np.uint8))
    assert SignNet(width=8)(x).shape == (4, 43)
    assert augment(x).shape == x.shape


def test_blank_image_does_not_give_nan():
    assert torch.isfinite(to_tensor(np.zeros((1, 32, 32, 3), dtype=np.uint8))).all()


def test_prepare_image_accepts_transparent_and_grey_images():
    for mode in ("RGBA", "L", "P"):
        assert prepare_image(Image.new(mode, (50, 80))).shape == (32, 32, 3)


def test_tracks_are_never_split():
    y = np.repeat(np.arange(4), 300)
    groups = np.repeat(np.arange(40), 30)
    tr, va = track_split(y, groups)
    assert not set(groups[tr]) & set(groups[va])
    assert len(tr) + len(va) == len(y)


def test_save_and_load_give_the_same_output(tmp_path):
    model = SignNet(width=8).eval()
    save_model(model, tmp_path / "m.pt")
    x = torch.randn(2, 3, 32, 32)
    assert torch.allclose(model(x), load_model(tmp_path / "m.pt")(x))


def test_api():
    img = Image.new("RGB", (64, 64), (90, 120, 90))
    ImageDraw.Draw(img).regular_polygon((32, 32, 26), 8, fill=(190, 20, 30))
    buf = BytesIO()
    img.save(buf, "PNG")
    r = client.post("/predict", files={"file": ("sign.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 3
    assert client.post("/predict", files={"file": ("a.txt", b"not an image", "text/plain")}).status_code == 400
