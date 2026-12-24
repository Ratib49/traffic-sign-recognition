"""The CNN, its training loop, and a scikit-learn wrapper so it can be tuned."""
import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F

N_CLASSES = 43


class SignNet(nn.Module):
    """Three convolution blocks (32 -> 16 -> 8 -> 4 pixels) and a small classifier."""

    def __init__(self, width=32, dropout=0.4):
        super().__init__()
        self.config = {"width": width, "dropout": dropout}

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2), nn.Dropout(dropout / 2),
            )

        self.features = nn.Sequential(block(3, width), block(width, 2 * width), block(2 * width, 4 * width))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(4 * width * 16, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(256, N_CLASSES),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def to_tensor(X):
    """uint8 HWC images -> float CHW, each image scaled to mean 0 and std 1.

    Per-image scaling is used because many GTSRB photos are very dark.
    """
    x = torch.as_tensor(np.asarray(X)).permute(0, 3, 1, 2).float() / 255
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True)
    return (x - mean) / (std + 1e-3)


def augment(x):
    """Random rotation (up to 12 degrees), zoom, shift and contrast.

    There is no flipping: "keep left" mirrored is "keep right".
    """
    n = len(x)
    angle = (torch.rand(n) * 2 - 1) * 12 * torch.pi / 180
    zoom = 0.85 + torch.rand(n) * 0.3
    shift = (torch.rand(n, 2) * 2 - 1) * 0.15
    cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    theta = torch.stack([
        torch.stack([cos, -sin, shift[:, 0]], 1), torch.stack([sin, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    return x * (0.8 + torch.rand(n, 1, 1, 1) * 0.4)


def predict_proba(model, X, batch_size=512):
    device = next(model.parameters()).device
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(X), batch_size):
            out.append(model(to_tensor(X[i:i + batch_size]).to(device)).softmax(1).cpu())
    return torch.cat(out).numpy()


def train_model(X, y, X_val=None, y_val=None, *, width=32, dropout=0.4, lr=2e-3, weight_decay=1e-4,
                epochs=12, batch_size=128, seed=42, verbose=False):
    """Train a SignNet. With validation data, the best epoch (macro F1) is kept."""
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SignNet(width, dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = int(np.ceil(len(X) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps)
    target = torch.as_tensor(np.asarray(y)).long()
    history, best_f1, best_state = [], -1.0, None

    for epoch in range(1, epochs + 1):
        model.train()
        total, order = 0.0, torch.randperm(len(X))
        for i in range(0, len(X), batch_size):
            idx = order[i:i + batch_size]
            xb = augment(to_tensor(X[idx.numpy()])).to(device)
            loss = F.cross_entropy(model(xb), target[idx].to(device), label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        row = {"epoch": epoch, "train_loss": total / len(X)}
        if X_val is not None:
            p = predict_proba(model, X_val)
            row["val_loss"] = float(-np.log(p[np.arange(len(y_val)), y_val] + 1e-9).mean())
            row["val_accuracy"] = float((p.argmax(1) == y_val).mean())
            row["val_macro_f1"] = float(f1_score(y_val, p.argmax(1), average="macro"))
            if row["val_macro_f1"] > best_f1:
                best_f1, best_state = row["val_macro_f1"], copy.deepcopy(model.state_dict())
        history.append(row)
        if verbose:
            print("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
                  flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


class CNNClassifier(ClassifierMixin, BaseEstimator):
    """Lets RandomizedSearchCV treat the network like any other estimator."""

    def __init__(self, width=32, dropout=0.4, lr=2e-3, weight_decay=1e-4, epochs=5, batch_size=128):
        self.width = width
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size

    def fit(self, X, y):
        self.classes_ = np.arange(N_CLASSES)
        self.model_, self.history_ = train_model(X, y, **self.get_params())
        return self

    def predict_proba(self, X):
        return predict_proba(self.model_, X)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def save_model(model, path):
    torch.save({"config": model.config, "state": {k: v.cpu() for k, v in model.state_dict().items()}}, path)


def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = SignNet(**saved["config"])
    model.load_state_dict(saved["state"])
    return model.eval()
