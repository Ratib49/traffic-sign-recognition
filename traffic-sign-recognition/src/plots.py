"""All figures used in the README and notebook."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score

from src.classes import CLASS_NAMES

FIG_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"
BLUE, ORANGE = "#257de0", "#f47230"

sns.set_theme(style="whitegrid", rc={
    "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e8e8e4",
    "axes.edgecolor": "#b5b5ae", "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=130)
    return fig


def class_counts(y):
    counts = np.bincount(y, minlength=43)
    order = np.argsort(counts)
    fig, ax = plt.subplots(figsize=(8, 9.5))
    ax.barh([CLASS_NAMES[i] for i in order], counts[order], color=BLUE, height=0.7)
    for k in (0, len(order) - 1):
        ax.text(counts[order[k]] + 20, k, f"{counts[order[k]]:,}", va="center", fontsize=10)
    ax.set(title="Training images per class", xlabel="images")
    ax.tick_params(axis="y", labelsize=9)
    ax.margins(y=0.01)
    ax.grid(axis="y", visible=False)
    return save(fig, "class_counts.png")


def sample_grid(X, y, seed=0):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(5, 9, figsize=(13, 8.2))
    for c, ax in enumerate(axes.flat):
        ax.axis("off")
        if c < 43:
            ax.imshow(X[rng.choice(np.flatnonzero(y == c))])
            ax.set_title(CLASS_NAMES[c].replace(" for ", "\nfor ").replace("Priority at ", "Priority at\n"),
                         fontsize=7.5, loc="center", fontweight="normal")
    return save(fig, "samples.png")


def size_and_brightness(index, X):
    side = index[["Width", "Height"]].min(axis=1).clip(upper=150)
    bright = X.reshape(len(X), -1).mean(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].hist(side, bins=np.arange(20, 155, 5), color=BLUE, edgecolor="white")
    axes[0].axvline(32, color="#444", ls="--", lw=1.2)
    axes[0].text(35, axes[0].get_ylim()[1] * 0.95, "32 px, the model's input size", fontsize=9, va="top")
    axes[0].set(title="Shorter side of the photo", xlabel="pixels (150+ grouped)", ylabel="images")
    axes[1].hist(bright, bins=40, color=BLUE, edgecolor="white")
    axes[1].set(title="Average brightness", xlabel="0 = black, 255 = white", ylabel="images")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    return save(fig, "size_and_brightness.png")


def training_curve(history):
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(h["epoch"], h["train_loss"], color=BLUE, lw=2, marker="o", ms=5)
    axes[0].set(title="Training loss", xlabel="epoch", ylim=(0, None))
    axes[1].plot(h["epoch"], h["val_macro_f1"], color=ORANGE, lw=2, marker="o", ms=5)
    axes[1].set(title="Validation macro F1 (unseen tracks)", xlabel="epoch")
    return save(fig, "training_curve.png")


def confusion(y_true, pred):
    cm = confusion_matrix(y_true, pred, labels=range(43), normalize="true")
    fig, ax = plt.subplots(figsize=(12, 10.5))
    sns.heatmap(cm, cmap="Blues", vmin=0, vmax=1, square=True, ax=ax,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar_kws={"shrink": 0.6, "label": "share of the true class"})
    ax.tick_params(labelsize=7.5)
    ax.set(title="CNN on the official test set", xlabel="predicted", ylabel="actual")
    return save(fig, "confusion_matrix.png")


def f1_by_class(y_true, base_pred, cnn_pred):
    b = f1_score(y_true, base_pred, average=None, labels=range(43))
    c = f1_score(y_true, cnn_pred, average=None, labels=range(43))
    order = np.argsort(c)
    fig, ax = plt.subplots(figsize=(8.5, 9.8))
    ax.hlines(range(43), b[order], c[order], color="#d0d0ca", lw=2, zorder=1)
    ax.scatter(b[order], range(43), color=ORANGE, marker="s", s=36, label="Logistic regression", zorder=2)
    ax.scatter(c[order], range(43), color=BLUE, s=42, label="CNN", zorder=3)
    ax.set_yticks(range(43), [CLASS_NAMES[i] for i in order], fontsize=9)
    ax.set(title="F1 score per class on the test set", xlabel="F1", xlim=(0, 1.02))
    ax.margins(y=0.01)
    ax.legend(loc="lower left", frameon=True)
    return save(fig, "f1_by_class.png")


def worst_mistakes(X, y_true, proba, n=16):
    pred = proba.argmax(1)
    wrong = np.flatnonzero(pred != y_true)
    wrong = wrong[np.argsort(-proba[wrong, pred[wrong]])][:n]
    cols = 8
    rows = max(1, int(np.ceil(len(wrong) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 2.9 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(X[i])
        ax.set_title(f"is: {CLASS_NAMES[y_true[i]]}\nsaid: {CLASS_NAMES[pred[i]]}\n({proba[i, pred[i]]:.0%} sure)",
                     fontsize=8, loc="center", fontweight="normal")
    return save(fig, "worst_mistakes.png")
