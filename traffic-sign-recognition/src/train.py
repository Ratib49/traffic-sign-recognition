"""Full pipeline: EDA figures, tuned baseline, tuned CNN, test-set evaluation.

Run from the project folder:  python -m src.train
"""
import json
import time

import matplotlib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import plots
from src.classes import CLASS_NAMES, SPEED_LIMITS, STOP
from src.data import ROOT, SEED, load_arrays, load_index, track_split
from src.model import CNNClassifier, predict_proba, save_model, train_model

REPORTS = ROOT / "reports"
EPOCHS = 12


def grey_pixels(X):
    """Greyscale pixels, each image scaled to mean 0 / std 1, flattened."""
    g = (X @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).reshape(len(X), -1)
    return (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-3)


def baseline_search(cv):
    pipe = Pipeline([
        ("grey", FunctionTransformer(grey_pixels)),
        ("pca", PCA(random_state=SEED, svd_solver="randomized")),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=500)),
    ])
    grid = {"pca__n_components": [60, 120, 200], "model__C": [0.001, 0.01, 0.1, 1]}
    return GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1, refit=False)


def cnn_search(cv):
    space = {
        "width": [16, 24, 32],
        "dropout": [0.2, 0.4, 0.5],
        "lr": [1e-3, 3e-3, 6e-3],
        "weight_decay": [1e-4, 1e-2],
    }
    # PyTorch already uses every core, so the search itself runs one fit at a time.
    return RandomizedSearchCV(CNNClassifier(epochs=6, batch_size=64), space, n_iter=8, scoring="f1_macro",
                              cv=cv, random_state=SEED, n_jobs=1, refit=False, verbose=2)


def scores(y, pred):
    speed = np.isin(y, SPEED_LIMITS)
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "speed_limit_accuracy": accuracy_score(y[speed], pred[speed]),
        "stop_recall": recall_score(y == STOP, pred == STOP),
        "stop_precision": precision_score(y == STOP, pred == STOP),
        "errors": int((y != pred).sum()),
    }


def search_table(search):
    r = search.cv_results_
    order = np.argsort(r["rank_test_score"])
    return [{**{k: v for k, v in r["params"][i].items()}, "cv_macro_f1": float(r["mean_test_score"][i]),
             "std": float(r["std_test_score"][i])} for i in order]


def main():
    matplotlib.use("Agg")
    start = time.time()
    a = load_arrays()
    X, y, groups = a["X_train"], a["y_train"], a["groups"]
    plots.class_counts(y)
    plots.sample_grid(X, y)
    plots.size_and_brightness(load_index()[0], X)

    tr, va = track_split(y, groups)
    print(f"train {len(tr):,}  validation {len(va):,}  test {len(a['y_test']):,}")

    # Tuning uses every 5th image. Frames of one track are almost the same photo,
    # so this keeps every sign while making the search five times faster.
    sub = tr[::5]
    cv = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(X[sub], y[sub], groups[sub]))

    print("\nTuning the baseline")
    base = baseline_search(cv).fit(X[sub], y[sub])
    print("  best:", base.best_params_, f"CV macro F1 {base.best_score_:.3f}")
    baseline = base.estimator.set_params(**base.best_params_).fit(X[tr], y[tr])

    print("\nTuning the CNN")
    cnn = cnn_search(cv).fit(X[sub], y[sub])
    print("  best:", cnn.best_params_, f"CV macro F1 {cnn.best_score_:.3f}")

    print("\nTraining the final CNN")
    model, history = train_model(X[tr], y[tr], X[va], y[va], epochs=EPOCHS, verbose=True, **cnn.best_params_)
    (ROOT / "models").mkdir(exist_ok=True)
    save_model(model, ROOT / "models" / "signnet.pt")

    # The test set is used once, here.
    base_pred = baseline.predict(a["X_test"])
    proba = predict_proba(model, a["X_test"])
    pred = proba.argmax(1)
    result = {
        "n_train": len(tr), "n_validation": len(va), "n_test": len(pred),
        "validation": {"baseline": scores(y[va], baseline.predict(X[va])),
                       "cnn": scores(y[va], predict_proba(model, X[va]).argmax(1))},
        "test": {"baseline": scores(a["y_test"], base_pred), "cnn": scores(a["y_test"], pred)},
        "baseline_search": search_table(base), "cnn_search": search_table(cnn),
        "history": history, "cnn_parameters": sum(p.numel() for p in model.parameters()),
        "minutes": round((time.time() - start) / 60, 1),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(result, indent=2))
    (REPORTS / "classification_report.txt").write_text(
        classification_report(a["y_test"], pred, target_names=CLASS_NAMES, digits=3))
    np.savez_compressed(REPORTS / "test_predictions.npz", baseline=base_pred, cnn=pred)

    plots.training_curve(history)
    plots.confusion(a["y_test"], pred)
    plots.f1_by_class(a["y_test"], base_pred, pred)
    plots.worst_mistakes(a["X_test"], a["y_test"], proba)
    for name in ("baseline", "cnn"):
        print(name, {k: round(v, 4) for k, v in result["test"][name].items()})


if __name__ == "__main__":
    main()
