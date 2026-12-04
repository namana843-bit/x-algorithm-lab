"""Train the model and write models/model.json plus reports/training_report.json.

  python -m backend.train                      # train on simulated data
  python -m backend.train --log my_posts.csv   # fine-tune on your own logged posts
CSV columns: text,media,link,rate   (rate = weighted engagement per 1k impressions)
"""
import argparse, csv, json, os
import numpy as np
from . import platform_config as cfg
from .features import extract, FEATURE_NAMES
from .simulate import make_dataset
from .model import MLP, Ridge, r2, save

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_log(path):
    X, y = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            X.append(extract(r["text"], r.get("media", "0") in ("1", "true", "True"), r.get("link", "0") in ("1", "true", "True")))
            y.append(np.log1p(float(r["rate"])))
    return np.array(X), np.array(y)


def train(n=4000, seed=7, epochs=150, log=None):
    X, y = make_dataset(n, seed)
    cut = int(len(X) * 0.8)
    Xtr, ytr, Xte, yte = X[:cut], y[:cut], X[cut:], y[cut:]
    net = MLP(X.shape[1], seed=seed)
    k = int(len(Xtr) * 0.9)  # last 10% of train is used for early stopping, test set stays untouched
    hist = net.fit(Xtr[:k], ytr[:k], epochs=epochs, val=(Xtr[k:], ytr[k:]), seed=seed)
    ridge = Ridge().fit(Xtr[:k], ytr[:k])
    report = {
        "platform": cfg.NAME, "data": "SIMULATED (seeded generator, see backend/simulate.py)",
        "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "features": FEATURE_NAMES,
        "test_r2_mlp": r2(yte, net.predict(Xte)),
        "test_r2_ridge_baseline": r2(yte, ridge.predict(Xte)),
        "test_r2_mean_baseline": 0.0,
        "test_mse_mlp": float(np.mean((net.predict(Xte) - yte) ** 2)),
        "history": hist,
    }
    if log:
        Xl, yl = load_log(log)
        net.fit(np.r_[Xtr, np.repeat(Xl, 5, 0)], np.r_[ytr, np.repeat(yl, 5)], epochs=60, lr=0.001, seed=seed)
        report["fine_tuned_on_log_rows"] = int(len(Xl))
    return net, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--log")
    a = ap.parse_args()
    net, rep = train(a.n, epochs=a.epochs, log=a.log)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    save(net, os.path.join(ROOT, "models", "model.json"), {"features": FEATURE_NAMES, "data": rep["data"]})
    with open(os.path.join(ROOT, "reports", "training_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps({k: rep[k] for k in ("data", "n_train", "n_test", "test_r2_mlp", "test_r2_ridge_baseline")}, indent=2))


if __name__ == "__main__":
    main()
