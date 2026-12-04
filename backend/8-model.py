"""A small neural network written in plain numpy (no ML framework).

Architecture: inputs -> Dense(16, tanh) -> Dense(8, tanh) -> Dense(1). Trained with Adam on MSE.
Also includes a ridge-regression baseline so you can see whether the network adds anything.
"""
import json
import numpy as np


class MLP:
    def __init__(self, n_in, hidden=(16, 8), seed=0):
        rng = np.random.default_rng(seed)
        sizes = [n_in, *hidden, 1]
        self.W = [rng.normal(0, np.sqrt(1.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.mu = np.zeros(n_in)
        self.sd = np.ones(n_in)
        self.y_mu = 0.0
        self.y_sd = 1.0

    def _forward(self, X):
        acts = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            acts.append(z if i == len(self.W) - 1 else np.tanh(z))
        return acts

    def fit(self, X, y, epochs=150, lr=0.003, batch=64, l2=1e-3, seed=0, val=None):
        rng = np.random.default_rng(seed)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        self.y_mu, self.y_sd = float(y.mean()), float(y.std() + 1e-8)
        Xn, yn = (X - self.mu) / self.sd, ((y - self.y_mu) / self.y_sd)[:, None]
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        history = []
        best = (float('inf'), None)
        for ep in range(epochs):
            idx = rng.permutation(len(Xn))
            for s in range(0, len(idx), batch):
                j = idx[s:s + batch]
                acts = self._forward(Xn[j])
                d = 2 * (acts[-1] - yn[j]) / len(j)
                gW, gb = [], []
                for i in reversed(range(len(self.W))):
                    gW.insert(0, acts[i].T @ d + l2 * self.W[i])
                    gb.insert(0, d.sum(0))
                    if i > 0:
                        d = (d @ self.W[i].T) * (1 - acts[i] ** 2)
                grads = gW + gb
                t += 1
                for k, (p, g) in enumerate(zip(params, grads)):
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g * g
                    p -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
            if val is not None:
                vm = float(np.mean((self.predict(val[0]) - val[1]) ** 2))
                if vm < best[0]:
                    best = (vm, ([w.copy() for w in self.W], [b.copy() for b in self.b]))
            if ep % 25 == 0 or ep == epochs - 1:
                rec = {"epoch": ep, "train_mse": float(np.mean((self.predict(X) - y) ** 2))}
                if val is not None:
                    rec["val_mse"] = float(np.mean((self.predict(val[0]) - val[1]) ** 2))
                history.append(rec)
        if best[1] is not None:  # early stopping: keep the weights with the lowest validation error
            self.W, self.b = best[1]
        return history

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        out = self._forward((X - self.mu) / self.sd)[-1][:, 0]
        return out * self.y_sd + self.y_mu

    def to_dict(self):
        return {"W": [w.tolist() for w in self.W], "b": [b.tolist() for b in self.b],
                "mu": self.mu.tolist(), "sd": self.sd.tolist(), "y_mu": self.y_mu, "y_sd": self.y_sd}

    @classmethod
    def from_dict(cls, d):
        o = cls(len(d["mu"]))
        o.W = [np.array(w) for w in d["W"]]
        o.b = [np.array(b) for b in d["b"]]
        o.mu, o.sd = np.array(d["mu"]), np.array(d["sd"])
        o.y_mu, o.y_sd = d["y_mu"], d["y_sd"]
        return o


class Ridge:
    """Linear baseline."""
    def fit(self, X, y, alpha=1.0):
        A = np.c_[X, np.ones(len(X))]
        self.w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ y)
        return self

    def predict(self, X):
        X = np.atleast_2d(X)
        return np.c_[X, np.ones(len(X))] @ self.w


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def save(model, path, meta=None):
    with open(path, "w") as f:
        json.dump({"model": model.to_dict(), "meta": meta or {}}, f)


def load(path):
    with open(path) as f:
        d = json.load(f)
    return MLP.from_dict(d["model"]), d.get("meta", {})
