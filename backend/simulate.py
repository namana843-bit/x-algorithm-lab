"""Generate SIMULATED training data.

There is no public per-post engagement dataset for X. So the model is trained on
posts made up by a seeded generator whose rules come from platform_config.COEF. This means
the model learns those assumptions, not X's real behaviour. To get a model that reflects
your account, retrain on your own logged posts: python -m backend.train --log my_posts.csv
"""
import random
import numpy as np
from . import platform_config as cfg
from .features import extract, FEATURE_NAMES

_WORDS = "growth data story lesson hiring launch market habit build ship learn fast simple honest result".split()
_OPENERS = ["Why", "How", "Most people", "I tried", "Nobody tells you", "Here is", "Stop", "Quick"]
_CTAS = ["Reply with yours", "Share this", "Save this", "Tag a friend", "Thoughts? ", "Agree?", "Send this to a friend"]


def random_draft(rng: random.Random) -> dict:
    n = max(3, int(rng.gauss(cfg.WORDS_CENTER, cfg.WORDS_WIDTH)))
    body = " ".join(rng.choice(_WORDS) for _ in range(n))
    first = rng.choice(_OPENERS) + " " + " ".join(rng.choice(_WORDS) for _ in range(rng.randint(1, 30)))
    if rng.random() < 0.5:
        first += "?"
    parts = [first, body]
    if rng.random() < 0.4:
        parts.append(rng.choice(_CTAS))
    if rng.random() < 0.15:
        parts[0] = parts[0].upper()
    tags = " ".join("#" + rng.choice(_WORDS) for _ in range(rng.choice([0, 0, 1, 2, 3, 6])))
    text = "\n".join(parts) + ("\n" + tags if tags else "")
    return {"text": text, "media": rng.random() < 0.5, "link": rng.random() < 0.25}


def true_rate(f: list) -> float:
    """The made-up ground truth: expected weighted engagement per 1k (before noise)."""
    d = dict(zip(FEATURE_NAMES, f))
    c = cfg.COEF
    z = (c["hook"] * d["hook_ok"] + c["question"] * d["question"] + c["media"] * d["media"]
         + c["link"] * d["link"] + c["words"] * d["words_fit"] + c["hashtags"] * d["hashtag_excess"] / 3
         + c["caps"] * d["caps_run"] + c["cta"] * d["cta"] + c["lines"] * d["lines"]
         + c["media_q"] * d["media_x_question"]
         - 0.30 * d["link"] * (1 - d["media"]) + 0.25 * d["cta"] * d["question"])
    return cfg.BASE_RATE * float(np.exp(z))


def make_dataset(n: int = 4000, seed: int = 7, noise: float = 0.35):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        d = random_draft(rng)
        f = extract(d["text"], d["media"], d["link"])
        rate = true_rate(f) * float(np.exp(nrng.normal(0, noise)))
        X.append(f)
        y.append(np.log1p(rate))
    return np.array(X, dtype=float), np.array(y, dtype=float)
