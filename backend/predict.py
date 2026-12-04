"""Score a draft with the trained model.

  python -m backend.predict "Why most X posts flop?" --media
"""
import argparse, json, os
import numpy as np
from . import platform_config as cfg
from .features import extract, FEATURE_NAMES
from .model import load

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "model.json")
_cache = {}


def get_model():
    if "m" not in _cache:
        _cache["m"] = load(MODEL_PATH)[0]
    return _cache["m"]


def predict(text, media=False, link=False):
    f = extract(text, media, link)
    rate = float(np.expm1(get_model().predict(f)[0]))
    return {"platform": cfg.NAME, "estimated_weighted_engagement_per_1k_" + cfg.UNIT.replace(" ", "_"): round(max(rate, 0.0), 2),
            "features": dict(zip(FEATURE_NAMES, [round(x, 3) for x in f])),
            "note": "Trained on simulated data. A rough ranking aid, not a prediction of real reach."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--media", action="store_true")
    ap.add_argument("--link", action="store_true")
    a = ap.parse_args()
    print(json.dumps(predict(a.text, a.media, a.link), indent=2))


if __name__ == "__main__":
    main()
