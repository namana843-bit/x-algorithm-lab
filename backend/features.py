"""Turn a draft post into a numeric feature vector."""
import re
from . import platform_config as cfg

FEATURE_NAMES = ["hook_ok", "hook_len", "question", "media", "link", "words_fit",
                 "hashtag_excess", "caps_run", "cta", "lines", "media_x_question"]
_CTA = re.compile(cfg.CTA_PATTERN, re.I)
_HASH = re.compile(r"#\w+")
_CAPS = re.compile(r"[A-Z]{6,}")


def extract(text: str, media: bool = False, link: bool = False) -> list:
    """Return features for one draft. Every value is roughly in 0..2."""
    t = (text or "").strip()
    words = len(t.split())
    first = t.split("\n")[0] if t else ""
    hook_len = len(first)
    q = 1.0 if "?" in t else 0.0
    m = 1.0 if media else 0.0
    words_fit = 0.0
    if words:
        words_fit = float(pow(2.718281828, -((words - cfg.WORDS_CENTER) / cfg.WORDS_WIDTH) ** 2))
    hashtags = len(_HASH.findall(t))
    return [
        1.0 if 0 < hook_len <= cfg.HOOK_MAX else 0.0,
        min(hook_len / 200.0, 2.0),
        q,
        m,
        1.0 if link else 0.0,
        words_fit,
        float(max(0, hashtags - cfg.HASHTAG_MAX)),
        1.0 if _CAPS.search(t) else 0.0,
        1.0 if _CTA.search(t) else 0.0,
        min(t.count("\n") / 5.0, 2.0),
        q * m,
    ]
