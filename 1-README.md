# X Algorithm Lab

A small static web app that explains how X's open-source ranking pipeline works, scores post drafts with a checklist, and compares your real posts by weighted engagement.

- Open `index.html` in a browser. No install, no server, no accounts.
- It never posts to X and never calls X.
- Draft score is a rule-of-thumb checklist, not X's real score. No virality guarantee.
- Signal weights are editable and illustrative; current official weights are not in the public code.
- Logged posts are saved only in your browser (localStorage).

Source reference: github.com/twitter/the-algorithm and github.com/twitter/the-algorithm-ml (published snapshot).


## Python backend and trained model (added Dec 2026)

The browser app above is the explainer. This folder now also has a real Python backend with a trained model.

```
pip install -r requirements.txt
python -m backend.train          # retrains and writes models/model.json + reports/training_report.json
python -m backend.predict "Your draft here?" --media
python -m backend.server         # local API on 127.0.0.1:8000, POST /predict
python -m pytest -q              # tests
```

- `backend/features.py`: draft text to 11 numeric features (hook length, question, media, link, length fit, hashtags, caps, call to action, line breaks).
- `backend/model.py`: a small neural network (11 inputs, 16 and 8 tanh units, 1 output) written in plain numpy, trained with Adam, plus a linear baseline.
- `backend/simulate.py`: the training data generator.
- `models/model.json`: the trained model that ships with the repo. `reports/training_report.json`: its test scores.

### Where the training data comes from (read this)

**The training data is simulated.** X does not publish per-post engagement data or its ranking weights, and this repo does not scrape X. `backend/simulate.py` generates 4,000 made-up drafts and gives each an engagement rate using rules set in `backend/platform_config.py`. Those rules are assumptions drawn from the public descriptions listed under Sources.

What that means:
- The model learns those assumptions. A good test score means it learned the simulator, **not** that it predicts real X reach.
- Use it to compare drafts against each other, not to forecast real numbers. No virality guarantee.
- To make it reflect your account, log your real posts in a CSV (`text,media,link,rate`) and run `python -m backend.train --log my_posts.csv`. With only a few dozen posts the result will still be noisy.
