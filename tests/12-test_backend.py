import json, os, sys, threading, urllib.request
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend import features, simulate, model, train, predict, server
from backend import platform_config as cfg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_feature_vector_shape_and_empty_text():
    assert len(features.extract("hello world?", True, False)) == len(features.FEATURE_NAMES)
    assert all(v == 0 or v >= 0 for v in features.extract("", False, False))


def test_question_and_link_flags():
    f = dict(zip(features.FEATURE_NAMES, features.extract("Why does this work?", False, True)))
    assert f["question"] == 1.0 and f["link"] == 1.0 and f["media"] == 0.0


def test_dataset_is_deterministic():
    X1, y1 = simulate.make_dataset(200, seed=3)
    X2, y2 = simulate.make_dataset(200, seed=3)
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)


def test_model_save_load_roundtrip(tmp_path):
    X, y = simulate.make_dataset(300, seed=1)
    m = model.MLP(X.shape[1]); m.fit(X, y, epochs=5)
    p = tmp_path / "m.json"; model.save(m, str(p))
    m2, _ = model.load(str(p))
    assert np.allclose(m.predict(X[:10]), m2.predict(X[:10]))


def test_training_beats_mean_baseline():
    net, rep = train.train(n=1500, epochs=120)
    assert rep["test_r2_mlp"] > 0.5  # mean baseline is 0


def test_shipped_model_exists_and_scores():
    assert os.path.exists(os.path.join(ROOT, "models", "model.json"))
    good = predict.predict("Why do most posts flop? Reply with yours", media=True)
    bad = predict.predict("BUYNOWBUYNOW " + "x " * 5, media=False, link=True)
    k = [k for k in good if k.startswith("estimated")][0]
    assert good[k] > bad[k] > -1


def test_http_api():
    srv = server.HTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d/predict" % srv.server_port
    req = urllib.request.Request(url, data=json.dumps({"text": "Why?", "media": True}).encode())
    out = json.loads(urllib.request.urlopen(req).read())
    assert out["platform"] == cfg.NAME
    try:
        urllib.request.urlopen(urllib.request.Request(url, data=b"{}"))
        assert False
    except urllib.error.HTTPError as e:
        assert e.code == 400
    srv.shutdown()
