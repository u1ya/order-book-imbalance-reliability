"""Reconstruct saved predictions from coefficients; verify source and split provenance."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pilot import admissible_indices, features, load_pair, targets, temper

manifest = json.loads((ROOT / "reports/manifest.json").read_text(encoding="utf-8"))
cfg = manifest["config"]
bounds = cfg["start"] + (cfg["end"] - cfg["start"]) * np.array(cfg["split_fractions"])
for entry in manifest["files"]:
    assert hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
assert hashlib.sha256((ROOT / "config.json").read_bytes()).hexdigest() == manifest["config_sha256"]
assert hashlib.sha256((ROOT / "docs/PROTOCOL.md").read_bytes()).hexdigest() == manifest["protocol_sha256"]
fit_source = ROOT / manifest.get("code_at_fit_path", "src/pilot.py")
assert hashlib.sha256(fit_source.read_bytes()).hexdigest() == manifest["code_sha256"]
for ticker in cfg["tickers"]:
    message = next((ROOT / "data/raw" / ticker).glob("*message*.csv"))
    msg, book, valid, _, _ = load_pair(message, cfg["levels"])
    f, mid2 = features(book)
    train = admissible_indices(msg.time, valid, bounds[0], bounds[1], cfg["lookback"], max(cfg["horizons"]))
    test = admissible_indices(msg.time, valid, bounds[-2], bounds[-1], cfg["lookback"], max(cfg["horizons"]))
    for horizon in cfg["horizons"]:
        saved = pd.read_csv(ROOT / f"reports/predictions_{ticker}_h{horizon}.csv.gz")
        assert np.array_equal(saved.i, test)
        assert np.array_equal(saved.y, targets(mid2, test, horizon))
        for model in manifest["models"]:
            if model["ticker"] != ticker or model["horizon"] != horizon:
                continue
            columns = model["columns"]
            assert np.allclose(f.iloc[train][columns].mean(), model["scaler_mean"])
            assert np.allclose(f.iloc[train][columns].std(ddof=0), model["scaler_scale"])
            x = (f.iloc[test][columns].to_numpy() - model["scaler_mean"]) / model["scaler_scale"]
            p = softmax(x @ np.array(model["coefficients"]).T + model["intercepts"], axis=1)
            stored = saved[[f"{model['model']}_p{k}" for k in range(3)]].to_numpy()
            assert np.allclose(p, stored, atol=1e-12)
            if model["model"] == "lr_full":
                calibrated = saved[[f"lr_full_calibrated_p{k}" for k in range(3)]].to_numpy()
                assert np.allclose(temper(p, model["temperature"]), calibrated, atol=1e-12)
    print(ticker, "source hashes, raw indices, targets, train-only scalers and all saved model probabilities verified")
