"""LOBSTER sample pilot. Protocol: docs/PROTOCOL.md. No random train/test split."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = ["spread", "log_depth1", "log_depth5", "return10", "return50"]
FEATURES = {"lr_imbalance": ["imbalance1"], "lr_controls": CONTROLS,
            "lr_full": CONTROLS + ["imbalance1", "imbalance5"]}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_pair(message_path, levels):
    book_path = Path(str(message_path).replace("_message_", "_orderbook_"))
    msg = pd.read_csv(message_path, header=None)
    book = pd.read_csv(book_path, header=None)
    if msg.shape[1] != 6 or book.shape != (len(msg), 4 * levels):
        raise ValueError("Message/book shape mismatch")
    if msg.isna().any().any() or book.isna().any().any():
        raise ValueError("Missing data: do not silently impute the event axis")
    msg.columns = ["time", "type", "order_id", "size", "price", "direction"]
    if (msg.time.diff().dropna() < 0).any():
        raise ValueError("Time decreases; preserve and investigate original order")
    if not msg.type.isin(range(1, 8)).all():
        raise ValueError("Unknown event type")
    if not msg.direction.isin([-1, 1]).all():
        raise ValueError("Unknown resting-order direction")
    if not np.equal(book.to_numpy(), np.floor(book.to_numpy())).all():
        raise ValueError("Noninteger order book")
    non_time = msg.iloc[:, 1:].to_numpy()
    if not np.equal(non_time, np.floor(non_time)).all():
        raise ValueError("Noninteger message fields")
    b = book.to_numpy(dtype=np.int64)
    ap, av, bp, bv = (b[:, j::4] for j in range(4))
    dummy = ((np.abs(ap) == 9999999999) | (np.abs(bp) == 9999999999)).any(axis=1)
    invalid_price = ((ap <= 0) | (bp <= 0)).any(axis=1)
    negative_volume = ((av < 0) | (bv < 0)).any(axis=1)
    zero_volume = ((av == 0) | (bv == 0)).any(axis=1)
    bad_levels = ((np.diff(ap, axis=1) <= 0).any(axis=1) |
                  (np.diff(bp, axis=1) >= 0).any(axis=1))
    crossed = bp[:, 0] >= ap[:, 0]
    paused, state = np.zeros(len(msg), dtype=bool), False
    for i, (typ, price) in enumerate(zip(msg.type, msg.price)):
        if typ == 7:
            if price not in [-1, 0, 1]:
                raise ValueError("Unknown trading-halt state")
            state = price != 1
        paused[i] = state or typ == 7
    invalid = dummy | invalid_price | negative_volume | zero_volume | bad_levels | crossed
    invalid |= paused | msg.type.eq(6).to_numpy() | msg["size"].lt(0).to_numpy()
    # A narrow alignment check: visible execution at unchanged best, previous
    # best volume exceeds execution size, and all needed states are valid.
    checks, mismatches = 0, 0
    for side, prices, sizes in [(-1, ap, av), (1, bp, bv)]:
        ix = np.flatnonzero((msg.type.to_numpy() == 4) & (msg.direction.to_numpy() == side))
        ix = ix[ix > 0]
        good = (~invalid[ix] & ~invalid[ix - 1] &
                (msg.price.to_numpy()[ix] == prices[ix - 1, 0]) &
                (prices[ix, 0] == prices[ix - 1, 0]) &
                (sizes[ix - 1, 0] > msg["size"].to_numpy()[ix]))
        ix = ix[good]
        checks += len(ix)
        mismatches += int(np.sum(sizes[ix, 0] != sizes[ix - 1, 0] - msg["size"].to_numpy()[ix]))
    quality = {"rows": len(msg), "book_rows": len(book), "levels": levels,
               "first_second": float(msg.time.iloc[0]), "last_second": float(msg.time.iloc[-1]),
               "decreasing_times": 0, "missing_values": 0,
               "equal_adjacent_times": int(msg.time.diff().eq(0).sum()),
               "repeated_book_rows": int(book.eq(book.shift()).all(axis=1).sum()),
               "exact_pair_duplicates": int(pd.concat([msg, book], axis=1).duplicated().sum()),
               "dummy_rows": int(dummy.sum()), "invalid_price_rows": int(invalid_price.sum()),
               "negative_volume_rows": int(negative_volume.sum()),
               "zero_depth_rows": int(zero_volume.sum()), "bad_level_rows": int(bad_levels.sum()),
               "locked_or_crossed_rows": int(crossed.sum()),
               "paused_rows": int(paused.sum()), "invalid_rows": int(invalid.sum()),
               "alignment_execution_checks": checks, "alignment_mismatches": mismatches,
               **{f"event_{k}": int(msg.type.eq(k).sum()) for k in range(1, 8)}}
    if mismatches:
        raise ValueError(f"Alignment check failed: {mismatches}/{checks}; investigate")
    return msg, b, ~invalid, quality, book_path


def features(book):
    ap, av, bp, bv = (book[:, j::4] for j in range(4))
    # Preserve integer doubled mid-price for all targets.
    mid2 = ap[:, 0] + bp[:, 0]
    d1 = av[:, 0] + bv[:, 0]
    da, db = av.sum(axis=1), bv.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = pd.DataFrame({"spread": (ap[:, 0] - bp[:, 0]) / 10000,
                          "depth5": da + db,
                          "log_depth1": np.log1p(d1), "log_depth5": np.log1p(da + db),
                          "imbalance1": (bv[:, 0] - av[:, 0]) / d1,
                          "imbalance5": (db - da) / (db + da)})
    for lag in [10, 50]:
        f[f"return{lag}"] = pd.Series(mid2).diff(lag) / 20000
    return f, mid2


def admissible_indices(times, valid, start, end, lookback, max_horizon):
    """Never compress the original index before constructing features/targets."""
    t = np.asarray(times)
    ix = np.arange(lookback, len(t) - max_horizon)
    bad_prefix = np.r_[0, np.cumsum(~np.asarray(valid))]
    clean_window = bad_prefix[ix + max_horizon + 1] == bad_prefix[ix - lookback]
    return ix[(t[ix - lookback] >= start) & (t[ix + max_horizon] < end) & clean_window]


def targets(mid2, ix, horizon):
    return np.sign(mid2[ix + horizon] - mid2[ix]).astype(int) + 1


def temper(probabilities, temperature):
    return softmax(np.log(np.clip(probabilities, 1e-15, 1)) / temperature, axis=1)


def reliability(y, p, edges):
    c, ok = p.max(axis=1), (p.argmax(axis=1) == y)
    rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (c >= left) & (c < right)
        rows.append({"left": left, "right": right, "n": int(mask.sum()),
                     "confidence": float(c[mask].mean()) if mask.any() else np.nan,
                     "accuracy": float(ok[mask].mean()) if mask.any() else np.nan})
    return pd.DataFrame(rows)


def metrics(y, p=None, hard=None, edges=None):
    if len(y) == 0:
        return {"n": 0}
    pred = p.argmax(axis=1) if hard is None else hard
    recall = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    result = {"n": len(y), "accuracy": accuracy_score(y, pred),
              "macro_f1": f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0),
              **{f"recall_{k}": float(recall[k]) for k in range(3)},
              **{f"share_{k}": float(np.mean(y == k)) for k in range(3)}}
    if p is not None:
        rel = reliability(y, p, edges)
        result.update(log_loss=log_loss(y, p, labels=[0, 1, 2]),
                      brier=float(np.mean(np.sum((p - np.eye(3)[y])**2, axis=1))),
                      ece=float((rel.n * (rel.confidence - rel.accuracy).abs()).sum() / len(y)),
                      confidence=float(p.max(axis=1).mean()))
    return result


def run(root=ROOT):
    cfg_path = root / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out = root / "reports"
    out.mkdir(exist_ok=True)
    bounds = cfg["start"] + (cfg["end"] - cfg["start"]) * np.array(cfg["split_fractions"])
    manifest = {"python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "sklearn": sklearn.__version__,
                "matplotlib": matplotlib.__version__, "config": cfg,
                "config_sha256": sha256(cfg_path), "code_sha256": sha256(__file__),
                "protocol_sha256": sha256(root / "docs/PROTOCOL.md"), "files": []}
    quality_rows, all_metrics, groups, blocks, rel_rows = [], [], [], [], []
    coverage_rows, horizon_rows, split_rows, fits = [], [], [], []
    for ticker in cfg["tickers"]:
        paths = list((root / "data/raw" / ticker).glob(f"{ticker}_{cfg['date']}_*_message_{cfg['levels']}.csv"))
        if len(paths) != 1:
            raise ValueError(f"Expected one message file for {ticker}, got {paths}")
        msg, book, valid, quality, book_path = load_pair(paths[0], cfg["levels"])
        quality_rows.append({"ticker": ticker, **quality})
        for path in [paths[0], book_path]:
            manifest["files"].append({"path": str(path.relative_to(root)), "sha256": sha256(path)})
        f, mid2 = features(book)
        split = {}
        for k, name in enumerate(cfg["split_names"]):
            ix = admissible_indices(msg.time, valid, bounds[k], bounds[k+1], cfg["lookback"], max(cfg["horizons"]))
            if len(ix) < 200:
                raise ValueError(f"Too few admissible examples for {ticker}/{name}")
            split[name] = ix
            split_rows.append({"ticker": ticker, "split": name, "start": bounds[k], "end": bounds[k+1],
                               "raw_in_interval": int(((msg.time >= bounds[k]) & (msg.time < bounds[k+1])).sum()),
                               "retained": len(ix), "first_i": int(ix[0]), "last_i": int(ix[-1])})
        train, val, cal, test = (split[n] for n in cfg["split_names"])
        spread_cut = float(f.spread.iloc[train].median())
        depth_cuts = np.unique(f.depth5.iloc[train].quantile([1/3, 2/3]).to_numpy())
        test_spread = f.spread.iloc[test].to_numpy()
        test_depth = f.depth5.iloc[test].to_numpy()
        liquidity = [("spread", "at_or_below_train_median", test_spread <= spread_cut),
                     ("spread", "above_train_median", test_spread > spread_cut)]
        depth_bin = np.searchsorted(depth_cuts, test_depth, side="left")
        liquidity += [("depth5", f"group_{j+1}", depth_bin == j) for j in range(len(depth_cuts)+1)]
        for horizon in cfg["horizons"]:
            print(f"Fitting {ticker}, horizon={horizon}", flush=True)
            ys = {name: targets(mid2, ix, horizon) for name, ix in split.items()}
            if not np.array_equal(np.unique(ys["train"]), np.arange(3)):
                raise ValueError("Train must contain all three classes for this pilot")
            y = ys["test"]
            counts = np.bincount(ys["train"], minlength=3)
            probabilities = {"prior": np.tile(counts / counts.sum(), (len(test), 1))}
            hard_rule = np.sign(f.imbalance1.iloc[test].to_numpy()).astype(int) + 1
            for model_name, columns in FEATURES.items():
                candidates = []
                for c in cfg["C_grid"]:
                    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500, random_state=cfg["seed"]))
                    model.fit(f.iloc[train][columns], ys["train"])
                    loss = log_loss(ys["validation"], model.predict_proba(f.iloc[val][columns]), labels=[0, 1, 2])
                    candidates.append((loss, c, model))
                    fits.append({"ticker": ticker, "horizon": horizon, "model": model_name, "C": c, "validation_log_loss": loss})
                loss, selected_c, model = min(candidates, key=lambda x: x[0])
                probabilities[model_name] = model.predict_proba(f.iloc[test][columns])
                if model_name == "lr_full":
                    cal_p = model.predict_proba(f.iloc[cal][columns])
                    optimization = minimize_scalar(lambda t: log_loss(ys["calibration"], temper(cal_p, t), labels=[0, 1, 2]),
                                                   bounds=cfg["temperature_bounds"], method="bounded")
                    if not optimization.success:
                        raise RuntimeError("Temperature optimization failed")
                    temperature = float(optimization.x)
                    probabilities["lr_full_calibrated"] = temper(probabilities[model_name], temperature)
                manifest.setdefault("models", []).append({"ticker": ticker, "horizon": horizon, "model": model_name,
                    "selected_C": selected_c, "validation_log_loss": loss,
                    "temperature": temperature if model_name == "lr_full" else None,
                    "scaler_mean": model[0].mean_.tolist(), "scaler_scale": model[0].scale_.tolist(),
                    "coefficients": model[1].coef_.tolist(), "intercepts": model[1].intercept_.tolist(), "columns": columns})
            meta = {"ticker": ticker, "horizon": horizon}
            all_metrics.append({**meta, "model": "sign_rule", **metrics(y, hard=hard_rule)})
            prediction = pd.DataFrame({"i": test, "time": msg.time.iloc[test].to_numpy(), "y": y,
                                       "spread": test_spread, "depth5": test_depth})
            elapsed = msg.time.to_numpy()[test+horizon] - msg.time.to_numpy()[test]
            horizon_rows.append({**meta, "n": len(test), **{f"seconds_q{int(q*100)}": float(np.quantile(elapsed, q)) for q in [0.1, 0.5, 0.9]}})
            for model_name, p in probabilities.items():
                model_meta = {**meta, "model": model_name}
                all_metrics.append({**model_meta, **metrics(y, p, edges=cfg["confidence_edges"])})
                for k in range(3):
                    prediction[f"{model_name}_p{k}"] = p[:, k]
                r = reliability(y, p, cfg["confidence_edges"])
                rel_rows.extend([{**model_meta, **row} for row in r.to_dict("records")])
                for threshold in cfg["coverage_thresholds"]:
                    mask = p.max(axis=1) >= threshold
                    coverage_rows.append({**model_meta, "threshold": threshold, "coverage": float(mask.mean()),
                                          **metrics(y[mask], p[mask], edges=cfg["confidence_edges"])})
                for dimension, group, mask in liquidity:
                    groups.append({**model_meta, "dimension": dimension, "group": group,
                                   "spread_train_median": spread_cut, "depth_train_cuts": json.dumps(depth_cuts.tolist()),
                                   "small_group": bool(mask.sum() < 200), **metrics(y[mask], p[mask], edges=cfg["confidence_edges"])})
                test_bounds = np.linspace(bounds[-2], bounds[-1], cfg["test_blocks"]+1)
                for block, (a, b) in enumerate(zip(test_bounds[:-1], test_bounds[1:]), 1):
                    mask = (msg.time.iloc[test].to_numpy() >= a) & (msg.time.iloc[test].to_numpy() < b)
                    blocks.append({**model_meta, "block": block, "start": a, "end": b,
                                   **metrics(y[mask], p[mask], edges=cfg["confidence_edges"])})
                mask = test % horizon == 0
                blocks.append({**model_meta, "block": "nonoverlap_targets", "start": bounds[-2], "end": bounds[-1],
                               **metrics(y[mask], p[mask], edges=cfg["confidence_edges"])})
            prediction.to_csv(out / f"predictions_{ticker}_h{horizon}.csv.gz", index=False, compression="gzip")
    tables = {"quality": quality_rows, "metrics": all_metrics, "liquidity": groups, "blocks": blocks,
              "reliability": rel_rows, "coverage": coverage_rows, "event_horizon_seconds": horizon_rows,
              "splits": split_rows, "validation": fits}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_reports(out, cfg)
    print("Saved reports and figures", flush=True)


def plot_reports(out, cfg):
    rel, liq, block = (pd.read_csv(out / f"{name}.csv") for name in ["reliability", "liquidity", "blocks"])
    horizon = cfg["primary_horizon"]
    fig, axes = plt.subplots(1, len(cfg["tickers"]), figsize=(11, 6), squeeze=False)
    for ax, ticker in zip(axes[0], cfg["tickers"]):
        ax.plot([1/3, 1], [1/3, 1], "--", color="gray", label="Perfect calibration")
        for model in ["lr_full", "lr_full_calibrated"]:
            s = rel[(rel.ticker == ticker) & (rel.horizon == horizon) & (rel.model == model) & (rel.n > 0)]
            ax.plot(s.confidence, s.accuracy, "o-", label=model)
        counts = rel[(rel.ticker == ticker) & (rel.horizon == horizon)].pivot(index="model", columns="left", values="n")
        count_rows = [[str(int(v)) for v in counts.loc[model]] for model in ["lr_full", "lr_full_calibrated"]]
        table = ax.table(cellText=count_rows, rowLabels=["N full", "N calibrated"],
                         colLabels=[".33-.4", ".4-.5", ".5-.6", ".6-.7", ".7-.8", ".8-.9", ".9-1"],
                         cellLoc="center", bbox=[.08, -.47, .92, .25])
        table.auto_set_font_size(False); table.set_fontsize(7)
        ax.set(title=f"{ticker}, h={horizon}", xlabel="Mean confidence", ylabel="Observed accuracy", xlim=(.3, 1), ylim=(.3, 1))
        ax.legend(fontsize=8)
    fig.subplots_adjust(left=.07, right=.98, top=.92, bottom=.34, wspace=.25)
    fig.savefig(out / "reliability.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(2, len(cfg["tickers"]), figsize=(11, 7), squeeze=False)
    for col, ticker in enumerate(cfg["tickers"]):
        for row, dimension in enumerate(["spread", "depth5"]):
            ax = axes[row, col]
            for model in ["prior", "lr_controls", "lr_full", "lr_full_calibrated"]:
                s = liq[(liq.ticker == ticker) & (liq.horizon == horizon) & (liq.model == model) & (liq.dimension == dimension)]
                ax.plot(s["group"], s.log_loss, "o-", label=model)
            ax.set(title=f"{ticker}: {dimension}", ylabel="Log loss (lower is better)")
            ax.tick_params(axis="x", labelsize=7)
            ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "liquidity.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, len(cfg["tickers"]), figsize=(11, 4), squeeze=False)
    for ax, ticker in zip(axes[0], cfg["tickers"]):
        for model in ["prior", "lr_controls", "lr_full", "lr_full_calibrated"]:
            s = block[(block.ticker == ticker) & (block.horizon == horizon) & (block.model == model) & (block.block != "nonoverlap_targets")]
            ax.plot(s.block.astype(int), s.log_loss, "o-", label=model)
        ax.set(title=ticker, xlabel="Consecutive test time block", ylabel="Log loss")
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "time_blocks.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT)
