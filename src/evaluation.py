import numpy as np
import pandas as pd


def nasa_score(y, yhat):
    """Score asymétrique PHM08 : une prédiction tardive (RUL surestimée) est plus pénalisée."""
    d = np.asarray(yhat) - np.asarray(y)
    return float(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1).sum())


def metrics(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = yhat - y
    return {"rmse": float(np.sqrt((e ** 2).mean())), "mae": float(np.abs(e).mean()), "nasa_score": nasa_score(y, yhat),
            "bias": float(e.mean()), "late_share": float((e > 0).mean()), "n": int(len(y))}


def by_horizon(y, yhat, bins=(0, 25, 50, 75, 100, 125, 1000)):
    d = pd.DataFrame({"y": y, "e": np.asarray(yhat) - np.asarray(y)})
    d["horizon"] = pd.cut(d.y, bins, right=False, labels=[f"[{a},{b})" if b < 1000 else f"≥{a}" for a, b in zip(bins[:-1], bins[1:])])
    return d.groupby("horizon", observed=True).agg(n=("e", "size"), mae=("e", lambda x: np.abs(x).mean()),
                                                    rmse=("e", lambda x: np.sqrt((x ** 2).mean())), bias=("e", "mean")).reset_index()
