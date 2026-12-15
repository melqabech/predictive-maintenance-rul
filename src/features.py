"""Variables glissantes par moteur (aucune information future : fenêtres causales)."""
import numpy as np
import pandas as pd

from . import config as C


def _slope(x):
    n = len(x)
    if n < 2:
        return 0.0
    t = np.arange(n) - (n - 1) / 2
    return float((t * (x - x.mean())).sum() / (t ** 2).sum())


def rolling_features(df, sensors, windows=C.WINDOWS, ewm_alpha=0.3):
    out = [df[["unit", "cycle", "rul"]].copy()]
    g = df.groupby("unit")
    feats = {}
    for s in sensors:
        e = g[s].transform(lambda x: x.ewm(alpha=ewm_alpha).mean())
        feats[f"{s}_ewm"] = e
        for w in windows:
            r = g[s].rolling(w, min_periods=1)
            feats[f"{s}_mean{w}"] = r.mean().reset_index(level=0, drop=True)
            if w >= 10:
                feats[f"{s}_std{w}"] = r.std().reset_index(level=0, drop=True).fillna(0)
            if w in (10, 30):
                feats[f"{s}_slope{w}"] = g[s].rolling(w, min_periods=2).apply(_slope, raw=True).reset_index(level=0, drop=True).fillna(0)
        feats[f"{s}_min20"] = g[s].rolling(20, min_periods=1).min().reset_index(level=0, drop=True)
        feats[f"{s}_max20"] = g[s].rolling(20, min_periods=1).max().reset_index(level=0, drop=True)
        feats[f"{s}_delta"] = feats[f"{s}_mean10"] - g[s].transform(lambda x: x.shift(10).rolling(10, min_periods=1).mean()).fillna(feats[f"{s}_mean10"])
        feats[f"{s}_lag5"] = g[s].shift(5).fillna(df[s])
    out.append(pd.DataFrame(feats, index=df.index))
    out.append(pd.DataFrame({"cycle_feat": df.cycle}, index=df.index))
    return pd.concat(out, axis=1)


def last_cycle(df):
    return df.loc[df.groupby("unit").cycle.idxmax()]
