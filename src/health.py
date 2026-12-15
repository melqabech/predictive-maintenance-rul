"""Indicateur de santé (HI) et règle de dégradation de référence.

HI : fusion linéaire des capteurs normalisés, apprise pour valoir 1 en début de vie (30 premiers cycles)
et 0 en fin de vie (30 derniers cycles), puis lissée. La RUL « règle de dégradation » extrapole la tendance
récente du HI jusqu'au seuil de défaillance observé sur les moteurs d'entraînement.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


class HealthIndicator:
    def __init__(self, sensors, edge=30, alpha=0.1):
        self.sensors, self.edge, self.alpha = sensors, edge, alpha

    def fit(self, df):
        life = df.groupby("unit").cycle.transform("max")
        healthy = df.cycle <= self.edge
        failing = df.rul < self.edge
        m = healthy | failing
        self.lr = LinearRegression().fit(df.loc[m, self.sensors], healthy[m].astype(float))
        hi = self.transform(df)
        self.fail_level = float(hi[df.rul == 0].mean())
        self.fail_sd = float(hi[df.rul == 0].std())
        return self

    def transform(self, df):
        raw = pd.Series(self.lr.predict(df[self.sensors]), index=df.index)
        return raw.groupby(df["unit"]).transform(lambda x: x.ewm(alpha=self.alpha).mean())

    def rul_rule(self, df, window=40, cap=125):
        """Extrapolation linéaire de la tendance du HI (moindres carrés sur les `window` derniers cycles)."""
        hi = self.transform(df)
        out = np.full(len(df), float(cap))
        for u, idx in df.groupby("unit").groups.items():
            h = hi.loc[idx].values
            c = df.loc[idx, "cycle"].values
            for j in range(len(idx)):
                lo = max(0, j - window + 1)
                if j - lo < 5:
                    continue
                slope, icpt = np.polyfit(c[lo:j + 1], h[lo:j + 1], 1)
                if slope < -1e-5:
                    out[df.index.get_indexer([idx[j]])[0]] = np.clip((self.fail_level - (icpt + slope * c[j])) / slope, 0, cap)
        return out


def monotonicity(hi_by_unit):
    """Monotonie moyenne (Coble & Hines) : |#(Δ>0) − #(Δ<0)| / (n − 1)."""
    vals = []
    for h in hi_by_unit:
        d = np.diff(h)
        if len(d):
            vals.append(abs((d > 0).sum() - (d < 0).sum()) / len(d))
    return float(np.mean(vals))
