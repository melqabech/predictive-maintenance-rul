"""Lecture des fichiers C-MAPSS et construction de la cible RUL."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from . import config as C

OPS = ["op1", "op2", "op3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLS = ["unit", "cycle"] + OPS + SENSORS
SENSOR_NAMES = {"s2": "T24 (sortie LPC)", "s3": "T30 (sortie HPC)", "s4": "T50 (sortie LPT)", "s7": "P30 (HPC)",
                "s8": "Nf (vitesse fan)", "s9": "Nc (vitesse cœur)", "s11": "Ps30", "s12": "phi (débit carburant/Ps30)",
                "s13": "NRf", "s14": "NRc", "s15": "BPR (taux de dilution)", "s17": "htBleed", "s20": "W31", "s21": "W32"}


def load(fd):
    tr = pd.read_csv(C.RAW / f"train_{fd}.txt", sep=r"\s+", header=None, names=COLS)
    te = pd.read_csv(C.RAW / f"test_{fd}.txt", sep=r"\s+", header=None, names=COLS)
    rul = pd.read_csv(C.RAW / f"RUL_{fd}.txt", header=None, names=["rul_true"])
    rul["unit"] = np.arange(1, len(rul) + 1)
    tr["rul"] = tr.groupby("unit").cycle.transform("max") - tr.cycle
    # pour le test, RUL vraie à chaque cycle = RUL au dernier cycle + (dernier cycle - cycle)
    last = te.groupby("unit").cycle.transform("max")
    te = te.merge(rul, on="unit")
    te["rul"] = te.rul_true + (last - te.cycle)
    te = te.drop(columns="rul_true")
    return tr, te


def regimes(tr, te, n_regimes):
    """Régimes opérationnels identifiés par k-means sur les 3 réglages (6 régimes pour FD002/FD004)."""
    if n_regimes == 1:
        return np.zeros(len(tr), int), np.zeros(len(te), int), None
    km = KMeans(n_regimes, n_init=10, random_state=C.SEED).fit(tr[OPS])
    return km.predict(tr[OPS]), km.predict(te[OPS]), km


def informative_sensors(tr, reg):
    """Capteurs non constants une fois le régime neutralisé."""
    keep = []
    for s in SENSORS:
        within = tr.groupby(reg)[s].std().mean()
        if within > 1e-4 and tr[s].nunique() > 5:
            keep.append(s)
    return keep


def normalize_by_regime(tr, te, reg_tr, reg_te, sensors):
    """Normalisation conditionnelle : centrage-réduction par régime avec les statistiques d'entraînement."""
    tr, te = tr.copy(), te.copy()
    tr[sensors] = tr[sensors].astype(float)
    te[sensors] = te[sensors].astype(float)
    stats = {}
    for r in np.unique(reg_tr):
        m = reg_tr == r
        mu, sd = tr.loc[m, sensors].mean(), tr.loc[m, sensors].std().replace(0, 1)
        stats[r] = (mu, sd)
        tr.loc[m, sensors] = (tr.loc[m, sensors] - mu) / sd
        mt = reg_te == r
        te.loc[mt, sensors] = (te.loc[mt, sensors] - mu) / sd
    return tr, te, stats


def split_units(units, frac=C.VALID_FRAC, seed=C.SEED):
    rng = np.random.default_rng(seed)
    u = np.array(sorted(units))
    va = rng.choice(u, int(round(frac * len(u))), replace=False)
    return np.setdiff1d(u, va), np.sort(va)
