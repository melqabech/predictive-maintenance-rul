"""Télécharge les 12 fichiers C-MAPSS (miroir GitHub du jeu NASA) dans data/raw/.
Source officielle : NASA Prognostics Data Repository (Turbofan Engine Degradation Simulation)."""
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
for fd in ("FD001", "FD002", "FD003", "FD004"):
    for kind in ("train", "test", "RUL"):
        f = f"{kind}_{fd}.txt"
        if not (RAW / f).exists():
            urllib.request.urlretrieve(BASE + f, RAW / f)
            print("téléchargé", f)
