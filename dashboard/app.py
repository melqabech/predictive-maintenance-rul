"""Dashboard de surveillance des moteurs — streamlit run dashboard/app.py

Pour un moteur du jeu de test officiel : capteurs, indicateur de santé, RUL prédite (LightGBM) avec intervalle
80 % et recommandation de maintenance selon la politique à 3 zones.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src import data as D  # noqa: E402
from src import features as F  # noqa: E402

st.set_page_config(page_title="Maintenance prédictive — C-MAPSS", layout="wide")
R = json.loads((ROOT / "reports" / "results.json").read_text())
T = ROOT / "reports" / "tables"
st.title("Maintenance prédictive et durée de vie résiduelle (NASA C-MAPSS)")

fd = st.sidebar.selectbox("Sous-ensemble", C.SUBSETS)
pol = pd.read_csv(T / "maintenance_policies.csv")
thr = float(pol[(pol.subset == fd) & (pol.policy == "RUL prédite (point)")].threshold.iloc[0])
st.sidebar.write(f"Seuil de maintenance optimisé (hors pli) : **{thr:.0f} cycles**")
insp = st.sidebar.slider("Zone d'inspection renforcée (cycles au-dessus du seuil)", 0, 60, 30)


@st.cache_data
def load(fd):
    art = joblib.load(ROOT / "models" / f"lgbm_{fd}.joblib")
    tr_raw, te_raw = D.load(fd)
    n_reg = 6 if fd in ("FD002", "FD004") else 1
    reg_tr, reg_te, _ = D.regimes(tr_raw, te_raw, n_reg)
    tr, te, _ = D.normalize_by_regime(tr_raw, te_raw, reg_tr, reg_te, art["sensors"])
    if n_reg > 1:
        for k in range(n_reg):
            te[f"reg{k}_share"] = pd.Series(reg_te == k, index=te.index).groupby(te.unit).transform(lambda x: x.expanding().mean())
    ft = F.rolling_features(te, art["sensors"])
    for c in [c for c in te.columns if c.startswith("reg")]:
        ft[c] = te[c].values
    ft["hi"] = art["hi"].transform(te).values
    ft["rul_pred"] = np.clip(art["lgbm"].predict(ft[art["fcols"]].values), 0, None)
    return te_raw, ft, art


te_raw, ft, art = load(fd)
unit = st.sidebar.selectbox("Moteur (jeu de test)", sorted(ft.unit.unique()))
g, gr = ft[ft.unit == unit], te_raw[te_raw.unit == unit]
last = g.iloc[-1]
zone = "🔴 Maintenance à planifier" if last.rul_pred <= thr else ("🟠 Inspection renforcée" if last.rul_pred <= thr + insp else "🟢 Surveillance normale")
c = st.columns(4)
c[0].metric("Cycles observés", int(last.cycle))
c[1].metric("RUL prédite", f"{last.rul_pred:.0f} cycles")
c[2].metric("RUL vraie (fichier NASA)", f"{last.rul:.0f} cycles")
c[3].markdown(f"### {zone}")

fig = go.Figure()
fig.add_scatter(x=g.cycle, y=g.rul_pred, name="RUL prédite")
fig.add_scatter(x=g.cycle, y=np.minimum(g.rul, C.RUL_CAP), name="RUL vraie (plafonnée)", line=dict(dash="dot"))
fig.add_hrect(y0=0, y1=thr, fillcolor="red", opacity=0.08, line_width=0)
fig.add_hrect(y0=thr, y1=thr + insp, fillcolor="orange", opacity=0.08, line_width=0)
fig.update_layout(title="Trajectoire de RUL", xaxis_title="cycle", yaxis_title="cycles restants")
st.plotly_chart(fig, use_container_width=True)
c = st.columns(2)
c[0].plotly_chart(px.line(g, x="cycle", y="hi", title="Indicateur de santé (1 = neuf, niveau de défaillance ≈ %.2f)" % art["hi"].fail_level), use_container_width=True)
sens = c[1].multiselect("Capteurs bruts", art["sensors"], art["sensors"][:4])
c[1].plotly_chart(px.line(gr, x="cycle", y=sens, title="Capteurs bruts"), use_container_width=True)

st.subheader("Comparaison des modèles (test officiel)")
mc = pd.read_csv(T / "model_comparison.csv")
st.dataframe(mc[mc.subset == fd][["model", "family", "valid_rmse", "test_rmse", "test_mae", "test_nasa_score", "test_rmse_capped_truth"]].round(2), use_container_width=True)
st.subheader("Politiques de maintenance")
st.dataframe(pol[pol.subset == fd].round(4), use_container_width=True)
