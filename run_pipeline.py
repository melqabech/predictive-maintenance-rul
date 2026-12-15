"""Pipeline Predictive Maintenance & RUL sur NASA C-MAPSS (FD001 à FD004).

Usage : python run_pipeline.py [--fast]
"""
import argparse
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import GroupKFold

from src import config as C
from src import data as D
from src import evaluation as E
from src import features as F
from src import health as H
from src import models as M
from src import policy as P

warnings.filterwarnings("ignore")
PAL = ["#2a6f97", "#e07a5f", "#3d405b", "#81b29a", "#f2cc8f", "#9c6644", "#6d597a", "#b56576", "#577590", "#43aa8b"]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 9.5, "axes.titleweight": "bold", "axes.prop_cycle": matplotlib.cycler(color=PAL)})
T0 = time.time()
R = {"subsets": {}}


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG / name, bbox_inches="tight")
    plt.close(fig)


def tab(df, name):
    df.to_csv(C.TAB / f"{name}.csv", index=False)
    return df


def eda_figures(tr_raw, tr_norm, sensors, fd, reg):
    if fd == "FD001":
        units = tr_raw.unit.unique()[:12]
        show = ["s2", "s3", "s4", "s7", "s11", "s12", "s15", "s20"]
        fig, ax = plt.subplots(2, 4, figsize=(14, 5.6))
        for a, s in zip(ax.ravel(), show):
            for u in units:
                g = tr_raw[tr_raw.unit == u]
                a.plot(-g.rul, g[s], lw=0.8, alpha=0.7)
            a.set_title(f"{s} — {D.SENSOR_NAMES.get(s, '')}", fontsize=8.5)
            a.set_xlabel("Cycles avant la panne (−RUL)")
        fig.suptitle("FD001 : trajectoires de capteurs de 12 moteurs jusqu'à la panne", fontweight="bold")
        save(fig, "01_sensor_trends_FD001.png")
        corr = tr_raw[sensors + ["rul"]].corr(method="spearman")
        tab(corr.reset_index().rename(columns={"index": "var"}), "eda_spearman_FD001")
        fig, ax = plt.subplots(figsize=(8, 6.5))
        im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
        ax.set_yticks(range(len(corr)), corr.columns)
        ax.grid(False)
        plt.colorbar(im)
        ax.set_title("FD001 : corrélations de Spearman entre capteurs et RUL")
        save(fig, "02_correlations_FD001.png")
    if fd == "FD002":
        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        ax[0].scatter(tr_raw.op1, tr_raw.op2, c=reg, s=3, cmap="tab10")
        ax[0].set(xlabel="op1 (altitude)", ylabel="op2 (Mach)", title="FD002 : 6 régimes opérationnels (k-means)")
        u = tr_raw.unit.unique()[0]
        g, gn = tr_raw[tr_raw.unit == u], tr_norm[tr_norm.unit == u]
        ax[1].plot(g.cycle, g.s11, lw=0.8)
        ax[1].set(title="s11 brut (moteur 1) : dominé par le régime", xlabel="cycle")
        ax[2].plot(gn.cycle, gn.s11, lw=0.8, color=PAL[1])
        ax[2].plot(gn.cycle, gn.s11.ewm(alpha=0.1).mean(), lw=2, color=PAL[2])
        ax[2].set(title="s11 normalisé par régime : la dégradation apparaît", xlabel="cycle")
        save(fig, "03_regime_normalisation_FD002.png")


def run_subset(fd, fast):
    log(f"===== {fd} =====")
    tr_raw, te_raw = D.load(fd)
    n_reg = 6 if fd in ("FD002", "FD004") else 1
    reg_tr, reg_te, _ = D.regimes(tr_raw, te_raw, n_reg)
    sensors = D.informative_sensors(tr_raw, reg_tr)
    tr, te, _ = D.normalize_by_regime(tr_raw, te_raw, reg_tr, reg_te, sensors)
    if n_reg > 1:  # l'historique de régimes est une information opérationnelle utile
        for k in range(n_reg):
            tr[f"reg{k}_share"] = pd.Series(reg_tr == k, index=tr.index).groupby(tr.unit).transform(lambda x: x.expanding().mean())
            te[f"reg{k}_share"] = pd.Series(reg_te == k, index=te.index).groupby(te.unit).transform(lambda x: x.expanding().mean())
    eda_figures(tr_raw, tr, sensors, fd, reg_tr)
    tr_units, va_units = D.split_units(tr.unit.unique())
    trn, val = tr[tr.unit.isin(tr_units)], tr[tr.unit.isin(va_units)]

    # ---------- Indicateur de santé ----------
    hi = H.HealthIndicator(sensors).fit(trn)
    hi_va = hi.transform(val)
    mono = H.monotonicity([hi_va[val.unit == u].values for u in va_units])

    # ---------- Variables glissantes ----------
    feats_tr = F.rolling_features(tr, sensors)
    feats_te = F.rolling_features(te, sensors)
    extra = [c for c in tr.columns if c.startswith("reg")]
    for c in extra:
        feats_tr[c], feats_te[c] = tr[c].values, te[c].values
    feats_tr["hi"], feats_te["hi"] = hi.transform(tr).values, hi.transform(te).values
    fcols = [c for c in feats_tr.columns if c not in ("unit", "cycle", "rul")]
    m_tr, m_va = feats_tr.unit.isin(tr_units).values, feats_tr.unit.isin(va_units).values
    Xtr, ytr = feats_tr.loc[m_tr, fcols].values, feats_tr.loc[m_tr, "rul"].clip(upper=C.RUL_CAP).values
    Xva, yva = feats_tr.loc[m_va, fcols].values, feats_tr.loc[m_va, "rul"].clip(upper=C.RUL_CAP).values
    last_te = F.last_cycle(feats_te)
    Xte, yte = last_te[fcols].values, last_te["rul"].values  # RUL vraie (fichier RUL_FDxxx)

    preds_va, preds_te, info = {}, {}, {}
    # Règle de dégradation (HI)
    preds_va["règle de dégradation (HI)"] = hi.rul_rule(val)
    te_last_idx = te.groupby("unit").cycle.idxmax()
    rule_te = hi.rul_rule(te)
    preds_te["règle de dégradation (HI)"] = pd.Series(rule_te, index=te.index).loc[te_last_idx].values

    for name, mdl in M.tabular_models().items():
        t = time.time()
        mdl.fit(Xtr, ytr)
        preds_va[name], preds_te[name] = np.clip(mdl.predict(Xva), 0, None), np.clip(mdl.predict(Xte), 0, None)
        info[name] = {"fit_s": round(time.time() - t, 1)}
        log(f"{fd} {name}: RMSE valid {E.metrics(yva, preds_va[name])['rmse']:.2f} test {E.metrics(np.minimum(yte, C.RUL_CAP), preds_te[name])['rmse']:.2f} (vérité plafonnée)")
    lgbm, st = M.tune_lgbm(Xtr, ytr, feats_tr.loc[m_tr, "unit"].values, n_trials=6 if fast else C.OPTUNA_TRIALS)
    lgbm.fit(Xtr, ytr)
    preds_va["lightgbm (Optuna)"], preds_te["lightgbm (Optuna)"] = np.clip(lgbm.predict(Xva), 0, None), np.clip(lgbm.predict(Xte), 0, None)
    info["lightgbm (Optuna)"] = {"best_cv_rmse": st.best_value, "params": st.best_params}
    tab(st.trials_dataframe()[["number", "value"] + [c for c in st.trials_dataframe().columns if c.startswith("params_")]], f"optuna_lgbm_{fd}")
    log(f"{fd} lightgbm: RMSE valid {E.metrics(yva, preds_va['lightgbm (Optuna)'])['rmse']:.2f} test {E.metrics(np.minimum(yte, C.RUL_CAP), preds_te['lightgbm (Optuna)'])['rmse']:.2f} (vérité plafonnée)")
    q = {}
    for a in (0.1, 0.9):
        qm = M.quantile_lgbm(st.best_params, a).fit(Xtr, ytr)
        q[a] = (np.clip(qm.predict(Xva), 0, None), np.clip(qm.predict(Xte), 0, None))
    cov_te = float(((yte.clip(max=C.RUL_CAP) >= q[0.1][1]) & (yte.clip(max=C.RUL_CAP) <= q[0.9][1])).mean())
    cov_va = float(((yva >= q[0.1][0]) & (yva <= q[0.9][0])).mean())

    # ---------- Réseaux séquentiels ----------
    L = C.SEQ_LEN[fd]
    seq_cols = sensors + extra
    Str, sytr, _, _ = M.make_sequences(tr[tr.unit.isin(tr_units)], seq_cols, L)
    Sva, syva, su_va, sc_va = M.make_sequences(tr[tr.unit.isin(va_units)], seq_cols, L)
    Ste, _, su_te, _ = M.make_sequences(te, seq_cols, L, last_only=True)
    yte_seq = te.groupby("unit").rul.min().loc[su_te].values
    # aligner les prédictions de validation séquentielles sur les lignes de `val` (premiers L-1 cycles : non prédits)
    key_va = pd.MultiIndex.from_arrays([su_va, sc_va])
    for kind in ("lstm", "gru", "tcn", "transformer"):
        t = time.time()
        net, ni = M.train_net(kind, Str, sytr, Sva, syva, L, epochs=8 if fast else C.DL_EPOCHS)
        pv = M.predict_net(net, Sva)
        ptest = M.predict_net(net, Ste)
        s = pd.Series(pv, index=key_va)
        vk = pd.MultiIndex.from_arrays([val.unit.values, val.cycle.values])
        aligned = s.reindex(vk).values
        # cycles < L : on reprend la prédiction LightGBM (le réseau n'a pas encore une fenêtre complète)
        aligned = np.where(np.isnan(aligned), preds_va["lightgbm (Optuna)"], aligned)
        preds_va[kind.upper()] = aligned
        preds_te[kind.upper()] = pd.Series(ptest, index=su_te).loc[last_te.unit.values].values
        info[kind.upper()] = {**ni, "fit_s": round(time.time() - t, 1)}
        torch_path = C.MODELS / f"{kind}_{fd}.pt"
        import torch
        torch.save(net.state_dict(), torch_path)
        log(f"{fd} {kind}: RMSE valid {E.metrics(yva, aligned)['rmse']:.2f} test {E.metrics(np.minimum(yte, C.RUL_CAP), preds_te[kind.upper()])['rmse']:.2f} ({ni['epochs']} ép., {time.time() - t:.0f}s)")
    preds_va["ensemble (LGBM + meilleur réseau)"] = None
    best_dl = min(("LSTM", "GRU", "TCN", "TRANSFORMER"), key=lambda k: E.metrics(yva, preds_va[k])["rmse"])
    preds_va["ensemble (LGBM + meilleur réseau)"] = 0.5 * (preds_va["lightgbm (Optuna)"] + preds_va[best_dl])
    preds_te["ensemble (LGBM + meilleur réseau)"] = 0.5 * (preds_te["lightgbm (Optuna)"] + preds_te[best_dl])

    rows = []
    for k in preds_va:
        mv, mt = E.metrics(yva, preds_va[k]), E.metrics(yte, preds_te[k])
        mtc = E.metrics(np.minimum(yte, C.RUL_CAP), preds_te[k])
        rows.append({"subset": fd, "model": k, "family": "référence" if k in ("règle de dégradation (HI)", "ridge") else ("deep learning" if k in ("LSTM", "GRU", "TCN", "TRANSFORMER") else ("ensemble" if k.startswith("ensemble") else "arbres")),
                     **{f"valid_{a}": b for a, b in mv.items() if a != "n"}, **{f"test_{a}": b for a, b in mt.items() if a != "n"},
                     "test_rmse_capped_truth": mtc["rmse"]})
    res = pd.DataFrame(rows)
    best = res.loc[res.valid_rmse.idxmin(), "model"]
    hz = E.by_horizon(yte, preds_te[best])
    hz.insert(0, "subset", fd)
    hz_va = E.by_horizon(yva, preds_va[best])
    hz_va.insert(0, "subset", fd)

    # ---------- Politique de maintenance (prédictions hors échantillon sur toutes les trajectoires d'entraînement) ----------
    gkf = GroupKFold(5)
    units_all = feats_tr.unit.values
    oof = np.zeros(len(feats_tr))
    oof_q = np.zeros(len(feats_tr))
    oof_hi = np.zeros(len(feats_tr))
    folds = {}
    Xall, yall = feats_tr[fcols].values, feats_tr.rul.clip(upper=C.RUL_CAP).values
    for k, (a, b) in enumerate(gkf.split(Xall, yall, units_all)):
        hi_k = H.HealthIndicator(sensors).fit(tr.iloc[a])
        Xa, Xb = Xall[a].copy(), Xall[b].copy()
        j = fcols.index("hi")
        Xa[:, j] = hi_k.transform(tr.iloc[a]).values
        Xb[:, j] = hi_k.transform(tr.iloc[b]).values
        m = M.quantile_lgbm(st.best_params, 0.5).set_params(objective="regression").fit(Xa, yall[a])
        mq = M.quantile_lgbm(st.best_params, 0.1).fit(Xa, yall[a])
        oof[b], oof_q[b], oof_hi[b] = m.predict(Xb), mq.predict(Xb), Xb[:, j]
        for u in np.unique(units_all[b]):
            folds[u] = k
    traj = pd.DataFrame({"unit": units_all, "cycle": feats_tr.cycle.values, "rul": feats_tr.rul.values,
                         "rul_pred": oof, "rul_q10": oof_q, "hi": oof_hi})
    pol, pol_folds = P.evaluate_policies(traj, folds)
    pol.insert(0, "subset", fd)
    base = pol.loc[pol.policy == "préventive à âge fixe", "cost_rate"].iloc[0]
    pol["saving_vs_fixed_age"] = 1 - pol.cost_rate / base
    sens = []
    if fd == "FD001" or fd == "FD003":
        for cf in (2, 4, 8, 16, 32):
            p2, _ = P.evaluate_policies(traj, folds, c_fail=cf)
            p2.insert(0, "c_fail", cf)
            p2.insert(0, "subset", fd)
            sens.append(p2)
    oof_metrics = E.metrics(traj.rul.clip(upper=C.RUL_CAP), traj.rul_pred)

    # ---------- Importance des variables (SHAP, LightGBM) ----------
    ex = shap.TreeExplainer(lgbm)
    sample = np.random.default_rng(C.SEED).choice(len(Xva), min(2000, len(Xva)), replace=False)
    sv = ex.shap_values(Xva[sample])
    imp = pd.DataFrame({"feature": fcols, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
    imp.insert(0, "subset", fd)

    out = {"n_train_units": int(tr.unit.nunique()), "n_test_units": int(te.unit.nunique()), "n_regimes": n_reg,
           "sensors_kept": sensors, "n_features": len(fcols), "hi_monotonicity_valid": mono, "hi_fail_level": hi.fail_level,
           "best_model_valid": best, "best_dl": best_dl, "interval_80_coverage_valid": cov_va, "interval_80_coverage_test": cov_te,
           "mean_interval_width_test": float((q[0.9][1] - q[0.1][1]).mean()), "oof_policy_model": oof_metrics, "models": info}
    plot_data = {"val": val.assign(hi=hi_va.values), "preds_va": preds_va, "q_va": (q[0.1][0], q[0.9][0]), "yte": yte, "preds_te": preds_te,
                 "best": best, "va_units": va_units, "yva": yva, "traj": traj, "imp": imp, "fcols": fcols}
    joblib.dump({"lgbm": lgbm, "q10": None, "fcols": fcols, "sensors": sensors, "hi": hi, "seq_len": L}, C.MODELS / f"lgbm_{fd}.joblib", compress=3)
    return res, hz, hz_va, pol, pol_folds, (pd.concat(sens) if sens else None), imp, out, plot_data


def main(fast):
    allres, allhz, allhzva, allpol, allsens, allimp, pdata = [], [], [], [], [], [], {}
    for fd in C.SUBSETS:
        res, hz, hzva, pol, _, sens, imp, out, pdat = run_subset(fd, fast)
        allres.append(res), allhz.append(hz), allhzva.append(hzva), allpol.append(pol), allimp.append(imp)
        if sens is not None:
            allsens.append(sens)
        R["subsets"][fd] = out
        pdata[fd] = pdat
    res = tab(pd.concat(allres), "model_comparison")
    tab(pd.concat(allhz), "error_by_horizon_test")
    tab(pd.concat(allhzva), "error_by_horizon_valid")
    pol = tab(pd.concat(allpol), "maintenance_policies")
    sens = tab(pd.concat(allsens), "policy_cost_sensitivity")
    imp = tab(pd.concat(allimp), "shap_importance")
    R["model_comparison"] = res[["subset", "model", "valid_rmse", "test_rmse", "test_mae", "test_nasa_score", "test_rmse_capped_truth"]].round(3).to_dict("records")
    R["policies"] = pol.round(4).to_dict("records")

    # ---------- Figures de synthèse ----------
    d = pdata["FD001"]
    val = d["val"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for u in d["va_units"][:12]:
        g = val[val.unit == u]
        ax[0].plot(-g.rul, g.hi, lw=0.9)
    ax[0].axhline(R["subsets"]["FD001"]["hi_fail_level"], color="k", ls="--", label="niveau de défaillance (moyenne train)")
    ax[0].set(xlabel="Cycles avant la panne", ylabel="HI lissé", title=f"Indicateur de santé — moteurs de validation (monotonie {R['subsets']['FD001']['hi_monotonicity_valid']:.2f})")
    ax[0].legend()
    piv = res.pivot(index="model", columns="subset", values="test_rmse_capped_truth")
    order = piv.mean(axis=1).sort_values().index
    piv = piv.loc[order]
    im = ax[1].imshow(piv.values, cmap="RdYlGn_r", aspect="auto")
    ax[1].set_xticks(range(4), piv.columns)
    ax[1].set_yticks(range(len(piv)), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax[1].text(j, i, f"{piv.values[i, j]:.1f}", ha="center", va="center", fontsize=8)
    ax[1].grid(False)
    ax[1].set_title("RMSE sur le test officiel (vérité plafonnée à 125)")
    save(fig, "04_hi_and_model_comparison.png")

    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
    for a, fd in zip(ax, C.SUBSETS):
        dd = pdata[fd]
        b = dd["best"]
        a.scatter(dd["yte"], dd["preds_te"][b], s=10, alpha=0.7)
        mx = max(dd["yte"].max(), 150)
        a.plot([0, mx], [0, mx], "k--", lw=0.8)
        a.plot([0, mx], [0, min(mx, C.RUL_CAP)] if False else [0, mx], alpha=0)
        a.axhline(C.RUL_CAP, color="grey", ls=":", lw=0.8)
        a.set(xlabel="RUL vraie", title=f"{fd} — {b}\nRMSE {E.metrics(dd['yte'], dd['preds_te'][b])['rmse']:.1f}")
    ax[0].set_ylabel("RUL prédite (dernier cycle observé)")
    save(fig, "05_pred_vs_true_test.png")

    hz = pd.concat(allhz)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for fd in C.SUBSETS:
        h = hz[hz.subset == fd]
        ax.plot(h.horizon.astype(str), h.rmse, "o-", label=fd)
    ax.set(xlabel="RUL vraie (cycles)", ylabel="RMSE", title="Erreur selon la distance à la panne (test, meilleur modèle)")
    ax.legend()
    save(fig, "06_error_by_horizon.png")

    fig, ax = plt.subplots(2, 3, figsize=(14, 6.5))
    lo, hi_ = d["q_va"]
    for a, u in zip(ax.ravel(), d["va_units"][:6]):
        m = (val.unit == u).values
        g = val[m]
        a.plot(g.cycle, g.rul.clip(upper=C.RUL_CAP), "k-", lw=1.5, label="RUL vraie (plafonnée)")
        a.plot(g.cycle, d["preds_va"]["lightgbm (Optuna)"][m], lw=1.2, label="LightGBM")
        a.plot(g.cycle, d["preds_va"][R["subsets"]["FD001"]["best_dl"]][m], lw=1.2, label=R["subsets"]["FD001"]["best_dl"])
        a.fill_between(g.cycle, lo[m], hi_[m], alpha=0.2, color=PAL[0], label="intervalle 80 % (quantiles)")
        a.set_title(f"Moteur {u} (validation)")
    ax[0, 0].legend(fontsize=7)
    save(fig, "07_engine_trajectories_FD001.png")

    im1 = imp[imp.subset == "FD001"].head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(im1.feature, im1.mean_abs_shap)
    ax.set(title="FD001 : importance SHAP (LightGBM)", xlabel="|SHAP| moyen (cycles)")
    save(fig, "08_shap_importance_FD001.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    pv = pol.pivot(index="policy", columns="subset", values="cost_rate")
    pv = pv.loc[pol.policy.unique()]
    x = np.arange(len(pv))
    for k, fd in enumerate(C.SUBSETS):
        ax[0].barh(x + (k - 1.5) * 0.2, pv[fd] * 1000, 0.2, label=fd)
    ax[0].set_yticks(x, pv.index)
    ax[0].set(xlabel="Coût pour 1 000 cycles d'exploitation", title="Politiques de maintenance (seuils choisis hors pli)")
    ax[0].legend(fontsize=8)
    s1 = sens[sens.subset == "FD001"]
    for p_ in s1.policy.unique():
        if p_ == "oracle (RUL vraie)":
            continue
        e = s1[s1.policy == p_]
        ax[1].plot(e.c_fail, e.cost_rate * 1000, "o-", label=p_)
    ax[1].set_xscale("log", base=2)
    ax[1].set(xlabel="Coût d'une panne / coût d'une maintenance préventive", ylabel="Coût pour 1 000 cycles", title="FD001 : sensibilité au ratio de coûts")
    ax[1].legend(fontsize=7)
    save(fig, "09_maintenance_policies.png")

    tr = pdata["FD001"]["traj"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for u in tr.unit.unique()[:8]:
        g = tr[tr.unit == u]
        ax.plot(-g.rul, g.rul_pred, lw=0.8)
    best_thr = pol[(pol.subset == "FD001") & (pol.policy == "RUL prédite (point)")].threshold.iloc[0]
    ax.axhline(best_thr, color=PAL[1], ls="--", label=f"seuil de maintenance ≈ {best_thr:.0f} cycles")
    ax.set(xlabel="Cycles avant la panne", ylabel="RUL prédite (hors échantillon)", title="FD001 : déclenchement de la maintenance")
    ax.legend()
    save(fig, "10_policy_trigger_FD001.png")

    R["runtime_s"] = round(time.time() - T0, 1)
    (C.ROOT / "reports" / "results.json").write_text(json.dumps(R, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("Terminé")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)
