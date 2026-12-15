"""Simulation de politiques de maintenance sur des trajectoires complètes (moteurs non vus à l'entraînement).

Pour chaque moteur : si la politique déclenche une maintenance au cycle t avant la panne (cycle L),
coût = C_prev et durée d'exploitation = t ; sinon coût = C_panne et durée = L.
Critère : coût moyen par cycle d'exploitation = Σ coûts / Σ durées (renouvellement-récompense).
"""
import numpy as np
import pandas as pd

from . import config as C


def simulate(traj, trigger_col, threshold, c_prev=C.COST_PREVENTIVE, c_fail=C.COST_FAILURE, mode="le"):
    cost, time_, n_fail, wasted = 0.0, 0.0, 0, []
    for u, g in traj.groupby("unit"):
        L = g.cycle.max()
        hit = g[g[trigger_col] <= threshold] if mode == "le" else g[g[trigger_col] >= threshold]
        hit = hit[hit.cycle < L]
        if len(hit):
            t = hit.cycle.iloc[0]
            cost += c_prev
            time_ += t
            wasted.append(L - t)
        else:
            cost += c_fail
            time_ += L
            n_fail += 1
    n = traj.unit.nunique()
    return {"cost_rate": cost / time_, "failure_rate": n_fail / n, "mean_wasted_cycles": float(np.mean(wasted)) if wasted else 0.0,
            "mean_cost_per_engine": cost / n}


def optimise(traj, trigger_col, grid, mode="le", **kw):
    res = [{"threshold": t, **simulate(traj, trigger_col, t, mode=mode, **kw)} for t in grid]
    df = pd.DataFrame(res)
    return df.loc[df.cost_rate.idxmin()], df


def evaluate_policies(traj, folds, c_prev=C.COST_PREVENTIVE, c_fail=C.COST_FAILURE):
    """Seuils choisis sur les autres plis, appliqués au pli tenu à l'écart (évaluation honnête)."""
    traj = traj.copy()
    traj["age"] = traj.cycle
    policies = {
        "corrective (jusqu'à la panne)": None,
        "préventive à âge fixe": ("age", np.arange(100, 360, 5), "ge"),
        "RUL prédite (point)": ("rul_pred", np.arange(0, 80, 2), "le"),
        "RUL prédite (quantile 10 %)": ("rul_q10", np.arange(0, 80, 2), "le"),
        "indicateur de santé (HI)": ("hi", np.linspace(-0.4, 0.6, 51), "le"),
        "oracle (RUL vraie)": ("rul", np.arange(0, 40, 1), "le"),
    }
    rows = []
    for name, spec in policies.items():
        for f in sorted(set(folds.values())):
            test_units = [u for u, k in folds.items() if k == f]
            te = traj[traj.unit.isin(test_units)]
            tr = traj[~traj.unit.isin(test_units)]
            if spec is None:
                r = simulate(te, "rul", -1, c_prev, c_fail)
                thr = np.nan
            else:
                col, grid, mode = spec
                best, _ = optimise(tr, col, grid, mode, c_prev=c_prev, c_fail=c_fail)
                thr = best.threshold
                r = simulate(te, col, thr, c_prev, c_fail, mode=mode)
            rows.append({"policy": name, "fold": f, "threshold": thr, **r})
    df = pd.DataFrame(rows)
    return df.groupby("policy", sort=False).agg(cost_rate=("cost_rate", "mean"), failure_rate=("failure_rate", "mean"),
                                               mean_wasted_cycles=("mean_wasted_cycles", "mean"), threshold=("threshold", "mean")).reset_index(), df
