import numpy as np
import pandas as pd

from src import evaluation as E
from src import policy as P
from src.models import make_sequences


def toy_traj(n_units=4, life=50):
    rows = []
    for u in range(n_units):
        for c in range(1, life + 1):
            rows.append({"unit": u, "cycle": c, "rul": life - c, "rul_pred": life - c, "rul_q10": life - c - 2, "hi": (life - c) / life})
    return pd.DataFrame(rows)


def test_nasa_score_penalises_late_more():
    y = np.array([50.0])
    assert E.nasa_score(y, y + 10) > E.nasa_score(y, y - 10) > 0


def test_metrics_perfect():
    m = E.metrics([10, 20], [10, 20])
    assert m["rmse"] == 0 and m["bias"] == 0


def test_policy_corrective_vs_trigger():
    t = toy_traj()
    corr = P.simulate(t, "rul", -1)
    trig = P.simulate(t, "rul_pred", 5)
    assert corr["failure_rate"] == 1.0 and trig["failure_rate"] == 0.0
    assert trig["cost_rate"] < corr["cost_rate"]


def test_sequences_shape_and_padding():
    df = pd.DataFrame({"unit": [1] * 5, "cycle": range(1, 6), "rul": range(4, -1, -1), "s1": np.arange(5.0)})
    X, y, u, c = make_sequences(df, ["s1"], 8, last_only=True)
    assert X.shape == (1, 8, 1) and y[0] == 0 and X[0, 0, 0] == 0
