"""Modèles RUL : références (règle de dégradation, linéaire), ensembles d'arbres et réseaux séquentiels."""
import numpy as np
import optuna
import torch
import torch.nn as nn
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from . import config as C

optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.set_num_threads(4)


def tabular_models():
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.3, n_jobs=4, random_state=C.SEED),
        "gradient_boosting": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, random_state=C.SEED),
        "xgboost": XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.6, n_jobs=4, random_state=C.SEED),
    }


def tune_lgbm(X, y, groups, n_trials=C.OPTUNA_TRIALS):
    """Optuna, validation croisée groupée par moteur (3 plis), RMSE."""
    gkf = GroupKFold(3)

    def obj(t):
        p = dict(n_estimators=t.suggest_int("n_estimators", 200, 900, step=100), learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                 num_leaves=t.suggest_int("num_leaves", 8, 64, log=True), min_child_samples=t.suggest_int("min_child_samples", 10, 200, log=True),
                 subsample=t.suggest_float("subsample", 0.6, 1.0), colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
                 reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10, log=True))
        errs = []
        for a, b in gkf.split(X, y, groups):
            m = LGBMRegressor(**p, subsample_freq=1, verbose=-1, random_state=C.SEED, n_jobs=4).fit(X[a], y[a])
            errs.append(np.sqrt(((m.predict(X[b]) - y[b]) ** 2).mean()))
        return float(np.mean(errs))

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
    st.optimize(obj, n_trials=n_trials)
    return LGBMRegressor(**st.best_params, subsample_freq=1, verbose=-1, random_state=C.SEED, n_jobs=4), st


def quantile_lgbm(params, alpha):
    p = {k: v for k, v in params.items() if k in ("n_estimators", "learning_rate", "num_leaves", "min_child_samples", "subsample", "colsample_bytree", "reg_lambda")}
    return LGBMRegressor(objective="quantile", alpha=alpha, **p, subsample_freq=1, verbose=-1, random_state=C.SEED, n_jobs=4)


# ----------------------------- Réseaux séquentiels -----------------------------
def make_sequences(df, sensors, seq_len, last_only=False):
    """Fenêtres [seq_len x capteurs] ; si la trajectoire est plus courte, on complète en répétant la 1re ligne."""
    Xs, ys, units, cycles = [], [], [], []
    for u, g in df.groupby("unit"):
        a = g[sensors].values.astype(np.float32)
        r = g["rul"].clip(upper=C.RUL_CAP).values.astype(np.float32)
        c = g["cycle"].values
        if len(a) < seq_len:
            k = seq_len - len(a)
            a = np.vstack([np.repeat(a[:1], k, 0), a])
            r = np.concatenate([np.repeat(r[:1], k), r])
            c = np.concatenate([np.repeat(c[:1], k), c])
        ends = [len(a)] if last_only else range(seq_len, len(a) + 1)
        for e in ends:
            Xs.append(a[e - seq_len:e])
            ys.append(r[e - 1])
            units.append(u)
            cycles.append(c[e - 1])
    return np.stack(Xs), np.array(ys), np.array(units), np.array(cycles)


class RNNReg(nn.Module):
    def __init__(self, n_in, cell="lstm", hidden=64, layers=2, drop=0.2):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(n_in, hidden, layers, batch_first=True, dropout=drop)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(drop), nn.Linear(32, 1))

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1]).squeeze(-1)


class Chomp(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        return x[:, :, :-self.k] if self.k else x


class TCN(nn.Module):
    """Convolutions causales dilatées avec connexions résiduelles (Bai et al., 2018)."""
    def __init__(self, n_in, ch=48, levels=3, k=3, drop=0.2):
        super().__init__()
        layers, c_in = [], n_in
        for i in range(levels):
            d = 2 ** i
            pad = (k - 1) * d
            layers.append(nn.ModuleDict({
                "net": nn.Sequential(nn.Conv1d(c_in, ch, k, padding=pad, dilation=d), Chomp(pad), nn.ReLU(), nn.Dropout(drop),
                                     nn.Conv1d(ch, ch, k, padding=pad, dilation=d), Chomp(pad), nn.ReLU(), nn.Dropout(drop)),
                "res": nn.Conv1d(c_in, ch, 1) if c_in != ch else nn.Identity()}))
            c_in = ch
        self.blocks = nn.ModuleList(layers)
        self.head = nn.Linear(ch, 1)

    def forward(self, x):
        h = x.transpose(1, 2)
        for b in self.blocks:
            h = torch.relu(b["net"](h) + b["res"](h))
        return self.head(h[:, :, -1]).squeeze(-1)


class TransformerReg(nn.Module):
    def __init__(self, n_in, d=32, heads=4, layers=2, seq_len=30, drop=0.1):
        super().__init__()
        self.inp = nn.Linear(n_in, d)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=64, dropout=drop, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        h = self.enc(self.inp(x) + self.pos[:, : x.shape[1]])
        return self.head(h.mean(1)).squeeze(-1)


def build_net(kind, n_in, seq_len):
    if kind in ("lstm", "gru"):
        return RNNReg(n_in, kind)
    if kind == "tcn":
        return TCN(n_in)
    return TransformerReg(n_in, seq_len=seq_len)


def train_net(kind, Xtr, ytr, Xva, yva, seq_len, epochs=C.DL_EPOCHS, seed=C.SEED, patience=10):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = build_net(kind, Xtr.shape[2], seq_len)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr / C.RUL_CAP)
    Xv, yv = torch.tensor(Xva), torch.tensor(yva / C.RUL_CAP)
    best, best_state, wait, hist = np.inf, None, 0, []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(Xt[b]), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(net(Xv), yv).item()
        sched.step(v)
        hist.append(v)
        if v < best - 1e-5:
            best, best_state, wait = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, {"epochs": ep + 1, "best_valid_rmse": float(np.sqrt(best) * C.RUL_CAP), "n_params": sum(p.numel() for p in net.parameters())}


def predict_net(net, X):
    with torch.no_grad():
        out = []
        for i in range(0, len(X), 2048):
            out.append(net(torch.tensor(X[i:i + 2048])).numpy())
    return np.clip(np.concatenate(out) * C.RUL_CAP, 0, None)
