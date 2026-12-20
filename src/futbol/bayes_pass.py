"""Hiyerarşik Bayesçi lojistik pas modeli (oyuncu ve takım rastgele etkili, merkezsiz)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm

SEED = 2026


def index_groups(train_keys: pd.Series, keys: pd.Series) -> np.ndarray:
    cats = pd.Index(pd.unique(train_keys))
    return cats.get_indexer(keys)


def _sampler() -> str:
    try:
        import nutpie  # noqa: F401
        return "nutpie"
    except ImportError:
        return "pymc"


def fit_hierarchical(X: np.ndarray, y: np.ndarray, player_idx: np.ndarray, team_idx: np.ndarray,
                     draws: int = 1000, tune: int = 1000, chains: int = 2, seed: int = SEED):
    X = np.asarray(X, float)
    n_p, n_t = int(player_idx.max()) + 1, int(team_idx.max()) + 1
    with pm.Model():
        alpha = pm.Normal("alpha", 0.0, 2.0)
        beta = pm.Normal("beta", 0.0, 1.0, shape=X.shape[1])
        s_p = pm.HalfNormal("sigma_player", 1.0)
        s_t = pm.HalfNormal("sigma_team", 1.0)
        z_p = pm.Normal("z_player", 0.0, 1.0, shape=n_p)
        z_t = pm.Normal("z_team", 0.0, 1.0, shape=n_t)
        eta = alpha + pm.math.dot(X, beta) + s_p * z_p[player_idx] + s_t * z_t[team_idx]
        pm.Bernoulli("y", logit_p=eta, observed=np.asarray(y))
        return pm.sample(draws=draws, tune=tune, chains=chains, cores=1, random_seed=seed,
                         nuts_sampler=_sampler(), progressbar=False)


def _draws(idata, name: str) -> np.ndarray:
    v = idata["posterior"][name].values
    return v.reshape((-1,) + v.shape[2:])


def predict_proba(idata, X: np.ndarray, player_idx: np.ndarray, team_idx: np.ndarray,
                  n_draws: int = 200, seed: int = SEED) -> np.ndarray:
    X = np.asarray(X, float)
    alpha, beta = _draws(idata, "alpha"), _draws(idata, "beta")
    s_p, s_t = _draws(idata, "sigma_player"), _draws(idata, "sigma_team")
    z_p, z_t = _draws(idata, "z_player"), _draws(idata, "z_team")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(alpha), size=min(n_draws, len(alpha)), replace=False)
    seen_p, seen_t = player_idx >= 0, team_idx >= 0
    p = np.zeros(len(X))
    for d in pick:
        eta = alpha[d] + X @ beta[d]
        eta[seen_p] += s_p[d] * z_p[d][player_idx[seen_p]]
        eta[seen_t] += s_t[d] * z_t[d][team_idx[seen_t]]
        p += 1.0 / (1.0 + np.exp(-eta))
    return p / len(pick)


def _hdi(samples: np.ndarray, prob: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
    """En dar aralık; samples (çekiliş, k)."""
    s = np.sort(samples, axis=0)
    n = s.shape[0]
    w = int(np.floor(prob * n))
    widths = s[w:] - s[: n - w]
    i = widths.argmin(axis=0)
    cols = np.arange(s.shape[1])
    return s[i, cols], s[i + w, cols]


def player_effects(idata, players: pd.Index) -> pd.DataFrame:
    eff = _draws(idata, "sigma_player")[:, None] * _draws(idata, "z_player")
    lo, hi = _hdi(eff, 0.9)
    return pd.DataFrame({"player": list(players), "mean": eff.mean(0), "hdi_low": lo, "hdi_high": hi})


def diagnostics(idata) -> dict:
    import arviz as az

    s = az.summary(idata, var_names=["alpha", "beta", "sigma_player", "sigma_team"])
    return {"rhat_max": float(s["r_hat"].max()), "ess_bulk_min": float(s["ess_bulk"].min())}


def coef_table(idata, names: list[str]) -> pd.DataFrame:
    b = _draws(idata, "beta")
    lo, hi = _hdi(b, 0.9)
    return pd.DataFrame({"name": list(names), "mean": b.mean(0), "hdi_low": lo, "hdi_high": hi})
