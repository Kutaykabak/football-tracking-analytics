"""Top kaybı sonrası geri kazanma süresi: Kaplan–Meier, kişi-dönem tablosu, Bayesçi ayrık zamanlı tehlike."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.futbol.possessions import HORIZON


def kaplan_meier(T: np.ndarray, E: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """grid noktalarında S(t): t anına kadar geri kazanılmamış olma olasılığı."""
    T, E = np.asarray(T, float), np.asarray(E, int)
    times = np.unique(T[E == 1])
    at_risk = np.array([(T >= t).sum() for t in times])
    deaths = np.array([((T == t) & (E == 1)).sum() for t in times])
    surv = np.cumprod(1.0 - deaths / at_risk) if len(times) else np.array([])
    idx = np.searchsorted(times, np.asarray(grid, float), side="right")
    return np.where(idx == 0, 1.0, surv[np.maximum(idx - 1, 0)] if len(times) else 1.0)


def regain_within(df: pd.DataFrame, k: float = 5.0) -> float:
    return float(((df["event"] == 1) & (df["T"] <= k)).mean())


def loser_restart_as_regain(df: pd.DataFrame) -> pd.DataFrame:
    """Duyarlılık: duran top kaybeden takıma verildiyse geri kazanma say (süre aynı)."""
    out = df.copy()
    m = (out["censor"] == "stoppage") & (out["restart_by"] == "loser")
    out.loc[m, "event"] = 1
    out.loc[m, "censor"] = "regain_restart"
    return out


def person_period(df: pd.DataFrame, horizon: float = HORIZON) -> pd.DataFrame:
    """Her kayıp için 1 sn'lik dilimler; y = 1 yalnız olaylı kaybın son diliminde.

    Olaylı kayıp ceil(T) dilim (en az 1), sansürlü kayıp yalnız tamamen atlattığı floor(T) dilim alır;
    1 sn'den kısa sürede sansürlenen kayıp tabloya girmez.
    """
    T = np.clip(df["T"].to_numpy(float), 0.0, horizon)
    ev = df["event"].to_numpy() == 1
    n = np.where(ev, np.maximum(np.ceil(T), 1), np.floor(T)).astype(int)
    loss_id = np.repeat(np.arange(len(df)), n)
    out = df.reset_index(drop=True).iloc[loss_id].reset_index(drop=True)
    out["loss_id"] = loss_id
    out["bin"] = np.concatenate([np.arange(k) for k in n]) if len(n) else np.array([], int)
    last = out["bin"].to_numpy() == (n[loss_id] - 1)
    out["y"] = (last & (df["event"].to_numpy()[loss_id] == 1)).astype(int)
    return out


HAZARD_FEATURES = ["x", "y_abs", "own_near", "opp_near", "score_diff", "minute", "pc_near"]
SEED = 2026


def hazard_design(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["x"] = df["x"].astype(float)
    X["y_abs"] = (df["y"].astype(float) - 40.0).abs()
    for c in ["own_near", "opp_near", "score_diff", "minute", "pc_near"]:
        X[c] = df[c].astype(float)
    return X[HAZARD_FEATURES]


def fit_hazard(X, bin_idx, press_idx, escape_idx, y, n_bins: int = 20, draws: int = 1000, tune: int = 2000,
               chains: int = 4, seed: int = SEED):
    """logit h = gamma[saniye] + X·beta + pres etkisi[kaybeden] + kaçış etkisi[kazanan] (merkezsiz)."""
    import pymc as pm

    from src.futbol.bayes_pass import _sampler

    X = np.asarray(X, float)
    n_p, n_e = int(press_idx.max()) + 1, int(escape_idx.max()) + 1
    with pm.Model():
        gamma = pm.GaussianRandomWalk("gamma", sigma=0.5, init_dist=pm.Normal.dist(-2.0, 1.0), steps=n_bins - 1)
        beta = pm.Normal("beta", 0.0, 1.0, shape=X.shape[1])
        s_p = pm.HalfNormal("sigma_press", 1.0)
        s_e = pm.HalfNormal("sigma_escape", 1.0)
        z_p = pm.Normal("z_press", 0.0, 1.0, shape=n_p)
        z_e = pm.Normal("z_escape", 0.0, 1.0, shape=n_e)
        eta = gamma[bin_idx] + pm.math.dot(X, beta) + s_p * z_p[press_idx] + s_e * z_e[escape_idx]
        pm.Bernoulli("y", logit_p=eta, observed=np.asarray(y))
        return pm.sample(draws=draws, tune=tune, chains=chains, cores=1, random_seed=seed,
                         nuts_sampler=_sampler(), progressbar=False)


def _draws(idata, name: str) -> np.ndarray:
    v = idata["posterior"][name].values
    return v.reshape((-1,) + v.shape[2:])


def predict_hazard(idata, X, bin_idx, press_idx, escape_idx, n_draws: int = 200, seed: int = SEED) -> np.ndarray:
    X = np.asarray(X, float)
    gamma, beta = _draws(idata, "gamma"), _draws(idata, "beta")
    s_p, s_e = _draws(idata, "sigma_press"), _draws(idata, "sigma_escape")
    z_p, z_e = _draws(idata, "z_press"), _draws(idata, "z_escape")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(beta), size=min(n_draws, len(beta)), replace=False)
    seen_p, seen_e = press_idx >= 0, escape_idx >= 0
    h = np.zeros(len(X))
    for d in pick:
        eta = gamma[d][bin_idx] + X @ beta[d]
        eta[seen_p] += s_p[d] * z_p[d][press_idx[seen_p]]
        eta[seen_e] += s_e[d] * z_e[d][escape_idx[seen_e]]
        h += 1.0 / (1.0 + np.exp(-eta))
    return h / len(pick)


def team_table(idata, teams: pd.Index, which: str) -> pd.DataFrame:
    from src.futbol.bayes_pass import _hdi

    eff = _draws(idata, f"sigma_{which}")[:, None] * _draws(idata, f"z_{which}")
    lo, hi = _hdi(eff, 0.9)
    return pd.DataFrame({"team": list(teams), "mean": eff.mean(0), "hdi_low": lo, "hdi_high": hi})


def hazard_diagnostics(idata) -> dict:
    import arviz as az

    s = az.summary(idata, var_names=["gamma", "beta", "sigma_press", "sigma_escape"])
    return {"rhat_max": float(s["r_hat"].max()), "ess_bulk_min": float(s["ess_bulk"].min())}
