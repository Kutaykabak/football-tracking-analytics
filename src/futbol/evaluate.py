"""Maç bazlı ayrım, ölçüler, temel modeller ve eşleşmiş bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.futbol.features import design_matrix

SEED = 2026


def split_by_match(df: pd.DataFrame, test_frac: float = 0.2, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    matches = np.sort(df["match_id"].unique())
    rng = np.random.default_rng(seed)
    n_test = max(1, int(round(len(matches) * test_frac)))
    test_m = set(rng.choice(matches, n_test, replace=False).tolist())
    is_test = df["match_id"].isin(test_m).to_numpy()
    return np.flatnonzero(~is_test), np.flatnonzero(is_test)


def metrics(y, p) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return {"log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p),
            "auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")}


def fit_logistic(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(X, y)


def fit_hgb(X, y):
    return HistGradientBoostingClassifier(random_state=SEED).fit(X, y)


def _predict_all(train: pd.DataFrame, test: pd.DataFrame, drop: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    Xtr, Xte = design_matrix(train).drop(columns=list(drop)), design_matrix(test).drop(columns=list(drop))
    ytr = train["success"].to_numpy()
    return {
        "null": np.full(len(test), ytr.mean()),
        "logistic": fit_logistic(Xtr, ytr).predict_proba(Xte)[:, 1],
        "hgb": fit_hgb(Xtr, ytr).predict_proba(Xte)[:, 1],
    }


def cv_scores(df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    rows = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(df, groups=df["match_id"])):
        train, test = df.iloc[tr], df.iloc[te]
        for name, p in _predict_all(train, test).items():
            rows.append({"model": name, "fold": fold, **metrics(test["success"], p)})
    return pd.DataFrame(rows)


def paired_bootstrap(y, p_a, p_b, groups, n_boot: int = 2000, seed: int = SEED) -> dict:
    """Maç bazında yeniden örnekleme; diff = logloss(a) - logloss(b), %95 aralık."""
    y, p_a, p_b, groups = map(np.asarray, (y, p_a, p_b, groups))
    eps = 1e-12
    la = -(y * np.log(np.clip(p_a, eps, 1)) + (1 - y) * np.log(np.clip(1 - p_a, eps, 1)))
    lb = -(y * np.log(np.clip(p_b, eps, 1)) + (1 - y) * np.log(np.clip(1 - p_b, eps, 1)))
    d = la - lb
    uniq, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=d)
    counts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), (n_boot, len(uniq)))
    boots = sums[idx].sum(1) / counts[idx].sum(1)
    return {"diff": float(d.mean()), "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975))}


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    t = pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin")
    return pd.DataFrame({"p_mean": t["p"].mean(), "y_mean": t["y"].mean(), "n": t.size()}).reset_index(drop=True)


def oof_hgb(df: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Her pas için, o pasın maçını görmemiş bir gradyan artırma modelinin tahmini."""
    X, y = design_matrix(df), df["success"].to_numpy()
    p = np.empty(len(df))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, groups=df["match_id"]):
        p[te] = fit_hgb(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return p
