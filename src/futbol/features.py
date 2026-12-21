"""Pas modeli için özellik matrisi."""
from __future__ import annotations

import pandas as pd

NUMERIC = ["length", "length_sq", "x", "end_x", "end_y_abs", "nearest_opp_line", "opp_in_lane",
           "n_visible_opp", "n_visible_team", "visible_area", "pc_end"]
BINARY = ["under_pressure", "height_low", "height_high", "body_head", "body_other"]


def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["length"] = df["length"].astype(float)
    X["length_sq"] = X["length"] ** 2
    X["x"] = df["x"].astype(float)
    X["end_x"] = df["end_x"].astype(float)
    X["end_y_abs"] = (df["end_y"].astype(float) - 40.0).abs()
    for c in ["nearest_opp_line", "opp_in_lane", "n_visible_opp", "n_visible_team", "visible_area", "pc_end"]:
        X[c] = df[c].astype(float)
    X["under_pressure"] = df["under_pressure"].astype(int)
    X["height_low"] = (df["height"] == "Low Pass").astype(int)
    X["height_high"] = (df["height"] == "High Pass").astype(int)
    X["body_head"] = (df["body_part"] == "Head").astype(int)
    X["body_other"] = (df["body_part"] == "Other").astype(int)
    return X[NUMERIC + BINARY]


class Standardizer:
    """Yalnız NUMERIC sütunları eğitim ortalaması ve standart sapmasıyla ölçekler."""

    def fit(self, X: pd.DataFrame) -> "Standardizer":
        self.mean_ = X[NUMERIC].mean()
        self.sd_ = X[NUMERIC].std(ddof=0).replace(0, 1.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = X.copy()
        Z[NUMERIC] = (X[NUMERIC] - self.mean_) / self.sd_
        return Z
