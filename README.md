# Football: space, passing and pressing

*[Türkçe](README.tr.md)*

A statistics project on where football happens: **how risky and how valuable a pass is**, **how fast teams win
the ball back**, **who controls which part of the pitch**, and **how much you can trust player positions
extracted from broadcast video**.

| Part | Question | Status |
|---|---|---|
| 1 | Pass risk and value (StatsBomb 360) | done |
| 2 | Counter-pressing after a turnover (survival analysis) | next |
| 3 | Pitch control, and what is lost without player velocities | planned |
| 4 | Positions from broadcast video and how their error propagates | planned |

## Part 1: pass risk and value

**Data.** StatsBomb open data for the three men's tournaments with 360 frames: Euro 2020, World Cup 2022 and
Euro 2024 (166 matches, 141,559 open-play passes with a frame). A 360 frame gives the positions of the players
visible in the broadcast at the moment of the pass.

**Model.** Completion probability from the pass (length, direction, height, body part, pressure) and the frame
(nearest opponent to the passing line, opponents in the lane, visible players and area). Compared models: logistic
regression, gradient boosting, and a hierarchical Bayesian logistic model with player and team random effects
(PyMC + nutpie, 4 chains). 20% of matches are held out; no match appears in both training and test.

| Model (test, 33 matches) | Log loss | Brier | AUC |
|---|---|---|---|
| Constant rate | 0.426 | 0.129 | 0.500 |
| Logistic regression | 0.267 | 0.084 | 0.903 |
| Bayesian hierarchical | 0.266 | 0.084 | 0.904 |
| Gradient boosting | **0.216** | **0.066** | **0.938** |

Gradient boosting is clearly best and well calibrated; the linear models are too pessimistic about low-probability
passes. Player and team effects barely improve prediction (log-loss gain 0.0013, 95% bootstrap interval
0.0002–0.0025), so the Bayesian model is used for **who passes better than expected**, and gradient boosting's
out-of-fold predictions for **pass value**:

expected value = P(complete) · (xT(end) − xT(start)) − (1 − P(complete)) · xT for the opponent at the end point.

Players differ about twice as much as teams (σ 0.33 vs 0.15 logit). The top of the ranking is Jorginho, Xhaka,
Pedri and Rodri, with wide, overlapping 90% intervals. Türkiye at Euro 2024 completed 85.1% of 1,894 passes against an
expected 85.2%.

![Calibration](reports/figures/en/03_calibration.png)
![Passer effects](reports/figures/en/05_passers.png)

**Limitations.** 360 frames have no velocities and only show what the camera sees. The end point of a failed pass
is usually the intended receiver but sometimes the interception point, which can flatter the model.

## Run it

```
py -m pip install --user -r requirements.txt
py -m src.futbol.run download      # ~1 GB of StatsBomb JSON into data/raw/
py -m src.futbol.run passes
py -m src.futbol.run xt
py -m src.futbol.run baselines
py -m src.futbol.run bayes         # train-only fit for the test comparison (~30 min)
py -m src.futbol.run bayes_full    # final fit on all passes for the ranking (~30 min)
py -m src.futbol.run value
py tools/make_notebooks.py         # notebooks/football_analysis.ipynb (EN), futbol_analizi.ipynb (TR)
py -m pytest -q
```

## Data and licence

Event and 360 data: [StatsBomb Open Data](https://github.com/statsbomb/open-data), used under its terms; the raw
data is not redistributed here. Code: [AGPL-3.0](LICENSE).
