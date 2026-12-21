# Football: space, passing and pressing

*[Türkçe](README.tr.md)*

A statistics project on where football happens: **how risky and how valuable a pass is**, **how fast teams win
the ball back**, **who controls which part of the pitch**, and **how much you can trust player positions
extracted from broadcast video**.

| Part | Question | Status |
|---|---|---|
| 1 | Pass risk and value (StatsBomb 360) | done |
| 2 | Counter-pressing after a turnover (survival analysis) | done |
| 3 | Pitch control, and what is lost without player velocities | done |
| 4 | Positions from broadcast video and how their error propagates | planned |

## Part 1: pass risk and value

**Data.** StatsBomb open data for the three men's tournaments with 360 frames: Euro 2020, World Cup 2022 and
Euro 2024 (166 matches, 141,559 open-play passes with a frame). A 360 frame gives the positions of the players
visible in the broadcast at the moment of the pass.

**Model.** Completion probability from the pass (length, direction, height, body part, pressure) and the frame
(nearest opponent to the passing line, opponents in the lane, visible players and area, and velocity-free pitch
control at the end point from Part 3). Compared models: logistic
regression, gradient boosting, and a hierarchical Bayesian logistic model with player and team random effects
(PyMC + nutpie, 4 chains). 20% of matches are held out; no match appears in both training and test.

| Model (test, 33 matches) | Log loss | Brier | AUC |
|---|---|---|---|
| Constant rate | 0.426 | 0.129 | 0.500 |
| Logistic regression | 0.242 | 0.075 | 0.924 |
| Bayesian hierarchical | 0.242 | 0.075 | 0.923 |
| Gradient boosting | **0.194** | **0.059** | **0.950** |

Gradient boosting is clearly best and well calibrated; the linear models are too pessimistic about low-probability
passes. Pitch control at the end point lowers the test log-loss by about 0.02 for both logistic regression and
gradient boosting. Player and team effects do not improve prediction (log-loss difference 0.0000, 95% bootstrap
interval −0.0009 to 0.0009), so the Bayesian model is used for **who passes better than expected**, and gradient boosting's
out-of-fold predictions for **pass value**:

expected value = P(complete) · xT(end) − (1 − P(complete)) · xT for the opponent at the end point − xT(start).

Players differ about twice as much as teams (σ 0.27 vs 0.14 logit). The top of the ranking is Pedri, Rodri,
Jorginho and Xhaka, with wide, overlapping 90% intervals. Türkiye at Euro 2024 completed 85.1% of 1,894 passes against an
expected 85.5%.

![Calibration](reports/figures/en/03_calibration.png)
![Passer effects](reports/figures/en/05_passers.png)

**Limitations.** 360 frames have no velocities and only show what the camera sees. The end point of a failed pass
is usually the intended receiver but sometimes the interception point, which can flatter the model.

## Part 2: pressing after a loss

**Definition.** Ball control is tracked from the events (passes, carries, receipts, recoveries, successful
interceptions, keeper catches); StatsBomb's own possession field hides brief opponent control and with it the fastest
regains. A loss is a change of control in open play; the time to regain is censored when play restarts from a set piece
(ball out or a foul, including set pieces awarded to the losing team), the opponent shoots, the half ends, or at 20 s.

**Data.** 22,807 losses; 47% are regained in open play within 20 s (crude share; the Kaplan–Meier estimate is
about 60%), 24% within 5 s. The ball is won back fastest in midfield and
when more of the losing team's players are within 10 yards of the ball.

**Model.** A Bayesian discrete-time hazard model (logit hazard by second, loss location, player counts from the 360
frame, the losing team's pitch control around the ball from Part 3, score, minute) with two team effects: the **press
effect** of the team that lost the ball and the **escape effect** of the team that won it. On 33 held-out matches it
beats a time-only baseline (log-loss −0.0038, 95% bootstrap interval −0.0050 to −0.0027). Pitch control around the
ball is the strongest feature (+0.36 logit per SD).

Ecuador, Spain, Argentina and Mexico press best, though the 90% intervals are wide and overlap (Ecuador's rests
on 225 losses); Spain also keeps the ball it wins better than anyone (escape effect
−0.35). Türkiye are 36th of 48 for pressing and 21st for escape, both indistinguishable from average; at Euro 2024 they
regained 24.4% of losses within 5 s against 24.6% for everyone else. Counting set pieces awarded to the losing team
as regains leaves the ranking almost unchanged (Spearman 0.98).

![Regain curves](reports/figures/en/08_km.png)
![Press effect by team](reports/figures/en/11_press_teams.png)

## Part 3: pitch control

**Model.** My own implementation of Spearman's (2018) probabilistic pitch control: for every point on the pitch, the
probability that the team in possession would win a ball played there. Constants from the paper: reaction time 0.7 s,
top speed 5 m/s, σ 0.45 s, λ 4.3 /s (three times that for goalkeepers), ball speed 15 m/s.

**What 360 data loses.** StatsBomb 360 has no player velocities and only shows the area the camera sees. I measured the
cost on the [Metrica Sports sample data](https://github.com/metrica-sports/sample-data) (3 matches, every player
tracked at 25 frames per second, anonymous teams): 3,290 open-play pass attempts, completion modelled on pitch control
at the end point, predicted out of match.

| Pitch control version | Log loss | AUC |
|---|---|---|
| None (constant rate) | 0.472 | |
| With velocities | **0.211** | **0.958** |
| Without velocities | 0.253 | 0.936 |
| Without velocities, 360-like visible window | 0.293 | 0.911 |

Dropping velocities costs 0.041 in log loss (95% interval 0.032–0.051, bootstrap clustered by possession); the
visible window costs about the same again, 0.041 (0.023–0.057). Velocity-free control on 360 still keeps about two
thirds of the value of the full version.

**Pressing on tracking data.** After 578 measurable losses, the losing team's control within 10 yards of the ball
rises by 0.077 over 2 s when the ball is won back within 5 s, against 0.025 when it is not. It also rises (0.091) when
the ball only comes back between 2 and 5 s: the space closes before the ball is regained. This is an illustration
on 3 matches, not inference.

**Back into Parts 1 and 2.** Velocity-free control from the 360 frames now enters both models: at the pass end point
(`pc_end`, lowers the test log loss by about 0.02) and around the ball at a loss (`pc_near`, the strongest feature of
the hazard model).

**Limitations.** Control in Parts 1 and 2 is computed without velocities; the visible window is a rectangle, not the
real polygon; failed passes often end where they were cut out, which flatters the separation; Metrica has only 3
matches.

![Pitch control with and without velocities](reports/figures/en/13_pitch_control.png)
![What each gap costs](reports/figures/en/14_pc_comparison.png)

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
py -m src.futbol.run losses
py -m src.futbol.run hazard        # train-only hazard model for the test comparison (~20 min)
py -m src.futbol.run hazard_full   # final hazard model for the team effects (~25 min)
py -m src.futbol.run hazard_sens   # sensitivity: loser's set pieces count as regains (~40 min)
py -m src.futbol.run metrica_download  # Metrica sample data into data/raw/metrica/
py -m src.futbol.run pc_metrica    # pitch control with/without velocities and window on Metrica passes
py -m src.futbol.run pc_press      # control around the ball after Metrica losses
py tools/make_notebooks.py         # notebooks/football_analysis.ipynb (EN), futbol_analizi.ipynb (TR)
py -m pytest -q
```

## Data and licence

Event and 360 data: [StatsBomb Open Data](https://github.com/statsbomb/open-data), used under its terms; the raw
data is not redistributed here. Tracking and event data for Part 3: [Metrica Sports sample
data](https://github.com/metrica-sports/sample-data), with thanks to Metrica Sports; it is downloaded by the code and
not redistributed here. Code: [AGPL-3.0](LICENSE).
