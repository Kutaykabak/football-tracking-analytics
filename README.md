# Football: space, passing and pressing

*[Türkçe](README.tr.md)*

A statistics project on where football happens: **how risky and how valuable a pass is**, **how fast teams win
the ball back**, **who controls which part of the pitch**, and **how much you can trust player positions
extracted from broadcast video**.

**Live page:** [kutaykabak.github.io/football-tracking-analytics](https://kutaykabak.github.io/football-tracking-analytics/) (interactive pitch control and all four parts; [Turkish](https://kutaykabak.github.io/football-tracking-analytics/tr/))

| Part | Question | Status |
|---|---|---|
| 1 | Pass risk and value (StatsBomb 360) | done |
| 2 | Counter-pressing after a turnover (survival analysis) | done |
| 3 | Pitch control, and what is lost without player velocities | done |
| 4 | Positions from broadcast video and how their error propagates | done |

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

## Part 4: positions from broadcast video

**Question.** 360 positions are themselves extracted from broadcast video. How accurately does a light pipeline of
my own do this, and how much of its error reaches the Part 1 pass model?

**Data.** [SoccerNet-GSR](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025) (Game State Reconstruction): 30-second
broadcast clips with every player's true pitch position, team, role and pitch-line labels. 57 training, 58 validation
and 49 test clips from 9 matches (3 per split); I used every 10th frame of training and validation and every 5th of test (15,975 frames). Frames
are broadcast footage: they appear nowhere in this repository, the notebooks or the figures.

**Pipeline.** Player detection with YOLO11n fine-tuned on GSR (player, goalkeeper, referee); calibration from 24 pitch
keypoints found by a YOLO11n-pose model, image → pitch homography by RANSAC DLT; the foot point mapped onto the
pitch; teams from torso colour (k-means per clip). Thresholds chosen on validation, test measured once, 95% intervals
from a clip-clustered bootstrap.

| Scenario (test, 49 clips, 3 matches) | Median error | 90th percentile | Missed players | Wrong team |
|---|---|---|---|---|
| A: perfect calibration + our detections | **0.20 m** (0.19–0.21) | 0.58 m | 6.9% | 1.6% |
| B: full pipeline | 1.78 m (1.43–2.29) | 9.0 m | 39% | 1.7% |
| C: true boxes + our calibration | 1.71 m | 9.3 m | 35% | |

Nearly all of the error comes from calibration: it fails outright in 33% of frames, and where it works it pushes
players near the camera 1.5 m away from it and far players 1.0 m towards it. Detection itself is not the problem.

**Propagation.** A noise model built from these errors corrupted the 360 frames of all passes 8 times per
scenario: each 360 frame borrows a measured calibrated frame's shared shift and individual deviations (by depth band),
plus misses and team flips. The errors are too heavy-tailed for a normal distribution, so measured frames are
resampled; the model reproduces the measured error quantiles. The Part 1 models trained on clean data then predicted
the test matches from the corrupted frames.

| Effect on Part 1 (mean of 8 copies) | A | B |
|---|---|---|
| Test log loss, gradient boosting (clean 0.194) | +0.016 | +0.057 |
| Test AUC, gradient boosting | −0.010 | −0.039 |
| Mean change in predicted probability | 2.2 points | 5.4 points |
| Ranking of passers, Spearman (195 players) | 0.97 | 0.89 |
| Top 20 that stay in the top 20 | 78% | 68% |

With the full pipeline the loss is about twice what pitch control added in Part 3. The two numbers measure
different things (a new feature's gain versus a clean-trained model fed corrupted inputs), but position quality
clearly matters as much as one more feature. Refitting the Bayesian model on a corrupted copy keeps the passer ranking
close (Spearman 0.91) but widens the spread between players from σ 0.27 to 0.37: what the blurred frame no longer
explains is credited to the players.

**Limitations.** The test set is only 3 matches, so the clip-clustered intervals may be too narrow; false positives are not in the noise model; GSR is a different sample of broadcasts from 360; frames
with no calibration are a loss of coverage that the 360 corruption does not reproduce; the near touchline is drawn
at random in 23% of 360 frames; small models because of a 4 GB graphics card.

![Position error by scenario](reports/figures/en/16_cv_error.png)
![Error budget](reports/figures/en/18_cv_budget.png)
![Propagation to the pass model](reports/figures/en/20_cv_propagation.png)

## Run it

Part 4 trains YOLO models in a separate environment that sees the main packages but has CUDA torch and
Ultralytics:

```
py -m venv --system-site-packages .venv-cv
.venv-cv\Scripts\python -m pip install --ignore-installed --no-deps torch==2.9.1+cu126 torchvision==0.24.1+cu126 --index-url https://download.pytorch.org/whl/cu126
.venv-cv\Scripts\python -m pip install ultralytics
```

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
py -m src.futbol.run gsr_download  # SoccerNet-GSR labels + sampled frames into data/raw/gsr/ (~4 GB)
py -m src.futbol.run cv_export     # YOLO datasets
.venv-cv\Scripts\python -m src.futbol.run cv_train_det   # detector (GPU, ~1.5 h on a 4 GB card)
.venv-cv\Scripts\python -m src.futbol.run cv_train_kp    # pitch keypoints (GPU, ~1.7 h)
.venv-cv\Scripts\python -m src.futbol.run cv_infer       # detections and keypoints on valid and test (~35 min)
py -m src.futbol.run cv_eval       # selections on valid, error budget on test
py -m src.futbol.run cv_noise
py -m src.futbol.run cv_propagate  # 2 scenarios x 8 corrupted copies (~2 h)
py -m src.futbol.run cv_bayes_noisy  # Bayesian refit on a corrupted copy (~35 min)
py -m src.futbol.run site          # site/data.js for the web page (site/index.html, site/tr/)
py tools/make_notebooks.py         # notebooks/football_analysis.ipynb (EN), futbol_analizi.ipynb (TR)
py -m pytest -q
```

## Data and licence

Event and 360 data: [StatsBomb Open Data](https://github.com/statsbomb/open-data), used under its terms; the raw
data is not redistributed here. Tracking and event data for Part 3: [Metrica Sports sample
data](https://github.com/metrica-sports/sample-data), with thanks to Metrica Sports; it is downloaded by the code and
not redistributed here, apart from a 13-second excerpt of player positions animated on the web page. Broadcast clips and labels for Part 4: [SoccerNet-GSR](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025),
used under its terms; only labels and sampled frames are downloaded by the code, and nothing from it (frames, crops,
clips) is redistributed or shown here. Detection and keypoint models: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
(AGPL-3.0). Code: [AGPL-3.0](LICENSE).
