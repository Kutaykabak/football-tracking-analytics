"""Not defteri hücreleri. ("md", {"tr": ..., "en": ...}) ya da ("code", "...")."""

CELLS = [
    ("md", {
        "tr": """
# Futbol: alan, pas ve pres

## Bölüm 1 — Pas riski ve değeri

Bir pasın başarılı olup olmayacağını, pas anında sahadaki oyuncuların konumuna bakarak tahmin ediyorum;
sonra bu olasılığı topun ilerlediği bölgenin tehlikesiyle birleştirip pasın **beklenen değerini** hesaplıyorum.

Veri: StatsBomb açık verisi, 360 çerçeveli üç erkek turnuvası (Euro 2020, Dünya Kupası 2022, Euro 2024).
360 çerçevesi, pas anında yayın görüntüsünde görünen oyuncuların konumunu verir: kimlik ve hız yok.

*Veri: [StatsBomb Open Data](https://github.com/statsbomb/open-data).*
""",
        "en": """
# Football: space, passing and pressing

## Part 1 — Pass risk and value

I predict whether a pass will be completed from where the players are at the moment of the pass, then combine
that probability with how dangerous the destination is to get the pass's **expected value**.

Data: StatsBomb open data, the three men's tournaments with 360 frames (Euro 2020, World Cup 2022, Euro 2024).
A 360 frame gives the positions of the players visible in the broadcast at the moment of the event: no identities,
no velocities.

*Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data).*
""",
    }),
    ("code", """
import json
import os
from pathlib import Path

if Path.cwd().name == "notebooks":
    os.chdir(Path.cwd().parent)

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from src.futbol import plots
from src.futbol.bayes_pass import coef_table
from src.futbol.evaluate import calibration_table, metrics, split_by_match
from src.futbol.features import NUMERIC, BINARY, design_matrix
from src.futbol.statsbomb import fetch_json, load_frames, scope_seasons

pd.set_option("display.precision", 3)
FIG = Path(f"reports/figures/{LANG}")
FIG.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


T = {
    "tr": {"tournament": "Turnuva", "matches": "Maç", "passes": "Pas", "success": "Başarı oranı",
           "total": "Toplam", "feature": "Özellik", "group": "Grup", "n": "Pas sayısı",
           "model": "Model", "rank": "Sıra"},
    "en": {"tournament": "Tournament", "matches": "Matches", "passes": "Passes", "success": "Completion rate",
           "total": "Total", "feature": "Feature", "group": "Group", "n": "Passes",
           "model": "Model", "rank": "Rank"},
}[LANG]
"""),
    ("md", {"tr": "### Veri", "en": "### Data"}),
    ("code", """
comps = fetch_json("competitions.json")
names = {(c["competition_id"], c["season_id"]): f'{c["competition_name"]} {c["season_name"]}' for c in comps}
tournament = {}
for key in scope_seasons(comps):
    for m in fetch_json(f"matches/{key[0]}/{key[1]}.json"):
        tournament[m["match_id"]] = names[key]

df = pd.read_parquet("data/processed/passes.parquet")
df["tournament"] = df.match_id.map(tournament)
summary = df.groupby("tournament").agg(**{T["matches"]: ("match_id", "nunique"), T["passes"]: ("event_id", "size"),
                                          T["success"]: ("success", "mean")})
summary.loc[T["total"]] = [df.match_id.nunique(), len(df), df.success.mean()]
summary.index.name = T["tournament"]
summary
"""),
    ("md", {
        "tr": "Pasın türü ve baskı, başarıyı açıkça değiştiriyor:",
        "en": "Pass type and pressure clearly change the completion rate:",
    }),
    ("code", """
rows = []
for col in ["height", "body_part", "under_pressure"]:
    g = df.groupby(col)["success"].agg(["mean", "size"])
    for k, r in g.iterrows():
        rows.append({T["feature"]: col, T["group"]: k, T["success"]: r["mean"], T["n"]: int(r["size"])})
pd.DataFrame(rows)
"""),
    ("md", {
        "tr": """
### Beklenen tehdit (xT)

Sahayı 16 × 12 bölgeye bölüp, her bölgede topa sahip olmanın birkaç hamle içinde gole dönüşme olasılığını
(Karun Singh'in yinelemeli yöntemiyle) aynı üç turnuvanın paslarından, top sürmelerinden ve şutlarından hesaplıyorum.
""",
        "en": """
### Expected threat (xT)

I split the pitch into 16 × 12 zones and estimate, for each zone, the probability that having the ball there turns
into a goal within the next few actions (Karun Singh's iterative method), using the passes, carries and shots of the
same three tournaments.
""",
    }),
    ("code", """
grid = np.load("models/xt_grid.npy")
save(plots.xt_map(grid, LANG), "01_xt.png");
"""),
    ("md", {
        "tr": """
### Temel modeller

Maçların %20'si (33 maç) en başta test için ayrıldı; aynı maçın pasları hiçbir zaman hem eğitimde hem testte yer
almıyor. Eğitim kümesinde maç bazlı 5 katlı çapraz doğrulama:
""",
        "en": """
### Baseline models

20% of matches (33) were held out for testing at the start; passes from the same match never appear in both
training and test. Match-grouped 5-fold cross-validation on the training set:
""",
    }),
    ("code", """
cv = pd.read_csv("models/cv_scores.csv", keep_default_na=False)
cv.groupby("model")[["log_loss", "brier", "auc"]].agg(["mean", "std"])
"""),
    ("md", {
        "tr": "**Duyarlılık:** Model ne kadarını pasın gittiği yerden öğreniyor? Aynı ayrımda yalnız başlangıç bilgisiyle ve yalnız pas geometrisiyle kurulan gradyan artırma modelleri:",
        "en": "**Sensitivity:** how much does the model learn from where the pass went? Gradient boosting on the same split with start-only information and with pass geometry only:",
    }),
    ("code", """
from sklearn.ensemble import HistGradientBoostingClassifier

tr, te = split_by_match(df)
X = design_matrix(df)
y = df.success.to_numpy()
sets = {
    "start_only": ["x", "n_visible_opp", "n_visible_team", "visible_area", "under_pressure",
                   "height_low", "height_high", "body_head", "body_other"],
    "geometry_only": ["x", "length", "end_x", "end_y_abs"],
    "all": NUMERIC + BINARY,
}
sens = {}
for k, cols in sets.items():
    m = HistGradientBoostingClassifier(random_state=2026).fit(X.iloc[tr][cols], y[tr])
    sens[k] = metrics(y[te], m.predict_proba(X.iloc[te][cols])[:, 1])
pd.DataFrame(sens).T
"""),
    ("md", {
        "tr": """
### Hiyerarşik Bayesçi model

$$\\operatorname{logit} P(\\text{başarı}_i) = \\alpha + x_i^\\top\\beta + u_{\\text{oyuncu}(i)} + v_{\\text{takım}(i)},
\\quad u \\sim N(0, \\sigma_{o}^2),\\; v \\sim N(0, \\sigma_{t}^2)$$

Sayısal özellikler eğitim kümesinde standartlaştırıldı; katsayılar "bir standart sapma artış" başına logit
etkisidir. Örnekleyici nutpie (NUTS), 2 zincir × 1.000 çekiliş.
""",
        "en": """
### Hierarchical Bayesian model

$$\\operatorname{logit} P(\\text{complete}_i) = \\alpha + x_i^\\top\\beta + u_{\\text{player}(i)} + v_{\\text{team}(i)},
\\quad u \\sim N(0, \\sigma_{p}^2),\\; v \\sim N(0, \\sigma_{t}^2)$$

Numeric features are standardised on the training set, so coefficients are logit effects per one standard
deviation. Sampler: nutpie (NUTS), 2 chains × 1,000 draws.
""",
    }),
    ("code", """
idata = az.from_netcdf("models/bayes_pass_full.nc")
print("eğitim modeli / train-only fit:", json.load(open("models/bayes_diag.json")))
print("son model / final fit:", json.load(open("models/bayes_full_diag.json")))
post = idata["posterior"]
print("sigma_player", float(post["sigma_player"].mean()), " sigma_team", float(post["sigma_team"].mean()))
coef = coef_table(idata, NUMERIC + BINARY)
save(plots.coef_forest(coef, LANG), "02_coefficients.png");
"""),
    ("md", {"tr": "### Test kümesinde karşılaştırma", "en": "### Test-set comparison"}),
    ("code", """
tm = pd.read_csv("models/test_metrics.csv", keep_default_na=False, na_values=[""])
display(tm)
base = pd.read_parquet("models/baseline_test_preds.parquet").merge(
    pd.read_parquet("models/bayes_test_preds.parquet"), on="event_id")
tables = {m: calibration_table(base.y, base[f"p_{m}"]) for m in ["logistic", "hgb", "bayes"]}
save(plots.calibration_plot(tables, LANG), "03_calibration.png");
"""),
    ("md", {
        "tr": """
### Pasın değeri

$$\\text{beklenen değer} = P(\\text{başarı})\\cdot\\big(xT(\\text{bitiş}) - xT(\\text{başlangıç})\\big)
- \\big(1 - P(\\text{başarı})\\big)\\cdot xT_{\\text{rakip}}(\\text{bitiş})$$

Pas başarısız olursa topu rakip o noktada alır; ikinci terim rakibin oradan yaratacağı tehdittir.
""",
        "en": """
### The value of a pass

$$\\text{expected value} = P(\\text{complete})\\cdot\\big(xT(\\text{end}) - xT(\\text{start})\\big)
- \\big(1 - P(\\text{complete})\\big)\\cdot xT_{\\text{opp}}(\\text{end})$$

If the pass fails the opponent gets the ball at that point; the second term is the threat they create from there.
""",
    }),
    ("code", """
vals = pd.read_parquet("models/pass_values.parquet")
d = df.merge(vals[["event_id", "p_bayes", "p_hgb", "ev", "realized"]], on="event_id")
save(plots.ev_map(d, lang=LANG), "04_ev_map.png");
"""),
    ("md", {
        "tr": """
### Pasör sıralaması

Oyuncu etkisi $u$: aynı koşullardaki (uzunluk, yön, rakip konumları, baskı) bir pasa göre o oyuncunun paslarının
ne kadar daha sık isabet ettiği (logit ölçeği, %90 en yüksek sonsal yoğunluk aralığı). En az 200 pas atanlar.
""",
        "en": """
### Passer ranking

Player effect $u$: how much more often a player's passes are completed than a pass in the same situation
(length, direction, opponent positions, pressure), on the logit scale with a 90% highest-density interval.
Players with at least 200 passes.
""",
    }),
    ("code", """
passers = pd.read_csv("reports/tables/passers.csv")
save(plots.passer_forest(passers, top=20, lang=LANG), "05_passers.png")
display(passers.head(10)[["player", "team", "n", "mean", "hdi_low", "hdi_high", "ev_per_100", "added_per_100"]])
"""),
    ("md", {"tr": "### Türkiye, Euro 2024", "en": "### Türkiye at Euro 2024"}),
    ("code", """
tur_matches = [m for m, t in tournament.items() if t == "UEFA Euro 2024"]
tur = d[(d.team == "Turkey") & d.match_id.isin(tur_matches)]
print(len(tur), tur.match_id.nunique(), round(tur.success.mean(), 3), round(tur.p_hgb.mean(), 3))
allp = pd.read_csv("reports/tables/passers_all.csv")
allp = allp[allp.n >= 100].sort_values("mean", ascending=False).reset_index(drop=True)
allp["pct"] = 100 * (1 - allp.index / len(allp))
display(allp[allp.team == "Turkey"][["player", "n", "mean", "hdi_low", "hdi_high", "pct", "added_per_100"]])
"""),
    ("code", """
def frame_of(row):
    return next(f for f in load_frames(int(row.match_id)) if f["event_uuid"] == row.event_id)

best = tur.loc[tur.ev.idxmax()]
worst = tur.loc[tur.ev.idxmin()]
save(plots.freeze_frame_plot(frame_of(best), best, best.p_hgb, LANG), "06_turkey_best.png")
save(plots.freeze_frame_plot(frame_of(worst), worst, worst.p_hgb, LANG), "07_turkey_worst.png");
"""),
    ("md", {
        "tr": """
### Sınırlar

- 360 çerçevesinde **hız yok**: rakibin pas yoluna doğru koştuğunu model bilmiyor (Bölüm 3'te alan kontrolüyle ele alınacak).
- Yalnız **kameranın gördüğü** oyuncular var; görünür alan büyüklüğü modelde bir değişken.
- Başarısız pasların bitiş noktası çoğunlukla hedeflenen alıcı, ama bir kısmında topun kesildiği yer olabilir;
  bu, modelin keskinliğini biraz abartabilir (yukarıdaki duyarlılık tablosu).
- Oyuncu etkileri birkaç turnuvadan geliyor; az pas atan oyuncular ortalamaya doğru çekilir.
""",
        "en": """
### Limitations

- 360 frames have **no velocities**: the model cannot know an opponent is running into the passing lane (Part 3
  addresses this with pitch control).
- Only players **visible to the camera** are present; the visible area is itself a feature.
- The end point of a failed pass is usually the intended receiver, but for some passes it may be where the ball was
  intercepted; this can overstate the model's sharpness somewhat (see the sensitivity table above).
- Player effects come from a few tournaments; players with few passes are shrunk towards the average.
""",
    }),
]
