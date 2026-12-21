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
etkisidir. Örnekleyici nutpie (NUTS), 4 zincir × 1.000 çekiliş (2.000 ısınma). Test karşılaştırması yalnız eğitim
maçlarıyla kurulan modelden, katsayılar ve oyuncu sıralaması tüm paslarla kurulan son modelden.
""",
        "en": """
### Hierarchical Bayesian model

$$\\operatorname{logit} P(\\text{complete}_i) = \\alpha + x_i^\\top\\beta + u_{\\text{player}(i)} + v_{\\text{team}(i)},
\\quad u \\sim N(0, \\sigma_{p}^2),\\; v \\sim N(0, \\sigma_{t}^2)$$

Numeric features are standardised on the training set, so coefficients are logit effects per one standard
deviation. Sampler: nutpie (NUTS), 4 chains × 1,000 draws (2,000 warm-up). The test comparison uses the
train-only fit; coefficients and the player ranking use the final fit on all passes.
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

$$\\text{beklenen değer} = P(\\text{başarı})\\cdot xT(\\text{bitiş})
- \\big(1 - P(\\text{başarı})\\big)\\cdot xT_{\\text{rakip}}(\\text{bitiş}) - xT(\\text{başlangıç})$$

Pastan önce top bizdeyken durumun değeri $xT(\\text{başlangıç})$. Pas tamamlanırsa $xT(\\text{bitiş})$'e geçiyoruz;
başarısız olursa bu değeri kaybediyoruz ve topu rakip o noktada alıyor ($-xT_{\\text{rakip}}$).
""",
        "en": """
### The value of a pass

$$\\text{expected value} = P(\\text{complete})\\cdot xT(\\text{end})
- \\big(1 - P(\\text{complete})\\big)\\cdot xT_{\\text{opp}}(\\text{end}) - xT(\\text{start})$$

Before the pass, our possession is worth $xT(\\text{start})$. A completed pass moves us to $xT(\\text{end})$; a failed
one loses that value and hands the opponent the ball at the end point ($-xT_{\\text{opp}}$).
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

- 360 çerçevesinde **hız yok**: rakibin pas yoluna doğru koştuğunu model bilmiyor. Bitiş noktasındaki alan kontrolü
  (`pc_end`) bu yüzden hızsız; Bölüm 3, Metrica verisinde bunun ne kadar bilgi kaybettirdiğini ölçüyor.
- Yalnız **kameranın gördüğü** oyuncular var; görünür alan büyüklüğü modelde bir değişken.
- Başarısız pasların bitiş noktası çoğunlukla hedeflenen alıcı, ama bir kısmında topun kesildiği yer olabilir;
  bu, modelin keskinliğini biraz abartabilir (yukarıdaki duyarlılık tablosu).
- Benzer şekilde taça ya da auta çıkan başarısız paslar kenar çizgisinde bitiyor (başarısızların %8'i, başarılıların
  %0,1'i çizgiye yarım yarda kadar yakın). Etkisi küçük: bu paslar çıkarılınca test AUC'si 0,950'den 0,947'ye iniyor.
- Model bitiş noktasını gördüğü için başarısız pasların beklenen değeri gerçekleşene biraz yaklaşıyor; `added_per_100`
  farkları bu yüzden olduğundan biraz küçük görünebilir.
- Oyuncu etkileri birkaç turnuvadan geliyor; az pas atan oyuncular ortalamaya doğru çekilir.
""",
        "en": """
### Limitations

- 360 frames have **no velocities**: the model cannot know an opponent is running into the passing lane. Pitch
  control at the end point (`pc_end`) is therefore velocity-free; Part 3 measures on Metrica data how much that costs.
- Only players **visible to the camera** are present; the visible area is itself a feature.
- The end point of a failed pass is usually the intended receiver, but for some passes it may be where the ball was
  intercepted; this can overstate the model's sharpness somewhat (see the sensitivity table above).
- Likewise, failed passes that go out of play end on the touchline or byline (8% of failures vs 0.1% of completions
  lie within half a yard of a line). The effect is small: excluding them moves the test AUC from 0.950 to 0.947.
- Because the model sees the end point, the expected value of a failed pass is pulled towards its realised value, so
  `added_per_100` differences are somewhat attenuated.
- Player effects come from a few tournaments; players with few passes are shrunk towards the average.
""",
    }),
]



def _after(marker: str, cell) -> None:
    for i, (kind, body) in enumerate(CELLS):
        if kind == "code" and marker in body:
            CELLS.insert(i + 1, cell)
            return
    raise KeyError(marker)


_after('for col in ["height", "body_part", "under_pressure"]', ("md", {
    "tr": "Yerden paslar %94 oranında isabet ederken yüksek toplarda bu oran %48'e iniyor. Baskı altındaki paslar %74, baskısızlar %86 isabetli.",
    "en": "Ground passes are completed 94% of the time, high balls 48%. Passes under pressure: 74%, without pressure: 86%.",
}))
_after("sens[k] = metrics", ("md", {
    "tr": """
Gradyan artırma her ölçüde lojistik regresyonu geçiyor (çapraz doğrulama log-kaybı 0,197'ye karşı 0,244).
Duyarlılık tablosu modelin bilgiyi nereden aldığını gösteriyor: yalnızca pasın başladığı yer ve türüyle AUC 0,85,
yalnızca pasın geometrisiyle (başlangıç, uzunluk, bitiş) 0,90, tüm özelliklerle 0,95. Bu yüksek değerin bir kısmı, başarısız pasların
bitiş noktasının bazen topun kesildiği yer olmasından gelebilir (bkz. Sınırlar).
""",
    "en": """
Gradient boosting beats logistic regression on every measure (cross-validated log loss 0.197 vs 0.244). The
sensitivity table shows where the signal comes from: start location and pass type alone give AUC 0.85, pass
geometry alone (start, length, end) 0.90, and all features 0.95. Part of this high value may come from the end point of a
failed pass sometimes being where the ball was intercepted (see Limitations).
""",
}))
_after('save(plots.calibration_plot(tables, LANG)', ("md", {
    "tr": """
Test kümesinde (33 maç, 28.157 pas) log-kayıp: gradyan artırma 0,194, Bayesçi model 0,242, lojistik 0,242, sabit
oran 0,426. Maç bazında bootstrap'a göre Bayesçi model ile lojistik arasında fark yok (0,0000 [−0,0009; +0,0009]):
oyuncu ve takım etkileri tahmine bir şey katmıyor, asıl bilgi pasın kendisinde ve rakiplerin konumunda. Bitiş
noktasındaki alan kontrolü (`pc_end`) eklenince test log-kaybı lojistikte 0,026 [0,022; 0,029], gradyan artırmada
0,022 [0,019; 0,024] düştü.

Kalibrasyon grafiğinde iki doğrusal model, düşük olasılıklı paslarda fazla kötümser: %5 dedikleri paslar aslında
yaklaşık %20 oranında isabet ediyor. Gradyan artırma ise köşegenin üstünde. Bu yüzden pasın değerini gradyan artırmanın
**maç dışı** tahminleriyle (her pas, kendi maçını görmemiş bir modelden) hesaplıyorum; oyuncu etkileri için Bayesçi
modeli kullanıyorum.
""",
    "en": """
On the test set (33 matches, 28,157 passes) log loss is 0.194 for gradient boosting, 0.242 for the Bayesian model,
0.242 for logistic regression and 0.426 for a constant rate. A match-level bootstrap finds no difference between the
Bayesian model and logistic regression (0.0000 [−0.0009, +0.0009]): player and team effects add nothing to
prediction; the information is in the pass itself and the opponents' positions. Adding pitch control at the end point
(`pc_end`) lowered the test log loss by 0.026 [0.022, 0.029] for logistic regression and 0.022 [0.019, 0.024] for
gradient boosting.

The calibration plot shows both linear models are too pessimistic about low-probability passes: passes they give 5%
are completed about 20% of the time. Gradient boosting sits on the diagonal. So I compute pass value with
gradient boosting's **out-of-fold** predictions (each pass scored by a model that never saw its match) and keep the
Bayesian model for player effects.
""",
}))
_after("save(plots.coef_forest(coef, LANG)", ("md", {
    "tr": """
Başlangıç x, bitiş x ve pas uzunluğu birbirine bağlı (bitiş x ≈ başlangıç x + ileriye giden uzunluk); bu yüzden tek
tek değil birlikte okunmalı: aynı yerden ileriye doğru uzayan pas daha riskli. Tek başına yorumlanabilenler: pas
çizgisine en yakın rakip uzaklaştıkça başarı belirgin artıyor; bitiş noktasını pası atan takım kontrol ediyorsa
(`pc_end`, standart sapma başına +0,93; en yakın rakibin uzaklığıyla aynı büyüklükte) başarı belirgin artıyor; yüksek ve alçak paslar yerden pasa göre çok daha
riskli; baskı ve pas yolundaki rakip olumsuz.
""",
    "en": """
Start x, end x and pass length are tied together (end x ≈ start x + forward length), so read them jointly: from the
same spot, a pass that travels further forward is riskier. The ones that stand on their own: completion rises
clearly as the nearest opponent moves away from the passing line and when the passing team controls the end point
(`pc_end`, +0.93 per SD, about as large as the nearest-opponent distance); high and low passes are much riskier than ground passes; pressure and opponents in the lane
hurt.
""",
}))
_after('save(plots.passer_forest(passers, top=20, lang=LANG)', ("md", {
    "tr": """
Oyuncu etkilerinin standart sapması yaklaşık 0,27 logit, takımınki 0,14: aynı koşullarda pas atan oyuncular arasındaki
fark, takımlar arasındakinin iki katı. En üstte Pedri, Rodri, Jorginho ve Xhaka var; hepsi oyunu derinden kuran orta
saha oyuncuları. Aralıklar geniş (çoğu 0,3 ile 0,9 arası) ve iç içe geçiyor: ilk 20'nin kendi içindeki sırası
güvenilir değil, ama hepsinin etkisi sıfırdan açıkça büyük.

`added_per_100`: oyuncunun 100 pasının gerçekleşen değeri ile beklenen değeri arasındaki fark (xT cinsinden).
""",
    "en": """
The standard deviation of player effects is about 0.27 logit, of team effects 0.14: players passing in the same
situation differ about twice as much as teams do. At the top are Pedri, Rodri, Jorginho and Xhaka, all deep-lying
playmakers. The intervals are wide (mostly 0.3 to 0.9) and overlap: the order within the top 20 is not reliable, but
every one of them is clearly above zero.

`added_per_100`: realised minus expected value per 100 passes, in xT.
""",
}))
_after('display(allp[allp.team == "Turkey"]', ("md", {
    "tr": """
Türkiye Euro 2024'te 5 maçta 1.894 pas attı; isabet oranı %85,1, modelin aynı paslar için beklentisi %85,5. Takım,
pasları beklenenden biraz kötü tamamladı ama fark küçük.

Oyuncu tablosu üç turnuvanın hepsini kapsıyor (en az 100 pas, `pct`: bu oyuncular arasındaki yüzdelik). Çağlar
Söyüncü üst %5'te, Arda Güler üst %9'da, Kaan Ayhan üst %20'de. Söyüncü'nün aralığı sıfırın hemen üstünde
(0,02 ile 0,71), diğer ikisininki sıfırı içeriyor. Hakan Çalhanoğlu ortada.
Aralıkların genişliği, birkaç yüz pasla oyuncular arasında kesin ayrım yapmanın zor olduğunu gösteriyor.
""",
    "en": """
Türkiye attempted 1,894 passes in 5 matches at Euro 2024, completing 85.1% against a model expectation of 85.5% for
the same passes: slightly worse than expected, but the gap is small.

The player table covers all three tournaments (at least 100 passes; `pct` is the percentile among those players).
Çağlar Söyüncü is in the top 5%, Arda Güler in the top 9% and Kaan Ayhan in the top 20%. Söyüncü's interval sits
just above zero (0.02 to 0.71); the other two include zero.
Hakan Çalhanoğlu sits in the middle. The width of the intervals shows how hard it is to separate players on a few
hundred passes.
""",
}))
_after("def frame_of(row):", ("md", {
    "tr": """
Üstte Türkiye'nin beklenen değeri en yüksek pası, altta en düşüğü. En düşük değerli pasın başarı olasılığı yüksek
ama top ceza sahasından geri çıkıyor: pas tamamlansa bile takım tehlikeli bir bölgeden daha az tehlikeli birine
geçiyor. Beklenen değer yalnızca risk değil, ilerleme de ölçüyor.
""",
    "en": """
Above, Türkiye's highest expected-value pass; below, the lowest. The lowest one is likely to be completed, but it
takes the ball back out of the box: even when it arrives, the team moves from a dangerous zone to a safer one.
Expected value measures progress, not just risk.
""",
}))
