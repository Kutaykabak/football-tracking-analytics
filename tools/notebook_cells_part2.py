"""Bölüm 2 (pres) hücreleri. ("md", {"tr": ..., "en": ...}) ya da ("code", "...")."""

CELLS_PART2 = [
    ("md", {
        "tr": """
## Bölüm 2 — Top kaybından sonra pres

Bir takım topu kaybettiğinde ne kadar çabuk geri alıyor? Bunu sağkalım analiziyle inceliyorum: "olay" topun geri
kazanılması, "süre" kayıptan o ana kadar geçen saniye.

**Tanımlar.** Topun kimde olduğunu olaylardan izliyorum (pas, top sürme, top alma, top kazanma, başarılı araya
girme, kalecinin topu tutması). StatsBomb'un kendi "possession" alanını kullanmıyorum: rakibin kısa süreli
kontrolünü yeni bir sahiplik saymadığı için en hızlı geri kazanmaları, yani karşı presin kendisini gizliyor (20 maçlık
örnekte top değişimlerinin %39'u aynı possession içinde kalıyordu).

- **Kayıp:** kontrol aynı devrede rakibe geçiyor; rakibin ilk teması duran top değil, kaybeden takımın son teması şut değil.
- **Geri kazanma (olay):** kaybeden takımın topu yeniden kontrol etmesi.
- **Sansür:** top oyundan çıkıp duran topla devam ederse, rakip şut atarsa ya da devre biterse; ve en geç **20 sn**'de.
  Sansürlenen kayıp "geri kazanılmadı" demek değil, "bu süre boyunca geri kazanılmadı" demek.
- **5 saniyede geri kazanma:** olay var ve süre ≤ 5 sn; duran topa dönen kayıp başarı sayılmıyor.
""",
        "en": """
## Part 2 — Pressing after losing the ball

When a team loses the ball, how quickly does it win it back? I treat this as a survival problem: the "event" is
regaining the ball, the "time" is the seconds since the loss.

**Definitions.** I track who controls the ball from the events (passes, carries, receipts, recoveries, successful
interceptions, keeper catches). I do not use StatsBomb's own "possession" field: it does not open a new possession for
brief opponent control, so it hides the fastest regains, which is exactly what counter-pressing is (in a 20-match
sample 39% of changes of control stayed inside one possession).

- **Loss:** control passes to the opponent within the same half; the opponent's first touch is not a set piece and
  the losing team's last touch was not a shot.
- **Regain (event):** the losing team controls the ball again.
- **Censoring:** the ball goes out and play restarts from a set piece, the opponent shoots, or the half ends; and at
  **20 s** at the latest. A censored loss means "not regained during that time", not "never regained".
- **Regained within 5 s:** an event within 5 s; a loss that ends in a set piece does not count as a success.
""",
    }),
    ("code", """
from src.futbol.survival import HAZARD_FEATURES, kaplan_meier, regain_within, team_table

losses = pd.read_parquet("data/processed/losses.parquet")
losses["tournament"] = losses.match_id.map(tournament)
T2 = {"tr": {"losses": "Kayıp", "regain": "Geri kazanma", "r5": "5 sn içinde", "frame": "360 çerçevesi"},
      "en": {"losses": "Losses", "regain": "Regained", "r5": "Within 5 s", "frame": "360 frame"}}[LANG]
s2 = losses.groupby("tournament").agg(**{T["matches"]: ("match_id", "nunique"), T2["losses"]: ("event", "size"),
                                         T2["regain"]: ("event", "mean"), T2["frame"]: ("has_frame", "mean")})
s2[T2["r5"]] = losses.groupby("tournament").apply(regain_within, include_groups=False)
s2.loc[T["total"]] = [losses.match_id.nunique(), len(losses), losses.event.mean(), losses.has_frame.mean(),
                      regain_within(losses)]
s2.index.name = T["tournament"]
display(s2)
losses.censor.value_counts(normalize=True).rename("share")
"""),
    ("code", """
press = pd.read_csv("reports/tables/press_teams.csv")
grid = np.linspace(0, 20, 201)


def km_curve(d):
    return grid, 1 - kaplan_meier(d["T"].to_numpy(), d["event"].to_numpy(), grid)


pick = [press.team.iloc[0], press.team.iloc[-1], "Turkey"]
curves = {"all": km_curve(losses)}
for tm in pick:
    curves[tm] = km_curve(losses[losses.team == tm])
save(plots.km_plot(curves, LANG), "08_km.png")
pd.DataFrame({tm: [1 - kaplan_meier(losses[losses.team == tm]["T"].to_numpy(),
                                    losses[losses.team == tm]["event"].to_numpy(), np.array([5.0, 10.0]))[i]
                   for i in range(2)] for tm in pick}, index=["5 s", "10 s"]).round(3)
"""),
    ("code", """
save(plots.regain_map(losses, LANG), "09_regain_map.png");
"""),
    ("code", """
cp = losses.groupby("counterpress").apply(lambda d: pd.Series({"n": len(d), "regain5": regain_within(d)}),
                                          include_groups=False)
cp
"""),
    ("md", {
        "tr": """
### Ayrık zamanlı tehlike modeli

Her kaybı saniyelere bölüp, o saniyeye kadar geri kazanılmamışsa o saniyede geri kazanılma olasılığını
(tehlike) modelliyorum:

$$\\operatorname{logit} h_{it} = \\gamma_t + x_i^\\top\\beta + u_{\\text{kaybeden}(i)} + v_{\\text{kazanan}(i)}$$

$\\gamma_t$ saniyeye göre değişen temel tehlike (rastgele yürüyüş öncülü), $x_i$ kaybın yeri ve 360 çerçevesindeki
oyuncu sayıları, skor farkı, dakika. $u$ takımın **pres etkisi** (yüksekse topu çabuk geri alıyor), $v$ topu kazanan
takımın **kaçış etkisi** (yüksekse rakibi topu çabuk geri alıyor, yani kazandığı topu tutamıyor). Yalnız 360 çerçevesi
olan kayıplar; 4 zincir, nutpie.
""",
        "en": """
### Discrete-time hazard model

I split every loss into seconds and model the probability that the ball is regained in a given second, if it has not
been regained yet (the hazard):

$$\\operatorname{logit} h_{it} = \\gamma_t + x_i^\\top\\beta + u_{\\text{loser}(i)} + v_{\\text{winner}(i)}$$

$\\gamma_t$ is the baseline hazard by second (random-walk prior), $x_i$ the loss location, the player counts in the
360 frame, score difference and minute. $u$ is a team's **press effect** (high = wins the ball back fast), $v$ the
**escape effect** of the team that won the ball (high = its opponent wins the ball back fast, i.e. it cannot keep the
ball it won). Losses with a 360 frame only; 4 chains, nutpie.
""",
    }),
    ("code", """
hz = az.from_netcdf("models/hazard_full.nc")
print("test fit:", json.load(open("models/hazard_diag.json")))
print("final fit:", json.load(open("models/hazard_full_diag.json")))
display(pd.read_csv("models/hazard_test.csv", keep_default_na=False, na_values=[""]))
b = hz["posterior"]["beta"].values.reshape(-1, len(HAZARD_FEATURES))
display(pd.DataFrame({"feature": HAZARD_FEATURES, "mean": b.mean(0), "q05": np.quantile(b, .05, 0),
                      "q95": np.quantile(b, .95, 0)}))
for s in ["sigma_press", "sigma_escape"]:
    print(s, round(float(hz["posterior"][s].mean()), 3))
save(plots.hazard_baseline_plot(hz, LANG), "10_hazard_baseline.png");
"""),
    ("code", """
save(plots.team_forest(press, "press", LANG), "11_press_teams.png")
save(plots.team_forest(press, "escape", LANG), "12_escape_teams.png");
"""),
    ("code", """
press["rank_press"] = press.mean_press.rank(ascending=False).astype(int)
press["rank_escape"] = press.mean_escape.rank(ascending=True).astype(int)
display(press[press.team == "Turkey"].round(3))
e24 = [m for m, t in tournament.items() if t == "UEFA Euro 2024"]
tur24 = losses[(losses.team == "Turkey") & losses.match_id.isin(e24)]
oth24 = losses[(losses.team != "Turkey") & losses.match_id.isin(e24)]
print(len(tur24), round(regain_within(tur24), 3), "| Euro 2024 others:", round(regain_within(oth24), 3))
"""),
]
