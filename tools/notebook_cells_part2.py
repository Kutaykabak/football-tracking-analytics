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
- **Sansür:** oyun duran topla yeniden başlarsa (top oyun dışına çıktı ya da faul yapıldı), rakip şut atarsa ya da
  devre biterse; ve en geç **20 sn**'de. Duran top kaybeden takıma verilse bile (taç, aut, korner, serbest vuruş)
  kayıp sansürleniyor: top geri gelmiş olabilir ama pres onu açık oyunda geri almadı. Bu kararın etkisi aşağıdaki
  duyarlılık analizinde sınanıyor. Sansürlenen kayıp "geri kazanılmadı" değil, "bu süre boyunca açık oyunda geri
  kazanılmadı" demek.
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
- **Censoring:** play restarts from a set piece (the ball went out or there was a foul), the opponent shoots, or the
  half ends; and at **20 s** at the latest. Even when the set piece is awarded to the losing team (throw-in, goal
  kick, corner, free kick) the loss is censored: the ball may be back, but the press did not win it in open play. The
  sensitivity analysis below tests this choice. A censored loss means "not regained in open play during that time",
  not "never regained".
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

$\\gamma_t$ saniyeye göre değişen temel tehlike (rastgele yürüyüş öncülü), $x_i$ kaybın yeri, 360 çerçevesindeki
oyuncu sayıları, kaybedenin topun 10 yarda çevresindeki hızsız alan kontrolü (`pc_near`, Bölüm 3'teki modelle), skor
farkı ve dakika. Değişkenler standartlaştırıldı. $u$ takımın **pres etkisi** (yüksekse topu çabuk geri alıyor), $v$ topu kazanan
takımın **kaçış etkisi** (yüksekse rakibi topu çabuk geri alıyor, yani kazandığı topu tutamıyor). Yalnız 360 çerçevesi
olan kayıplar; 4 zincir, nutpie.
""",
        "en": """
### Discrete-time hazard model

I split every loss into seconds and model the probability that the ball is regained in a given second, if it has not
been regained yet (the hazard):

$$\\operatorname{logit} h_{it} = \\gamma_t + x_i^\\top\\beta + u_{\\text{loser}(i)} + v_{\\text{winner}(i)}$$

$\\gamma_t$ is the baseline hazard by second (random-walk prior), $x_i$ the loss location, the player counts in the
360 frame, the losing team's velocity-free pitch control within 10 yards of the ball (`pc_near`, from the Part 3
model), score difference and minute. Features are standardised. $u$ is a team's **press effect** (high = wins the ball back fast), $v$ the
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
sens = pd.read_csv("reports/tables/press_teams_sens.csv")
cmp = press.merge(sens, on="team", suffixes=("", "_sens"))
print("Spearman press:", round(cmp.mean_press.corr(cmp.mean_press_sens, method="spearman"), 3),
      "| escape:", round(cmp.mean_escape.corr(cmp.mean_escape_sens, method="spearman"), 3))
print("sens fit:", json.load(open("models/hazard_full_sens_diag.json")))
cmp["rank"] = cmp.mean_press.rank(ascending=False).astype(int)
cmp["rank_sens"] = cmp.mean_press_sens.rank(ascending=False).astype(int)
cmp.sort_values("rank")[["team", "rank", "rank_sens", "mean_press", "mean_press_sens"]].head(8)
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


def _after(marker: str, cell) -> None:
    for i, (kind, body) in enumerate(CELLS_PART2):
        if kind == "code" and marker in body:
            CELLS_PART2.insert(i + 1, cell)
            return
    raise KeyError(marker)


_after("s2.index.name", ("md", {
    "tr": """
Üç turnuvada 22.807 top kaybı var. %47'si 20 saniye içinde açık oyunda geri kazanılıyor, %24'ü ilk 5 saniyede. %47
ham bir oran: sansürlenen kayıpları "geri kazanılmadı" sayıyor. Sansürü hesaba katan Kaplan–Meier tahmini 20 saniyede
yaklaşık %60. Kayıpların dörtte biri duran topla sona eriyor (bu duran topların %41'i kaybeden takıma, %59'u kazanan
takıma veriliyor), %5'i rakibin şutuyla. Hızlı geri kazanma en çok 2022 Dünya
Kupası'nda (%26,5), en az Euro 2020'de (%21,3).
""",
    "en": """
There are 22,807 losses across the three tournaments. 47% are regained in open play within 20 seconds, 24% within
the first 5. The 47% is a crude share that counts censored losses as not regained; the Kaplan–Meier estimate, which
accounts for censoring, is about 60% at 20 seconds. A quarter of losses end in a set piece (41% of those set pieces are
awarded to the losing team, 59% to the winning team) and 5% in an opponent's shot. Fast regains are most common at the
2022 World Cup (26.5%) and least common at Euro 2020 (21.3%).
""",
}))
_after('save(plots.km_plot(curves, LANG)', ("md", {
    "tr": """
Ekvador kayıplarının %42'sini ilk 5 saniyede geri alıyor; Ukrayna %23, Türkiye %25 (genel ortalama %24). Ham eğriler
takımların topu nerede kaybettiğini ve kime kaybettiğini hesaba katmıyor; bunu aşağıdaki model yapıyor.
""",
    "en": """
Ecuador win back 42% of their losses within 5 seconds; Ukraine 23%, Türkiye 25% (overall 24%). Raw curves ignore where
and to whom a team loses the ball; the model below accounts for that.
""",
}))
_after('save(plots.regain_map(losses, LANG)', ("md", {
    "tr": """
Top en hızlı orta sahada geri kazanılıyor (%26–29). Kendi ceza sahası önünde ve rakip ceza sahasında oran %14–17'ye
iniyor: rakip ceza sahasında kaybedilen top çoğu zaman kaleciye ya da auta gidiyor ve başarı sayılmıyor.
""",
    "en": """
The ball is won back fastest in midfield (26–29%). In front of a team's own box and inside the opponent's box the rate
falls to 14–17%: a ball lost in the opponent's box usually goes to the keeper or out of play and does not count.
""",
}))
_after("cp = losses.groupby", ("md", {
    "tr": """
StatsBomb'un "counterpress" işareti olan kayıplarda 5 saniyede geri kazanma daha düşük (%18,8'e karşı %26,6). Bu,
karşı presin zararlı olduğu anlamına gelmiyor. İşaret bir baskı olayı gerektiriyor; top ikili mücadelede hemen geri
alındığında baskı olayı hiç kaydedilmeyebiliyor. İşaret "pres yapıldı"yı gösteriyor, "pres işe yaradı"yı değil.
""",
    "en": """
Losses with StatsBomb's "counterpress" flag are regained within 5 s less often (18.8% vs 26.6%). That does not mean
counter-pressing hurts. The flag needs a pressure event, and when the ball is won straight back in a duel no pressure
event may be recorded at all. The flag says a press happened, not that it worked.
""",
}))
_after('save(plots.hazard_baseline_plot(hz, LANG)', ("md", {
    "tr": """
Test kümesinde (33 maç) tam model, yalnız saniyeye bakan temel modelden daha iyi: log-kayıp farkı −0,0038
[−0,0050; −0,0027], AUC 0,67'ye karşı 0,63. Alan kontrolü eklenmeden önce fark −0,0023'tü. Kazanç yine küçük; topun ne
zaman geri kazanılacağı büyük ölçüde rastlantısal.

En güçlü etki, kaybedenin topun çevresindeki alan kontrolü (standart sapma başına +0,36 logit [0,33; 0,38]): kayıp
anında topun çevresini daha çok kontrol eden takım topu daha çabuk alıyor. Bu değişken girince kendi oyuncu sayısının
etkisi (önceden +0,24) sıfıra indi (−0,03 [−0,06; 0,00]); alan kontrolü aynı bilgiyi, oyuncuların topa uzaklığıyla
birlikte taşıyor. Alan kontrolü sabitken topun yakınında daha çok rakip olması geri kazanmayı hızlandırıyor (+0,14);
kalabalık bir bölgede top kolay el değiştiriyor olabilir. Kenara yakın kayıplar daha çabuk geri alınıyor (+0,13; taç
çizgisi bir savunmacı gibi çalışıyor), rakip kaleye yakın kayıplar da (+0,10). Önde olan takım biraz daha yavaş geri
alıyor (−0,03); dakikanın etkisi yok. Takım etkilerinin yayılımı: pres σ 0,15, kaçış σ 0,19.
""",
    "en": """
On the test set (33 matches) the full model beats a model that only knows the second: log-loss difference −0.0038
[−0.0050, −0.0027], AUC 0.67 vs 0.63. Before pitch control was added the difference was −0.0023. The gain is still
small; when a ball is won back is largely down to chance.

The strongest effect is the losing team's pitch control around the ball (+0.36 logit per SD [0.33, 0.38]): teams that
control more of the area around the ball at the moment of the loss win it back faster. With this feature in the
model, the effect of the number of own players near the ball (previously +0.24) drops to zero (−0.03 [−0.06, 0.00]):
pitch control carries the same information, together with how far those players are from the ball. Holding pitch
control fixed, more opponents near the ball means a faster regain (+0.14); the ball may change hands easily in a
crowded area. Losses near the touchline are regained faster (+0.13; the line works like an extra defender), and so
are losses nearer the opponent's goal (+0.10). A team that is ahead regains slightly more slowly (−0.03); the minute
has no effect. Spread of team effects: press σ 0.15, escape σ 0.19.
""",
}))
_after('save(plots.team_forest(press, "escape", LANG)', ("md", {
    "tr": """
Pres etkisinde başta Ekvador, İspanya, Arjantin ve Meksika var; 1.147 kayıpla İspanya'nın aralığı sıfırın açıkça
üstünde. En altta Ukrayna, Finlandiya, İsveç, Galler ve Rusya. Kaçış etkisinde düşük değer iyi: kazandığı topu en iyi
tutanlar İspanya (−0,35), Almanya (−0,34), İtalya (−0,31) ve Fransa (−0,26); en çok zorlananlar Uruguay, Slovenya,
İran ve Japonya. Alan kontrolü eklenince takım sıralaması neredeyse hiç değişmedi (eski modelle Spearman pres 0,99,
kaçış 0,99). İspanya iki listenin de başında: topu hem çabuk geri alıyor hem de geri verdirmiyor.
""",
    "en": """
Ecuador, Spain, Argentina and Mexico lead the press effect; with 1,147 losses Spain's interval is clearly above
zero. Ukraine, Finland, Sweden, Wales and Russia are at the bottom. For the escape effect lower is better: Spain
(−0.35), Germany (−0.34), Italy (−0.31) and France (−0.26) keep the ball they win best; Uruguay, Slovenia, Iran and
Japan struggle most. Adding pitch control barely changed the team ranking (Spearman with the earlier model: press
0.99, escape 0.99). Spain top both lists: they win the ball back quickly and rarely give it back.
""",
}))
_after('cmp["rank_sens"]', ("md", {
    "tr": """
**Duyarlılık.** Kaybeden takıma verilen duran topları (kayıpların yaklaşık %10'u) sansür yerine geri kazanma sayıp
modeli yeniden kurdum. Takım sıralaması neredeyse aynı kalıyor: pres etkileri arasında Spearman 0,98, kaçış etkileri
arasında 0,98. Bir takımın pres sırası ortalama 2, en fazla 6 basamak oynuyor; ilk dört aynı dört takım. Katsayılar
da benzer (alan kontrolü +0,33, kenar +0,15). Yani sonuçlar bu tanım kararına bağlı değil.
""",
    "en": """
**Sensitivity.** I refitted the model counting set pieces awarded to the losing team (about 10% of losses) as regains
instead of censoring them. The team ranking barely moves: Spearman 0.98 between the press effects and 0.98 between the
escape effects. A team's press rank shifts by 2 places at the median and 6 at most; the top four are the same four
teams. The coefficients are similar too (pitch control +0.33, touchline +0.15). The results do not hinge
on this definition.
""",
}))
_after('print(len(tur24)', ("md", {
    "tr": """
Türkiye pres etkisinde 48 takım arasında 36. (−0,05 [−0,16; +0,06]), kaçış etkisinde 21.; ikisinde de aralık sıfırı
içeriyor, yani ortalama bir takımdan ayırt edilemiyor. Euro 2024'te 340 kaybın %24,4'ünü 5 saniyede geri aldı;
turnuvanın geri kalanı %24,6.

### Sınırlar

- Sansürün bağımsız olduğu varsayılıyor; oysa topun auta gitmesi ya da rakibin şut atması rastgele değil.
- Millî takım kadroları turnuvalar arasında değişiyor; takım etkisi üç turnuvanın ortalaması.
- 360 çerçevesi olmayan %10'luk kayıp modelde yok (Kaplan–Meier ve 5 saniye oranlarında var).
- 360 çerçevesinde hız yok, bu yüzden alan kontrolü hızsız. Bölüm 3'te Metrica verisinde hızlı kontrolün kayıptan
  sonra nasıl değiştiği gösteriliyor, ama 360'ta bu değişim ölçülemiyor.
""",
    "en": """
Türkiye rank 36th of 48 for the press effect (−0.05 [−0.16, +0.06]) and 21st for escape; both intervals include zero,
so Türkiye cannot be told apart from an average team. At Euro 2024 they won back 24.4% of 340 losses within 5 seconds;
the rest of the tournament managed 24.6%.

### Limitations

- Censoring is assumed independent, but the ball going out or the opponent shooting is not random.
- National squads change between tournaments; a team effect is an average over three tournaments.
- The 10% of losses without a 360 frame are not in the model (they are in the Kaplan–Meier curves and 5 s rates).
- 360 frames have no velocities, so pitch control here is velocity-free. Part 3 shows on Metrica data how
  velocity-aware control changes after a loss, but that change cannot be measured in 360.
""",
}))
