"""Bölüm 3 (alan kontrolü) hücreleri. ("md", {"tr": ..., "en": ...}) ya da ("code", "...")."""

CELLS_PART3 = [
    ("md", {
        "tr": """
## Bölüm 3 — Alan kontrolü

Sahanın bir noktasına top gönderilse onu hangi takım alır? Spearman'ın (2018) olasılıksal alan kontrolü modelini
kendim yazdım (Friends of Tracking anlatımı yalnız referans). Her oyuncu için o noktaya varış süresi

$$\\tau_j = t_{\\text{tepki}} + \\frac{\\lVert (x_j + v_j\\, t_{\\text{tepki}}) - \\text{hedef} \\rVert}{v_{\\max}}$$

ve top hedefe vardıktan sonra oyuncunun topu kontrol etme hızı
$\\frac{dP_j}{dT} = (1 - \\sum_k P_k)\\, f_j(T)\\, \\lambda_j$, burada $f_j$ varış süresinin belirsizliğini taşıyan
lojistik bir eğri. Sabitler makaledeki gibi: tepki süresi 0,7 s, azami hız 5 m/s, σ = 0,45 s, λ = 4,3 /s (kalecide 3
katı), top hızı 15 m/s. Sonuç, her nokta için topa sahip takımın kontrol olasılığı.

Bu bölümün sorusu şu: StatsBomb 360 verisinde oyuncuların **hızı yok** ve yalnız **kameranın gördüğü alan** var.
Bu iki eksik ne kadar bilgi kaybettiriyor? Bunu her karede tüm oyuncuların konumu bulunan Metrica Sports örnek
verisiyle (3 maç, saniyede 25 kare, takımlar anonim) ölçüyorum.
""",
        "en": """
## Part 3 — Pitch control

If the ball were played to a point on the pitch, which team would get it? I wrote my own version of Spearman's (2018)
probabilistic pitch control model (the Friends of Tracking walkthrough was only a reference). Each player's time to
reach a point is

$$\\tau_j = t_{\\text{react}} + \\frac{\\lVert (x_j + v_j\\, t_{\\text{react}}) - \\text{target} \\rVert}{v_{\\max}}$$

and once the ball arrives a player gains control at rate $\\frac{dP_j}{dT} = (1 - \\sum_k P_k)\\, f_j(T)\\, \\lambda_j$,
where $f_j$ is a logistic curve carrying the uncertainty in arrival time. The constants follow the paper: reaction
time 0.7 s, top speed 5 m/s, σ = 0.45 s, λ = 4.3 /s (three times that for goalkeepers), ball speed 15 m/s. The output
is, for every point, the probability that the team in possession controls it.

The question of this part: StatsBomb 360 data has **no player velocities** and only the **area the camera sees**. How
much information do those two gaps cost? I measure it on the Metrica Sports sample data (3 matches, 25 frames per
second, anonymous teams), where every player's position is known in every frame.
""",
    }),
    ("code", """
from src.futbol.kinematics import add_velocities, goalkeepers
from src.futbol.metrica import load_game

mp = pd.read_parquet("data/processed/metrica_passes.parquet")
mp["gap"] = mp.pc_vel - mp.pc_novel
ex = mp[mp.success == 1].sort_values("gap", ascending=False).iloc[0]
tr3, _ = load_game(int(ex.match))
tr3 = add_velocities(tr3)
k3 = goalkeepers(tr3)
print(ex[["match", "frame", "team", "pc_vel", "pc_novel"]].to_dict())
save(plots.pitch_control_map(tr3, int(ex.frame), k3, ex.team, LANG, velocities=True), "13_pitch_control.png")
save(plots.pitch_control_map(tr3, int(ex.frame), k3, ex.team, LANG, velocities=False), "13b_pitch_control_novel.png");
"""),
    ("md", {
        "tr": """
Aynı an, iki sürüm: iki sürümün en çok ayrıştığı başarılı pas. Mavi bölgeleri topa sahip takım, kırmızıları rakip
kontrol ediyor; oklar oyuncuların bir saniyede gideceği yer. Bu pasın bitiş noktası hızlarla %92, hızsız %27
olasılıkla topa sahip takımın. Hızlı model oyuncuların o anda nereye gittiğini hesaba katıyor; hızsız model yalnız
anlık konumlara bakıyor.
""",
        "en": """
The same moment, two versions: the completed pass on which the two versions disagree most. Blue areas belong to
the team in possession, red to the opponent; arrows show where each player will be one second later. With velocities
the end point of this pass belongs to the team in possession with probability 92%, without them 27%. The velocity
model accounts for where the players are heading; the velocity-free model only sees where they stand.
""",
    }),
    ("md", {
        "tr": """
### Hız ve görünür alan ne kadar bilgi kaybettiriyor?

**Pas denemesi.** Metrica'da `PASS` satırı başarılı pas; bitiş noktası olan, kesilmiş ya da araya girilmiş
`BALL LOST` satırı başarısız pas. Uzaklaştırma, top kaptırma (THEFT) ve ofsayt dışarıda; duran top pasları da
(Bölüm 1 gibi yalnız açık oyun). Ofsayttaki hücumcular modelden çıkarılıyor.

**Üç sürüm**, pasın başladığı karede, pasın bitiş noktasında: (1) gerçek hızlarla, (2) hızlar sıfır, (3) hızlar sıfır
ve yalnız 360'ın görünür alanını taklit eden pencere içindeki oyuncular. Pencere, topun çevresinde tam genişlikte bir
dikdörtgen; eni, StatsBomb'daki 68.166 görünür alan çokgeninin x açıklığının medyanı (43,9 m).

**Karşılaştırma.** Her sürüm için `başarı ~ logit(kontrol)` lojistik regresyonu, maç dışı tahminle (her maç bir kat).
Farkların %95 aralığı, aynı sahiplikteki pasları birlikte yeniden örnekleyen eşleşmiş bootstrap'ten.
""",
        "en": """
### How much information do velocity and the visible area cost?

**Pass attempts.** In Metrica a `PASS` row is a completed pass; a `BALL LOST` row with an end point that was
intercepted or cut out is a failed pass. Clearances, dispossessions (THEFT) and offsides are left out, and so are set
piece passes (open play only, as in Part 1). Attackers in an offside position are removed from the model.

**Three versions**, at the frame the pass starts, at the pass end point: (1) with real velocities, (2) with velocities
set to zero, (3) with zero velocities and only the players inside a window that mimics the 360 visible area. The
window is a full-width rectangle around the ball whose length is the median x extent of 68,166 StatsBomb visible-area
polygons (43.9 m).

**Comparison.** For each version a logistic regression `success ~ logit(control)`, predicted out of match (each match
one fold). The 95% intervals of the differences come from a paired bootstrap that resamples passes of the same
possession together.
""",
    }),
    ("code", """
print(mp.groupby("match").agg(n=("success", "size"), success=("success", "mean")).round(3).to_dict("index"))
print(json.load(open("reports/tables/visible_extent.json")))
pcc = pd.read_csv("reports/tables/pc_comparison.csv")
display(pcc.round(4))
save(plots.pc_comparison_plot(pcc, LANG), "14_pc_comparison.png");
"""),
    ("md", {
        "tr": """
3.290 pas denemesi (%82'si başarılı). Alan kontrolü tek başına pas başarısını çok iyi ayırıyor: maç dışı log-kayıp
sabit oranla 0,472, hızlarla 0,211 (AUC 0,96). Bu yüksek ayırma gücünün bir kısmı Bölüm 1'deki sızıntıdan geliyor:
başarısız pasın bitiş noktası, rakibin topu kestiği yer.

Asıl soru farklar: **hızı bilmemek** log-kaybı 0,041 artırıyor [0,032; 0,051]; **360 penceresi** buna 0,041 daha
ekliyor [0,023; 0,057]; ikisi birlikte 0,082 [0,062; 0,102]. Yani 360'taki hızsız alan kontrolü, hızlı ve tam
sürümün kazandırdığının (0,472 → 0,211) yaklaşık üçte birini kaybediyor ama hâlâ sabit orandan çok daha iyi
(0,293). İki eksiğin bedeli aşağı yukarı aynı.
""",
        "en": """
3,290 pass attempts (82% completed). Pitch control on its own separates completed from failed passes very well:
out-of-match log-loss is 0.472 for the constant rate and 0.211 with velocities (AUC 0.96). Part of that comes from the
same leak as in Part 1: a failed pass ends where the opponent cut it out.

The real question is the differences: **not knowing velocity** raises the log-loss by 0.041 [0.032, 0.051]; the
**360 window** adds another 0.041 [0.023, 0.057]; both together 0.082 [0.062, 0.102]. So velocity-free pitch control on
360 data loses about a third of what the full version gains (0.472 → 0.211), but it is still far better than the
constant rate (0.293). The two gaps cost about the same.
""",
    }),
    ("md", {
        "tr": """
### Kayıptan sonra pres: alan nasıl geri alınıyor?

Bölüm 2'de 360'ta her kayıp için tek bir an vardı. Metrica'da kaybın ardından ne olduğunu saniye saniye izleyebiliyorum.
Kayıp anı, `BALL LOST`'tan sonra rakibin ilk `RECOVERY` karesi. Ölçü: kaybeden takımın, topun 10 yarda çevresindeki
ortalama kontrolünün (hızlarla) 2 saniyede değişimi. İlk 2 saniyede geri kazanılan kayıplarda kontrol, top geri
geldiği için zaten artar; bu yüzden ayrıca yalnız 2–5 saniye arasında geri kazanılanlara bakıyorum.
""",
        "en": """
### Pressing after a loss: how is space won back?

In Part 2 the 360 data gave a single moment per loss. In Metrica I can follow what happens after the loss second by
second. The moment of the loss is the opponent's first `RECOVERY` frame after a `BALL LOST`. The measure: the change
over 2 seconds in the losing team's average control (with velocities) within 10 yards of the ball. When the ball is
won back inside those 2 seconds, control rises simply because the ball came back, so I also look only at losses won
back between 2 and 5 seconds.
""",
    }),
    ("code", """
from src.futbol.pc_press import metrica_losses

mpress = pd.read_csv("reports/tables/metrica_press.csv")
display(mpress.round(3))
exl = json.load(open("reports/tables/metrica_press_example.json"))
print(exl)
trp, _ = load_game(exl["match"])
trp = add_velocities(trp)
save(plots.press_example_plot(trp, pd.Series(exl), goalkeepers(trp), LANG), "15_press_example.png");
"""),
    ("md", {
        "tr": """
652 kayıptan 578'inde ölçüm yapılabildi. Topu 5 saniye içinde geri alan takımlar ilk 2 saniyede topun çevresindeki
kontrolünü ortalama 0,077 artırıyor [0,058; 0,096]; geri alamayanlarda artış 0,025 [0,008; 0,043]. Topu ancak 2–5
saniye arasında geri alanlarda da artış 0,091 [0,066; 0,118]: alan, top geri gelmeden önce kapanıyor. Bu bir gösterim,
çıkarım değil (3 maç, anonim takımlar), ama Bölüm 2'deki "topun yakınında daha çok oyuncu" bulgusuyla aynı yönde.

Örnek, 2–5 saniyede geri kazanılan kayıplar içinde artışın en büyük olduğu kayıp: kaybeden takımın topun çevresindeki
kontrolü iki saniyede 0,67 artıyor ve top 2,04 saniyede geri geliyor.
""",
        "en": """
652 losses, 578 of them measurable. Teams that win the ball back within 5 seconds raise their control around the ball
by 0.077 on average in the first 2 seconds [0.058, 0.096]; teams that do not, by 0.025 [0.008, 0.043]. Teams that only
win it back between 2 and 5 seconds also gain 0.091 [0.066, 0.118]: the space closes before the ball comes back. This
is an illustration, not inference (3 matches, anonymous teams), but it points the same way as Part 2's finding about
players near the ball.

The example is the loss with the largest rise among those won back between 2 and 5 seconds: the losing team's
control around the ball rises by 0.67 within two seconds, and the ball comes back at 2.04 s.
""",
    }),
    ("md", {
        "tr": """
### Bölüm 1 ve 2'ye ekleme

Hızsız alan kontrolü 360 çerçevelerinden iki değişken olarak modellere girdi:

- **`pc_end`** (Bölüm 1): pasın bitiş noktasında pası atan takımın kontrolü; görünen oyuncular, ofsayt kuralıyla.
- **`pc_near`** (Bölüm 2): topun 10 yarda çevresinde kaybeden takımın ortalama kontrolü.
""",
        "en": """
### Feeding Parts 1 and 2

Velocity-free pitch control from the 360 frames entered the models as two variables:

- **`pc_end`** (Part 1): the passing team's control at the pass end point; visible players, with the offside rule.
- **`pc_near`** (Part 2): the losing team's average control within 10 yards of the ball.
""",
    }),
    ("code", """
display(pd.read_csv("models/baselines_pc.csv").round(4))
bfull = az.from_netcdf("models/bayes_pass_full.nc")
cb = coef_table(bfull, NUMERIC + BINARY)
display(cb[cb.name == "pc_end"].round(3))
hzb = az.from_netcdf("models/hazard_full.nc")["posterior"]["beta"].values.reshape(-1, len(HAZARD_FEATURES))
i = HAZARD_FEATURES.index("pc_near")
print("pc_near", round(hzb[:, i].mean(), 3), np.quantile(hzb[:, i], [.05, .95]).round(3))
"""),
    ("md", {
        "tr": """
`pc_end`, Bölüm 1'de test log-kaybını lojistik regresyonda 0,026 [0,022; 0,029], gradyan artırmada 0,022 [0,019; 0,024]
düşürdü; Bayesçi modeldeki katsayısı (standart sapma başına +0,93) pas çizgisine en yakın rakibin uzaklığıyla (+0,87)
aynı büyüklükte. `pc_near`, Bölüm
2'nin en güçlü değişkeni oldu (+0,36 [0,33; 0,38]) ve kendi oyuncu sayısının etkisini sıfıra indirdi; temel modele
karşı test farkı −0,0023'ten −0,0038'e çıktı. Sıralamalar pek değişmedi: oyuncu etkileri eski modelle Spearman 0,96,
takımların pres etkileri 0,99.

### Sınırlar

- Modellere giren kontrol **hızsız**: 360'ta hız yok. Metrica'da bunun bedeli log-kayıpta 0,041.
- Görünür alan taklidi kaba: gerçek çokgen yerine tam genişlikte bir dikdörtgen, eni tek bir medyan.
- Başarısız pasın bitiş noktası çoğu zaman topun kesildiği yer; bu, ayırma gücünü olduğundan iyi gösteriyor. Sürümler
  arasındaki farklar bundan daha az etkilenir.
- Metrica yalnız 3 maç ve takımlar anonim; sonuçlar bir ölçü verir, genelleme değil. Kayıp tanımı Metrica'nın olay
  etiketlerine dayanıyor, Bölüm 2'deki tanımla birebir aynı değil.
- Model sabitleri makaleden alındı, bu veriye uydurulmadı.
""",
        "en": """
In Part 1, `pc_end` lowered the test log loss by 0.026 [0.022, 0.029] for logistic regression and 0.022 [0.019, 0.024]
for gradient boosting; in the Bayesian model its coefficient (+0.93 per SD) is about as large as that of the nearest
opponent's distance to the passing line (+0.87). In Part 2,
`pc_near` became the strongest feature (+0.36 [0.33, 0.38]) and pushed the effect of the number of own players near
the ball to zero; the test difference against the baseline grew from −0.0023 to −0.0038. The rankings hardly moved:
Spearman 0.96 for player effects against the earlier model, 0.99 for the teams' press effects.

### Limitations

- The control that enters the models is computed **without velocities**: 360 has none. On Metrica that costs 0.041
  in log loss.
- The visible-area mimic is crude: a full-width rectangle with a single median length instead of the real polygon.
- A failed pass often ends where it was cut out, which flatters the separation; the differences between versions are
  less affected.
- Metrica is only 3 matches with anonymous teams, so the results give a measurement, not a generalisation. The loss
  definition relies on Metrica's event labels and is not identical to Part 2's.
- The model constants come from the paper and were not fitted to these data.
""",
    }),
]
