"""Bölüm 4 (görüntü hattı ve hata yayılımı) hücreleri. ("md", {"tr": ..., "en": ...}) ya da ("code", "...").

Kural: yayın karelerinden hiçbir şey gösterilmez; yalnız tablolar ve kendi çizdiğimiz kuşbakışı şemalar.
"""

CELLS_PART4 = [
    ("md", {
        "tr": """
## Bölüm 4 — Yayın görüntüsünden konum ve hatanın modele yayılması

360 verisindeki oyuncu konumları da bir yayın görüntüsünden çıkarılıyor. Bu bölümün sorusu şu: kendi kurduğum hafif
bir hat yayın görüntüsünden oyuncuları kuşbakışı koordinata ne kadar doğru taşıyor, ve bu hata Bölüm 1'deki pas
modelinin tahminlerine ve oyuncu sıralamasına ne kadar yansıyor?

**Veri.** SoccerNet-GSR (Game State Reconstruction) 2025: 30 saniyelik yayın klipleri, saniyede 25 kare, her karede
oyuncu kutuları, oyuncuların sahadaki gerçek konumu (metre), takımı, rolü ve saha çizgisi etiketleri. Bölümler
eğitim 57, doğrulama 58, test 49 klip; klipler 9 maçtan (her bölümde 3 ayrı maç, SoccerNet maç numaraları eğitim 4, 6, 9; doğrulama 2, 3, 5; test 7, 8, 11). Eğitim ve doğrulamadan her 10. kareyi, testten her 5. kareyi kullandım
(15.975 kare). Kareler yayın görüntüsü olduğu için ne depoda ne bu not defterinde yer alıyor; aşağıda yalnız sayılar
ve kendi çizdiğim şemalar var.

**Hat.**
1. Oyuncu tespiti: YOLO11n, GSR eğitim kareleriyle ince ayar (oyuncu, kaleci, hakem). Karşılaştırma için hazır COCO
   modeli (yalnız "kişi" sınıfı).
2. Kalibrasyon: saha çizgisi etiketlerinden 24 anahtar nokta (çizgi kesişimleri ve orta yuvarlak) çıkarıp YOLO11n-pose
   eğittim; görüntüdeki anahtar noktalardan RANSAC'lı DLT ile görüntü → saha homografisi. Kurulamazsa klipte son
   geçerli homografi en fazla 2 sn taşınıyor; o da yoksa kare "kalibrasyon başarısız".
3. Konum: kutunun alt ortası (ayak noktası) homografiyle sahaya.
4. Takım: gövde bölgesinin çim olmayan piksellerinin Lab rengi, klip başına k-ortalamalar (k = 2).

**Hata bütçesi.** Hatanın ne kadarının kalibrasyondan, ne kadarının tespitten geldiğini ayırmak için üç senaryo:
(A) kusursuz kalibrasyon (o karedeki gerçek konumlardan kurulan homografi) + bizim tespitler; (B) tam hat;
(C) gerçek kutular + bizim kalibrasyon. Eşleştirme görüntüde kutular arasında (IoU ≥ 0,5). Eşikler doğrulamada
seçildi, test bir kez ölçüldü; aralıklar klip kümeli bootstrap'ten (%95).
""",
        "en": """
## Part 4 — Positions from broadcast video and how their error propagates

The player positions in 360 data are themselves extracted from broadcast video. The question of this part: how
accurately does a light pipeline of my own move players from broadcast video to a bird's-eye view, and how much of
that error reaches the predictions and player ranking of the Part 1 pass model?

**Data.** SoccerNet-GSR (Game State Reconstruction) 2025: 30-second broadcast clips at 25 frames per second, with
player boxes, the players' true pitch positions (metres), team, role and pitch-line labels in every frame. Splits:
57 training, 58 validation and 49 test clips; the clips come from 9 matches (3 different matches per split, SoccerNet game ids 4, 6, 9 for training; 2, 3, 5 for validation; 7, 8, 11 for test). I used every 10th frame of training and validation and every 5th
frame of test (15,975 frames). The frames are broadcast footage, so they are neither in the repository nor in this
notebook; below there are only numbers and diagrams I drew myself.

**Pipeline.**
1. Player detection: YOLO11n fine-tuned on GSR training frames (player, goalkeeper, referee). For comparison, the
   off-the-shelf COCO model ("person" class only).
2. Calibration: 24 keypoints (line intersections and the centre circle) derived from the pitch-line labels, a
   YOLO11n-pose model trained on them, and an image → pitch homography from the detected keypoints by RANSAC DLT.
   If none can be built, the clip's last valid homography is carried for up to 2 s; otherwise the frame counts as a
   calibration failure.
3. Position: the bottom centre of the box (the foot point) mapped onto the pitch.
4. Team: Lab colour of the non-grass pixels of the torso, k-means per clip (k = 2).

**Error budget.** To separate calibration error from detection error, three scenarios: (A) perfect calibration
(homography from the true positions in that frame) + our detections; (B) the full pipeline; (C) true boxes + our
calibration. Matching is between boxes in the image (IoU ≥ 0.5). Thresholds were chosen on validation and test was
measured once; intervals from a clip-clustered bootstrap (95%).
""",
    }),
    ("code", """
from src.futbol.noise import NoiseModel, corrupt_frame

sel = json.load(open("reports/tables/cv_selection.json"))
print({k: sel[k] for k in ("thr_ft", "thr_coco", "kp_conf_min", "smooth", "median_track_raw", "median_track_smooth")})
summ = pd.read_csv("reports/tables/cv_summary.csv")
display(summ.pivot(index="metric", columns="scenario", values="value").round(3))
errs = pd.concat([pd.read_parquet(f"data/processed/cv_errors_{s}.parquet") for s in ("A", "B")], ignore_index=True)
save(plots.cv_error_hist(errs, LANG), "16_cv_error.png")
save(plots.cv_budget(summ, LANG), "18_cv_budget.png");
"""),
    ("md", {
        "tr": """
Testte (49 klip, 7.350 kare) kalibrasyon kusursuzken (A) eşleşen oyuncuların medyan konum hatası 0,20 m [0,19; 0,21],
oyuncuların %6,9'u kaçırılıyor, takım %1,6 oranında yanlış: tespit ve ayak noktası sorun değil. Tam hatta (B) medyan
hata 1,78 m [1,43; 2,29], ortalama 3,6 m ve en kötü %10'da 9 m'nin üzerinde; karelerin %33'ünde kalibrasyon hiç
kurulamıyor, bu yüzden oyuncuların %39'u kaçırılıyor. Gerçek kutularla bile (C) hata aynı (1,71 m): hatanın neredeyse
tamamı kalibrasyondan geliyor.

Hazır COCO modeli konumda aynı ama daha çok oyuncu kaçırıyor (%11,2'ye karşı %6,9), daha çok yanlış pozitif veriyor
(%17'ye karşı %10) ve hakemleri oyuncu sayıyor. Doğrulamada ise tersi görülmüştü (ince ayarlı modelin yakalama oranı
0,80, COCO'nunki 0,88; testte 0,93 ve 0,89): ince ayarlı modelin başarısı kliplere göre dalgalanıyor. Doğrulamada iz
yumuşatma hatayı artırdığı için (1,43 m → 1,82 m) kullanılmadı.
""",
        "en": """
On test (49 clips, 7,350 frames), with perfect calibration (A) the median position error of matched players is
0.20 m [0.19, 0.21], 6.9% of players are missed and 1.6% get the wrong team: detection and the foot point are not the
problem. In the full pipeline (B) the median error is 1.78 m [1.43, 2.29], the mean 3.6 m and the worst 10% above
9 m; calibration fails outright in 33% of frames, so 39% of players are missed. Even with the true boxes (C) the
error is the same (1.71 m): nearly all of it comes from calibration.

The off-the-shelf COCO model is as accurate in position but misses more players (11.2% vs 6.9%), gives more false
positives (17% vs 10%) and counts referees as players. On validation the opposite had shown (recall 0.80 for the
fine-tuned model and 0.88 for COCO; on test 0.93 and 0.89): the fine-tuned model's performance varies between clips.
Track smoothing increased the error on validation (1.43 m → 1.82 m), so it was not used.
""",
    }),
    ("code", """
depth = pd.read_csv("reports/tables/cv_error_by_depth.csv")
display(depth[depth.scenario.isin(["A", "B", "C"])].pivot_table(index=["scenario", "depth_bin"], columns="metric",
                                                                values="value").round(3))
save(plots.cv_error_by_depth(depth, LANG), "17_cv_depth.png");
"""),
    ("md", {
        "tr": """
Hata kameradan uzaklığa göre değişiyor. Tam hatta kameraya en yakın 20 m'de oyuncular ortalama 1,5 m kameradan uzağa,
en uzak dilimde (40 m+) 1,0 m kameraya yakın konuyor; uzak dilimde oyuncuların %63'ü kaçırılıyor (çoğu kalibrasyonu
olmayan karelerde). Kusursuz kalibrasyonla bile hata uzaklıkla artıyor (0,14 → 0,25 m): uzaktaki oyuncunun kutusu
küçük, ayak noktasındaki bir pikselin karşılığı daha çok metre.
""",
        "en": """
The error depends on the distance from the camera. In the full pipeline players within 20 m of the near touchline
land on average 1.5 m too far from the camera, those beyond 40 m 1.0 m too close; in the far band 63% of players are
missed (mostly in frames without calibration). Even with perfect calibration the error grows with distance (0.14 →
0.25 m): a far player's box is small, so one pixel at the foot point is worth more metres.
""",
    }),
    ("md", {
        "tr": """
### Gürültü modeli

Ölçülen hatayı 360 çerçevelerine taşımak için bir gürültü modeli kurdum (A ve B için ayrı). Bir oyuncunun hatası =
karedeki herkese ortak bir kayma (aynı homografi herkesi birlikte kaydırır) + bireysel hata + derinlik dilimine göre
sabit sapma. Hata çok ağır kuyruklu: çoğu karede kayma küçük, homografinin bozuk olduğu az sayıda karede hem ortak
kayma hem bireysel dağılım çok büyük. Normal dağılım bunu taklit edemiyor (ilk denemede tam hattın medyan hatasını
1,8 m yerine 5 m yapıyordu), bu yüzden her 360 çerçevesi için ölçülen kalibreli bir kareyi yeniden örnekliyorum:
o karenin ortalama hatası ortak kayma, aynı karenin aynı derinlik dilimindeki sapmaları bireysel hata. Kaçırma
olasılığı derinlik dilimine göre, yalnız kalibrasyonu kurulan karelerden: kalibrasyonu olmayan karede hiç konum yok,
bu bir kapsam kaybı, oyuncu kaçırma değil. Aşağıdaki ikinci tablo, modelin ürettiği hatanın ölçülen hatayla aynı
dağıldığını gösteriyor. Şekildeki örnek kopyaya bozuk homografili bir kare denk geldi (herkes
birlikte 10 m'den fazla kaymış); tam hatta karelerin %7'sinde ortak kayma 10 m'yi, %17'sinde 5 m'yi aşıyor, medyanı 1,5 m.

360'ta kameraya yakın kenar görünür alan çokgeninden bulunuyor (yakın kenar dar görünür); çerçevelerin %23'ünde
belirsiz, orada taraf rastgele seçiliyor. Pası atanın konumu olay verisinden geldiği için hiç değiştirilmiyor.
""",
        "en": """
### Noise model

To carry the measured error over to 360 frames I built a noise model (separately for A and B). A player's error =
a shift shared by everyone in the frame (one homography moves everyone together) + an individual error + a fixed
bias by depth band. The error is very heavy-tailed: in most frames the shift is small, while in the few frames with a
bad homography both the shared shift and the individual spread are very large. A normal distribution cannot mimic
this (my first attempt turned the full pipeline's 1.8 m median error into 5 m), so for each 360 frame I resample a
measured calibrated frame: its mean error is the shared shift, and the same frame's deviations in the same depth
band are the individual errors. The miss probability is by depth band, from calibrated frames only: a frame without
calibration has no positions at all, which is a loss of coverage, not a missed player. The second table below shows
that the model's errors are distributed like the measured ones. The example copy in the figure happened to draw a frame with a bad
homography (everyone shifted together by more than 10 m); in the full pipeline the shared shift exceeds 10 m in 7% of
frames and 5 m in 17%, with a median of 1.5 m.

In 360 the near touchline is found from the visible-area polygon (the near side looks narrow); it is ambiguous in
23% of frames, where the side is drawn at random. The passer's position comes from event data, so it is never
changed.
""",
    }),
    ("code", """
nm = {s: NoiseModel.from_json(json.load(open(f"models/noise_{s}.json"))) for s in ("A", "B")}
display(pd.DataFrame({s: {"ortak SD boyuna / shared SD along": np.sqrt(m.cov_shared[0, 0]),
                          "ortak SD derinlik / shared SD depth": np.sqrt(m.cov_shared[1, 1]),
                          **{f"bireysel SD {b} / individual SD {b}": np.sqrt(np.diag(m.cov_ind[i])).mean()
                             for i, b in enumerate(["0-20", "20-40", "40+"])},
                          **{f"sapma {b} / bias {b}": m.depth_bias[i] for i, b in enumerate(["0-20", "20-40", "40+"])},
                          **{f"kaçırma {b} / miss {b}": m.p_miss[i] for i, b in enumerate(["0-20", "20-40", "40+"])},
                          "takım değişimi / team flip": m.p_flip} for s, m in nm.items()}).round(3))
from src.futbol.noise import sample_errors
qrows = []
for s, m in nm.items():
    e = pd.read_parquet(f"data/processed/cv_errors_{s}.parquet")
    ok = pd.read_parquet(f"data/processed/cv_frames_{s}.parquet").query("calib_ok")[["clip", "frame"]]
    e = e.merge(ok, on=["clip", "frame"]).query("matched")
    rng = np.random.default_rng(0)
    sim = np.concatenate([sample_errors(m, g.depth_bin.to_numpy(), rng) for _, g in e.groupby(["clip", "frame"])])
    for src, r in (("ölçülen / measured", np.hypot(e.e_along, e.e_depth)), ("model", np.hypot(sim[:, 0], sim[:, 1]))):
        qrows.append({"senaryo / scenario": s, "kaynak / source": src,
                      **{f"p{int(q * 100)}": np.quantile(r, q) for q in (0.25, 0.5, 0.75, 0.9, 0.99)}})
display(pd.DataFrame(qrows).round(2))
passes = pd.read_parquet("data/processed/passes.parquet")
row = passes[passes.team == "Turkey"].iloc[0]
fr = next(f for f in load_frames(int(row.match_id)) if f["event_uuid"] == row.event_id)
save(plots.noisy_frame_example(fr, corrupt_frame(fr, nm["B"], np.random.default_rng(2026)), LANG), "19_cv_noisy.png");
"""),
    ("md", {
        "tr": """
### Hata modele ne kadar yansıyor?

Her senaryo için 141.559 pasın 360 çerçevelerini 8 kez bozdum ve çerçeveden gelen altı özelliği (pas çizgisine en yakın
rakip, pas yolundaki rakip, görünen rakip ve takım arkadaşı sayısı, görünen alan, bitiş noktasındaki alan kontrolü)
yeniden hesapladım. Bölüm 1'deki modeller temiz veriyle eğitildi ve test maçlarında bozuk özelliklerle tahmin yaptı.
Oyuncu sıralaması için 5 katlı maç dışı gradyan artırma tahminleriyle "beklenenden fazla tamamlanan pas" (en az 200
pas, 195 oyuncu) temiz ve bozuk veride karşılaştırıldı.
""",
        "en": """
### How much of the error reaches the model?

For each scenario I corrupted the 360 frames of all 141,559 passes 8 times and recomputed the six frame features
(nearest opponent to the passing line, opponents in the lane, visible opponents and team-mates, visible area, pitch
control at the end point). The Part 1 models were trained on clean data and predicted the test matches from the
corrupted features. For the player ranking, "completions above expected" from 5-fold out-of-match gradient boosting
predictions (at least 200 passes, 195 players) was compared between clean and corrupted data.
""",
    }),
    ("code", """
prop = pd.read_csv("reports/tables/cv_propagation.csv")
display(prop.pivot(index="measure", columns="scenario", values="mean").round(3))
save(plots.propagation_plot(prop, LANG), "20_cv_propagation.png")
print(json.load(open("reports/tables/cv_bayes_noisy.json")))
"""),
    ("md", {
        "tr": """
Kusursuz kalibrasyonla (A) etki küçük: test log-kaybı 0,016 artıyor (gradyan artırmada 0,194 → 0,210), tahminler
ortalama 2,2 yüzde puanı değişiyor, sıralama neredeyse aynı kalıyor (Spearman 0,97; ilk 20'nin ortalama 16'sı
yerinde). Tam hatta (B) log-kaybı 0,057 artıyor (0,194 → 0,251, temiz lojistik modelden biraz kötü), AUC 0,039
düşüyor, tahminler ortalama 5,4 puan oynuyor; sıralamanın Spearman'ı 0,89'a iniyor ve ilk 20'nin üçte ikisi (%68)
yerinde kalıyor. Bölüm 3'te bitiş noktasındaki alan kontrolünün kazandırdığı 0,026 bu kaybın yaklaşık yarısı. İki sayı
aynı şeyi ölçmüyor (biri yeni bir özelliğin kazancı, öteki temiz eğitilmiş modele bozuk girdi vermenin bedeli), ama
konum kalitesinin bir özellik eklemek kadar önemli olduğunu gösteriyor. 8 kopya arasındaki fark küçük (Monte Carlo
standart hatası en fazla 0,023).

StatsBomb'un kendi hattının hatasını bilmiyorum; A ve B'yi iki uç gibi okumak gerekiyor. Ayrıca bu ölçüm, temiz veriyle
eğitilmiş modele bozuk girdi vermenin bedeli. Model bozuk veriyle kurulsaydı gürültüye kısmen uyum sağlardı. Bunu
görmek için Bölüm 1'in Bayesçi modelini B'nin ilk bozulmuş kopyasıyla baştan kurdum: oyuncu etkilerinin sıralaması
temiz modelinkiyle uyumlu kalıyor (Spearman 0,91, 195 oyuncu), ama oyuncular arasındaki yayılım σ 0,27'den 0,37'ye
çıkıyor (takımlarda 0,14 → 0,16). Konumlar bulanıklaşınca çerçevenin artık açıklayamadığı farkı model oyunculara
yüklüyor; yani bozuk veriyle oyuncu etkileri olduğundan büyük görünüyor (R-hat 1,010, en küçük ESS 462).
""",
        "en": """
With perfect calibration (A) the effect is small: test log loss rises by 0.016 (0.194 → 0.210 for gradient boosting),
predictions move by 2.2 percentage points on average and the ranking barely changes (Spearman 0.97; on average 16 of
the top 20 stay). With the full pipeline (B) log loss rises by 0.057 (0.194 → 0.251, slightly worse than the clean
logistic model), AUC drops by 0.039 and predictions move by 5.4 points on average; the ranking's Spearman falls to
0.89 and two thirds of the top 20 (68%) stay. The 0.026 gained in Part 3 from pitch control at the end point is about
half of this loss. The two numbers measure different things (the gain from a new feature versus the cost of feeding
corrupted inputs to a model trained on clean data), but they show that position quality matters as much as adding a
feature. The 8 copies agree closely (Monte Carlo standard error at most 0.023).

I do not know the error of StatsBomb's own pipeline, so A and B should be read as two bounds. This measurement is also
the cost of feeding corrupted inputs to a model trained on clean data; a model fitted on corrupted data would partly
adapt to the noise. To see this I refitted the Part 1 Bayesian model on the first corrupted copy of B: the ranking of
player effects stays close to the clean model's (Spearman 0.91, 195 players), but the spread between players grows
from σ 0.27 to 0.37 (teams 0.14 → 0.16). Once positions are blurred, the model credits to the players what the frame
no longer explains, so player effects look larger than they are (R-hat 1.010, smallest ESS 462).
""",
    }),
    ("md", {
        "tr": """
### Sınırlar

- Gürültü modelinde yalnız kaçırma, kayma ve takım hatası var; yanlış pozitifler (olmayan bir oyuncunun tespiti) 360
  çerçevelerine eklenmiyor. Testte kalibrasyonu kurulan karelerdeki tespitlerin %10–11'i yanlış pozitifti.
- GSR klipleri 360 verisinin geldiği yayınlardan farklı bir örnek (başka maçlar, başka kamera düzenleri). Hatanın 360'a
  olduğu gibi taşındığı bir varsayım.
- Tam hatta karelerin üçte birinde kalibrasyon kurulamıyor. 360'ta çerçeve ya var ya yok, bu yüzden bu kapsam kaybı
  gürültü modeline girmiyor; gerçek bir hatta bu paslar hiç çerçeve almazdı.
- 360'ta kameraya yakın kenar çerçevelerin %23'ünde görünür alandan anlaşılamıyor; orada rastgele seçiliyor.
- İnce ayarlı dedektörün yakalama oranı doğrulama ile test arasında 0,80'den 0,93'e oynadı; test 49 klip ama yalnız 3 maç. Aynı maçın klipleri aynı stadyum ve kamerayı paylaştığı
  için birbirinden bağımsız değil: klip kümeli aralıklar belirsizliği olduğundan dar gösteriyor olabilir. Hakem sınıfı zayıf (mAP50 0,28).
- 4 GB'lık ekran kartı yüzünden küçük modeller kullandım (YOLO11n; dedektör 960, anahtar nokta modeli 640 piksel,
  karma hassasiyet kapalı). Hatanın çoğu kalibrasyondan geldiği için daha büyük bir anahtar nokta modeli ya da saha
  çizgisi bölütlemesi en çok orada kazandırır.
""",
        "en": """
### Limitations

- The noise model has misses, shifts and team errors only; false positives (detections of players who are not there)
  are not added to the 360 frames. On test 10–11% of detections in calibrated frames were false positives.
- The GSR clips are a different sample from the broadcasts behind the 360 data (other matches, other camera set-ups).
  That the error carries over to 360 unchanged is an assumption.
- In the full pipeline a third of frames have no calibration. A 360 frame either exists or not, so this loss of
  coverage is not in the noise model; in a real pipeline those passes would get no frame at all.
- In 360 the near touchline cannot be read from the visible area in 23% of frames; there it is drawn at random.
- The fine-tuned detector's recall swung from 0.80 on validation to 0.93 on test; the test set is 49 clips but only 3 matches. Clips from one match share
  the stadium and camera, so they are not independent: the clip-clustered intervals may understate uncertainty.
  The referee class is weak (mAP50 0.28).
- The 4 GB graphics card forced small models (YOLO11n; 960 px for the detector, 640 px for the keypoint model, mixed
  precision off). Since most of the error comes from calibration, a larger keypoint model or pitch-line segmentation
  would gain the most there.
""",
    }),
]
