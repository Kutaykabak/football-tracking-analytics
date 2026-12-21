# Futbol: alan, pas ve pres

*[English](README.md)*

Futbolun nerede oynandığına dair bir istatistik projesi: **bir pas ne kadar riskli ve ne kadar değerli**, **takımlar
topu ne kadar çabuk geri kazanıyor**, **sahanın hangi kısmını kim kontrol ediyor** ve **yayın görüntüsünden
çıkarılan oyuncu konumlarına ne kadar güvenilebilir**.

| Bölüm | Soru | Durum |
|---|---|---|
| 1 | Pas riski ve değeri (StatsBomb 360) | tamam |
| 2 | Top kaybı sonrası pres (sağkalım analizi) | tamam |
| 3 | Alan kontrolü ve oyuncu hızı bilinmeyince ne kaybediliyor | tamam |
| 4 | Yayın görüntüsünden konum ve hatanın modele yayılması | planlandı |

## Bölüm 1: pas riski ve değeri

**Veri.** StatsBomb açık verisi, 360 çerçeveli üç erkek turnuvası: Euro 2020, Dünya Kupası 2022 ve Euro 2024
(166 maç, çerçevesi olan 141.559 açık oyun pası). 360 çerçevesi, pas anında yayın görüntüsünde görünen oyuncuların
konumunu verir.

**Model.** Başarı olasılığı, pasın kendisinden (uzunluk, yön, yükseklik, vücut bölümü, baskı) ve çerçeveden (pas
çizgisine en yakın rakip, pas yolundaki rakip, görünen oyuncular ve alan, Bölüm 3'ten bitiş noktasındaki hızsız
alan kontrolü) tahmin ediliyor. Karşılaştırılan modeller:
lojistik regresyon, gradyan artırma ve oyuncu ile takım rastgele etkili hiyerarşik Bayesçi lojistik model (PyMC +
nutpie, 4 zincir). Maçların %20'si test için ayrıldı; hiçbir maç hem eğitimde hem testte yer almıyor.

| Model (test, 33 maç) | Log-kayıp | Brier | AUC |
|---|---|---|---|
| Sabit oran | 0,426 | 0,129 | 0,500 |
| Lojistik regresyon | 0,242 | 0,075 | 0,924 |
| Bayesçi hiyerarşik | 0,242 | 0,075 | 0,923 |
| Gradyan artırma | **0,194** | **0,059** | **0,950** |

Gradyan artırma açıkça en iyisi ve iyi kalibre; doğrusal modeller düşük olasılıklı paslarda fazla kötümser. Bitiş
noktasındaki alan kontrolü test log-kaybını hem lojistikte hem gradyan artırmada yaklaşık 0,02 düşürüyor. Oyuncu ve
takım etkileri tahmini iyileştirmiyor (log-kayıp farkı 0,0000, %95 bootstrap aralığı −0,0009 ile 0,0009). Bu
yüzden Bayesçi model **kim beklenenden daha isabetli pas atıyor** sorusu için, gradyan artırmanın maç dışı tahminleri
ise **pasın değeri** için kullanılıyor:

beklenen değer = P(başarı) · xT(bitiş) − (1 − P(başarı)) · rakibin bitiş noktasındaki xT'si − xT(başlangıç).

Oyuncular arasındaki fark takımlar arasındakinin yaklaşık iki katı (σ 0,27'ye karşı 0,14 logit). Sıralamanın başında
Pedri, Rodri, Jorginho ve Xhaka var; %90 aralıkları geniş ve iç içe. Türkiye Euro 2024'te 1.894 pasın %85,1'ini
tamamladı, beklenen %85,5'ti.

![Kalibrasyon](reports/figures/tr/03_calibration.png)
![Pasör etkileri](reports/figures/tr/05_passers.png)

**Sınırlar.** 360 çerçevesinde oyuncu hızı yok ve yalnızca kameranın gördüğü oyuncular var. Başarısız pasın bitiş
noktası çoğunlukla hedeflenen alıcı, ama bazen topun kesildiği yer; bu, modeli olduğundan iyi gösterebilir.

## Bölüm 2: top kaybından sonra pres

**Tanım.** Topun kimde olduğu olaylardan izleniyor (pas, top sürme, top alma, top kazanma, başarılı araya girme,
kalecinin topu tutması); StatsBomb'un kendi possession alanı rakibin kısa süreli kontrolünü ve onunla birlikte en
hızlı geri kazanmaları gizliyor. Kayıp, açık oyunda kontrolün rakibe geçmesi; geri kazanma süresi oyun duran
topla yeniden başlayınca (top oyun dışına çıktı ya da faul; duran top kaybeden takıma verilse bile), rakip şut atınca,
devre bitince ya da 20 sn'de sansürleniyor.

**Veri.** 22.807 kayıp; %47'si 20 sn içinde açık oyunda geri kazanılıyor (ham oran; Kaplan–Meier tahmini yaklaşık
%60), %24'ü ilk 5 sn'de. Top en hızlı orta sahada ve kayıp
anında topun 10 yarda çevresinde kaybeden takımdan daha çok oyuncu varken geri alınıyor.

**Model.** Bayesçi ayrık zamanlı tehlike modeli (saniyeye göre logit tehlike, kayıp yeri, 360 çerçevesindeki oyuncu
sayıları, Bölüm 3'ten kaybeden takımın topun çevresindeki alan kontrolü, skor, dakika) ve iki takım etkisi: topu
kaybeden takımın **pres etkisi**, topu kazanan takımın **kaçış etkisi**. Ayrılmış 33 maçta yalnız zamana bakan temel
modeli geçiyor (log-kayıp −0,0038, %95 bootstrap aralığı −0,0050 ile −0,0027). En güçlü değişken topun çevresindeki
alan kontrolü (standart sapma başına +0,36 logit).

En iyi pres yapanlar Ekvador, İspanya, Arjantin ve Meksika, ama %90 aralıkları geniş ve iç içe (Ekvador'unki 225
kayba dayanıyor); İspanya kazandığı topu da herkesten iyi tutuyor (kaçış
etkisi −0,35). Türkiye preste 48 takım arasında 36., kaçışta 21.; ikisinde de ortalamadan ayırt edilemiyor. Euro
2024'te kayıplarının %24,4'ünü 5 sn'de geri aldı, diğer takımlar %24,6. Kaybeden takıma verilen duran topları geri
kazanma saymak sıralamayı neredeyse değiştirmiyor (Spearman 0,98).

![Geri kazanma eğrileri](reports/figures/tr/08_km.png)
![Takımların pres etkisi](reports/figures/tr/11_press_teams.png)

## Bölüm 3: alan kontrolü

**Model.** Spearman'ın (2018) olasılıksal alan kontrolü modelini kendim yazdım: sahanın her noktası için oraya
gönderilen topu topa sahip takımın alma olasılığı. Sabitler makaleden: tepki süresi 0,7 s, azami hız 5 m/s, σ 0,45 s,
λ 4,3 /s (kalecide üç katı), top hızı 15 m/s.

**360 verisi neyi kaybediyor.** StatsBomb 360'ta oyuncu hızı yok ve yalnız kameranın gördüğü alan var. Bunun bedelini
[Metrica Sports örnek verisiyle](https://github.com/metrica-sports/sample-data) ölçtüm (3 maç, her oyuncu saniyede 25
kare izleniyor, takımlar anonim): 3.290 açık oyun pas denemesi, başarı bitiş noktasındaki alan kontrolüyle, maç dışı
tahminle modellendi.

| Alan kontrolü sürümü | Log-kayıp | AUC |
|---|---|---|
| Yok (sabit oran) | 0,472 | |
| Hızlarla | **0,211** | **0,958** |
| Hızsız | 0,253 | 0,936 |
| Hızsız, 360 benzeri görünür pencere | 0,293 | 0,911 |

Hızı bilmemek log-kaybı 0,041 artırıyor (%95 aralık 0,032–0,051, sahipliğe göre kümelenmiş bootstrap); görünür
pencere aşağı yukarı aynı bedeli ekliyor, 0,041 (0,023–0,057). 360'taki hızsız kontrol, tam sürümün değerinin
yaklaşık üçte ikisini yine de koruyor.

**İzleme verisinde pres.** Ölçülebilen 578 kayıpta, top 5 sn içinde geri alındığında kaybeden takımın topun 10 yarda
çevresindeki kontrolü 2 sn'de 0,077 artıyor, alınamadığında 0,025. Top ancak 2–5 sn arasında geri geldiğinde de
artıyor (0,091): alan, top geri alınmadan önce kapanıyor. Bu 3 maçlık bir gösterim, çıkarım değil.

**Bölüm 1 ve 2'ye dönüş.** 360 çerçevelerinden hızsız kontrol artık iki modelde de var: pasın bitiş noktasında
(`pc_end`, test log-kaybını yaklaşık 0,02 düşürüyor) ve kayıp anında topun çevresinde (`pc_near`, tehlike modelinin en
güçlü değişkeni).

**Sınırlar.** Bölüm 1 ve 2'deki kontrol hızsız; görünür pencere gerçek çokgen değil, dikdörtgen; başarısız pas çoğu
zaman kesildiği yerde bitiyor, bu da ayırma gücünü olduğundan iyi gösteriyor; Metrica yalnız 3 maç.

![Hızlı ve hızsız alan kontrolü](reports/figures/tr/13_pitch_control.png)
![Her eksiğin bedeli](reports/figures/tr/14_pc_comparison.png)

## Çalıştırma

```
py -m pip install --user -r requirements.txt
py -m src.futbol.run download      # ~1 GB StatsBomb JSON, data/raw/ altına
py -m src.futbol.run passes
py -m src.futbol.run xt
py -m src.futbol.run baselines
py -m src.futbol.run bayes         # test karşılaştırması için yalnız eğitim kümesiyle (~30 dk)
py -m src.futbol.run bayes_full    # sıralama için tüm paslarla son model (~30 dk)
py -m src.futbol.run value
py -m src.futbol.run losses
py -m src.futbol.run hazard        # test karşılaştırması için yalnız eğitim maçlarıyla (~20 dk)
py -m src.futbol.run hazard_full   # takım etkileri için son tehlike modeli (~25 dk)
py -m src.futbol.run hazard_sens   # duyarlılık: kaybedenin duran topu geri kazanma sayılır (~40 dk)
py -m src.futbol.run metrica_download  # Metrica örnek verisi, data/raw/metrica/ altına
py -m src.futbol.run pc_metrica    # Metrica paslarında hızlı/hızsız/pencereli alan kontrolü
py -m src.futbol.run pc_press      # Metrica kayıplarından sonra topun çevresindeki kontrol
py tools/make_notebooks.py         # notebooks/futbol_analizi.ipynb (TR), football_analysis.ipynb (EN)
py -m pytest -q
```

## Veri ve lisans

Olay ve 360 verisi: [StatsBomb Open Data](https://github.com/statsbomb/open-data), kendi koşullarıyla kullanıldı; ham
veri burada yeniden dağıtılmıyor. Bölüm 3'ün izleme ve olay verisi: [Metrica Sports örnek
verisi](https://github.com/metrica-sports/sample-data), Metrica Sports'a teşekkürle; kod tarafından indiriliyor,
burada yeniden dağıtılmıyor. Kod: [AGPL-3.0](LICENSE).
