# S6E11 Kredi Kartı Dolandırıcılığı: Projenin Hikâyesi

**Yarışma:** Kaggle Playground Series S6E11, "Predicting Credit Card Fraud"
**Çalışma dönemi:** 21–30 Kasım 2026 · **Kullanıcı:** sametsssx · **Metrik:** ROC AUC (*Receiver Operating Characteristic – Area Under the Curve*; bkz. 1.1)

Bu dosya projeyi baştan sona, sade bir dille anlatıyor. Her aşamada şu soruları cevaplıyor: ne durumdaydık, hangi sorunla karşılaştık, neden o taktiği seçtik, ne oldu ve başka ne yapabilirdik. Sondaki bölümler private sonuçları, dersleri ve bir sonraki yarışma için kontrol listesini içeriyor.

Kısaltmaların hepsi Bölüm 1.8'de alfabetik olarak açıldı; metinde de ilk geçtikleri yerde parantez içinde yazıldı.

Deney deney kayıt için [progress.md](progress.md) duruyor.

---

## 0. Tek bakışta

| | Başlangıç | Final |
|---|---|---|
| CV (*Cross-Validation*, çapraz doğrulama; OOF AUC) | 0.947749 | 0.952815 (v8a) |
| Public LB (*Leaderboard*, testin %20'si) | 0.94806 | 0.95339 (v8a) |
| Private LB (testin %80'i, final sıra) | 0.94460 | **0.94927** (sayılan skor, v6) |
| Sıra | — | Public **722** → Private **359 / 3.769** |

- Baştan sona private skor **+0.00467** arttı.
- Private'ın birincisi 0.95019 aldı. Aradaki fark 0.0009.
- Public'te 0.957–0.958 gösteren, public LB'ye bakarak ayarlanmış (uydurulmuş) notebook'lar private'ta düştü. Biz sırada yaklaşık 2 kat yükseldik.

---

## 1. Kavramlar, metrikler ve kısaltmalar

Bu bölüm hikâyede geçen her terimi açıklıyor. Önce yarışmanın metriği (1.1), sonra doğrulama (1.2), özellikler (1.3), modeller (1.4), eğitim teknikleri (1.5), stack ve harman (1.6), sızıntı türleri (1.7). En sonda tüm kısaltmaların alfabetik tablosu var (1.8). Metinde de kısaltmalar ilk geçtikleri yerde parantez içinde açıldı.

### 1.1 Yarışmanın metriği: ROC AUC

**Açılımı:** *Receiver Operating Characteristic – Area Under the Curve*, yani "ROC eğrisinin altında kalan alan".

**ROC eğrisi nedir?** Model her işleme bir skor verir. Bir eşik seçip "eşiğin üstü dolandırıcılık" dersek iki oran çıkar:
- **TPR** (*True Positive Rate*, doğru pozitif oranı, diğer adıyla *recall* / duyarlılık): Gerçek dolandırıcılıkların yüzde kaçını yakaladık?
- **FPR** (*False Positive Rate*, yanlış pozitif oranı): Normal işlemlerin yüzde kaçını yanlışlıkla dolandırıcılık saydık?

Eşiği en yüksekten en düşüğe kaydırınca (FPR, TPR) noktaları bir eğri çizer. Bu eğrinin altındaki alan AUC'dir.

**En kolay yorum:** Rastgele bir dolandırıcılık işlemi ve rastgele bir normal işlem seç. AUC, modelin dolandırıcılığa **daha yüksek skor verme olasılığıdır**. 1.0 kusursuz, 0.5 yazı-tura. Bizim 0.9528, "100 karşılaştırmanın ~95'inde doğru sıralıyor" demek.

**Püf noktaları (projede bizzat kullandıklarımız):**

1. **AUC sadece sıralamaya bakar, olasılığın kendisine bakmaz.** Skorlar 0.01/0.02 de olsa 1/2 de olsa, sıra aynıysa AUC aynı. Sonuçları:
   - Kalibrasyon (olasılıkların "gerçek" olması) önemsiz.
   - Gönderimde ham olasılık yerine **rank** (sıra numarası) bile gönderebilirsin. Biz son adımda hep rank'e çevirdik.
   - Zero-fraud zones'ta logit'ten 50 çıkarmak, "bu satırları en alta koy" demenin kısa yolu. Sayının kendisi önemli değil.
2. **Monoton dönüşümler tek bir modelin AUC'sini değiştirmez** (log, logit, rank, probit). **Ama harmanlarken (blend) ölçek önemlidir.** Bir modelin skorları 0–1 arasında sıkışık, diğerininki yayvansa ortalama yayvan olanın dediğini yapar. Bu yüzden harmanlamadan önce her modeli rank'e, sonra probit'e çevirdik.
3. **Dengesiz veride doğru ölçü.** Dolandırıcılık %1,67. "Hepsi normal" diyen bir model %98,3 **accuracy** (doğruluk) alır ama hiçbir işe yaramaz. AUC buna kanmaz: Hiç ayırt etmeyen model 0.5 alır.
4. **AUC ikilileri sayar.** Eğitimde 11.689 fraud × 688.271 normal ≈ **8 milyar ikili** var. Çoğu kolay (bariz fraud vs bariz normal). Sıralamayı belirleyen, dolandırıcılıkların normal işlemlerle karıştığı **düşük-orta skor bölgesi**. Stacker'da dolandırıcılıklara 6 kat ağırlık (pw=6) vermemizin sebebi bu bölgeye odaklanmaktı.
5. **0.0001 AUC küçük görünür ama gerçek bir şeydir:** 8 milyar ikilinin ~800 bininin sırası değişmiş demek. Ama aynı zamanda **gürültüyle kolayca karışır** (bkz. madde 7).
6. **Zero-fraud zones neden işe yarar?** AUC'de bir normal işlemi dolandırıcılıkların altına indirmek hiçbir ikiliyi bozmaz, sadece düzeltir. Eğer bir bölgede gerçekten hiç dolandırıcılık yoksa, o bölgeyi en alta itmek kayıpsız kazançtır. Riski: O bölgede testte birkaç dolandırıcılık varsa, onlar en alta düşer ve her biri binlerce ikiliyi bozar.
7. **AUC'nin örnekleme gürültüsü: "seviye" ile "fark" aynı şey değil.** Kendi OOF tahminlerimizle simülasyon yaptık (train'den rastgele 60 bin satırlık "public" ve 240 bin satırlık "private" çektik, 150 tekrar):

   | Ölçü | Public (60 bin satır, ~1.000 fraud) | Private (240 bin satır, ~4.000 fraud) |
   |---|---|---|
   | Bir modelin AUC **seviyesinin** standart sapması | **0.0032** | 0.0012 |
   | İki benzer modelin (v8a − v3) **farkının** standart sapması | 0.00018 | 0.00009 |
   | Public − private seviye farkının standart sapması | **0.0036** | |

   Bu tablo iki şeyi açıklıyor:
   - **Herkesin public'ten private'a ~0.004 düşmesi** tek başına örnekleme şansıyla açıklanabilir. Public'teki 60 bin satır, ortalamadan biraz "kolay" bir örneklemmiş. Beklenen sapma 0.0036, gözlenen 0.004.
   - **Modelleri birbiriyle kıyaslamak çok daha az gürültülüdür,** çünkü aynı satırlarda aynı yönde hata yaparlar. Ama public'te 0.0002'lik bir fark yine de tek standart sapma kadar. Yani public'te v8a'nın v6'dan 0.0001 iyi olması hiçbir şey kanıtlamıyordu.
   - Simülasyona göre v8a'nın private'ta v3'ü geçme ihtimali %87'ydi; geçemedi (−0.00012). Ya %13'lük şanssız taraftaydık, ya da test tarafında CV'nin göremediği bir fark vardı (ör. full-refit tahminleri). Kesin bilemiyoruz.

**Projede ikincil olarak izlediğimiz metrik: AP**
- **Açılımı:** *Average Precision*, ortalama kesinlik. Precision-Recall (PR, kesinlik-duyarlılık) eğrisinin altındaki alan.
- **Precision** (kesinlik): "Dolandırıcılık" dediklerimizin yüzde kaçı gerçekten dolandırıcılık?
- **Farkı:** AUC tüm sıralamaya eşit bakar; AP listenin **en tepesine** (en şüpheli işlemlere) çok daha fazla önem verir. Rastgele modelin AP'si taban oran kadardır (0.0167), bizimki ~0.545.
- **Neden izledik?** Bir değişiklik AUC'yi değiştirmeyip AP'yi artırıyorsa, model en riskli işlemleri daha iyi buluyor demek. Tie-breaker (eşitlik bozucu) olarak kullandık. Yarışma AUC ile puanladığı için kararlarda AUC öncelikliydi.

**Kullanmadığımız ama bilinmesi gereken metrikler:**
| Metrik | Ne ölçer | Neden burada uygun değil |
|---|---|---|
| **Accuracy** (doğruluk) | Doğru tahmin oranı | Dengesiz veride anlamsız (%98,3 bedava) |
| **F1** | Precision ve recall'un harmonik ortalaması | Bir eşik seçmeyi gerektirir; AUC eşikten bağımsız |
| **LogLoss** (logaritmik kayıp) | Olasılıkların ne kadar doğru olduğu | Kalibrasyonu cezalandırır; AUC'de kalibrasyon önemsiz. Ama modeller eğitilirken iç hedef olarak kullanılır |

### 1.2 Doğrulama (validation) kavramları

| Terim | Anlamı | Püf noktası |
|---|---|---|
| **Train / Test** | Train: etiketli eğitim verisi (700 bin). Test: etiketi gizli, tahmin edip gönderdiğimiz veri (300 bin). | — |
| **Fold / kat** | Train'i K eşit parçaya bölmek. Her seferinde K−1 parçayla eğit, kalan 1 parçada ölç. | K arttıkça her model daha çok veri görür (10 katlı modellerimiz biraz daha iyiydi) ama süre artar. |
| **CV** (*Cross-Validation*, çapraz doğrulama) | K katın hepsinde bu işlemi yapıp skorları birleştirmek. "Kendi elimizdeki dürüst sınav." | Sadece katlar arasında hiçbir bilgi sızmıyorsa dürüsttür. |
| **SKF** (*StratifiedKFold*, tabakalı K-kat) | Her katta dolandırıcılık oranı aynı (%1,67) kalacak şekilde bölmek. | Nadir sınıfta şart; yoksa bir katta çok az fraud kalabilir. |
| **`random_state` / seed** | Rastgeleliği sabitleyen sayı. Aynı seed = aynı bölme, aynı sonuç. | Bölmeyi bir kez sabitleyip hiç değiştirmedik (`folds/folds.npy`). |
| **OOF** (*Out-Of-Fold*, kat dışı) tahmin | Her train satırına, o satırı eğitimde hiç görmemiş modelden gelen tahmin. 700 bin OOF tahmininin AUC'si = CV skoru. | Stack'in girdisi de OOF'lardır. OOF'lar aynı bölmeyle üretilmediyse stack sızar. |
| **meanFold / mf** | 5 katın AUC'lerinin ortalaması. | Havuz OOF AUC'sinden biraz farklıdır; katlar arası ölçek farkını yok sayar. |
| **Holdout** | Hiç dokunulmadan ayrılmış bir kontrol parçası. | Seçim yaptıktan sonra son kontrol için kullanılır. |
| **LB** (*Leaderboard*, sıralama tablosu) | Kaggle'ın test tahminlerine verdiği skor tablosu. | — |
| **Public LB** | Testin %20'si (~60 bin satır, ~1.000 fraud). Yarışma sırasında görünür. | Seviyesi ±0.003 oynar (1.1 madde 7). Ayar yapmak için çok gürültülü. |
| **Private LB** | Testin %80'i (~240 bin satır, ~4.000 fraud). Sonunda açıklanır, final sırayı belirler. | Public'ten ~2 kat daha az gürültülü. |
| **Gürültü bandı** | Aynı modeli 5 farklı seed'le eğitince CV'nin oynadığı aralık. Bizde std 0.000082, bant **0.00022**. | Bunun altındaki "iyileşmeler" tutulmadı. |
| **Adversarial validation** (çekişmeli doğrulama) | Train ile test satırlarını ayırt etmeye çalışan bir model eğitmek. | AUC ≈ 0.5 ise (bizde 0.4989) iki küme aynı dağılımdan; CV'ye güvenilir. 0.5'in çok üstündeyse dağılım kayması var. |
| **Seçim yanlılığı** (*selection bias*) | CV'ye bakarak bir şey seçince (özellik, parametre, üye), CV o seçim için artık tarafsız değildir. | pruned41 vakası. Çözüm: seçimi bir bölmede yap, başka bölmede doğrula. |
| **LB'ye uydurma** (*LB overfitting / LB probing*) | Public skora bakarak harman ağırlığı, kaydırma, eşik ayarlamak. | Public'te yükselir, private'ta düşer. 0.958'lik notebook'ların yaptığı buydu. |
| **Shake-up** | Public'ten private'a sıraların karışması. | Bu yarışmada büyük oldu: public 700–1.000. sıradakiler ilk 100'e çıktı. |

### 1.3 Özellik mühendisliği (FE, *Feature Engineering*)

| Terim | Anlamı | Püf noktası |
|---|---|---|
| **Özellik** (*feature*) | Modelin girdisi olan sütun (tutar, yaş, risk skoru...). | — |
| **EDA** (*Exploratory Data Analysis*, keşifsel veri analizi) | Veriye modelden önce bakmak: dağılımlar, eksikler, oranlar. | GPT-2 bulgusu buradan çıktı. |
| **Lift** | Bir koşulda fraud oranının genel orana bölümü. `ip_country_mismatch` için 9.88x. | Hangi bayrakların değerli olduğunu hızlıca gösterir. |
| **TE** (*Target Encoding*, hedef kodlama) | Her değeri, o değerdeki ortalama fraud oranıyla değiştirmek. | Dikkatsiz yapılırsa satır kendi etiketini görür = sızıntı. |
| **Nested TE** (iç içe TE) | TE'yi her kat içinde, iç katlarla hesaplamak. Satırın kendi etiketi hiç girmez. | Bizim bütün TE'lerimiz nested'di. |
| **Smoothing / m** (yumuşatma) | Az görülen değerlerin oranını genel orana çekmek. `m=20` "20 sanal gözlem kadar genel orana güven" demek. | m küçükse nadir değerler ezberlenir, büyükse sinyal kaybolur. Bizde m=20 tepe noktasıydı. |
| **Exact-value TE** | Sayının birebir değeri üzerinden TE. | Sayılar orijinal veriden kopya olduğu için çalıştı. |
| **Token parçaları** | Sayıyı GPT-2'nin yazdığı gibi parçalara bölmek: `int` (tam kısım), `frac` (ondalık), `div10`, `div100` (onlar/yüzler basamağı), `snap` (orijinal veride en yakın değer). | Token27 = 27 böyle özellik. En büyük kazanç (+0.0015). |
| **OHE** (*One-Hot Encoding*) | Kategoriyi 0/1 sütunlarına açmak. | Doğrusal modellerde kullandık. |
| **Bigram** | İki kategorinin birleşimi (ör. kart tipi × kanal). | Bizde fazla varyanslıydı, zarar verdi. |
| **Kantil bin** (*quantile bin*) | Sayıyı eşit sayıda satır içeren aralıklara bölmek. | Token27 zaten kapsıyordu. |
| **Spline** (B-spline) | Bir sayıyı esnek eğri parçalarıyla ifade etmek; doğrusal modele eğrilik kazandırır. | Spline-LogReg, ağaç modelleriyle yarıştı. |
| **full51 / pruned41** | 51 özellikli tam set / OOF'a bakılarak budanmış 41'lik set. | pruned41 seçim yanlılığı taşıyordu. |

### 1.4 Modeller

| Terim | Anlamı | Bizdeki rolü |
|---|---|---|
| **GBDT** (*Gradient Boosted Decision Trees*, gradyan artırmalı karar ağaçları) | Ardışık küçük ağaçlar; her yeni ağaç öncekilerin hatasını düzeltir. Tablo verisinin en güçlü ailesi. | Ana model ailesi. |
| **LightGBM** (LGB, LGBM) | Microsoft'un hızlı GBDT kütüphanesi. | Ana model. |
| **XGBoost** (XGB) | En eski popüler GBDT kütüphanesi. | Çeşitlilik. |
| **CatBoost** (Cat) | Yandex'in GBDT'si; simetrik ağaçlar, kategorikleri kendisi işler. | %10 ağırlıkla çeşitlilik. |
| **`max_depth`, `num_leaves`** | Bir ağacın en fazla derinliği / yaprak sayısı. | depth=2, 4 yaprak en iyisiydi. |
| **LR / LogReg** (*Logistic Regression*, lojistik regresyon) | Özelliklerin ağırlıklı toplamını olasılığa çeviren doğrusal model. | Hem tek model hem stacker. |
| **GLM** (*Generalized Linear Model*, genelleştirilmiş doğrusal model) | LR'nin genel adı. "Rich GLM" = spline + etkileşim terimli LR. | Tek başına 0.9505. |
| **NN** (*Neural Network*, sinir ağı) | Katmanlı, doğrusal olmayan model. | Çeşitlilik (TabM, RealMLP, ResNet). |
| **PyTorch** | Sinir ağı kütüphanesi. | ResNet'i bununla yazdık. |
| **ResNet** | Atlamalı bağlantılı (*residual*) sinir ağı. | Erken dönem NN. |
| **RealMLP** | Tablo verisi için ayarlı çok katmanlı algılayıcı (*MLP, Multi-Layer Perceptron*). | Label smoothing tuzağı sonrası 0.9502. |
| **TabM** | Birçok küçük ağı aynı anda eğiten tablo NN'i (k=32 alt model). | 0.9502. |
| **TabPFN** | Önceden eğitilmiş tablo "foundation" modeli. | Public bankalardaki bazı üyeler. |
| **LM** (*Language Model*, dil modeli) | Metin üreten/okuyan model. Burada satırı metin gibi okuyup fraud olasılığı veren GPT-2 tabanlı modeller. | Stack'te en büyük ağırlığı alan üyeler. |
| **GPT-2** | OpenAI'ın 2019 dil modeli. | Yarışma verisini üreten model. |
| **GReaT** (*Generation of Realistic Tabular data*) | Tablo satırlarını metne çevirip GPT-2 ile yeni satırlar üreten yöntem. | Verinin üretilme şekli. |
| **Target-first / target-anywhere LM** | Etiketi metnin başına / herhangi bir yerine koyup eğitilen LM. | Public LM üyeleri target-first. Kendi target-anywhere LM'imiz yarım kaldı. |
| **BPE** (*Byte Pair Encoding*) | Metni alt parçalara (token) bölme yöntemi. | Bazı public NN'ler BPE token'larıyla çalışıyordu. |
| **Teacher / student** (öğretmen / öğrenci) | Damıtmada güçlü model / onun tahminleriyle eğitilen model. | Bkz. 1.5. |

### 1.5 Eğitim teknikleri

| Terim | Anlamı | Püf noktası |
|---|---|---|
| **HPO** (*Hyper-Parameter Optimization*, hiperparametre optimizasyonu) | Öğrenme hızı, derinlik gibi ayarları otomatik aramak. | Kazanç küçüktü (+0.0001). HPO da CV'ye bakarak seçim yapar → seçim yanlılığı riski. |
| **Optuna / TPE** | HPO kütüphanesi / kullandığı *Tree-structured Parzen Estimator* arama algoritması. | — |
| **Early stopping** (erken durdurma) | Doğrulama skoru iyileşmeyi bırakınca eğitimi durdurmak. | Ezberi önler. |
| **Regularization** (düzenlileştirme), **L1 / L2** | Modelin ağırlıklarını küçük tutmaya zorlayan ceza. L2 = ağırlıkların karesi, L1 = mutlak değeri. | Ezberi azaltır. |
| **C** | sklearn LR'de düzenlileştirmenin tersi. Küçük C = güçlü düzenlileştirme. | Stacker'da C=0.03, v8'de 0.025, v5 lowvar'da 0.012. En sade olan private'ta en iyisiydi. |
| **Label smoothing** (etiket yumuşatma) | Etiketleri 0/1 yerine 0.05/0.95 gibi yapmak. | Nadir sınıfta olasılıkları bozdu; RealMLP v1 0.9315'e düştü. |
| **Seed averaging** (seed ortalaması) | Aynı modeli farklı seed'lerle eğitip ortalamak. | Varyansı düşürür. |
| **Pseudo-label / PL** (sözde etiket) | Test satırlarına modelin tahminini "etiket" olarak verip eğitimde kullanmak. | Öğretmenin test tahmini nasıl üretildiğine çok dikkat (bkz. 1.7). |
| **Distillation** (damıtma) | Öğretmen modelin yumuşak tahminleriyle öğrenci eğitmek. | +0.0004–0.0006 CV. |
| **`w_pseudo`** | Sözde etiketli satırların eğitimdeki ağırlığı. | 0.85 en iyisiydi. |
| **Base margin / `init_score`** | Ağaç modelini sıfırdan değil, başka bir modelin (ör. GLM) tahmininden başlatmak. Ağaç sadece kalan hatayı öğrenir. | Nested yapılmazsa sızar. 10×5 nested ile tek model rekoru. |
| **Warm start** (sıcak başlangıç) | Optimizasyonu önceki çözümden başlatmak. | v8'de etkisiz çıktı (soğuk başlangıç aynı sonuç). |
| **Full-refit** (tam yeniden eğitim) | Test tahmini için modeli katlar yerine tüm train'le bir kez daha eğitmek. | Model biraz daha iyi olur ama **CV bunu ölçemez**: OOF hep %80 veriyle üretilmiştir. |
| **10f / 5f** | 10 katlı / 5 katlı eğitim. | — |

### 1.6 Stack ve harman

| Terim | Anlamı | Püf noktası |
|---|---|---|
| **Blend** (harman) | Modellerin tahminlerini sabit ağırlıklarla karıştırmak (ör. %70 A + %30 B). | Ağırlıklar elle veya LB'ye bakarak seçilirse risk. |
| **Stack** (yığma) | Modellerin OOF tahminlerini girdi alan ikinci bir modelin ağırlıkları öğrenmesi. | Stacker'ın kendisi de CV ile doğrulanmalı. |
| **Level-1 / level-2** (seviye 1 / 2) | Level-1: temel modeller. Level-2: onları birleştiren stacker. | — |
| **Üye** (*member*) | Stack'e girdi olan her bir modelin OOF+test tahmin çifti. | 412 üye v8'de. |
| **OOF bankası** | Birinin paylaştığı çok sayıda üyenin OOF+test dosyası. | Aynı kat bölmesi şart. |
| **ok42 parmak izi** | Bir üyenin SKF(5, seed 42) bölmesini kullandığını kat başına AUC deseninden doğrulamak (kat 2 en iyi, kat 4 en kötü, yayılım > 0.004). | Bölmesi farklı üye stack'i sızdırır. |
| **Caruana** | Açgözlü harman: her adımda skoru en çok artıran modeli ekle. | Erken dönemde kullandık; LR stacker daha iyiydi. |
| **Rank** (sıra) | Skoru 0–1 arası sıra yüzdesine çevirmek. | Ölçek farklarını yok eder. |
| **Probit** | Rank'i normal dağılıma çevirmek (ters normal CDF, *Cumulative Distribution Function*). Uçları açar. | Stacker girdisi. |
| **Logit** | Olasılığı log-odds'a çevirmek: log(p / (1−p)). | Zones'ta −50 bu uzayda. |
| **z-standardizasyon** | Her sütundan ortalamayı çıkarıp standart sapmaya bölmek. | Varyantları birleştirmeden önce. |
| **Newton / Newton-Cholesky** | LR'yi ikinci türevle (Hessian) çözen hızlı ve tam yöntem; Cholesky, çıkan denklem sistemini çözme yöntemi. | v5–v8 stacker'ı. |
| **pw** (*positive weight*) | Pozitif sınıfın (fraud) eğitimdeki ağırlığı. pw=6 = her fraud 6 normal kadar sayılır. | AUC'yi belirleyen bölgeye odaklar. |
| **Varyant** (l6, u6, l10, h6, l3) | Girdi dönüşümü ve pw'si farklı 5 stacker. Harf dönüşümü, sayı pw'yi gösterir: **l** = logit(rank); **u** = üst kuyruğu açan logit, log((rank+0.03)/(1−rank)); **h** = yarı probit yarı logit (hibrit). Örn. l6 = logit girdi + pw 6. | z-standardize edilip 0.30/0.30/0.15/0.15/0.10 ağırlıkla ortalandı. |
| **Kopya eleme** | Korelasyonu (ρ, *rho*) 0.9995'ten büyük iki üyeden birini atmak. | Neredeyse aynı üyeler stacker'ı kararsızlaştırır. |
| **Convex blend** (dışbükey harman) | Ağırlıkları pozitif ve toplamı 1 olan harman. | gpa LM stack'i stacker girdisi olunca negatif ağırlık aldı; bu yüzden dışarıdan convex eklendi. |
| **Zero-fraud zones** | Train'de hiç fraud olmayan bölgeleri testte en alta itmek. | Bkz. 1.1 madde 6. |

### 1.7 Sızıntı (leak) türleri

| Tür | Ne demek | Bizdeki örnek |
|---|---|---|
| **Birinci derece** | Model, değerlendirildiği satırın etiketini doğrudan görür. | Nested olmayan TE. Bizde yok. |
| **İkinci derece (OOF)** | A modelinin OOF'u B'ye girdi olur; A diğer katlarda B'nin doğrulama satırlarını görmüştür. | Nested olmayan base margin. Yakalayıp nested'e çevirdik. |
| **Test üzerinden (test-mediated)** | Öğretmenin test tahminleri tüm train'le eğitilmiş modellerden gelir; öğrenci bu test etiketleriyle eğitilince dolaylı olarak doğrulama katının bilgisini alır. | `pseudo_distill_v1` (v1/v3'te). v8'de çıkarıldı; kalan kanal ≤ 0.000022. |
| **Seçim sızıntısı** | Seçim kararları CV'ye bakılarak verilir. | pruned41, zones eşikleri, elle harman ağırlıkları. |
| **LB sızıntısı** | Public skordan bilgi alınarak ayar yapılır. | 0.958 notebook'ları. Biz kaçındık; v5–v8'in bazı elle ağırlıkları kısmen önceki public skorlardan etkilendi. |

### 1.8 Tüm kısaltmalar (alfabetik)

| Kısaltma | Açılımı | Türkçesi / kısa anlamı |
|---|---|---|
| AP | Average Precision | Ortalama kesinlik; PR eğrisi altındaki alan |
| AUC | Area Under the Curve | Eğri altındaki alan; burada ROC AUC |
| AV | Adversarial Validation | Çekişmeli doğrulama (train/test aynı mı?) |
| BPE | Byte Pair Encoding | Metni alt parçalara bölme |
| C | (sklearn parametresi) | Düzenlileştirmenin tersi; küçük = daha sade model |
| Cat | CatBoost | Yandex GBDT kütüphanesi |
| CC0 | Creative Commons Zero | "Telif yok, herkes kullanabilir" lisansı |
| CDF | Cumulative Distribution Function | Birikimli dağılım fonksiyonu |
| CSV | Comma-Separated Values | Virgülle ayrılmış tablo dosyası |
| CV | Cross-Validation | Çapraz doğrulama |
| EDA | Exploratory Data Analysis | Keşifsel veri analizi |
| F1 | F1 score | Precision ve recall'un harmonik ortalaması |
| FE | Feature Engineering | Özellik mühendisliği |
| FPR | False Positive Rate | Yanlış pozitif oranı |
| GBDT | Gradient Boosted Decision Trees | Gradyan artırmalı karar ağaçları |
| GLM | Generalized Linear Model | Genelleştirilmiş doğrusal model |
| GPT-2 | Generative Pre-trained Transformer 2 | OpenAI'ın 2019 dil modeli |
| GPU | Graphics Processing Unit | Ekran kartı; NN eğitimini hızlandırır (Colab'da T4/L4) |
| GReaT | Generation of Realistic Tabular data | GPT-2 ile sentetik tablo üretme yöntemi |
| HPO | Hyper-Parameter Optimization | Hiperparametre optimizasyonu |
| L1 / L2 | — | Mutlak değer / kare düzenlileştirme cezası. Bağlama göre "level-1 model" da olabilir. |
| LB | Leaderboard | Sıralama tablosu |
| LGB / LGBM | LightGBM | Microsoft GBDT kütüphanesi |
| LM | Language Model | Dil modeli |
| LR / LogReg | Logistic Regression | Lojistik regresyon |
| m | (smoothing parametresi) | TE yumuşatma gücü |
| mf | meanFold | Kat AUC'lerinin ortalaması |
| MLP | Multi-Layer Perceptron | Çok katmanlı algılayıcı (basit NN) |
| NN | Neural Network | Sinir ağı |
| OHE | One-Hot Encoding | Kategoriyi 0/1 sütunlara açmak |
| OOF | Out-Of-Fold | Kat dışı tahmin |
| PL | Pseudo-Label | Sözde etiket |
| PR | Precision-Recall | Kesinlik-duyarlılık (eğrisi) |
| pw | positive weight | Pozitif sınıf ağırlığı |
| ROC | Receiver Operating Characteristic | Alıcı işletim karakteristiği eğrisi |
| SE / std | Standard Error / Standard Deviation | Standart hata / standart sapma |
| SKF | StratifiedKFold | Tabakalı K-kat bölme |
| TE | Target Encoding | Hedef kodlama |
| TPE | Tree-structured Parzen Estimator | Optuna'nın arama algoritması |
| TPR | True Positive Rate | Doğru pozitif oranı (recall) |
| XGB | XGBoost | GBDT kütüphanesi |
| ρ (rho) | — | Korelasyon katsayısı |

---

## 2. Zaman çizelgesi

| Tarih | Aşama | En iyi CV | Public | Private |
|---|---|---|---|---|
| 21 Kas | Altyapı, EDA (keşifsel veri analizi), sığ LightGBM | 0.947749 | 0.94806 | 0.94460 |
| 21 Kas | Nested exact-value TE (iç içe, tam değer hedef kodlama) | 0.948856 | 0.94955 | 0.94640 |
| 21 Kas | GPT-2 token parçaları | 0.950360 | 0.95111 | 0.94794 |
| 22 Kas | Çok aileli stack, damıtma v1 | 0.950819 | 0.95133 | 0.94820 |
| 22 Kas | Damıtma v2 (pruned41 tuzağı) | 0.950943 | 0.95119 | 0.94817 |
| 24 Kas | Colab 10 katlı damıtma v3 | 0.950877 | 0.95159 | 0.94827 |
| 24 Kas | + Zero-fraud zones | 0.950961 | 0.95166 | 0.94830 |
| 24 Kas | + Nested base margin + Rich GLM | 0.951094 | 0.95167 | 0.94835 |
| 27 Kas | Public OOF stack v1 | 0.952622 | 0.95299 | 0.94921 |
| 28 Kas | Stack v3 (312 üye) | 0.952720 | 0.95311 | 0.94929 |
| 29 Kas | v5 lowvar | 0.952777* | 0.95301 | **0.94936** |
| 29 Kas | v6 (v5 + %20 LM stack) | 0.952822* | 0.95327 | 0.94927 |
| 29 Kas | v7 grand | 0.952846* | 0.95321 | 0.94933 |
| 29 Kas | v8a (412 üye + %30 LM stack) | 0.952815 | **0.95339** | 0.94917 |

\* Kat ortalaması (meanFold); diğerleri havuz OOF AUC.

---

## 3. Aşama aşama hikâye

### Aşama 1 — Altyapı ve veriyi tanımak (21 Kasım)

**Durum:** 700 bin satır eğitim verisi, 24 özellik, %1,67 dolandırıcılık (11.689 pozitif). Test 300 bin satır.

**Yaptıklarımız:**
- Kat bölmesini bir kez sabitledik: `StratifiedKFold(5, shuffle=True, random_state=42)` → `folds/folds.npy`. Projenin geri kalanında hep bu bölme kullanıldı. Bu karar sonradan çok önemli çıktı (Aşama 7).
- **Adversarial validation** yaptık: train ile testi ayırt etmeye çalışan bir model AUC 0.4989 aldı. Yani ayıramıyor, ikisi aynı dağılımdan geliyor. Bu şu demek: **CV'ye güvenebiliriz.**
- **Gürültü bandını** ölçtük: aynı model 5 farklı seed'le eğitildi, AUC standart sapması 0.000082 çıktı. Bundan sonra 0.00022'nin altındaki iyileşmelere "gerçek" demedik.

**Neden önemli:** Bu üç adım, sonraki her kararın ölçüsünü verdi. "CV arttı ama LB düştü" gibi durumlarda kime inanacağımızı biliyorduk.

---

### Aşama 2 — İlk sürpriz: derin ağaç ezberliyor (21 Kasım)

**Sorun:** Varsayılan LightGBM (bir GBDT, yani gradyan artırmalı karar ağacı kütüphanesi; 31 yaprak) 0.945968 aldı. Beklenenden düşüktü.

**Deney:** Ağaç derinliğini taradık:

| Derinlik | Kat-0 AUC |
|---|---|
| 1 | 0.944415 |
| **2** | **0.945697** |
| 4 | 0.944373 |
| 6 | 0.943683 |
| 8 | 0.943443 |

**Taktik:** `max_depth=2, num_leaves=4`. Sinyal büyük ölçüde tek tek özelliklerden ve ikili etkileşimlerden geliyordu. Derin ağaçlar gürültüyü ezberliyordu.

**Sonuç:** CV +0.00180 → ilk gönderim **0.94806**.

**Bu bize ne öğretti:** Basit doğrusal modeller ve "doğrusal model + üstüne sığ ağaç" yapıları da güçlü olacaktı. Nitekim sonradan Spline-LogReg ve Rich GLM, ağaç modelleriyle yarıştı.

---

### Aşama 3 — En büyük keşif: veriyi GPT-2 üretmiş (21 Kasım)

**Merak ettiğimiz şey:** Yarışma verisi, 20 bin satırlık gerçek bir veri setinden sentetik olarak üretilmişti. Nasıl üretildiğini anlarsak modelin neye bakması gerektiğini de anlarız.

**Bulgular (adli bilişim):**
- `velocity_score`, `merchant_risk_score`, `customer_age` gibi sütunlardaki değerlerin **%100'ü** orijinal verideki değerlerin kopyasıydı. `amount_usd`'nin %97'si, `account_balance_usd`'nin %85'i de öyle.
- Orijinal veride en iyi derinlik 1'di (saf toplamsal). Sentetik veride 2. Demek ki üretici, veriye kendi izlerini bırakmıştı.
- Bu, GReaT tarzı bir üreticinin işaretiydi: satırları **metin olarak yazan bir GPT-2**.

**Neden önemli:** GPT-2 sayıları rakam rakam, parça parça (token) yazar. "123.45" gibi bir sayının tam kısmı, ondalığı, onlar basamağı ayrı ayrı üretilir. Dolandırıcılık bilgisi de bu parçalara dağılmış olabilir.

**Taktik:** Her sayıyı parçalara böldük (`int`, `frac`, `div10`, `div100`, `snap`) ve her parçaya **nested target encoding** (iç içe hedef kodlama, TE) uyguladık. Sonuç 27 yeni özellik ([src/features_token27.py](../src/features_token27.py)).

**Sonuç:**
- Önce tam değer TE: 0.94955 (+0.00149 LB)
- Sonra token parçaları: **0.95111** (+0.00156 LB)
- Private'ta da tuttu: 0.94460 → 0.94640 → 0.94794. Projedeki **en büyük ve en sağlam** kazanç bu.

---

### Aşama 4 — İşe yaramayan özellik denemeleri (21–22 Kasım)

Çok şey denedik, çoğu zarar verdi. Hepsi [closed_ideas.md](closed_ideas.md)'de:

| Deneme | Sonuç | Neden |
|---|---|---|
| 14 alan bilgisi özelliği (oranlar, risk toplamları) | −0.00086 | Sığ ağacın zaten bulduğu sinyali bulandırdı |
| Orijinal 20 bin satırı eğitime eklemek | −0.00024 | Dağılım farklı (sentetik veride tutarlar daha düşük) |
| Zayıf sütunları silmek | −0.00044 | Etkileşimlerde sinyal taşıyorlardı |
| Kategorik ikili (bigram) TE'ler | −0.0004…−0.0010 | Çok varyanslı, ezber |
| Ekstra token parçaları, kantil binler | −0.00025 / −0.00008 | Token27 zaten kapsıyordu |

**Ders:** Bir özellik "mantıklı" görünse bile CV ölçmeden tutulmadı. Her deney tek şey değiştirdi.

---

### Aşama 5 — Model aileleri ve ilk stack (22 Kasım)

**Taktik:** Tek model yerine farklı hata yapan modeller:
- LightGBM, XGBoost, CatBoost (sığ ağaçlar)
- Spline + logit-TE lojistik regresyon (LR / LogReg, doğrusal model)
- PyTorch ResNet; Colab'da GPU ile RealMLP ve TabM (sinir ağları, NN)

**Karşılaştığımız sorun — RealMLP 0.9315 aldı.** Neden: kütüphanenin varsayılanı olan label smoothing (`ls_eps=0.1`), nadir sınıfta olasılıkları bozuyordu. `use_ls=False` ile 0.9502'ye çıktı. TabM'de de benzer bir bias hizalama hatası vardı.

**İlk stack:** Caruana tarzı açgözlü harman (her adımda skoru en çok artıran modeli ekleyen yöntem) ve logit uzayında stack → 0.95109.

**Karşılaştığımız sorun — zayıf model ağırlığı:** NN'e (sinir ağına) %25 ağırlık verilen bir karışım LB'de 0.95098'e düştü. Zayıf modele fazla güvenmek çeşitlilik kazancını yedi.

---

### Aşama 6 — Damıtma ve pruned41 tuzağı (22–24 Kasım)

**Taktik — öğretmen/öğrenci:** 6 modelli bir öğretmenin yumuşak tahminleri test satırlarına "sözde etiket" olarak verildi. Öğrenci modeller train + test toplam 1 milyon satırla eğitildi. → **0.95133**.

**Karşılaştığımız sorun — pruned41:**
- Optuna ile hiperparametre araması (HPO) ve özellik budama sonrası 41 özellikli bir set (`pruned41`) çıkardık. CV her modelde yükseldi.
- Ama LB **düştü**: 0.95133 → 0.95119.
- Teşhis: Hangi özelliklerin atılacağına **OOF (kat dışı tahmin) skoruna bakarak** karar verdik. CV artık tarafsız bir sınav değildi, seçimin içindeydi. Buna **seçim yanlılığı** denir.
- Karar: 51 özellikli tam sete (`full51`) döndük.

**Private'ta ne oldu:** pruned41 private'ta da geride kaldı (0.94817 vs 0.94820). Teşhis doğruydu.

**10 katlı damıtma v3 (Colab):** 60 model, LightGBM/XGBoost/CatBoost öğrenciler, pseudo ağırlık 0.85 → **0.95159**.

**Karşılaştığımız sorun — ikinci dereceden sızıntı:** Bir modelin OOF tahminini başka bir modelin başlangıç noktası (base margin / `init_score`) yapınca, ilk modelin diğer katlarda gördüğü bilgi sızıyordu. Çözüm: **iç içe (nested) 10×5 base margin**. Her dış kat için iç katlarda sıfırdan üretildi. Sonuç tek model rekoru: 0.950871.

---

### Aşama 7 — Zero-fraud zones (24 Kasım)

**Fikir (monya1'den):** Eğitim verisinde bazı bölgelerde hiç dolandırıcılık yok. Örneğin `merchant_risk_score < 13.1` ya da düşük velocity + düşük risk. Bu bölgeler 39.149 satır, 0 fraud.

**Taktik:** Testte bu bölgelere düşen satırları sıralamanın en altına itmek (logit −50).

**Sonuç:** CV +0.00008, LB +0.00007. Birebir uyum. Private: 0.94827 → 0.94830, küçük ama pozitif.

**Dürüst not:** Eşikler tüm eğitim verisine bakılarak seçildi. Yani CV'deki kazancın bir kısmı iyimser. Daha temiz yolu, eşikleri her kat içinde ayrı seçmekti.

---

### Aşama 8 — Duvar ve çözümü: topluluğun çalışmasını birleştirmek (27–28 Kasım)

**Sorun:** Kendi modellerimizle 0.9517 civarında tıkanmıştık. Yeni özellikler ve yeni modeller gürültü bandının altında kalıyordu.

**Fark ettiğimiz şey:** Topluluk, yüzlerce modelin OOF ve test tahminlerini dataset olarak paylaşmıştı. Çoğu bizimle **aynı kat bölmesini** kullanıyordu.

**Neden bu önemli:** Aynı bölmeyi kullanan OOF'lar sızıntısız birleştirilebilir. Her satırın tahmini, o satırı görmemiş bir modelden geliyor. Farklı bölmeler kullanılsaydı stack sızıntılı olurdu.

**Taktik:**
1. 20 public dataset + 1 notebook'tan ~385 üye, artı kendi 58 üyemiz.
2. **Parmak izi testi (ok42):** Her üyenin gerçekten aynı bölmeyi kullandığını kat başına AUC desenine bakarak doğruladık (kat 2 en iyi, kat 4 en kötü, yayılım > 0.004).
3. Nested olduğu belgelenmeyen stack/blend dosyalarını ve kendi yanlı üyelerimizi (pruned41, distill_v2) attık.
4. Rank → probit dönüşümü (sırayı normal dağılıma açmak), korelasyonu 0.9995'ten büyük kopyaları eleme.
5. L2 düzenlileştirmeli lojistik regresyon (C=0.03; küçük C = daha sade model). Stacker'ın kendisi **farklı bir bölmeyle** (seed 7) doğrulandı.
6. Üstüne zones.

**Sonuç:** CV 0.951094 → **0.952622** (+0.0015). LB **0.95299**, private 0.94921 (+0.00086). Kendi modellerimizden sonraki ikinci büyük sıçrama.

**İlginç bulgu:** En büyük ağırlıkları **GPT-2 tabanlı dil modeli (LM) üyeleri** aldı. Ağaç modellerinden farklı hatalar yapıyorlardı. Aşama 3'teki keşif burada da kendini gösterdi.

**Denenip bırakılanlar:**
- +6 banka daha (v2): +0.00003 → havuz doymuş.
- LightGBM stacker: 0.951928, LR'den kötü. Doğrusal stacker yeterliydi.
- Kendi GPT-2 dil modelimiz (Colab Defter 5): saniyede ~65 satır, 5 kat ~8–10 saat. Durduruldu.

**v3:** 3 public LM + 1 hibrit notebook eklenince 312 üye → CV 0.952720, LB **0.95311**, private 0.94929.

---

### Aşama 9 — Paylaşım ve topluluk (28–30 Kasım)

- **Notebook:** `s6e11-honest-stack-312-oofs-zero-fraud-zones` (v3'ün yeniden üretimi, LB 0.95309, private 0.94932).
- **Dataset:** `s6e11-own-oof-members` (58 kendi üyemiz, CC0).
- **Discussion:** Yöntem, CV vs LB grafiği, LM üyeleri bulgusu.
- Yorumlarda Soumit Ghosh ve Japan OpenData Lab zones'u sorguladı. "5 katta da 0 fraud" argümanımın zayıf olduğunu kabul edip düzelttik: Modelin o bölgelerde zaten kaç fraud beklediğine bakmak gerekiyordu.
- Başkalarının notebook'larında kredilendirildik (ör. monya1).

---

### Aşama 10 — Cilalama: v5–v8 (29 Kasım)

**Hedef:** Stack'i biraz daha sıkılaştırmak.

**Yapılanlar:**
- **Tam Newton lojistik regresyon:** (ikinci türevle tam çözüm) sklearn yerine kendi Newton-Cholesky çözücümüz, kat içi rank'ler üzerinde.
- **Pozitif sınıf ağırlığı (pw, *positive weight* = 6):** Dolandırıcılık örneklerine 6 kat ağırlık. Mantığı: AUC'deki ikilileri belirleyen asıl bölge, düşük olasılıklı satırlar. Ağırlık modeli oraya odaklıyor.
- **5 varyant ortalaması:** farklı link fonksiyonları (logit, probit) ve ağırlıklar (l6, u6, l10, h6, l3).
- Havuz **412 üyeye** çıktı (160 yeni public üye, hepsi parmak izi testinden geçti).
- **goodpjw2008'in iç içe LM stack'i** %30 oranında harmanlandı. Stacker girdisi yapılınca büyük negatif ağırlık aldı (ikinci dereceden kat etkisi işareti), bu yüzden dışarıdan pozitif harmanla eklendi.
- Test tarafında 50 üyenin tüm veriyle yeniden eğitilmiş (full-refit) tahminleri (CV bunu ölçemez, çünkü OOF'lar %80 veriyle üretilir) kullanıldı.

**Sonuç:** CV 0.952815, public **0.95339** (public rekorumuz). Private'ta ise **0.94917**: v3'ün (0.94929) altında.

---

### Aşama 11 — Sızıntı denetimi (29–30 Kasım)

Paylaşmadan önce "v8'de sızıntı var mı?" sorusunu ölçerek cevapladık.

| Kontrol | Bulgu | Karar |
|---|---|---|
| `own_lgb/xgb_pseudo_distill_v1` (v1/v3'te) | Öğretmenin test tahminleri **tüm katlarla** eğitilmiş → test üzerinden ikinci dereceden sızıntı | v8'den çıkarıldı. Discussion taslağına düzeltme yazıldı. |
| v8'deki damıtılmış öğrenciler | Öğretmen kat içi, ama öğretmenin girdisi olan temel modellerin test tahminleri tüm veriyle eğitilmiş | Etkisini ölçtük: 5 damıtılmış üye çıkınca CV −0.000022. Sızıntının üst sınırı bu. |
| Warm start | Soğuk başlangıç aynı sonucu verdi (0.952797) | Etkisiz |
| Zones | Eşikler tüm train'den seçildi | Notebook'ta açıkça yazıldı |

**Ders:** "Sızıntı yok" demek yerine sızıntı kanalını kapatıp farkı ölçmek. 0.000022 gibi somut bir sayı, tartışmayı bitirir.

---

### Aşama 12 — Son gün: yeni dosyalar ve 0.958'lik notebook'lar (30 Kasım)

**Yeni public üyeler:** kiza123123'ün 11 yeni modeli (hepsi parmak izi testinden geçti) seviye-2 testte **her katta** stack'i düşürdü (−0.00016). Reddedildi. Havuz doymuştu.

**0.958'lik "independent fold check" notebook'u:** İncelediğimizde:
- Kendi OOF AUC'si **0.952332**, bizden düşük.
- Başka bir kullanıcının public LB'de yüksek skor almış CSV'sini temel alıyor, üstüne küçük kaydırmalar ekliyor. Kaydırma çarpanları public skorlara bakılarak seçilmiş.
- Kendi holdout testinde bile değişiklikler negatif (−0.00005, −0.00013).
- Yani public LB'ye uydurulmuş. Kopyalamadık.

---

### Aşama 13 — Final seçim ve private sonuç (30 Kasım – 1 Aralık)

**Final seçim:** v8 ailesi + v6. Sayılan skor v6'nın private'ı: **0.94927**.

**Private'ta ne oldu:**
- Herkes düştü. Bizim dosyalarımız public'in ~0.004, CV'nin ~0.0036 altında. Private birincisi bile 0.95019.
- Public'te 700–1.000. sıralarda olan birçok takım private'ta ilk 100'e çıktı. LB'ye uydurulmuş notebook'ları kopyalayanlar düştü.
- **Sıramız 722 → 359.**

---

## 4. Private sonuçların analizi

### 4.1 Bütün gönderimler

| Dosya | Public | Private | Private ile olası sıra |
|---|---|---|---|
| v5 lowvar | 0.95301 | **0.94936** | ~281 |
| v7 grand | 0.95321 | 0.94933 | ~307 |
| Kaggle notebook (v3 kopyası) | 0.95309 | 0.94932 | — |
| v7 pure base | 0.95302 | 0.94930 | — |
| v3 | 0.95311 | 0.94929 | ~345 |
| v6 ✅ | 0.95327 | 0.94927 | **359 (gerçek)** |
| v5 championship | 0.95307 | 0.94927 | — |
| v8b | 0.95338 | 0.94923 | — |
| s8 pool v1 | 0.95299 | 0.94921 | — |
| v8d | 0.95334 | 0.94919 | — |
| v8a | **0.95339** | 0.94917 | ~427 |
| simple18 | 0.95283 | 0.94901 | ~526 |
| richglm + nestedbm + zones | 0.95167 | 0.94835 | — |
| 10f 55/35/10 + zones | 0.95166 | 0.94830 | — |
| 10f 55/35/10 | 0.95159 | 0.94827 | — |
| distill lgb/xgb 50/50 | 0.95133 | 0.94820 | — |
| distill v2 pruned41 | 0.95119 | 0.94817 | — |
| GPT-2 token parçaları | 0.95111 | 0.94794 | — |
| nested exact TE | 0.94955 | 0.94640 | — |
| sığ LGBM (ilk) | 0.94806 | 0.94460 | — |

### 4.2 Bu tablo ne söylüyor?

**1. Büyük adımlar private'ta tuttu.** Bütün gönderimlerde public ile private arasındaki korelasyon **0.95**. Token parçaları (+0.0015), damıtma ve stack (+0.0009) gibi büyük kazançlar private'ta da aynen göründü.

**2. Küçük adımlar gürültüydü.** Sadece stack dönemindeki 12 gönderime bakınca public-private korelasyonu **0.14**. Yani 0.9528 ile 0.9534 arasındaki public farkları neredeyse hiçbir şey söylemiyordu. v8a public'te en iyi, private'ta sondan ikinci.

**3. Public-private farkı stack döneminde biraz büyüdü** (ortalama 0.0031'den 0.0039'a). Olası sebepler: v5–v8'deki elle seçilen harman ağırlıklarının bir kısmı public skorlara bakılarak seçildi; full-refit test tahminleri CV'de doğrulanamıyordu. Bunu kanıtlayamayız, ama "CV'nin doğrulayamadığı her şey risk taşır" kuralına uyuyor.

**4. En iyi private'ı en sade aday aldı.** v5 lowvar: daha güçlü düzenlileştirme (C=0.012), hiçbir dış harman yok. Seçseydik sıra ~281 olurdu.

---

## 5. Başka ne yapabilirdik?

| Ne | Neden işe yarayabilirdi | Ne kazandırırdı (tahmin) |
|---|---|---|
| **Final seçimde sade/düşük varyanslı bir aday** (v5 lowvar veya v3) | Public'teki küçük farklar gürültüydü, sade model daha az risk taşıyor | ~80 sıra (359 → ~281) |
| **v5–v8'e harcanan zamanı kendi GPT-2 LM'imize vermek** | En çok ağırlığı LM üyeleri aldı; gerçek çeşitlilik oradan geliyordu. v8'in +0.0001'i gürültü altındaydı | Belirsiz; havuzdaki 5 public LM'e rağmen yeni bir LM +0.0001–0.0003 getirebilirdi |
| **Damıtmayı en baştan tam kat içi kurmak** | Öğretmenin test tahminleri de kat içinde üretilseydi pseudo_distill_v1 sızıntısı hiç olmazdı | Doğruluk değil, temizlik. Notebook düzeltmesine gerek kalmazdı |
| **Zones eşiklerini kat içinde seçmek** | CV'deki zones kazancı tam dürüst olurdu | Gerçek etkiyi daha doğru ölçerdik |
| **Public'i gürültü ölçüsüyle okumak** | Public'te ~1.000 fraud var. Seviye ±0.0032, iki benzer modelin farkı ±0.00018 oynuyor (simülasyon) | v8'in "daha iyi" olduğuna bu kadar güvenmezdik |
| **Daha erken topluluk OOF'larına bakmak** | Stack 27 Kasım'da başladı ve tek başına +0.0015 getirdi | Daha fazla zaman çeşitliliğe kalırdı |

---

## 6. Öğrendiklerimiz

1. **CV'ye güven, public LB'ye uydurma.** Projenin tamamında CV ile LB aynı yönde gitti. LB'ye bakarak ayar yapmadık. Sonuçta sıramız iki kat yükseldi; LB'ye uyduranlar düştü.

2. **Veriyi kimin, nasıl ürettiğini anla.** "GPT-2 üretmiş" bulgusu hem en büyük özellik kazancını (token parçaları) hem de stack'te LM üyelerinin neden en değerli olduğunu açıkladı. Bir saatlik adli bilişim, günlerce körlemesine özellik denemesinden değerliydi.

3. **CV'ye bakarak yapılan her seçim küçük bir sızıntıdır.** pruned41 bunu gösterdi. Çözüm: Seçimi bir bölmede yap, başka bir bölmede doğrula (stacker için seed 7 bölmesi gibi).

4. **Çeşitlilik, kopyadan değerlidir.** Farklı hata yapan modeller (LM, GLM, NN) aynı ailenin 10 kopyasından daha fazla katkı verdi.

5. **Ortak kat bölmesi topluluk çalışmasını birleştirilebilir kılar.** Baştan sabitlediğimiz `random_state=42` bölmesi, Aşama 8'in tamamını mümkün kıldı.

6. **Doygunluğu kabul et.** v2 (+0.00003), LGB stacker, yeni public üyeler, v5–v8 ince ayarları: hepsi gürültü bandı altında kaldı. Bunu erken görmek zaman kazandırır.

7. **Gürültü bandının altındaki fark gerçek değildir, public'te de.** Stack dönemi gönderimlerinde public-private korelasyonu 0.14'tü. Ayrıca bir skorun **seviyesi** (±0.0032 public'te) ile iki modelin **farkı** (±0.00018) çok farklı gürültü taşır; ikisini karıştırmamak gerekir.

8. **Sızıntıyı "yok" deme, ölç.** Kanalı kapat, farkı ölç, sayıyı yaz.

9. **CV'nin doğrulayamadığı her şeyi yaz.** Full-refit, elle seçilen ağırlıklar, tüm veriden seçilen eşikler. Bunlar risk; açıkça belirtmek hem dürüstlük hem de sonradan teşhis için gerekli.

10. **Hata kabul etmek güven kazandırır.** Discussion'da zones argümanını ve pseudo_distill_v1 sızıntısını düzelttik. Topluluk bunu olumlu karşıladı.

---

## 7. Bir sonraki yarışma için kontrol listesi

**İlk gün:**
- [ ] Kat bölmesini sabitle ve kaydet. Topluluğun yaygın bölmesiyle aynı olsun (genelde `SKF(5, shuffle=True, random_state=42)`).
- [ ] Adversarial validation: train/test aynı mı?
- [ ] Gürültü bandını ölç (aynı model, 5 seed).
- [ ] Veri sentetikse: orijinal veriyle karşılaştır, üreticinin izlerini ara.
- [ ] Derinlik taraması: sinyal ne kadar etkileşimli?

**Model geliştirirken:**
- [ ] Her deney tek bir şey değiştirsin, `progress.md`'ye yazılsın.
- [ ] Gürültü bandının altındaki kazancı tutma.
- [ ] Özellik seçimi / hiperparametre seçimi yapıyorsan, başka bir bölmede doğrula.
- [ ] Model çıktısını başka modele girdi yapıyorsan: nested mi?
- [ ] Damıtmada öğretmenin **test tahminleri de** kat içinde mi?

**Stack aşaması:**
- [ ] Topluluk OOF'larını erken tara; kat parmak izi testini uygula.
- [ ] Stacker'ı farklı bir bölmeyle doğrula.
- [ ] Doğrusal stacker ile başla; karmaşık stacker'ı ancak kazandırırsa kullan.

**Final seçim:**
- [ ] Biri en iyi CV, diğeri en sade/en düşük varyanslı aday olsun.
- [ ] Public'teki 0.0003'ten küçük farklara göre seçme.
- [ ] Hiçbir LB'ye uydurulmuş dosya seçme.

---

## 8. Dosya haritası

| Dosya | Ne |
|---|---|
| [progress.md](progress.md) | 89 deneyin tam günlüğü |
| [discoveries.md](discoveries.md) | Veri ve model keşifleri |
| [closed_ideas.md](closed_ideas.md) | Kapatılan fikirler ve nedenleri |
| [src/features_token27.py](../src/features_token27.py) | GPT-2 token parçası özellikleri |
| [src/16_pseudo_label_distill.py](../src/16_pseudo_label_distill.py) | Damıtma v1 (sızıntılı öğretmen burada) |
| [src/30_build_member_pool.py](../src/30_build_member_pool.py) | Public + kendi üye havuzu |
| [src/32_stack_final.py](../src/32_stack_final.py) | v3 stack |
| [src/49_v8_export_components.py](../src/49_v8_export_components.py) | v8 bileşenlerinin dışa aktarımı |
| [src/50_v8_distill_ablation.py](../src/50_v8_distill_ablation.py), [src/51_v8_leak_checks.py](../src/51_v8_leak_checks.py) | Sızıntı ölçümleri |
| [src/kaggle_nb_v8.py](../src/kaggle_nb_v8.py) | v8 notebook kaynağı (yayınlanmadı) |
| [kaggle_upload/](../metadata/) | Dataset, notebook, discussion taslakları |
| [colab_notebooks/](../notebooks/colab/) | Colab'da çalışan NN, damıtma ve LM defterleri |
| `submissions/` | Bütün gönderim CSV'leri |
