# Discoveries — Veri ve Modelleme Keşifleri

> Ne işe yaradı, ne bulundu ve **neden**?

## Adım 0–2: İlk EDA & Adversarial Validation (2026-11-21)
1. **Veri Boyutu ve Dengesizlik (Kart B + Kart E):**
   - Train: **699,960 satır × 26 sütun** (`id` + 24 özellik + `is_fraud`).
   - Test: **299,984 satır × 25 sütun**.
   - `is_fraud = 1` sayısı **11,689** → pozitif oran **%1.6700** (`0.016700`). Ciddi dengesizlik var; ROC AUC yanında mutlaka **Average Precision (AP)** izlenecek `[K6]`.
2. **Train–Test Dağılımı Kusursuz (Adversarial Validation `[K7]`):**
   - `Adversarial ROC AUC = 0.49890` (~0.50) → Train ve test aynı dağılımdan geliyor, drift yok.
   - `ID -> is_fraud AUC = 0.49855` → ID / satır sırası sızıntısı yok, `id` atılacak.
   - Sonuç: `StratifiedKFold(5, shuffle=True, random_state=42)` (`folds/folds.npy`) güvenilir CV şemamız.
3. **Veri Temizliği:**
   - Hem train hem testte **%0.0 eksik değer (NaN)**, kopya sütun yok, sabit sütun yok, kategoriklerde testte görülmemiş yeni etiket (`unseen_te`) **0**.
4. **Tuzak Uyarısı — Nadir Bool Bayrakları (`[FS §3.2]`):**
   - `is_ai_generated_scam_attempt` (%99.7 False / %0.3 True), `billing_shipping_mismatch` (%98.7 False), `ip_country_mismatch` (%98.4 False), `is_foreign_transaction` (%98.3 False), `used_vpn` (%96.6 False).
   - Bunlar yarı-sabit filtresiyle **ASLA atılmamalı**; %1.67'lik fraud hedefi için kritik sinyal taşıyabilirler.
5. **Adım 4 (Ön İşleme) Notları:**
   - Aşırı sağa çarpık sayısallar: `account_balance_usd` (`skew=14.44`), `amount_usd` (`skew=7.00`), `cvv_retry_count` (`3.32`), `prior_disputes` (`2.38`), `hours_since_last_txn` (`1.82`). GBDT'de şart değil ama Doğrusal/NN modellerde **`log1p` / Yeo-Johnson + scaling** zorunlu `[FE §11]`.
   - Sayısallar arası doğrusal korelasyon `|r| >= 0.80` olan çift yok → çoklu doğrusal bağlantı sorunu yok.
6. **Adım 5 (FE) Notları:**
   - 5 kategorik (`merchant_category` 12, `device_type` 8, `card_type` 5, `auth_method` 5, `channel` 5) + 6 bool + düşük kardinaliteli kesikli sayısallar (`cvv_retry_count`, `prior_disputes`, `txn_count_last_24h`, `time_of_day_hour`, `day_of_week`) → kategorik etkileşimler + nested 5-kat TE + frekans encoding için ideal.
   - Henüz orijinal veri seti (`Credit Card Fraud Detection 2026`) `data/` içine eklenmedi → Kart H adli bilişimi (snap, frekans oranı, orijinal öncüller, GReaT kontrolü) orijinal CSV gelince yapılacak.

## Adım 2.5: Hedef Analizi ve Etkileşim Derinliği Testi (2026-11-21)
1. **KIRILMA NOKTASI KEŞFİ — Sığ Ağaç / Düşük Etkileşim Yapısı (`[D3]`):**
   - Kat-0 hızlı derinlik taraması (LightGBM, `lr=0.05`, max 1500 ağaç):
     - `max_depth=1 (leaves=2)`: **0.944415** (`best_iter=1500` — henüz durmadı!)
     - `max_depth=2 (leaves=4)`: **0.945697** (`best_iter=1483`) ← **AÇIK ARA EN İYİ!**
     - `max_depth=4 (leaves=16)`: 0.944373 (`best_iter=662`)
     - `max_depth=6 (leaves=63)`: 0.943683 (`best_iter=372`)
     - `max_depth=8 (leaves=63)`: 0.943443 (`best_iter=216`)
   - **Yorum:** Varsayılan derin GBDT'ler (`depth=6–8`) bu veride aşırı uyum yapıyor! Sinyalin ana gövdesi **ana etkiler (depth=1)** + **ikili etkileşimler (depth=2)**!
   - **Strateji etkisi:**
     - Sığ GBDT'ler (`max_depth=2, 3`) + yüksek iterasyon + güçlü düzenlileştirme ana silahımız olacak.
     - Doğrusal / Spline / GAM / WoE modelleri ve **Base Margin (`init_score`)** (doğrusal+spline tahmini üzerine sığ ağaç!) çok güçlü olacak `[D5]`.
     - Açık ikili etkileşim özellikleri (`FE`) çok yüksek potansiyel taşıyor.
2. **6 Bool Bayrağının Tamamı Güçlü Lift Taşıyor (Taban: %1.67):**
   - `ip_country_mismatch`: %16.50 (**9.88x**), `is_ai_generated_scam_attempt`: %15.22 (**9.12x**), `billing_shipping_mismatch`: %12.99 (**7.78x**), `is_foreign_transaction`: %12.57 (**7.53x**), `used_vpn`: %6.55 (**3.92x**), `is_new_merchant`: %4.73 (**2.83x**).
3. **Sayısal Tek Değişkenli AUC Liderleri:**
   - `merchant_risk_score` (0.7489), `velocity_score` (0.7108), `cvv_retry_count` (0.7081), `customer_age` (0.6247, `+`), `txn_count_last_24h` (0.6203, `+`), `hours_since_last_txn` (0.5682, `-`), `amount_usd` (0.5449, `+`), `prior_disputes` (0.5322, `+`).
4. **Kategorik Liderler:**
   - `merchant_category`: Gift Cards (%7.30, 4.37x), Crypto Exchange (%6.53, 3.91x), Gaming (%5.51, 3.30x) vs Online Retail/Groceries (%1.11).
   - `auth_method`: No Authentication (%6.44, 3.86x) vs Biometric (%0.50, 0.30x) → **13 kat fark**.
   - `channel`, `device_type`, `card_type`: tek başına zayıf (0.87x–1.14x).

## Adım 2.6 + 3.5: Sentetik–Orijinal Adli Bilişim ve Hata Analizi (2026-11-21)
1. **ORİJİNAL VERİDE SİNYAL `max_depth=1` (TOPLAMSAL)! (`[D3]`):**
   - `credit_card_fraud_2026.csv`: **20,000 satır × 26 sütun** (tüm 24 özellik birebir aynı; fazladan `transaction_id`, fraud oranı `%1.695` vs train `%1.670`).
   - Orijinal veride 5-fold LGBM derinlik testi:
     - `max_depth=1`: **0.944352** ← EN İYİ!
     - `max_depth=2`: 0.942218 | `max_depth=4`: 0.934986 | `max_depth=6`: 0.925081
   - **Kritik Çıkarım:** Orijinal veride hedef toplamsal (`depth=1`), sentetik train'de ise `depth=2` (`0.9478`) açık ara üstün → **Sentetik üreticinin (GReaT/LLM benzeri) güçlü ikili/frekans artefaktları var!**
2. **GReaT / Token Üretici Parmak İzi (`[D3.2]`):**
   - `velocity_score`, `merchant_risk_score`, `txn_count_last_24h`, `card_age_months`, `customer_age` değerlerinin **%100.0'ı**, `hours_since_last_txn` (%99.6) ve `distance_from_home_km` (%99.5) neredeyse tamamen orijinal değer kümesinden!
   - Çok basamaklı sayılarda yeni sentetik değer üretilmiş: `amount_usd` %97.4 orijinalde, `account_balance_usd` %84.8 orijinalde (`%15.2` yeni sentetik sayı!).
   - **Büyük Dağılım Kayması (Düşük sıcaklık örneklemesi parmak izi):** Risk bayrakları ve tutarlar sentetik veride çok daha düşük ortalamalı (`amount_usd` 132.4 → 79.9; `account_balance_usd` 3317 → 2065; `is_foreign` %6.2 → %1.7; `is_ai_scam` %1.9 → %0.3).
   - **Strateji:** Orijinal satırları doğrudan eklerken dağılım kaymasına dikkat (CV ile ölçülecek); ama **orijinal öncüller, `is_in_orig`, snap+fark, `syn/orig` frekans oranları ve orijinalde eğitilmiş `depth=1` model tahmini** sızıntısız ve çok yüksek potansiyelli!
3. **Hata Analizi & Risk Toplamı:**
   - `risk_sum` (6 bool toplamı): `0→%0.70`, `1→%3.61`, `2→%18.18`, `3→%51.89`, `4→%83.93`, `5→%100.00` — mükemmel monoton sinyal!
   - `time_of_day_hour` (%1.44–%1.83) ve `day_of_week` (%1.58–%1.78) tek başına neredeyse düz/gürültü.
   - `cvv_retry_count`: `0→%0.93`, `1→%8.75`, `2→%41.73`, `3→%36.00`.
   - `txn_count_last_24h`: `0→%0.23`'ten `11→%22.22`'ye sert artış!
   - İlk gönderim `lgb_shallow_v1_5seed`: **CV `0.947749` → Public LB `0.94806`** (mükemmel CV–LB uyumu).

## Adım 5 — FE Tur 2: İKİNCİ BÜYÜK KIRILMA NOKTASI! (2026-11-21)
1. **ALTIN KEŞİF — `nested_te_exact_nums` (+0.001088 AUC, +0.005480 AP!):**
   - 7 sürekli sayısal sütunu (`merchant_risk_score`, `velocity_score`, `customer_age`, `amount_usd`, `hours_since_last_txn`, `distance_from_home_km`, `account_balance_usd`) **birebir exact string değer** olarak görüp tamamen sızıntısız **Nested 5-Kat Target Encoding (`smooth=20`)** uygulamak tek hamlede:
     - OOF ROC AUC: `0.947768 → 0.948856` (**+0.001088**, seed gürültü bandının **5 katı!**)
     - OOF AP: `0.516188 → 0.521668` (**+0.005480!**)
   - **Neden?** Sentetik üretici (GReaT/LLM benzeri), orijinal 20k satırdan belirli exact sayı değerlerini tekrar üretirken o değerlerin kendi yerel fraud olasılıklarını da taşıyor (`[D3]`). Normal ağaç bölmesi (`x > t`) bunu göremezken Exact-Value TE her tekil sayının nokta-atışı riskini açığa çıkarıyor!
2. **İnce Bölme Doğrulaması (`max_bin` `[D3]`):**
   - `max_bin=255 → 1023 → 4095`: `0.947768 → 0.947890 → 0.947931` (`+0.000163`). Bu da exact/ince sayısal değerlerin sinyal taşıdığını ikinci bağımsız yoldan doğruluyor!
3. **Diğer Kritik Öğrenimler:**
   - Orijinal 20k satırı doğrudan eğitime eklemek (`w=1.0` ve `w=0.3`) dağılım kayması yüzünden zarar verdi (`-0.00029 / -0.00024`) → satır olarak değil, **sütun (exact-value `orig_te` / snap TE)** olarak kullanacağız!
   - Düşük gain'li 5 sütunu (`device_type, channel, time_of_day_hour, card_type, day_of_week`) atmak CV'yi `-0.000440` düşürdü → gürültü değiller, saklanacaklar!
   - Kategorik/bool bigram TE (`-0.00037`) ve tek başına `risk_sum` (`-0.00005`) zarar verdi → ağaç ikili kategorik/bool etkileşimlerini zaten kendi bölmelerinde yakalıyor.

## Adım 5 — FE Tur 3: `0.949014` Yeni Rekor & GPT-2 Sayı Token Parçaları Keşfi! (2026-11-21)
1. **Yeni Rekor (`0.949014`):** `exact7_plus_snap_round0` (`+0.000158` daha, üstelik `max_bin=4095` frenine rağmen!).
2. **Gain Teşhisi — Hangi TE Sütunları Taşıyor?**
   - `te_merchant_risk_score` (**24,248**), `te_customer_age` (**18,293**!), `te_velocity_score` (**4,980**).
   - **Kritik Keşif:** `te_round0_amount_usd` (**2,258**) ve `te_round0_account_balance_usd` (**1,989**), birebir exact değerlerinin (**791** ve **657**) **3 katı gain** aldı!!
   - **Neden (`[D3.2]` S6E9 dersi)?** GPT-2/GReaT sayıları **tam kısım (`floor`)** + **ondalık/kuruş kısmı (`frac`)** + **önek token'ları (`prefix`)** şeklinde ayrı token'lar olarak yazıyor! `round0` bu tam kısım token'ını yakaladığı için patladı!
3. **Diğer Bulgular:**
   - Exact TE varken `max_bin=4095` hafif zarar verdi (`-0.00008`), çünkü TE sütunları zaten ince sinyali taşıyor → `max_bin=255` daha temiz!
   - Orijinal 20k verinin `orig_te` / Bayesyen öncülü zarar verdi (`-0.00018 / -0.00028`) — çünkü orijinal veride sadece 339 fraud satırı var (çok yüksek varyans) ve dağılım kaymış!
   - İlk LB teyidi: `lgb_r2_nested_te_exact_nums` **CV `0.948856` → Public LB `0.94955`** (`+0.00149` LB sıçraması!).

## Adım 5 — FE Tur 4: ÜÇÜNCÜ BÜYÜK KIRILMA NOKTASI — `0.950360` BARAJI YIKILDI!! (2026-11-21)
1. **DEV REKOR (`0.950360` AUC | `0.528408` AP):**
   - `gpt2_token_parts_d2` (27 GPT-2 sayı token parçası Nested 5-Kat TE: `exact`, `int_part`, `frac_part`, `snap`, `div10`, `div100`):
     - `0.949014 → 0.950360` (**`+0.001346` AUC** ve **`+0.00725` AP** daha!!).
     - İlk standart baseline (`0.945968`) ile fark artık **`+0.004392` AUC** ve **`+0.0272` AP**!
2. **Kanıtlanmış Mekanizma (GPT-2 / GReaT Tokenization `[D3.2]`):**
   - `te_int_merchant_risk_score` (**44,178** gain vs exact 2,342 → **19 kat**!),
   - `te_int_velocity_score` (**24,621** gain vs exact 1,558 → **16 kat**!),
   - `te_customer_age` (**17,742**), `te_int_amount_usd` (**2,790**), `te_int_account_balance_usd` (**2,479**),
   - **Çarpıcı kanıt:** `te_frac_hours_since_last_txn` (**2,340** gain!) ve `te_frac_amount_usd` (**1,238** gain!) — yani tek başına ondalık/kuruş token'ları bile güçlü fraud sinyali taşıyor!
3. **Derinlik Kontrolü:** Yeni özelliklerle bile `max_depth=2` (`0.950360`) hâlâ en iyi; `max_depth=1` (`0.949982`) ve `max_depth=3` (`0.949882`) harika çeşitlilik adayları.
4. **Smoothing Kontrolü:** `m=20` (`0.950360`), `m=30` (`0.950119`)'dan daha iyi → daha düşük/orta smoothing (`m=5, 10, 15`) de Tur 5'te test edilecek.

## 2. Gün — Model Ailesi #2 (Spline + Logit Token-TE LogReg) & İlk Stacking Sıçraması! (2026-11-22)
1. **Doğrusal Modelde +0.008374 AUC Mucizesi (`0.941780 → 0.950154`):**
   - Kılavuz Adım 4 kurallarıyla (`[FE §17.4]` B-Spline + `[FE §9.3][D3.2]` Logit(27 GPT-2 Token TE) + OHE) düz bir Lojistik Regresyon tek başına **`0.950154`** AUC (AP `0.526015`) vurdu — neredeyse şampiyon LightGBM (`0.950360`) gücünde!
   - Bu, verinin çekirdek yapısının gerçekten **toplamsal (log-odds) + GPT-2 token parçaları** olduğunu 3. bağımsız yoldan kanıtladı.
2. **Çeşitlilik & Deotte 2026 Logit+L2 Stacker Kanıtı (`[D4]`):**
   - LGBM (`0.950360`) vs Güçlü LogReg (`0.950154`) OOF korelasyonu **`0.98709`**.
   - İkisinin aynı 5 kat üzerindeki Logit + L2 LogReg stack'i: **OOF AUC = `0.950688` (`+0.000328`!) | OOF AP = `0.529815` (`+0.00141`!)** → Yeni genel rekor!

## 2. Gün — 3 Model Ailesi (LGBM + Spline-LogReg + PyTorch ResNet) Stacking Zaferi! (2026-11-22)
1. **PyTorch Wide&Deep Tabular ResNet (`nn_resnet_token_te_v1`):**
   - Ham OOF AUC `0.949357`, kat-zscore logit AUC `0.949622`, kat ortalaması `0.949731`.
   - Korelasyon: vs LGBM **`0.97982`**, vs LogReg **`0.98254`** — en düşük korelasyonlu aile!
   - Core-3 L2 LogReg stacker'da **LGBM (`0.929`), PyTorch ResNet (`0.675`), LogReg (`0.561`)** ağırlığı aldı (tekil skoru LogReg'den düşük olsa da düşük korelasyonu sayesinde daha yüksek katsayı aldı `[D4]`).
2. **Caruana (CV-içi ROC-AUC Optimizasyonu `[K10]`) > LogReg Stacker (LogLoss):**
   - Core-3 Caruana (ham logit): **`0.950883`** (`50% LGBM + 25% LogReg + 25% PyTorch NN`) — en iyi tek modelden **`+0.000523` AUC**!
   - 11-Model 3-Aile Caruana (`logit_foldnorm`): **`0.950937`** (`+0.000577`!) — `lgb_r5_base_margin` (`0.271`), `lgb_r5_bpe` (`0.238`), `nn_resnet` (`0.220`), `lgb_r4_d2` (`0.133`), `lgb_r5_counts` (`0.120`), `lgb_fe3_forensics` (`0.018`).
   - *Kılavuz notu `[D4]` (`m1` deneyi):* `logit_foldnorm` kat-ölçek kaymasını düzelterek CV'yi `0.950880 → 0.950937` artırdı; test tahminleri zaten 5 kat ortalaması olduğu için kalibrasyonlu CV ile kalibrasyonsuz CV doğrudan kıyaslanmaz, ikisi de tutarlı kazanç gösteriyor.

## 2. Gün — Altın Değerinde Sızıntı Teşhisi (LB `0.95109` vs `0.95111`)! (2026-11-22)
- `stack3fam_caruana_logit_foldnorm` CV `0.950937` olmasına rağmen LB `0.95109` geldi (tek model `lgb_r4_gpt2_token_parts_d2`: CV `0.950360` → LB `0.95111`).
- **Yakalanan 2 Kök Neden (Kılavuz `[K7][D4]`):**
  1. **`lgb_r5_base_margin_over_logreg` 2. Derece OOF Sızıntısı:** Düz 5-fold `lr_oof` başka bir modelin eğitiminde `init_score` yapıldığında, `tr_i` katlarındaki LogReg tahminleri `y[va_i]` bilgisini dolaylı olarak görmüş olur (nested 5×5 OOF gerekir `[K7]`)! Bu yüzden stacker `base_margin`'e sahte şekilde **1. sıradan %27.1 ağırlık** verdi!
  2. **`logit_foldnorm` CV Şişirmesi (`[D4] m1`):** Kat bazlı normalizasyon, zayıf olan NN'in (`0.94936`) CV'sini şişirip ona %22 ağırlık verdi, şampiyon LGBM ise sadece %13.3 ağırlıkta kaldı!
- **Düzeltme Kuralı:** `lgb_r5_base_margin_over_logreg` stacking havuzundan **tamamen çıkarıldı**, XGBoost'tan da `base_margin` kaldırıldı; bundan sonra yalnız **%100 temiz L1 modeller** ve **ham logit (kalibrasyonsuz)** üzerinden dürüst stacking yapılacak!

## 2. Gün — DÖRDÜNCÜ BÜYÜK KIRILMA: Deotte `[D5]` Yumuşak Pseudo-Label & Damıtma! (2026-11-22)
1. **LB `0.95098` Teşhisi (`stack_clean_core5_caruana`):**
   - Hiçbir kod/sızıntı hatası yok; Core-5 Caruana 5/5 katı ve 200 adet 60k Public-LB simülasyonunun **%94.0'ını** kazandı.
   - Ancak Public LB yalnızca ~60k satır (~1,000 fraud); tek LGBM şanslı bir kuyrukta (`0.95111`) otururken, %25 ağırlık alan daha zayıf PyTorch ResNet (`0.94936`) o 60k alt-kümede Public LB'yi aşağı çekti.
2. **Çözüm — Bilgiyi Zayıf NN'den Güçlü GBDT'ye Damıtmak (`src/16_pseudo_label_distill.py` `[D5]`):**
   - Öğretmen: 5 aileden 6 temiz L1 modelin sabit 0-parametreli eşit logit ortalaması (`OOF AUC = 0.950752 | AP = 0.531317`).
   - Öğrenciler 1M satırda (`X_train` gerçek `y` w=1.0 + `X_val` öğretmen OOF w=0.5 + `X_test` öğretmen test w=0.5) yumuşak cross-entropy hedefiyle eğitildi (`y_val` erken durdurmada kullanılmadı):
     - **`lgb_pseudo_distill_v1`**: **OOF AUC = `0.950726` (`+0.000366`!) | AP = `0.532538` (`+0.00413`!)**
     - **`xgb_pseudo_distill_v1`**: **OOF AUC = `0.950774` (`+0.000592`!) | AP = `0.531894`** — **tek başına 6-model öğretmeni geçti!**
   - **Saf Damıtılmış GBDT (`50% LGBM-PL + 50% XGB-PL`):** **OOF AUC = `0.950819` | AP = `0.532651` (Tüm zamanlar AP rekoru!) | 5/5 kat galibi** — zayıf NN ağırlığı olmadan 5 ailenin bilgisini saf güçlü GBDT'de topluyor!
   - **Damıtılmış 4-Aile (`35% LGBM-PL + 35% XGB-PL + 15% LogReg + 15% NN`):** **OOF AUC = `0.951048` | AP = `0.532553` | 5/5 kat galibi!**
   - *Titizlik Notu:* `X_test` için 5-kat ortalamalı `p_teacher_pred` kullanıldı (testte sıfır sızıntı + daha güçlü öğretmen; ama yerel CV'de `X_test` üzerinden ufak 2. derece iyimserlik payı olabilir — bir sonraki turda kat-bazlı `p_teacher_pred_k` ile bunu da ölçeceğiz).
   - **Public LB Doğrulaması:** `distill_lgb_xgb_50_50` → **`0.95133`** (`+0.00022` YENİ PUBLIC LB REKORU!), `distill_all_families_v1` → **`0.95121`** (`+0.00010` LB).

## 2. Gün — Adım 6 Özellik Seçimi (`[FS]` Gain + OOF Permütasyon Budaması) Zaferi! (2026-11-22)
1. **51 Özellikten 41–45 Özelliğe Budama Yeni Damıtmasız Rekor Kırdı (`19_step6_feature_selection_and_fe.py`):**
   - Aynı parametrelerle baz 51 özellik (`0.950206`) → 6 negatif/sıfır permütasyonlu sütun atılınca (`45 özellik`, `lgb_s6_prune_perm_le0`) **`0.950365` | AP `0.529217` (Yeni tek-model AP rekoru!)** → en zayıf 10 sütun atılınca (`41 özellik`, `lgb_s6_prune_bot10`) **`0.950383` (+0.000177 — Yeni Damıtmasız Tek-Model Rekoru!)**.
   - **Atılan 10 gürültülü/fazlalık sütun:** `te_int_distance_from_home_km`, `te_div100_account_balance_usd`, `distance_from_home_km`, `day_of_week`, `te_frac_velocity_score`, `time_of_day_hour` (`perm <= 0`) + `card_age_months`, `account_balance_usd`, `te_frac_merchant_risk_score`, `te_account_balance_usd`.
2. **FE Tavanı Netleşti:** Ekstra 17 kesir/round1 token (`0.949953`), çok ölçekli kantil binning TE (`0.950130`) ve top-6 ikili etkileşim TE (`0.949830`) hep CV düşürdü → **FE aşaması tamamlandı; 41–45 budanmış Token27 çekirdeğiyle Adım 7 (Optuna HPO)'ya geçiyoruz!**

## 2. Gün — Colab Pro GPU (`RealMLP` & `TabM`) Altın Teşhisi! (2026-11-22)
1. **`RealMLP` v1 Neden `0.9315` Çıktı? (Label Smoothing Tuzağı!):**
   - `RealMLP_TD_Classifier` varsayılan **`use_ls=True, ls_eps=0.1`** ile geliyor! Bu ayar `y=0` hedefini `0.05`'e çekiyor (`%1.67` fraud oranının **3 katı!**).
   - Kanıt: `min=0.0296`, `p50=0.0376–0.0435`, `mean=0.0524` — tüm düşük riskli işlemler `0.03–0.04` havuzuna ezilmiş!
   - Buna rağmen Kat 2'de `AP = 0.5348` vurdu → **`use_ls=False, ls_eps=0.0`** ile v2'de gerçek potansiyeline çıkacak!
2. **`TabM` v1 Zaten Kat İçi `0.950143` Canavarı Çıktı!**
   - Kat bazlı AUC'lar: `0.94902, 0.95084, 0.95524 (AP=0.54585!), 0.95067, 0.94495` → **5-kat ortalama = `0.950143` | Logit Corr vs LGBM = `0.96135`!!**
   - Birleşik OOF'un `0.94766` görünmesinin tek sebebi, AUC erken durdurmada Kat 3 (`mean=0.0112`) ile Kat 4 (`mean=0.0202`) arasında olasılık ortalamasının kayması!
   - Buna rağmen ham `TabM` v1 bile %15 ağırlıkla tekil LGBM'i `0.950360 → 0.950469` (`+0.00011` AUC, `+0.00073` AP) yükseltti!
   - **v2 Düzeltmesi:** `val_bce` erken durdurma + sıfır-sızıntılı `X_train` bias hizalaması (`brentq`) + 2-seed/kat + Adım 6 budanmış 41 özellik (`s6e11_colab_pro_realmlp_tabm_v2.ipynb`).

## 2. Gün Gece — BÜYÜK DERS: Özellik Seçimi CV Aşırı Uyumu (`pruned41` vs `full51`)! (`[FS giriş][K7]`)
- **Kusursuz Monoton LB Kanıtı:**
  - `%100 full51` + Öğretmende CatBoost (`distill_lgb_xgb_50_50`): **Public LB = `0.95133`**
  - `%80 full51` + `%20 pruned41 NN` (`distill_v1_plus_nnv2_80_20`): **Public LB = `0.95131`**
  - `%0 full51 / %100 pruned41` + CatBoost'suz (`distill_v2_lgb_xgb_5050`): **Public LB = `0.95119`** (`-0.00014`!)
  - `%0 full51 / %100 pruned41` + CatBoost'suz (`distill_v2_super5_blend`): **Public LB = `0.95114`** (`-0.00019`!)
- **Kök Neden (Ders Kitabı `[FS giriş][K7]`):**
  1. Adım 6'da `perm_auc_drop`'u **tüm 5 OOF katı** üzerinde hesaplayıp en zayıf 10 sütunu (`account_balance_usd`, `te_account_balance_usd`, `distance_from_home_km`, `card_age_months`, `time_of_day_hour`, `day_of_week`, `te_frac_velocity_score`, `te_frac_merchant_risk_score` vb.) attık; sonra Optuna ve Damıtma v2'yi aynı 5 katta değerlendirdik → **Özellik Seçimi Yanlılığı (Selection Bias)** yerel CV'yi `+0.00015` şişirirken, görülmemiş test verisinde bu 10 sütunun gerçek sinyali kayboldu! (Aynısı 1. günde `drop_weak5` ile `-0.00044` olarak yaşanmıştı.)
  2. Damıtma v2'de **CatBoost** da öğretmenden çıkarılmıştı (oysa v1'de `cat_token27_d3` + `cat_token27_d4` vardı!).
- **Kesin Strateji (3. Gün — Yarın):**
  - **`full51` geri dönüyor — HİÇBİR ham/token sütunu atmıyoruz!**
  - **Damıtma v3 (`full51` + 6-Aile Öğretmen + 10-Fold!)** → Öğretmende `full51` LGBM + `full51` XGB + `full51` CatBoost (`d3, d4`) + `full51` LogReg + `RealMLP-v2` + `TabM-v2`, öğrencilerde ise **10-Fold `full51` LGBM-PL + XGB-PL + CatBoost-PL** (`%90` veriyle Token TE)!

## 3. Gün — İKİ YENİ KIRILMA: Sızdırmasız 5×5 Nested Base Margin (`0.950573`!) & `W_PSEUDO = 0.85`! (2026-11-23)
1. **`lgb_full51_nested_basemargin_v1` — YENİ DAMITMASIZ TEK-MODEL REKORU (`0.950573`!):**
   - `%100 full51` üzerinde, her dış kat içinde 5 iç katla üretilmiş **sıfır-sızıntılı** Spline-LogReg `init_score` üzerine sığ LGBM (`depth=2`, yalnız 150–977 ağaç, tek seed!) → **OOF AUC = `0.950573` (`+0.000213` vs baz `full51` LGBM `0.950360`!)**, üstelik LGBM ile korelasyonu sadece **`0.98732`**!
   - **Neden (`[D5]`):** Pürüzsüz toplamsal log-odds yapısını Spline-LogReg sırtlıyor; sığ ağaçlar tüm kapasitesini yalnızca doğrusal-olmayan etkileşim artıklarına (`residuals`) harcıyor!
2. **Damıtma Pseudo-Ağırlık Taraması (`w_pseudo = 0.25 → 0.50 → 0.85`):**
   - Kat 0+4 üzerinde `w = 0.25 → 0.50 → 0.85`:
     - `LGBM-PL`: `0.947239 → 0.947431 → 0.947718` (**`+0.000287` vs v1'deki `0.50`!**)
     - `XGB-PL`: `0.947429 → 0.947624 → 0.947872` (**`+0.000248` vs v1'deki `0.50`!**)
   - **Neden:** `%1.67`'lik dengesiz veride sert `0/1` etiketler ağaçlar için çok gürültülü; 6-aileli öğretmenin yumuşak olasılıklarına `w = 0.85` ağırlık vermek öğrencinin öğretmendeki ince sıralama bilgisini çok daha iyi emmesini sağlıyor! Defter 3B doğrudan **`W_PSEUDO = 0.85`** ile güncellendi!

## 4. Gün — `0.95159` Kişisel Rekor & `0.955+` Liginin Sırrı Çözüldü (`[D3.2]` Target-First GPT-2 + Zero-Fraud Zones)! (2026-11-24)
1. **10-Fold `full51` Damıtma v3 Public LB Zaferi:** `sub_10f_full51_55lgb_35xgb_10cat.csv` → **Public LB `0.95159`** (`+0.00026` vs 5-Fold `0.95133`!).
2. **`0.9516` → `0.955+` Arasındaki `+0.0035–0.0040` Sıçramanın Gerçek Kaynağı (`[D3.2]`):**
   - **A) Target-First Causal `GPT-2` (Bayes Teoremi Üretici Sınıflandırıcı `[D3.2]`):** Satırları `is_fraud` **en başta** olacak şekilde metne döküp (`"is_fraud is 1, ..."` vs `"is_fraud is 0, ..."`), `GPT-2` dil modelini causal LM kaybıyla ince ayarlayıp çıkarımda $\log P(x \mid y=1) - \log P(x \mid y=0)$ hesaplamak! Sentetik veri zaten GPT-2/GReaT ile üretildiği için bu yöntem veri üreticisinin **tam bileşik BPE token dağılımını tersine çeviriyor** — hiçbir tablo GBDT/MLP'nin tek başına yaklaşamadığı `+0.0030–0.0040` AUC getiriyor!
   - **B) 4 Sıfır-Fraud Bölgesi Doğrulandı (`train.csv`):** `39,149` satırın (%5.59) içinde **sıfır (`0`) fraud** var! Bizim kendi `0.95159` OOF'umuzda bile `score[zones] -= 50` tek satırda **`0.950877 → 0.950961` (`+0.000084` AUC)** ekledi!
   - **C) Uyarı (`[K7]`):** Public notebook'taki `V43 + 0.25*(V43-V42)` kısmı OOF'suz LB-probing ekstrapolasyonu (Private LB riski). Biz kendi CV-doğrulanmış **Target-First GPT-2** + kendi **10-Fold `full51` GBDT/GLM/NN (`0.95159`)** + **Zero-Fraud Zones** birleşimiyle temiz yoldan `0.955+` ligine çıkacağız!
