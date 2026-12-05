# Kaggle Yarışma Playbook'u (4 Kılavuzdan Çekirdek Kurallar)

Bu dosya dört çalışma kılavuzunun (**Yol Haritası**, **Kaggle Ustalık Kılavuzu**, **Feature Selection**, **Feature Engineering**) yarışma sırasında uygulanacak somut kurallarını tek yerde toplar.

---

## Değişmez Kurallar (Her Adımda)
1. **Sıfır Veri Sızıntısı `[FE §19][FS giriş][K7]`:** Her öğrenilen şey (imputation, encoding/TE haritası, $\lambda$, capping sınırları, scaler, seçilen özellikler) **yalnız eğitim katında fit edilir**, doğrulama ve teste `transform` edilir.
2. **Ortak Katlar `[K7][D4]`:** Tüm modeller (yerel CPU, Kaggle GPU, public notebook yeniden koşuları) **birebir aynı `folds/folds.npy`** dosyasını kullanır: `StratifiedKFold(5, shuffle=True, random_state=42)`.
3. **Tek Değişkenli Bilimsel Deney `[K8][D2]`:** Her deney **tek bir şey** değiştirir (hipotez → deney → analiz). Her koşu OOF ve test tahminini standart adla kaydeder:
   - `oof/train_oof_<model>_<version>.npy`
   - `preds/test_preds_<model>_<version>.npy`
   - Başarısız deneylerin OOF/test dosyaları bile saklanır (stacking aşamasında çeşitlilik verebilir).
4. **Seed Gürültü Bandı `[K7][D1]`:** Baseline sonrası 5 farklı seed ile CV oynaklığı ölçülür. Bu bandın altındaki kazançlar **gürültüdür**, tutulmaz.
5. **CV'ye Güven `[K7][D1]`:** Kararlar CV ile verilir, public LB'ye aşırı uyum yapılmaz.
6. **Bayrak Yarışı Notları `[D2]`:** `plan.md`, `progress.md`, `discoveries.md`, `closed_ideas.md`, `local_leaderboard.md` her deneyden sonra güncellenir.

---

## 10 Adımlık Akış (Adım 0–8)

| Adım | Hedef | S6E11 İçin Somut Uygulama |
|---|---|---|
| **0** | Görev & Metrik | Binary classification (`is_fraud`), **ROC AUC** (sıralama metriği) + dengesizlik için yanında **Average Precision (AP)** takibi |
| **1** | Doğrulama Şeması | `StratifiedKFold(5, shuffle=True, random_state=42)` → `folds/folds.npy` (zaman/grup sızıntısı çıkarsa Group/TimeSeriesSplit'e geçilir) |
| **2** | Derin EDA & Adli Bilişim | Eksikler (MNAR mı?), kardinalite, çarpıklık, aykırılar, sabit/kopya sütunlar, **Adversarial Validation** (AUC $\approx 0.5$ iyi, $\ge 0.8$ alarm), **Orijinal veri kıyası** (snap, basamaklar, frekans, GReaT/LLM parmak izi, orijinalde XGB `max_depth=1` testi) |
| **3** | Baseline & Gürültü Bandı | Hızlı LightGBM + XGBoost/CatBoost + Lojistik Regresyon baseline; **uçtan uca ilk gönderim**; 5-seed gürültü bandı ölçümü |
| **4** | Modele Göre Ön İşleme | GBDT: sayısal NaN doğal + eksik göstergesi, yüksek kardinaliteye frekans + nested 5-kat TE. Doğrusal/NN: imputation + indicator, WoE/OHE, Yeo-Johnson/log, capping, scaling |
| **5** | Özellik Üretimi (FE) | Alan oranları/farkları, `groupby` istatistikleri, kategorik çift/üçlü etkileşimler + nested TE, çok ölçekli kantil binning → string → TE, satır istatistikleri, **sentetik adli bilişim** (orijinal öncülleri, snap + fark, ondalık basamaklar, frekans oranı, cKDTree), base margin / `init_score` |
| **6** | Özellik Seçimi (Sona Doğru) | Sabit → yarı-sabit → kopya → `SmartCorrelatedSelection` → gain budaması / Boruta ∩ Null Importance ∩ SHAP (yalnız train katlarında, CV ile doğrulanmış) |
| **7** | HPO (1–2 Kez, Sonda) | Yalnız Büyük 6 (LGBM, XGB, CatBoost, RealMLP, TabM, TabICL); Optuna TPE + pruning (ilk 10–30 deneme); çeşitlilik modelleri ayarsız |
| **8** | Ensemble, Pseudo-Label, Final | **Logit + L2 LogReg stack** (aynı katlar, `C=1.0 / 0.01`), **kat-içi yumuşak pseudo-label & damıtma** (`X_val` gerçek hedefi asla kullanılmaz), **2 final gönderim** (en iyi CV + farklı varsayımlı sağlam ikinci) |

---

## Donanım Bölüşümü (S6E11 Hibrit Strateji)
* **Yerel PC (i7-13700H, 32 GB RAM):** EDA, FE, `reduce_mem_usage`, LightGBM, XGBoost `hist`, CatBoost CPU, Doğrusal/WoE/SVM/RF, Özellik Seçimi, Stacking.
* **Kaggle Notebook GPU (Ücretsiz 30 saat/hafta, 2×T4 / P100):** RealMLP, TabM, TabICL/TabPFN, büyük GPU CatBoost/XGBoost, gerekirse GReaT / GPT-2 Tablo LLM. Çıktı: aynı `folds.npy` ile üretilmiş `oof` ve `preds` `.npy` dosyaları.
