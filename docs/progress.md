# Progress — Deney Günlüğü

> Ham çalışma günlüğü: yarışma sırasında, o anki notlarla yazıldı ve sonradan düzenlenmedi. Dil ve vurgular o günkü hâliyle duruyor. Temiz özet için README'ye bakın.
> Raw working log, written during the competition and not edited afterwards. Tone and emphasis are as they were at the time. See the README for the clean summary.

> Kural: Her deney tek bir şey değiştirir. Seed gürültü bandımız = **0.000218** (`std = 0.000082`).

| # | Tarih | Deney / Dosya Adı | Değişiklik (Hipotez) | 5-Fold CV (AUC) | CV AP | Public LB | Karar |
|---|---|---|---|---|---|---|---|
| 0 | 2026-11-21 | — | Proje altyapısı + `folds/folds.npy` + EDA (`Adv AUC=0.4989`) | — | — | — | Hazır |
| 1 | 2026-11-21 | `logreg_base_v1` | Doğrusal baseline (`log1p` + StandardScaler + OHE, kat-içi fit) | 0.941780 | 0.487164 | — | Çeşitlilik baz |
| 2 | 2026-11-21 | `lgb_default_v1` | Standart LGBM (`num_leaves=31`, native cat, seed=42) | 0.945968 | 0.501244 | — | Referans |
| 3 | 2026-11-21 | `lgb_shallow_v1` | **Sığ LGBM (`max_depth=2, num_leaves=4`)** — Adım 2.5 kırılma noktası | **0.947768** | 0.516188 | — | **TUT (+0.00180!)** |
| 4 | 2026-11-21 | `lgb_shallow_v1_5seed` | 5 farklı seed ortalaması (band=0.000218); ilk submission | **0.947749** | **0.516348** | **0.94806** | **İlk Gönderim (CV-LB uyumlu!)** |
| 5 | 2026-11-21 | `lgb_shallow_fe1_domain` | FE-1: 14 alan/oran/risk toplamı özelliği (toplu) | 0.946910 | 0.510065 | — | **RED (-0.00086)** |
| 6 | 2026-11-21 | `lgb_shallow_fe2_freq` | FE-2: 24 sentetik frekans sütunu (toplu) | 0.947742 | 0.516114 | — | **RED (-0.00003)** |
| 7 | 2026-11-21 | `lgb_shallow_fe3_forensics` | FE-3: 76 orijinal/snap/basamak/oran sütunu (toplu) | 0.947654 | 0.513691 | — | **RED (-0.00011)** |
| 8 | 2026-11-21 | `lgb_r2_max_bin_1023` | FE-2A: İnce bölme (`max_bin=1023`) | 0.947890 | 0.517344 | — | **TUT (+0.00012)** |
| 9 | 2026-11-21 | `lgb_r2_max_bin_4095` | FE-2A: İnce bölme (`max_bin=4095`) | **0.947931** | 0.517172 | — | **TUT (+0.00016)** |
| 10 | 2026-11-21 | `lgb_r2_add_orig_w10` | FE-2B: +20k orijinal satır (`weight=1.0`) | 0.947476 | 0.513593 | — | **RED (-0.00029)** |
| 11 | 2026-11-21 | `lgb_r2_add_orig_w03` | FE-2B: +20k orijinal satır (`weight=0.3`) | 0.947528 | 0.514416 | — | **RED (-0.00024)** |
| 12 | 2026-11-21 | `lgb_r2_drop_weak5` | FE-2C: Düşük gain'li 5 sütunu at | 0.947328 | 0.514711 | — | **RED (-0.00044)** |
| 13 | 2026-11-21 | `lgb_r2_only_risk_sum` | FE-2D: Yalnızca `risk_sum` (+1 sütun) | 0.947717 | 0.516380 | — | **RED (-0.00005)** |
| 14 | 2026-11-21 | `lgb_r2_nested_te_exact_nums` | **FE-2E: 7 sayısalda Nested 5-Kat Exact-Value TE (`m=20`)** | **0.948856** | **0.521668** | **0.94955** | **DEV KAZANÇ (+0.00109 CV / +0.00149 LB!!)** |
| 15 | 2026-11-21 | `lgb_r2_nested_te_bigrams` | FE-2F: 16 kategorik/bool bigram Nested TE | 0.947397 | 0.513730 | — | **RED (-0.00037)** |
| 16 | 2026-11-21 | `lgb_r2_lgb_d2_reg_lr002` | FE-2G: `lr=0.02`, `colsample=0.5`, L1/L2 reg | 0.947638 | 0.515297 | — | **RED (-0.00013)** |
| 17 | 2026-11-21 | `lgb_r3_exact7_mb4095` | FE-3A: Exact7 TE + `max_bin=4095` | 0.948774 | 0.521082 | — | RED (-0.00008 vs mb255) |
| 18 | 2026-11-21 | `lgb_r3_exact7_m5_mb4095` | FE-3B: Exact7 TE (`m=5`) + `max_bin=4095` | 0.948778 | 0.521163 | — | RED (-0.00008) |
| 19 | 2026-11-21 | `lgb_r3_exact7_multi_m3_20_100` | FE-3B: Çoklu smoothing (`m=3,20,100`) | 0.948712 | 0.520345 | — | RED (-0.00014) |
| 20 | 2026-11-21 | `lgb_r3_exact13_all_nums` | FE-3C: 13 sayısalın tamamına Exact TE | 0.948650 | 0.520985 | — | RED (-0.00021) |
| 21 | 2026-11-21 | `lgb_r3_exact7_plus_orig_exact` | FE-3D: Exact7 TE + cerrahi orijinal `orig_te/pos` | 0.948678 | 0.520592 | — | RED (-0.00018) |
| 22 | 2026-11-21 | `lgb_r3_exact7_bayesian_orig_prior` | FE-3E: Bayesyen orijinal öncüllü Nested TE | 0.948572 | 0.519918 | — | RED (-0.00028) |
| 23 | 2026-11-21 | `lgb_r3_exact7_plus_snap_round0` | **FE-3F: Exact7 + Snap + Round0 Nested TE** | **0.949014** | 0.521158 | — | **YENİ REKOR (+0.00016!)** |
| 24 | 2026-11-21 | `lgb_r4_exact7_snap_round0_mb255` | FE-4A: Exact7+Snap+Round0 (`max_bin=255` düzeltmesi) | 0.949102 | 0.522034 | — | **TUT (+0.00009)** |
| 25 | 2026-11-21 | `lgb_r4_gpt2_token_parts_d2` | **FE-4B: GPT-2 Sayı Token Parçaları (`int/frac/div10/100/snap`) Nested TE (`depth=2`)** | **0.950360** | **0.528408** | **0.95111** | **DEV REKOR (+0.00135 CV / +0.00156 LB!!)** |
| 26 | 2026-11-21 | `lgb_r4_gpt2_token_parts_d1` | FE-4C: Aynı özellikler `max_depth=1` | 0.949982 | 0.527540 | — | Çeşitlilik (depth=1!) |
| 27 | 2026-11-21 | `lgb_r4_gpt2_token_parts_d3` | FE-4C: Aynı özellikler `max_depth=3` | 0.949882 | 0.525450 | — | Çeşitlilik (depth=3!) |
| 28 | 2026-11-21 | `lgb_r4_gpt2_token_parts_d2_in10_m30` | FE-4D: `n_inner=10`, `smooth=30` | 0.950119 | 0.527818 | — | Çeşitlilik (`m=20` daha iyi) |
| 29 | 2026-11-22 | `logreg_spline_token_te_v1` | **Model Ailesi #2: LogReg + B-Spline + Logit(27 Token-TE) + OHE** | **0.950154** | 0.526015 | — | **DEV SIÇRAMA (+0.00837 vs ham LogReg!!)** |
| 30 | 2026-11-22 | `stack2_lgb_r4_plus_logreg` | **Deotte 2026 Logit+L2 Stack (LGBM 0.95036 + LogReg 0.95015, r=0.9871)** | **0.950688** | **0.529815** | — | **YENİ GENEL REKOR (+0.00033!!)** |
| 31 | 2026-11-22 | `lgb_r5_token27_m10` | FE-5A: Smoothing `m=10` (27 token) | 0.950293 | 0.528354 | — | Çeşitlilik (`m=20` en iyi) |
| 32 | 2026-11-22 | `lgb_r5_token27_m5` | FE-5A: Smoothing `m=5` (27 token) | 0.950101 | 0.527363 | — | RED (`m=20` en iyi) |
| 33 | 2026-11-22 | `lgb_r5_token27_plus_bpe_strings` | FE-5B: +24 GPT-2 BPE string önek/sonek/basamak | 0.950256 | 0.527922 | — | Çeşitlilik (`suff2_balance` güçlü!) |
| 34 | 2026-11-22 | `lgb_r5_token27_plus_anchor_bigrams` | FE-5C: +10 Top-Token anchor ikili kombinasyon | 0.949347 | 0.521885 | — | RED (yüksek varyans/overfit) |
| 35 | 2026-11-22 | `lgb_r5_token27_plus_counts` | FE-5D: +27 token sayım (`log1p(count)`) | 0.950245 | **0.529175** | — | **TUT (Tek-model AP rekoru + çeşitlilik!)** |
| 36 | 2026-11-22 | `lgb_r5_base_margin_over_logreg` | FE-5E: Deotte Base Margin (`init_score = LogReg`) | 0.950231 | 0.526285 | — | Çeşitlilik (farklı eğitim rejimi) |
| 37 | 2026-11-22 | `nn_resnet_token_te_v1` | **Model Ailesi #3: PyTorch Wide&Deep Tabular ResNet (RealMLP ön işleme, 2-seed/kat)** | **0.949357** *(kat ort. 0.94973)* | 0.520619 | — | **TUT (r=0.9798 vs LGBM — süper çeşitlilik!)** |
| 38 | 2026-11-22 | `stack_core3_caruana` | **Core-3 Caruana (50% LGBM + 25% Spline-LogReg + 25% PyTorch ResNet, ham logit)** | **0.950883** | 0.530107 | — | **TUT (+0.00052 vs en iyi tek model!)** |
| 39 | 2026-11-22 | `stack3fam_caruana_logit_foldnorm` | 11-Model 3-Aile Caruana (`logit_foldnorm`, içinde `base_margin` vardı!) | 0.950937 | 0.530104 | **0.95109** | **TEŞHİS: `base_margin` 2. derece OOF sızıntısı + `foldnorm` şişirmesi yakalandı!** |
| 40 | 2026-11-22 | `xgb_token27_d2` | **Model Ailesi #4: XGBoost (`depth=2, max_bin=512`, 27 Token TE)** | **0.950182** | **0.529004** | — | **TUT (AP > LGBM! r=0.9969)** |
| 41 | 2026-11-22 | `xgb_token27_d3` | Model Ailesi #4: XGBoost (`depth=3, max_bin=512`) | 0.949767 | 0.526005 | — | Çeşitlilik (`r=0.9941`) |
| 42 | 2026-11-22 | `xgb_token27_d2_mb255` | Model Ailesi #4: XGBoost (`depth=2, max_bin=255, lr=0.03`) | 0.950075 | 0.527841 | — | Çeşitlilik (`mb512` > `mb255`) |
| 43 | 2026-11-22 | `cat_token27_d3` | **Model Ailesi #5: CatBoost (`depth=3`, symmetric trees + native cat)** | **0.949534** | 0.526927 | — | **TUT (vs LGBM r=0.9892 — güçlü çeşitlilik!)** |
| 44 | 2026-11-22 | `cat_token27_d4` | Model Ailesi #5: CatBoost (`depth=4`, symmetric trees + native cat) | 0.949427 | 0.526584 | — | Çeşitlilik (`r=0.9890`) |
| 45 | 2026-11-22 | `stack_clean_core5_eq_logit` | **Temiz 5-Aile Eşit Logit Ortalaması (0 parametre, 0 sızıntı!)** | **0.950838** | **0.531193** | — | **TUT (sağlam final adayı!)** |
| 46 | 2026-11-22 | `stack_clean_core5_caruana` | **Temiz Core-5 Caruana (ham logit: 50% LGBM + 25% LogReg + 25% NN)** | **0.950883** | 0.530107 | **0.95098** | **TEŞHİS: 5/5 kat & %94 simülasyon galibi; ama 60k Public LB'de %25 zayıf NN (`0.94936`) ağırlığı çekti** |
| 47 | 2026-11-22 | `lgb_pseudo_distill_v1` | **Adım 8B — Deotte `[D5]` Kat-İçi Yumuşak Damıtma (LGBM `xentropy`, 1M satır, 6-model öğretmen)** | **0.950726** | **0.532538** | — | **DEV SIÇRAMA (+0.00037 AUC, +0.00413 AP vs baz LGBM!)** |
| 48 | 2026-11-22 | `xgb_pseudo_distill_v1` | **Adım 8B — Deotte `[D5]` Kat-İçi Yumuşak Damıtma (XGBoost `reg:logistic`, 1M satır)** | **0.950774** | **0.531894** | — | **DEV SIÇRAMA (+0.00059 vs baz XGB — 6-model öğretmeni (`0.95075`) geçti!!)** |
| 49 | 2026-11-22 | `distill_lgb_xgb_50_50` | **Saf Damıtılmış GBDT: 50% LGBM-PL + 50% XGB-PL (sıfır zayıf-NN freni!)** | **0.950819*** | **0.532651** | **0.95133** | **YENİ PUBLIC LB REKORU (+0.00022 LB!! Teşhis %100 doğrulandı!)** |
| 50 | 2026-11-22 | `distill_all_families_v1` | **35% LGBM-PL + 35% XGB-PL + 15% Spline-LogReg + 15% PyTorch ResNet** | **0.951048*** | `0.532553` | **0.95121** | **TUT (+0.00010 LB; direkt NN %15 hâlâ hafif frenliyor, damıtma çok daha temiz!)** |
| 51 | 2026-11-22 | `lgb_s6_prune_perm_le0` | **Adım 6 `[FS]`: OOF Permütasyon <= 0 olan 6 sütunu buda (51 → 45 özellik)** | **0.950365** | **0.529217** | — | **TUT (+0.00016 vs kendi bazı `0.950206`; Yeni Tek-Model AP Rekoru!)** |
| 52 | 2026-11-22 | `lgb_s6_prune_bot10` | **Adım 6 `[FS]`: En zayıf 10 sütunu buda (51 → 41 özellik)** | **0.950383** | 0.529075 | — | **YENİ DAMITMASIZ TEK-MODEL REKORU (+0.00018 vs baz `0.950206`!)** |
| 53 | 2026-11-22 | `lgb_s6_fe_extra_token_parts` | Adım 5/6 FE: +17 ekstra kesir/round1/`card_age` token | 0.949953 | 0.528219 | — | RED (-0.00025; gürültü) |
| 54 | 2026-11-22 | `lgb_s6_fe_multiscale_qbins` | Adım 5/6 FE: +12 çok ölçekli kantil bin (`q=30,150`) TE | 0.950130 | 0.528517 | — | RED (-0.00008; Token27 zaten kapsıyor) |
| 55 | 2026-11-22 | `lgb_s6_fe_top6_pairs` | Adım 5/6 FE: +6 yüksek-gain ikili etkileşim TE (`m=30`) | 0.949830 | 0.524728 | — | RED (-0.00038; yüksek varyans) |
| 56 | 2026-11-22 | `realmlp_token27_v1` | Colab Pro GPU v1: `RealMLP_TD_Classifier` (varsayılan `ls_eps=0.1` tuzağı!) | 0.931481 | 0.505797 | — | TEŞHİS: `use_ls=False` ile v2'ye geçildi |
| 57 | 2026-11-22 | `tabm_token27_v1` | Colab Pro GPU v1: `TabM-PLE (k=32)` (kat ort. `0.950143`, `r=0.961` vs LGBM!) | 0.947655 *(kat ort. 0.95014)* | 0.519641 | — | TEŞHİS: `X_train` bias hizalaması ile v2'ye geçildi |
| 58 | 2026-11-22 | `lgb_s7_optuna_v1` | **Adım 7 Optuna TPE (`pruned41`, `d=2, lr=0.05, mcs=50, bin=255`, 2-seed)** | **0.950474** | **0.529838** | — | **YENİ DAMITMASIZ REKOR (+0.000114 AUC, +0.00143 AP!!)** |
| 59 | 2026-11-22 | `xgb_s7_optuna_v1` | **Adım 7 Optuna TPE (`pruned41`, `d=2, lr=0.04, mcw=15, bin=512`, 2-seed)** | **0.950348** | **0.529415** | — | **TUT (+0.000166 AUC vs eski XGB `0.950182`!!)** |
| 60 | 2026-11-22 | `logreg_s7_pruned41` | **Adım 7B: Spline + Logit-TE LogReg (`pruned41`)** | **0.950446** | **0.528506** | — | **DEV SIÇRAMA (+0.000292 vs eski LogReg `0.950154` — eski LGBM şampiyonunu geçti!!)** |
| 61 | 2026-11-22 | `realmlp_pruned41_v2` | **Colab Pro GPU v2: `RealMLP` (`use_ls=False` düzeltmesi + `pruned41`, 2-seed)** | **0.950151** | **0.527648** | — | **DEV KURTARIŞ (+0.01867 AUC vs v1! mean=0.01678, r=0.988)** |
| 62 | 2026-11-22 | `tabm_pruned41_v2` | **Colab Pro GPU v2: `TabM-PLE` (`k=32`, kalibreli + `pruned41`, 2-seed)** | **0.950189** | **0.527919** | — | **DEV YÜKSELİŞ (+0.00253 AUC vs v1! mean=0.01673, r=0.982 vs LGBM / 0.979 vs XGB!)** |
| 63 | 2026-11-22 | `distill_v1_plus_nnv2_80_20` | `80%` Distill-v1 (`0.95133`) + `20%` Colab `TabM-v2 + RealMLP-v2` | **0.950899*** | **0.532864** | **0.95131** | **TUT — Yeni AP rekoru + güçlü NN'le `0.95131` (eski NN %15'te `0.95121` idi -> `+0.00010` LB!)** |
| 64 | 2026-11-22 | `lgb_distill_v2_p41_3seed` | **Damıtma v2: 5-Aile Süper Öğretmen (`0.95079`) -> LGBM `pruned41` + HPO + 3-seed** | **0.950915*** | **0.533369** | — | **DEV REKOR (+0.00019 vs LGBM-PL-v1; TÜM ZAMANLAR AP REKORU!)** |
| 65 | 2026-11-22 | `xgb_distill_v2_p41_3seed` | **Damıtma v2: 5-Aile Süper Öğretmen (`0.95079`) -> XGB `pruned41` + HPO + 3-seed** | **0.950882*** | **0.532663** | — | **TUT (+0.00011 AUC / +0.00077 AP vs XGB-PL-v1!)** |
| 66 | 2026-11-22 | `distill_v2_lgb_xgb_5050` | **Saf Damıtılmış GBDT v2 (50/50 LGBM-PL-v2 + XGB-PL-v2, 3-seed, `pruned41`)** | **0.950943*** | **0.533261** | **0.95119** | **ALTIN TEŞHİS: `pruned41` OOF seçim yanlılığı (`[FS]`) + CatBoost eksikliği LB'yi `-0.00014` çekti! `full51`'e dön!** |
| 67 | 2026-11-22 | `distill_v2_super5_blend` | **Süper 5-Aile Damıtılmış Karışım (70% GBDT-PL-v2 + 10% TabM2 + 10% RealMLP2 + 10% LR-p41)** | **0.951027*** | **0.533280** | **0.95114** | **TEŞHİS TEYİDİ: `%100 pruned41` -> `0.95114` vs `%80 full51` -> `0.95131` vs `%100 full51` -> `0.95133`!** |
| 68 | 2026-11-23 | `lgb_full51_nested_basemargin_v1` | **%100 Sızdırmasız 5×5 Nested Base Margin (`full51` Spline-LogReg `init_score` → Sığ LGBM `[D5]`)** | **0.950573** | **0.529073** | — | **YENİ DAMITMASIZ TEK-MODEL REKORU!! (`+0.000213` vs `full51` LGBM, `r=0.9873`!)** |
| 69 | 2026-11-23 | `full51_w_pseudo_sweep` | `full51` Damıtma ağırlık taraması (`w=0.25 / 0.50 / 0.85`, Kat 0+4) | `0.94724 → 0.94743 → 0.94772` | — | — | **BÜYÜK KAZANÇ: `w_pseudo=0.85` hem LGBM-PL (`+0.00029`) hem XGB-PL (`+0.00025`) uçurdu!** |
| 70 | 2026-11-24 | `10f_lgb_pl_v3` | **Colab Pro 10-Fold `full51` Damıtma v3 (LGBM-PL, `w=0.85`, %100 sıfır-sızıntı kat-bazlı test!)** | **0.950863** | **0.533041** | — | **DEV REKOR: Tek model `0.95133` LB topluluğunu (`0.950819`) SIFIR-SIZINTI CV'de geçti!!** |
| 71 | 2026-11-24 | `10f_xgb_pl_v3` | **Colab Pro 10-Fold `full51` Damıtma v3 (XGB-PL GPU, `w=0.85`, %100 sıfır-sızıntı!)** | **0.950796** | `0.532255` | — | **TUT (`r=0.9983` vs 10f-LGB-PL)** |
| 72 | 2026-11-24 | `10f_cat_pl_v3` | **Colab Pro 10-Fold `full51` Damıtma v3 (CatBoost-PL GPU CrossEntropy, simetrik ağaç!)** | `0.949566` | `0.529861` | — | **TUT (`r=0.976` — %10 ağırlıkla hem AUC hem AP artırıyor!)** |
| 73 | 2026-11-24 | `10f_full51_distill3_lgb_xgb_cat` | **Colab Pro 10-Fold `full51` 3-GBDT (40% LGB-PL + 40% XGB-PL + 20% Cat-PL, `w=0.85`, 0 sızıntı!)** | `0.950846` | `0.533130` | **0.95158** | **DEV PUBLIC LB REKORU!! (`+0.00025` vs `0.95133` — Toplam `+0.00352` LB!!)** |
| 74 | 2026-11-24 | `10f_full51_45lgb_45xgb_10cat` | **10-Fold `full51` 3-GBDT (45% LGB + 45% XGB + 10% Cat, %100 sıfır-sızıntı CV)** | **0.950871** | **0.533060** | **0.95158** | **ZİRVE ORTAĞI (`0.95158` + daha yüksek 0-sızıntı CV!)** |
| 75 | 2026-11-24 | `mega_full51_10f_v1_nestedbm` | `%100 full51` Mega: 70% 10f-3GBDT + 15% 5f-v1 + 15% 5f Nested-BM | **0.951043** | **0.533532** | `0.95151` | 5-Fold bileşenler 10-Fold'u hafif çekti (`0.95158 → 0.95151`) |
| 76 | 2026-11-24 | `10f_full51_distill3_super6_blend` | **10-Fold `full51` 6-Aile Süper Karışım (75% 3-GBDT + 10% TabM + 8% RealMLP + 7% LR)** | — | — | **0.95151** | **TUT — Yeni En Güçlü Private LB Sigortası (`+0.00020` vs eski NN blend `0.95131`!)** |
| 77 | 2026-11-24 | `10f_full51_55lgb_35xgb_10cat` | **10-Fold `full51` 3-GBDT (55% LGB + 35% XGB + 10% Cat, 0 sızıntı CV)** | **0.950877** | **0.533135** | **0.95159** | **YENİ KİŞİSEL PUBLIC LB REKORU!! (+0.00001 daha, toplam `+0.00353` LB!)** |
| 78 | 2026-11-24 | `10f_full51_55lgb_35xgb_10cat_zones` | **4 Sıfır-Fraud Bölgesi (`0 / 39,149` train = `%0.000000` fraud) + `0.95159` lideri** | **0.950961** | **0.533163** | **0.95166** | **YENİ KİŞİSEL REKOR!! (`+0.00008` CV → `+0.00007` LB, birebir uyum!)** |
| 79 | 2026-11-24 | `10f_rich_glm_full51` | **Yerel 10-Fold `full51` Zengin Etkileşimli GLM (10-knot B-Spline + Logit27 + 27 2-yönlü etkileşim)** | **0.950510** | **0.529369** | — | **DEV GLM REKORU (Saf doğrusal model tüm damıtmasız GBDT/NN'leri geçti, `r=0.9864`!)** |
| 80 | 2026-11-24 | `10f_nested_bm_lgb_full51` | **Yerel 10-Fold `full51` %100 Sızdırmasız 10×5 Nested Base-Margin LGBM (`Rich-GLM → d=2 LGBM`)** | **0.950871** | **0.530835** | — | **EFSANE L1 REKORU (Damıtmasız tek model 60-model 10f damıtılmış GBDT'yi yakaladı, `r=0.9888`!!)** |
| 81 | 2026-11-24 | `10f_full51_distill3_plus_richglm_nestedbm_zones` | **80% `0.95166` + 10% `10f-Nested-BM` + 10% `10f-Rich-GLM` + 4 Sıfır-Fraud Bölgesi** | **0.951094** | **0.533567** | **0.95167** | **YENİ KİŞİSEL PUBLIC LB REKORU!! (Toplam `+0.00361` LB — 8/8 temiz artış!)** |
| 82 | 2026-11-27 | `s8_pool_lr_c0.03_zones` | **Adım 8: 12 public OOF bankası (316 üye, aynı SKF(5,42) katları — doğrulandı) + bizim 5f/10f üyeler; rank→probit, kopya eleme (ρ<0.9995), pruned41/distill_v2 yanlılıklı üyeler hariç (245 üye), L2 LogReg C=0.03, stacker CV = SKF(5, seed=7) + zones** | **0.952622** | 0.544105 | **0.95299** | **YENİ CV REKORU (+0.00153 vs 0.951094). En büyük ağırlıklar: public wide_lm_stack, Masaya GPT-2 target-first, wide_stack, bizim distill v1.** |
| 83 | 2026-11-28 | `s8_pool_lr_c0.03_zones_v2` | +6 public banka (TabPFN-çiftleri, sk20220623, dimitrios, subodh, wguesdon; blend/stack dosyaları hariç) → 388 üye, kopyasız 305; aynı LR C=0.03 + zones | **0.952651** | 0.544124 | — | +0.00003 vs #82 (gürültü bandı 0.00022 altında) → **havuz doygun** |
| 84 | 2026-11-28 | `s8_simple18_lr_zones` | **2. final adayı:** elle seçilmiş 18 farklı-aile üye (wide stack'ler, GPT-2 LM, bizim distill v1 + 10f, BPE NN, TabPFN-çifti GBDT) LR C=0.1 + zones | **0.952422** | 0.543396 | **0.95283** | Sade sigorta adayı (−0.0002 CV, çok daha düşük aşırı uyum riski) |
| 85 | 2026-11-28 | `s8_pool_lr_c0.03_zones_v3` | +3 public LM (megayak target-first, goodpjw GPT-2 seed2026, compact LM7) + nilanjan 96-key hybrid → 399 üye, kopyasız 312; LR C=0.03 + zones | **0.952720** | **0.545080** | **0.95311** | +0.00007 CV / +0.0010 AP vs #83; 3 LM'in her biri ~0.42 ağırlık → LM çeşitliliği değerli, Colab Defter 5 (kendi LM) gerekçesi |

**2026-11-28 karar:** Colab Defter 5 (kendi GPT-2 target-anywhere LM) durduruldu. Replica (40 ep, loss 0.6123) Drive'da `s6e11_gpt2_anywhere/replica` içinde duruyor. T4/L4 hızıyla 5 kat ~8-10 saat sürerdi; havuzda zaten 5 public LM var, beklenen kazanç yaklaşık +0.0001. Final adaylar: v3 (#85, OOF 0.952720, LB 0.95311) + simple18 (#84, OOF 0.952422, sağlam ikinci).

**Final seçimi (2026-11-28):** v3 (LB 0.95311) + simple18 (LB 0.95283). CV farkı 0.00030, LB farkı 0.00028: CV ile LB tutarlı.
| 86 | 2026-11-28 | `s8_lgbstack_top60` | LightGBM stacker: LR |katsayı| en iyi 60 üye (probit-rank) + ham sayısal özellikler; SKF(5,7), iç %10 erken durdurma | 0.951928 | 0.536420 | — | v3'ten −0.0008; v3 ile harman her ağırlıkta kötüleşti (w=0.1: 0.952713) → **red**. Stack doymuş: doğrusal olmayan stacker etkileşim bulmuyor, LR en iyisi |
| 87 | 2026-11-28 | Kaggle notebook `s6e11-honest-stack-312-oofs-zero-fraud-zones` v1 | v3'ün public yeniden üretimi (Kaggle'da 314 üye; 2 banka sürümü daha yeni) + dataset `sametsssx/s6e11-own-oof-members` (58 üye) | 0.952725 | 0.545058 | **0.95309** | v3 (0.95311) ile aynı; fark gürültü. Final seçimi değişmedi: v3 + simple18 |
| 88 | 2026-11-30 | `48_v9_new_members_l2_test` | Son gün yeni public üyeler: kiza123123 exp05/06a/07/09 (11 üye geçti, hepsi SKF42 parmak izi OK, tek başına 0.9453–0.9493). Seviye-2 LR (v8a + yeni üyeler), CV SKF(5,7) + zones | v8a: 0.952841 → 0.952685 (−0.00016); v3 üzerinde de −0.00013; tek tek her üye −0.00006…−0.00012, 5/5 katta düşüş | — | — | **Red.** Havuz doygun; yeni gönderim yok. Final: v8a (LB 0.95339) + v3 (LB 0.95311) |
| 89 | 2026-11-30 | v8a paylaşım paketi (`49_v8_export_components.py`, `50_v8_distill_ablation.py`, `kaggle_nb_v8.py`) | v8 stacker bileşenleri dışa aktarıldı; notebook v8a'yı birebir üretiyor (max fark 0.0). LM payı taraması: %15–35 düz (tepe %25: 0.952816). Damıtma ablasyonu (l6): 0.952797 → 0.952772 (−0.000026, 5/5 kat) | 0.952815 | 0.544388 | 0.95339 | Tüm 5 damıtılmış üye çıkınca −0.000022; warm-start etkisi yok (soğuk başlangıç aynı 0.952797). Yayınlanmadı. Not: v3/v1 notebook içinde sızıntılı `own_*_pseudo_distill_v1` var (16_pseudo_label_distill öğretmeni tüm katlarla); v8'de yok. Final önerisi v8a + v6 |
