# Closed Ideas — Tekrar Denenmeyecek Fikirler

> CV'yi iyileştirmeyen (gürültü bandı altında kalan veya düşüren) fikirler buraya nedenleriyle yazılır.

*(Henüz kapalı fikir yok.)*

## FE Tur 1 (2026-11-21) — Toplu Özellik Ekleme Dersleri
- **`fe1_domain` (14 toplu oran/çarpım/risk toplamı):** CV `0.947768 → 0.946910` (`-0.000858`). *Neden:* `max_depth=2` sığ ağaçta çarpım/toplam özellikleri (`risk_x_velocity`, `risk_plus_cvv`) farklı ağırlıktaki sinyalleri tek kaba bölmede ezdi ve ince toplamsal yapıyı bozdu.
- **`fe2_freq` (24 toplu frekans):** CV `0.947742` (`-0.000026`). Tüm sütunlara körlemesine frekans eklemek gürültü yarattı.
- **`fe3_forensics` (76 toplu adli bilişim):** CV `0.947654` (`-0.000114`). 76 sütunu aynı anda vermek `colsample_bytree=0.8` ve `early_stopping` üzerinde gürültü oluşturdu → Tur 2'de alt parçaları **cerrahi ve tek tek** test edilecek.

## FE Tur 2 (2026-11-21)
- **Orijinal 20k satırı doğrudan eğitime eklemek (`add_orig_w10`, `add_orig_w03`):** `-0.00029` / `-0.00024`. Orijinal veride risk bayrakları ve tutarlar 3–6x daha yüksek ortalamalı (dağılım kayması). Satır olarak ekleme KAPALI (ama sütun/öncül olarak denenmeye devam).
- **Düşük gain'li 5 sütunu atmak (`drop_weak5`):** `-0.000440`. Bu sütunlar etkileşimlerde gerçek sinyal taşıyor → silme KAPALI.
- **Kategorik/bool 16 bigram Nested TE (`nested_te_bigrams`):** `-0.000371`. Sığ ağaç düşük kardinaliteli kategorik/bool ikililerini zaten öğreniyor; ekstra 16 TE sütunu gürültü oldu.
- **Tek başına `risk_sum` (`only_risk_sum`):** `-0.000051`. Farklı ağırlıklı bayrakları eşit toplamak fayda sağlamadı.
- **`colsample_bytree=0.5` + yüksek L1/L2 (`lgb_d2_reg_lr002`):** `-0.000130` (aşırı düzenlileştirme + çok yavaş 636s).

## FE Tur 5 (2026-11-22)
- **Smoothing `m=5, 10, 30`:** `m=20` (`0.950360`) net tepe noktası (ters-U eğrisi: `m=5: 0.95010 < m=10: 0.95029 < m=20: 0.95036 > m=30: 0.95012`).
- **Top-Token Anchor Bigrams (`token27_plus_anchor_bigrams`):** `-0.001013`. Yüksek kardinaliteli ikili TE'ler ağacı erken çekip overfit yaptırdı → KAPALI.
- **Toplu 24 BPE string sütunu:** `-0.000104` (ama `te_suff2_account_balance_usd` öne çıktı; OOF çeşitlilik için saklandı).

## Adım 6 — Son FE Kontrolleri (2026-11-22)
- **17 Ekstra Kesir/Round1/`card_age` Token (`lgb_s6_fe_extra_token_parts`):** `0.949953` (`-0.00025` vs aynı baz `0.950206`). Fazla kesir token'ı gürültü ekledi → KAPALI.
- **Çok Ölçekli Kantil Binning TE (`lgb_s6_fe_multiscale_qbins`, `q=30,150`):** `0.950130` (`-0.00008`). 27 GPT-2 token parçası zaten sinyali daha keskin yakalıyor → KAPALI.
- **Cerrahi 6 Yüksek-Gain İkili Etkileşim TE (`lgb_s6_fe_top6_pairs`, `m=30`):** `0.949830` (`-0.00038`). Yüksek kardinalite/varyans sığ ağaçta zarar veriyor → KAPALI.
