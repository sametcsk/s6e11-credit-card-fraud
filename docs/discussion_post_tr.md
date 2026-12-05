**Başlık:** 300+ public OOF'tan dürüst stack: CV 0.9527 / LB 0.9531, LB yoklaması yok

Herkese merhaba,

Bu yarışmadaki public OOF bankalarının çoğunu sızıntısız tek bir stack'te birleştiren bir notebook paylaşıyorum:

👉 https://www.kaggle.com/code/sametsssx/s6e11-honest-stack-312-oofs-zero-fraud-zones

**Ne yapıyor?**
- 20 public bankadan ve bizim 58 modelimizden toplam yaklaşık 385 OOF/test çifti yüklüyor. Bizim modeller ayrı bir dataset olarak yayında: https://www.kaggle.com/datasets/sametsssx/s6e11-own-oof-members
- Bankaların çoğu aynı `StratifiedKFold(5, shuffle=True, random_state=42)` bölmesini kullanıyor. Bu sayede OOF'lar sızıntı olmadan üst üste konabiliyor. Nested olduğu belgelenmemiş stack ve blend dosyaları dışarıda bırakıldı.
- Tahminlere probit-rank dönüşümü uygulanıyor. Neredeyse aynı olan üyeler (korelasyon ≥ 0.9995) atılıyor. Sonra tek bir L2 lojistik regresyon (C=0.03) eğitiliyor. Stacker farklı bir bölmeyle (seed 7) doğrulanıyor.
- Son olarak zero-fraud zones uygulanıyor (fikir @monya1'den): train'de hiç fraud içermeyen 39.149 satır en alta itiliyor.

**Sonuçlar**
| | OOF AUC | Public LB |
|---|---|---|
| Elle seçilmiş 18 üyeli LR | 0.95242 | 0.95283 |
| 300+ üyeli LR + zones | 0.95272 | 0.95311 |

Submission'larımızda CV ve LB birlikte hareket etti: CV'deki +0.00030'luk fark LB'de +0.00028 olarak göründü.

Geri bildirimlere açığım, özellikle girdilerden birinde kat güvenliği sorunu görürseniz.
