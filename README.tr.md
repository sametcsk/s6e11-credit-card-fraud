# Kaggle S6E11: Kredi Kartı Dolandırıcılığı Tahmini

Türkçe | [English](README.md)

Bu repo, [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11) için yazdığım kodları ve notlarımı içeriyor. Yarışma kredi kartı fraud tahmini ve metrik ROC AUC. Private leaderboard'da 3.769 takım arasında 359. oldum (AUC 0.94927). Birincinin skoru 0.95019.

Public leaderboard'da 722. sıradaydım. Private skorlar açıklanınca yaklaşık 360 sıra yükselmiş oldum. Bence bunun sebebi, aşağıda anlatacağım birkaç küçük istisna dışında public skorun peşinden koşmamam.

Repoyu biraz da yarışma sonrası bir post-mortem olarak hazırladım, o yüzden hatalarım da içinde.

## Benim katkım

Final skorun büyük bir kısmı başkalarının public tahminlerini stack'lemekten geldi, onları [CREDITS.md](CREDITS.md) içinde yazdım. Benim kısmım şunlar:

- Sentetik verinin GPT-2 tarzı bir üreticinin çıktısına benzediğini fark edip bundan 27 token-part target encoding feature'ı çıkarmak (`src/features_token27.py`). Bulduğum en büyük tek kazanç bu oldu: public'te +0.0016, private'ta da tuttu.
- Stack'lemeden önce her public member'ı fold başına AUC fingerprint'iyle fold split'e karşı kontrol etmek (`src/35_build_pool_v4.py`) ve doğrulayamadıklarımı atmak.
- Kendi pipeline'ımı leak için denetlemek ve "leak yok" demek yerine ablation'larla ölçmek (`src/50_v8_distill_ablation.py`, `src/51_v8_leak_checks.py`).

## Nereden başlamalı

63 script var ve yazdığım sıraya göre kabaca numaralı. Sadece birkaçına bakacaksanız:

| Dosya | Ne yapıyor |
|---|---|
| `src/00_make_folds.py` | Her yerde kullandığım sabit 5-fold split'i oluşturuyor |
| `src/features_token27.py` | 27 GPT-2 number-token feature'ı |
| `src/08_fe_round4_token_parts.py` | Bu feature'ların ilk işe yaradığı deney |
| `src/35_build_pool_v4.py` | Member havuzunu kuruyor ve her member'ın fold fingerprint'ini kontrol ediyor |
| `src/32_stack_final.py` | 312 member'lık logistic regression stack ve zero-fraud zones |
| `src/43_clean_nested_distill.py` | Fold içinde yapılan distillation |
| `src/51_v8_leak_checks.py` | Ablation ile leak kontrolü |

Script'lerdeki yorumların ve docstring'lerin çoğu Türkçe.

## Görev ve sonuç

Train'de 700 bin kart işlemi var ve bunların %1,67'si fraud. Test 300 bin satır. Kaggle testin %20'sini yarışma sırasında gösteriyor (public), kalan %80'ini sona kadar gizli tutuyor (private).

| Aşama | CV (OOF AUC) | Public | Private |
|---|---|---|---|
| Shallow LightGBM, depth 2 | 0.94775 | 0.94806 | 0.94460 |
| + exact value'larda nested target encoding | 0.94886 | 0.94955 | 0.94640 |
| + GPT-2 number-token feature'ları | 0.95036 | 0.95111 | 0.94794 |
| + 10-fold distillation ve zero-fraud zones | 0.95096 | 0.95166 | 0.94830 |
| Public ve kendi OOF'larımdan stack (312 member) | 0.95272 | 0.95311 | 0.94929 |
| En çok tune ettiğim stack (v8a, 412 member) | 0.95282 | 0.95339 | 0.94917 |
| En sade, en çok regularize edilmiş stack (v5 lowvar) | 0.95278 (mean fold) | 0.95301 | 0.94936 |

30 submission'ın hepsi [`results/submissions_scores.csv`](results/submissions_scores.csv) dosyasında. 30'unun tamamında public ve private skor korelasyonu 0.95. Ama stack döneminin 12 submission'ında bu korelasyon sadece 0.14. Yani son aşamadaki küçük public artışları (0.0001 ile 0.0003 arası) private skor hakkında bana hiçbir şey söylemiyormuş.

## İşe yarayanlar

Önce shallow tree'lerle başladım. depth 2 olan ağaçlar, daha derinlerden CV'de 0.0018 daha iyi çıktı. Derin ağaçlar noise'u ezberliyordu.

En büyük kazanç, verinin nasıl üretildiğine bakmaktan geldi. Train verisi sentetik. İçindeki sayıların neredeyse hepsi 20 bin satırlık orijinal datasetten kopyalanmış ve satırlar GPT-2 tabanlı bir tablo üreticisinin (GReaT tarzı) çıktısına benziyor. GPT-2 sayıları parça parça yazdığı için ben de her sayıyı aynı şekilde böldüm (integer kısım, fraction, onlar, yüzler, orijinaldeki en yakın değer) ve her parçaya target encoding uyguladım. Çıkan 27 feature public skoru +0.0016 artırdı ve bu kazanç private'ta da tuttu.

İkinci büyük sıçrama 27 Kasım'da geldi: başkalarının paylaştığı public OOF tahminlerini kullanmaya başladım. Bunların çoğu benimle aynı fold split'ini kullanıyordu (`StratifiedKFold(5, shuffle=True, random_state=42)`), yani leak olmadan stack'lenebiliyorlardı. Her member'ın fold başına AUC desenini bu split'le karşılaştırdım, doğrulayamadıklarımı attım ve 300 ile 400 member üzerine logistic regression kurdum. CV 0.9511'den 0.9527'ye çıktı. En büyük ağırlığı GPT-2 language model member'ları aldı. Verinin nasıl üretildiğine bakınca bu mantıklı.

monya1'in zero-fraud zones fikrini de kullandım. Train'in bazı bölgelerinde hiç fraud yok (39.149 satır). Testte bu bölgelere düşen satırları ranking'in en altına itiyorum. CV'de yaklaşık +0.00008 getiriyor ve hem public'te hem private'ta göründü.

Her şeyi tek bir sabit fold split'inde doğruladım. Seed noise'unu ölçtüm (0.00022 AUC) ve bundan küçük hiçbir kazancı kabul etmedim.

## İşe yaramayanlar

Tam liste [`docs/closed_ideas.md`](docs/closed_ideas.md) ve [`docs/progress.md`](docs/progress.md) dosyalarında. Bana en çok zaman kaybettirenler:

- Elle ürettiğim domain feature'ları (oranlar, risk toplamları) CV'yi 0.0009 düşürdü.
- Orijinal 20 bin satırı train'e eklemek 0.0003 düşürdü.
- Feature'ları OOF skoruna bakarak prune ettim. CV yükseldi, public skor düştü. Düz bir selection bias örneği.
- Stacker olarak LightGBM, logistic regression'dan 0.0008 kötü çıktı.
- Daha fazla public OOF 0.00003 ekledi, yani noise.
- Son gün 11 yeni public member denedim. Hepsi skoru düşürdü (-0.00006 ile -0.00016 arası).

## Yanlış yaptıklarım

**Erken bir script'te leak.** `src/16_pseudo_label_distill.py` içinde pseudo-label teacher'ı tüm fold'larla eğitiyorum. Bu yüzden teacher'ın test üzerindeki soft label'ları validation satırları hakkında bilgi taşıyor. Bu script'ten çıkan member'lar (`pseudo_distill_v1`) 312 member'lık stack'imde ve Kaggle'daki public notebook'ta var. v8'de bunları çıkardım. Fold içinde çalışan temiz hali `src/43_clean_nested_distill.py`. v8'in distilled student'larında aynı türden daha küçük bir kanal kalıyor. Bunu ablation ile ölçtüm: beş distilled member'ın hepsini çıkarınca OOF AUC 0.000022 düşüyor. Yani en fazla bu kadar şişirmiş olabilir.

**v8'de CV'nin doğrulayamadığı şeyler.** Yaklaşık 50 member'ın test tahmini tüm veriyle yeniden eğitilmiş (full refit) modellerden geliyor, OOF tahminleri ise verinin %80'iyle üretilmiş. Bazı blend ağırlıklarını elle, kısmen önceki public skorları gördükten sonra belirledim. Zero-fraud zone eşiklerini tüm train üzerinden seçtim.

**En çok tune ettiğim submission daha kötü çıktı.** v8a public'te en iyi skoru aldı, ama 12 stack submission'ı arasında private'ta sondan ikinci oldu. Önde olması noise'un içindeydi.

**Kod bir kayıt, tek komutla çalışan bir pipeline değil.** `src/` içindeki script'ler yazdığım sıraya göre kabaca numaralı. Bazılarında makineye özel path'leri sildiğim yerde `<LOCAL_PATH>` yazıyor ve Colab notebook'ları Google Drive düzeni bekliyor. Hangi sonucun hangi script'ten çıktığı `docs/progress.md` içinde yazıyor.

## Tekrar yapsam

İki final submission'ımdan biri sade ve güçlü regularize edilmiş bir dosya olurdu, çünkü public skoru en iyi görünen dosya kötü bir rehber çıktı. Kazançlar noise band'in altına düşünce, yani 312 member'lık stack'ten hemen sonra, tuning'i bırakırdım. Son iki günü de 0.0001'lik blend ayarlarına değil, başlayıp bıraktığım GPT-2 language model gibi farklı türde bir modele verirdim.

## Klasör yapısı

```
README.md, README.tr.md   bu dosyanın İngilizce ve Türkçe hali
requirements.txt          Python paketleri
CREDITS.md                kullandığım public çalışmaların sahipleri
docs/
  S6E11_HERKES_ICIN.md      projenin tamamı, konuya yabancı biri için (Türkçe)
  progress.md               ham deney günlüğü, 89 satır (Türkçe, düzenlenmemiş)
  discoveries.md            veri ve modellerle ilgili bulgular
  closed_ideas.md           denediğim ve bıraktığım fikirler
  playbook.md               çalışma kurallarım
  discussion_post.md        Kaggle discussion yazım (EN ve TR)
  cv_vs_lb.png              CV ile public skor karşılaştırması
src/                  00'dan 51'e script'ler, features_token27.py, notebook kaynakları
notebooks/colab/      Colab notebook'ları (RealMLP, TabM, 10-fold distillation, GPT-2 denemeleri)
notebooks/kaggle/     Kaggle'daki public notebook (312 member'lık stack'i yeniden üretiyor)
metadata/             Kaggle dataset ve notebook metadata'sı, member listeleri
folds/                folds.npy (5 fold) ve folds_10.npy, doğrulama için kullandığım split'ler
results/              30 submission'ın public ve private skorları
```

Yarışma verisi, OOF ve test tahmin dosyalarım ve submission dosyaları repoda yok. Hem çok büyükler hem de yarışma kuralları veriyi yeniden dağıtmaya izin vermiyor. Aynı split'te doğrulama yapabilmeniz için fold dosyalarını ekledim.

## Çalıştırmak için

1. Veriyi [yarışma sayfasından](https://www.kaggle.com/competitions/playground-series-s6e11) indirip `data/` klasörüne koyun.
2. `requirements.txt` içindekileri kurun (torch ve optuna sadece sinir ağı ve tuning script'leri için gerekli).
3. İlgilendiğiniz script'leri repo kökünden çalıştırın. `src/utils.py`, `src/` ile yan yana `data/`, `folds/`, `oof/`, `preds/` ve `submissions/` klasörlerini bekliyor.
4. Stack aşaması için [CREDITS.md](CREDITS.md) içinde listelenen public OOF dataset'lerini indirin.

## Bağlantılar

- Notebook: <https://www.kaggle.com/code/sametsssx/s6e11-honest-stack-312-oofs-zero-fraud-zones>
- 58 kendi OOF/test member'ım (dataset): <https://www.kaggle.com/datasets/sametsssx/s6e11-own-oof-members>
- Discussion başlığı: <https://www.kaggle.com/competitions/playground-series-s6e11/discussion/762591>

## Lisans

Kod MIT lisanslı, bkz. [LICENSE](LICENSE). Yarışma verisi ve başkalarının tahminleri repoda yok ve kendi şartlarına tabi.
