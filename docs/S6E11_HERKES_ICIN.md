# Kredi Kartı Dolandırıcılığını Tahmin Etme Yarışması — Hiç Bilmeyenler İçin

Bu dosya, makine öğrenmesi hakkında hiçbir şey bilmeyen birinin okuyup anlayabilmesi için yazıldı. Her terim, ilk geçtiği yerde günlük hayattan bir örnekle anlatılıyor. Teknik ayrıntılar isteyen için [S6E11_PROJE_HIKAYESI.md](S6E11_PROJE_HIKAYESI.md) dosyası var.

---

## 1. Ne yapmaya çalıştık?

Bir banka düşün. Her gün milyonlarca kredi kartı işlemi oluyor: market alışverişi, internetten bilet, yurt dışından bir ödeme. Bunların çok küçük bir kısmı **dolandırıcılık**: Biri kartı çalmış ya da bilgileri ele geçirmiş.

Banka her işleme bakıp "bu şüpheli mi?" diye karar vermek istiyor. İnsan gücüyle imkânsız. Bu yüzden bir **tahmin makinesi** yapılıyor: Geçmişteki işlemlerden öğrenen ve yeni bir işlem geldiğinde "bunun dolandırıcılık olma ihtimali şu kadar" diyen bir bilgisayar programı. Buna **model** diyoruz.

**Kaggle** ise bu tür problemler için düzenlenen yarışmaların yapıldığı bir internet sitesi. Biz bu yarışmaya katıldık. 3.769 kişi/takım yarıştı.

---

## 2. Elimizde ne vardı?

Bir Excel tablosu düşün:
- Her **satır** bir kart işlemi.
- Her **sütun** o işlemle ilgili bir bilgi: tutar, saat, müşterinin yaşı, satıcının risk puanı, "kart sahibinin ülkesiyle işlemin yapıldığı ülke farklı mı?", "VPN kullanılmış mı?" gibi 24 bilgi.
- Son sütun **cevap**: Bu işlem dolandırıcılık mıydı, değil miydi?

İki tablo verildi:
1. **Eğitim tablosu (train):** 700 bin işlem, **cevapları belli**. Model bunlardan öğrenecek.
2. **Test tablosu:** 300 bin işlem, **cevapları gizli**. Biz tahmin edip Kaggle'a gönderiyoruz, Kaggle puanlıyor.

**Önemli bir ayrıntı:** Dolandırıcılık çok nadir. Her 100 işlemden sadece yaklaşık 2'si (tam olarak %1,67).

---

## 3. Puan nasıl veriliyor? (AUC)

Yarışmanın puanı **AUC** adında bir ölçüyle veriliyor. Adı korkutucu ama fikri basit.

**Bir oyun gibi düşün:**
- Modelimiz her işleme bir "şüphe puanı" veriyor ve işlemleri en şüpheliden en masuma doğru **sıralıyor**.
- Hakem rastgele bir **gerçek dolandırıcılık** ve rastgele bir **normal işlem** seçiyor.
- Eğer bizim listemizde dolandırıcılık normal işlemden daha yukarıdaysa **1 puan** alıyoruz.
- Bunu milyonlarca kez tekrarlıyor. Doğru sıraladığımız çiftlerin oranı = AUC.

**Ne anlama gelir?**
- AUC = **1.0** → Her seferinde doğru. Kusursuz.
- AUC = **0.5** → Yazı-tura atmakla aynı. Model hiçbir şey bilmiyor.
- Bizim skorumuz **0.95** civarı → 100 çiftin yaklaşık 95'inde dolandırıcılığı doğru şekilde daha şüpheli buluyoruz.

**Neden "doğru tahmin yüzdesi" kullanılmıyor?**
Çünkü dolandırıcılık çok nadir. "Hiçbir işlem dolandırıcılık değil" diyen tembel bir model, 100 işlemin 98'inde haklı çıkar (%98 doğruluk!) ama tek bir dolandırıcıyı bile yakalamaz. AUC bu hileye kanmaz: Tembel model AUC'de sadece 0.5 alır.

**AUC'nin bize işe yarayan bir özelliği:** Sadece **sıralamaya** bakıyor. Bir işleme 0.8 ya da 0.9 demişsin, fark etmez; önemli olan kimin kimden daha üstte olduğu. Bu yüzden sonradan bazı işlemleri "listenin en dibine at" diyebildik (Bölüm 9).

**Projede ikinci bir ölçüye de baktık: AP** (*Average Precision*, ortalama kesinlik). AUC bütün listeye bakarken, AP özellikle **listenin en tepesine** bakar: "En şüpheli dediğin işlemler gerçekten dolandırıcılık mı?" Yarışma AUC ile puanladığı için kararlarda AUC'yi esas aldık, AP'yi yardımcı olarak izledik.

---

## 4. İki not: ara sınav ve final (Public ve Private)

Test tablosu (300 bin işlem) Kaggle tarafından ikiye bölünmüştü:

| | Ne kadar? | Ne zaman görülüyor? | Benzetme |
|---|---|---|---|
| **Public** (açık) | %20 → 60 bin işlem | Yarışma boyunca, her gönderimden hemen sonra | **Ara sınav notu** |
| **Private** (gizli) | %80 → 240 bin işlem | Sadece yarışma bitince | **Final notu**. Sıralamayı bu belirliyor. |

Yarışma sırasında herkes ara sınav notunu (public) görüyor ve bir **sıralama tablosu** oluşuyor. Bu tabloya **LB** (*Leaderboard*) deniyor. Ama kazananı final notu (private) belirliyor.

**Tuzak burada:** Bazı yarışmacılar ara sınav notuna bakarak sürekli küçük ayarlar yapıyor: "Şunu biraz değiştirdim, not 0.001 arttı, iyi." Bu, **ara sınavın sorularını ezberlemek** gibi. Ara sınavda çok yüksek not alırlar ama finalde sorular farklı olduğu için çakılırlar. Buna **"LB'ye uydurma"** diyoruz.

Biz bunu bilerek yapmadık. Sonunda bu karar bize çok iyi sıra kazandırdı (Bölüm 13).

---

## 5. Kendi kendimize deneme sınavı (CV)

Ara sınav notuna güvenemiyorsak, modelimizin iyi olup olmadığını nereden anlayacağız?

**Cevap: Kendi deneme sınavımızı yaparak.**

Elimizdeki 700 bin cevaplı işlemi **5 desteye** böldük:
1. 1., 2., 3., 4. desteyle modeli eğit, 5. desteyle sına (model 5. desteyi hiç görmedi).
2. Sonra 1., 2., 3., 5. ile eğit, 4. ile sına.
3. ... ve böyle, her deste bir kez "sınav" olana kadar.

Sonunda 700 bin işlemin **her birine**, o işlemi hiç görmemiş bir modelin tahmini düşmüş oluyor. Bu tahminlere **OOF** (*Out-Of-Fold*, "kat dışı") tahmin deniyor. Bunların AUC puanına da **CV** (*Cross-Validation*, çapraz doğrulama) puanı diyoruz.

**Neden önemli?**
- Ara sınav (public) sadece 60 bin işlem; CV ise 700 bin işlem. Çok daha güvenilir.
- Ama bir şartı var: **Model sınav sorusunu önceden görmemeli.** Görürse, yani bir şekilde "kopya çekerse", CV puanı olduğundan yüksek çıkar. Buna **sızıntı** (*leak*) diyoruz. Projenin büyük kısmı bu kopyayı engellemekle geçti.

**Desteleri bir kez belirledik ve hiç değiştirmedik.** Bu sıradan görünen karar ileride çok işimize yaradı (Bölüm 10).

---

## 6. Şans payı (gürültü)

Aynı öğrenci aynı konudan iki farklı gün sınava girse, notu biraz farklı çıkar. Modeller de böyle. Model eğitilirken içinde rastgelelik var (bir zar atışı gibi; bu zarın başlangıç ayarına **seed** deniyor).

Aynı modeli 5 farklı seed'le eğittik. Puan her seferinde biraz oynadı: yaklaşık **0.0002** kadar.

**Bundan çıkardığımız kural:** Bir değişiklik puanı 0.0002'den daha az artırıyorsa, bu gerçek bir iyileşme değil, şans olabilir. Tutma.

Sonradan bir şey daha öğrendik: **Ara sınav (public) çok daha şanslı/şanssız olabiliyor.** 60 bin işlemde sadece ~1.000 dolandırıcılık var; bu küçük bir sınav. Hesapladık: Bir modelin public puanı sadece şans yüzünden **±0.003** oynayabiliyor. Final (private) 4 kat büyük olduğu için daha az oynuyor.

---

## 7. İlk adım: Ezberci değil, anlayan model

**Model türü:** En çok kullandığımız model türü **karar ağacı**. Bir dizi "evet/hayır" sorusu gibi:
> "Ülke farklı mı?" → Evet → "Tutar 500'den büyük mü?" → Evet → **Şüpheli**

Tek bir ağaç zayıftır. Bu yüzden yüzlerce küçük ağaç arka arkaya eğitilir; her yeni ağaç öncekilerin hatalarını düzeltmeye çalışır. Bu yönteme **gradyan artırma** (GBDT) denir. Kullandığımız programların adları **LightGBM, XGBoost, CatBoost**.

**İlk sürpriz:** Ağaçlara çok soru sordurunca (derin ağaç) model kötüleşti. Neden? **Ezberledi.** Eğitim verisindeki tesadüfi ayrıntıları kural sandı.

Benzetme: Sınava çalışan iki öğrenci.
- **Ezberci öğrenci** soruları ve cevapları kelimesi kelimesine ezberliyor. Aynı soru gelirse tam puan, farklı soru gelirse sıfır.
- **Anlayan öğrenci** genel kuralı öğreniyor. Yeni sorularda da iyi.

Ağaçları **sadece 2 soru** sorabilecek şekilde kısıtladık. Model "anlayan öğrenci" oldu. İlk gönderimimiz: **0.948**.

---

## 8. En büyük keşif: Veriyi bir yapay zekâ "yazmış"

Bu yarışmanın verisi gerçek değildi. Gerçek, küçük bir veri setinden (20 bin işlem) **sentetik olarak** üretilmişti. Yani bir bilgisayar programı gerçek veriye benzeyen sahte satırlar oluşturmuştu.

Merak ettik: Bu sahte satırları **nasıl** üretmişler?

Dedektif gibi inceledik:
- Sahte verideki sayıların neredeyse hepsi gerçek verideki sayıların **birebir kopyasıydı**.
- Bu, verinin **GPT-2** adında bir yapay zekâ tarafından üretildiğine işaret ediyordu. GPT-2, ChatGPT'nin eski ve küçük bir akrabası; metin yazan bir model.

**Bu neden önemliydi?** GPT-2 bir sayıyı tek parça olarak yazmaz; **parça parça** yazar. Örneğin "123.45" sayısını önce "12", sonra "3", sonra ".45" diye yazabilir. Dolandırıcılıkla ilgili ipuçları da bu parçalara dağılmış olabilirdi.

**Ne yaptık?** Her sayıyı GPT-2'nin yazdığı gibi parçalara böldük (tam kısmı, ondalığı, onlar basamağı...). Sonra her parça için "bu parça geçmişte ne sıklıkla dolandırıcılıkla birlikte görülmüş?" diye sorduk.

Bu son soruya **hedef kodlama** (*target encoding*, TE) deniyor. Örnek:
> "Hediye kartı" kategorisindeki işlemlerin %7'si dolandırıcılık, marketlerde %1. O zaman "kategori = hediye kartı" yazısı yerine modele **0.07** sayısını veriyoruz.

**Dikkat:** Bu hesabı yaparken satırın kendi cevabını kullanırsan kopya çekmiş olursun. Biz bu hesabı her zaman "o satırı görmeden" yaptık (buna **iç içe** / *nested* hesaplama deniyor).

**Sonuç:** Projede kendi bulduğumuz **en büyük iyileşme** bu oldu. Puan 0.948'den **0.951**'e çıktı ve finalde de aynen tuttu.

**Ders:** Veriyi kimin, nasıl ürettiğini anlamak, körlemesine yüzlerce şey denemekten daha değerli.

---

## 9. Başka denediklerimiz

### İşe yaramayanlar
Yeni sütunlar türetmeyi denedik (oranlar, toplamlar, birleşimler). Çoğu **zarar verdi**: Modelin zaten bulduğu bilgiyi bulandırdı ya da ezberi artırdı. Hepsini tek tek ölçtük ve işe yaramayanları attık.

### Farklı türde modeller (bir uzmanlar kurulu)
Tek bir model yerine farklı türde modeller eğittik:
- Karar ağaçları (LightGBM, XGBoost, CatBoost)
- Basit "ağırlıklı toplam" modeli (**lojistik regresyon**, LR): Her bilgiye bir önem puanı verip toplayan klasik bir yöntem.
- **Sinir ağları** (NN): İnsan beyninden esinlenen, daha esnek modeller.

**Neden?** Bir hastalığa farklı uzmanlardan görüş almak gibi. Her biri farklı yerde yanılır; birlikte daha az yanılırlar.

### Usta-çırak yöntemi (damıtma)
Güçlü bir "usta" model önce test işlemleri için tahmin yaptı. Sonra "çırak" modeller hem gerçek cevaplarla hem de ustanın tahminleriyle eğitildi. Buna **damıtma** (*distillation*) deniyor. Puan biraz daha arttı: **0.9513**.

### Bir tuzağa düştük: "pruned41"
Modelin işine yaramayan sütunları atmak istedik. Hangilerini atacağımıza **deneme sınavı (CV) puanına bakarak** karar verdik. CV puanı yükseldi, ama ara sınav (public) puanı **düştü**.

Neden? Çünkü deneme sınavına bakarak seçim yapınca, deneme sınavı artık tarafsız değildi. Benzetme: Deneme sınavının sorularına bakarak "hangi konuları çalışayım" diye seçersen, deneme sınavında iyi olursun ama gerçek sınavda değil. Buna **seçim yanlılığı** deniyor.

Hemen eski hâline döndük. Final notları da bu kararı doğruladı.

### Hiç dolandırıcılık olmayan mahalleler (zero-fraud zones)
Başka bir yarışmacının (monya1) fikri: Eğitim verisinde bazı "bölgeler" var ki orada **hiç** dolandırıcılık yok. Örneğin satıcı risk puanı çok düşük olan işlemler: 39 bin işlem, sıfır dolandırıcılık.

Benzetme: Bir mahallede 10 yıldır hiç hırsızlık olmamışsa, polis o mahalleyi listesinin en sonuna koyar.

Testte bu bölgelere düşen işlemleri listenin **en dibine** attık. Puan küçük ama gerçek bir artış gösterdi: **0.9517**.

---

## 10. Duvara çarptık ve topluluktan yardım aldık

Bir noktada kendi modellerimizle **0.9517**'de tıkandık. Ne denesek puan şans payının altında oynuyordu.

**Fark ettiğimiz şey:** Kaggle'da yarışmacılar birbirleriyle çalışmalarını paylaşıyor. Yüzlerce modelin deneme sınavı (OOF) tahminleri herkese açık dosyalar olarak duruyordu. Ve bunların çoğu, **bizimle aynı 5 desteyi** kullanmıştı.

**Bu neden önemli?** Herkesin deneme sınavı aynı desteler üzerinde yapıldıysa, bu tahminleri kopya riski olmadan bir araya getirebilirsin. Desteler farklı olsaydı, bir modelin "sınav" sorusu, diğerinin "çalışma" sorusu olurdu ve birleştirince kopya çekmiş olurduk.

**Ne yaptık?**
1. Yaklaşık 400 public modelin tahminini indirdik ve kendi 58 modelimizle birleştirdik.
2. Her birinin gerçekten aynı desteleri kullandığını kontrol ettik (her destedeki puan deseni bir **parmak izi** gibi; aynı desteleri kullanan modellerde hep aynı desen çıkıyor).
3. Şüpheli olanları attık.
4. Bu modellerin hepsinin tahminini alıp "hangisine ne kadar güvenmeli?" sorusunu öğrenen bir **yönetici model** kurduk. Buna **stack** (yığın) diyoruz.

Benzetme: Bir jüri başkanı düşün. 400 jüri üyesi oy veriyor. Başkan geçmişe bakıp "bu üye genelde haklı, onun oyuna daha çok güveneyim; bu ikisi hep aynı şeyi söylüyor, birini saymayayım" diye öğreniyor.

**Sonuç:** Puan **0.9517**'den **0.9531**'e sıçradı. İkinci büyük adımımız buydu.

**İlginç bulgu:** Jüri başkanının en çok güvendiği üyeler, **GPT-2 tabanlı modellerdi** (veriyi metin gibi okuyan modeller). Bölüm 8'deki keşif burada da kendini gösterdi: Veriyi yazan GPT-2 olduğu için, onu en iyi "okuyan" da GPT-2 tarzı modellerdi.

**Kendi GPT-2 modelimizi** de eğitmeye başladık ama çok yavaştı (8–10 saat). Zaten havuzda 5 tane benzeri olduğu için durdurduk.

---

## 11. Paylaştık

Toplulukla bir şeyler paylaştık:
- Yöntemimizi gösteren bir **notebook** (adım adım çalışan kod sayfası).
- Kendi 58 modelimizin tahminlerini içeren bir **veri seti**.
- Ne yaptığımızı anlatan bir **tartışma yazısı**.

Yorumlarda bazı yarışmacılar "hiç dolandırıcılık olmayan mahalleler" fikrimizi sorguladı. Bir argümanımızın zayıf olduğunu kabul edip düzelttik.

---

## 12. Son rötuşlar ve kopya denetimi

Son iki günde jüri başkanını biraz daha geliştirdik:
- Havuzu 412 modele çıkardık.
- Başkana **dolandırıcılıklara 6 kat dikkat etmesini** öğrettik. Çünkü AUC'nin belirlendiği asıl yer, dolandırıcılıkların normal işlemlerle karıştığı orta bölge.
- Ara sınav notu **0.95339**'a çıktı. Bu bizim en yüksek ara sınav notumuzdu.

**Kopya denetimi:** Paylaşmadan önce "bir yerde kopya var mı?" diye her şeyi kontrol ettik.
- **Bir tane bulduk:** Usta-çırak yönteminde bir ustamız, çırağın sınav sorularını dolaylı yoldan görmüştü. O modelleri çıkardık.
- Kalan küçük bir şüpheyi **ölçtük:** O kısmı tamamen çıkarınca puan sadece 0.00002 düştü. Yani olsa bile etkisi önemsiz.

**Ders:** "Kopya yok" demek yerine ölç ve sayıyı yaz. Sayı, tartışmayı bitirir.

---

## 13. Final: Ne oldu?

Yarışmanın son gününde ara sınavda **0.958** gibi bizden çok yüksek puanlar gösteren paylaşımlar vardı. İnceledik:
- Kendi deneme sınavı puanları bizden **düşüktü** (0.9523).
- Ara sınav puanına bakarak ayar yapmışlardı.

Yani ara sınav sorularını ezberlemişlerdi. Kopyalamadık.

**Final notları açıklandı:**

| | Ara sınav (public) | Final (private) |
|---|---|---|
| Bizim puanımız | 0.95327 | **0.94927** |
| Bizim sıramız | 722. | **359.** (3.769 kişi arasında) |
| Birincinin puanı | — | 0.95019 |

- **Herkesin puanı düştü.** Birinci bile 0.950 aldı.
- Ara sınavda 0.958 gösterenler finalde çakıldı.
- Biz **722.'likten 359.'luğa** yükseldik. İlk %10'a çok yaklaştık.

**Herkes neden düştü?** Ara sınav (60 bin işlem) küçük bir sınavdı ve tesadüfen biraz "kolay" çıkmıştı. Hesapladık: Sadece şans yüzünden ±0.003 oynayabiliyordu, gözlenen düşüş de bu civardaydı. Final daha büyük ve daha adil bir sınav.

---

## 14. Son rötuşlar işe yaradı mı?

**Büyük adımlar finalde de tuttu:**
- GPT-2 parçaları keşfi: ✅ finalde de büyük artış
- Topluluk modellerini birleştirme: ✅ finalde de büyük artış

**Küçük rötuşlar tutmadı:**
- Son iki gündeki ayarlar ara sınavda +0.0003 göstermişti. Finalde ise en çok ayarlanmış sürüm (v8a), daha sade sürümlerin **gerisinde** kaldı.
- Finalde bizim en iyi dosyamız, **en sade** olanıydı (v5 lowvar, 0.94936). Onu seçseydik ~281. olurduk.

Neden? Çünkü bu küçük farklar şans payının altındaydı. Ara sınavda "daha iyi" görünmesi bir şey kanıtlamıyordu.

---

## 15. Başka ne yapabilirdik?

1. **Final için sade bir dosya da seçmek.** Ara sınavın en iyisini değil, en az riskli olanı. Yaklaşık 80 sıra kazandırırdı.
2. **Küçük rötuşlar yerine yeni bir "uzman" eklemek.** Son iki günü kendi GPT-2 modelimizi bitirmeye harcayabilirdik. Gerçek fark, farklı düşünen modellerden geliyordu.
3. **Usta-çırak yöntemini en baştan tamamen temiz kurmak.** O zaman kopya meselesiyle hiç uğraşmazdık.
4. **"Hiç dolandırıcılık olmayan mahalle" sınırlarını da deneme sınavı içinde belirlemek.** Sınırları tüm veriye bakarak çizdik; bu, faydasını biraz olduğundan büyük gösterdi.
5. **Ara sınavın şans payını baştan doğru hesaplamak.** Son rötuşlara daha az güvenirdik.
6. **Topluluk modellerine daha erken bakmak.** En büyük ikinci adımı yarışmanın sonlarına doğru attık.

---

## 16. Bu projeden öğrendiklerimiz

1. **Ara sınava değil, kendi deneme sınavına güven.** Ara sınava göre ayar yapanlar finalde düştü, biz yükseldik.
2. **Veriyi kimin ürettiğini anla.** GPT-2 keşfi en büyük kazancımızı getirdi.
3. **Deneme sınavına bakarak seçim yaparsan, deneme sınavı tarafsızlığını kaybeder.** Seçimi bir yerde yap, başka bir yerde kontrol et.
4. **Farklı uzmanlar, aynı uzmanın kopyalarından değerlidir.**
5. **Herkes aynı desteleri kullanınca, herkesin çalışması birleştirilebilir.**
6. **Şans payından küçük farklara güvenme.** Bu hem kendi deneme sınavın için hem ara sınav için geçerli.
7. **Bir şeyin "artık işe yaramadığını" erken kabul et.** Zamanı yeni fikirlere harca.
8. **Kopya şüphesini ölç, "yok" deyip geçme.**
9. **Hatanı kabul et.** Tartışmada bir argümanımızı düzelttik; topluluk bunu iyi karşıladı.

---

## 17. Mini sözlük (sade dille)

| Terim | Sade anlamı |
|---|---|
| **Model** | Geçmiş örneklerden öğrenip tahmin yapan bilgisayar programı |
| **Eğitim (train) verisi** | Cevapları belli, modelin öğrendiği örnekler |
| **Test verisi** | Cevapları gizli, tahmin edip gönderdiğimiz örnekler |
| **Özellik / sütun** | Bir işlem hakkındaki bir bilgi (tutar, saat, ülke...) |
| **AUC** | Sıralama puanı: Rastgele bir dolandırıcı ile bir masumu doğru sıralama ihtimali. 1 = kusursuz, 0.5 = yazı-tura |
| **AP** | Listenin en tepesindeki tahminlerin ne kadar isabetli olduğu |
| **Public / Private** | Ara sınav notu / final notu |
| **LB** (Leaderboard) | Sıralama tablosu |
| **CV** (Cross-Validation) | Kendi kendine deneme sınavı: veriyi 5 desteye bölüp sırayla birini sınav yapmak |
| **OOF** (Out-Of-Fold) | Deneme sınavında, o örneği hiç görmemiş modelden gelen tahmin |
| **Deste / kat (fold)** | Veriyi böldüğümüz parçalardan biri |
| **Seed** | Modelin içindeki rastgeleliğin başlangıç ayarı (zarın nasıl atılacağı) |
| **Gürültü / şans payı** | Hiçbir şey değişmeden puanın kendiliğinden oynaması |
| **Ezber (overfitting)** | Modelin genel kuralı değil, örneklerin tesadüfi ayrıntılarını öğrenmesi |
| **Sızıntı (leak)** | Modelin sınav sorusunun cevabını dolaylı yoldan görmesi; kopya |
| **LB'ye uydurma** | Ara sınav notuna bakarak ayar yapmak; ara sınavı ezberlemek |
| **Seçim yanlılığı** | Deneme sınavına bakarak seçim yapınca, deneme sınavının tarafsızlığını kaybetmesi |
| **Karar ağacı** | Bir dizi evet/hayır sorusuyla karar veren model |
| **GBDT / LightGBM / XGBoost / CatBoost** | Yüzlerce küçük karar ağacını arka arkaya eğiten yöntem ve bunu yapan programlar |
| **Lojistik regresyon (LR)** | Her bilgiye bir önem puanı verip toplayan klasik, basit model |
| **Sinir ağı (NN)** | Beyinden esinlenen, esnek bir model türü |
| **GPT-2** | Metin yazan bir yapay zekâ; bu yarışmanın verisini o üretmiş |
| **Hedef kodlama (TE)** | Bir bilgiyi "geçmişte bu değerde dolandırıcılık oranı neydi" sayısıyla değiştirmek |
| **Damıtma** | Usta-çırak yöntemi: güçlü bir modelin tahminleriyle başka modelleri eğitmek |
| **Stack** | Birçok modelin tahminini alıp hangisine ne kadar güveneceğini öğrenen yönetici model (jüri başkanı) |
| **Zero-fraud zones** | Hiç dolandırıcılık görülmemiş "mahalleler"; listenin en dibine atılıyor |
| **Notebook** | Kaggle'da adım adım çalışan, herkesin görebildiği kod sayfası |
| **Sentetik veri** | Gerçek veriye benzetilerek bilgisayarla üretilmiş sahte veri |
