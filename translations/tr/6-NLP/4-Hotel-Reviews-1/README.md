# Otel yorumlarıyla duygu analizi - verilerin işlenmesi

Bu bölümde, büyük bir veri kümesi üzerinde keşifsel veri analizi yapmak için önceki derslerdeki teknikleri kullanacaksınız. Çeşitli sütunların ne kadar yararlı olduğunu iyice anladıktan sonra şunları öğreneceksiniz: 

- gereksiz sütunları kaldırmayı
- mevcut sütunlara dayanarak yeni veriler hesaplamayı
- elde edilen veri kümesini son görevde kullanmak üzere kaydetmeyi

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Giriş

Şimdiye kadar metin verilerinin sayısal veri türlerinden oldukça farklı olduğunu öğrendiniz. Bir insan tarafından yazılmış ya da söylenmiş metin; örüntüleri, sıklıkları, duyguları ve anlamları bulmak için analiz edilebilir. Bu ders sizi gerçek bir veri kümesiyle ve gerçek bir görevle tanıştırıyor: **[Avrupa'da 515 Bin Otel Yorumu Verisi](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** ve şu lisansı içeriyor: [CC0: Kamu Malı lisansı](https://creativecommons.org/publicdomain/zero/1.0/). Veri, Booking.com'dan herkese açık kaynaklardan derlenmiştir. Veri kümesinin oluşturucusu Jiashen Liu'dur.

### Hazırlık

Şunlara ihtiyacınız olacak:

* Python 3 kullanarak .ipynb not defterlerini çalıştırabilme
* pandas
* NLTK, [bunu yerel olarak yüklemelisiniz](https://www.nltk.org/install.html)
* Kaggle'da bulunan veri kümesi [Avrupa'da 515 Bin Otel Yorumu Verisi](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Sıkıştırılmış dosya yaklaşık 230 MB'tır. Dosyayı `/data` bu NLP dersleriyle ilişkili kök klasöre indirin.

## Keşifsel veri analizi

Bu görevde, duygu analizi ve konuk yorum puanlarını kullanarak bir otel öneri botu oluşturduğunuz varsayılıyor. Kullanacağınız veri kümesi, 6 şehirdeki 1493 farklı otele ait yorumları içeriyor. 

Python, otel yorumlarından oluşan bir veri kümesi ve NLTK'nin duygu analiziyle şunları öğrenebilirsiniz:

* Yorumlarda en sık kullanılan sözcük ve ifadeler hangileri?
* Oteli tanımlayan resmî *etiketler* yorum puanlarıyla ilişkili mi? (örneğin, belirli bir otel için daha olumsuz yorumlar  *küçük çocuklu ailelerden* ziyade *tek başına seyahat edenlerden*, geliyor olabilir mi; bu da otelin *tek başına seyahat edenler*?)
* için daha uygun olduğunu gösterebilir mi? NLTK duygu puanları, otel yorumcularının sayısal puanlarıyla 'örtüşüyor' mu?

#### Veri kümesi

İndirip yerel olarak kaydettiğiniz veri kümesini inceleyelim. Dosyayı VS Code gibi bir düzenleyicide, hatta Excel'de açın.

Veri kümesindeki başlıklar şunlardır:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

İncelenmeleri daha kolay olabilecek şekilde gruplandırılmış hâlleri şöyle: 
##### Otel sütunları

* `Hotel_Name`, `Hotel_Address`, `lat` (enlem), `lng` (boylam)
  * Şunları kullanarak *lat* ve *lng* Python'la otel konumlarını gösteren bir harita çizebilirsiniz (belki olumsuz ve olumlu yorumlara göre renk kodlaması da uygulayabilirsiniz)
  * Hotel_Address bize pek yararlı görünmüyor; muhtemelen daha kolay sıralama ve arama için bunu ülke bilgisiyle değiştireceğiz

**Otel meta değerlendirme sütunları**

* `Average_Score`
  * Veri kümesini oluşturan kişiye göre bu sütun, *son bir yıldaki en güncel yoruma göre hesaplanan otelin Ortalama Puanı*. Puanı hesaplamak için alışılmadık bir yöntem gibi görünüyor, ancak veriler bu şekilde derlenmiş; şimdilik olduğu gibi kabul edebiliriz. 
  
  ✅ Bu verideki diğer sütunlara dayanarak ortalama puanı hesaplamanın başka bir yolunu düşünebilir misiniz?

* `Total_Number_of_Reviews`
  * Bu otelin aldığı toplam yorum sayısıdır; (biraz kod yazmadan) bunun veri kümesindeki yorumları ifade edip etmediği belli değildir.
* `Additional_Number_of_Scoring`
  * Bu, bir yorum puanı verildiği ancak yorumcunun olumlu ya da olumsuz bir yorum yazmadığı anlamına gelir

**Yorum sütunları**

- `Reviewer_Score`
  - Bu, 2.5 ile 10 arasındaki en düşük ve en yüksek değerler arasında, en fazla bir ondalık basamak içeren sayısal bir değerdir
  - Mümkün olan en düşük puanın neden 2.5 olduğu açıklanmamıştır
- `Negative_Review`
  - Bir yorumcu hiçbir şey yazmadıysa bu alanda "**Olumsuz Yok**"
  - Yorumcunun Olumsuz yorum sütununa olumlu bir yorum yazabileceğini unutmayın (ör. "bu otelde kötü hiçbir şey yok")
- `Review_Total_Negative_Word_Counts`
  - Daha yüksek olumsuz sözcük sayıları daha düşük bir puana işaret eder (duygu analizi yapmadan)
- `Positive_Review`
  - Bir yorumcu hiçbir şey yazmadıysa bu alanda "**Olumlu Yok**"
  - Yorumcunun Olumlu yorum sütununa olumsuz bir yorum yazabileceğini unutmayın (ör. "bu otelde iyi olan hiçbir şey yok")
- `Review_Total_Positive_Word_Counts`
  - Daha yüksek olumlu sözcük sayıları daha yüksek bir puana işaret eder (duygu analizi yapmadan)
- `Review_Date` ve `days_since_review`
  - Bir yoruma güncellik ya da eskilik ölçütü uygulanabilir (otel yönetimi değiştiği, yenileme çalışmaları yapıldığı veya havuz eklendiği için eski yorumlar yenileri kadar doğru olmayabilir)
- `Tags`
  - Bunlar, yorumcunun konuk türünü tanımlamak için seçebileceği kısa açıklamalardır (ör. tek başına seyahat eden ya da aile), kaldıkları oda türü, konaklama süresi ve yorumun nasıl gönderildiği. 
  - Ne yazık ki bu etiketleri kullanmak sorunludur; yararlılıklarını ele alan aşağıdaki bölüme bakın

**Yorumcu sütunları**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Örneğin, yüzlerce yorum yazmış daha üretken yorumcuların olumlu yorumlardan çok olumsuz yorumlar yazma olasılığının daha yüksek olduğunu belirleyebilseydiniz, bu öneri modelinde bir etken olabilirdi. Ancak herhangi bir yorumun yazarı benzersiz bir kodla tanımlanmıyor; dolayısıyla yorumları bir araya getirerek ilişkilendirmek mümkün değil. 100 veya daha fazla yorumu olan 30 yorumcu var, ancak bunun öneri modeline nasıl katkıda bulunabileceğini görmek zor.
- `Reviewer_Nationality`
  - Bazı kişiler, ulusal eğilimler nedeniyle belirli uyruklardan insanların olumlu ya da olumsuz yorum yapma olasılığının daha yüksek olduğunu düşünebilir. Bu tür anekdotlara dayalı görüşleri modellerinize dâhil ederken dikkatli olun. Bunlar, ulusal (ve bazen ırksal) kalıp yargılardır; oysa her yorumcu, kendi deneyimine dayanarak yorum yazmış bir bireydir. Bu deneyim; önceki otel konaklamaları, seyahat edilen mesafe ve kişisel mizacı gibi pek çok etkenden geçmiş olabilir. Yorum puanının nedeni olarak kişinin uyruğunu görmek, gerekçelendirilmesi zor bir yaklaşımdır.

##### Örnekler

| Ortalama Puan | Toplam Yorum Sayısı | Yorumcu Puanı | Olumsuz <br />Yorum                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Olumlu Yorum                 | Etiketler                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Burası şu anda bir otel değil, bir şantiye. Uzun bir yolculuktan sonra dinlenirken ve odada çalışırken sabah erkenden başlayıp bütün gün kabul edilemez inşaat gürültüsüyle terörize edildim. Yan odalarda kırıcılarla bütün gün çalışıyorlardı. Oda değiştirmek istedim ama sessiz bir oda yoktu. Daha da kötüsü, fazla ücret alındı. Çok erken bir uçuşla ayrılmam gerektiği için akşam çıkış yaptım ve uygun bir fatura aldım. Bir gün sonra otel, onayım olmadan, rezerve edilen fiyatın üzerinde bir ücret daha aldı. Burası berbat bir yer. Burada rezervasyon yaparak kendinize eziyet etmeyin | Hiçbir şey. Berbat bir yer. Uzak durun | İş seyahati                                Çift Standart Çift Kişilik Oda 2 gece konakladı |

Gördüğünüz gibi, bu konuk otelde mutlu bir konaklama geçirmemiş. Otelin 7.8 gibi iyi bir ortalama puanı ve 1945 yorumu var, ancak bu yorumcu otele 2.5 vermiş ve konaklamasının ne kadar kötü geçtiğini anlatan 115 sözcük yazmış. Eğer Positive_Review sütununa hiç yazı yazmasaydı, olumlu hiçbir şey yaşanmadığını düşünebilirdiniz; ancak ne yazık ki yedi sözcüklük bir uyarı yazmış. Sözcüklerin anlamını ya da duygusunu dikkate almak yerine yalnızca sözcükleri saysaydık, yorumcunun niyetini çarpık biçimde değerlendirebilirdik. İlginç biçimde, otelde konaklama bu kadar kötüyse neden hiç puan vermiş diye düşündürdüğünden 2.5 puanı kafa karıştırıcı. Veri kümesini dikkatlice incelerseniz mümkün olan en düşük puanın 0 değil 2.5 olduğunu görürsünüz. Mümkün olan en yüksek puan 10'dur.

##### Etiketler

Yukarıda belirtildiği gibi, ilk bakışta verileri kategorilere ayırmak için `Tags` kullanma fikri mantıklı görünüyor. Ne yazık ki bu etiketler standartlaştırılmamış; yani belirli bir otelde seçenekler şunlar olabilir: *Tek kişilik oda*, *İki yataklı oda*, ve *Çift kişilik oda*, ancak bir sonraki otelde bunlar şöyle olabilir: *Delüks Tek Kişilik Oda*, *Klasik Queen Oda*, ve *Executive King Oda*. Bunlar aynı şeyler olabilir, ancak o kadar çok farklılık var ki seçenekler şunlara dönüşüyor:

1. Tüm terimleri tek bir standarda dönüştürmeye çalışmak. Bu oldukça zordur, çünkü her durumda dönüşümün nasıl yapılacağı belli değildir (ör. *Klasik tek kişilik oda* şuna karşılık gelir: *Tek kişilik oda* ancak *Avlu Bahçesi veya Şehir Manzaralı Superior Queen Oda* eşleştirilmesi çok daha zordur)

1. NLP yaklaşımı kullanıp şu tür belirli terimlerin sıklığını ölçebiliriz: *Tek başına seyahat eden*, *İş seyahatinde olan*, veya *Küçük çocuklu aile* bunların her otelde görülme sıklığına bakabilir ve bunu öneri sisteminde hesaba katabiliriz  

Etiketler genellikle (ancak her zaman değil) 5 ila 6 virgülle ayrılmış değerden oluşan ve şu bilgilerle eşleşen tek bir alanda bulunur: *Seyahat türü*, *Konuk türü*, *Oda türü*, *Gece sayısı*, ve *yorumun gönderildiği cihaz türü*. Ancak bazı yorumcular her alanı doldurmadığından (bir alanı boş bırakabilirler), değerler her zaman aynı sırada olmaz.

Örnek olarak şunu ele alalım: *Grup türü*. Bu alanın `Tags` sütununda 1025 benzersiz olasılık var ve ne yazık ki bunlardan yalnızca bazıları bir gruba atıfta bulunuyor (bazıları oda türü vb. bilgileri içeriyor). Yalnızca aileden söz edenleri filtrelerseniz sonuçlarda pek çok *Aile odası* türü sonucu çıkar. Şu terimi de eklerseniz *ile*, yani şu ifadeyi içeren *ile birlikte aile* değerlerini sayarsanız, sonuçlar iyileşir; 515.000 sonucun 80.000'den fazlasında "küçük çocuklu aile" veya "daha büyük çocuklu aile" ifadesi bulunur.

Bu, etiketler sütununun bizim için tamamen işe yaramaz olmadığı, ancak yararlı hâle getirmek için biraz çalışma gerektirdiği anlamına geliyor.

##### Otelin ortalama puanı

Veri kümesinde açıklayamadığım bazı tuhaflıklar ya da tutarsızlıklar var. Bunları, modellerinizi oluştururken farkında olmanız için burada gösteriyorum. Açıklayabilirseniz lütfen tartışma bölümünde bize bildirin!

Veri kümesinde ortalama puan ve yorum sayısıyla ilgili şu sütunlar bulunuyor: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Bu veri kümesinde en çok yoruma sahip tek otel *Britannia International Hotel Canary Wharf* ve 515.000 yorum içinden 4789 yorumu var. Ancak bu otelin `Total_Number_of_Reviews` değerine bakarsak 9086 olduğunu görürüz. Yorum yazılmadan verilmiş çok daha fazla puan olduğunu, dolayısıyla `Additional_Number_of_Scoring` sütunundaki değeri de eklememiz gerektiğini düşünebilirsiniz. Bu değer 2682; bunu 4789'a ekleyince 7471 eder ve yine de toplamdan 1615 eksik kalır `Total_Number_of_Reviews`. 

Eğer `Average_Score` sütunlarına bakarsanız, bunun veri kümesindeki yorumların ortalaması olduğunu düşünebilirsiniz; ancak Kaggle'daki açıklama şöyledir: "*son bir yıldaki en güncel yoruma göre hesaplanan otelin Ortalama Puanı*". Bu pek yararlı görünmüyor, ancak veri kümesindeki yorum puanlarını kullanarak kendi ortalamamızı hesaplayabiliriz. Örnek olarak aynı oteli ele alırsak, otelin ortalama puanı 7.1 olarak verilmiş; hesaplanan puan ise (ortalama yorumcu puanı *şu* veri kümesinde) 6.8. Bu yakın, ancak aynı değer değil; yalnızca `Additional_Number_of_Scoring` yorumlarının puanları ortalamayı 7.1'e yükseltmiş olabilir diye tahmin edebiliriz. Ne yazık ki bu iddiayı sınamanın ya da kanıtlamanın bir yolu olmadığından, `Average_Score`, `Additional_Number_of_Scoring` ve `Total_Number_of_Reviews` sütunlarını, elimizde olmayan verilere dayanıyor ya da onlara gönderme yapıyorlarsa kullanmak veya onlara güvenmek zor.

İşleri daha da karmaşıklaştıran şu ki, en çok yorum alan ikinci otelin hesaplanan ortalama puanı 8.12, veri kümesindeki `Average_Score` puanı ise 8.1. Bu doğru puan bir rastlantı mı, yoksa ilk otelde bir tutarsızlık mı var? 

Bu otellerin aykırı değer olabileceği ve değerlerin çoğunun birbiriyle örtüşüp (bazılarının ise bir nedenle örtüşmeyebileceği ihtimalini göz önünde bulundurarak) bir sonraki bölümde veri kümesindeki değerleri incelemek ve doğru kullanım biçimini belirlemek için kısa bir program yazacağız (ya da kullanılmaması gerektiğini) belirleyeceğiz.

> 🚨 Dikkat notu
>
> Bu veri kümesiyle çalışırken, metni kendiniz okumak veya analiz etmek zorunda kalmadan metinden bir şeyler hesaplayan kodlar yazacaksınız. Bu, NLP'nin özüdür: Bir insanın bunu yapmasına gerek kalmadan anlamı veya duyguyu yorumlamak. Ancak olumsuz yorumlardan bazılarını okuyabilirsiniz. Okumanıza gerek olmadığı için bunu yapmamanızı öneririm. Bazıları saçma veya ilgisiz olumsuz otel yorumlarıdır; örneğin, otelin, hatta herhangi birinin kontrolünde olmayan “Hava pek iyi değildi” gibi yorumlar. Ancak bazı yorumların karanlık bir yanı da vardır. Olumsuz yorumlar bazen ırkçı, cinsiyetçi veya yaş ayrımcı olabilir. Herkese açık bir web sitesinden derlenen bir veri kümesinde bu durum talihsiz olsa da beklenebilir. Bazı yorumcular, rahatsız edici, huzursuz edici veya üzücü bulabileceğiniz yorumlar yazar. Yorumları kendiniz okuyup üzülmek yerine, duyguyu kodun ölçmesine izin vermek daha iyi. Bununla birlikte, bu tür şeyleri yazanlar azınlıktadır ama yine de vardır. 

## Alıştırma - Veri keşfi
### Verileri yükleme

Verileri görsel olarak incelemek yeter; şimdi biraz kod yazıp bazı yanıtlar bulacaksınız! Bu bölümde pandas kütüphanesi kullanılıyor. İlk göreviniz CSV verilerini yükleyip okuyabildiğinizden emin olmaktır. pandas kütüphanesinde hızlı bir CSV yükleyici vardır ve önceki derslerde olduğu gibi sonuç bir veri çerçevesine yerleştirilir. Yüklediğimiz CSV'de yarım milyondan fazla satır, ancak yalnızca 17 sütun bulunuyor. pandas, her satırda işlem yapabilme özelliği de dahil olmak üzere, bir veri çerçevesiyle etkileşim kurmanın pek çok güçlü yolunu sunar. 

Bu dersten itibaren kod parçacıkları, kodla ilgili açıklamalar ve sonuçların ne anlama geldiğine dair tartışmalar olacak. Sağlanan _notebook.ipynb_ dosyasını kodlarınız için kullanın.

Kullanacağınız veri dosyasını yükleyerek başlayalım:

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

Artık veriler yüklendiğine göre, üzerinde bazı işlemler yapabiliriz. Sonraki bölüm için bu kodu programınızın başında tutun.

## Verileri keşfetme

Bu durumda, veriler zaten *temiz*, ; yani çalışmaya hazır ve yalnızca İngilizce karakter bekleyen algoritmaları şaşırtabilecek başka dillerden karakterler içermiyor. 

✅ NLP tekniklerini uygulamadan önce biçimlendirmek için başlangıçta işlem yapmanız gereken verilerle çalışmanız gerekebilir, ancak bu kez gerek yok. Gerekseydi İngilizce olmayan karakterlerle nasıl başa çıkardınız?

Veriler yüklendikten sonra kodla inceleyebildiğinizden emin olmak için biraz zaman ayırın. Şunlara `Negative_Review` ve `Positive_Review` sütunlarına odaklanmak çok kolaydır. Bu sütunlar, NLP algoritmalarınızın işlemesi için doğal metinlerle doludur. Ama durun! NLP ve duygu analizine geçmeden önce, veri kümesinde verilen değerlerin pandas ile hesapladığınız değerlerle eşleşip eşleşmediğini belirlemek için aşağıdaki kodu izlemelisiniz.

## Veri çerçevesi işlemleri

Bu dersteki ilk görev, veri çerçevesini inceleyen ve onu (değiştirmeyen).

> bir kod yazarak aşağıdaki ifadelerin doğru olup olmadığını kontrol etmektir. Birçok programlama görevinde olduğu gibi, bunu tamamlamanın birkaç yolu vardır; ancak özellikle bu koda ileride tekrar baktığınızda anlamanız kolay olacaksa, mümkün olan en basit ve kolay yöntemi kullanmak iyi bir tavsiyedir. Veri çerçeveleri için, istediğiniz işlemi verimli biçimde yapmanın bir yolunu çoğu zaman sunan kapsamlı bir API vardır.

Aşağıdaki soruları kodlama görevleri olarak ele alın ve çözüme bakmadan yanıtlamaya çalışın. 

1. Az önce yüklediğiniz veri çerçevesinin *boyutlarını* yazdırın (boyut, satır ve sütun sayısıdır)
2. Yorumcu uyruklarının sıklık sayımını hesaplayın:
   1. Sütunda kaç farklı değer var `Reviewer_Nationality` ve bunlar neler?
   2. Veri kümesinde en yaygın yorumcu uyruğu hangisi (ülkeyi ve yorum sayısını yazdırın)?
   3. Sıradaki en sık görülen 10 uyruk hangileri ve sıklık sayıları nedir?
3. En çok yorum yapan 10 uyruk için en sık yorumlanan otel hangisiydi?
4. Her otel için kaç yorum var (otelin sıklık sayısı) veri kümesinde?
5. Veri kümesinde her otel için bir `Average_Score` sütunu olsa da, ortalama puanı da hesaplayabilirsiniz (veri kümesindeki tüm yorumcu puanlarının her otel için ortalamasını alarak). Hesaplanan ortalamayı içeren yeni bir sütunu veri çerçevenize ekleyin; sütun başlığı `Calc_Average_Score` olsun. 
6. Yuvarlanmış (1 ondalık basamağa) `Average_Score` ve `Calc_Average_Score`?
   1. Bir Series alan (satırı) bağımsız değişken olarak alan ve değerleri karşılaştırıp eşit olmadıklarında bir mesaj yazdıran bir Python işlevi yazmayı deneyin. Ardından her satırı bu işlevle işlemek için `.apply()` yöntemini kullanın.
7. Sütun değerleri `Negative_Review` "No Negative" olan satır sayısını hesaplayıp yazdırın 
8. Sütun değerleri `Positive_Review` "No Positive" olan satır sayısını hesaplayıp yazdırın
9. Sütun değerleri `Positive_Review` "No Positive" olan satır sayısını hesaplayıp yazdırın **ve** `Negative_Review` değerleri "No Negative" olan satır sayısını hesaplayıp yazdırın
### Kod yanıtları

1. Az önce yüklediğiniz veri çerçevesinin *boyutlarını* yazdırın (boyut, satır ve sütun sayısıdır)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Yorumcu uyruklarının sıklık sayımını hesaplayın:

   1. Sütunda kaç farklı değer var `Reviewer_Nationality` ve bunlar neler?
   2. Veri kümesinde en yaygın yorumcu uyruğu hangisi (ülkeyi ve yorum sayısını yazdırın)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. Sıradaki en sık görülen 10 uyruk hangileri ve sıklık sayıları nedir?

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. En çok yorum yapan 10 uyruk için en sık yorumlanan otel hangisiydi?

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. Her otel için kaç yorum var (otelin sıklık sayısı) veri kümesinde?

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |           135           |         10          |
   |            Hotel Gallitzinberg             |           173           |          8          |
   
   Şunu fark etmiş olabilirsiniz: veri kümesinde *sayılmış olan* sonuçlar, şu değerdekiyle eşleşmiyor `Total_Number_of_Reviews`. Veri kümesindeki bu değerin otelin aldığı toplam yorum sayısını mı gösterdiği, ancak yorumların tümünün mü derlenmediği, yoksa başka bir hesaplama mı olduğu açık değildir. `Total_Number_of_Reviews` Bu belirsizlik nedeniyle modelde kullanılmıyor.

5. Veri kümesinde her otel için bir `Average_Score` sütunu olsa da, ortalama puanı da hesaplayabilirsiniz (veri kümesindeki tüm yorumcu puanlarının her otel için ortalamasını alarak). Hesaplanan ortalamayı içeren yeni bir sütunu veri çerçevenize ekleyin; sütun başlığı `Calc_Average_Score` olsun. Sütunları yazdırın `Hotel_Name`, `Average_Score`, ve `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   Şunu da merak etmiş olabilirsiniz: `Average_Score` değeri neden bazen hesaplanan ortalama puandan farklıdır? Bazı değerlerin neden eşleştiğini, bazılarınınsa neden farklı olduğunu bilemediğimiz için, bu durumda yorum puanlarını kullanarak ortalamayı kendimiz hesaplamak en güvenli yoldur. Bununla birlikte, farklar genellikle çok küçüktür. Veri kümesindeki ortalama ile hesaplanan ortalama arasında en büyük sapma olan oteller şunlardır:

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   Puan farkı 1'den büyük olan yalnızca 1 otel bulunduğuna göre, bu farkı muhtemelen göz ardı edip hesaplanan ortalama puanı kullanabiliriz.

6. Sütun değerleri `Negative_Review` "No Negative" olan satır sayısını hesaplayıp yazdırın 

7. Sütun değerleri `Positive_Review` "No Positive" olan satır sayısını hesaplayıp yazdırın

8. Sütun değerleri `Positive_Review` "No Positive" olan satır sayısını hesaplayıp yazdırın **ve** `Negative_Review` değerleri "No Negative" olan satır sayısını hesaplayıp yazdırın

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## Başka bir yöntem

Lambda kullanmadan ve satırları saymak için sum işlevini kullanarak öğeleri saymanın başka bir yolu:

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   Sütunlarda hem "No Negative" hem de "No Positive" değerlerine sahip 127 satır olduğunu fark etmiş olabilirsiniz `Negative_Review` ve `Positive_Review` sırasıyla. Bu, yorumcunun otele sayısal bir puan verdiği, ancak olumlu ya da olumsuz bir yorum yazmadığı anlamına gelir. Neyse ki bu satırların sayısı az (515738 satırın 127'si, yani %0,02), dolayısıyla modelimizi veya sonuçlarımızı belirli bir yönde saptırmaları olası değildir. Ancak yorumlardan oluşan bir veri kümesinde hiç yorum içermeyen satırlar olmasını beklememiş olabilirsiniz; bu nedenle bu tür satırları bulmak için verileri incelemeye değer.

Veri kümesini keşfettiğinize göre, sonraki derste verileri filtreleyecek ve duygu analizi ekleyeceksiniz.

---
## 🚀 Meydan okuma

Bu ders, önceki derslerde de gördüğümüz gibi, veriler üzerinde işlem yapmadan önce verileri ve kendilerine özgü özelliklerini anlamanın ne kadar kritik olduğunu gösteriyor. Özellikle metin tabanlı veriler dikkatle incelenmelidir. Metin yoğunluğu yüksek çeşitli veri kümelerini araştırın ve bir modelde yanlılığa veya çarpık duygu analizine yol açabilecek noktaları bulup bulamayacağınıza bakın. 

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Gözden geçirme ve bireysel çalışma

NLP ile ilgili araçları keşfetmek için [bu Öğrenme Yolunu](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) izleyin; böylece konuşma ve metin ağırlıklı modeller oluştururken deneyebileceğiniz araçları keşfedebilirsiniz.

## Ödev 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->