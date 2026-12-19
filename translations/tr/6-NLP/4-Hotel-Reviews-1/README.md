# Otel yorumlarıyla duygu analizi - verilerin işlenmesi

Bu bölümde, büyük bir veri kümesi üzerinde keşif amaçlı veri analizi yapmak için önceki derslerdeki teknikleri kullanacaksınız. Çeşitli sütunların ne kadar yararlı olduğunu iyice anladıktan sonra şunları öğreneceksiniz: 

- gereksiz sütunları nasıl kaldıracağınızı
- mevcut sütunlara dayanarak bazı yeni verileri nasıl hesaplayacağınızı
- elde edilen veri kümesini son görevde kullanmak üzere nasıl kaydedeceğinizi

## [Ders öncesi sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Giriş

Şimdiye kadar metin verilerinin sayısal veri türlerinden oldukça farklı olduğunu öğrendiniz. Bir insan tarafından yazılmış ya da söylenmiş metin; örüntüleri ve sıklıkları, duygu durumunu ve anlamı bulmak için analiz edilebilir. Bu derste sizi gerçek bir veri kümesi ve gerçek bir görev bekliyor: **[Avrupa'daki 515K Otel Yorumları Verisi](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** ve şu lisansı içeriyor: [CC0: Kamu Malı lisansı](https://creativecommons.org/publicdomain/zero/1.0/). Veriler, Booking.com'dan herkese açık kaynaklardan kazınmıştır. Veri kümesinin oluşturucusu Jiashen Liu'dur.

### Hazırlık

Şunlara ihtiyacınız olacak:

* Python 3 kullanarak .ipynb not defterlerini çalıştırabilme
* pandas
* NLTK, [bunu yerel olarak kurmalısınız](https://www.nltk.org/install.html)
* Kaggle'da bulunan veri kümesi [Avrupa'daki 515K Otel Yorumları Verisi](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Sıkıştırılmış hali açıldığında yaklaşık 230 MB'tır. Bunu kök dizine indirin `/data` bu NLP dersleriyle ilişkili klasör.

## Keşif amaçlı veri analizi

Bu görevde, duygu analizi ve konuk yorumlarının puanlarını kullanarak bir otel öneri botu geliştirdiğiniz varsayılıyor. Kullanacağınız veri kümesi, 6 şehirdeki 1493 farklı otele ait yorumları içeriyor. 

Python, otel yorumlarından oluşan bir veri kümesi ve NLTK'nin duygu analiziyle şunları bulabilirsiniz:

* Yorumlarda en sık kullanılan sözcükler ve ifadeler hangileri?
* Otelin tanımında kullanılan resmi *etiketler* yorum puanlarıyla örtüşüyor mu (örneğin, belirli bir otelle ilgili daha olumsuz yorumlar  *Family with young children* grubundan mı geliyor *Solo traveller*, belki de bu, otelin daha uygun olduğunu gösteriyordur *Solo travellers*?)
* NLTK'nin duygu puanları, otel yorumcularının sayısal puanlarıyla “örtüşüyor” mu?

#### Veri kümesi

İndirip yerel olarak kaydettiğiniz veri kümesini inceleyelim. Dosyayı VS Code gibi bir düzenleyicide, hatta Excel'de açın.

Veri kümesinin başlıkları şunlardır:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

İncelemesi daha kolay olabilecek şekilde gruplandırılmış halleri şöyle: 
##### Otel sütunları

* `Hotel_Name`, `Hotel_Address`, `lat` (enlem), `lng` (boylam)
  * Şunları kullanarak *lat* ve *lng* Python'la otel konumlarını gösteren bir harita çizebilirsiniz (belki olumsuz ve olumlu yorumlara göre renklendirerek)
  * Hotel_Address bizim için pek kullanışlı görünmüyor; muhtemelen daha kolay sıralama ve arama için bunu bir ülke adıyla değiştireceğiz

**Otel meta-yorum sütunları**

* `Average_Score`
  * Veri kümesinin oluşturucusuna göre, bu sütun *son bir yıldaki en güncel yoruma göre hesaplanan otelin Ortalama Puanı*. Bu, puanı hesaplamanın alışılmadık bir yolu gibi görünüyor; ancak veriler kazınmış olduğundan şimdilik olduğu gibi kabul edebiliriz. 
  
  ✅ Bu verilerdeki diğer sütunlara dayanarak ortalama puanı hesaplamanın başka bir yolunu düşünebilir misiniz?

* `Total_Number_of_Reviews`
  * Bu otelin aldığı toplam yorum sayısı; ancak bunun (biraz kod yazmadan) veri kümesindeki yorumları ifade edip etmediği belli değil.
* `Additional_Number_of_Scoring`
  * Bu, bir yorum puanı verildiği ancak yorumcunun olumlu ya da olumsuz bir yorum yazmadığı anlamına gelir

**Yorum sütunları**

- `Reviewer_Score`
  - Bu, 2.5 ile 10 arasındaki en düşük ve en yüksek değerler arasında, en fazla bir ondalık basamak içeren sayısal bir değerdir
  - En düşük puanın neden 2.5 olduğu açıklanmamış
- `Negative_Review`
  - Yorumcu hiçbir şey yazmadıysa, bu alanda "**Olumsuz Yok**"
  - Yorumcunun Olumsuz yorum sütununa olumlu bir yorum yazabileceğini unutmayın (ör. “bu otelle ilgili kötü hiçbir şey yok”)
- `Review_Total_Negative_Word_Counts`
  - Daha yüksek olumsuz sözcük sayısı, daha düşük bir puana işaret eder (duygu durumunu kontrol etmeden)
- `Positive_Review`
  - Yorumcu hiçbir şey yazmadıysa, bu alanda "**Olumlu Yok**"
  - Yorumcunun Olumlu yorum sütununa olumsuz bir yorum yazabileceğini unutmayın (ör. “bu otelde iyi hiçbir şey yok”)
- `Review_Total_Positive_Word_Counts`
  - Daha yüksek olumlu sözcük sayısı, daha yüksek bir puana işaret eder (duygu durumunu kontrol etmeden)
- `Review_Date` ve `days_since_review`
  - Bir yoruma güncellik ya da eskilik ölçütü uygulanabilir (otel yönetimi değişmiş, yenileme yapılmış ya da havuz eklenmiş olabileceğinden eski yorumlar yenileri kadar doğru olmayabilir.)
- `Tags`
  - Bunlar, yorumcunun kendisini tanımlamak için seçebileceği kısa açıklamalardır (ör. yalnız seyahat eden ya da aile), sahip oldukları oda türü, konaklama süresi ve yorumun nasıl gönderildiği. 
  - Ne yazık ki bu etiketleri kullanmak sorunludur; yararlarını ele alan aşağıdaki bölüme bakın

**Yorumcu sütunları**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Örneğin, yüzlerce yorum yazan daha üretken yorumcuların olumluya kıyasla olumsuz yorum yazma olasılığının daha yüksek olduğunu belirleyebilseydiniz, bu bir öneri modelinde etken olabilirdi. Ancak herhangi bir yorumun yorumcusu benzersiz bir kodla tanımlanmıyor ve bu nedenle bir yorum kümesiyle ilişkilendirilemiyor. 100 veya daha fazla yorumu olan 30 yorumcu var, ancak bunun öneri modeline nasıl katkı sağlayacağını anlamak zor.
- `Reviewer_Nationality`
  - Bazı kişiler, ulusal eğilimler nedeniyle belirli milliyetlerden insanların olumlu ya da olumsuz yorum verme olasılığının daha yüksek olduğunu düşünebilir. Bu tür anekdota dayalı görüşleri modellerinize katarken dikkatli olun. Bunlar ulusal (ve kimi zaman ırksal) kalıp yargılardır; her yorumcu, kendi deneyimine dayanarak yorum yazmış bir bireydir. Önceki otel konaklamaları, seyahat mesafesi ve kişisel mizacı gibi pek çok unsur deneyimlerini etkilemiş olabilir. Yorum puanının nedeninin yorumcunun milliyeti olduğunu düşünmek pek savunulabilir değildir.

##### Örnekler

| Ortalama Puan | Toplam Yorum Sayısı | Yorumcu Puanı | Olumsuz <br />Yorum                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Olumlu Yorum                 | Etiketler                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | This is  currently not a hotel but a construction site I was terrorized from early  morning and all day with unacceptable building noise while resting after a  long trip and working in the room People were working all day i e with  jackhammers in the adjacent rooms I asked for a room change but no silent  room was available To make things worse I was overcharged I checked out in  the evening since I had to leave very early flight and received an appropriate  bill A day later the hotel made another charge without my consent in excess  of booked price It's a terrible place Don't punish yourself by booking  here | Nothing  Terrible place Stay away | Business trip                                Couple Standard Double  Room Stayed 2 nights |

Gördüğünüz gibi bu konuk otelde mutlu bir konaklama geçirmemiş. Otelin ortalama puanı 7.8 ve 1945 yorumu var; ancak bu yorumcu otele 2.5 puan vermiş ve konaklamasının ne kadar olumsuz geçtiğini anlatan 115 sözcük yazmış. Eğer Positive_Review sütununa hiçbir şey yazmamış olsaydı, olumlu hiçbir şey yaşamadığını düşünebilirdiniz; ancak ne yazık ki 7 sözcükle uyarıda bulunmuş. Sözcüklerin anlamını ya da duygusunu değil de yalnızca sayısını hesaplarsak yorumcunun niyetini yanlış değerlendirebiliriz. Garip bir şekilde, 2.5 puan vermesi kafa karıştırıcı; konaklama bu kadar kötüyse neden hiç puan vermiş? Veri kümesini yakından incelediğinizde mümkün olan en düşük puanın 0 değil 2.5 olduğunu göreceksiniz. Mümkün olan en yüksek puan ise 10'dur.

##### Etiketler

Yukarıda belirtildiği gibi, ilk bakışta verileri sınıflandırmak için `Tags` kullanma fikri mantıklı görünüyor. Ne yazık ki bu etiketler standartlaştırılmamış; bu da bir otelde seçeneklerin şöyle olabileceği anlamına geliyor: *Single room*, *Twin room*, ve *Double room*, ancak sonraki otelde seçenekler şöyle olabilir: *Deluxe Single Room*, *Classic Queen Room*, ve *Executive King Room*. Bunlar aynı şeyler olabilir, ancak o kadar çok farklılık var ki şu seçenekler ortaya çıkıyor:

1. Her durumda hangi dönüşüm yolunun izleneceği belli olmadığından, tüm terimleri tek bir standartta birleştirmeye çalışmak çok zordur (ör. *Classic single room* şuna karşılık gelir: *Single room* ancak *Superior Queen Room with Courtyard Garden or City View* ifadesini eşleştirmek çok daha zordur)

1. NLP yaklaşımı uygulayıp şu tür belirli terimlerin sıklığını ölçebiliriz: *Solo*, *Business Traveller*, veya *Family with young kids* ve bunların her otel için geçerliliğini belirleyerek öneriye katabiliriz  

Etiketler genellikle (ama her zaman değil,) 5 ila 6 virgülle ayrılmış değerden oluşan ve şu alanlarla eşleşen tek bir alandır: *Seyahat türü*, *Konuk türü*, *Oda türü*, *Gece sayısı*, ve *Yorumun gönderildiği cihaz türü*. Ancak bazı yorumcular her alanı doldurmadığından (bir alanı boş bırakabilirler), değerler her zaman aynı sırada olmaz.

Örnek olarak şu alanı ele alalım: *Grup türü*. Bu alanda 1025 benzersiz olasılık vardır `Tags` sütununda ve ne yazık ki bunlardan yalnızca bazıları bir grubu ifade eder; (bazıları oda türü vb. ile ilgilidir). Yalnızca aileden söz edenleri filtrelerseniz sonuçlarda çok sayıda *Family room* türü sonucu bulunur. Şu terimi de eklerseniz *with*, yani şu ifadeyi içeren *Family with* değerleri sayarsanız, sonuçlar iyileşir; 515.000 sonucun 80.000'den fazlasında “Family with young children” veya “Family with older children” ifadesi yer alır.

Bu, etiketler sütununun bizim için tamamen işe yaramaz olmadığı, ancak onu yararlı hale getirmek için biraz çalışma gerektiği anlamına gelir.

##### Otelin ortalama puanı

Veri kümesinde açıklayamadığım, ancak modellerinizi oluştururken farkında olmanız için burada gösterilen bazı tuhaflıklar ve tutarsızlıklar var. Sebebini bulursanız lütfen tartışma bölümünde bize bildirin.!

Veri kümesinde ortalama puan ve yorum sayısıyla ilgili şu sütunlar bulunuyor: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Bu veri kümesinde en fazla yoruma sahip tek otel *Britannia International Hotel Canary Wharf* ve 515.000 yorumun 4789'una sahip. Ancak bu otelin `Total_Number_of_Reviews` değerine bakarsak bunun 9086 olduğunu görürüz. Yorum içermeyen çok sayıda puan olduğunu düşünebilirsiniz; bu durumda `Additional_Number_of_Scoring` sütunundaki değeri de eklemeliyiz. Bu değer 2682'dir ve bunu 4789'a eklediğimizde 7471 eder; bu da hâlâ `Total_Number_of_Reviews`. 

değerinden 1615 eksiktir. Eğer `Average_Score` sütunlarını ele alırsanız bunun veri kümesindeki yorumların ortalaması olduğunu düşünebilirsiniz; ancak Kaggle'daki açıklama şöyledir: "*Son bir yıldaki en güncel yoruma göre hesaplanan otelin Ortalama Puanı*". Bu pek kullanışlı görünmüyor; ancak veri kümesindeki yorum puanlarına dayanarak kendi ortalamamızı hesaplayabiliriz. Aynı oteli örnek alırsak ortalama otel puanı 7.1 olarak verilmiş, ancak hesaplanan (ortalama yorumcu puanı *veri* kümesinde) 6.8'dir. Bu yakın ama aynı değer değil; tek tahminimiz, `Additional_Number_of_Scoring` yorumların ortalamayı 7.1'e çıkardığıdır. Ne yazık ki bu iddiayı sınamanın ya da kanıtlamanın bir yolu olmadığından, `Average_Score`, `Additional_Number_of_Scoring` ve `Total_Number_of_Reviews` sahip olmadığımız verilere dayandıklarında veya onlara atıfta bulunduklarında bunları kullanmak ya da onlara güvenmek zordur.

İşleri daha da karmaşık hale getirmek gerekirse, en çok yoruma sahip ikinci otelin hesaplanan ortalama puanı 8.12 iken veri kümesindeki `Average_Score` puan 8.1'dir. Bu doğru puanın tesadüf mü olduğu, yoksa ilk otelde bir tutarsızlık mı bulunduğu belirsizdir. 

Bu otellerin aykırı değer olabileceği ve belki de değerlerin çoğunun birbirini tuttuğu (ancak bazılarının bir nedenle tutmadığı olasılığını göz önünde bulundurarak,) veri kümesindeki değerleri incelemek ve doğru kullanımı belirlemek için sonraki adımda kısa bir program yazacağız (ya da kullanılmamasını) belirleyeceğiz.

> 🚨 Dikkat edilmesi gereken bir nokta
>
> Bu veri kümesiyle çalışırken, metni kendiniz okumak veya çözümlemek zorunda kalmadan metinden bir şey hesaplayan kodlar yazacaksınız. NLP'nin özü, bir insanın bunu yapmasına gerek kalmadan anlamı veya duyguyu yorumlamaktır. Ancak olumsuz yorumlardan bazılarını okuyabilirsiniz. Okumanıza gerek olmadığı için bunu yapmamanızı öneririm. Bazıları saçma veya konuyla ilgisiz olumsuz otel yorumlarıdır; örneğin otelin, hatta herhangi birinin kontrolü dışında olan “Hava pek iyi değildi” gibi yorumlar. Ancak bazı yorumların karanlık bir yanı da vardır. Olumsuz yorumlar bazen ırkçı, cinsiyetçi veya yaş ayrımcılığı içeren ifadeler barındırır. Herkese açık bir web sitesinden kazınmış bir veri kümesinde bununla karşılaşmak üzücü olsa da beklenen bir durumdur. Bazı yorumcular rahatsız edici, huzursuz edici veya incitici bulabileceğiniz yorumlar yazar. Yorumları kendiniz okuyup üzülmek yerine, duyguyu kodun ölçmesine izin vermek daha iyi. Bununla birlikte, bu tür şeyler yazanlar azınlıkta olsa da yine de varlar. 

## Alıştırma - Veri keşfi
### Verileri yükleme

Verileri görsel olarak incelemek şimdilik yeterli; artık biraz kod yazıp bazı yanıtlar bulacaksınız! Bu bölümde pandas kütüphanesi kullanılıyor. İlk göreviniz CSV verilerini yükleyip okuyabildiğinizden emin olmak. pandas kütüphanesi hızlı bir CSV yükleyicisine sahiptir ve önceki derslerde olduğu gibi sonuç bir veri çerçevesine yerleştirilir. Yüklediğimiz CSV'de yarım milyondan fazla satır, ancak yalnızca 17 sütun var. pandas, her satırda işlem yapabilme olanağı da dahil olmak üzere, bir veri çerçevesiyle etkileşim kurmak için pek çok güçlü yöntem sunar. 

Bu dersten itibaren kod parçacıkları, kodla ilgili açıklamalar ve sonuçların ne anlama geldiğine dair tartışmalar göreceksiniz. Birlikte verilen _notebook.ipynb_ dosyasını kodlarınız için kullanın.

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

Veriler artık yüklendiğine göre, üzerinde bazı işlemler yapabiliriz. Sonraki bölüm için bu kodu programınızın en üstünde tutun.

## Verileri keşfetme

Bu durumda veriler zaten *temiz*, yani çalışmaya hazır; yalnızca İngilizce karakterler bekleyen algoritmaların sorun yaşamasına yol açabilecek başka dillerde karakterler içermiyor. 

✅ NLP tekniklerini uygulamadan önce biçimlendirmek için başlangıçta işlem yapmanız gereken verilerle çalışmanız gerekebilir, ancak bu kez öyle değil. Gerekseydi İngilizce olmayan karakterleri nasıl ele alırdınız?

Veriler yüklendikten sonra kodla inceleyebildiğinizden emin olmak için biraz zaman ayırın. Şu sütunlara odaklanmak çok cazip gelebilir: `Negative_Review` ve `Positive_Review` sütunlarına. Bunlar, NLP algoritmalarınızın işleyeceği doğal metinlerle dolu. Ama durun!! NLP'ye ve duygu analizine geçmeden önce, veri kümesinde verilen değerlerin pandas ile hesapladığınız değerlerle eşleşip eşleşmediğini belirlemek için aşağıdaki kodu izlemelisiniz.

## Dataframe işlemleri

Bu dersteki ilk görev, veri çerçevesini inceleyen bir kod yazarak aşağıdaki iddiaların doğru olup olmadığını kontrol etmektir (üzerinde değişiklik yapmadan).

> Birçok programlama görevinde olduğu gibi bunu tamamlamanın birkaç yolu vardır; ancak özellikle gelecekte bu koda geri döndüğünüzde anlamanız daha kolay olacaksa, bunu mümkün olan en basit ve kolay yoldan yapmanız iyi olur. Veri çerçeveleri, istediğiniz işlemi verimli bir şekilde yapmanın çoğu zaman bir yolunu sunan kapsamlı bir API'ye sahiptir.

Aşağıdaki soruları kodlama görevleri olarak ele alın ve çözüme bakmadan yanıtlamaya çalışın. 

1. Az önce yüklediğiniz veri çerçevesinin *shape* değerini yazdırın (shape, satır ve sütun sayısıdır)
2. Yorumcuların uyruklarının sıklık sayılarını hesaplayın:
   1. Sütun için kaç farklı değer var `Reviewer_Nationality` ve bunlar neler?
   2. Veri kümesinde en yaygın yorumcu uyruğu hangisi? (Ülkeyi ve yorum sayısını yazdırın)?
   3. Sıklığı en yüksek sonraki 10 uyruk hangileri ve bunların sıklık sayıları nedir?
3. En çok yorum yapan 10 uyruk grubunun her biri için en sık yorum yapılan otel hangisiydi?
4. Otel başına kaç yorum var (otelin sıklık sayısı) veri kümesinde?
5. Veri kümesindeki her otel için bir `Average_Score` sütunu olsa da ortalama puanı da hesaplayabilirsiniz (veri kümesindeki tüm yorumcu puanlarının her otel için ortalamasını alarak). Hesaplanan ortalamayı içeren bir sütun başlığıyla veri çerçevenize yeni bir sütun ekleyin: `Calc_Average_Score` Hesaplanan ortalamayı içeren 
6. aynı (değerine sahip oteller var mı (1 ondalık basamağa yuvarlandığında)) `Average_Score` ve `Calc_Average_Score`?
   1. Series alan bir Python işlevi yazmayı deneyin (satırını) argüman olarak alıp değerleri karşılaştıran ve değerler eşit olmadığında bir mesaj yazdıran. Ardından her satırı bu işlevle işlemek için `.apply()` yöntemini kullanın.
7. Sütun değerleri `Negative_Review` "No Negative" olan satır sayısını hesaplayıp yazdırın 
8. Sütun değerleri `Positive_Review` "No Positive" olan satır sayısını hesaplayıp yazdırın
9. Sütun değerleri `Positive_Review` "No Positive" olan satır sayısını hesaplayıp yazdırın **ve** `Negative_Review` değerleri "No Negative" olan
### Kod yanıtları

1. Az önce yüklediğiniz veri çerçevesinin *shape* değerini yazdırın (shape, satır ve sütun sayısıdır)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Yorumcuların uyruklarının sıklık sayılarını hesaplayın:

   1. Sütun için kaç farklı değer var `Reviewer_Nationality` ve bunlar neler?
   2. Veri kümesinde en yaygın yorumcu uyruğu hangisi? (Ülkeyi ve yorum sayısını yazdırın)?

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

   3. Sıklığı en yüksek sonraki 10 uyruk hangileri ve bunların sıklık sayıları nedir?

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

3. En çok yorum yapan 10 uyruk grubunun her biri için en sık yorum yapılan otel hangisiydi?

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

4. Otel başına kaç yorum var (otelin sıklık sayısı) veri kümesinde?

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
   
   Şunu fark edebilirsiniz: *veri kümesinde sayılan* sonuçlar, içindeki değerle eşleşmiyor `Total_Number_of_Reviews`. Veri kümesindeki bu değerin otelin toplam yorum sayısını mı (ancak yorumların tümü kazınmamış olabilir) yoksa başka bir hesabı mı temsil ettiği açık değil. `Total_Number_of_Reviews` Bu belirsizlik nedeniyle modelde kullanılmıyor.

5. Veri kümesindeki her otel için bir `Average_Score` sütunu olsa da ortalama puanı da hesaplayabilirsiniz (veri kümesindeki tüm yorumcu puanlarının her otel için ortalamasını alarak). Hesaplanan ortalamayı içeren bir sütun başlığıyla veri çerçevenize yeni bir sütun ekleyin. Sütunları yazdırın: `Calc_Average_Score` hesaplanan ortalamayı içeren. Sütunları yazdırın `Hotel_Name`, `Average_Score`ve `Calc_Average_Score`.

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

   değerini ve bunun neden bazen hesaplanan ortalama puandan farklı olduğunu da merak edebilirsiniz. Değerlerden bazılarının neden eşleştiğini, bazılarınınsa neden farklı olduğunu bilemediğimiz için, bu durumda elimizdeki yorum puanlarını kullanarak ortalamayı kendimiz hesaplamak en güvenli seçenektir. Bununla birlikte, farklılıklar genellikle çok küçüktür. Veri kümesindeki ortalama ile hesaplanan ortalama arasında en büyük sapma olan oteller şunlardır: `Average_Score` Değer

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

   Puan farkı 1'den büyük olan yalnızca 1 otel bulunduğundan, bu farkı muhtemelen göz ardı edip hesaplanan ortalama puanı kullanabiliriz.

6. Sütun değerleri `Negative_Review` "No Negative" olan satır sayısını hesaplayıp yazdırın 

7. Sütun değerleri `Positive_Review` "No Positive" olan satır sayısını hesaplayıp yazdırın

8. Sütun değerleri `Positive_Review` "No Positive" olan satır sayısını hesaplayıp yazdırın **ve** `Negative_Review` değerleri "No Negative" olan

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

## Başka bir yol

Lambda kullanmadan öğeleri saymanın ve satırları saymak için sum kullanmanın başka bir yolu:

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

   Sütunlarda hem "No Negative" hem de "No Positive" değerleri bulunan 127 satır olduğunu fark etmiş olabilirsiniz `Negative_Review` ve `Positive_Review` sırasıyla. Bu, yorumcunun otele sayısal bir puan verdiği, ancak olumlu veya olumsuz bir yorum yazmadığı anlamına gelir. Neyse ki bu satır sayısı azdır (515738 satırın 127'si, yani %0,02); dolayısıyla modelimizi veya sonuçlarımızı belirli bir yönde çarpıtması muhtemel değildir. Yine de bir yorum veri kümesinde hiç yorum içermeyen satırlar olmasını beklememiş olabilirsiniz; bu tür satırları keşfetmek için verileri incelemeye değer.

Veri kümesini artık incelediğinize göre, sonraki derste verileri filtreleyecek ve duygu analizi ekleyeceksiniz.

---
## 🚀Meydan okuma

Bu ders, önceki derslerde gördüğümüz gibi, veriler üzerinde işlem yapmadan önce verilerinizi ve kendilerine özgü özelliklerini anlamanın ne kadar kritik olduğunu gösteriyor. Özellikle metin tabanlı veriler dikkatle incelenmelidir. Metin bakımından zengin çeşitli veri kümelerini derinlemesine inceleyin ve bir modelde yanlılığa veya çarpık duygu analizine yol açabilecek noktaları bulup bulamayacağınıza bakın. 

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Gözden Geçirme ve Bireysel Çalışma

Şu [NLP Öğrenme Yolunu](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) izleyerek, konuşma ve metin ağırlıklı modeller oluştururken deneyebileceğiniz araçları keşfedin.

## Ödev 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->