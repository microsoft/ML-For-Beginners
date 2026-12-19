# Otel yorumlarıyla duygu analizi

Veri kümesini ayrıntılı olarak incelediğinize göre artık sütunları filtreleme ve ardından oteller hakkında yeni bilgiler edinmek için veri kümesine NLP tekniklerini uygulama zamanı.

## [Ders öncesi testi](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Filtreleme ve Duygu Analizi İşlemleri

Muhtemelen fark ettiğiniz gibi veri kümesinde birkaç sorun var. Bazı sütunlar işe yaramaz bilgilerle dolu, bazılarıysa yanlış görünüyor. Doğru olsalar bile nasıl hesaplandıkları belli değil ve kendi hesaplamalarınızla sonuçları bağımsız olarak doğrulamak mümkün değil.

## Alıştırma: biraz daha veri işleme

Verileri biraz daha temizleyin. Daha sonra işinize yarayacak sütunlar ekleyin, diğer sütunlardaki değerleri değiştirin ve bazı sütunları tamamen kaldırın.

1. İlk sütun işleme adımları

   1. Kaldır `lat` ve `lng`

   2. Değerlerini aşağıdaki değerlerle değiştirin `Hotel_Address` değerleri (adres hem şehrin hem de ülkenin adını içeriyorsa bunu yalnızca şehir ve ülke olarak değiştirin).

      Veri kümesinde bulunan tek şehir ve ülkeler şunlardır:

      Amsterdam, Hollanda

      Barselona, İspanya

      Londra, Birleşik Krallık

      Milano, İtalya

      Paris, Fransa

      Viyana, Avusturya 

      ```python
      def replace_address(row):
          if "Netherlands" in row["Hotel_Address"]:
              return "Amsterdam, Netherlands"
          elif "Barcelona" in row["Hotel_Address"]:
              return "Barcelona, Spain"
          elif "United Kingdom" in row["Hotel_Address"]:
              return "London, United Kingdom"
          elif "Milan" in row["Hotel_Address"]:        
              return "Milan, Italy"
          elif "France" in row["Hotel_Address"]:
              return "Paris, France"
          elif "Vienna" in row["Hotel_Address"]:
              return "Vienna, Austria" 
      
      # Replace all the addresses with a shortened, more useful form
      df["Hotel_Address"] = df.apply(replace_address, axis = 1)
      # The sum of the value_counts() should add up to the total number of reviews
      print(df["Hotel_Address"].value_counts())
      ```

      Artık ülke düzeyinde verileri sorgulayabilirsiniz:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Hollanda |    105     |
      | Barselona, İspanya       |    211     |
      | Londra, Birleşik Krallık |    400     |
      | Milano, İtalya           |    162     |
      | Paris, Fransa          |    458     |
      | Viyana, Avusturya        |    158     |

2. Otel meta değerlendirme sütunlarını işleyin

  1. Kaldır `Additional_Number_of_Scoring`

  1. Değiştir `Total_Number_of_Reviews` bunu, söz konusu otel için veri kümesinde gerçekten bulunan toplam yorum sayısıyla 

  1. Değiştir `Average_Score` bunu, kendi hesapladığımız puanla

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Yorum sütunlarını işleyin

   1. Kaldır `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` ve `days_since_review`

   2. Olduğu gibi tutun `Reviewer_Score`, `Negative_Review`, ve `Positive_Review` olduğu gibi,
     
   3. Tutun `Tags` şimdilik

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Yorumcu sütunlarını işleyin

  1. Kaldır `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Tutun `Reviewer_Nationality`

### Etiket sütunları

Etiket `Tag` sütunu, bir liste olduğu için sorunlu (metin biçiminde) sütunda saklanıyor. Ne yazık ki bu sütundaki alt bölümlerin sırası ve sayısı her zaman aynı değil. İlgilenilecek doğru ifadeleri bir insanın belirlemesi zor; çünkü 515.000 satır ve 1427 otel var ve her otelde yorumcuların seçebileceği seçenekler biraz farklı. NLP'nin gücü burada ortaya çıkıyor. Metni tarayıp en yaygın ifadeleri bulabilir ve bunları sayabilirsiniz.

Ne yazık ki tek tek sözcüklerle değil, birden çok sözcükten oluşan ifadelerle ilgileniyoruz (ör. *İş seyahati*). Bu kadar veri üzerinde çok sözcüklü bir sıklık dağılımı algoritması çalıştırmak (6.762.646 sözcük) olağanüstü uzun sürebilir; verileri incelemeden bunun gerekli bir maliyet olduğu düşünülebilir. Ancak keşifsel veri analizi burada işe yarar; çünkü `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` gibi etiketlerden örnekler gördüğünüz için yapılması gereken işlemleri büyük ölçüde azaltmanın mümkün olup olmadığını sorgulamaya başlayabilirsiniz. Neyse ki mümkün; ancak önce hangi etiketlerin ilginizi çektiğini belirlemek için birkaç adım izlemeniz gerekiyor.

### Etiketleri filtreleme

Veri kümesinin amacının duygu ve en iyi oteli seçmenize yardımcı olacak sütunlar eklemek olduğunu unutmayın (kendiniz için ya da belki bir otel öneri botu hazırlamanızı isteyen bir müşteri için). Son veri kümesinde etiketlerin işe yarayıp yaramadığını kendinize sormalısınız. Bir yorum şöyle olabilir (veri kümesine başka amaçlarla ihtiyacınız olsaydı, farklı etiketler/seçime dahil edilebilir):

1. Seyahat türü önemlidir ve tutulmalıdır
2. Misafir grubunun türü önemlidir ve tutulmalıdır
3. Misafirin kaldığı oda, süit veya stüdyo türü önemli değildir (bütün otellerde temelde aynı odalar bulunur)
4. Yorumun gönderildiği cihaz önemli değildir
5. Yorumcunun kaldığı gece sayısı *olabilir* önemli; daha uzun konaklamaları oteli daha çok beğenmiş olmalarıyla ilişkilendirebilirsiniz, ancak bu biraz zorlama olur ve muhtemelen önemsizdir

Özetle, **iki tür etiketi tutun ve diğerlerini kaldırın**.

Öncelikle etiketleri daha uygun bir biçime getirmeden saymak istemezsiniz; bunun için köşeli parantezleri ve tırnak işaretlerini kaldırmanız gerekir. Bunu birkaç şekilde yapabilirsiniz, ancak çok miktarda veriyi işlemek uzun sürebileceğinden en hızlı yöntemi seçmelisiniz. Neyse ki pandas bu adımların her birini kolayca yapmanızı sağlar.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Her etiket şu biçime dönüşür: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Sonraki sorunumuz şu: Bazı yorumlarda veya satırlarda 5 sütun, bazılarında 3, bazılarındaysa 6 sütun bulunuyor. Bu, veri kümesinin oluşturulma biçiminden kaynaklanıyor ve düzeltmesi zor. Her ifadenin sıklığını saymak istiyorsunuz, ancak ifadeler her yorumda farklı sırada yer aldığından sayım hatalı olabilir ve bir otele hak ettiği bir etiket atanmayabilir.

Bunun yerine, etiketlerin sırasındaki farklılığı kendi avantajınıza kullanabilirsiniz; çünkü her etiket birden çok sözcükten oluşur ve virgülle ayrılır! Bunu yapmanın en basit yolu, her etiketi etiketteki sırasına karşılık gelen sütuna yerleştirerek 6 geçici sütun oluşturmaktır. Ardından 6 sütunu tek bir büyük sütunda birleştirip `value_counts()` elde edilen sütuna yöntemini uygulayabilirsiniz. Sonucu yazdırdığınızda 2428 benzersiz etiket olduğunu göreceksiniz. İşte küçük bir örnek:

| Etiket                            | Sayı  |
| ------------------------------ | ------ |
| Tatil gezisi                   | 417778 |
| Mobil cihazdan gönderildi | 307640 |
| Çift                         | 252294 |
| 1 gece kaldı                 | 193645 |
| 2 gece kaldı                | 133937 |
| Yalnız seyahat eden                  | 108545 |
| 3 gece kaldı                | 95821  |
| İş seyahati                  | 82939  |
| Grup                          | 65392  |
| Küçük çocuklu aile     | 61015  |
| 4 gece kaldı                | 47817  |
| Çift Kişilik Oda                    | 35207  |
| Standart Çift Kişilik Oda           | 32248  |
| Üstün Çift Kişilik Oda           | 31393  |
| Büyük çocuklu aile     | 26349  |
| Delüks Çift Kişilik Oda             | 24823  |
| Çift Kişilik veya İki Tek Kişilik Yataklı Oda            | 22393  |
| 5 gece kaldı                | 20845  |
| Standart Çift Kişilik veya İki Tek Kişilik Yataklı Oda   | 17483  |
| Klasik Çift Kişilik Oda            | 16989  |
| Üstün Çift Kişilik veya İki Tek Kişilik Yataklı Oda   | 13570  |
| 2 oda                        | 12393  |

Şu tür yaygın etiketlerden bazıları `Submitted from a mobile device` bizim için işe yaramıyor; bu nedenle ifade sıklıklarını saymadan önce bunları kaldırmak akıllıca olabilir. Ancak bu işlem o kadar hızlı ki onları bırakıp görmezden gelebilirsiniz.

### Konaklama süresi etiketlerini kaldırma

Bu etiketleri kaldırmak ilk adımdır ve dikkate alınacak toplam etiket sayısını biraz azaltır. Bunları veri kümesinden kaldırmayacağınızı, yalnızca/yorum veri kümesinde sayılacak değerler olarak dikkate almayacağınızı unutmayın.

| Konaklama süresi   | Sayı  |
| ---------------- | ------ |
| 1 gece kaldı   | 193645 |
| 2 gece kaldı | 133937 |
| 3 gece kaldı  | 95821  |
| 4 gece kaldı | 47817  |
| 5 gece kaldı  | 20845  |
| 6 gece kaldı | 9776   |
| 7 gece kaldı  | 7399   |
| 8 gece kaldı | 2502   |
| 9 gece kaldı  | 1293   |
| ...              | ...    |

Çok çeşitli odalar, süitler, stüdyolar, daireler ve benzeri seçenekler var. Hepsi aşağı yukarı aynı anlama geliyor ve sizin için önemli değil; bu nedenle bunları dikkate alınmayacaklar arasına ekleyin.

| Oda türü                  | Sayı |
| ----------------------------- | ----- |
| Çift Kişilik Oda                   | 35207 |
| Standart Çift Kişilik Oda         | 32248 |
| Üstün Çift Kişilik Oda          | 31393 |
| Delüks Çift Kişilik Oda           | 24823 |
| Çift Kişilik veya İki Tek Kişilik Yataklı Oda           | 22393 |
| Standart Çift Kişilik veya İki Tek Kişilik Yataklı Oda | 17483 |
| Klasik Çift Kişilik Oda           | 16989 |
| Üstün Çift Kişilik veya İki Tek Kişilik Yataklı Oda | 13570 |

Son olarak, sevindirici bir şekilde (çünkü çok fazla işlem gerektirmedi), geriye aşağıdaki *yararlı* etiketler kalacak:

| Etiket                                           | Sayı  |
| --------------------------------------------- | ------ |
| Tatil gezisi                                  | 417778 |
| Çift                                        | 252294 |
| Yalnız seyahat eden                                | 108545 |
| İş seyahati                                 | 82939  |
| Grup (Arkadaşlarla seyahat edenlerle birleştirildiğinde) | 67535  |
| Küçük çocuklu aile                    | 61015  |
| Büyük çocuklu aile                   | 26349  |
| Evcil hayvanla birlikte                                   | 1405   |

Şunu öne sürebilirsiniz: `Travellers with friends` şununla aynı anlama geliyor `Group` aşağı yukarı; yukarıdaki gibi ikisini birleştirmek de makul olur. Doğru etiketleri belirlemeye yarayan kod [Tags not defterinde](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Son adım, bu etiketlerin her biri için yeni sütunlar oluşturmaktır. Ardından her yorum satırında, `Tag` sütunu yeni sütunlardan biriyle eşleşiyorsa 1, eşleşmiyorsa 0 ekleyin. Sonuçta, bu oteli seçen yorumcuların sayısını (toplam olarak) örneğin iş veya tatil amacıyla ya da evcil hayvan getirmek için görebilirsiniz. Bu, otel önerirken yararlı bir bilgidir.

```python
# Process the Tags into new columns
# The file Hotel_Reviews_Tags.py, identifies the most important tags
# Leisure trip, Couple, Solo traveler, Business trip, Group combined with Travelers with friends, 
# Family with young children, Family with older children, With a pet
df["Leisure_trip"] = df.Tags.apply(lambda tag: 1 if "Leisure trip" in tag else 0)
df["Couple"] = df.Tags.apply(lambda tag: 1 if "Couple" in tag else 0)
df["Solo_traveler"] = df.Tags.apply(lambda tag: 1 if "Solo traveler" in tag else 0)
df["Business_trip"] = df.Tags.apply(lambda tag: 1 if "Business trip" in tag else 0)
df["Group"] = df.Tags.apply(lambda tag: 1 if "Group" in tag or "Travelers with friends" in tag else 0)
df["Family_with_young_children"] = df.Tags.apply(lambda tag: 1 if "Family with young children" in tag else 0)
df["Family_with_older_children"] = df.Tags.apply(lambda tag: 1 if "Family with older children" in tag else 0)
df["With_a_pet"] = df.Tags.apply(lambda tag: 1 if "With a pet" in tag else 0)

```

### Dosyanızı kaydedin

Son olarak veri kümesini mevcut haliyle yeni bir adla kaydedin.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Duygu Analizi İşlemleri

Bu son bölümde yorum sütunlarına duygu analizi uygulayacak ve sonuçları bir veri kümesine kaydedeceksiniz.

## Alıştırma: filtrelenmiş verileri yükleme ve kaydetme

Önceki bölümde kaydedilen filtrelenmiş veri kümesini yüklediğinizi unutmayın; **orijinal** veri kümesini değil.

```python
import time
import pandas as pd
import nltk as nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')

# Load the filtered hotel reviews from CSV
df = pd.read_csv('../../data/Hotel_Reviews_Filtered.csv')

# You code will be added here


# Finally remember to save the hotel reviews with new NLP data added
print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r'../data/Hotel_Reviews_NLP.csv', index = False)
```

### Durak sözcüklerini kaldırma

Olumsuz ve olumlu yorum sütunlarında duygu analizi çalıştırmak uzun sürebilir. Hızlı CPU'ya sahip güçlü bir test dizüstü bilgisayarında yapılan denemede, kullanılan duygu analizi kitaplığına bağlı olarak 12-14 dakika sürdü. Bu (nispeten) uzun bir süre; bu nedenle işlemin hızlandırılıp hızlandırılamayacağını araştırmaya değer. 

Cümlenin duygusunu değiştirmeyen yaygın İngilizce sözcükleri, yani durak sözcüklerini kaldırmak ilk adımdır. Bunları kaldırmak duygu analizini hızlandırmalı, ancak doğruluğunu düşürmemelidir (çünkü durak sözcükleri duyguyu etkilemez, ancak analizi yavaşlatır). 

En uzun olumsuz yorum 395 sözcüktü; durak sözcükleri kaldırıldıktan sonra 195 sözcük kaldı.

Durak sözcüklerini kaldırmak da hızlı bir işlemdir: test cihazında 515.000 satırlık iki yorum sütunundan bunları kaldırmak 3,3 saniye sürdü. Cihazınızın CPU hızına, RAM miktarına, SSD kullanıp kullanmadığınıza ve diğer bazı etkenlere bağlı olarak işlem sizin cihazınızda biraz daha kısa ya da uzun sürebilir. İşlemin görece kısa sürmesi, duygu analizi süresini iyileştiriyorsa bunu yapmaya değer olduğu anlamına gelir.

```python
from nltk.corpus import stopwords

# Load the hotel reviews from CSV
df = pd.read_csv("../../data/Hotel_Reviews_Filtered.csv")

# Remove stop words - can be slow for a lot of text!
# Ryan Han (ryanxjhan on Kaggle) has a great post measuring performance of different stop words removal approaches
# https://www.kaggle.com/ryanxjhan/fast-stop-words-removal # using the approach that Ryan recommends
start = time.time()
cache = set(stopwords.words("english"))
def remove_stopwords(review):
    text = " ".join([word for word in review.split() if word not in cache])
    return text

# Remove the stop words from both columns
df.Negative_Review = df.Negative_Review.apply(remove_stopwords)   
df.Positive_Review = df.Positive_Review.apply(remove_stopwords)
```

### Duygu analizi yapma

Şimdi hem olumsuz hem de olumlu yorum sütunları için duygu analizini hesaplamalı ve sonucu 2 yeni sütunda saklamalısınız. Duygu analizinin sonucu, aynı yoruma yorumcunun verdiği puanla karşılaştırılacaktır. Örneğin, duygu analizi olumsuz yorumun duygu puanını 1 olarak belirlerse (son derece olumlu duygu) ve olumlu yorumun duygu puanı da 1 ise, ancak yorumcu otele mümkün olan en düşük puanı vermişse yorum metni verilen puanla uyuşmuyor olabilir ya da duygu analiz aracı duyguyu doğru tanıyamamış olabilir. Bazı duygu puanlarının tamamen yanlış çıkmasını beklemelisiniz; çoğu zaman bunun açıklaması vardır. Örneğin yorum son derece alaycı olabilir: "Elbette ısıtması olmayan bir odada uyumaya BAYILDIM"; duygu analiz aracı bunu olumlu duygu olarak değerlendirebilir, ancak metni okuyan bir insan bunun alay olduğunu anlar. 

NLTK, üzerinde çalışabileceğiniz farklı duygu analiz araçları sunar. Bunları birbirinin yerine kullanıp duygu analizinin az ya da çok doğru olup olmadığını görebilirsiniz. Burada VADER duygu analizi kullanılıyor.

> Hutto, C.J. ve Gilbert, E.E. (2014). VADER: Sosyal Medya Metinlerinin Duygu Analizi için Tutumlu, Kural Tabanlı Bir Model. Web Günlükleri ve Sosyal Medya üzerine Sekizinci Uluslararası Konferans (ICWSM-14). Ann Arbor, MI, Haziran 2014.

```python
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Create the vader sentiment analyser (there are others in NLTK you can try too)
vader_sentiment = SentimentIntensityAnalyzer()
# Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, June 2014.

# There are 3 possibilities of input for a review:
# It could be "No Negative", in which case, return 0
# It could be "No Positive", in which case, return 0
# It could be a review, in which case calculate the sentiment
def calc_sentiment(review):    
    if review == "No Negative" or review == "No Positive":
        return 0
    return vader_sentiment.polarity_scores(review)["compound"]    
```

Programınızın ilerleyen aşamalarında duygu analizini hesaplamaya hazır olduğunuzda, bunu her yoruma şu şekilde uygulayabilirsiniz:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Bu işlem bilgisayarımda yaklaşık 120 saniye sürüyor, ancak süre her bilgisayarda değişebilir. Sonuçları yazdırıp duygu analizinin yorumla eşleşip eşleşmediğini görmek isterseniz:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Dosyayı yarışmada kullanmadan önce yapılması gereken son şey, dosyayı kaydetmektir! Ayrıca, çalışmayı kolaylaştırmak için eklediğiniz tüm yeni sütunları yeniden sıralamayı da düşünebilirsiniz (bir insan için bu kozmetik bir değişikliktir).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Şu kodun tamamını çalıştırmalısınız: [analiz not defteri](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (çalıştırdıktan sonra [filtreleme not defterinizi](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) oluşturmak için Hotel_Reviews_Filtered.csv dosyasını).

Özetlemek gerekirse, adımlar şunlardır:

1. Orijinal veri kümesi dosyası **Hotel_Reviews.csv** önceki derste şu araçla incelenir: [veri keşfi not defteri](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv şu araçla filtrelenir: [filtreleme not defteri](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ve sonuç olarak **Hotel_Reviews_Filtered.csv elde edilir**
3. Hotel_Reviews_Filtered.csv şu araçla işlenir: [duygu analizi not defteri](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) ve sonuç olarak **Hotel_Reviews_NLP.csv elde edilir**
4. Kullanım: Hotel_Reviews_NLPAşağıdaki NLP Yarışması'nda .csv dosyasını

### Sonuç

Başladığınızda, sütunları ve verileri olan ancak tamamı doğrulanamayan veya kullanılamayan bir veri kümeniz vardı. Verileri incelediniz, ihtiyacınız olmayanları filtrelediniz, etiketleri yararlı bir biçime dönüştürdünüz, kendi ortalamalarınızı hesapladınız, duygu analiziyle ilgili bazı sütunlar eklediniz ve umarız doğal metinleri işleme hakkında ilginç şeyler öğrendiniz.

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Yarışma

Artık veri kümenizin duygu analizini yaptığınıza göre, bu müfredatta öğrendiğiniz stratejileri kullanıp kullanamayacağınıza bakın (belki kümeleme?) duygu analizi etrafındaki örüntüleri belirlemek için. 

## Gözden Geçirme ve Bireysel Çalışma

Şu modülü inceleyin: [bu Learn modülünü](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) metinlerde duygu analizini daha iyi anlamak ve farklı araçları kullanarak keşfetmek için.
## Ödev 

[Farklı bir veri kümesini deneyin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->