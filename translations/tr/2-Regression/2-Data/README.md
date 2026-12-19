# Scikit-learn ile bir regresyon modeli oluşturun: verileri hazırlama ve görselleştirme

![Veri görselleştirme infografiği](../../../../translated_images/tr/data-visualization.54e56dded7c1a804.webp)

İnfografiği hazırlayan: [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Bu dersin R sürümü mevcuttur!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Giriş

Scikit-learn ile makine öğrenmesi modeli oluşturmaya başlamak için ihtiyaç duyduğunuz araçları kurduğunuza göre artık verilerinizle ilgili sorular sormaya hazırsınız. Verilerle çalışırken ve ML çözümleri uygularken, veri kümenizin potansiyelini tam anlamıyla ortaya çıkarmak için doğru soruyu nasıl soracağınızı anlamak çok önemlidir.

Bu derste şunları öğreneceksiniz:

- Verilerinizi model oluşturmak için nasıl hazırlayacağınızı.
- Veri görselleştirme için Matplotlib'i nasıl kullanacağınızı.
- Daha etkileyici veri görselleştirmeleri için Seaborn'u nasıl kullanacağınızı.

## Verilerinize doğru soruyu sormak

Yanıtlanmasını istediğiniz soru, hangi tür ML algoritmalarından yararlanacağınızı belirler. Alacağınız yanıtın kalitesi de büyük ölçüde verilerinizin niteliğine bağlıdır.

Şuradaki [verilere](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) bir göz atın. Bu .csv dosyasını VS Code'da açabilirsiniz. Hızlıca göz attığınızda boş hücreler olduğunu ve metinlerle sayısal verilerin bir arada bulunduğunu hemen fark edeceksiniz. Ayrıca, içinde 'sacks', 'bins' ve başka değerlerin karışık olarak bulunduğu 'Package' adlı tuhaf bir sütun da var. Aslında veriler biraz dağınık.

[![Yeni başlayanlar için ML - Veri kümesini analiz etme ve temizleme](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Bu ders için verilerin hazırlanmasını anlatan kısa bir video için yukarıdaki görsele tıklayın.

Aslında, bir ML modeli oluşturmak için olduğu gibi kullanıma tamamen hazır bir veri kümesiyle karşılaşmak pek sık rastlanan bir durum değildir. Bu derste, standart Python kitaplıklarını kullanarak ham bir veri kümesini nasıl hazırlayacağınızı öğreneceksiniz. Ayrıca verileri görselleştirmek için çeşitli teknikler de öğreneceksiniz.

## Vaka çalışması: “kabak pazarı”

Bu klasörün kök dizininde bir .csv dosyası bulacaksınız; dosyanın adı `data` şöyle: [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) Bu dosyada, şehirlere göre gruplandırılmış kabak pazarına ilişkin 1757 satır veri bulunuyor. Bunlar, şu kaynaktan alınmış ham verilerdir: [Specialty Crops Terminal Markets Standard Reports](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) ABD Tarım Bakanlığı tarafından yayımlanmıştır.

### Verileri hazırlama

Bu veriler kamu malıdır. USDA web sitesinden şehir başına ayrı dosyalar hâlinde indirilebilir. Çok fazla ayrı dosya olmasını önlemek için tüm şehirlerin verilerini tek bir elektronik tabloda birleştirdik; bu nedenle veriler bir miktar _önceden_ hazırlanmış durumda. Şimdi verilere daha yakından bakalım.

### Kabak verileri - ilk çıkarımlar

Bu verilerde dikkatinizi ne çekiyor? Metinlerin, sayıların, boş hücrelerin ve anlamlandırmanız gereken tuhaf değerlerin bir arada bulunduğunu zaten gördünüz.

Regresyon tekniğini kullanarak bu verilerle ilgili nasıl bir soru sorabilirsiniz? Örneğin, “Belirli bir ayda satılan kabağın fiyatını tahmin et” olabilir. Verilere yeniden baktığınızda, bu görev için gereken veri yapısını oluşturmak üzere bazı değişiklikler yapmanız gerektiğini görürsünüz.
## Alıştırma - kabak verilerini analiz etme

Şunu kullanalım: [Pandas](https://pandas.pydata.org/), (adının açılımı `Python Data Analysis`) olan bu araç, kabak verilerini şekillendirmek, analiz etmek ve hazırlamak için çok kullanışlıdır.

### Önce eksik tarihleri kontrol edin

Öncelikle eksik tarihleri kontrol etmek için şu adımları uygulamanız gerekir:

1. Tarihleri ay biçimine dönüştürün (bunlar ABD tarihleri olduğundan, biçim `MM/DD/YYYY`).
2. Ayı yeni bir sütuna çıkarın.

Visual Studio Code'da _notebook.ipynb_ dosyasını açın ve elektronik tabloyu yeni bir Pandas dataframe'ine aktarın.

1. Şu işlevi `head()` kullanarak ilk beş satırı görüntüleyin.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Son beş satırı görüntülemek için hangi işlevi kullanırsınız?

1. Geçerli dataframe'de eksik veri olup olmadığını kontrol edin:

    ```python
    pumpkins.isnull().sum()
    ```

    Eksik veriler var, ancak mevcut görev için önemli olmayabilir.

1. Dataframe'inizle çalışmayı kolaylaştırmak için yalnızca ihtiyaç duyduğunuz sütunları seçin. Bunun için, özgün dataframe'den bir satır grubunu `loc` çıkaran işlevi kullanın (ilk parametre olarak iletilen) ve sütunları (ikinci parametre olarak iletilen). Aşağıdaki örnekteki `:` ifadesi “tüm satırlar” anlamına gelir.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### İkinci olarak, kabağın ortalama fiyatını belirleyin

Belirli bir aydaki kabağın ortalama fiyatını nasıl belirleyeceğinizi düşünün. Bu görev için hangi sütunları seçersiniz? İpucu: 3 sütuna ihtiyacınız olacak.

Çözüm: `Low Price` ve `High Price` sütunlarının ortalamasını alarak yeni Price sütununu doldurun ve Date sütununu yalnızca ayı gösterecek şekilde dönüştürün. Neyse ki yukarıdaki kontrole göre tarihlerde veya fiyatlarda eksik veri yok.

1. Ortalamayı hesaplamak için şu kodu ekleyin:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Kontrol etmek istediğiniz herhangi bir veriyi `print(month)`.

2. kullanarak yazdırabilirsiniz. Şimdi dönüştürdüğünüz verileri yeni bir Pandas dataframe'ine kopyalayın:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Dataframe'inizi yazdırdığınızda, yeni regresyon modelinizi oluşturabileceğiniz temiz ve düzenli bir veri kümesi görürsünüz.

### Ama durun! Burada tuhaf bir şey var

Şuna bakarsanız `Package` sütununa, kabakların birçok farklı ölçü birimiyle satıldığını görürsünüz. Bazıları '1 1/9 bushel' ölçüsüyle, bazıları '1/2 bushel' ölçüsüyle; bazıları adetle, bazıları libreyle, bazılarıysa genişliği değişen büyük kutularda satılıyor.

> Kabakları tutarlı biçimde tartmak çok zor görünüyor

Özgün verileri inceleyince, `Unit of Sale` değeri 'EACH' veya 'PER BIN' olan her şeyin `Package` türünün de inç, bin veya 'each' olduğunu görmek ilginç. Kabakları tutarlı biçimde tartmak çok zor görünüyor; bu nedenle `Package` sütununda 'bushel' metni bulunan kabakları seçerek verileri filtreleyelim.

1. Dosyanın en üstüne, ilk .csv içe aktarma satırının altına bir filtre ekleyin:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Verileri şimdi yazdırırsanız, bushel cinsinden satılan kabaklara ait yaklaşık 415 satır veri kaldığını görebilirsiniz.

### Ama durun! Yapılacak bir şey daha var

Bushel miktarının satırdan satıra değiştiğini fark ettiniz mi? Fiyatı bushel başına gösterecek şekilde normalleştirmeniz gerekiyor; bunun için fiyatı standartlaştıracak hesaplamalar yapın.

1. Şu veri çerçevesini oluşturan kod bloğundan sonra bu satırları ekleyin: new_pumpkins dataframe'i:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Şuna göre, [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), bir bushel'in ağırlığı ürünün türüne bağlıdır; çünkü bushel bir hacim ölçüsüdür. “Örneğin bir bushel domatesin 56 libre olması beklenir... Yapraklar ve yeşillikler daha az ağırlıkla daha fazla yer kaplar; bu nedenle bir bushel ıspanak yalnızca 20 libre gelir.” İşler epey karmaşık! Bushel'i libreye dönüştürmekle uğraşmayalım; bunun yerine bushel başına fiyat belirleyelim. Ancak tüm bu kabak bushel'lerini incelemek, verilerinizin niteliğini anlamanın ne kadar önemli olduğunu gösteriyor!

Artık bushel ölçüsüne göre birim başına fiyatları analiz edebilirsiniz. Verileri bir kez daha yazdırırsanız nasıl standartlaştırıldığını görebilirsiniz.

✅ Yarım bushel olarak satılan kabakların çok pahalı olduğunu fark ettiniz mi? Nedenini bulabilir misiniz? İpucu: Küçük kabaklar büyüklerden çok daha pahalıdır; bunun nedeni muhtemelen bir bushel'e çok daha fazla küçük kabak sığmasıdır, çünkü içi boş büyük bir turta kabağı çok yer kaplar.

## Görselleştirme stratejileri

Veri bilimcisinin görevlerinden biri, üzerinde çalıştığı verilerin niteliğini ve kalitesini ortaya koymaktır. Bunun için genellikle verilerin farklı yönlerini gösteren ilgi çekici görselleştirmeler, çizimler, grafikler ve çizelgeler oluşturur. Böylece başka türlü fark edilmesi zor olan ilişkileri ve eksiklikleri görsel olarak gösterebilirler.

[![Yeni başlayanlar için ML - Matplotlib ile verileri görselleştirme](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Bu dersin verilerini görselleştirme sürecini anlatan kısa bir video için yukarıdaki görsele tıklayın.

Görselleştirmeler, verilere en uygun makine öğrenmesi tekniğini belirlemeye de yardımcı olabilir. Örneğin, bir çizgiyi takip ediyor gibi görünen bir dağılım grafiği, verilerin doğrusal regresyon çalışmasına uygun olduğuna işaret eder.

Jupyter notebook'larında iyi çalışan veri görselleştirme kitaplıklarından biri [Matplotlib'dir](https://matplotlib.org/) (ve bunu önceki derste de görmüştünüz).

> Veri görselleştirme konusunda daha fazla deneyim kazanmak için [bu eğitimlere göz atın](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Alıştırma - Matplotlib ile denemeler yapın

Yeni oluşturduğunuz dataframe'i göstermek için bazı temel grafikler oluşturmayı deneyin. Temel bir çizgi grafiği ne gösterir?

1. Dosyanın en üstüne, Pandas içe aktarma satırının altına Matplotlib'i aktarın:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Not defterinin tamamını yeniden çalıştırarak güncelleyin.
1. Not defterinin en altına, verileri kutu grafiği olarak çizmek için bir hücre ekleyin:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Fiyat ile ay arasındaki ilişkiyi gösteren bir dağılım grafiği](../../../../translated_images/tr/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Daha kullanışlı hâle getirin

Grafiklerin yararlı veriler göstermesi için genellikle verileri bir şekilde gruplandırmanız gerekir. Y ekseninde ayların gösterildiği ve verilerin dağılımının göründüğü bir grafik oluşturalım.

1. Gruplandırılmış bir çubuk grafik oluşturmak için bir hücre ekleyin:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Fiyat ile ay arasındaki ilişkiyi gösteren bir çubuk grafik](../../../../translated_images/tr/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Alıştırma - Seaborn ile denemeler yapın

Matplotlib güçlüdür, ancak düzgün ve etkileyici bir grafik oluşturmak için çok fazla kod yazmak gerekebilir. [Seaborn](https://seaborn.pydata.org/) şu kitaplıktır: _Matplotlib üzerine_ kurulmuş ve istatistiksel veri görselleştirme için tasarlanmıştır. Pandas dataframe'leriyle doğrudan çalışır, varsayılan olarak çekici stiller uygular ve çok daha az kodla bilgilendirici grafikler oluşturmanızı sağlar. Seaborn, Matplotlib nesneleri döndürdüğünden sonucu ayrıntılı olarak düzenlemek için Matplotlib hakkında bildiğiniz her şeyi kullanmaya devam edebilirsiniz.

> Seaborn henüz yüklü değilse şu komutla yükleyin: `pip install seaborn`.

1. Not defterinin en üstüne, diğer içe aktarma satırlarının altına Seaborn'u aktarın. Geleneksel olarak şu adla içe aktarılır: `sns`:

    ```python
    import seaborn as sns
    ```

### İlişkileri göstermek için dağılım grafikleri

Model oluşturmadan önce verileri incelemenin önemli bir bölümü, değişkenler arasındaki _ilişkileri_ aramaktır. Bir [dağılım grafiği](https://en.wikipedia.org/wiki/Scatter_plot) bunun için en iyi araçlardan biridir: noktalar bir çizgiyi takip ediyor gibi görünüyorsa, iki değişken ilişkili olabilir. Bu da doğrusal regresyon modelinin işe yarayabileceğine dair iyi bir işarettir.

1. Önceki fiyat-ay dağılım grafiğini bu kez Seaborn'un [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (ilişkisel grafiğini)kullanarak yeniden oluşturun. Bu grafik dataframe sütunlarınızla doğrudan çalışır:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Fiyat ile ay arasındaki ilişkiyi gösteren bir Seaborn dağılım grafiği](../../../../translated_images/tr/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Şunu ileterek çizgi grafiğine geçebilirsiniz: `kind="line"`. Seaborn ayrıca çizginin çevresindeki güven aralığını gösteren gölgeli bir bant çizer:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Fiyat ile ay arasındaki ilişkiyi gösteren bir Seaborn çizgi grafiği](../../../../translated_images/tr/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Dağılımları göstermek için çubuk grafikler

Daha önce Matplotlib ile bir çubuk grafik oluşturmak için verileri elle gruplandırdınız. Seaborn'ın [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorik grafiği) gruplandırma ve toplama işlemlerini sizin yerinize yapabilir. Varsayılan olarak `kind="bar"` her kategorinin ortalamasını ve güven aralığını gösteren siyah bir çizgiyi gösterir.

1. Aylara göre ortalama fiyatın çubuk grafiğini oluşturun:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Aylara göre fiyat dağılımını gösteren bir Seaborn çubuk grafiği](../../../../translated_images/tr/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Korelasyonları göstermek için ısı haritaları

Dağılım grafikleri aynı anda iki değişkeni karşılaştırır. Birden fazla sayısal sütun olduğunda bir [ısı haritası](https://en.wikipedia.org/wiki/Heat_map) arasındaki ilişkinin gücünü görmenizi sağlar _her_ sütun çiftini aynı anda. Bu, bir modele hangi özellikleri vereceğinize karar vermeden önce en yüksek korelasyona sahip olanları belirlemenin yaygın bir yoludur (ve aynı tür grafik, daha sonra sınıflandırmada karmaşıklık matrislerini göstermek için de kullanılır).

1. Pandas ile bir korelasyon matrisi oluşturun, ardından bunu Seaborn'ın [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). `annot=True` seçeneği her hücrede korelasyon değerlerini yazdırır:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Sayısal sütunlar arasındaki korelasyonları gösteren bir Seaborn ısı haritası](../../../../translated_images/tr/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib mi, Seaborn mı?

Her iki kütüphaneyi de öğrenmek faydalıdır:

- **Matplotlib** bir grafiğin her öğesi üzerinde ayrıntılı kontrol sağlar ve diğer Python çizim kütüphanelerinin neredeyse tamamının temelini oluşturur.
- **Seaborn** istatistiksel grafikler için daha üst düzey işlevler ve çekici varsayılan ayarlar sunar, doğrudan veri çerçeveleriyle çalışır ve keşifsel veri analizi için genellikle daha hızlıdır.

Yaygın bir iş akışı, verilerinizi hızla keşfetmek için Seaborn'ı kullanmak, ardından ayrıntıları özelleştirmeniz gerektiğinde Matplotlib'e geçmektir.

---

## 🚀Meydan okuma

Matplotlib ve Seaborn'ın sunduğu farklı görselleştirme türlerini keşfedin. Regresyon problemleri için en uygun türler hangileridir?

## [Ders sonrası sınav](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Gözden geçirme ve bireysel çalışma

Verileri görselleştirmenin birçok yoluna göz atın. Kullanılabilir çeşitli kütüphanelerin bir listesini yapın ve örneğin 2B görselleştirmeler ile 3B görselleştirmeler gibi farklı görev türleri için hangilerinin en uygun olduğunu not edin. Neler keşfediyorsunuz?

## Ödev

[Görselleştirmeyi keşfetme](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->