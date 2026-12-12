# Scikit-learn kullanarak bir regresyon modeli oluşturun: verileri hazırlama ve görselleştirme

![Veri görselleştirme infografiği](../../../../translated_images/tr/data-visualization.54e56dded7c1a804.webp)

İnfografik: [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Bu ders R'de kullanılabilir!!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Giriş

Scikit-learn ile makine öğrenmesi modeli oluşturmaya başlamak için gereken araçları artık kurduğunuza göre, verileriniz hakkında sorular sormaya hazırsınız. Verilerle çalışırken ve makine öğrenmesi çözümlerini uygularken, veri kümenizin potansiyelini doğru şekilde ortaya çıkarmak için doğru soruyu nasıl soracağınızı anlamak çok önemlidir.

Bu derste şunları öğreneceksiniz:

- Model oluşturmak için verilerinizi nasıl hazırlayacağınızı.
- Verileri görselleştirmek için Matplotlib'i nasıl kullanacağınızı.
- Daha etkileyici veri görselleştirmeleri için Seaborn'u nasıl kullanacağınızı.

## Verilerinize doğru soruyu sormak

Yanıtını bulmanız gereken soru, hangi tür makine öğrenmesi algoritmalarından yararlanacağınızı belirler. Alacağınız yanıtın kalitesi ise büyük ölçüde verilerinizin niteliğine bağlıdır.

Şuna bir göz atın: [verilere](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) . Bu .csv dosyasını VS Code'da açabilirsiniz. Hızlıca göz attığınızda boş hücreler ve metinlerle sayısal verilerin bir arada olduğunu hemen göreceksiniz. Ayrıca verilerin 'sacks', 'bins' ve başka değerlerin karışımından oluştuğu 'Package' adlı tuhaf bir sütun da var. Aslında veriler biraz dağınık.

[![Yeni başlayanlar için makine öğrenmesi - Bir veri kümesini analiz etme ve temizleme](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Bu dersin verilerini hazırlama sürecini anlatan kısa bir video için yukarıdaki görsele tıklayın.

Aslında, kullanıma hazır bir makine öğrenmesi modeli oluşturmak için tamamen hazır bir veri kümesinin önünüze gelmesi pek sık rastlanan bir durum değildir. Bu derste, standart Python kütüphanelerini kullanarak ham bir veri kümesini nasıl hazırlayacağınızı öğreneceksiniz. Ayrıca verileri görselleştirmek için çeşitli teknikler de öğreneceksiniz.

## Örnek olay: 'balkabağı pazarı'

Bu klasörün kök dizininde bir .csv dosyası bulacaksınız; `data` adlı [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) dosyasında, şehirlere göre gruplandırılmış balkabağı pazarı hakkında 1757 satır veri bulunuyor. Bu ham veriler şu kaynaktan alınmıştır: [Özel Ürünler Terminal Pazarları Standart Raporları](https://www.marketnews.usda.gov/mnp/fv-report-config-step1?type=termPrice) ABD Tarım Bakanlığı tarafından yayımlanmıştır.

### Verileri hazırlama

Bu veriler kamu malıdır. USDA web sitesinden, her şehir için ayrı dosyalar hâlinde indirilebilir. Çok sayıda ayrı dosya olmasın diye tüm şehir verilerini tek bir e-tabloda birleştirdik; dolayısıyla veriler zaten _hazırlanmış_ durumda. Şimdi verilere biraz daha yakından bakalım.

### Balkabağı verileri - ilk çıkarımlar

Bu verilerde neler dikkatinizi çekiyor? Metinlerin, sayıların, boş hücrelerin ve anlamlandırmanız gereken tuhaf değerlerin bir arada olduğunu zaten gördünüz.

Regresyon tekniği kullanarak bu veriler hakkında hangi soruyu sorabilirsiniz? Örneğin, "Belirli bir ayda satılan balkabağının fiyatını tahmin edin" diyebilirsiniz. Verilere tekrar baktığımızda, bu görev için gereken veri yapısını oluşturmak üzere bazı değişiklikler yapmanız gerektiğini görüyoruz.
## Alıştırma - balkabağı verilerini analiz etme

Şunu kullanalım: [Pandas](https://pandas.pydata.org/), (adı, ... anlamına gelir `Python Data Analysis`) verileri şekillendirmek, incelemek ve bu balkabağı verilerini hazırlamak için çok kullanışlı bir araçtır.

### Önce eksik tarihleri kontrol edin

Öncelikle eksik tarihleri kontrol etmek için şu adımları uygulamanız gerekir:

1. Tarihleri ay biçimine dönüştürün (bunlar ABD tarihleri olduğundan biçim `MM/DD/YYYY`).
2. Ayı yeni bir sütuna çıkarın.

Visual Studio Code'da _notebook.ipynb_ dosyasını açın ve e-tabloyu yeni bir Pandas veri çerçevesine aktarın.

1. İlk beş satırı görüntülemek için `head()` işlevini kullanın.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Son beş satırı görüntülemek için hangi işlevi kullanırsınız?

1. Mevcut veri çerçevesinde eksik veri olup olmadığını kontrol edin:

    ```python
    pumpkins.isnull().sum()
    ```

    Eksik veri var, ancak belki de bu görev açısından önemli değildir.

1. Veri çerçevenizle çalışmayı kolaylaştırmak için, ihtiyacınız olan sütunları seçin; bunun için özgün veri çerçevesinden bir grup satırı çıkaran `loc` işlevini kullanın (ilk parametre olarak verilen) ve sütunları (ikinci parametre olarak verilen). Aşağıdaki durumda `:` ifadesi "tüm satırlar" anlamına gelir.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### İkinci olarak, balkabağının ortalama fiyatını belirleyin

Belirli bir ayda balkabağının ortalama fiyatını nasıl belirleyeceğinizi düşünün. Bu görev için hangi sütunları seçersiniz? İpucu: 3 sütuna ihtiyacınız olacak.

Çözüm: Yeni Price sütununu doldurmak için `Low Price` ve `High Price` sütunlarının ortalamasını alın ve Date sütununu yalnızca ayı gösterecek şekilde dönüştürün. Neyse ki yukarıdaki kontrole göre tarihlerde veya fiyatlarda eksik veri yok.

1. Ortalamayı hesaplamak için aşağıdaki kodu ekleyin:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Kontrol etmek istediğiniz verileri yazdırmak için `print(month)`.

2. şimdi dönüştürdüğünüz verileri yeni bir Pandas veri çerçevesine kopyalayın:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Veri çerçevenizi yazdırdığınızda, yeni regresyon modelinizi oluşturabileceğiniz temiz ve düzenli bir veri kümesi göreceksiniz.

### Ama durun! Burada tuhaf bir şey var

Şuna bakarsanız: `Package` sütununda, balkabaklarının birçok farklı ölçü biriminde satıldığını göreceksiniz. Bazıları '1 1/9 bushel' ölçüsüyle, bazıları '1/2 bushel' ölçüsüyle satılıyor; bazıları adet başına, bazıları pound başına, bazılarıysa farklı genişliklerdeki büyük kutularda satılıyor.

> Balkabaklarının ağırlığını tutarlı biçimde ölçmek çok zor görünüyor

Özgün verileri biraz daha incelediğimizde, 'EACH' veya 'PER BIN' değerine sahip her şeyin `Unit of Sale` biriminin de inç başına, kutu başına veya 'adet' olduğunu görmek ilginç. Balkabaklarının ağırlığını tutarlı biçimde ölçmek çok zor görünüyor; bu nedenle `Package` sütununda 'bushel' metni bulunan balkabaklarını seçerek verileri filtreleyelim. `Package` sütununda.

1. Dosyanın en üstüne, ilk .csv içe aktarma satırının altına bir filtre ekleyin:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Verileri şimdi yazdırırsanız, bushel ile satılan balkabaklarını içeren yaklaşık 415 satırın geldiğini görebilirsiniz.

### Ama durun! Yapmanız gereken bir şey daha var

Bushel miktarının her satırda değiştiğini fark ettiniz mi? Fiyatları bushel başına gösterecek şekilde normalleştirmeniz, yani standartlaştırmak için bazı hesaplamalar yapmanız gerekiyor.

1. Şu veri çerçevesini oluşturan kod bloğunun new_pumpkins ardına şu satırları ekleyin:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Şuna göre [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308)'e göre, bushel'in ağırlığı ürünün türüne bağlıdır; çünkü bushel bir hacim ölçüsüdür. "Örneğin bir bushel domatesin 56 pound olması gerekir... Yapraklı sebzeler ve yeşillikler daha az ağırlıkla daha çok yer kaplar; bu nedenle bir bushel ıspanak yalnızca 20 pound gelir." İşler oldukça karmaşık.! Bushel'i pound'a çevirmeye uğraşmayalım; bunun yerine bushel başına fiyatı kullanalım. Ancak balkabağı bushel'leri üzerine yaptığımız bu inceleme, verilerinizin niteliğini anlamanın ne kadar önemli olduğunu gösteriyor!

Artık bushel ölçüsüne göre birim başına fiyatları analiz edebilirsiniz. Verileri bir kez daha yazdırırsanız, nasıl standartlaştırıldığını görebilirsiniz.

✅ Yarım bushel olarak satılan balkabaklarının çok pahalı olduğunu fark ettiniz mi? Bunun nedenini bulabilir misiniz? İpucu: Küçük balkabakları büyük olanlardan çok daha pahalıdır; muhtemelen içi boş, büyük bir turta balkabağının kapladığı boşluk nedeniyle bir bushel'e çok daha fazla sayıda sığarlar.

## Görselleştirme stratejileri

Veri bilimcisinin görevlerinden biri, üzerinde çalıştığı verilerin kalitesini ve niteliğini göstermektir. Bunun için genellikle verilerin farklı yönlerini ortaya koyan ilgi çekici görselleştirmeler, çizimler, grafikler ve çizelgeler oluştururlar. Böylece ilişkileri ve aksi takdirde ortaya çıkarması zor olan boşlukları görsel olarak gösterebilirler.

[![Yeni başlayanlar için makine öğrenmesi - Matplotlib ile verileri görselleştirme](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Bu dersin verilerini görselleştirme sürecini anlatan kısa bir video için yukarıdaki görsele tıklayın.

Görselleştirmeler, verilere en uygun makine öğrenmesi tekniğini belirlemeye de yardımcı olabilir. Örneğin, bir çizgiyi izliyor gibi görünen bir dağılım grafiği, verilerin doğrusal regresyon çalışmasına uygun bir aday olduğunu gösterir.

Jupyter not defterlerinde iyi çalışan bir veri görselleştirme kütüphanesi [Matplotlib'dir](https://matplotlib.org/) (bunu önceki derste de gördünüz).

> Veri görselleştirme konusunda daha fazla deneyim kazanmak için [bu eğitimlere göz atın](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Alıştırma - Matplotlib'i deneyin

Az önce oluşturduğunuz yeni veri çerçevesini göstermek için bazı temel grafikler oluşturmaya çalışın. Basit bir çizgi grafiği ne gösterirdi?

1. Dosyanın en üstüne, Pandas içe aktarma satırının altına Matplotlib'i aktarın:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Güncellemek için not defterinin tamamını yeniden çalıştırın.
1. Not defterinin en altına, verileri kutu grafiği olarak çizmek için bir hücre ekleyin:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Fiyat-ay ilişkisini gösteren bir dağılım grafiği](../../../../translated_images/tr/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Grafiği kullanışlı hâle getirin

Grafiklerin kullanışlı veriler göstermesi için genellikle verileri bir şekilde gruplandırmanız gerekir. Y ekseninde ayların gösterildiği ve verilerin dağılımının görülebildiği bir grafik oluşturalım.

1. Gruplandırılmış bir çubuk grafik oluşturmak için bir hücre ekleyin:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Fiyat-ay ilişkisini gösteren bir çubuk grafik](../../../../translated_images/tr/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Alıştırma - Seaborn'u deneyin

Matplotlib güçlüdür, ancak düzgün görünümlü bir grafik oluşturmak için çok fazla kod yazmak gerekebilir. [Seaborn](https://seaborn.pydata.org/) şunun üzerine kurulmuş bir kütüphanedir: _temelindeki_ Matplotlib; istatistiksel veri görselleştirmesi için tasarlanmıştır. Pandas veri çerçeveleriyle doğrudan çalışır, varsayılan olarak çekici stiller uygular ve çok daha az kodla bilgilendirici grafikler oluşturmanızı sağlar. Seaborn, Matplotlib nesneleri döndürdüğünden, sonucu ince ayarlamak için Matplotlib hakkında bildiğiniz her şeyi kullanmaya devam edebilirsiniz.

> Seaborn yüklü değilse, şu komutla yükleyin: `pip install seaborn`.

1. Not defterinin en üstünde, diğer içe aktarma satırlarının altına Seaborn'u aktarın. Genellikle şu adla içe aktarılır: `sns`:

    ```python
    import seaborn as sns
    ```

### İlişkileri göstermek için dağılım grafikleri

Model oluşturmadan önce verileri keşfetmenin önemli bir kısmı, değişkenler arasındaki _ilişkileri_ aramaktır. Bir [dağılım grafiği](https://en.wikipedia.org/wiki/Scatter_plot) bunun için en iyi araçlardan biridir: noktalar bir çizgiyi izliyor gibi görünüyorsa, iki değişken arasında korelasyon olabilir; bu da doğrusal regresyon modelinin işe yarayabileceğine dair iyi bir işarettir.

1. Bu kez Seaborn'un şu işlevini kullanarak, önceki fiyat-ay dağılım grafiğini yeniden oluşturun: [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (ilişkisel grafik), bu işlev doğrudan veri çerçevenizin sütunlarıyla çalışır:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Fiyat-ay ilişkisini gösteren bir Seaborn dağılım grafiği](../../../../translated_images/tr/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Şunu kullanarak çizgi grafiğine geçebilirsiniz: `kind="line"`. Seaborn, çizginin çevresindeki güven aralığını gösteren gölgeli bir bant da çizer:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Fiyat-ay ilişkisini gösteren bir Seaborn çizgi grafiği](../../../../translated_images/tr/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Dağılımları göstermek için çubuk grafikler

Daha önce Matplotlib ile çubuk grafik oluşturmak için verileri elle gruplandırdınız. Seaborn'un [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorik grafiği) gruplandırma ve toplama işlemlerini sizin yerinize yapabilir. Varsayılan olarak `kind="bar"` her kategorinin ortalamasını ve güven aralığını gösteren siyah bir çizgiyi gösterir.

1. Aylara göre ortalama fiyatın çubuk grafiğini oluşturun:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Aylara göre fiyat dağılımını gösteren bir Seaborn çubuk grafiği](../../../../translated_images/tr/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Korelasyonları göstermek için ısı haritaları

Dağılım grafikleri aynı anda iki değişkeni karşılaştırır. Birden fazla sayısal sütununuz olduğunda, bir [ısı haritası](https://en.wikipedia.org/wiki/Heat_map) arasındaki ilişkinin gücünü görmenizi sağlar _her_ sütun çiftini aynı anda. Bu, bir modele hangi özellikleri vereceğinize karar vermeden önce en çok korelasyon gösteren özellikleri belirlemenin yaygın bir yoludur ((aynı tür grafik daha sonra sınıflandırmada karışıklık matrislerini göstermek için de kullanılır)).

1. Pandas ile bir korelasyon matrisi oluşturun, ardından Seaborn'un [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)ile çizin. `annot=True` seçeneği her hücredeki korelasyon değerlerini gösterir:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Sayısal sütunlar arasındaki korelasyonları gösteren bir Seaborn ısı haritası](../../../../translated_images/tr/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib mi, Seaborn mu?

Her iki kütüphaneyi de bilmekte fayda var:

- **Matplotlib** grafiğin her öğesi üzerinde ayrıntılı denetim sağlar ve neredeyse diğer tüm Python grafik kütüphanelerinin temelini oluşturur.
- **Seaborn** istatistiksel grafikler için daha üst düzey işlevler ve çekici varsayılan ayarlar sunar, doğrudan dataframe'lerle çalışır ve keşifsel veri analizi için genellikle daha hızlıdır.

Yaygın bir iş akışı, verilerinizi hızlıca keşfetmek için Seaborn'u kullanmak, ardından ayrıntıları özelleştirmeniz gerektiğinde Matplotlib'e geçmektir.

---

## 🚀 Meydan okuma

Matplotlib ve Seaborn'un sunduğu farklı görselleştirme türlerini keşfedin. Regresyon problemleri için en uygun türler hangileri?

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Gözden geçirme ve bireysel çalışma

Verileri görselleştirmenin pek çok yolunu inceleyin. Mevcut çeşitli kütüphanelerin bir listesini oluşturun ve hangilerinin hangi görev türleri için en uygun olduğunu not edin; örneğin 2B görselleştirmeler ile 3B görselleştirmeler. Neler keşfediyorsunuz?

## Ödev

[Görselleştirmeyi keşfetme](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->