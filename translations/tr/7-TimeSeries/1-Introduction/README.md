# Zaman serisi tahminine giriş

![Eskiz notunda zaman serilerinin özeti](../../../../translated_images/tr/ml-timeseries.fb98d25f1013fc0c.webp)

> Eskiz notu: [Tomomi Imura](https://www.twitter.com/girlie_mac)

Bu derste ve bir sonraki derste, makine öğrenimi bilimcilerinin araç setinde ilginç ve değerli bir yere sahip olan, ancak diğer konular kadar bilinmeyen zaman serisi tahmini hakkında biraz bilgi edineceksiniz. Zaman serisi tahmini bir tür “kristal küre” gibidir: fiyat gibi bir değişkenin geçmiş performansına dayanarak gelecekteki olası değerini tahmin edebilirsiniz.

[![Zaman serisi tahminine giriş](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Zaman serisi tahmini hakkındaki videoyu izlemek için yukarıdaki görsele tıklayın

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Fiyatlandırma, envanter ve tedarik zinciri sorunlarına doğrudan uygulanabildiği için işletmeler açısından gerçek değer taşıyan, yararlı ve ilgi çekici bir alandır. Gelecekteki performansı daha iyi tahmin etmek için daha fazla içgörü elde etmede derin öğrenme teknikleri kullanılmaya başlanmış olsa da zaman serisi tahmini, klasik makine öğrenimi tekniklerinden büyük ölçüde yararlanan bir alan olmaya devam ediyor.

> Penn State'in yararlı zaman serisi müfredatına [buradan](https://online.stat.psu.edu/stat510/Lesson01)

## Giriş

Zaman içinde ne sıklıkla ve ne kadar süreyle kullanıldıklarına ilişkin veri sağlayan bir dizi akıllı park sayacını yönettiğinizi varsayalım.

> Sayacın geçmiş performansına dayanarak arz ve talep yasalarına göre gelecekteki değerini tahmin edebilseydiniz nasıl olurdu?

Amacınıza ulaşmak için ne zaman harekete geçeceğinizi doğru tahmin etmek, zaman serisi tahminiyle ele alınabilecek bir zorluktur. İnsanlar park yeri ararken yoğun zamanlarda daha fazla ücret ödemekten memnun olmazdı; ancak bu, sokakları temizlemek için gelir elde etmenin kesin bir yolu olurdu!

Bazı zaman serisi algoritması türlerini inceleyelim ve verileri temizleyip hazırlamak için bir not defteri başlatalım. Analiz edeceğiniz veriler, GEFCom2014 tahmin yarışmasından alınmıştır. 2012 ile 2014 arasındaki 3 yıla ait saatlik elektrik yükü ve sıcaklık değerlerinden oluşur. Elektrik yükü ve sıcaklığın geçmiş örüntülerini kullanarak gelecekteki elektrik yükü değerlerini tahmin edebilirsiniz.

Bu derste tahmin yapmak yerine geçmiş yük değerlerinin grafiğini çizeceksiniz. Bir saat sonrasına yönelik basit bir tahmin için, bu saatin yük değerini bir sonraki saat için tahmin olarak kullanabilirsiniz. Bu size bir **referans tahmini**: modeli karşılaştırmak için kullanabileceğiniz basit bir tahmin sağlar.

## Bazı tanımlar

“Zaman serisi” terimiyle karşılaştığınızda, bu terimin birkaç farklı bağlamda nasıl kullanıldığını anlamanız gerekir.

🎓 **Zaman serisi**

Matematikte, “zaman serisi, indekslenmiş (veya sıralanmış ya da grafiğe dökülmüş) zaman sırasındaki veri noktaları dizisidir. En yaygın biçimiyle, zaman içinde eşit aralıklarla yer alan ardışık noktalardan alınmış bir dizidir.” Zaman serisine örnek olarak [Dow Jones Sanayi Ortalaması](https://wikipedia.org/wiki/Time_series)endeksinin günlük kapanış değeri verilebilir. Zaman serisi grafiklerinin ve istatistiksel modellemenin kullanımı; sinyal işleme, hava durumu tahmini, deprem tahmini ve olayların gerçekleştiği ve veri noktalarının zaman içinde grafiğe dökülebildiği diğer alanlarda yaygındır.

🎓 **Zaman serisi analizi**

Zaman serisi analizi, yukarıda bahsedilen zaman serisi verilerinin analizidir. Zaman serisi verileri, kesintiye neden olan bir olaydan önceki ve sonraki gelişim örüntülerini belirleyen “kesintili zaman serileri” de dahil olmak üzere farklı biçimler alabilir. Zaman serisi için gereken analiz türü, verilerin niteliğine bağlıdır. Zaman serisi verileri sayılardan veya karakterlerden oluşan diziler biçiminde olabilir.

Yapılacak analizde frekans alanı ve zaman alanı, doğrusal ve doğrusal olmayan yöntemler de dahil olmak üzere çeşitli yöntemler kullanılır. [Daha fazla bilgi edinin](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) bu tür verileri analiz etmenin birçok yolu hakkında.

🎓 **Zaman serisi tahmini**

Zaman serisi tahmini, geçmişte toplanan verilerde görülen örüntülere dayanarak gelecekteki değerleri tahmin etmek için bir model kullanılmasıdır. Bir grafikte zaman indekslerini x değişkenleri olarak kullanarak zaman serisi verilerini incelemek için regresyon modellerinden yararlanmak mümkün olsa da bu tür veriler en iyi özel model türleri kullanılarak analiz edilir.

Zaman serisi verileri, doğrusal regresyonla analiz edilebilen verilerden farklı olarak sıralı gözlemler listesidir. En yaygın yöntem, “Autoregressive Integrated Moving Average” ifadesinin kısaltması olan ARIMA'dır.

[ARIMA modelleri](https://online.stat.psu.edu/stat510/Lesson01) “bir serinin mevcut değerini geçmiş değerlerle ve geçmiş tahmin hatalarıyla ilişkilendirir.” Bu modeller, verilerin zaman içinde sıralandığı zaman alanı verilerini analiz etmek için en uygunudur.

> Öğrenebileceğiniz birkaç ARIMA modeli türü vardır; [buradan](https://people.duke.edu/~rnau/411arim.htm) bilgi edinebilir ve bir sonraki derste bunlara değinebilirsiniz.

Bir sonraki derste, [Tek Değişkenli Zaman Serisi](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm)kullanarak bir ARIMA modeli oluşturacaksınız. Bu yaklaşım, değeri zaman içinde değişen tek bir değişkene odaklanır. Bu tür verilere örnek olarak [bu veri kümesi](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) Mauna Loa Gözlemevi'ndeki aylık CO2 yoğunluğunu kaydeder:

|  CO2   | YılAy | Yıl  | Ay |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Bu veri kümesinde zaman içinde değişen değişkeni belirleyin

## Zaman serisi verilerinde dikkate alınması gereken özellikler

Zaman serisi verilerine bakarken, verilerin [bazı özelliklere](https://online.stat.psu.edu/stat510/Lesson01) sahip olduğunu fark edebilirsiniz. Örüntülerini daha iyi anlamak için bunları dikkate almanız ve etkilerini azaltmanız gerekir. Zaman serisi verilerini analiz etmek istediğiniz bir “sinyal” olarak düşünürseniz, bu özellikleri “gürültü” olarak değerlendirebilirsiniz. Bazı istatistiksel tekniklerle bu özelliklerin etkilerini azaltarak “gürültüyü” düşürmeniz çoğu zaman gerekir.

Zaman serileriyle çalışabilmek için bilmeniz gereken bazı kavramlar şunlardır:

🎓 **Eğilimler**

Eğilimler, zaman içindeki ölçülebilir artışlar ve azalışlar olarak tanımlanır. [Daha fazlasını okuyun](https://machinelearningmastery.com/time-series-trends-in-python). Zaman serileri bağlamında bu, zaman serinizdeki eğilimleri nasıl kullanacağınız ve gerekirse nasıl ortadan kaldıracağınızla ilgilidir.

🎓 **[Mevsimsellik](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Mevsimsellik, örneğin satışları etkileyebilecek tatil dönemi yoğunluğu gibi dönemsel dalgalanmalar olarak tanımlanır. [Göz atın](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) farklı grafik türlerinin verilerdeki mevsimselliği nasıl gösterdiğine.

🎓 **Aykırı değerler**

Aykırı değerler, verilerdeki olağan değişkenlikten çok uzakta yer alır.

🎓 **Uzun dönemli döngü**

Mevsimsellikten bağımsız olarak veriler, bir yıldan uzun süren ekonomik durgunluk gibi uzun dönemli bir döngü gösterebilir.

🎓 **Sabit varyans**

Bazı veriler zaman içinde sabit dalgalanmalar gösterir; örneğin gündüz ve gece enerji tüketimi.

🎓 **Ani değişimler**

Veriler, daha fazla analiz gerektirebilecek ani değişimler gösterebilir. Örneğin COVID nedeniyle işletmelerin aniden kapanması, verilerde değişikliklere yol açtı.

✅ İşte bir [örnek zaman serisi grafiği](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) birkaç yıl boyunca günlük olarak harcanan oyun içi para birimini gösteriyor. Bu verilerde yukarıda listelenen özelliklerden herhangi birini belirleyebilir misiniz?

![Oyun içi para birimi harcaması](../../../../translated_images/tr/currency.e7429812bfc8c608.webp)

## Alıştırma - enerji kullanım verileriyle başlangıç

Gelecekteki kullanımı tahmin etmemize yardımcı olabilecek örüntüler bulmak için geçmiş enerji kullanımına bakalım.

> Bu örnekteki veriler, GEFCom2014 tahmin yarışmasından alınmıştır. 2012 ile 2014 arasındaki 3 yıla ait saatlik elektrik yükü ve sıcaklık değerlerinden oluşur.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli ve Rob J. Hyndman, “Olasılıksal enerji tahmini: Global Energy Forecasting Competition 2014 ve sonrası”, International Journal of Forecasting, cilt 32, sayı 3, s. 896-913, Temmuz-Eylül 2016.

1. Bu dersin `working` klasöründe _notebook.ipynb_ dosyasını açın. Verileri yüklemenize ve görselleştirmenize yardımcı olacak kitaplıkları ekleyerek başlayın

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Not: Ortamınızı kuran ve verilerin indirilmesini sağlayan, dahil edilen `common` klasördeki dosyaları kullanıyorsunuz.

2. Ardından, `load_data()` çağrısını kullanarak verileri bir dataframe olarak inceleyin ve `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Tarih ve yük değerlerini gösteren iki sütun olduğunu görebilirsiniz:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Şimdi, `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![enerji grafiğini](../../../../translated_images/tr/energy-plot.5fdac3f397a910bc.webp)

4. çizin. Temmuz 2014'ün ilk haftasının grafiğini çizmek için bu aralığı `energy` içinde `[from date]: [to date]` örüntüsüne göre girdi olarak sağlayın:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![temmuz](../../../../translated_images/tr/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

Bir sonraki derste tahminler oluşturmak için bir ARIMA modeli oluşturacaksınız.

---

## 🚀 Meydan okuma

Zaman serisi tahmininden yararlanabilecek, aklınıza gelen tüm sektörlerin ve araştırma alanlarının bir listesini yapın. Bu tekniklerin sanat alanında bir uygulamasını düşünebilir misiniz? Ekonometride? Ekolojide? Perakendecilikte? Sanayide? Finansta? Başka nerede?

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Tekrar ve bireysel çalışma

Burada ele almayacak olsak da sinir ağları bazen klasik zaman serisi tahmin yöntemlerini geliştirmek için kullanılır. Bunlar hakkında daha fazla bilgiyi [bu makalede](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Ödev

[Birkaç zaman serisi grafiği daha görselleştirin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->