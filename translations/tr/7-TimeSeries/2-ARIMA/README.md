# ARIMA ile zaman serisi tahmini

Önceki derste zaman serisi tahmini hakkında biraz bilgi edindiniz ve belirli bir zaman aralığındaki elektrik yükü dalgalanmalarını gösteren bir veri kümesi yüklediniz.

[![ARIMA'ya Giriş](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Video için yukarıdaki görsele tıklayın: ARIMA modellerine kısa bir giriş. Örnek R dilinde hazırlanmıştır, ancak kavramlar evrenseldir.

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Giriş

Bu derste, modeller oluşturmanın belirli bir yolunu keşfedeceksiniz: [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA modelleri özellikle durağan olmayanlık gösteren verilere uydurmak için uygundur [durağan olmama](https://wikipedia.org/wiki/Stationary_process).

## Genel kavramlar

ARIMA ile çalışabilmek için bilmeniz gereken bazı kavramlar vardır:

- 🎓 **Durağanlık**. İstatistik bağlamında durağanlık, zaman içinde kaydırıldığında dağılımı değişmeyen verileri ifade eder. Durağan olmayan veriler, analiz edilebilmeleri için dönüştürülmesi gereken eğilimlerden kaynaklanan dalgalanmalar gösterir. Örneğin mevsimsellik, verilerde dalgalanmalara yol açabilir ve 'mevsimsel fark alma' işlemiyle giderilebilir.

- 🎓 **[Fark alma](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Yine istatistik bağlamında veri farkı alma, durağan olmayan verileri sabit olmayan eğilimlerini kaldırarak durağan hâle getirme işlemidir. "Fark alma, bir zaman serisinin düzeyindeki değişiklikleri gidererek eğilimi ve mevsimselliği ortadan kaldırır ve bunun sonucunda zaman serisinin ortalamasını kararlı hâle getirir." [Shixiong ve diğerlerinin makalesi](https://arxiv.org/abs/1904.07632)

## Zaman serileri bağlamında ARIMA

Zaman serilerini modellememize ve bunlara ilişkin tahminler yapmamıza nasıl yardımcı olduğunu daha iyi anlamak için ARIMA'nın bileşenlerini inceleyelim.

- **AR — Otoregresif**. Adından da anlaşılacağı gibi otoregresif modeller, verilerinizdeki önceki değerleri incelemek ve bunlar hakkında varsayımlarda bulunmak için zamanda 'geriye' bakar. Bu önceki değerlere 'gecikmeler' denir. Buna örnek olarak aylık kalem satışlarını gösteren veriler verilebilir. Her ayın toplam satışları, veri kümesinde 'değişen bir değişken' olarak kabul edilir. Bu model, "ilgilenilen değişen değişkenin, kendi gecikmeli (yani önceki) değerleri üzerine regresyonunun alınmasıyla" oluşturulur. [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — Bütünleşik**. Benzer 'ARMA' modellerinin aksine ARIMA'daki 'I', modelin *[bütünleşik](https://wikipedia.org/wiki/Order_of_integration)* özelliğini ifade eder. Durağan olmama durumunu ortadan kaldırmak için fark alma adımları uygulandığında veri 'bütünleşik' hâle gelir.

- **MA — Hareketli Ortalama**. Bu modelin [hareketli ortalama](https://wikipedia.org/wiki/Moving-average_model) özelliği, mevcut ve geçmiş gecikme değerlerini gözlemleyerek belirlenen çıktı değişkenini ifade eder.

Özetle: ARIMA, bir modeli zaman serisi verilerinin özel biçimine mümkün olduğunca iyi uydurmak için kullanılır.

## Alıştırma — ARIMA modeli oluşturma

Bu dersteki [_/çalışma_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) klasörünü açın ve [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) dosyasını bulun.

1. Not defterini çalıştırarak `statsmodels` Python kitaplığını yükleyin; ARIMA modelleri için buna ihtiyacınız olacak.

1. Gerekli kitaplıkları yükleyin

1. Şimdi, verileri çizmek için yararlı birkaç kitaplık daha yükleyin:

    ```python
    import os
    import warnings
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import datetime as dt
    import math

    from pandas.plotting import autocorrelation_plot
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.preprocessing import MinMaxScaler
    from common.utils import load_data, mape
    from IPython.display import Image

    %matplotlib inline
    pd.options.display.float_format = '{:,.2f}'.format
    np.set_printoptions(precision=2)
    warnings.filterwarnings("ignore") # specify to ignore warning messages
    ```

1. Verileri `/data/energy.csv` dosyasından yükleyerek bir Pandas dataframe'ine aktarın ve inceleyin:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Ocak 2012'den Aralık 2014'e kadar mevcut tüm enerji verilerini çizin. Sürpriz olmamalı; bu verileri önceki derste görmüştük:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Şimdi bir model oluşturalım!

### Eğitim ve test veri kümelerini oluşturun

Saatlik okumaları karıştırmadan zamana göre ayırın. Eğitim için önceki okumalarla başlayın, ardından her tahmin yapılırken henüz mevcut olmayan sonraki verilerle tahminleri karşılaştırın.

1. 1 Kasım ile 29 Aralık 2014 arasını eğitim için kullanın. Son 48 saati, yani 30 ve 31 Aralık'ı test için ayırın:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Farkları görselleştirin:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![eğitim ve test verileri](../../../../translated_images/tr/train-test.8928d14e5b91fc94.webp)

### Verileri eğitim için hazırlayın

Şimdi verileri filtreleyip ölçeklendirerek eğitim için hazırlamanız gerekiyor. Veri kümenizi yalnızca ihtiyacınız olan zaman aralıklarını ve sütunları içerecek şekilde filtreleyin; verilerin 0 ile 1 aralığına yansıtılmasını sağlamak için ölçeklendirin.

1. Özgün veri kümesini filtreleyerek her küme için yalnızca yukarıda belirtilen zaman aralıklarını ve gereken 'load' sütunuyla tarihi içerecek hâle getirin:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Verilerin boyutunu görebilirsiniz:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Verileri şu aralıkta olacak şekilde ölçeklendirin: (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Özgün ve ölçeklendirilmiş verileri görselleştirin:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![özgün](../../../../translated_images/tr/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/tr/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Ölçeklendirilmiş verileri kalibre ettiğinize göre artık test verilerini de ölçeklendirebilirsiniz:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA'yı uygulayın

ARIMA'yı uygulama zamanı! Şimdi daha önce yüklediğiniz `statsmodels` kitaplığını kullanacaksınız.

Şimdi birkaç adımı izlemeniz gerekiyor

   1. Modeli çağırarak tanımlayın: `SARIMAX()` ve model parametrelerini aktarın: p, d ve q parametreleri ile P, D ve Q parametreleri.
   2. fit yöntemini çağırarak modeli eğitim verileri için hazırlayın() işlevi.
   3. Şu işlevi çağırıp adım sayısını belirterek tahminlerde bulunun: `forecast()` işlevini çağırıp adım sayısını belirterek tahminlerde bulunun: (tahmin edilecek `horizon`) adım sayısı.

> 🎓 Tüm bu parametreler ne işe yarıyor? ARIMA modelinde, zaman serisinin temel özelliklerini (mevsimsellik, eğilim ve gürültü) modellemeye yardımcı olan 3 parametre kullanılır. Bu parametreler şunlardır:

`p`: modelin otoregresif yönüyle ilişkili parametre; bu parametre *geçmiş* değerleri içerir.
`d`: modelin bütünleşik kısmıyla ilişkili parametre; bu parametre uygulanacak *fark alma* (🎓 Fark almayı hatırlıyor musunuz 👆?) miktarını etkiler.
`q`: modelin hareketli ortalama kısmıyla ilişkili parametre.

> Not: Verilerinizde mevsimsel bir özellik varsa (bu örnekte olduğu gibi) mevsimsel ARIMA modeli kullanırız: (SARIMA). Bu durumda başka bir parametre kümesi kullanmanız gerekir: `P`, `D`, ve `Q` ile aynı ilişkileri açıklayan `p`, `d`, ve `q`, ancak bunlar modelin mevsimsel bileşenlerine karşılık gelir.

1. Önce tercih ettiğiniz ufuk değerini belirleyin. 3 saat deneyelim:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Bir ARIMA modelinin parametreleri için en iyi değerleri seçmek zor olabilir; bu süreç bir ölçüde öznel ve zaman alıcıdır. Bir `auto_arima()` işlevini [`pyramid` kitaplığından](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Şimdilik iyi bir model bulmak için elle birkaç değer seçmeyi deneyin.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Sonuçlar tablosu yazdırılır.

İlk modelinizi oluşturdunuz! Şimdi modeli değerlendirmenin bir yolunu bulmamız gerekiyor.

### Modelinizi değerlendirin

Yukarıdaki özet, eğitim verilerine uydurulan modeli açıklar. Modelin sonraki saatleri ne kadar iyi tahmin ettiğini görmek için **ileriye doğru kayan değerlendirme**. Aşağıdaki döngü, en yakın 720 saatlik okumaya model uydurur ve bu saatlere ait yük değerlerini görmeden önce sonraki üç saati tahmin eder.

Her tahminden sonra yalnızca yeni gözlemlenen ilk yükü ekleyin ve en eski okumayı çıkarın. Sonraki tahmin üç saat sonra değil, bir saat sonra başlar. Bu, eğitim penceresinin boyutunu sabit tutar; ancak her adımda modeli yeniden uydurmak zaman alır.

1. Önce her HORIZON adımı için bir test veri noktası oluşturun.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | yük | yük+1 | yük+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Test verileriniz üzerinde, test verilerinin uzunluğu kadar döngü içinde bu kayan pencere yaklaşımını kullanarak tahminlerde bulunun:

    ```python
    %%time
    training_window = 720 # dedicate 30 days (720 hours) for training

    train_ts = train['load']
    test_ts = test_shifted

    history = [x for x in train_ts]
    history = history[(-training_window):]

    predictions = list()

    order = (2, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    for t in range(test_ts.shape[0]):
        model = SARIMAX(endog=history, order=order, seasonal_order=seasonal_order)
        model_fit = model.fit()
        yhat = model_fit.forecast(steps = HORIZON)
        predictions.append(yhat)
        obs = list(test_ts.iloc[t])
        # move the training window
        history.append(obs[0])
        history.pop(0)
        print(test_ts.index[t])
        print(t+1, ': predicted =', yhat, 'expected =', obs)
    ```

    Eğitimin nasıl gerçekleştiğini izleyebilirsiniz:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Tahminleri gerçek yükle karşılaştırın:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Çıktı
    |     |            | zaman damgası | saat   | tahmin | gerçek   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Model doğruluğunu kontrol edin

Ortalama mutlak yüzde hatasını test ederek modelinizin doğruluğunu kontrol edin (MAPE) tüm tahminler üzerinden.

> **🧮 Matematiği göster**
>
> ![MAPE](../../../../translated_images/tr/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) yukarıdaki formülle tanımlanan oran olarak tahmin doğruluğunu göstermek için kullanılır. Gerçek değer<sub>t</sub> ile tahmin edilen değer<sub>t</sub> arasındaki fark, gerçek değere<sub>t</sub>bölünür. "Bu hesaplamadaki mutlak değer, tahmin edilen her zaman noktası için toplanır ve uyum sağlanan nokta sayısına (n) bölünür." [wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Denklemi kod olarak ifade edin:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Tek bir adımın MAPE değerini hesaplayın:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    Tek adımlı tahmin MAPE değeri:  0.5570581332313952 %

1. Çok adımlı tahminin MAPE değerini yazdırın:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE değerinin düşük olması daha iyidir. Başlangıç ölçütü olarak, her tahminde üç saatin tamamı için son gözlemlenen yükü tahmin etmeyi deneyin. Hata değerini, aynı test saatleri için modelin hatasıyla tahmin ufkuna göre karşılaştırın.

1. Ancak her zamanki gibi, bu tür bir doğruluk ölçümünü görselleştirmek daha kolaydır; öyleyse grafiğini çizelim:

    ```python
    if(HORIZON == 1):
        ## Plotting single step forecast
        eval_df.plot(x='timestamp', y=['actual', 'prediction'], style=['r', 'b'], figsize=(15, 8))

    else:
        ## Plotting multi step forecast
        plot_df = eval_df[(eval_df.h=='t+1')][['timestamp', 'actual']]
        for t in range(1, HORIZON+1):
            plot_df['t+'+str(t)] = eval_df[(eval_df.h=='t+'+str(t))]['prediction'].values

        fig = plt.figure(figsize=(15, 8))
        ax = fig.add_subplot(111)
        ax.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![bir zaman serisi modeli](../../../../translated_images/tr/accuracy.2c47fe1bf15f44b3.webp)

Tahmin hangi noktalarda yükü yakından takip ediyor, hangi noktalarda bir tepeyi kaçırıyor?

---

## 🚀 Meydan okuma

Bir zaman serisi modelinin doğruluğunu sınama yöntemlerini araştırın. Bu derste MAPE'ye değiniyoruz; peki kullanabileceğiniz başka yöntemler var mı? Bunları araştırıp açıklama notları ekleyin. Yararlı bir belgeye [buradan](https://otexts.com/fpp2/accuracy.html)

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Gözden Geçirme ve Bireysel Çalışma

Bu ders, ARIMA ile Zaman Serisi Tahmini'nin yalnızca temel noktalarına değiniyor. Bilginizi derinleştirmek için [bu depoyu](https://microsoft.github.io/forecasting/) ve çeşitli model türlerini inceleyerek Zaman Serisi modelleri oluşturmanın başka yollarını öğrenin.

## Ödev

[Yeni bir ARIMA modeli](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->