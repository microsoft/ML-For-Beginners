# Destek Vektör Regresörü ile Zaman Serisi Tahmini

Önceki derste zaman serisi tahminleri yapmak için ARIMA modelini nasıl kullanacağınızı öğrendiniz. Şimdi sürekli verileri tahmin etmek için kullanılan bir regresör modeli olan Destek Vektör Regresörü modelini inceleyeceksiniz.

## [Ders öncesi kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Giriş

Bu derste, modeller oluşturmanın belirli bir yolunu keşfedeceksiniz: [**SVM**: **D**estek **V**ektör **M**akinesi](https://en.wikipedia.org/wiki/Support-vector_machine) regresyon için veya **SVR: Destek Vektör Regresörü**. 

### Zaman serileri bağlamında SVR [^1]

SVR'nin zaman serisi tahminindeki önemini anlamadan önce bilmeniz gereken bazı önemli kavramlar şunlardır:

- **Regresyon:** Verilen bir girdi kümesinden sürekli değerleri tahmin etmeye yönelik denetimli öğrenme tekniği. Amaç, özellik uzayında en fazla sayıda veri noktası içeren bir eğri (veya doğru) oluşturmaktır. [Daha fazla bilgi için tıklayın](https://en.wikipedia.org/wiki/Regression_analysis) .
- **Destek Vektör Makinesi (SVM):** Sınıflandırma, regresyon ve aykırı değer tespiti için kullanılan bir denetimli makine öğrenmesi modeli türü. Model, özellik uzayında bir hiper düzlemdir; sınıflandırmada sınır, regresyonda ise en iyi uyum çizgisi olarak işlev görür. SVM'de, veri kümesini daha yüksek boyut sayısına sahip bir uzaya dönüştürmek için genellikle bir çekirdek işlevi kullanılır; böylece veriler kolayca ayrılabilir. [Daha fazla bilgi için tıklayın](https://en.wikipedia.org/wiki/Support-vector_machine) SVM'ler hakkında daha fazla bilgi için.
- **Destek Vektör Regresörü (SVR):** En iyi uyum çizgisini bulmaya yarayan bir SVM türü (SVM'de bu çizgi bir hiper düzlemdir) ve en fazla sayıda veri noktasını içerir.

### Neden SVR? [^1]

Son derste, zaman serisi verilerini tahmin etmek için oldukça başarılı bir istatistiksel doğrusal yöntem olan ARIMA'yı öğrendiniz. Ancak birçok durumda zaman serisi verilerinde *doğrusal olmayanlık*, bulunur ve doğrusal modeller bu yapıyı eşleyemez. Bu gibi durumlarda, SVM'nin regresyon görevlerinde verilerdeki doğrusal olmayan yapıyı dikkate alabilmesi, SVR'yi zaman serisi tahmininde başarılı kılar.

## Alıştırma - bir SVR modeli oluşturun

Veri hazırlama sürecinin ilk birkaç adımı, önceki derste ele alınan [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Bu dersteki [_/çalışma_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) klasörünü açın ve [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) dosyasını bulun.[^2]

1. Not defterini çalıştırın ve gerekli kitaplıkları içe aktarın:  [^2]

   ```python
   import sys
   sys.path.append('../../')
   ```

   ```python
   import os
   import warnings
   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd
   import datetime as dt
   import math
   
   from sklearn.svm import SVR
   from sklearn.preprocessing import MinMaxScaler
   from common.utils import load_data, mape
   ```

2. Verileri `/data/energy.csv` dosyasından yükleyip bir Pandas veri çerçevesine aktarın ve inceleyin:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Ocak 2012'den Aralık 2014'e kadar mevcut tüm enerji verilerini grafiğe dökün: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![tam veri](../../../../translated_images/tr/full-data.a82ec9957e580e97.webp)

   Şimdi SVR modelimizi oluşturalım.

### Eğitim ve test veri kümelerini oluşturun

Verileriniz yüklendi; şimdi onları eğitim ve test kümelerine ayırabilirsiniz. Ardından, SVR için gerekli olan zaman adımı tabanlı bir veri kümesi oluşturmak üzere verileri yeniden şekillendireceksiniz. Modelinizi eğitim kümesiyle eğiteceksiniz. Model eğitildikten sonra genel performansı görmek için doğruluğunu eğitim kümesinde, test kümesinde ve tüm veri kümesinde değerlendireceksiniz. Modelin gelecekteki dönemlerden bilgi edinmediğinden emin olmak için test kümesinin, eğitim kümesinden daha sonraki bir zaman aralığını kapsaması gerekir [^2] (bu durum *Aşırı öğrenme*).

1. 1 Eylül ile 31 Ekim 2014 arasındaki iki aylık dönemi eğitim kümesine ayırın. Test kümesi, 1 Kasım ile 31 Aralık 2014 arasındaki iki aylık dönemi kapsayacaktır: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Farkları görselleştirin: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![eğitim ve test verileri](../../../../translated_images/tr/train-test.ead0cecbfc341921.webp)



### Verileri eğitim için hazırlayın

Şimdi filtreleme ve ölçeklendirme işlemlerini uygulayarak verileri eğitime hazırlamanız gerekiyor. Veri kümenizi yalnızca ihtiyacınız olan zaman aralıklarını ve sütunları içerecek şekilde filtreleyin; ardından verilerin 0 ile 1 aralığına yansıtılmasını sağlamak için ölçeklendirin.

1. Orijinal veri kümesini, her küme için yalnızca yukarıda belirtilen zaman aralıklarını ve gerekli 'load' sütununu ve tarihi içerecek şekilde filtreleyin: [^2]

   ```python
   train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
   test = energy.copy()[energy.index >= test_start_dt][['load']]
   
   print('Training data shape: ', train.shape)
   print('Test data shape: ', test.shape)
   ```

   ```output
   Training data shape:  (1416, 1)
   Test data shape:  (48, 1)
   ```
   
2. Eğitim verilerini 0 ile 1 aralığına ölçeklendirin (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Şimdi test verilerini ölçeklendirin: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Zaman adımlarıyla veri oluşturun [^1]

SVR için girdi verilerini şu biçime dönüştürürsünüz: `[batch, timesteps]`. Bu nedenle mevcut `train_data` ve `test_data` verileri, zaman adımlarını belirten yeni bir boyut olacak şekilde yeniden şekillendirirsiniz. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Bu örnekte `timesteps = 5`kullanıyoruz. Böylece modele girdi olarak ilk 4 zaman adımının verileri verilir ve çıktı 5. zaman adımının verisi olur.

```python
timesteps=5
```

İç içe liste kavrama kullanarak eğitim verilerini 2B tensöre dönüştürme:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Test verilerini 2B tensöre dönüştürme:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Eğitim ve test verilerinden girdileri ve çıktıları seçme:

```python
x_train, y_train = train_data_timesteps[:,:timesteps-1],train_data_timesteps[:,[timesteps-1]]
x_test, y_test = test_data_timesteps[:,:timesteps-1],test_data_timesteps[:,[timesteps-1]]

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)
```

```output
(1412, 4) (1412, 1)
(44, 4) (44, 1)
```

### SVR'yi uygulayın [^1]

Şimdi SVR'yi uygulama zamanı. Bu uygulama hakkında daha fazla bilgi için [bu belgelere](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)başvurabilirsiniz. Uygulamamızda şu adımları izliyoruz:

  1. çağrısıyla modeli tanımlayın `SVR()` ve model hiperparametrelerini (kernel, gamma, c ve epsilon) iletin
  2. çağrısıyla modeli eğitim verileri için hazırlayın `fit()` işlevini
  3. çağrısıyla tahminler yapın `predict()` işlevini

Şimdi bir SVR modeli oluşturuyoruz. Burada [RBF çekirdeğini](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)kullanıyor ve gamma, C ve epsilon hiperparametrelerini sırasıyla 0.5, 10 ve 0.05 olarak ayarlıyoruz.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Modeli eğitim verileriyle eğitin [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Model tahminleri yapın [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

SVR modelinizi oluşturdunuz! Şimdi onu değerlendirmemiz gerekiyor.

### Modelinizi değerlendirin [^1]

Değerlendirme için önce verileri özgün ölçeklerine geri dönüştüreceğiz. Ardından performansı kontrol etmek için gerçek ve tahmin edilen zaman serilerini grafiğe dökecek ve MAPE sonucunu yazdıracağız.

Tahmin edilen ve gerçek çıktıları ölçeklerine geri dönüştürün:

```python
# Scaling the predictions
y_train_pred = scaler.inverse_transform(y_train_pred)
y_test_pred = scaler.inverse_transform(y_test_pred)

print(len(y_train_pred), len(y_test_pred))
```

```python
# Scaling the original values
y_train = scaler.inverse_transform(y_train)
y_test = scaler.inverse_transform(y_test)

print(len(y_train), len(y_test))
```

#### Model performansını eğitim ve test verilerinde kontrol edin [^1]

Grafiğin x ekseninde göstermek için veri kümesinden zaman damgalarını çıkarıyoruz. İlk çıktı için girdi olarak ilk ```timesteps-1``` değeri kullandığımızı, dolayısıyla çıktı zaman damgalarının bundan sonra başladığını unutmayın.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Eğitim verileri için tahminleri grafiğe dökün:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![eğitim verisi tahmini](../../../../translated_images/tr/train-data-predict.3c4ef4e78553104f.webp)

Eğitim verileri için MAPE'yi yazdırın

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Test verileri için tahminleri grafiğe dökün

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![test verisi tahmini](../../../../translated_images/tr/test-data-predict.8afc47ee7e52874f.webp)

Test verileri için MAPE'yi yazdırın

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

🏆 Test veri kümesinde çok iyi bir sonuç elde ettiniz!

### Model performansını tüm veri kümesinde kontrol edin [^1]

```python
# Extracting load values as numpy array
data = energy.copy().values

# Scaling
data = scaler.transform(data)

# Transforming to 2D tensor as per model input requirement
data_timesteps=np.array([[j for j in data[i:i+timesteps]] for i in range(0,len(data)-timesteps+1)])[:,:,0]
print("Tensor shape: ", data_timesteps.shape)

# Selecting inputs and outputs from data
X, Y = data_timesteps[:,:timesteps-1],data_timesteps[:,[timesteps-1]]
print("X shape: ", X.shape,"\nY shape: ", Y.shape)
```

```output
Tensor shape:  (26300, 5)
X shape:  (26300, 4) 
Y shape:  (26300, 1)
```

```python
# Make model predictions
Y_pred = model.predict(X).reshape(-1,1)

# Inverse scale and reshape
Y_pred = scaler.inverse_transform(Y_pred)
Y = scaler.inverse_transform(Y)
```

```python
plt.figure(figsize=(30,8))
plt.plot(Y, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(Y_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![tam veri tahmini](../../../../translated_images/tr/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



🏆 Harika grafikler; modelin doğruluğu iyi görünüyor. Tebrikler!

---

## 🚀Meydan Okuma

- Hiperparametreleri değiştirmeyi deneyin (gamma, C, epsilon) modeli oluştururken değerlerini değiştirin ve test verilerinde en iyi sonuçları hangi hiperparametre kümesinin verdiğini görmek için verileri değerlendirin. Bu hiperparametreler hakkında daha fazla bilgi için belgeye başvurabilirsiniz [buradan](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel). 
- Model için farklı çekirdek işlevleri kullanmayı ve veri kümesindeki performanslarını incelemeyi deneyin. Yardımcı bir belgeyi [burada](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Modelin tahmin yapmak için geriye dönük inceleyeceği `timesteps` farklı değerleri kullanmayı deneyin.

## [Ders sonrası kısa sınav](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Gözden Geçirme ve Bireysel Çalışma

Bu ders, zaman serisi tahmininde SVR uygulamasını tanıtmayı amaçlıyordu. SVR hakkında daha fazla bilgi için [bu blog yazısına](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)başvurabilirsiniz. Bu [scikit-learn belgeleri](https://scikit-learn.org/stable/modules/svm.html) genel olarak SVM'ler hakkında daha kapsamlı bir açıklama sunar; ayrıca [SVR'leri](https://scikit-learn.org/stable/modules/svm.html#regression) ve farklı [çekirdek işlevleri](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) ve bunların parametreleri gibi diğer uygulama ayrıntılarını da ele alır.

## Ödev

[Yeni bir SVR modeli](assignment.md)



## Katkıda Bulunanlar


[^1]: Bu bölümdeki metin, kod ve çıktıya katkıda bulunan: [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Bu bölümdeki metin, kod ve çıktı şu kaynaktan alınmıştır: [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->