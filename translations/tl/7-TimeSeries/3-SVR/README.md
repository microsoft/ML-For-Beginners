# Pagtataya ng Serye ng Oras gamit ang Support Vector Regressor

Sa nakaraang aralin, natutuhan mo kung paano gamitin ang modelong ARIMA para gumawa ng mga prediksyon sa serye ng oras. Ngayon, titingnan mo naman ang modelong Support Vector Regressor, isang modelong pang-regresyon na ginagamit upang magpredik ng tuloy-tuloy na datos.

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Panimula

Sa araling ito, matutuklasan mo ang isang partikular na paraan ng pagbuo ng mga modelo gamit ang [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) para sa regresyon, o **SVR: Support Vector Regressor**. 

### SVR sa konteksto ng serye ng oras [^1]

Bago maunawaan ang kahalagahan ng SVR sa paghula ng serye ng oras, narito ang ilan sa mahahalagang konseptong kailangan mong malaman:

- **Regresyon:** Isang teknik ng supervised learning para magpredik ng mga tuloy-tuloy na value mula sa ibinigay na hanay ng mga input. Layunin nitong iangkop ang isang kurba (o linya) sa espasyo ng mga feature na naglalaman ng pinakamaraming data point. [Mag-click dito](https://en.wikipedia.org/wiki/Regression_analysis) para sa higit pang impormasyon.
- **Support Vector Machine (SVM):** Isang uri ng modelo ng supervised machine learning na ginagamit para sa klasipikasyon, regresyon, at pagtukoy ng mga outlier. Isang hyperplane sa espasyo ng mga feature ang modelo; sa klasipikasyon, nagsisilbi itong hangganan, at sa regresyon, nagsisilbi itong linyang pinakamainam ang pagkakaangkop. Sa SVM, karaniwang ginagamit ang isang Kernel function upang ilipat ang dataset sa espasyong may mas maraming dimensyon, para madali itong mapaghiwa-hiwalay. [Mag-click dito](https://en.wikipedia.org/wiki/Support-vector_machine) para sa higit pang impormasyon tungkol sa mga SVM.
- **Support Vector Regressor (SVR):** Isang uri ng SVM na ginagamit upang hanapin ang linyang may pinakamainam na pagkakaangkop (na sa SVM ay isang hyperplane) na naglalaman ng pinakamaraming data point.

### Bakit SVR? [^1]

Sa nakaraang aralin, natutuhan mo ang tungkol sa ARIMA, isang napakabisang linear na pamamaraang pang-estadistika para magtaya ng datos ng serye ng oras. Gayunman, sa maraming pagkakataon, ang datos ng serye ng oras ay may *di-linearity*, na hindi maimomodelo ng mga linear na modelo. Sa ganitong mga sitwasyon, nagiging mabisa ang SVR sa pagtataya ng serye ng oras dahil kayang isaalang-alang ng SVM ang di-linearity ng datos sa mga gawaing regresyon.

## Ehersisyo - bumuo ng modelong SVR

Kapareho ng sa nakaraang aralin tungkol sa [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Buksan ang [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) na folder sa araling ito at hanapin ang [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) na file.[^2]

1. Patakbuhin ang notebook at i-import ang mga kinakailangang library:  [^2]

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

2. I-load ang datos mula sa `/data/energy.csv` file papunta sa isang Pandas dataframe at tingnan ito:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. I-plot ang lahat ng makukuhang datos tungkol sa enerhiya mula Enero 2012 hanggang Disyembre 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![buong datos](../../../../translated_images/tl/full-data.a82ec9957e580e97.webp)

   Ngayon, buuin natin ang ating modelong SVR.

### Gumawa ng mga dataset para sa training at testing

Hatiin ang mga oras-oras na reading ayon sa oras bago gumawa ng mga input window. Gamitin ang mas naunang mga reading para sa training at ang mas huling mga reading para sa testing. Kung isa-shuffle ang mga reading bago hatiin, maaaring matuto ang modelo mula sa mga petsang nasa hinaharap pa sana noong gagawin ang prediksyon. [^2]

1. Gamitin ang Nobyembre 1 hanggang Disyembre 29, 2014 para sa training. Ilaan ang huling 48 oras—Disyembre 30 at 31—para sa testing: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Ilarawan sa biswal ang mga pagkakaiba: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![datos para sa training at testing](../../../../translated_images/tl/train-test.ead0cecbfc341921.webp)



### Ihanda ang datos para sa training

Ngayon, ihanda ang datos para sa training sa pamamagitan ng pagsasala at pag-scale nito. Salain ang dataset upang isama lamang ang mga panahong at column na kailangan mo, at i-scale ito upang matiyak na mailalagay ang datos sa pagitan ng 0 at 1.

1. Salain ang orihinal na dataset upang isama lamang ang mga nabanggit na panahon para sa bawat set at ang kinakailangang column na 'load' kasama ang petsa: [^2]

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
   
2. I-scale ang datos para sa training upang mapabilang ito sa saklaw na (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Ngayon, i-scale ang datos para sa testing: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Gumawa ng datos na may mga time-step [^1]

Para sa SVR, babaguhin mo ang anyo ng input data upang maging `[batch, timesteps]`. Kaya, babaguhin mo ang hugis ng kasalukuyang `train_data` at `test_data` nang sa gayon ay magkaroon ng bagong dimensyon na tumutukoy sa mga time-step. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Para sa halimbawang ito, gagamitin natin ang `timesteps = 5`. Kaya, ang mga input sa modelo ay ang datos para sa unang 4 na time-step, at ang output naman ay ang datos para sa ika-5 time-step.

```python
timesteps=5
```

I-convert ang datos para sa training bilang 2D tensor gamit ang nested list comprehension:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

I-convert ang datos para sa testing bilang 2D tensor:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Piliin ang mga input at output mula sa datos para sa training at testing:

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

### Ipatupad ang SVR [^1]

Ngayon, oras na para ipatupad ang SVR. Para magbasa pa tungkol sa implementasyong ito, sumangguni sa [dokumentasyong ito](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Para sa implementasyon natin, susundin natin ang mga hakbang na ito:

  1. Tukuyin ang modelo sa pamamagitan ng pagtawag sa `SVR()` at pagpasa rito ng mga hyperparameter ng modelo: kernel, gamma, c at epsilon
  2. Ihanda ang modelo para sa datos ng training sa pamamagitan ng pagtawag sa `fit()` function
  3. Gumawa ng mga prediksyon sa pamamagitan ng pagtawag sa `predict()` function

Ngayon, gagawa tayo ng modelong SVR. Dito, gagamitin natin ang [RBF kernel](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), at itatakda ang mga hyperparameter na gamma, C at epsilon sa 0.5, 10 at 0.05, ayon sa pagkakasunod-sunod.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### I-fit ang modelo sa datos para sa training [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Gumawa ng mga prediksyon gamit ang modelo [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` ay naglalaman ng mga value na na-fit: mga prediksyon para sa mismong mga window na pinagkunan ng pagkatuto ng modelo. `y_test_pred` ay naglalaman ng 44 magkakahiwalay na isang-oras-maagang prediksyon. Ginagamit ng bawat isa ang apat na naunang **naobserbahang** load, kaya hindi ito iisang prediksyon para sa 44 na oras.

### Suriin ang iyong modelo [^1]

Para sa pagsusuri, ibabalik muna natin ang datos sa orihinal nitong scale. Pagkatapos, upang tingnan ang performance, i-plot natin ang orihinal at hinulaang serye ng oras, at ipi-print din natin ang resulta ng MAPE.

Ibalik sa orihinal na scale ang hinulaang output at ang orihinal na output:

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

#### Suriin ang performance ng modelo sa datos para sa training at testing [^1]

Kinukuha natin ang mga timestamp mula sa dataset upang ipakita ang mga ito sa x-axis ng ating plot. Tandaan na ginagamit natin ang unang ```timesteps-1``` mga value bilang input para sa unang output, kaya magsisimula ang mga timestamp para sa output pagkatapos ng mga iyon.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

I-plot ang mga prediksyon para sa datos ng training:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![prediksyon para sa datos ng training](../../../../translated_images/tl/train-data-predict.3c4ef4e78553104f.webp)

I-print ang MAPE para sa datos ng training

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

I-plot ang mga prediksyon para sa datos ng testing

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![prediksyon para sa datos ng testing](../../../../translated_images/tl/test-data-predict.8afc47ee7e52874f.webp)

I-print ang MAPE para sa datos ng testing

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Maganda rin kaya ang resulta kung ang pinakahuling load lang ang gagamitin sa prediksyon? Para sa bawat test window, gamitin ang ikaapat nitong load upang predikahin ang ikalima. Ihambing ang MAPE ng baseline na ito sa MAPE ng SVR sa parehong 44 na oras ng testing, gamit ang orihinal na unit ng load.

### Suriin ang performance ng modelo sa buong dataset [^1]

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

![prediksyon para sa buong datos](../../../../translated_images/tl/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Makakatulong ang plot ng buong serye upang matukoy ang mga panahong hindi nasusundan ng modelo ang mga pagbabago sa load. Kasama sa MAPE nito ang datos ng training, kaya gamitin ang hiwalay na score ng testing upang malaman kung gaano kahusay na nahulaan ng modelo ang mga susunod na oras.

---

## 🚀Hamon

- Para subukan ang iba't ibang setting, ilaan ang huling bahagi ng panahon ng training para sa validation. I-fit ang modelo sa mas naunang bahagi at gamitin ang mga oras ng validation upang piliin ang gamma, C at epsilon. Itabi ang panahon ng testing para sa huling pagsusuri pagkatapos piliin ang mga setting. [Matuto pa tungkol sa mga hyperparameter na ito](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Subukang gumamit ng iba't ibang kernel function para sa modelo at suriin ang performance ng mga ito sa dataset. May makakatulong na dokumento [dito](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Subukang gumamit ng iba't ibang value para sa `timesteps` upang magamit ng modelo ang iba't ibang haba ng nakaraang datos sa paggawa ng prediksyon.

## [Pagsusulit pagkatapos ng aralin](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Pagbabalik-aral at Sariling Pag-aaral

Ipinakilala sa araling ito ang paggamit ng SVR para sa pagtataya ng serye ng oras. Para magbasa pa tungkol sa SVR, sumangguni sa [blog na ito](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Nagbibigay ang [dokumentasyong ito tungkol sa scikit-learn](https://scikit-learn.org/stable/modules/svm.html) ng mas komprehensibong paliwanag tungkol sa mga SVM sa pangkalahatan, [mga SVR](https://scikit-learn.org/stable/modules/svm.html#regression) at iba pang detalye sa implementasyon, gaya ng iba't ibang [kernel function](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) na maaaring gamitin, pati na ang mga parameter ng mga ito.

## Takdang-aralin

[Isang bagong modelong SVR](assignment.md)



## Mga Kredito


[^1]: Ang teksto, code at output sa seksiyong ito ay iniambag ni [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Ang teksto, code at output sa seksiyong ito ay kinuha mula sa [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->