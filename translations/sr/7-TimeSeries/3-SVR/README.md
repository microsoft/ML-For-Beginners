# Предвиђање временских серија помоћу регресора са потпорним векторима

У претходној лекцији научили сте како да користите ARIMA модел за предвиђање временских серија. Сада ћете се упознати са моделом регресора са потпорним векторима, који се користи за предвиђање непрекидних података.

## [Квиз пре предавања](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Увод

У овој лекцији открићете специфичан начин изградње модела помоћу [**SVM**: **С**упорт **В**ектор **М**ашине](https://en.wikipedia.org/wiki/Support-vector_machine) за регресију, односно **SVR: регресор са потпорним векторима**. 

### SVR у контексту временских серија [^1]

Пре него што схватимо важност SVR-а у предвиђању временских серија, ево неколико важних појмова које треба да знате:

- **Регресија:** Техника надгледаног учења за предвиђање непрекидних вредности на основу датог скупа улазних података. Идеја је да се уклопи крива (или права) у простору обележја тако да обухвати највећи број тачака података. [Кликните овде](https://en.wikipedia.org/wiki/Regression_analysis) за више информација.
- **Машина са потпорним векторима (SVM):** Врста модела машинског учења са надгледањем која се користи за класификацију, регресију и откривање издвојених вредности. Модел је хиперраван у простору обележја, који у случају класификације служи као граница, а у случају регресије као права најбољег уклапања. У SVM-у се обично користи функција језгра за трансформисање скупа података у простор са већим бројем димензија, како би се подаци лакше раздвојили. [Кликните овде](https://en.wikipedia.org/wiki/Support-vector_machine) за више информација о SVM-овима.
- **Регресор са потпорним векторима (SVR):** Врста SVM-а којом се проналази права најбољег уклапања (која је у случају SVM-а хиперраван) која обухвата највећи број тачака података.

### Зашто SVR? [^1]

У претходној лекцији научили сте нешто о моделу ARIMA, веома успешном линеарном статистичком методу за предвиђање података временских серија. Међутим, у многим случајевима подаци временских серија имају *нелинеарност*, коју линеарни модели не могу да моделују. У таквим случајевима, способност SVM-а да узме у обзир нелинеарност података у задацима регресије чини SVR успешним у предвиђању временских серија.

## Вежба — направите SVR модел

Првих неколико корака припреме података исто је као у претходној лекцији о моделу [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Отворите [_/радну_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) фасциклу у овој лекцији и пронађите датотеку [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Покрените бележницу и увезите потребне библиотеке:  [^2]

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

2. Учитајте податке из `/data/energy.csv` датотеке у Pandas оквир података и погледајте их:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Нацртајте све доступне податке о енергији од јануара 2012. до децембра 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![потпуни подаци](../../../../translated_images/sr/full-data.a82ec9957e580e97.webp)

   Сада направимо наш SVR модел.

### Направите скупове за обучавање и тестирање

Поделите часовна очитавања према времену пре него што направите улазне прозоре. Обучавајте модел на ранијим очитавањима, а тестирајте га на каснијим. Насумично мешање очитавања пре поделе могло би да омогући моделу да учи из датума који су у време предвиђања још увек били у будућности. [^2]

1. За обучавање користите период од 1. новембра до 29. децембра 2014. Последњих 48 сати, 30. и 31. децембар, оставите за тестирање: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Прикажите разлике: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![подаци за обучавање и тестирање](../../../../translated_images/sr/train-test.ead0cecbfc341921.webp)



### Припремите податке за обучавање

Сада треба да припремите податке за обучавање тако што ћете их филтрирати и скалирати. Филтрирајте скуп података тако да обухвата само потребне временске периоде и колоне, а затим скалирајте податке како бисте их довели у интервал од 0 до 1.

1. Филтрирајте изворни скуп података тако да обухвата само горенаведене временске периоде за сваки скуп и само потребну колону 'load' и датум: [^2]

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
   
2. Скалирајте податке за обучавање тако да буду у опсегу (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Сада скалирајте податке за тестирање: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Направите податке са временским корацима [^1]

За SVR трансформишите улазне податке тако да буду у облику `[batch, timesteps]`. Зато преобликујте постојеће `train_data` и `test_data` тако да постоји нова димензија која означава временске кораке. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

У овом примеру узимамо `timesteps = 5`. Дакле, улазни подаци модела су подаци за прва 4 временска корака, а излазни подаци биће подаци за пети временски корак.

```python
timesteps=5
```

Претварање података за обучавање у 2D тензор помоћу угнежђене листовне генерације:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Претварање података за тестирање у 2D тензор:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Избор улаза и излаза из података за обучавање и тестирање:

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

### Примените SVR [^1]

Сада је време да примените SVR. Више о овој имплементацији можете прочитати у [овој документацији](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). У имплементацији пратимо следеће кораке:

  1. Дефинишите модел позивом функције `SVR()` и прослеђивањем хиперпараметара модела: kernel, gamma, c и epsilon
  2. Припремите модел за податке за обучавање позивом `fit()` функције
  3. Направите предвиђања позивом `predict()` функције

Сада правимо SVR модел. Овде користимо [RBF језгро](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), а хиперпараметре gamma, C и epsilon постављамо на 0.5, 10 и 0.05, тим редом.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Уклопите модел на податке за обучавање [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Направите предвиђања помоћу модела [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` садржи уклопљене вредности: предвиђања за исте прозоре из којих је модел учио. `y_test_pred` садржи 44 засебна предвиђања за један сат унапред. Свако користи четири претходна **посматрана** оптерећења, тако да ово није једно предвиђање за 44 сата унапред.

### Процените модел [^1]

За процену ћемо најпре вратити податке на изворну скалу. Затим ћемо, ради провере успешности, нацртати временске серије изворних и предвиђених вредности и исписати резултат MAPE.

Вратите предвиђене и изворне излазне вредности на првобитну скалу:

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

#### Проверите успешност модела на подацима за обучавање и тестирање [^1]

Из скупа података издвајамо временске ознаке које ћемо приказати на x-оси графикона. Имајте на уму да прве ```timesteps-1``` вредности користимо као улаз за прву излазну вредност, па ће временске ознаке за излаз почети после њих.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Нацртајте предвиђања за податке за обучавање:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![предвиђање на основу података за обучавање](../../../../translated_images/sr/train-data-predict.3c4ef4e78553104f.webp)

Испишите MAPE за податке за обучавање

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Нацртајте предвиђања за податке за тестирање

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![предвиђање на основу података за тестирање](../../../../translated_images/sr/test-data-predict.8afc47ee7e52874f.webp)

Испишите MAPE за податке за тестирање

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Да ли би једноставно предвиђање најскоријег оптерећења било једнако добро? За сваки тестни прозор користите његово четврто оптерећење да бисте предвидели пето. Упоредите MAPE ове основне методе са MAPE-ом SVR-а за истих 44 тестна сата, користећи изворне јединице оптерећења.

### Проверите успешност модела на целом скупу података [^1]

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

![предвиђање на основу потпуних података](../../../../translated_images/sr/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Графикон целе временске серије помаже вам да уочите периоде у којима модел не успева да прати промене оптерећења. Његов MAPE обухвата и податке за обучавање, па за процену успешности предвиђања каснијих сати користите засебан резултат тестирања.

---

## 🚀Изазов

- Да бисте испробали различита подешавања, издвојте последњи део периода за обучавање за валидацију. Обучите модел на ранијем делу и користите сате за валидацију да бисте изабрали gamma, C и epsilon. Период за тестирање оставите за коначну проверу након избора подешавања. [Сазнајте више о овим хиперпараметрима](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Испробајте различите функције језгра за модел и анализирајте њихову успешност на скупу података. Корисну документацију можете пронаћи [овде](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Испробајте различите вредности за `timesteps` период из прошлости који модел користи за предвиђање.

## [Квиз после предавања](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Понављање и самостално учење

Циљ ове лекције био је да представи примену SVR-а у предвиђању временских серија. Више о SVR-у можете прочитати у [овом блогу](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Ова [документација за scikit-learn](https://scikit-learn.org/stable/modules/svm.html) пружа свеобухватније објашњење SVM-ова уопште, [SVR-ова](https://scikit-learn.org/stable/modules/svm.html#regression) као и других детаља имплементације, попут различитих [функција језгра](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) које се могу користити и њихових параметара.

## Задатак

[Нови SVR модел](assignment.md)



## Заслуге


[^1]: Текст, код и излазне податке у овом одељку приложио је [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Текст, код и излазни подаци у овом одељку преузети су из [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Изјава о одрицању одговорности**:
Овај документ је преведен коришћењем услуге за аутоматски превод [Co-op Translator](https://github.com/Azure/co-op-translator). Иако тежимо тачности, имајте у виду да аутоматски преводи могу садржати грешке или нетачности. Оригинални документ на његовом изворном језику треба сматрати ауторитативним извором. За критичне информације препоручује се професионални људски превод. Нисмо одговорни за било каква неспоразума или погрешна тумачења која произилазе из коришћења овог превода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->