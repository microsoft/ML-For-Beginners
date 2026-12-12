# Прогнозиране на времеви редове със Support Vector Regressor

В предишния урок научихте как да използвате модела ARIMA за прогнозиране на времеви редове. Сега ще разгледате модела Support Vector Regressor — регресионен модел, който се използва за прогнозиране на непрекъснати данни.

## [Тест преди урока](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Въведение

В този урок ще откриете конкретен начин за изграждане на модели с [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) за регресия, или **SVR: Support Vector Regressor**. 

### SVR в контекста на времевите редове [^1]

Преди да разберете значението на SVR при прогнозиране на времеви редове, ето някои важни понятия, които трябва да знаете:

- **Регресия:** Метод на контролирано обучение за прогнозиране на непрекъснати стойности от даден набор от входни данни. Идеята е да се напасне крива (или права) в пространството на признаците, така че да минава през максимален брой точки от данни. [Щракнете тук](https://en.wikipedia.org/wiki/Regression_analysis) за повече информация.
- **Машина с опорни вектори (SVM):** Тип модел на машинно обучение с контролирано обучение, използван за класификация, регресия и откриване на отклоняващи се стойности. Моделът представлява хиперравнина в пространството на признаците, която при класификация служи като граница, а при регресия — като линия на най-добро напасване. В SVM обикновено се използва функция на ядро, за да се преобразува наборът от данни в пространство с по-голям брой измерения, така че данните да могат лесно да бъдат разделени. [Щракнете тук](https://en.wikipedia.org/wiki/Support-vector_machine) за повече информация за SVM.
- **Регресор с опорни вектори (SVR):** Вид SVM за намиране на линия на най-добро напасване (която в случая на SVM е хиперравнина) и минава през максимален брой точки от данни.

### Защо SVR? [^1]

В последния урок научихте за ARIMA — много успешен статистически линеен метод за прогнозиране на данни от времеви редове. Въпреки това в много случаи данните от времеви редове имат *нелинейност*, която не може да бъде моделирана с линейни модели. В такива случаи способността на SVM да отчита нелинейността на данните при задачи за регресия прави SVR успешен метод за прогнозиране на времеви редове.

## Упражнение — изграждане на SVR модел

Първите няколко стъпки при подготовката на данните са същите като в предишния урок за [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Отворете [_/работната_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) папка в този урок и намерете файла [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Стартирайте бележника и импортирайте необходимите библиотеки:  [^2]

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

2. Заредете данните от `/data/energy.csv` файла в Pandas dataframe и разгледайте ги:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Начертайте всички налични данни за енергията от януари 2012 г. до декември 2014 г.: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![пълни данни](../../../../translated_images/bg/full-data.a82ec9957e580e97.webp)

   А сега нека изградим SVR модела.

### Създаване на набори за обучение и тестване

Сега, когато данните са заредени, можете да ги разделите на набори за обучение и тестване. След това ще промените формата им, за да създадете набор от данни, базиран на времеви стъпки, който ще е необходим за SVR. Ще обучите модела си с набора за обучение. След приключване на обучението ще оцените точността му върху набора за обучение, набора за тестване и целия набор от данни, за да видите общата ефективност. Трябва да се уверите, че периодът на набора за тестване е по-късен от периода на набора за обучение, за да не получава моделът информация от бъдещи периоди [^2] (ситуация, известна като *преобучаване*).

1. Заделете за обучаващия набор двумесечен период от 1 септември до 31 октомври 2014 г. Наборът за тестване ще включва двумесечния период от 1 ноември до 31 декември 2014 г.: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Визуализирайте разликите: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![данни за обучение и тестване](../../../../translated_images/bg/train-test.ead0cecbfc341921.webp)



### Подготовка на данните за обучение

Сега трябва да подготвите данните за обучение, като ги филтрирате и мащабирате. Филтрирайте набора си от данни така, че да включва само необходимите периоди и колони, а след това го мащабирайте, за да се уверите, че стойностите попадат в интервала 0,1.

1. Филтрирайте първоначалния набор от данни така, че за всеки набор да включва само посочените по-горе периоди и само необходимата колона „load“ и датата: [^2]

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
   
2. Мащабирайте данните за обучение така, че да са в диапазона (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Сега мащабирайте данните за тестване: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Създаване на данни с времеви стъпки [^1]

За SVR входните данни се преобразуват във вид `[batch, timesteps]`. Следователно преоформяте наличните `train_data` и `test_data` така, че да се добави ново измерение, което обозначава времевите стъпки. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

В този пример вземаме `timesteps = 5`. Следователно входните данни за модела са данните за първите 4 времеви стъпки, а изходът ще бъде данните за 5-ата времева стъпка.

```python
timesteps=5
```

Преобразуване на данните за обучение в 2D тензор чрез вложен list comprehension:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Преобразуване на данните за тестване в 2D тензор:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Избиране на входни и изходни данни от наборите за обучение и тестване:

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

### Реализиране на SVR [^1]

Сега е време да реализирате SVR. За да научите повече за тази реализация, вижте [тази документация](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). В реализацията си следваме тези стъпки:

  1. Определете модела, като извикате `SVR()` и предадете хиперпараметрите на модела: kernel, gamma, c и epsilon
  2. Подгответе модела за данните за обучение, като извикате функцията `fit()` функция
  3. Направете прогнози, като извикате функцията `predict()` функция

Сега създаваме SVR модел. Тук използваме ядрото [RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)и задаваме хиперпараметрите gamma, C и epsilon съответно на 0.5, 10 и 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Напасване на модела към данните за обучение [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Изготвяне на прогнози с модела [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

Изградихте своя SVR! Сега трябва да го оценим.

### Оценка на модела [^1]

За оценяването първо ще върнем данните към първоначалния им мащаб. След това, за да проверим ефективността, ще начертаем графиките на първоначалния и прогнозирания времеви ред и ще изведем резултата MAPE.

Върнете прогнозирания и първоначалния изход към първоначалния мащаб:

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

#### Проверка на ефективността на модела върху данните за обучение и тестване [^1]

Извличаме времевите отметки от набора от данни, за да ги покажем по оста x на графиката. Обърнете внимание, че използваме първите ```timesteps-1``` стойности като входни данни за първия изход, затова времевите отметки за изхода започват след тях.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Начертайте прогнозите за данните за обучение:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![прогноза за данните за обучение](../../../../translated_images/bg/train-data-predict.3c4ef4e78553104f.webp)

Изведете MAPE за данните за обучение

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Начертайте прогнозите за данните за тестване

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![прогноза за данните за тестване](../../../../translated_images/bg/test-data-predict.8afc47ee7e52874f.webp)

Изведете MAPE за данните за тестване

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

🏆 Резултатът върху набора за тестване е много добър!

### Проверка на ефективността на модела върху целия набор от данни [^1]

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

![прогноза за пълните данни](../../../../translated_images/bg/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



🏆 Много добри графики, които показват модел с висока точност. Браво!

---

## 🚀Предизвикателство

- Опитайте да промените хиперпараметрите (gamma, C, epsilon) при създаването на модела и оценете данните, за да установите кой набор от хиперпараметри дава най-добри резултати върху данните за тестване. За да научите повече за тези хиперпараметри, вижте документа [тук](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel). 
- Опитайте да използвате различни функции на ядрото за модела и анализирайте ефективността им върху набора от данни. Полезен документ ще намерите [тук](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Опитайте да използвате различни стойности за `timesteps` за да може моделът да се връща назад във времето при изготвянето на прогнозата.

## [Тест след урока](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Преглед и самостоятелно обучение

Този урок представи приложението на SVR за прогнозиране на времеви редове. За да научите повече за SVR, вижте [тази публикация в блога](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Тази [документация за scikit-learn](https://scikit-learn.org/stable/modules/svm.html) предоставя по-подробно обяснение на SVM като цяло, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) както и на други подробности за реализацията, например различните [функции на ядрото](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) които могат да се използват, и техните параметри.

## Задание

[Нов SVR модел](assignment.md)



## Благодарности


[^1]: Текстът, кодът и резултатът в този раздел са предоставени от [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Текстът, кодът и резултатът в този раздел са взети от [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от отговорност**:
Този документ е преведен с помощта на AI преводачески услуга [Co-op Translator](https://github.com/Azure/co-op-translator). Въпреки че се стремим към точност, моля имайте предвид, че автоматизираните преводи могат да съдържат грешки или неточности. Оригиналният документ на неговия роден език трябва да се счита за авторитетен източник. За критична информация се препоръчва професионален човешки превод. Ние не носим отговорност за каквито и да е недоразумения или неправилни тълкувания, произтичащи от използването на този превод.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->