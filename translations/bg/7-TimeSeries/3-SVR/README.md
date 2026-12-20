# Прогнозиране на времеви редове със Support Vector Regressor

В предишния урок научихте как да използвате модела ARIMA за прогнозиране на времеви редове. Сега ще разгледате модела Support Vector Regressor — регресионен модел, използван за прогнозиране на непрекъснати данни.

## [Тест преди урока](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Въведение

В този урок ще научите за конкретен начин за изграждане на модели с [**SVM**: **С**истема **с**опорни **в**ектори](https://en.wikipedia.org/wiki/Support-vector_machine) за регресия, или **SVR: регресор с опорни вектори**. 

### SVR в контекста на времевите редове [^1]

Преди да разберете значението на SVR за прогнозирането на времеви редове, ето някои важни понятия, които трябва да знаете:

- **Регресия:** Метод на машинното обучение с учител за прогнозиране на непрекъснати стойности от даден набор от входни данни. Идеята е да се напасне крива (или права) в пространството на признаците, така че да минава възможно най-близо до максимален брой точки от данните. [Натиснете тук](https://en.wikipedia.org/wiki/Regression_analysis) за повече информация.
- **Машина с опорни вектори (SVM):** Вид модел на машинното обучение с учител, използван за класификация, регресия и откриване на аномалии. Моделът представлява хиперравнина в пространството на признаците, която при класификация служи за граница, а при регресия — за линия на най-добро напасване. В SVM обикновено се използва ядрена функция за преобразуване на набора от данни в пространство с по-голям брой измерения, така че данните да могат лесно да бъдат разделени. [Натиснете тук](https://en.wikipedia.org/wiki/Support-vector_machine) за повече информация за SVM.
- **Регресор с опорни вектори (SVR):** Вид SVM, който намира линията на най-добро напасване (която в случая на SVM е хиперравнина) и минава възможно най-близо до максимален брой точки от данните.

### Защо SVR? [^1]

В последния урок научихте за ARIMA — много успешен линеен статистически метод за прогнозиране на данни от времеви редове. В много случаи обаче данните от времеви редове имат *нелинейни зависимости*, които не могат да бъдат моделирани с линейни модели. В такива случаи способността на SVM да отчита нелинейността на данните при решаването на регресионни задачи прави SVR успешен метод за прогнозиране на времеви редове.

## Упражнение — създайте модел SVR

Първите няколко стъпки за подготовка на данните са същите като в предишния урок за [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Отворете [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) папката в този урок и намерете файла [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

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

2. Заредете данните от `/data/energy.csv` файла в рамка от данни на Pandas и ги разгледайте:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Начертайте графика на всички налични данни за потреблението на енергия от януари 2012 г. до декември 2014 г.: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![пълни данни](../../../../translated_images/bg/full-data.a82ec9957e580e97.webp)

   Сега нека създадем модела SVR.

### Създайте набори за обучение и тестване

Преди да създадете входните прозорци, разделете почасовите измервания по време. Използвайте по-ранните измервания за обучение, а по-късните — за тестване. Разбъркването на измерванията преди разделянето може да позволи на модела да се обучава върху дати, които все още са били в бъдещето към момента, в който е трябвало да бъде направена прогнозата. [^2]

1. Използвайте периода от 1 ноември до 29 декември 2014 г. за обучение. Оставете последните 48 часа — 30 и 31 декември — за тестване: [^2]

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



### Подгответе данните за обучение

Сега трябва да подготвите данните за обучение, като ги филтрирате и мащабирате. Филтрирайте набора от данни така, че да включва само необходимите периоди и колони, а след това мащабирайте данните, за да се преобразуват в интервала 0,1.

1. Филтрирайте първоначалния набор от данни така, че за всеки набор да включва само посочените по-горе периоди, както и само необходимата колона 'load' и датата: [^2]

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
   
2. Мащабирайте данните за обучение, така че да бъдат в диапазона (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Сега мащабирайте данните за тестване: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Създайте данни с времеви стъпки [^1]

За SVR входните данни се преобразуват във форма `[batch, timesteps]`. Тоест съществуващите данни се преобразуват `train_data` и `test_data` така, че да се добави ново измерение, което съответства на времевите стъпки. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

В този пример вземаме `timesteps = 5`. Следователно входовете към модела са данните за първите 4 времеви стъпки, а изходът са данните за 5-ата времева стъпка.

```python
timesteps=5
```

Преобразуване на данните за обучение в 2D тензор чрез вложено създаване на списъци:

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

 Избор на входни и изходни данни от наборите за обучение и тестване:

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

### Реализирайте SVR [^1]

Сега е време да реализирате SVR. За повече информация относно тази реализация вижте [тази документация](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). При реализацията следваме тези стъпки:

  1. Дефинирайте модела, като извикате `SVR()` и зададете хиперпараметрите му: kernel, gamma, c и epsilon
  2. Подгответе модела за данните за обучение, като извикате `fit()` функцията
  3. Направете прогнози, като извикате `predict()` функцията

Сега създаваме модел SVR. Тук използваме [ядрото RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)и задаваме хиперпараметрите gamma, C и epsilon съответно на 0.5, 10 и 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Напаснете модела към данните за обучение [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Направете прогнози с модела [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` съдържа напаснатите стойности: прогнози за същите прозорци, върху които се е обучавал моделът. `y_test_pred` съдържа 44 отделни прогнози с един час напред. Всяка използва четирите предходни **наблюдавани** стойности на потреблението, така че това не е една-единствена прогноза за 44 часа напред.

### Оценете модела си [^1]

За оценяването първо ще върнем данните към първоначалния им мащаб. След това, за да проверим резултатите, ще начертаем графики на първоначалния и прогнозирания времеви ред и ще изведем стойността на MAPE.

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

#### Проверете резултатите на модела върху данните за обучение и тестване [^1]

Извличаме времевите отметки от набора от данни, за да ги покажем по оста x на графиката. Обърнете внимание, че използваме първите ```timesteps-1``` стойности като вход за първия изход, затова времевите отметки за изхода започват след тях.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Начертайте графика на прогнозите за данните за обучение:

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

Начертайте графика на прогнозите за данните за тестване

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

Дали прогнозиране на последната стойност на потреблението би дало също толкова добър резултат? За всеки тестов прозорец използвайте четвъртата стойност на потреблението, за да прогнозирате петата. Сравнете MAPE на тази базова прогноза с MAPE на SVR за същите 44 тестови часа, като използвате първоначалните единици за потребление.

### Проверете резултатите на модела върху пълния набор от данни [^1]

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



Графиката на целия времеви ред помага да откриете периодите, в които моделът не улавя промените в потреблението. Нейната MAPE включва и данните за обучение, затова използвайте отделния резултат от тестването, за да прецените колко добре моделът е прогнозирал следващите часове.

---

## 🚀Предизвикателство

- За да изпробвате различни настройки, отделете последната част от периода за обучение за валидиране. Обучете модела върху по-ранната част и използвайте часовете за валидиране, за да изберете gamma, C и epsilon. След като изберете настройките, запазете тестовия период за окончателна проверка. [Научете повече за тези хиперпараметри](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Опитайте да използвате различни ядрени функции за модела и анализирайте резултатите им върху набора от данни. Полезен документ ще намерите [тук](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Опитайте да използвате различни стойности за `timesteps` за модела, за да определите колко назад да поглежда при прогнозирането.

## [Тест след урока](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Преговор и самостоятелно обучение

Целта на този урок беше да ви запознае с приложението на SVR за прогнозиране на времеви редове. За да научите повече за SVR, вижте [тази публикация в блога](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Тази [документация за scikit-learn](https://scikit-learn.org/stable/modules/svm.html) предоставя по-изчерпателно обяснение на SVM като цяло, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) и други подробности за реализацията, като например различните [ядрени функции](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) които могат да се използват, и техните параметри.

## Задание

[Нов модел SVR](assignment.md)



## Благодарности


[^1]: Текстът, кодът и резултатите в този раздел са предоставени от [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Текстът, кодът и резултатите в този раздел са взети от [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от отговорност**:
Този документ е преведен с помощта на AI преводачески услуга [Co-op Translator](https://github.com/Azure/co-op-translator). Въпреки че се стремим към точност, моля имайте предвид, че автоматизираните преводи могат да съдържат грешки или неточности. Оригиналният документ на неговия роден език трябва да се счита за авторитетен източник. За критична информация се препоръчва професионален човешки превод. Ние не носим отговорност за каквито и да е недоразумения или неправилни тълкувания, произтичащи от използването на този превод.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->