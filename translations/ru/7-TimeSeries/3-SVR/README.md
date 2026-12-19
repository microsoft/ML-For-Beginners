# Прогнозирование временных рядов с помощью метода опорных векторов для регрессии

В предыдущем уроке вы узнали, как использовать модель ARIMA для прогнозирования временных рядов. Теперь вы познакомитесь с моделью Support Vector Regressor (SVR), которая используется для прогнозирования непрерывных данных.

## [Тест перед лекцией](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Введение

В этом уроке вы узнаете об особом способе построения моделей с помощью [**SVM**: **М**етод **О**порных **В**екторов](https://en.wikipedia.org/wiki/Support-vector_machine) для регрессии, или **SVR: регрессор на основе опорных векторов**. 

### SVR в контексте временных рядов [^1]

Прежде чем разбираться, почему SVR важен для прогнозирования временных рядов, рассмотрим несколько основных понятий:

- **Регрессия:** Метод обучения с учителем для прогнозирования непрерывных значений по заданному набору входных данных. Его суть — подобрать кривую (или прямую) в пространстве признаков так, чтобы она проходила максимально близко к наибольшему числу точек данных. [Нажмите здесь](https://en.wikipedia.org/wiki/Regression_analysis) для получения дополнительной информации.
- **Метод опорных векторов (SVM):** Тип модели машинного обучения с учителем, используемой для классификации, регрессии и обнаружения выбросов. Модель представляет собой гиперплоскость в пространстве признаков, которая при классификации служит границей, а при регрессии — линией наилучшего соответствия. В SVM обычно используется ядерная функция, преобразующая набор данных в пространство большей размерности, где данные легче разделить. [Нажмите здесь](https://en.wikipedia.org/wiki/Support-vector_machine) для получения дополнительной информации о SVM.
- **Регрессор на основе опорных векторов (SVR):** Разновидность SVM, предназначенная для поиска линии наилучшего соответствия (которая в случае SVM представляет собой гиперплоскость) и проходит максимально близко к наибольшему числу точек данных.

### Зачем нужен SVR? [^1]

В прошлом уроке вы познакомились с ARIMA — весьма эффективным линейным статистическим методом прогнозирования временных рядов. Однако во многих случаях данные временных рядов обладают *нелинейностью*, которую не могут описать линейные модели. В таких случаях способность SVM учитывать нелинейность данных при решении задач регрессии делает SVR эффективным методом прогнозирования временных рядов.

## Упражнение — построение модели SVR

Первые этапы подготовки данных такие же, как в предыдущем уроке, посвящённом [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Откройте [_/рабочую_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) папку этого урока и найдите файл [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Запустите ноутбук и импортируйте необходимые библиотеки:  [^2]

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

2. Загрузите данные из `/data/energy.csv` файла в фрейм данных Pandas и ознакомьтесь с ними:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Постройте график всех доступных данных об энергопотреблении за период с января 2012 года по декабрь 2014 года: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![полные данные](../../../../translated_images/ru/full-data.a82ec9957e580e97.webp)

   Теперь построим модель SVR.

### Создание обучающей и тестовой выборок

Разделите почасовые показания по времени, прежде чем создавать входные окна. Обучайте модель на более ранних показаниях, а тестируйте на более поздних. Если перемешать показания перед разделением, модель может обучаться на датах, которые на момент прогноза ещё не наступили. [^2]

1. Используйте данные с 1 ноября по 29 декабря 2014 года для обучения. Оставьте последние 48 часов — 30 и 31 декабря — для тестирования: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Визуализируйте различия: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![обучающие и тестовые данные](../../../../translated_images/ru/train-test.ead0cecbfc341921.webp)



### Подготовка данных к обучению

Теперь подготовьте данные к обучению, отфильтровав и масштабировав их. Оставьте в наборе только нужные периоды и столбцы, а затем масштабируйте данные, чтобы привести их к диапазону от 0 до 1.

1. Отфильтруйте исходный набор данных: оставьте для каждой выборки только указанные выше периоды и нужный столбец 'load', а также дату: [^2]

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
   
2. Масштабируйте обучающие данные, чтобы привести их к диапазону (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Теперь масштабируйте тестовые данные: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Создание данных с временными шагами [^1]

Для SVR входные данные нужно преобразовать к виду `[batch, timesteps]`. Для этого преобразуйте имеющиеся `train_data` и `test_data` так, чтобы появилось новое измерение, соответствующее временным шагам. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

В этом примере мы берём `timesteps = 5`. Таким образом, на вход модели подаются данные за первые 4 временных шага, а на выходе получаются данные за 5-й временной шаг.

```python
timesteps=5
```

Преобразование обучающих данных в двумерный тензор с помощью вложенного включения списков:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Преобразование тестовых данных в двумерный тензор:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Выбор входных и выходных данных из обучающей и тестовой выборок:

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

### Реализация SVR [^1]

Теперь реализуем SVR. Подробнее об этой реализации можно узнать из [этой документации](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Для нашей реализации выполним следующие шаги:

  1. Определите модель, вызвав `SVR()` и передав ей гиперпараметры модели: kernel, gamma, c и epsilon
  2. Подготовьте модель к обучению на обучающих данных, вызвав `fit()` функцию
  3. Сделайте прогнозы, вызвав `predict()` функцию

Теперь создадим модель SVR. Здесь используется [ядро RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), а гиперпараметры gamma, C и epsilon заданы равными 0.5, 10 и 0.05 соответственно.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Обучение модели на обучающих данных [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Получение прогнозов модели [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` содержит подобранные значения: прогнозы для тех же окон, на которых обучалась модель. `y_test_pred` содержит 44 отдельных прогноза на один час вперёд. Каждый из них использует четыре предшествующих **наблюдаемых** значения энергопотребления, поэтому это не один прогноз на 44 часа.

### Оценка модели [^1]

Для оценки сначала вернём данные к исходному масштабу. Затем проверим качество модели: построим график исходного и предсказанного временных рядов, а также выведем значение MAPE.

Верните предсказанные и исходные выходные данные к исходному масштабу:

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

#### Проверка качества модели на обучающих и тестовых данных [^1]

Извлечём временные метки из набора данных, чтобы отобразить их на оси x графика. Обратите внимание: мы используем первые ```timesteps-1``` значения в качестве входных данных для первого выходного значения, поэтому временные метки выходных данных начинаются позже.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Постройте график прогнозов для обучающих данных:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![прогноз по обучающим данным](../../../../translated_images/ru/train-data-predict.3c4ef4e78553104f.webp)

Выведите MAPE для обучающих данных

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Постройте график прогнозов для тестовых данных

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![прогноз по тестовым данным](../../../../translated_images/ru/test-data-predict.8afc47ee7e52874f.webp)

Выведите MAPE для тестовых данных

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Будет ли достаточно просто предсказывать последнее значение энергопотребления? Для каждого тестового окна используйте его четвёртое значение энергопотребления, чтобы предсказать пятое. Сравните MAPE этого базового метода с MAPE SVR на тех же 44 тестовых часах, используя исходные единицы измерения энергопотребления.

### Проверка качества модели на всём наборе данных [^1]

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

![прогноз по полным данным](../../../../translated_images/ru/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



График всего временного ряда поможет обнаружить периоды, когда модель не улавливает изменения энергопотребления. Значение MAPE рассчитано с учётом обучающих данных, поэтому для оценки того, насколько хорошо модель прогнозирует последующие часы, используйте отдельный результат на тестовой выборке.

---

## 🚀Задание

- Чтобы попробовать разные настройки, оставьте последнюю часть обучающего периода для валидации. Обучите модель на более ранних данных, а затем используйте часы валидации, чтобы выбрать gamma, C и epsilon. После выбора настроек оставьте тестовый период для итоговой проверки. [Подробнее об этих гиперпараметрах](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Попробуйте использовать для модели разные ядерные функции и сравните результаты на наборе данных. Полезный документ можно найти [здесь](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Попробуйте использовать разные значения параметра `timesteps` определяющего, насколько далеко назад модель обращается для построения прогноза.

## [Тест после лекции](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Повторение и самостоятельное изучение

В этом уроке мы познакомились с применением SVR для прогнозирования временных рядов. Подробнее о SVR можно узнать из [этого блога](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). В этой [документации по scikit-learn](https://scikit-learn.org/stable/modules/svm.html) подробно рассматриваются SVM в целом, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) и другие аспекты реализации, например различные [ядерные функции](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) и их параметры.

## Задание

[Новая модель SVR](assignment.md)



## Благодарности


[^1]: Текст, код и результаты в этом разделе предоставлены [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Текст, код и результаты в этом разделе взяты из [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от ответственности**:
Этот документ был переведен с использованием сервиса машинного перевода [Co-op Translator](https://github.com/Azure/co-op-translator). Несмотря на наши усилия по обеспечению точности, имейте в виду, что автоматический перевод может содержать ошибки или неточности. Оригинальный документ на его исходном языке следует считать авторитетным источником. Для получения критически важной информации рекомендуется обратиться к профессиональному человеческому переводу. Мы не несем ответственности за любые недоразумения или неправильные толкования, возникшие в результате использования этого перевода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->