# Прогнозування часових рядів за допомогою регресора опорних векторів

На попередньому уроці ви дізналися, як використовувати модель ARIMA для прогнозування часових рядів. Тепер ви розглянете модель Support Vector Regressor — регресійну модель, яка використовується для прогнозування неперервних даних.

## [Тест перед лекцією](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Вступ

У цьому уроці ви дізнаєтеся про особливий спосіб створення моделей за допомогою [**SVM**: **О**порних **В**екторних **М**ашин](https://en.wikipedia.org/wiki/Support-vector_machine) для регресії, або **SVR: регресора опорних векторів**. 

### SVR у контексті часових рядів [^1]

Перш ніж розглянути важливість SVR для прогнозування часових рядів, ознайомтеся з деякими важливими поняттями:

- **Регресія:** Метод навчання з учителем для прогнозування неперервних значень на основі заданого набору вхідних даних. Ідея полягає в тому, щоб підібрати криву (або пряму) у просторі ознак, яка проходить через якомога більшу кількість точок даних. [Натисніть тут](https://en.wikipedia.org/wiki/Regression_analysis) для отримання додаткової інформації.
- **Метод опорних векторів (SVM):** Тип моделі машинного навчання з учителем, що використовується для класифікації, регресії та виявлення викидів. Модель являє собою гіперплощину у просторі ознак, яка у випадку класифікації слугує межею, а у випадку регресії — лінією найкращого наближення. У SVM зазвичай використовується функція ядра, щоб перетворити набір даних у простір із більшою кількістю вимірів, де дані легше розділити. [Натисніть тут](https://en.wikipedia.org/wiki/Support-vector_machine) щоб дізнатися більше про SVM.
- **Регресор опорних векторів (SVR):** Тип SVM для знаходження лінії найкращого наближення (яка у випадку SVM є гіперплощиною) і проходить через якомога більшу кількість точок даних.

### Навіщо потрібен SVR? [^1]

На попередньому уроці ви дізналися про ARIMA — дуже ефективний лінійний статистичний метод прогнозування даних часових рядів. Однак у багатьох випадках дані часових рядів мають *нелінійний характер*, і не можуть бути описані лінійними моделями. У таких випадках здатність SVM враховувати нелінійність даних у задачах регресії робить SVR ефективним для прогнозування часових рядів.

## Вправа — створення моделі SVR

Перші кілька кроків підготовки даних такі самі, як і на попередньому уроці про [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Відкрийте [_/робочу_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) папку цього уроку та знайдіть файл [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Запустіть ноутбук і імпортуйте потрібні бібліотеки:  [^2]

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

2. Завантажте дані з `/data/energy.csv` файлу у фрейм даних Pandas і перегляньте їх:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Побудуйте графік усіх доступних даних про споживання енергії з січня 2012 до грудня 2014 року: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![повні дані](../../../../translated_images/uk/full-data.a82ec9957e580e97.webp)

   Тепер створімо модель SVR.

### Створення навчального та тестового наборів даних

Перш ніж створювати вікна вхідних даних, розділіть погодинні показники за часом. Навчайте модель на ранніх показниках, а тестуйте на пізніших. Якщо перемішати показники перед розділенням, модель може навчитися на даних із дат, які на момент прогнозування ще були в майбутньому. [^2]

1. Використайте дані з 1 листопада до 29 грудня 2014 року для навчання. Останні 48 годин — 30 і 31 грудня — залиште для тестування: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Візуалізуйте відмінності: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![навчальні та тестові дані](../../../../translated_images/uk/train-test.ead0cecbfc341921.webp)



### Підготовка даних до навчання

Тепер потрібно підготувати дані до навчання, відфільтрувавши та масштабувавши їх. Відфільтруйте набір даних, залишивши лише потрібні часові проміжки й стовпці, а також масштабуйте дані, щоб їхні значення лежали в інтервалі від 0 до 1.

1. Відфільтруйте початковий набір даних, залишивши для кожного набору лише зазначені часові проміжки та потрібний стовпець 'load' разом із датою: [^2]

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
   
2. Масштабуйте навчальні дані, щоб їхні значення були в діапазоні (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Тепер масштабуйте тестові дані: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Створення даних із часовими кроками [^1]

Для SVR потрібно перетворити вхідні дані до форми `[batch, timesteps]`. Отже, змініть форму наявних `train_data` і `test_data` так, щоб з’явився новий вимір, який відповідає часовим крокам. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

У цьому прикладі ми беремо `timesteps = 5`. Отже, на вхід моделі подаються дані за перші 4 часові кроки, а виходом будуть дані за 5-й часовий крок.

```python
timesteps=5
```

Перетворення навчальних даних на двовимірний тензор за допомогою вкладеного включення списків:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Перетворення тестових даних на двовимірний тензор:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Вибір вхідних і вихідних даних із навчального та тестового наборів:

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

### Реалізація SVR [^1]

Тепер час реалізувати SVR. Докладніше про цю реалізацію можна прочитати в [цій документації](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). У нашій реалізації виконаємо такі кроки:

  1. Визначте модель, викликавши `SVR()` і передавши гіперпараметри моделі: kernel, gamma, c та epsilon
  2. Підготуйте модель до роботи з навчальними даними, викликавши `fit()` функцію
  3. Зробіть прогноз, викликавши `predict()` функцію

Тепер створимо модель SVR. Тут ми використовуємо [ядро RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), а гіперпараметри gamma, C та epsilon задаємо відповідно як 0.5, 10 і 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Навчання моделі на навчальних даних [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Створення прогнозів моделі [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` містить підігнані значення: прогнози для тих самих вікон, на яких модель навчалася. `y_test_pred` містить 44 окремі прогнози на одну годину вперед. Для кожного використовується чотири попередні **спостережені** значення навантаження, тож це не один прогноз на 44 години.

### Оцініть модель [^1]

Для оцінювання спершу повернемо дані до початкового масштабу. Потім перевіримо результативність: побудуємо графіки початкового часового ряду та прогнозів і виведемо значення MAPE.

Поверніть прогнозовані та початкові значення до початкового масштабу:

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

#### Перевірка результативності моделі на навчальних і тестових даних [^1]

Витягнемо часові позначки з набору даних, щоб відобразити їх на осі x графіка. Зверніть увагу: перші ```timesteps-1``` значень використовуються як вхідні дані для першого вихідного значення, тому часові позначки для виходу починатимуться пізніше.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Побудуйте графік прогнозів для навчальних даних:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![прогноз для навчальних даних](../../../../translated_images/uk/train-data-predict.3c4ef4e78553104f.webp)

Виведіть MAPE для навчальних даних

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Побудуйте графік прогнозів для тестових даних

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![прогноз для тестових даних](../../../../translated_images/uk/test-data-predict.8afc47ee7e52874f.webp)

Виведіть MAPE для тестових даних

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Чи не дало б просте прогнозування за останнім значенням навантаження такий самий результат? Для кожного тестового вікна використайте його четверте значення навантаження, щоб спрогнозувати п’яте. Порівняйте MAPE цього базового методу з MAPE SVR на тих самих 44 тестових годинах, використовуючи початкові одиниці вимірювання навантаження.

### Перевірка результативності моделі на повному наборі даних [^1]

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

![прогноз для повних даних](../../../../translated_images/uk/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Графік повного часового ряду допоможе виявити періоди, коли модель не вловлює зміни навантаження. MAPE для нього враховує навчальні дані, тому для оцінки якості прогнозування наступних годин використовуйте окремий показник для тестових даних.

---

## 🚀Виклик

- Щоб спробувати різні налаштування, зарезервуйте останню частину навчального періоду для перевірки. Навчіть модель на раннішій частині, а години перевірки використайте для вибору gamma, C та epsilon. Після вибору налаштувань залиште тестовий період для остаточної перевірки. [Дізнайтеся більше про ці гіперпараметри](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Спробуйте різні функції ядра для моделі та проаналізуйте її результати на наборі даних. Корисний документ можна знайти [тут](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Спробуйте різні значення `timesteps` для моделі, щоб визначити, на скільки кроків назад вона має дивитися під час прогнозування.

## [Тест після лекції](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Огляд і самостійне опрацювання

Цей урок присвячено застосуванню SVR для прогнозування часових рядів. Докладніше про SVR можна прочитати в [цій статті](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). У цій [документації scikit-learn](https://scikit-learn.org/stable/modules/svm.html) докладніше пояснюються SVM загалом, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) та інші особливості реалізації, зокрема різні [функції ядра](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) які можна використовувати, та їхні параметри.

## Завдання

[Нова модель SVR](assignment.md)



## Авторство


[^1]: Текст, код і результати в цьому розділі надані [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Текст, код і результати в цьому розділі взято з [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Відмова від відповідальності**:
Цей документ було перекладено за допомогою сервісу штучного інтелекту для перекладу [Co-op Translator](https://github.com/Azure/co-op-translator). Хоча ми прагнемо до точності, будь ласка, майте на увазі, що автоматичні переклади можуть містити помилки або неточності. Оригінальний документ рідною мовою слід вважати авторитетним джерелом. Для критично важливої інформації рекомендується професійний людський переклад. Ми не несемо відповідальності за будь-які непорозуміння або неправильні тлумачення, що виникли внаслідок використання цього перекладу.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->