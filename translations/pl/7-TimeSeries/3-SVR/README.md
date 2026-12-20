# Prognozowanie szeregów czasowych za pomocą regresora wektorów nośnych

W poprzedniej lekcji dowiedziałeś się, jak używać modelu ARIMA do prognozowania szeregów czasowych. Teraz poznasz model regresora wektorów nośnych, który służy do przewidywania danych ciągłych.

## [Quiz przed wykładem](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Wprowadzenie

W tej lekcji poznasz konkretny sposób budowania modeli za pomocą [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) do regresji, czyli **SVR: regresora wektorów nośnych**. 

### SVR w kontekście szeregów czasowych [^1]

Zanim zrozumiesz znaczenie SVR w prognozowaniu szeregów czasowych, poznaj kilka ważnych pojęć:

- **Regresja:** Nadzorowana technika uczenia maszynowego służąca do przewidywania wartości ciągłych na podstawie danego zestawu danych wejściowych. Polega na dopasowaniu krzywej (lub prostej) w przestrzeni cech, która obejmuje maksymalną liczbę punktów danych. [Kliknij tutaj](https://en.wikipedia.org/wiki/Regression_analysis) aby dowiedzieć się więcej.
- **Maszyna wektorów nośnych (SVM):** Rodzaj nadzorowanego modelu uczenia maszynowego wykorzystywanego do klasyfikacji, regresji i wykrywania wartości odstających. Model jest hiperpłaszczyzną w przestrzeni cech, która w przypadku klasyfikacji pełni funkcję granicy, a w przypadku regresji — najlepiej dopasowanej prostej. W SVM do przekształcenia zbioru danych do przestrzeni o większej liczbie wymiarów, w której dane można łatwiej rozdzielić, zwykle wykorzystuje się funkcję jądra. [Kliknij tutaj](https://en.wikipedia.org/wiki/Support-vector_machine) aby dowiedzieć się więcej o SVM.
- **Regresor wektorów nośnych (SVR):** Rodzaj SVM służący do wyznaczania najlepiej dopasowanej prostej (która w przypadku SVM jest hiperpłaszczyzną) obejmującą maksymalną liczbę punktów danych.

### Dlaczego SVR? [^1]

W poprzedniej lekcji poznano ARIMA, bardzo skuteczną statystyczną metodę liniową do prognozowania danych szeregów czasowych. Jednak w wielu przypadkach dane szeregów czasowych wykazują *nieliniowość*, której nie można odwzorować za pomocą modeli liniowych. W takich przypadkach zdolność SVM do uwzględniania nieliniowości danych w zadaniach regresji sprawia, że SVR dobrze sprawdza się w prognozowaniu szeregów czasowych.

## Ćwiczenie — zbuduj model SVR

Pierwsze kroki przygotowania danych są takie same jak w poprzedniej lekcji dotyczącej [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Otwórz folder [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) w tej lekcji i znajdź plik [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Uruchom notatnik i zaimportuj potrzebne biblioteki:  [^2]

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

2. Wczytaj dane z pliku `/data/energy.csv` do ramki danych Pandas i przyjrzyj się im:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Narysuj wykres wszystkich dostępnych danych dotyczących energii od stycznia 2012 do grudnia 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![pełne dane](../../../../translated_images/pl/full-data.a82ec9957e580e97.webp)

   Teraz zbudujmy model SVR.

### Utwórz zbiory treningowy i testowy

Podziel odczyty godzinowe chronologicznie przed utworzeniem okien wejściowych. Trenuj model na wcześniejszych odczytach, a testuj go na późniejszych. Potasowanie odczytów przed podziałem mogłoby sprawić, że model uczyłby się na danych z dat, które w chwili sporządzania prognozy byłyby jeszcze w przyszłości. [^2]

1. Do treningu użyj danych od 1 listopada do 29 grudnia 2014 r. Ostatnie 48 godzin — 30 i 31 grudnia — pozostaw do testowania: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Zwizualizuj różnice: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![dane treningowe i testowe](../../../../translated_images/pl/train-test.ead0cecbfc341921.webp)



### Przygotuj dane do treningu

Teraz przygotuj dane do treningu, filtrując je i skalując. Odfiltruj zbiór danych, aby uwzględnić tylko potrzebne okresy i kolumny, a następnie przeskaluj dane, tak aby znalazły się w przedziale od 0 do 1.

1. Odfiltruj oryginalny zbiór danych, tak aby dla każdego zestawu uwzględniał wyłącznie wspomniane okresy oraz potrzebną kolumnę „load” i datę: [^2]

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
   
2. Przeskaluj dane treningowe do zakresu (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Teraz przeskaluj dane testowe: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Utwórz dane z krokami czasowymi [^1]

W przypadku SVR przekształć dane wejściowe tak, aby miały postać `[batch, timesteps]`. Następnie zmień kształt istniejących danych `train_data` oraz `test_data` tak, aby pojawił się nowy wymiar odpowiadający krokom czasowym. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

W tym przykładzie przyjmujemy `timesteps = 5`. Dane wejściowe modelu obejmują więc pierwsze 4 kroki czasowe, a wynikiem będzie wartość dla 5. kroku czasowego.

```python
timesteps=5
```

Konwertowanie danych treningowych na tensor 2D za pomocą zagnieżdżonego wyrażenia listowego:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Konwertowanie danych testowych na tensor 2D:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Wybieranie danych wejściowych i wyjściowych ze zbiorów treningowego i testowego:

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

### Zaimplementuj SVR [^1]

Teraz czas zaimplementować SVR. Więcej informacji o tej implementacji znajdziesz w [tej dokumentacji](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). W naszej implementacji wykonamy następujące kroki:

  1. Zdefiniuj model, wywołując `SVR()` i przekazując hiperparametry modelu: kernel, gamma, c i epsilon
  2. Przygotuj model do pracy z danymi treningowymi, wywołując `fit()` funkcję
  3. Wykonaj predykcje, wywołując `predict()` funkcję

Teraz utworzymy model SVR. Użyjemy [jądra RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), a hiperparametry gamma, C i epsilon ustawimy odpowiednio na 0.5, 10 i 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Dopasuj model do danych treningowych [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Wykonaj predykcje modelu [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` zawiera dopasowane wartości: predykcje dla tych samych okien, na których model był trenowany. `y_test_pred` zawiera 44 osobne prognozy na godzinę naprzód. Każda z nich wykorzystuje cztery poprzedzające ją **zaobserwowane** wartości obciążenia, więc nie jest to pojedyncza prognoza na 44 godziny.

### Oceń swój model [^1]

Na potrzeby oceny najpierw przywrócimy dane do ich pierwotnej skali. Następnie sprawdzimy skuteczność modelu, rysując wykres oryginalnego i przewidywanego szeregu czasowego oraz wyświetlając wynik MAPE.

Przywróć oryginalną skalę przewidywanych i rzeczywistych wartości wyjściowych:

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

#### Sprawdź skuteczność modelu na danych treningowych i testowych [^1]

Pobieramy znaczniki czasu ze zbioru danych, aby umieścić je na osi x wykresu. Zauważ, że jako dane wejściowe dla pierwszej wartości wyjściowej wykorzystujemy pierwsze ```timesteps-1``` wartości, dlatego znaczniki czasu dla wartości wyjściowych zaczynają się po tym okresie.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Narysuj wykres predykcji dla danych treningowych:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![predykcja dla danych treningowych](../../../../translated_images/pl/train-data-predict.3c4ef4e78553104f.webp)

Wyświetl MAPE dla danych treningowych

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Narysuj wykres predykcji dla danych testowych

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![predykcja dla danych testowych](../../../../translated_images/pl/test-data-predict.8afc47ee7e52874f.webp)

Wyświetl MAPE dla danych testowych

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Czy samo przewidywanie najnowszej wartości obciążenia dałoby równie dobry wynik? Dla każdego okna testowego użyj czwartej wartości obciążenia, aby przewidzieć piątą. Porównaj MAPE tej metody bazowej z MAPE SVR dla tych samych 44 godzin testowych, używając oryginalnych jednostek obciążenia.

### Sprawdź skuteczność modelu na całym zbiorze danych [^1]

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

![predykcja dla pełnych danych](../../../../translated_images/pl/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Wykres całego szeregu ułatwia dostrzeżenie okresów, w których model nie uchwycił zmian obciążenia. Jego MAPE uwzględnia dane treningowe, dlatego do oceny jakości prognozowania późniejszych godzin użyj osobnego wyniku dla danych testowych.

---

## 🚀Wyzwanie

- Aby wypróbować różne ustawienia, zarezerwuj końcową część okresu treningowego do walidacji. Dopasuj model do wcześniejszej części, a godziny walidacyjne wykorzystaj do wyboru wartości gamma, C i epsilon. Po wybraniu ustawień pozostaw okres testowy do końcowej weryfikacji. [Dowiedz się więcej o tych hiperparametrach](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Wypróbuj różne funkcje jądra w modelu i przeanalizuj ich skuteczność na zbiorze danych. Przydatny dokument znajdziesz [tutaj](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Wypróbuj różne wartości `timesteps` aby model uwzględniał różną liczbę wcześniejszych kroków przy tworzeniu prognozy.

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Powtórka i samodzielna nauka

Ta lekcja przedstawiała zastosowanie SVR do prognozowania szeregów czasowych. Więcej informacji o SVR znajdziesz w [tym artykule](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Ta [dokumentacja scikit-learn](https://scikit-learn.org/stable/modules/svm.html) zawiera bardziej wyczerpujące objaśnienie zagadnień związanych z SVM, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) oraz inne szczegóły implementacyjne, takie jak różne [funkcje jądra](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) których można użyć, i ich parametry.

## Zadanie

[Nowy model SVR](assignment.md)



## Podziękowania


[^1]: Tekst, kod i wyniki w tej sekcji zostały udostępnione przez [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Tekst, kod i wyniki w tej sekcji pochodzą z [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->