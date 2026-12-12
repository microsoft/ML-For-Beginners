# Prognozowanie szeregów czasowych za pomocą regresora wektorów nośnych

W poprzedniej lekcji dowiedziałeś się, jak używać modelu ARIMA do prognozowania szeregów czasowych. Teraz poznasz model regresora wektorów nośnych, który służy do przewidywania danych ciągłych.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Wprowadzenie

W tej lekcji poznasz konkretny sposób tworzenia modeli za pomocą [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) do regresji, czyli **SVR: regresor wektorów nośnych**. 

### SVR w kontekście szeregów czasowych [^1]

Zanim poznasz znaczenie SVR w prognozowaniu szeregów czasowych, oto kilka ważnych pojęć, które należy znać:

- **Regresja:** Technika uczenia nadzorowanego służąca do przewidywania wartości ciągłych na podstawie danego zestawu danych wejściowych. Jej celem jest dopasowanie krzywej (lub prostej) w przestrzeni cech tak, aby obejmowała jak najwięcej punktów danych. [Kliknij tutaj](https://en.wikipedia.org/wiki/Regression_analysis) aby uzyskać więcej informacji.
- **Maszyna wektorów nośnych (SVM):** Rodzaj nadzorowanego modelu uczenia maszynowego używanego do klasyfikacji, regresji i wykrywania wartości odstających. Model jest hiperpłaszczyzną w przestrzeni cech, która w przypadku klasyfikacji pełni rolę granicy, a w przypadku regresji — linii najlepszego dopasowania. W SVM zazwyczaj używa się funkcji jądra do przekształcenia zbioru danych do przestrzeni o większej liczbie wymiarów, dzięki czemu dane można łatwo rozdzielić. [Kliknij tutaj](https://en.wikipedia.org/wiki/Support-vector_machine) aby uzyskać więcej informacji o SVM.
- **Regresor wektorów nośnych (SVR):** Rodzaj SVM służący do wyznaczania najlepiej dopasowanej linii (która w przypadku SVM jest hiperpłaszczyzną) obejmującą jak najwięcej punktów danych.

### Dlaczego SVR? [^1]

W poprzedniej lekcji poznano ARIMA — bardzo skuteczną liniową metodę statystyczną do prognozowania szeregów czasowych. Jednak w wielu przypadkach dane szeregów czasowych wykazują *nieliniowość*, której nie można odwzorować za pomocą modeli liniowych. W takich przypadkach zdolność SVM do uwzględniania nieliniowości danych w zadaniach regresji sprawia, że SVR dobrze sprawdza się w prognozowaniu szeregów czasowych.

## Ćwiczenie — tworzenie modelu SVR

Pierwsze etapy przygotowania danych są takie same jak w poprzedniej lekcji dotyczącej [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Otwórz [_/roboczy_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) folder w tej lekcji i znajdź plik [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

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

2. Wczytaj dane z `/data/energy.csv` pliku do ramki danych Pandas i przyjrzyj się im:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Wykreśl wszystkie dostępne dane dotyczące energii od stycznia 2012 do grudnia 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![pełne dane](../../../../translated_images/pl/full-data.a82ec9957e580e97.webp)

   Teraz utwórzmy model SVR.

### Utwórz zbiory treningowy i testowy

Dane są już wczytane, więc możesz podzielić je na zbiory treningowy i testowy. Następnie przekształcisz dane, aby utworzyć zbiór oparty na krokach czasowych, który będzie potrzebny dla SVR. Model będzie trenowany na zbiorze treningowym. Po zakończeniu trenowania ocenisz jego dokładność na zbiorze treningowym, testowym, a następnie na całym zbiorze danych, aby sprawdzić ogólną skuteczność. Zbiór testowy powinien obejmować późniejszy okres niż zbiór treningowy, aby model nie uzyskał informacji z przyszłych okresów [^2] (— sytuacja ta jest znana jako *przeuczenie*).

1. Przydziel do zbioru treningowego dwumiesięczny okres od 1 września do 31 października 2014 r. Zbiór testowy będzie obejmował dwa miesiące od 1 listopada do 31 grudnia 2014 r.: [^2]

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



### Przygotuj dane do trenowania

Teraz przygotuj dane do trenowania, filtrując je i skalując. Odfiltruj zbiór danych, aby uwzględnić tylko potrzebne okresy i kolumny, a następnie przeskaluj go, tak aby wartości mieściły się w przedziale od 0 do 1.

1. Przefiltruj oryginalny zbiór danych, uwzględniając tylko wspomniane okresy dla każdego zbioru oraz potrzebną kolumnę „load” i datę: [^2]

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

W przypadku SVR przekształć dane wejściowe do postaci `[batch, timesteps]`. Zmień więc kształt istniejących `train_data` i `test_data` tak, aby dodać nowy wymiar odpowiadający krokom czasowym. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

W tym przykładzie przyjmujemy `timesteps = 5`. Dane wejściowe modelu obejmują więc pierwsze 4 kroki czasowe, a wynikiem będzie wartość z 5. kroku czasowego.

```python
timesteps=5
```

Konwersja danych treningowych do tensora 2D przy użyciu zagnieżdżonej składni listowej:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Konwersja danych testowych do tensora 2D:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Wybór danych wejściowych i wyników ze zbiorów treningowego i testowego:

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

### Implementacja SVR [^1]

Teraz czas zaimplementować SVR. Więcej informacji o tej implementacji znajdziesz w [tej dokumentacji](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). W naszej implementacji wykonamy następujące kroki:

  1. Zdefiniuj model, wywołując `SVR()` i przekazując hiperparametry modelu: kernel, gamma, c oraz epsilon
  2. Przygotuj model do trenowania na danych treningowych, wywołując `fit()` funkcję
  3. Wykonaj predykcje, wywołując `predict()` funkcję

Teraz utwórz model SVR. Używamy tu jądra [RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), a wartości hiperparametrów gamma, C i epsilon ustawiamy odpowiednio na 0.5, 10 i 0.05.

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

Utworzono model SVR! Teraz musimy go ocenić.

### Oceń model [^1]

Na potrzeby oceny najpierw przywrócimy dane do ich pierwotnej skali. Następnie sprawdzimy skuteczność, wykreślając oryginalny i przewidywany szereg czasowy oraz wyświetlając wynik MAPE.

Przywróć pierwotną skalę przewidywanych i oryginalnych wyników:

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

Pobieramy znaczniki czasu ze zbioru danych, aby umieścić je na osi x wykresu. Pamiętaj, że jako dane wejściowe dla pierwszego wyniku używamy pierwszych ```timesteps-1``` wartości, więc znaczniki czasu dla wyników zaczną się po nich.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Wykreśl predykcje dla danych treningowych:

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

Wykreśl predykcje dla danych testowych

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

🏆 Uzyskano bardzo dobry wynik na zbiorze testowym!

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



🏆 Bardzo ładne wykresy, pokazujące model o wysokiej dokładności. Dobra robota!

---

## 🚀Wyzwanie

- Spróbuj zmienić hiperparametry (gamma, C, epsilon) podczas tworzenia modelu i oceń go na danych, aby sprawdzić, który zestaw hiperparametrów daje najlepsze wyniki na danych testowych. Więcej informacji o tych hiperparametrach znajdziesz w dokumencie [tutaj](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel). 
- Spróbuj użyć różnych funkcji jądra dla modelu i przeanalizować ich skuteczność na zbiorze danych. Przydatny dokument znajdziesz [tutaj](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Spróbuj użyć różnych wartości `timesteps` dla modelu, aby określić, jak daleko wstecz ma sięgać przy wykonywaniu predykcji.

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Powtórka i nauka własna

Ta lekcja stanowiła wprowadzenie do zastosowania SVR w prognozowaniu szeregów czasowych. Więcej informacji o SVR znajdziesz na [tym blogu](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Ta [dokumentacja scikit-learn](https://scikit-learn.org/stable/modules/svm.html) zawiera bardziej szczegółowe omówienie SVM ogólnie, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) oraz innych szczegółów implementacji, takich jak różne [funkcje jądra](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) i ich parametry.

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