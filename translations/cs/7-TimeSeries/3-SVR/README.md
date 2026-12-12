# Predikce časových řad pomocí regresoru podpůrných vektorů

V předchozí lekci jste se naučili používat model ARIMA k predikci časových řad. Nyní se seznámíte s modelem Support Vector Regressor, který slouží k predikci spojitých dat.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Úvod

V této lekci se seznámíte s konkrétním způsobem vytváření modelů pomocí [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) pro regresi, tedy **SVR: Support Vector Regressor**. 

### SVR v kontextu časových řad [^1]

Než pochopíte význam SVR při predikci časových řad, zde jsou některé důležité pojmy, které byste měli znát:

- **Regrese:** Technika učení s učitelem, která předpovídá spojité hodnoty z dané množiny vstupů. Cílem je proložit křivku (nebo přímku) v prostoru příznaků tak, aby jí procházelo co nejvíce datových bodů. [Klikněte sem](https://en.wikipedia.org/wiki/Regression_analysis) pro další informace.
- **Support Vector Machine (SVM):** Typ modelu strojového učení s učitelem používaný ke klasifikaci, regresi a detekci odlehlých hodnot. Model tvoří nadrovina v prostoru příznaků, která v případě klasifikace slouží jako hranice a v případě regrese jako přímka nejlepšího proložení. V SVM se k transformaci datové sady do prostoru s větším počtem dimenzí obecně používá kernelová funkce, aby bylo možné data snadněji oddělit. [Klikněte sem](https://en.wikipedia.org/wiki/Support-vector_machine) pro další informace o SVM.
- **Support Vector Regressor (SVR):** Typ SVM, který hledá přímku nejlepšího proložení (kterou je v případě SVM nadrovina) procházející co největším počtem datových bodů.

### Proč SVR? [^1]

V minulé lekci jste se seznámili s modelem ARIMA, což je velmi úspěšná statistická lineární metoda pro predikci dat časových řad. V mnoha případech však data časových řad vykazují *nelinearitu*, kterou nelze zachytit lineárními modely. V takových případech umožňuje SVR úspěšně předpovídat časové řady díky schopnosti SVM zohlednit nelinearitu dat při regresních úlohách.

## Cvičení – sestavení modelu SVR

Prvních několik kroků přípravy dat je stejných jako v předchozí lekci o modelu [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Otevřete [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) složku v této lekci a najděte soubor [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Spusťte notebook a importujte potřebné knihovny:  [^2]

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

2. Načtěte data ze `/data/energy.csv` souboru do datového rámce Pandas a prohlédněte si je:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Vykreslete všechna dostupná data o spotřebě energie od ledna 2012 do prosince 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![úplná data](../../../../translated_images/cs/full-data.a82ec9957e580e97.webp)

   Nyní sestavíme model SVR.

### Vytvoření trénovací a testovací datové sady

Data jsou nyní načtená, takže je můžete rozdělit na trénovací a testovací sadu. Poté je upravíte do podoby datové sady založené na časových krocích, kterou bude SVR potřebovat. Model natrénujete na trénovací sadě. Po dokončení trénování vyhodnotíte jeho přesnost na trénovací sadě, testovací sadě a následně na celé datové sadě, abyste zjistili celkovou výkonnost. Testovací sada musí zahrnovat pozdější časové období než trénovací sada, aby model nezískal informace z budoucích časových období [^2] (což je situace známá jako *přeučení*).

1. Vyčleňte pro trénovací sadu dvouměsíční období od 1. září do 31. října 2014. Testovací sada bude zahrnovat dvouměsíční období od 1. listopadu do 31. prosince 2014: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Znázorněte rozdíly: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![trénovací a testovací data](../../../../translated_images/cs/train-test.ead0cecbfc341921.webp)



### Příprava dat k trénování

Nyní je třeba připravit data k trénování pomocí filtrování a škálování. Filtrujte datovou sadu tak, aby obsahovala pouze potřebná časová období a sloupce, a škálujte ji, aby se hodnoty převedly do intervalu 0 až 1.

1. Vyfiltrujte původní datovou sadu tak, aby pro každou sadu obsahovala pouze výše uvedená časová období a jen potřebný sloupec 'load' spolu s datem: [^2]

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
   
2. Naškálujte trénovací data do rozsahu (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Nyní naškálujte testovací data: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Vytvoření dat s časovými kroky [^1]

Pro SVR převedete vstupní data do podoby `[batch, timesteps]`. Poté upravíte existující `train_data` a `test_data` tak, aby vznikla nová dimenze představující časové kroky. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

V tomto příkladu použijeme `timesteps = 5`. Vstupem modelu tedy budou data z prvních 4 časových kroků a výstupem data z 5. časového kroku.

```python
timesteps=5
```

Převod trénovacích dat na 2D tenzor pomocí vnořeného výrazu pro vytváření seznamu:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Převod testovacích dat na 2D tenzor:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Výběr vstupů a výstupů z trénovacích a testovacích dat:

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

### Implementace SVR [^1]

Nyní je čas implementovat SVR. Více informací o této implementaci najdete v [této dokumentaci](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Při implementaci postupujeme takto:

  1. Definujte model voláním `SVR()` a zadáním hyperparametrů modelu: kernel, gamma, c a epsilon
  2. Připravte model na trénovací data voláním `fit()` funkce
  3. Proveďte predikce voláním `predict()` funkce

Nyní vytvoříme model SVR. Použijeme [RBF kernel](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)a nastavíme hyperparametry gamma, C a epsilon postupně na hodnoty 0.5, 10 a 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Natrénování modelu na trénovacích datech [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Provedení predikcí modelem [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

Vytvořili jste model SVR! Nyní ho musíme vyhodnotit.

### Vyhodnocení modelu [^1]

Při vyhodnocení nejprve převedeme data zpět na původní měřítko. Poté zkontrolujeme výkonnost vykreslením původní a predikované časové řady a také vypíšeme hodnotu MAPE.

Převeďte predikované a původní výstupy zpět na původní měřítko:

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

#### Kontrola výkonnosti modelu na trénovacích a testovacích datech [^1]

Z datové sady získáme časové značky, které zobrazíme na ose x grafu. Všimněte si, že jako vstup pro první výstup používáme prvních ```timesteps-1``` hodnot, takže časové značky výstupu začnou až za nimi.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Vykreslete predikce pro trénovací data:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![predikce trénovacích dat](../../../../translated_images/cs/train-data-predict.3c4ef4e78553104f.webp)

Vypište MAPE pro trénovací data

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Vykreslete predikce pro testovací data

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![predikce testovacích dat](../../../../translated_images/cs/test-data-predict.8afc47ee7e52874f.webp)

Vypište MAPE pro testovací data

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

🏆 Na testovací datové sadě máte velmi dobrý výsledek!

### Kontrola výkonnosti modelu na celé datové sadě [^1]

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

![predikce úplných dat](../../../../translated_images/cs/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



🏆 Velmi pěkné grafy ukazují model s dobrou přesností. Dobrá práce!

---

## 🚀Výzva

- Zkuste upravit hyperparametry (gamma, C, epsilon) při vytváření modelu a vyhodnoťte ho na datech, abyste zjistili, která sada hyperparametrů poskytuje nejlepší výsledky na testovacích datech. Více informací o těchto hyperparametrech najdete v dokumentu [zde](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel). 
- Zkuste pro model použít různé kernelové funkce a analyzujte jejich výkonnost na datové sadě. Užitečný dokument najdete [zde](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Zkuste pro model použít různé hodnoty `timesteps` určující, jak daleko do minulosti se model při predikci ohlíží.

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Opakování a samostudium

Tato lekce představila použití SVR při predikci časových řad. Více informací o SVR najdete v [tomto blogovém článku](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Tato [dokumentace ke scikit-learn](https://scikit-learn.org/stable/modules/svm.html) poskytuje podrobnější vysvětlení SVM obecně, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) a také dalších podrobností implementace, například různých [kernelových funkcí](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) které lze použít, a jejich parametrů.

## Zadání

[Nový model SVR](assignment.md)



## Poděkování


[^1]: Text, kód a výstup v této části poskytl [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Text, kód a výstup v této části byly převzaty z [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->