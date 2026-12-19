# Predikce časových řad pomocí regresoru s podpůrnými vektory

V předchozí lekci jste se naučili používat model ARIMA k predikci časových řad. Nyní se podíváte na model regresoru s podpůrnými vektory, který slouží k predikci spojitých dat.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Úvod

V této lekci se seznámíte s konkrétním způsobem vytváření modelů pomocí [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) pro regresi neboli **SVR: regresor s podpůrnými vektory**. 

### SVR v kontextu časových řad [^1]

Než porozumíte významu SVR při predikci časových řad, seznamte se s několika důležitými pojmy:

- **Regrese:** Technika učení s učitelem, která predikuje spojité hodnoty z dané sady vstupů. Cílem je proložit křivku (nebo přímku) v prostoru příznaků tak, aby měla co nejvíce datových bodů. [Klikněte zde](https://en.wikipedia.org/wiki/Regression_analysis) pro další informace.
- **Metoda podpůrných vektorů (SVM):** Typ modelu strojového učení s učitelem, který se používá ke klasifikaci, regresi a detekci odlehlých hodnot. Model tvoří nadrovina v prostoru příznaků, která při klasifikaci slouží jako hranice a při regresi jako přímka nejlepších hodnot. V SVM se obvykle používá funkce jádra, která transformuje datovou sadu do prostoru s vyšším počtem dimenzí, aby v něm šla snadno oddělit. [Klikněte zde](https://en.wikipedia.org/wiki/Support-vector_machine) pro další informace o SVM.
- **Regresor s podpůrnými vektory (SVR):** Typ SVM, jehož cílem je najít přímku nejlepších hodnot (která je v případě SVM nadrovinou) a prochází co největším počtem datových bodů.

### Proč SVR? [^1]

V minulé lekci jste se seznámili s modelem ARIMA, což je velmi úspěšná lineární statistická metoda pro predikci časových řad. V mnoha případech ale data časových řad vykazují *nelinearitu*, kterou lineární modely nedokážou zachytit. V takových případech je SVR úspěšná při predikci časových řad díky tomu, že SVM dokáže při regresních úlohách zohlednit nelinearitu dat.

## Cvičení – vytvoření modelu SVR

Prvních několik kroků přípravy dat je stejných jako v předchozí lekci o modelu [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Otevřete [_/pracovní_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) složku v této lekci a najděte soubor [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Spusťte notebook a naimportujte potřebné knihovny:  [^2]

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

2. Načtěte data ze souboru `/data/energy.csv` do datového rámce Pandas a prohlédněte si je:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Vykreslete všechna dostupná data o energii od ledna 2012 do prosince 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![úplná data](../../../../translated_images/cs/full-data.a82ec9957e580e97.webp)

   Nyní vytvoříme model SVR.

### Vytvoření trénovací a testovací datové sady

Před vytvořením vstupních oken rozdělte hodinová měření podle času. Trénujte na dřívějších měřeních a testujte na pozdějších. Pokud byste měření před rozdělením náhodně promíchali, model by se mohl učit z dat, která by v době vytvoření predikce ještě patřila do budoucnosti. [^2]

1. K trénování použijte období od 1. listopadu do 29. prosince 2014. Posledních 48 hodin, tedy 30. a 31. prosince, ponechte pro testování: [^2]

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

Nyní připravte data k trénování jejich filtrováním a škálováním. Vyfiltrujte datovou sadu tak, aby obsahovala pouze požadovaná časová období a sloupce, a data škálujte, aby se jejich hodnoty nacházely v intervalu 0 až 1.

1. Vyfiltrujte původní datovou sadu tak, aby pro každou sadu obsahovala pouze výše uvedená časová období a jen potřebný sloupec „load“ spolu s datem: [^2]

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
   
2. Škálujte trénovací data do rozsahu (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Nyní škálujte testovací data: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Vytvoření dat s časovými kroky [^1]

U modelu SVR transformujete vstupní data do tvaru `[batch, timesteps]`. Přetvoříte tedy stávající `train_data` a `test_data` tak, aby vznikla nová dimenze odpovídající časovým krokům. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

V tomto příkladu použijeme `timesteps = 5`. Vstupem modelu jsou tedy data z prvních 4 časových kroků a výstupem budou data z 5. časového kroku.

```python
timesteps=5
```

Převod trénovacích dat na 2D tenzor pomocí vnořeného vytváření seznamu:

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

Nyní je čas implementovat SVR. Další informace o této implementaci najdete v [této dokumentaci](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Při implementaci postupujeme takto:

  1. Definujte model voláním funkce `SVR()` a předejte jí hyperparametry modelu: kernel, gamma, c a epsilon
  2. Připravte model na trénovací data voláním funkce `fit()` funkce
  3. Vytvořte predikce voláním funkce `predict()` funkce

Nyní vytvoříme model SVR. Použijeme [jádro RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)a nastavíme hyperparametry gamma, C a epsilon na hodnoty 0,5, 10 a 0,05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Trénování modelu na trénovacích datech [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Vytvoření predikcí modelu [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` obsahuje proložené hodnoty: predikce pro stejná okna, na kterých se model učil. `y_test_pred` obsahuje 44 samostatných hodinových predikcí s předstihem jedné hodiny. Každá využívá čtyři předchozí **naměřené** hodnoty zatížení, nejde tedy o jedinou predikci na 44 hodin dopředu.

### Vyhodnocení modelu [^1]

Při vyhodnocení nejprve převedeme data zpět na původní škálu. Poté vykreslíme původní a predikovanou časovou řadu, abychom zkontrolovali výkonnost modelu, a také vypíšeme hodnotu MAPE.

Převeďte predikovaný a původní výstup zpět na původní škálu:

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

Z datové sady získáme časová razítka, která zobrazíme na ose x grafu. Všimněte si, že jako vstup pro první výstup používáme prvních ```timesteps-1``` hodnot, takže časová razítka výstupu začínají až za nimi.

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

![predikce pro trénovací data](../../../../translated_images/cs/train-data-predict.3c4ef4e78553104f.webp)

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

![predikce pro testovací data](../../../../translated_images/cs/test-data-predict.8afc47ee7e52874f.webp)

Vypište MAPE pro testovací data

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Dosáhli bychom stejného výsledku, kdybychom jednoduše predikovali nejnovější hodnotu zatížení? Pro každé testovací okno použijte jeho čtvrtou hodnotu zatížení k predikci páté. Porovnejte MAPE této základní metody s MAPE modelu SVR za stejných 44 testovacích hodin a použijte původní jednotky zatížení.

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

![predikce pro úplná data](../../../../translated_images/cs/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Graf celé časové řady pomáhá odhalit období, ve kterých model nezachytil změny zatížení. Jeho MAPE zahrnuje i trénovací data, proto k posouzení toho, jak dobře model predikuje pozdější hodiny, použijte samostatné skóre z testovací sady.

---

## 🚀Výzva

- Chcete-li vyzkoušet různá nastavení, vyhraďte poslední část trénovacího období pro validaci. Model natrénujte na dřívější části a pomocí validačních hodin zvolte gamma, C a epsilon. Testovací období ponechte pro závěrečnou kontrolu po výběru nastavení. [Další informace o těchto hyperparametrech](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Vyzkoušejte pro model různé funkce jádra a zanalyzujte jejich výkonnost na datové sadě. Užitečný dokument najdete [zde](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Vyzkoušejte pro model různé hodnoty parametru `timesteps` určujícího, kolik předchozích kroků má model při predikci zohlednit.

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Opakování a samostudium

Tato lekce představila použití SVR k predikci časových řad. Další informace o SVR najdete v [tomto blogovém příspěvku](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Tato [dokumentace knihovny scikit-learn](https://scikit-learn.org/stable/modules/svm.html) obsahuje podrobnější vysvětlení SVM obecně, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) a také další podrobnosti o implementaci, například o různých [funkcích jádra](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) které lze použít, a jejich parametrech.

## Zadání

[Nový model SVR](assignment.md)



## Poděkování


[^1]: Text, kód a výstup v této části poskytl [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Text, kód a výstup v této části byly převzaty z lekce [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->