# Idősorelemzés támogatott vektoros regresszorral

Az előző leckében megtanultad, hogyan használhatod az ARIMA-modellt idősoros előrejelzések készítésére. Most a támogatott vektoros regresszorral (SVR) ismerkedsz meg, amely folytonos értékek előrejelzésére használt regressziós modell.

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Bevezetés

Ebben a leckében egy konkrét módszert ismerhetsz meg modellek létrehozására a következővel: [**SVM**: **T**ámogató **V**ektor **G**ép](https://en.wikipedia.org/wiki/Support-vector_machine) regresszióhoz, vagyis **SVR: támogatott vektoros regresszor**. 

### Az SVR idősorelemzési alkalmazása [^1]

Mielőtt megértenénk az SVR jelentőségét az idősoros előrejelzésben, tekintsünk át néhány fontos fogalmat:

- **Regresszió:** Felügyelt tanulási módszer, amellyel folytonos értékeket jelezhetünk előre adott bemenetek halmazából. Az eljárás lényege egy görbe illesztése (vagy egyenesé) a jellemzőtérben úgy, hogy az a lehető legtöbb adatpontot tartalmazza. [Kattints ide](https://en.wikipedia.org/wiki/Regression_analysis) további információért.
- **Támogató vektorgép (SVM):** Felügyelt gépi tanulási modell, amelyet osztályozásra, regresszióra és kiugró értékek felismerésére használnak. A modell a jellemzőtérben egy hipersík; osztályozás esetén ez határként működik, regresszió esetén pedig a legjobban illeszkedő egyenesként. Az SVM-ben általában kernelfüggvénnyel alakítják át az adathalmazt egy nagyobb dimenziószámú térbe, ahol az adatok könnyebben szétválaszthatók. [Kattints ide](https://en.wikipedia.org/wiki/Support-vector_machine) ha többet szeretnél megtudni az SVM-ekről.
- **Támogatott vektoros regresszor (SVR):** Az SVM egyik típusa, amely a legjobban illeszkedő egyenest keresi (— az SVM esetében ez egy hipersík —) amely a lehető legtöbb adatpontot tartalmazza.

### Miért az SVR? [^1]

Az előző leckében megismerted az ARIMA-t, amely egy rendkívül hatékony statisztikai lineáris módszer idősoros adatok előrejelzésére. Az idősoros adatok azonban sok esetben *nemlineárisak,*, és lineáris modellekkel nem írhatók le. Ilyen esetekben az SVM azon képessége, hogy a regressziós feladatok során figyelembe veszi az adatok nemlinearitását, eredményessé teszi az SVR-t az idősorok előrejelzésében.

## Gyakorlat – SVR-modell létrehozása

Az adatok előkészítésének első néhány lépése megegyezik az előző, az [ARIMA-ról szóló](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

leckében szereplő lépésekkel. Nyisd meg a lecke [_/munkamappáját,_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) és keresd meg a [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) fájlt.[^2]

1. Futtasd a notebookot, és importáld a szükséges könyvtárakat:  [^2]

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

2. Töltsd be az adatokat a `/data/energy.csv` fájlból egy Pandas-adatkeretbe, majd tekintsd meg:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Ábrázold az összes rendelkezésre álló energiaadatot 2012 januárjától 2014 decemberéig: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![teljes adathalmaz](../../../../translated_images/hu/full-data.a82ec9957e580e97.webp)

   Most hozzuk létre az SVR-modellünket.

### Tanító- és tesztadatkészlet létrehozása

Most, hogy betöltötted az adatokat, szétválaszthatod őket tanító- és tesztkészletre. Ezután alakítsd át az adatokat időlépés-alapú adathalmazzá, amelyre az SVR-hez lesz szükség. A modellt a tanítókészleten tanítod be. A betanítás után kiértékeled a pontosságát a tanító- és tesztkészleten, majd a teljes adathalmazon is, hogy átfogó képet kapj a teljesítményéről. Ügyelj arra, hogy a tesztkészlet a tanítókészletnél későbbi időszakot fedjen le, így a modell nem juthat hozzá a jövőbeli időszakok adataihoz [^2] (ezt a jelenséget *túlillesztésnek*).

1. A 2014. szeptember 1-jétől október 31-ig tartó két hónapos időszakot rendeld a tanítókészlethez. A tesztkészlet a 2014. november 1-jétől december 31-ig tartó két hónapos időszakot foglalja majd magában: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Szemléltesd a különbségeket: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![tanító- és tesztadatok](../../../../translated_images/hu/train-test.ead0cecbfc341921.webp)



### Az adatok előkészítése a tanításhoz

Most a szűrés és az adatok skálázása segítségével elő kell készítened az adatokat a tanításhoz. Szűrd az adathalmazt úgy, hogy csak a szükséges időszakokat és oszlopokat tartalmazza, majd skálázd úgy az adatokat, hogy a 0 és 1 közötti intervallumba kerüljenek.

1. Szűrd az eredeti adathalmazt úgy, hogy csak a fent említett időszakokat és a szükséges „load” oszlopot, valamint a dátumot tartalmazza: [^2]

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
   
2. Skálázd a tanítóadatokat a következő tartományra: (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Most skálázd a tesztadatokat: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Adatok létrehozása időlépésekkel [^1]

Az SVR-hez a bemeneti adatokat a következő alakúra kell átalakítani: `[batch, timesteps]`. Ennek érdekében alakítsd át a meglévő `train_data` és `test_data` adatokat úgy, hogy létrejöjjön egy új dimenzió, amely az időlépésekre utal. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Ebben a példában `timesteps = 5`értéket veszünk. Így a modell bemenete az első 4 időlépés adata, a kimenete pedig az 5. időlépés adata lesz.

```python
timesteps=5
```

A tanítóadatok átalakítása 2D tenzorrá beágyazott listagenerátor-kifejezéssel:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

A tesztadatok átalakítása 2D tenzorrá:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 A bemenetek és kimenetek kiválasztása a tanító- és tesztadatokból:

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

### Az SVR megvalósítása [^1]

Most jöhet az SVR megvalósítása. A megvalósításról további információt találsz a következő oldalon: [ebben a dokumentációban](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). A megvalósításhoz a következő lépéseket követjük:

  1. Definiáld a modellt a következő meghívásával: `SVR()` és add meg a modell hiperparamétereit: kernel, gamma, c és epsilon
  2. Készítsd elő a modellt a tanítóadatokhoz a következő meghívásával: `fit()` függvényt
  3. Készíts előrejelzéseket a következő meghívásával: `predict()` függvényt

Most létrehozunk egy SVR-modellt. Itt az [RBF-kernelt](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)használjuk, a gamma, C és epsilon hiperparamétereket pedig rendre 0,5-re, 10-re és 0,05-re állítjuk.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### A modell betanítása a tanítóadatokon [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Előrejelzések készítése a modellel [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

Létrehoztad az SVR-modellt! Most ki kell értékelnünk.

### A modell kiértékelése [^1]

A kiértékeléshez először visszaalakítjuk az adatokat az eredeti skálára. Ezután a teljesítmény ellenőrzéséhez ábrázoljuk az eredeti és az előrejelzett idősorokat, valamint kiírjuk a MAPE-értéket.

Az előrejelzett és az eredeti kimenet visszaskálázása:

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

#### A modell teljesítményének ellenőrzése a tanító- és tesztadatokon [^1]

Kinyerjük az időbélyegeket az adathalmazból, hogy megjeleníthessük őket az ábra x tengelyén. Ne feledd, hogy az első kimenet bemeneteként az első ```timesteps-1``` értéket használjuk, ezért a kimenet időbélyegei ezután kezdődnek.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

A tanítóadatokra vonatkozó előrejelzések ábrázolása:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![előrejelzés a tanítóadatok alapján](../../../../translated_images/hu/train-data-predict.3c4ef4e78553104f.webp)

A tanítóadatokra vonatkozó MAPE kiírása

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

A tesztadatokra vonatkozó előrejelzések ábrázolása

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![előrejelzés a tesztadatok alapján](../../../../translated_images/hu/test-data-predict.8afc47ee7e52874f.webp)

A tesztadatokra vonatkozó MAPE kiírása

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

🏆 Nagyon jó eredményt értél el a tesztadatkészleten!

### A modell teljesítményének ellenőrzése a teljes adathalmazon [^1]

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

![előrejelzés a teljes adathalmazra](../../../../translated_images/hu/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



🏆 Nagyon szép ábrák, amelyek jó pontosságú modellt mutatnak. Szép munka!!

---

## 🚀Kihívás

- Próbáld módosítani a hiperparamétereket (gamma, C, epsilon) a modell létrehozásakor, majd értékeld ki az adatokat, hogy megtudd, melyik hiperparaméter-kombináció adja a legjobb eredményt a tesztadatokon. Ezekről a hiperparaméterekről további információt a következő dokumentumban találsz: [itt](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel). 
- Próbálj ki különböző kernelfüggvényeket a modellhez, és elemezd a teljesítményüket az adathalmazon. Egy hasznos dokumentumot találsz [itt](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Próbálj különböző értékeket használni a következő paraméterhez: `timesteps` hogy a modell meghatározza, milyen messzire tekintsen vissza az előrejelzéshez.

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Áttekintés és önálló tanulás

Ez a lecke az SVR idősoros előrejelzésben való alkalmazását mutatta be. Az SVR-ről további információt találsz a következő oldalon: [ebben a blogbejegyzésben](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Ez a [scikit-learn dokumentációja](https://scikit-learn.org/stable/modules/svm.html) átfogóbb magyarázatot ad az SVM-ekről általában, [az SVR-ekről](https://scikit-learn.org/stable/modules/svm.html#regression) és egyéb megvalósítási részletekről is, például a különböző [kernelfüggvényekről,](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) valamint a használható függvények paramétereiről.

## Feladat

[Egy új SVR-modell](assignment.md)



## Közreműködők


[^1]: Az ebben a szakaszban szereplő szöveg, kód és kimenet közreműködője: [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Az ebben a szakaszban szereplő szöveg, kód és kimenet forrása: [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->