# Idősorelemzés Support Vector Regressorral

Az előző leckében megtanultad, hogyan használhatod az ARIMA-modellt idősoros előrejelzések készítésére. Most a Support Vector Regressor modellt vizsgáljuk meg, amely egy folytonos értékek előrejelzésére használt regressziós modell.

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Bevezetés

Ebben a leckében megismered a modellek építésének egy sajátos módját, amely a [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) regresszióhoz használható, vagyis a **SVR: Support Vector Regressor**. 

### Az SVR az idősorelemzésben [^1]

Mielőtt megértenéd az SVR jelentőségét az idősoros előrejelzésben, íme néhány fontos fogalom, amelyet ismerned kell:

- **Regresszió:** Felügyelt tanulási technika folytonos értékek előrejelzésére adott bemenetek alapján. Az alapötlet egy olyan görbe illesztése, (vagy egyenesé,) amely a jellemzőtérben a lehető legtöbb adatpontot fedi le. [Kattints ide](https://en.wikipedia.org/wiki/Regression_analysis) további információért.
- **Support Vector Machine (SVM):** Felügyelt gépi tanulási modellek egyik típusa, amelyet osztályozásra, regresszióra és kiugró értékek észlelésére használnak. A modell a jellemzőtérben egy hipersíkot alkot, amely osztályozás esetén határvonalként, regresszió esetén pedig a legjobban illeszkedő egyenesként működik. Az SVM-ben általában kernelfüggvénnyel alakítják át az adathalmazt egy nagyobb dimenziószámú térbe, ahol az adatok könnyebben szétválaszthatók. [Kattints ide](https://en.wikipedia.org/wiki/Support-vector_machine) az SVM-ekről szóló további információért.
- **Support Vector Regressor (SVR):** Az SVM egyik típusa, amely a legjobban illeszkedő egyenest keresi, (ami az SVM esetében egy hipersík,) amely a lehető legtöbb adatpontot fedi le.

### Miért az SVR? [^1]

Az előző leckében megismerkedtél az ARIMA-val, amely egy nagyon hatékony statisztikai lineáris módszer az idősoradatok előrejelzésére. Az idősoradatok azonban sok esetben *nemlineárisak,*, és a lineáris modellek nem képesek leképezni őket. Ilyen esetekben az SVM azon képessége, hogy a regressziós feladatok során figyelembe veszi az adatok nemlinearitását, sikeressé teszi az SVR-t az idősorok előrejelzésében.

## Gyakorlat – SVR-modell építése

Az adatok előkészítésének első néhány lépése megegyezik az előző lecke lépéseivel, amelyben az [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Nyisd meg a [_/munkamappát_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) ebben a leckében, és keresd meg a [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) fájlt.[^2]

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

2. Töltsd be az adatokat a `/data/energy.csv` fájlból egy Pandas-adatkeretbe, majd tekintsd meg őket:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Ábrázold a 2012. januártól 2014. decemberig rendelkezésre álló összes energiaadatot: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![teljes adathalmaz](../../../../translated_images/hu/full-data.a82ec9957e580e97.webp)

   Most építsük fel az SVR-modellünket.

### Tanító- és tesztadatkészletek létrehozása

A bemeneti ablakok létrehozása előtt időrendben válaszd szét az óránkénti értékeket. A korábbi értékeken tanítsd a modellt, a későbbieken pedig teszteld. Ha a szétválasztás előtt összekevered az értékeket, a modell olyan dátumokból is tanulhat, amelyek az előrejelzés készítésekor még a jövőben voltak. [^2]

1. A tanításhoz használd a 2014. november 1. és december 29. közötti adatokat. Az utolsó 48 órát, december 30-át és 31-ét tartsd meg tesztelésre: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Jelenítsd meg az eltéréseket: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![tanító- és tesztadatok](../../../../translated_images/hu/train-test.ead0cecbfc341921.webp)



### Adatok előkészítése a tanításhoz

Most elő kell készítened az adatokat a tanításhoz szűréssel és skálázással. Szűrd úgy az adathalmazt, hogy csak a szükséges időszakokat és oszlopokat tartalmazza, majd skálázd az adatokat, hogy a 0 és 1 közötti tartományba essenek.

1. Szűrd az eredeti adathalmazt úgy, hogy halmazonként csak a fent említett időszakok és csak a szükséges „load” oszlop, valamint a dátum szerepeljen benne: [^2]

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
   
2. Skálázd a tanítóadatokat a következő tartományba: (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Most skálázd a tesztadatokat: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Adatok létrehozása időlépésekkel [^1]

Az SVR esetében a bemeneti adatokat a következő alakúvá kell átalakítani: `[batch, timesteps]`Ezért alakítsd át a meglévő `train_data` és `test_data` adatokat úgy, hogy egy új dimenzió jelölje az időlépéseket. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Ebben a példában a következőt választjuk: `timesteps = 5`Így a modell bemenete az első 4 időlépés adataiból áll, a kimenet pedig az 5. időlépés adata lesz.

```python
timesteps=5
```

A tanítóadatok átalakítása kétdimenziós tenzorrá beágyazott listagenerálással:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

A tesztadatok átalakítása kétdimenziós tenzorrá:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Bemenetek és kimenetek kiválasztása a tanító- és tesztadatokból:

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

Most jöhet az SVR megvalósítása. A megvalósításról bővebben itt olvashatsz: [ez a dokumentáció](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). A megvalósítás során a következő lépéseket követjük:

  1. Definiáld a modellt a következő meghívásával: `SVR()` és add meg a modell hiperparamétereit: kernel, gamma, c és epsilon
  2. Készítsd elő a modellt a tanítóadatokkal való betanításra a következő meghívásával: `fit()` függvényt
  3. Készíts előrejelzéseket a következő meghívásával: `predict()` függvényt

Most létrehozunk egy SVR-modellt. Itt az alábbiakat használjuk: [RBF-kernelt](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), a gamma, C és epsilon hiperparaméterek értékét pedig rendre 0,5-re, 10-re és 0,05-re állítjuk.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### A modell illesztése a tanítóadatokra [^1]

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

`y_train_pred` illesztett értékeket tartalmaz: előrejelzéseket ugyanazokra az ablakokra, amelyekből a modell tanult. `y_test_pred` 44 különálló, egy órával előre mutató előrejelzést tartalmaz. Mindegyik a négy megelőző **megfigyelt** terhelési értéket használja, tehát ez nem egyetlen, 44 órára szóló előrejelzés.

### A modell kiértékelése [^1]

A kiértékeléshez először visszaskálázzuk az adatokat az eredeti tartományukra. Ezután a teljesítmény ellenőrzéséhez ábrázoljuk az eredeti és az előrejelzett idősorokat, valamint kiírjuk a MAPE értékét.

Skálázd vissza az előrejelzett és az eredeti kimenetet:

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

Az adathalmazból kinyerjük az időbélyegeket, hogy az ábra x tengelyén jeleníthessük meg őket. Vedd figyelembe, hogy az első kimenet bemeneteként az első ```timesteps-1``` értéket használjuk, ezért a kimenet időbélyegei ezután kezdődnek.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Ábrázold a tanítóadatokra készített előrejelzéseket:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![előrejelzés a tanítóadatokon](../../../../translated_images/hu/train-data-predict.3c4ef4e78553104f.webp)

Írd ki a tanítóadatok MAPE-értékét

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Ábrázold a tesztadatokra készített előrejelzéseket

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![előrejelzés a tesztadatokon](../../../../translated_images/hu/test-data-predict.8afc47ee7e52874f.webp)

Írd ki a tesztadatok MAPE-értékét

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Vajon ugyanilyen jól teljesítene, ha egyszerűen a legutóbbi terhelési értéket jósolnánk meg? Minden tesztablak esetében használd a negyedik terhelési értéket az ötödik előrejelzésére. Hasonlítsd össze ennek az alapmodellnek a MAPE-értékét az SVR MAPE-értékével ugyanazon a 44 tesztórán, az eredeti terhelési egységekkel számolva.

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

![előrejelzés a teljes adathalmazon](../../../../translated_images/hu/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



A teljes idősor ábrája segít észrevenni azokat az időszakokat, amikor a modell nem követi a terhelés változásait. A MAPE a tanítóadatokat is tartalmazza, ezért a későbbi órák előrejelzésének megítéléséhez használd külön a tesztpontszámot.

---

## 🚀Kihívás

- Különböző beállítások kipróbálásához tartsd vissza a tanítási időszak utolsó részét validálásra. A korábbi adatokon tanítsd be a modellt, a validációs órák alapján pedig válaszd ki a gamma, C és epsilon értékét. A beállítások kiválasztása után a végső ellenőrzéshez tartsd meg a tesztidőszakot. [Tudj meg többet ezekről a hiperparaméterekről](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Próbálj ki különböző kernelfüggvényeket a modellhez, és elemezd a teljesítményüket az adathalmazon. Egy hasznos dokumentumot [itt](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Próbálj ki különböző értékeket a következőhöz: `timesteps` a modell visszatekintési hosszának beállításához az előrejelzés során.

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Áttekintés és önálló tanulás

Ez a lecke az SVR idősoros előrejelzésben való alkalmazását mutatta be. Az SVR-ről bővebben itt olvashatsz: [ez a blogbejegyzés](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Ez a [scikit-learn dokumentációja](https://scikit-learn.org/stable/modules/svm.html) átfogóbb magyarázatot ad az SVM-ekről általában, [az SVR-ekről](https://scikit-learn.org/stable/modules/svm.html#regression) és további megvalósítási részletekről is, például a különböző [kernelfüggvényekről](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) és azok paramétereiről.

## Feladat

[Egy új SVR-modell](assignment.md)



## Köszönetnyilvánítás


[^1]: Az ebben a részben szereplő szöveget, kódot és kimenetet közreműködőként készítette: [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Az ebben a részben szereplő szöveg, kód és kimenet forrása: [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->