# Laiko eilučių prognozavimas naudojant atraminių vektorių regresorių

Praeitoje pamokoje išmokote naudoti ARIMA modelį laiko eilutėms prognozuoti. Dabar susipažinsite su atraminių vektorių regresoriaus modeliu, kuris naudojamas tolydiesiems duomenims prognozuoti.

## [Testas prieš paskaitą](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Įvadas

Šioje pamokoje sužinosite, kaip kurti modelius naudojant [**SVM**: **A**traminių **v**ektorių **m**ašiną](https://en.wikipedia.org/wiki/Support-vector_machine) regresijai, arba **SVR: atraminių vektorių regresorių**. 

### SVR laiko eilučių kontekste [^1]

Prieš suprasdami SVR svarbą prognozuojant laiko eilutes, susipažinkite su keliomis svarbiomis sąvokomis:

- **Regresija:** Prižiūrimo mokymosi metodas, skirtas tolydžiosioms reikšmėms prognozuoti pagal pateiktą įvesčių rinkinį. Idėja – pritaikyti kreivę (arba tiesę) požymių erdvėje taip, kad ji eitų per kuo daugiau duomenų taškų. [Spustelėkite čia](https://en.wikipedia.org/wiki/Regression_analysis) jei norite sužinoti daugiau.
- **Atraminių vektorių mašina (SVM):** Prižiūrimo mašininio mokymosi modelio tipas, naudojamas klasifikavimui, regresijai ir išskirčių aptikimui. Šis modelis požymių erdvėje yra hiperplokštuma: klasifikavimo atveju ji veikia kaip riba, o regresijos atveju – kaip geriausiai duomenis atitinkanti tiesė. SVM modelyje duomenų rinkiniui transformuoti į didesnio matmenų skaičiaus erdvę paprastai naudojama branduolio funkcija, kad duomenis būtų lengviau atskirti. [Spustelėkite čia](https://en.wikipedia.org/wiki/Support-vector_machine) jei norite sužinoti daugiau apie SVM.
- **Atraminių vektorių regresorius (SVR):** SVM tipas, kuriuo nustatoma geriausiai duomenis atitinkanti tiesė (kuri SVM atveju yra hiperplokštuma) ir eina per kuo daugiau duomenų taškų.

### Kodėl SVR? [^1]

Praeitoje pamokoje sužinojote apie ARIMA – labai sėkmingą statistinį tiesinį metodą laiko eilutėms prognozuoti. Tačiau dažnai laiko eilučių duomenys pasižymi *netiesiškumu*, kurio tiesiniai modeliai negali perteikti. Tokiais atvejais SVM gebėjimas atsižvelgti į duomenų netiesiškumą atliekant regresijos užduotis lemia SVR sėkmę prognozuojant laiko eilutes.

## Praktinė užduotis – sukurti SVR modelį

Pirmieji duomenų paruošimo žingsniai tokie patys kaip ankstesnėje pamokoje apie [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Atidarykite šios pamokos [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) aplanką ir raskite [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) failą.[^2]

1. Paleiskite užrašinę ir importuokite reikiamas bibliotekas:  [^2]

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

2. Įkelkite duomenis iš `/data/energy.csv` failo į Pandas duomenų rėmelį ir peržiūrėkite juos:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Pavaizduokite visus turimus energijos duomenis nuo 2012 m. sausio iki 2014 m. gruodžio: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![visus duomenis](../../../../translated_images/lt/full-data.a82ec9957e580e97.webp)

   Dabar sukurkime SVR modelį.

### Sukurkite mokymo ir testavimo duomenų rinkinius

Prieš kurdami įvesties langus, suskaidykite valandinius rodmenis pagal laiką. Mokykite modelį su ankstesniais rodmenimis, o testuokite su vėlesniais. Jei prieš skaidymą rodmenys būtų sumaišyti, modelis galėtų mokytis iš datų, kurios prognozės sudarymo metu dar būtų buvusios ateityje. [^2]

1. Mokymui naudokite laikotarpį nuo 2014 m. lapkričio 1 d. iki gruodžio 29 d. Paskutines 48 valandas – gruodžio 30 ir 31 d. – palikite testavimui: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Pavaizduokite skirtumus: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![mokymo ir testavimo duomenys](../../../../translated_images/lt/train-test.ead0cecbfc341921.webp)



### Paruoškite duomenis mokymui

Dabar turite paruošti duomenis mokymui, juos filtruodami ir normalizuodami. Išfiltruokite duomenų rinkinį, kad liktų tik reikiami laikotarpiai ir stulpeliai, o duomenis normalizuokite, kad jų reikšmės patektų į intervalą nuo 0 iki 1.

1. Išfiltruokite pradinį duomenų rinkinį: palikite tik anksčiau nurodytus kiekvieno rinkinio laikotarpius ir reikiamą stulpelį „load“ bei datą: [^2]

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
   
2. Normalizuokite mokymo duomenis, kad jų reikšmės patektų į intervalą (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Dabar normalizuokite testavimo duomenis: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Sukurkite duomenis su laiko žingsniais [^1]

Naudojant SVR, įvesties duomenys transformuojami į tokią formą `[batch, timesteps]`. Taigi, pertvarkykite esamus `train_data` ir `test_data` taip, kad atsirastų naujas matmuo, nurodantis laiko žingsnius. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Šiame pavyzdyje pasirenkame `timesteps = 5`. Taigi, modelio įvestis yra pirmųjų 4 laiko žingsnių duomenys, o išvestis – 5-ojo laiko žingsnio duomenys.

```python
timesteps=5
```

Mokymo duomenų konvertavimas į 2D tenzorių naudojant įdėtą sąrašo generavimo išraišką:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Testavimo duomenų konvertavimas į 2D tenzorių:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Įvesčių ir išvesčių parinkimas iš mokymo ir testavimo duomenų:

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

### Įgyvendinkite SVR [^1]

Dabar metas įgyvendinti SVR. Daugiau apie šį įgyvendinimą galite sužinoti perskaitę [šį dokumentą](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Įgyvendindami atliekame šiuos veiksmus:

  1. Apibrėžkite modelį iškviesdami `SVR()` ir nurodydami modelio hiperparametrus: branduolį, gama, c ir epsilon
  2. Paruoškite modelį mokymo duomenims iškviesdami `fit()` funkciją
  3. Atlikite prognozes iškviesdami `predict()` funkciją

Dabar sukursime SVR modelį. Čia naudojame [RBF branduolį](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), o hiperparametrų gama, C ir epsilon reikšmės atitinkamai yra 0,5, 10 ir 0,05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Pritaikykite modelį mokymo duomenims [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Atlikite modelio prognozes [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` yra pritaikytos reikšmės: prognozės tiems patiems langams, iš kurių modelis mokėsi. `y_test_pred` yra 44 atskiros vienos valandos į priekį prognozės. Kiekvienai naudojamos keturios ankstesnės **stebėtos** apkrovos reikšmės, taigi tai nėra viena 44 valandų prognozė.

### Įvertinkite modelį [^1]

Pirmiausia, vertindami modelį, grąžinsime duomenis į pradinę skalę. Tada veikimui įvertinti nubraižysime pradines ir prognozuotas laiko eilutes bei išvesime MAPE rezultatą.

Grąžinkite prognozuotas ir pradines išvesties reikšmes į pradinę skalę:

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

#### Patikrinkite modelio veikimą su mokymo ir testavimo duomenimis [^1]

Iš duomenų rinkinio paimame laiko žymas, kurios bus naudojamos grafiko x ašyje. Atkreipkite dėmesį, kad pirmosios išvesties įvestimi naudojame pirmąsias ```timesteps-1``` reikšmes, todėl išvesties laiko žymos prasidės vėliau.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Nubraižykite mokymo duomenų prognozes:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![mokymo duomenų prognozė](../../../../translated_images/lt/train-data-predict.3c4ef4e78553104f.webp)

Išveskite mokymo duomenų MAPE

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Nubraižykite testavimo duomenų prognozes

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![testavimo duomenų prognozė](../../../../translated_images/lt/test-data-predict.8afc47ee7e52874f.webp)

Išveskite testavimo duomenų MAPE

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Ar nebūtų taip pat gerai tiesiog prognozuoti naujausią apkrovos reikšmę? Kiekvienam testavimo langui penktąją reikšmę prognozuokite pagal ketvirtąją. Palyginkite šio bazinio modelio MAPE su SVR MAPE toms pačioms 44 testavimo valandoms, naudodami pradines apkrovos matavimo vienetų reikšmes.

### Patikrinkite modelio veikimą su visu duomenų rinkiniu [^1]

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

![viso duomenų rinkinio prognozė](../../../../translated_images/lt/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Visos laiko eilutės grafikas padeda pastebėti laikotarpius, kai modelis nepagauna apkrovos pokyčių. Jo MAPE apima ir mokymo duomenis, todėl spręsdami, kaip gerai modelis prognozavo vėlesnes valandas, remkitės atskiru testavimo rezultatu.

---

## 🚀Iššūkis

- Norėdami išbandyti skirtingus parametrus, mokymo laikotarpio pabaigoje atidėkite dalį duomenų validavimui. Mokykite modelį su ankstesne dalimi, o validavimo valandas naudokite gama, C ir epsilon reikšmėms parinkti. Pasirinkę parametrus, galutiniam įvertinimui naudokite testavimo laikotarpį. [Sužinokite daugiau apie šiuos hiperparametrus](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Išbandykite modelį su skirtingomis branduolio funkcijomis ir išanalizuokite jo veikimą su duomenų rinkiniu. Naudingą dokumentą rasite [čia](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Pabandykite naudoti skirtingas reikšmes parametrui `timesteps` nurodančiam, kiek ankstesnių laiko žingsnių modelis turėtų peržiūrėti prieš prognozuodamas.

## [Testas po paskaitos](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Apžvalga ir savarankiškas mokymasis

Šioje pamokoje pristatytas SVR taikymas laiko eilutėms prognozuoti. Daugiau apie SVR galite sužinoti perskaitę [šį tinklaraščio įrašą](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Šiame [scikit-learn dokumente](https://scikit-learn.org/stable/modules/svm.html) išsamiau paaiškinamos SVM apskritai, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) ir kitos įgyvendinimo detalės, pavyzdžiui, įvairios [branduolio funkcijos](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) bei jų parametrai.

## Užduotis

[Naujas SVR modelis](assignment.md)



## Padėkos


[^1]: Šio skyriaus tekstą, kodą ir rezultatus pateikė [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Šio skyriaus tekstas, kodas ir rezultatai paimti iš [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->