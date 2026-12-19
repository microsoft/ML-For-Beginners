# Tidsserieprognoser med Support Vector Regressor

I den forrige lektion lærte du at bruge ARIMA-modellen til at lave tidsserieprognoser. Nu skal du se nærmere på Support Vector Regressor-modellen, som er en regressionsmodel, der bruges til at forudsige kontinuerlige data.

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Introduktion

I denne lektion lærer du en bestemt måde at bygge modeller med [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) til regression, eller **SVR: Support Vector Regressor**. 

### SVR i forbindelse med tidsserier [^1]

Før du forstår, hvorfor SVR er vigtig til tidsserieprognoser, er her nogle af de vigtige begreber, du skal kende:

- **Regression:** En overvåget læringsteknik til at forudsige kontinuerlige værdier ud fra et givet sæt input. Idéen er at tilpasse en kurve (eller linje) i egenskabsrummet, som har det maksimale antal datapunkter. [Klik her](https://en.wikipedia.org/wiki/Regression_analysis) for at få flere oplysninger.
- **Support Vector Machine (SVM):** En type overvåget maskinlæringsmodel, der bruges til klassifikation, regression og registrering af afvigende værdier. Modellen er et hyperplan i egenskabsrummet, som i forbindelse med klassifikation fungerer som en grænse og i forbindelse med regression fungerer som den bedst tilpassede linje. I SVM bruges der generelt en kernefunktion til at transformere datasættet til et rum med flere dimensioner, så det nemmere kan adskilles. [Klik her](https://en.wikipedia.org/wiki/Support-vector_machine) for at få flere oplysninger om SVM'er.
- **Support Vector Regressor (SVR):** En type SVM, der finder den bedst tilpassede linje (som i tilfældet med SVM er et hyperplan) der har det maksimale antal datapunkter.

### Hvorfor SVR? [^1]

I den forrige lektion lærte du om ARIMA, som er en meget effektiv statistisk lineær metode til at forudsige tidsseriedata. I mange tilfælde udviser tidsseriedata dog *ikke-linearitet*, som ikke kan modelleres med lineære modeller. I sådanne tilfælde gør SVM's evne til at tage højde for ikke-linearitet i dataene ved regressionsopgaver SVR effektiv til tidsserieprognoser.

## Øvelse – byg en SVR-model

De første trin i dataforberedelsen er de samme som i den forrige lektion om [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Åbn [_/arbejds_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) mappen i denne lektion, og find [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) filen.[^2]

1. Kør notesbogen, og importér de nødvendige biblioteker:  [^2]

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

2. Indlæs dataene fra `/data/energy.csv` filen i en Pandas-dataframe, og tag et kig:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Plot alle tilgængelige energidata fra januar 2012 til december 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![fulde data](../../../../translated_images/da/full-data.a82ec9957e580e97.webp)

   Lad os nu bygge vores SVR-model.

### Opret trænings- og testdatasæt

Opdel timeaflæsningerne efter tid, før du opretter inputvinduerne. Træn på de tidligere aflæsninger, og test på de senere. Hvis du blander rækkefølgen af aflæsningerne før opdelingen, kan modellen komme til at lære ud fra datoer, der stadig lå i fremtiden på det tidspunkt, hvor prognosen skulle være lavet. [^2]

1. Brug perioden fra 1. november til 29. december 2014 til træning. Gem de sidste 48 timer, den 30. og 31. december, til test: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Visualisér forskellene: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![trænings- og testdata](../../../../translated_images/da/train-test.ead0cecbfc341921.webp)



### Forbered dataene til træning

Nu skal du forberede dataene til træning ved at filtrere og skalere dem. Filtrér datasættet, så det kun indeholder de tidsperioder og kolonner, du har brug for, og skalér dataene, så de ligger i intervallet 0,1.

1. Filtrér det oprindelige datasæt, så hvert sæt kun indeholder de førnævnte tidsperioder og den nødvendige kolonne 'load' samt datoen: [^2]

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
   
2. Skalér træningsdataene, så de ligger i intervallet (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Skalér nu testdataene: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Opret data med tidstrin [^1]

For SVR skal du transformere inputdataene, så de får formen `[batch, timesteps]`. Du omformer altså de eksisterende `train_data` og `test_data` så der kommer en ny dimension, som repræsenterer tidstrinnene. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

I dette eksempel tager vi `timesteps = 5`. Modellens input er altså dataene for de første 4 tidstrin, og outputtet er dataene for det 5. tidstrin.

```python
timesteps=5
```

Konvertering af træningsdata til en 2D-tensor ved hjælp af indlejret listeforståelse:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Konvertering af testdata til en 2D-tensor:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Valg af input og output fra trænings- og testdata:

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

### Implementér SVR [^1]

Nu er det tid til at implementere SVR. Du kan læse mere om denne implementering i [denne dokumentation](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). I vores implementering følger vi disse trin:

  1. Definér modellen ved at kalde `SVR()` og angive modellens hyperparametre: kernel, gamma, c og epsilon
  2. Forbered modellen til træningsdataene ved at kalde `fit()` funktionen
  3. Lav forudsigelser ved at kalde `predict()` funktionen

Nu opretter vi en SVR-model. Her bruger vi [RBF-kerne](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), og angiver hyperparametrene gamma, C og epsilon til henholdsvis 0.5, 10 og 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Tilpas modellen til træningsdataene [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Lav modelforudsigelser [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` indeholder tilpassede værdier: forudsigelser for de samme vinduer, som modellen blev trænet på. `y_test_pred` indeholder 44 separate prognoser én time frem. Hver prognose bruger de fire forudgående **observerede** load-værdier, så der er ikke tale om én samlet prognose 44 timer frem.

### Evaluér din model [^1]

Til evalueringen skalerer vi først dataene tilbage til den oprindelige skala. Derefter undersøger vi modellens ydeevne ved at plotte de oprindelige og forudsagte tidsserier og udskrive MAPE-resultatet.

Skalér de forudsagte og oprindelige værdier tilbage:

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

#### Undersøg modellens ydeevne på trænings- og testdata [^1]

Vi henter tidsstemplerne fra datasættet, så de kan vises på plottets x-akse. Bemærk, at vi bruger de første ```timesteps-1``` værdier som input til det første output, så tidsstemplerne for outputtet begynder efter disse værdier.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Plot forudsigelserne for træningsdataene:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![forudsigelser for træningsdata](../../../../translated_images/da/train-data-predict.3c4ef4e78553104f.webp)

Udskriv MAPE for træningsdataene

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Plot forudsigelserne for testdataene

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![forudsigelser for testdata](../../../../translated_images/da/test-data-predict.8afc47ee7e52874f.webp)

Udskriv MAPE for testdataene

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Ville det være lige så godt blot at forudsige den seneste load-værdi? Brug for hvert testvindue dets fjerde load-værdi til at forudsige den femte. Sammenlign denne baselines MAPE med SVR-modellens MAPE for de samme 44 testtimer ved hjælp af de oprindelige load-enheder.

### Undersøg modellens ydeevne på hele datasættet [^1]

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

![forudsigelser for fulde data](../../../../translated_images/da/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Plottet for hele tidsserien hjælper dig med at finde perioder, hvor modellen ikke rammer ændringer i load. Dets MAPE omfatter træningsdata, så brug den separate testscore til at vurdere, hvor godt modellen forudsagde de senere timer.

---

## 🚀Udfordring

- Hvis du vil prøve forskellige indstillinger, kan du reservere den sidste del af træningsperioden til validering. Tilpas modellen til den tidligere del, og brug valideringstimerne til at vælge gamma, C og epsilon. Gem testperioden til den endelige kontrol, når du har valgt indstillingerne. [Læs mere om disse hyperparametre](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Prøv at bruge forskellige kernefunktioner til modellen, og analysér deres ydeevne på datasættet. Du kan finde et nyttigt dokument [her](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Prøv at bruge forskellige værdier for `timesteps` for at bestemme, hvor langt tilbage modellen skal se for at lave en forudsigelse.

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Gennemgang og selvstudium

Formålet med denne lektion var at introducere brugen af SVR til tidsserieprognoser. Du kan læse mere om SVR i [dette blogindlæg](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Denne [dokumentation om scikit-learn](https://scikit-learn.org/stable/modules/svm.html) giver en mere omfattende forklaring af SVM'er generelt, [SVR'er](https://scikit-learn.org/stable/modules/svm.html#regression) og også andre implementeringsdetaljer, såsom de forskellige [kernefunktioner](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) der kan bruges, og deres parametre.

## Opgave

[En ny SVR-model](assignment.md)



## Bidragydere


[^1]: Teksten, koden og outputtet i dette afsnit er bidraget af [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Teksten, koden og outputtet i dette afsnit er hentet fra [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->