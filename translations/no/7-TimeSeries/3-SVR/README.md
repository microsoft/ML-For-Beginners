# Tidsserieprognoser med støttevektorregresjon

I forrige leksjon lærte du hvordan du bruker ARIMA-modellen til å lage tidsserieprognoser. Nå skal du se nærmere på støttevektorregresjonsmodellen, en regresjonsmodell som brukes til å forutsi kontinuerlige data.

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Innledning

I denne leksjonen skal du utforske en bestemt måte å bygge modeller på med [**SVM**: **S**tøtte **V**ektor **M**askin](https://en.wikipedia.org/wiki/Support-vector_machine) for regresjon, eller **SVR: støttevektorregresjon**. 

### SVR i sammenheng med tidsserier [^1]

Før du forstår hvor viktig SVR er for tidsserieprognoser, er her noen viktige begreper du bør kjenne til:

- **Regresjon:** En overvåket læringsteknikk for å forutsi kontinuerlige verdier ut fra et gitt sett med inndata. Tanken er å tilpasse en kurve (eller linje) i funksjonsrommet som har flest mulig datapunkter. [Klikk her](https://en.wikipedia.org/wiki/Regression_analysis) for mer informasjon.
- **Støttevektormaskin (SVM):** En type overvåket maskinlæringsmodell som brukes til klassifisering, regresjon og deteksjon av uteliggere. Modellen er et hyperplan i funksjonsrommet, som ved klassifisering fungerer som en grense og ved regresjon som den best tilpassede linjen. I SVM brukes det vanligvis en kjernefunksjon til å transformere datasettet til et rom med flere dimensjoner, slik at punktene lettere kan skilles fra hverandre. [Klikk her](https://en.wikipedia.org/wiki/Support-vector_machine) for mer informasjon om SVM-er.
- **Støttevektorregresjon (SVR):** En type SVM som finner linjen som passer best (som i SVM er et hyperplan) som har flest mulig datapunkter.

### Hvorfor SVR? [^1]

I forrige leksjon lærte du om ARIMA, en svært vellykket statistisk lineær metode for å lage prognoser for tidsseriedata. Tidsseriedata er imidlertid ofte *ikke-lineære*, og kan derfor ikke modelleres med lineære modeller. I slike tilfeller gjør SVMs evne til å håndtere ikke-linearitet i data ved regresjonsoppgaver SVR godt egnet til tidsserieprognoser.

## Øvelse – bygg en SVR-modell

De første trinnene i dataforberedelsen er de samme som i forrige leksjon om [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Åpne [_/arbeids_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) mappen i denne leksjonen, og finn [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) filen.[^2]

1. Kjør notatboken og importer de nødvendige bibliotekene:  [^2]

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

2. Last inn dataene fra `/data/energy.csv` filen i en Pandas-dataramme, og ta en titt:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Plott alle tilgjengelige energidata fra januar 2012 til desember 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![hele datasettet](../../../../translated_images/no/full-data.a82ec9957e580e97.webp)

   Nå skal vi bygge SVR-modellen vår.

### Opprett trenings- og testdatasett

Del opp timeavlesningene kronologisk før du oppretter inndatavinduene. Tren på de tidligere avlesningene, og test på de senere. Hvis avlesningene stokkes før delingen, kan modellen lære fra datoer som fortsatt lå i framtiden da prognosen skulle ha blitt laget. [^2]

1. Bruk perioden fra 1. november til og med 29. desember 2014 til trening. Hold av de siste 48 timene, 30. og 31. desember, til testing: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Visualiser forskjellene: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![trenings- og testdata](../../../../translated_images/no/train-test.ead0cecbfc341921.webp)



### Forbered dataene til trening

Nå må du forberede dataene til trening ved å filtrere og skalere dem. Filtrer datasettet slik at det bare inneholder tidsperiodene og kolonnene du trenger, og skaler dataene slik at de ligger i intervallet 0 til 1.

1. Filtrer det opprinnelige datasettet slik at hvert delsett bare inneholder de nevnte tidsperiodene og den nødvendige kolonnen «load», i tillegg til datoen: [^2]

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
   
2. Skaler treningsdataene slik at verdiene ligger i området (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Skaler nå testdataene: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Opprett data med tidssteg [^1]

For SVR transformerer du inndataene til formen `[batch, timesteps]`. Du omformer altså de eksisterende `train_data` og `test_data` slik at det legges til en ny dimensjon som viser til tidsstegene. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

I dette eksemplet bruker vi `timesteps = 5`. Inndataene til modellen blir dermed dataene for de første fire tidsstegene, og utdataene blir dataene for det femte tidssteget.

```python
timesteps=5
```

Konverter treningsdataene til en 2D-tensor ved hjelp av nestede listeuttrykk:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Konverter testdataene til en 2D-tensor:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Velg inndata og utdata fra trenings- og testdataene:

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

### Implementer SVR [^1]

Nå er det på tide å implementere SVR. Du finner mer informasjon om denne implementasjonen i [denne dokumentasjonen](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). I implementasjonen følger vi disse trinnene:

  1. Definer modellen ved å kalle `SVR()` og angi modellens hyperparametere: kernel, gamma, c og epsilon
  2. Klargjør modellen for treningsdataene ved å kalle `fit()` funksjonen
  3. Lag prediksjoner ved å kalle `predict()` funksjonen

Nå oppretter vi en SVR-modell. Her bruker vi [RBF-kjernen](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), og setter hyperparameterne gamma, C og epsilon til henholdsvis 0.5, 10 og 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Tilpass modellen til treningsdataene [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Lag prediksjoner med modellen [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` inneholder tilpassede verdier: prediksjoner for de samme vinduene som modellen lærte fra. `y_test_pred` inneholder 44 separate prognoser én time fram i tid. Hver prognose bruker de fire foregående **observerte** lastverdiene, så dette er ikke én enkelt prognose 44 timer fram i tid.

### Evaluer modellen [^1]

Først skalerer vi dataene tilbake til den opprinnelige skalaen. Deretter vurderer vi ytelsen ved å plotte den opprinnelige tidsserien og den predikerte tidsserien, og skriver også ut MAPE-resultatet.

Skaler de predikerte og opprinnelige utdataene tilbake:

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

#### Kontroller modellens ytelse på trenings- og testdataene [^1]

Vi henter tidsstemplene fra datasettet, slik at de vises på x-aksen i plottet. Merk at vi bruker de første ```timesteps-1``` verdiene som inndata for den første utverdien, så tidsstemplene for utdataene begynner etter disse.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Plott prediksjonene for treningsdataene:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![prediksjon for treningsdata](../../../../translated_images/no/train-data-predict.3c4ef4e78553104f.webp)

Skriv ut MAPE for treningsdataene

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Plott prediksjonene for testdataene

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![prediksjon for testdata](../../../../translated_images/no/test-data-predict.8afc47ee7e52874f.webp)

Skriv ut MAPE for testdataene

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Ville det fungert like bra å bare forutsi den nyeste lastverdien? Bruk den fjerde lastverdien i hvert testvindu til å forutsi den femte. Sammenlign MAPE for denne grunnlinjen med SVR-modellens MAPE for de samme 44 testtimene, målt i de opprinnelige lastenhetene.

### Kontroller modellens ytelse på hele datasettet [^1]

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

![prediksjon for hele datasettet](../../../../translated_images/no/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Plottet for hele tidsserien gjør det lettere å oppdage perioder der modellen ikke fanger opp endringer i lasten. MAPE-en omfatter treningsdata, så bruk den separate testverdien for å vurdere hvor godt modellen forutsa de senere timene.

---

## 🚀Utfordring

- For å prøve ulike innstillinger kan du reservere den siste delen av treningsperioden til validering. Tilpass modellen til den tidligere delen, og bruk valideringstimene til å velge gamma, C og epsilon. Behold testperioden til en avsluttende kontroll etter at du har valgt innstillingene. [Les mer om disse hyperparameterne](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Prøv ulike kjernefunksjoner i modellen, og analyser hvordan de fungerer på datasettet. Du finner et nyttig dokument [her](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Prøv ulike verdier for `timesteps` som modellen kan bruke til å se tilbake når den lager prediksjoner.

## [Quiz etter leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Gjennomgang og selvstudium

Denne leksjonen introduserte bruken av SVR til tidsserieprognoser. Hvis du vil lese mer om SVR, kan du se [dette blogginnlegget](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Denne [dokumentasjonen for scikit-learn](https://scikit-learn.org/stable/modules/svm.html) gir en grundigere forklaring av SVM-er generelt, [SVR-er](https://scikit-learn.org/stable/modules/svm.html#regression) og andre implementasjonsdetaljer, for eksempel de ulike [kjernefunksjonene](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) som kan brukes, og parameterne deres.

## Oppgave

[En ny SVR-modell](assignment.md)



## Bidragsytere


[^1]: Teksten, koden og resultatene i denne delen er laget av [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Teksten, koden og resultatene i denne delen er hentet fra [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->