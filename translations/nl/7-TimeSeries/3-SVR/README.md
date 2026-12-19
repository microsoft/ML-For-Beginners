# Tijdreeksvoorspelling met supportvectorregressie

In de vorige les heb je geleerd hoe je het ARIMA-model kunt gebruiken om tijdreeksvoorspellingen te maken. Nu ga je kijken naar het Support Vector Regressor-model, een regressiemodel dat wordt gebruikt om continue gegevens te voorspellen.

## [Quiz vóór de les](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Inleiding

In deze les ontdek je een specifieke manier om modellen te bouwen met [**SVM**: **O**ndersteunings **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) voor regressie, of **SVR: Support Vector Regressor**. 

### SVR in de context van tijdreeksen [^1]

Voordat je het belang van SVR bij tijdreeksvoorspellingen begrijpt, zijn hier enkele belangrijke concepten die je moet kennen:

- **Regressie:** Een techniek voor supervised learning om continue waarden te voorspellen op basis van een gegeven verzameling invoerwaarden. Het idee is om een curve te fitten (of een lijn) in de kenmerkruimte die het maximale aantal datapunten bevat. [Klik hier](https://en.wikipedia.org/wiki/Regression_analysis) voor meer informatie.
- **Support Vector Machine (SVM):** Een type model voor supervised machine learning dat wordt gebruikt voor classificatie, regressie en detectie van uitschieters. Het model is een hypervlak in de kenmerkruimte, dat bij classificatie als grens fungeert en bij regressie als best passende lijn. Bij SVM wordt doorgaans een kernel functie gebruikt om de dataset om te zetten naar een ruimte met meer dimensies, zodat de gegevens eenvoudig van elkaar kunnen worden gescheiden. [Klik hier](https://en.wikipedia.org/wiki/Support-vector_machine) voor meer informatie over SVM's.
- **Support Vector Regressor (SVR):** Een type SVM waarmee de best passende lijn wordt bepaald (die in het geval van SVM een hypervlak is) dat het maximale aantal datapunten bevat.

### Waarom SVR? [^1]

In de vorige les heb je geleerd over ARIMA, een zeer succesvolle lineaire statistische methode om tijdreeksgegevens te voorspellen. In veel gevallen bevatten tijdreeksgegevens echter *niet-lineariteit*, die niet door lineaire modellen kan worden weergegeven. In zulke gevallen maakt het vermogen van SVM om rekening te houden met niet-lineariteit in de gegevens bij regressietaken SVR geschikt voor tijdreeksvoorspellingen.

## Oefening - een SVR-model bouwen

De eerste stappen voor gegevensvoorbereiding zijn hetzelfde als in de vorige les over [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Open de [_/werk_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) map van deze les en zoek het [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) bestand.[^2]

1. Voer het notebook uit en importeer de benodigde bibliotheken:  [^2]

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

2. Laad de gegevens uit het `/data/energy.csv` bestand in een Pandas-dataframe en bekijk ze:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Plot alle beschikbare energiegegevens van januari 2012 tot en met december 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![volledige gegevens](../../../../translated_images/nl/full-data.a82ec9957e580e97.webp)

   Laten we nu ons SVR-model bouwen.

### Maak trainings- en testdatasets

Splits de uurlijkse metingen op basis van tijd voordat je de invoervensters maakt. Train met de eerdere metingen en test met de latere. Als je de metingen vóór het splitsen door elkaar husselt, kan het model leren van datums die op het moment van voorspellen nog in de toekomst lagen. [^2]

1. Gebruik 1 november tot en met 29 december 2014 voor de training. Houd de laatste 48 uur, 30 en 31 december, apart voor de test: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Visualiseer de verschillen: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![trainings- en testgegevens](../../../../translated_images/nl/train-test.ead0cecbfc341921.webp)



### Bereid de gegevens voor op training

Nu moet je de gegevens voorbereiden op de training door ze te filteren en te schalen. Filter je dataset zodat deze alleen de benodigde perioden en kolommen bevat, en schaal de gegevens zodat ze binnen het interval 0,1 vallen.

1. Filter de oorspronkelijke dataset zodat deze voor elke set alleen de eerder genoemde perioden en de benodigde kolom 'load' plus de datum bevat: [^2]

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
   
2. Schaal de trainingsgegevens zodat ze binnen het bereik vallen (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Schaal nu de testgegevens: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Gegevens maken met tijdstappen [^1]

Voor de SVR transformeer je de invoergegevens zodat ze de vorm hebben `[batch, timesteps]`. Je hervormt dus de bestaande `train_data` en `test_data` zodat er een nieuwe dimensie ontstaat die verwijst naar de tijdstappen. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Voor dit voorbeeld nemen we `timesteps = 5`. De invoer voor het model bestaat dus uit de gegevens van de eerste 4 tijdstappen en de uitvoer is de gegevens van de 5e tijdstap.

```python
timesteps=5
```

Trainingsgegevens omzetten naar een 2D-tensor met behulp van geneste list comprehension:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Testgegevens omzetten naar een 2D-tensor:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Invoer en uitvoer selecteren uit de trainings- en testgegevens:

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

### SVR implementeren [^1]

Nu is het tijd om SVR te implementeren. Raadpleeg voor meer informatie over deze implementatie [deze documentatie](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Voor onze implementatie volgen we deze stappen:

  1. Definieer het model door `SVR()` aan te roepen en de hyperparameters van het model mee te geven: kernel, gamma, c en epsilon
  2. Bereid het model voor op de trainingsgegevens door de `fit()` functie aan te roepen
  3. Doe voorspellingen door de `predict()` functie aan te roepen

We maken nu een SVR-model. Hierbij gebruiken we de [RBF-kernel](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)en stellen we de hyperparameters gamma, C en epsilon in op respectievelijk 0,5, 10 en 0,05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Fit het model op de trainingsgegevens [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Doe voorspellingen met het model [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` bevat gefitte waarden: voorspellingen voor dezelfde vensters waarmee het model is getraind. `y_test_pred` bevat 44 afzonderlijke voorspellingen voor één uur vooruit. Elke voorspelling gebruikt de vier voorafgaande **waargenomen** belastingswaarden; dit is dus geen enkele voorspelling voor 44 uur vooruit.

### Evalueer je model [^1]

Voor de evaluatie schalen we de gegevens eerst terug naar de oorspronkelijke schaal. Vervolgens plotten we de oorspronkelijke en voorspelde tijdreeksen om de prestaties te controleren, en geven we ook de MAPE-resultaten weer.

Schaal de voorspelde en oorspronkelijke uitvoer terug:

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

#### Controleer de modelprestaties op de trainings- en testgegevens [^1]

We halen de tijdstempels uit de dataset om ze op de x-as van onze plot weer te geven. Let op: we gebruiken de eerste ```timesteps-1``` waarden als invoer voor de eerste uitvoer, dus de tijdstempels voor de uitvoer beginnen daarna.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Plot de voorspellingen voor de trainingsgegevens:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![voorspelling van trainingsgegevens](../../../../translated_images/nl/train-data-predict.3c4ef4e78553104f.webp)

Geef de MAPE voor de trainingsgegevens weer

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Plot de voorspellingen voor de testgegevens

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![voorspelling van testgegevens](../../../../translated_images/nl/test-data-predict.8afc47ee7e52874f.webp)

Geef de MAPE voor de testgegevens weer

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Zou je even goede resultaten krijgen door simpelweg de meest recente belasting te voorspellen? Gebruik voor elk testvenster de vierde belastingswaarde om de vijfde te voorspellen. Vergelijk de MAPE van deze baseline met die van de SVR voor dezelfde 44 testuren, in de oorspronkelijke eenheden van de belasting.

### Controleer de modelprestaties op de volledige dataset [^1]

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

![voorspelling van volledige gegevens](../../../../translated_images/nl/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Met de plot van de volledige tijdreeks kun je perioden herkennen waarin het model veranderingen in de belasting mist. De MAPE omvat trainingsgegevens, dus gebruik de afzonderlijke testscore om te beoordelen hoe goed het model latere uren heeft voorspeld.

---

## 🚀Uitdaging

- Reserveer het laatste deel van de trainingsperiode voor validatie om verschillende instellingen uit te proberen. Fit het model op het eerdere deel en gebruik de validatie-uren om gamma, C en epsilon te kiezen. Houd de testperiode apart voor een laatste controle nadat je de instellingen hebt gekozen. [Lees meer over deze hyperparameters](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Probeer verschillende kernelfuncties voor het model en analyseer hun prestaties op de dataset. Je vindt [hier](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Probeer verschillende waarden voor `timesteps` om in te stellen hoeveel stappen het model terugkijkt bij het voorspellen.

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Herhaling en zelfstudie

Deze les introduceerde de toepassing van SVR voor tijdreeksvoorspellingen. Raadpleeg voor meer informatie over SVR [deze blog](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Deze [documentatie over scikit-learn](https://scikit-learn.org/stable/modules/svm.html) geeft een uitgebreidere uitleg over SVM's in het algemeen, [SVR's](https://scikit-learn.org/stable/modules/svm.html#regression) en ook andere implementatiedetails, zoals de verschillende [kernelfuncties](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) die kunnen worden gebruikt, en hun parameters.

## Opdracht

[Een nieuw SVR-model](assignment.md)



## Dankbetuigingen


[^1]: De tekst, code en uitvoer in dit gedeelte zijn aangeleverd door [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: De tekst, code en uitvoer in dit gedeelte zijn overgenomen uit [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->