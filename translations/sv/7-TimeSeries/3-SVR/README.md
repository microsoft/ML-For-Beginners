# Tidsserieprognostisering med supportvektorregressor

I föregående lektion lärde du dig att använda ARIMA-modellen för att göra tidsserieprognoser. Nu ska du titta på modellen Support Vector Regressor, en regressionsmodell som används för att förutsäga kontinuerliga data.

## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Introduktion

I den här lektionen får du lära dig ett särskilt sätt att bygga modeller med [**SVM**: **S**töd **V**ektor **M**askin](https://en.wikipedia.org/wiki/Support-vector_machine) för regression, eller **SVR: supportvektorregressor**. 

### SVR i tidsseriers sammanhang [^1]

Innan du förstår betydelsen av SVR vid tidsserieprognostisering är det här några viktiga begrepp du behöver känna till:

- **Regression:** En övervakad inlärningsteknik för att förutsäga kontinuerliga värden utifrån en given uppsättning indata. Tanken är att anpassa en kurva (eller linje) i funktionsrymden som innehåller så många datapunkter som möjligt. [Klicka här](https://en.wikipedia.org/wiki/Regression_analysis) för mer information.
- **Supportvektormaskin (SVM):** En typ av övervakad maskininlärningsmodell som används för klassificering, regression och detektering av avvikande värden. Modellen är ett hyperplan i funktionsrymden, som vid klassificering fungerar som en gräns och vid regression som den bäst anpassade linjen. I SVM används vanligtvis en kärnfunktion för att transformera datamängden till ett rum med fler dimensioner, så att punkterna enkelt kan separeras. [Klicka här](https://en.wikipedia.org/wiki/Support-vector_machine) för mer information om SVM:er.
- **Supportvektorregressor (SVR):** En typ av SVM som hittar den bäst anpassade linjen (som i SVM är ett hyperplan) som innehåller så många datapunkter som möjligt.

### Varför SVR? [^1]

I föregående lektion lärde du dig om ARIMA, en mycket framgångsrik statistisk linjär metod för att prognostisera tidsseriedata. I många fall uppvisar tidsseriedata dock *icke-linjäritet*, som inte kan modelleras med linjära modeller. I sådana fall gör SVM:s förmåga att hantera icke-linjäritet i data för regressionsuppgifter SVR användbar för tidsserieprognostisering.

## Övning – bygg en SVR-modell

De första stegen i dataförberedelsen är desamma som i föregående lektion om [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Öppna [_/arbets_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) mappen för den här lektionen och leta reda på [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) filen.[^2]

1. Kör notebook-filen och importera de bibliotek som behövs:  [^2]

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

2. Läs in data från `/data/energy.csv` filen till en Pandas-dataram och ta en titt:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Rita upp alla tillgängliga energidata från januari 2012 till december 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![hela datamängden](../../../../translated_images/sv/full-data.a82ec9957e580e97.webp)

   Nu bygger vi vår SVR-modell.

### Skapa tränings- och testdatamängder

Dela upp timavläsningarna efter tid innan du skapar indat fönstren. Träna på de tidigare avläsningarna och testa på de senare. Om avläsningarna blandas innan uppdelningen kan modellen lära sig från datum som fortfarande låg i framtiden när prognosen skulle ha gjorts. [^2]

1. Använd perioden 1 november till 29 december 2014 för träning. Spara de sista 48 timmarna, den 30 och 31 december, för testning: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Visualisera skillnaderna: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![tränings- och testdata](../../../../translated_images/sv/train-test.ead0cecbfc341921.webp)



### Förbered data för träning

Nu behöver du förbereda data för träning genom att filtrera och skala dem. Filtrera datamängden så att den bara innehåller de tidsperioder och kolumner du behöver, och skala den så att data hamnar i intervallet 0–1.

1. Filtrera den ursprungliga datamängden så att den bara innehåller de angivna tidsperioderna för varje uppsättning och den nödvändiga kolumnen 'load' samt datumet: [^2]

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
   
2. Skala träningsdata så att värdena ligger i intervallet (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Skala nu testdata: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Skapa data med tidssteg [^1]

För SVR omformar du indata så att de får formen `[batch, timesteps]`. Du omformar alltså de befintliga `train_data` och `test_data` så att en ny dimension anger tidsstegen. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

I det här exemplet använder vi `timesteps = 5`. Modellens indata är alltså data från de första fyra tidsstegen, och utdata blir data från det femte tidssteget.

```python
timesteps=5
```

Konvertera träningsdata till en 2D-tensor med nästlad listförståelse:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Konvertera testdata till en 2D-tensor:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Välj indata och utdata från tränings- och testdata:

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

### Implementera SVR [^1]

Nu är det dags att implementera SVR. Mer information om implementationen finns i [den här dokumentationen](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Vi följer dessa steg i vår implementation:

  1. Definiera modellen genom att anropa `SVR()` och ange modellens hyperparametrar: kernel, gamma, c och epsilon
  2. Förbered modellen för träningsdata genom att anropa `fit()` funktionen
  3. Gör förutsägelser genom att anropa `predict()` funktionen

Nu skapar vi en SVR-modell. Här använder vi [RBF-kärnan](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), och anger hyperparametrarna gamma, C och epsilon till 0.5, 10 respektive 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Anpassa modellen till träningsdata [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Gör förutsägelser med modellen [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` innehåller anpassade värden: förutsägelser för samma fönster som modellen tränades på. `y_test_pred` innehåller 44 separata prognoser en timme framåt. Var och en använder de fyra föregående **observerade** belastningsvärdena, så det här är inte en enda prognos 44 timmar framåt.

### Utvärdera modellen [^1]

För utvärderingen skalar vi först tillbaka data till den ursprungliga skalan. Sedan ritar vi upp den ursprungliga tidsserien och den förutsagda tidsserien för att kontrollera resultatet, och skriver även ut MAPE-värdet.

Skala de förutsagda värdena och originalvärdena:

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

#### Kontrollera modellens resultat på tränings- och testdata [^1]

Vi hämtar tidsstämplarna från datamängden för att visa dem på x-axeln i diagrammet. Observera att vi använder de första ```timesteps-1``` värdena som indata för den första utdata, så tidsstämplarna för utdata börjar efter det.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Rita upp förutsägelserna för träningsdata:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![förutsägelse för träningsdata](../../../../translated_images/sv/train-data-predict.3c4ef4e78553104f.webp)

Skriv ut MAPE för träningsdata

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Rita upp förutsägelserna för testdata

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![förutsägelse för testdata](../../../../translated_images/sv/test-data-predict.8afc47ee7e52874f.webp)

Skriv ut MAPE för testdata

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Skulle en enkel förutsägelse av den senaste belastningen fungera lika bra? Använd det fjärde belastningsvärdet i varje testfönster för att förutsäga det femte. Jämför den här baslinjens MAPE med SVR-modellens MAPE för samma 44 testtimmar, med belastningens ursprungliga enheter.

### Kontrollera modellens resultat på hela datamängden [^1]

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

![förutsägelse för hela datamängden](../../../../translated_images/sv/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Diagrammet över hela tidsserien hjälper dig att upptäcka perioder då modellen missar förändringar i belastningen. MAPE-värdet omfattar träningsdata, så använd det separata testresultatet för att bedöma hur väl modellen prognostiserade senare timmar.

---

## 🚀Utmaning

- Om du vill prova olika inställningar kan du reservera den sista delen av träningsperioden för validering. Anpassa modellen till den tidigare delen och använd valideringstimmarna för att välja gamma, C och epsilon. Spara testperioden till den slutliga kontrollen när du har valt inställningar. [Läs mer om dessa hyperparametrar](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Prova olika kärnfunktioner i modellen och analysera hur de fungerar på datamängden. Ett användbart dokument finns [här](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Prova att använda olika värden för `timesteps` för att ange hur långt tillbaka modellen ska titta när den gör en förutsägelse.

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Repetition och självstudier

Den här lektionen introducerade hur SVR kan användas för tidsserieprognostisering. Mer information om SVR finns i [det här blogginlägget](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Den här [dokumentationen om scikit-learn](https://scikit-learn.org/stable/modules/svm.html) ger en mer omfattande förklaring av SVM:er i allmänhet, [SVR:er](https://scikit-learn.org/stable/modules/svm.html#regression) och andra implementeringsdetaljer, till exempel de olika [kärnfunktionerna](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) som kan användas och deras parametrar.

## Uppgift

[En ny SVR-modell](assignment.md)



## Erkännanden


[^1]: Texten, koden och resultatet i det här avsnittet har bidragits av [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Texten, koden och resultatet i det här avsnittet har hämtats från [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->