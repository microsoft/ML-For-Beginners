# Prognoza seriilor temporale cu un regresor cu vectori de suport

În lecția anterioară, ați învățat cum să utilizați modelul ARIMA pentru a face predicții ale seriilor temporale. Acum veți analiza modelul Support Vector Regressor, un model de regresie utilizat pentru a prezice date continue.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Introducere

În această lecție, veți descoperi o modalitate specifică de a construi modele cu [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) pentru regresie, sau **SVR: regresor cu vectori de suport**. 

### SVR în contextul seriilor temporale [^1]

Înainte de a înțelege importanța SVR în predicția seriilor temporale, iată câteva concepte importante pe care trebuie să le cunoașteți:

- **Regresie:** Tehnică de învățare supravegheată pentru a prezice valori continue dintr-un set dat de date de intrare. Ideea este de a ajusta o curbă (sau o dreaptă) în spațiul caracteristicilor, care să cuprindă numărul maxim de puncte de date. [Faceți clic aici](https://en.wikipedia.org/wiki/Regression_analysis) pentru mai multe informații.
- **Mașină cu vectori de suport (SVM):** Un tip de model de învățare automată supravegheată utilizat pentru clasificare, regresie și detectarea valorilor aberante. Modelul este un hiperplan în spațiul caracteristicilor, care, în cazul clasificării, acționează ca o frontieră, iar în cazul regresiei, ca dreapta care se potrivește cel mai bine datelor. În SVM, o funcție kernel este utilizată în general pentru a transforma setul de date într-un spațiu cu mai multe dimensiuni, astfel încât datele să poată fi separate mai ușor. [Faceți clic aici](https://en.wikipedia.org/wiki/Support-vector_machine) pentru mai multe informații despre SVM.
- **Regresor cu vectori de suport (SVR):** Un tip de SVM utilizat pentru a găsi dreapta care se potrivește cel mai bine datelor (care, în cazul SVM, este un hiperplan) și care cuprinde numărul maxim de puncte de date.

### De ce SVR? [^1]

În lecția anterioară ați învățat despre ARIMA, o metodă statistică liniară foarte eficientă pentru prognoza datelor din serii temporale. Totuși, în multe cazuri, datele din seriile temporale prezintă *neliniaritate*, care nu poate fi reprezentată prin modele liniare. În astfel de cazuri, capacitatea SVM de a ține cont de neliniaritatea datelor în sarcinile de regresie face ca SVR să fie eficient în prognoza seriilor temporale.

## Exercițiu - construiți un model SVR

Primii pași pentru pregătirea datelor sunt aceiași ca în lecția anterioară despre [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Deschideți folderul [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) din această lecție și găsiți fișierul [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Rulați notebookul și importați bibliotecile necesare:  [^2]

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

2. Încărcați datele din fișierul `/data/energy.csv` într-un DataFrame Pandas și examinați-le:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Reprezentați grafic toate datele disponibile despre consumul de energie din ianuarie 2012 până în decembrie 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![toate datele](../../../../translated_images/ro/full-data.a82ec9957e580e97.webp)

   Acum, să construim modelul SVR.

### Creați seturile de date de antrenare și de testare

Împărțiți cronologic citirile orare înainte de a crea ferestrele de intrare. Antrenați modelul pe citirile mai vechi și testați-l pe cele mai recente. Amestecarea citirilor înainte de împărțire ar putea permite modelului să învețe din date care s-ar fi aflat încă în viitor în momentul realizării unei prognoze. [^2]

1. Utilizați perioada 1 noiembrie–29 decembrie 2014 pentru antrenare. Păstrați ultimele 48 de ore, din 30 și 31 decembrie, pentru testare: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Vizualizați diferențele: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![date de antrenare și de testare](../../../../translated_images/ro/train-test.ead0cecbfc341921.webp)



### Pregătiți datele pentru antrenare

Acum trebuie să pregătiți datele pentru antrenare prin filtrarea și scalarea lor. Filtrați setul de date astfel încât să includă doar perioadele și coloanele necesare și scalați-l pentru a vă asigura că datele sunt proiectate în intervalul 0,1.

1. Filtrați setul de date original astfel încât fiecare set să includă doar perioadele menționate anterior și numai coloana necesară 'load', plus data: [^2]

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
   
2. Scalați datele de antrenare astfel încât să se încadreze în intervalul (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Acum scalați datele de testare: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Creați date cu pași temporali [^1]

Pentru SVR, transformați datele de intrare astfel încât să aibă forma `[batch, timesteps]`. Astfel, modificați forma datelor existente `train_data` și `test_data` astfel încât să existe o nouă dimensiune care se referă la pașii temporali. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Pentru acest exemplu, luăm `timesteps = 5`. Astfel, datele de intrare ale modelului sunt datele pentru primii 4 pași temporali, iar rezultatul va fi reprezentat de datele pentru al 5-lea pas temporal.

```python
timesteps=5
```

Conversia datelor de antrenare într-un tensor 2D folosind comprehensiuni de liste imbricate:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Conversia datelor de testare într-un tensor 2D:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Selectarea datelor de intrare și de ieșire din seturile de antrenare și de testare:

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

### Implementați SVR [^1]

Acum este momentul să implementați SVR. Pentru a afla mai multe despre această implementare, puteți consulta [această documentație](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Pentru implementarea noastră, urmăm acești pași:

  1. Definiți modelul apelând `SVR()` și transmițând hiperparametrii modelului: kernel, gamma, c și epsilon
  2. Pregătiți modelul pentru datele de antrenare apelând funcția `fit()` corespunzătoare
  3. Faceți predicții apelând funcția `predict()` corespunzătoare

Acum creăm un model SVR. Aici folosim [kernelul RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)și setăm hiperparametrii gamma, C și epsilon la 0.5, 10 și, respectiv, 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Antrenați modelul pe datele de antrenare [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Faceți predicții cu modelul [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` conține valorile ajustate: predicții pentru aceleași ferestre din care a învățat modelul. `y_test_pred` conține 44 de prognoze separate, fiecare pentru o oră în avans. Fiecare folosește cele patru valori precedente ale consumului **observat** astfel că nu este vorba despre o singură prognoză pe 44 de ore.

### Evaluați modelul [^1]

Pentru evaluare, mai întâi vom readuce datele la scara inițială. Apoi, pentru a verifica performanța, vom reprezenta grafic seriile temporale originale și prezise și vom afișa rezultatul MAPE.

Readuceți la scara inițială valorile de ieșire prezise și originale:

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

#### Verificați performanța modelului pe datele de antrenare și de testare [^1]

Extragem marcajele temporale din setul de date pentru a le afișa pe axa x a graficului. Rețineți că folosim primele ```timesteps-1``` valori ca date de intrare pentru primul rezultat, astfel încât marcajele temporale pentru rezultate vor începe după acestea.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Reprezentați grafic predicțiile pentru datele de antrenare:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![predicția pentru datele de antrenare](../../../../translated_images/ro/train-data-predict.3c4ef4e78553104f.webp)

Afișați MAPE pentru datele de antrenare

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Reprezentați grafic predicțiile pentru datele de testare

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![predicția pentru datele de testare](../../../../translated_images/ro/test-data-predict.8afc47ee7e52874f.webp)

Afișați MAPE pentru datele de testare

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Ar da rezultate la fel de bune simpla folosire a celei mai recente valori a consumului ca predicție? Pentru fiecare fereastră de testare, folosiți a patra valoare a consumului pentru a o prezice pe a cincea. Comparați MAPE pentru această metodă de referință cu MAPE pentru SVR pe aceleași 44 de ore de testare, folosind unitățile originale ale consumului.

### Verificați performanța modelului pe întregul set de date [^1]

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

![predicția pentru toate datele](../../../../translated_images/ro/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Graficul întregii serii vă ajută să identificați perioadele în care modelul nu surprinde schimbările de consum. MAPE pentru întreaga serie include datele de antrenare, așa că folosiți scorul separat de testare pentru a evalua cât de bine a prognozat modelul orele ulterioare.

---

## 🚀Provocare

- Pentru a încerca diferite setări, rezervați ultima parte a perioadei de antrenare pentru validare. Antrenați modelul pe partea anterioară și folosiți orele de validare pentru a alege gamma, C și epsilon. Păstrați perioada de testare pentru o verificare finală după alegerea setărilor. [Aflați mai multe despre acești hiperparametri](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Încercați să utilizați diferite funcții kernel pentru model și analizați performanța lor pe setul de date. Un document util poate fi găsit [aici](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Încercați să utilizați valori diferite pentru `timesteps` pentru a modifica intervalul de date anterioare folosit de model pentru predicție.

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Recapitulare și studiu individual

Această lecție a prezentat aplicarea SVR în prognoza seriilor temporale. Pentru a afla mai multe despre SVR, puteți consulta [acest blog](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Această [documentație scikit-learn](https://scikit-learn.org/stable/modules/svm.html) oferă o explicație mai detaliată despre SVM în general, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) precum și despre alte detalii de implementare, cum ar fi diferitele [funcții kernel](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) care pot fi utilizate și parametrii lor.

## Temă

[Un nou model SVR](assignment.md)



## Contribuții


[^1]: Textul, codul și rezultatele din această secțiune au fost furnizate de [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Textul, codul și rezultatele din această secțiune au fost preluate din [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->