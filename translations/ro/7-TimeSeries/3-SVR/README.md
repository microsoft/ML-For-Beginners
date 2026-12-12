# Prognozarea seriilor temporale cu Support Vector Regressor

În lecția anterioară, ai învățat cum să folosești modelul ARIMA pentru a face predicții pentru serii temporale. Acum vei analiza modelul Support Vector Regressor, un model de regresie folosit pentru a prezice date continue.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Introducere

În această lecție, vei descoperi o modalitate specifică de a construi modele cu [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) pentru regresie sau **SVR: Support Vector Regressor**. 

### SVR în contextul seriilor temporale [^1]

Înainte de a înțelege importanța SVR în predicția seriilor temporale, iată câteva concepte importante pe care trebuie să le cunoști:

- **Regresie:** Tehnică de învățare supervizată pentru a prezice valori continue pornind de la un set de intrări. Ideea este să ajustezi o curbă (sau o dreaptă) în spațiul caracteristicilor, astfel încât să conțină numărul maxim de puncte de date. [Fă clic aici](https://en.wikipedia.org/wiki/Regression_analysis) pentru mai multe informații.
- **Mașină cu vectori suport (SVM):** Un tip de model de învățare automată supervizată, folosit pentru clasificare, regresie și detectarea valorilor aberante. Modelul este un hiperplan în spațiul caracteristicilor, care, în cazul clasificării, acționează ca limită, iar în cazul regresiei, ca dreapta de ajustare optimă. În SVM, se folosește în general o funcție kernel pentru a transforma setul de date într-un spațiu cu un număr mai mare de dimensiuni, astfel încât acestea să poată fi separate cu ușurință. [Fă clic aici](https://en.wikipedia.org/wiki/Support-vector_machine) pentru mai multe informații despre SVM-uri.
- **Support Vector Regressor (SVR):** Un tip de SVM, folosit pentru a găsi dreapta de ajustare optimă (care, în cazul SVM, este un hiperplan) care conține numărul maxim de puncte de date.

### De ce SVR? [^1]

În lecția anterioară ai învățat despre ARIMA, o metodă statistică liniară foarte eficientă pentru prognozarea datelor din seriile temporale. Totuși, în multe cazuri, datele din seriile temporale prezintă *neliniaritate*, care nu poate fi modelată de modele liniare. În astfel de cazuri, capacitatea SVM de a lua în considerare neliniaritatea datelor în sarcinile de regresie face ca SVR să fie eficient pentru prognozarea seriilor temporale.

## Exercițiu - construirea unui model SVR

Primii pași pentru pregătirea datelor sunt aceiași ca în lecția anterioară despre [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Deschide folderul [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) din această lecție și găsește fișierul [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Rulează notebookul și importă bibliotecile necesare:  [^2]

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

2. Încarcă datele din fișierul `/data/energy.csv` într-un dataframe Pandas și examinează-le:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Reprezintă grafic toate datele disponibile despre consumul de energie din ianuarie 2012 până în decembrie 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![date complete](../../../../translated_images/ro/full-data.a82ec9957e580e97.webp)

   Acum, să construim modelul nostru SVR.

### Crearea seturilor de antrenare și testare

Acum că datele sunt încărcate, le poți împărți în seturi de antrenare și de testare. Apoi vei remodela datele pentru a crea un set de date bazat pe pași temporali, necesar pentru SVR. Îți vei antrena modelul pe setul de antrenare. După finalizarea antrenării, îi vei evalua acuratețea pe setul de antrenare, pe setul de testare și apoi pe întregul set de date, pentru a-i observa performanța generală. Asigură-te că setul de testare acoperă o perioadă ulterioară în timp față de cea din setul de antrenare, astfel încât modelul să nu primească informații din perioade viitoare [^2] (o situație cunoscută drept *supraadaptare*).

1. Alocă setului de antrenare perioada de două luni de la 1 septembrie până la 31 octombrie 2014. Setul de testare va include perioada de două luni de la 1 noiembrie până la 31 decembrie 2014: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Vizualizează diferențele: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![datele de antrenare și de testare](../../../../translated_images/ro/train-test.ead0cecbfc341921.webp)



### Pregătirea datelor pentru antrenare

Acum trebuie să pregătești datele pentru antrenare, aplicând filtrarea și scalarea. Filtrează setul de date astfel încât să includă doar perioadele și coloanele necesare și scalează datele pentru a te asigura că valorile sunt proiectate în intervalul 0–1.

1. Filtrează setul de date original astfel încât să includă numai perioadele menționate anterior pentru fiecare set și doar coloana necesară „load”, împreună cu data: [^2]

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
   
2. Scalează datele de antrenare astfel încât să se încadreze în intervalul (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Acum, scalează datele de testare: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Crearea datelor cu pași temporali [^1]

Pentru SVR, transformi datele de intrare astfel încât să aibă forma `[batch, timesteps]`. Așadar, remodelezi valorile existente `train_data` și `test_data` astfel încât să existe o nouă dimensiune care să indice pașii temporali. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

În acest exemplu, folosim valoarea `timesteps = 5`. Astfel, intrările modelului sunt datele pentru primii 4 pași temporali, iar ieșirea va fi valoarea pentru al 5-lea pas temporal.

```python
timesteps=5
```

Conversia datelor de antrenare într-un tensor 2D folosind o comprehensiune de listă imbricată:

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

 Selectarea intrărilor și ieșirilor din datele de antrenare și testare:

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

### Implementarea SVR [^1]

Acum este momentul să implementăm SVR. Pentru a afla mai multe despre această implementare, poți consulta [această documentație](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Pentru implementarea noastră, urmăm acești pași:

  1. Definește modelul apelând `SVR()` și transmițând hiperparametrii modelului: kernel, gamma, c și epsilon
  2. Pregătește modelul pentru datele de antrenare apelând funcția `fit()` funcție
  3. Fă predicții apelând funcția `predict()` funcție

Acum creăm un model SVR. Aici folosim kernelul [RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)și setăm hiperparametrii gamma, C și epsilon la 0.5, 10, respectiv 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Antrenarea modelului pe datele de antrenare [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Generarea predicțiilor modelului [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

Ai construit modelul SVR! Acum trebuie să-l evaluăm.

### Evaluează-ți modelul [^1]

Pentru evaluare, mai întâi vom readuce datele la scala inițială. Apoi, pentru a verifica performanța, vom reprezenta grafic seriile temporale originale și cele prezise și vom afișa și valoarea MAPE.

Readu ieșirea prezisă și pe cea originală la scala inițială:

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

#### Verificarea performanței modelului pe datele de antrenare și testare [^1]

Extragem marcajele temporale din setul de date pentru a le afișa pe axa x a graficului. Reține că folosim primele ```timesteps-1``` valori ca intrare pentru prima ieșire, așadar marcajele temporale pentru ieșire vor începe după acestea.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Reprezintă grafic predicțiile pentru datele de antrenare:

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

Afișează MAPE pentru datele de antrenare

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Reprezintă grafic predicțiile pentru datele de testare

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![predicția pentru datele de testare](../../../../translated_images/ro/test-data-predict.8afc47ee7e52874f.webp)

Afișează MAPE pentru datele de testare

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

🏆 Ai obținut un rezultat foarte bun pe setul de testare!

### Verificarea performanței modelului pe întregul set de date [^1]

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

![predicția pentru datele complete](../../../../translated_images/ro/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



🏆 Grafice foarte bune, care arată un model cu acuratețe ridicată. Felicitări!

---

## 🚀Provocare

- Încearcă să ajustezi hiperparametrii (gamma, C, epsilon) în timpul creării modelului și evaluează-l pe date pentru a vedea ce set de hiperparametri oferă cele mai bune rezultate pe datele de testare. Pentru a afla mai multe despre acești hiperparametri, poți consulta documentul [aici](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel). 
- Încearcă să folosești diferite funcții kernel pentru model și să le analizezi performanța pe setul de date. Poți găsi un document util [aici](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Încearcă să folosești valori diferite pentru `timesteps` pentru ca modelul să privească în urmă atunci când face predicții.

## [Test de după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Recapitulare și studiu individual

Această lecție a fost o introducere în aplicarea SVR pentru prognozarea seriilor temporale. Pentru a afla mai multe despre SVR, poți consulta [acest articol de blog](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Această [documentație despre scikit-learn](https://scikit-learn.org/stable/modules/svm.html) oferă o explicație mai cuprinzătoare despre SVM-uri în general, [SVR-uri](https://scikit-learn.org/stable/modules/svm.html#regression) și alte detalii despre implementare, precum diferitele [funcții kernel](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) care pot fi folosite și parametrii acestora.

## Temă

[Un nou model SVR](assignment.md)



## Credite


[^1]: Textul, codul și rezultatele din această secțiune au fost contribuite de [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Textul, codul și rezultatele din această secțiune au fost preluate din [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->