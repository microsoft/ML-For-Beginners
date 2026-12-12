# Previsione di serie temporali con il regressore a vettori di supporto

Nella lezione precedente hai imparato a usare il modello ARIMA per fare previsioni sulle serie temporali. Ora vedrai il modello Support Vector Regressor, un modello di regressione usato per prevedere dati continui.

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Introduzione

In questa lezione scoprirai un modo specifico per creare modelli con [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) per la regressione, ovvero **SVR: regressore a vettori di supporto**. 

### SVR nel contesto delle serie temporali [^1]

Prima di comprendere l'importanza dell'SVR nelle previsioni delle serie temporali, ecco alcuni concetti importanti da conoscere:

- **Regressione:** Tecnica di apprendimento supervisionato per prevedere valori continui a partire da un insieme di input. L'idea consiste nell'adattare una curva (o una retta) nello spazio delle caratteristiche che comprenda il maggior numero possibile di punti dati. [Fai clic qui](https://en.wikipedia.org/wiki/Regression_analysis) per ulteriori informazioni.
- **Macchina a vettori di supporto (SVM):** Tipo di modello di apprendimento automatico supervisionato usato per la classificazione, la regressione e il rilevamento degli outlier. Il modello è un iperpiano nello spazio delle caratteristiche che, nel caso della classificazione, funge da confine e, nel caso della regressione, da retta di miglior adattamento. Nelle SVM, in genere si usa una funzione kernel per trasformare il set di dati in uno spazio con un numero maggiore di dimensioni, in modo da renderne più semplice la separazione. [Fai clic qui](https://en.wikipedia.org/wiki/Support-vector_machine) per ulteriori informazioni sulle SVM.
- **Regressore a vettori di supporto (SVR):** Un tipo di SVM che individua la retta di miglior adattamento (che nel caso di una SVM è un iperpiano) che comprende il maggior numero possibile di punti dati.

### Perché l'SVR? [^1]

Nell'ultima lezione hai imparato a conoscere ARIMA, un metodo statistico lineare molto efficace per prevedere i dati delle serie temporali. Tuttavia, in molti casi i dati delle serie temporali presentano *non linearità*, che non possono essere modellate con modelli lineari. In questi casi, la capacità delle SVM di tenere conto della non linearità dei dati nelle attività di regressione rende l'SVR efficace nelle previsioni delle serie temporali.

## Esercizio: creare un modello SVR

I primi passaggi della preparazione dei dati sono gli stessi della lezione precedente su [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Apri la [_/cartella di lavoro_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) di questa lezione e trova il [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) file.[^2]

1. Esegui il notebook e importa le librerie necessarie:  [^2]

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

2. Carica i dati dal `/data/energy.csv` file in un dataframe Pandas e dai un'occhiata:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Traccia tutti i dati energetici disponibili da gennaio 2012 a dicembre 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![dati completi](../../../../translated_images/it/full-data.a82ec9957e580e97.webp)

   Ora creiamo il nostro modello SVR.

### Creare i set di addestramento e di test

Ora che i dati sono stati caricati, puoi suddividerli in set di addestramento e di test. Poi rimodellerai i dati per creare un set basato su intervalli temporali, necessario per l'SVR. Addestrerai il modello sul set di addestramento. Al termine dell'addestramento, ne valuterai l'accuratezza sul set di addestramento, sul set di test e infine sull'intero set di dati, per verificarne le prestazioni complessive. Assicurati che il set di test copra un periodo successivo a quello del set di addestramento, così da evitare che il modello acquisisca informazioni da periodi futuri [^2] (una situazione nota come *overfitting*).

1. Assegna al set di addestramento un periodo di due mesi, dal 1° settembre al 31 ottobre 2014. Il set di test includerà il periodo di due mesi dal 1° novembre al 31 dicembre 2014: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Visualizza le differenze: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![dati di addestramento e di test](../../../../translated_images/it/train-test.ead0cecbfc341921.webp)



### Preparare i dati per l'addestramento

Ora devi preparare i dati per l'addestramento filtrandoli e ridimensionandoli. Filtra il set di dati in modo da includere solo i periodi e le colonne necessari, quindi ridimensionalo per assicurarti che i dati rientrino nell'intervallo 0,1.

1. Filtra il set di dati originale in modo da includere solo i periodi indicati per ciascun set e la colonna necessaria 'load', oltre alla data: [^2]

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
   
2. Ridimensiona i dati di addestramento affinché rientrino nell'intervallo (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Ora ridimensiona i dati di test: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Creare dati con intervalli temporali [^1]

Per l'SVR, trasforma i dati di input in modo che abbiano la forma `[batch, timesteps]`. Quindi rimodella i `train_data` e i `test_data` esistenti in modo da aggiungere una nuova dimensione che rappresenti gli intervalli temporali. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

In questo esempio, prendiamo `timesteps = 5`. Quindi gli input del modello sono i dati dei primi 4 intervalli temporali e l'output sarà il dato del 5° intervallo temporale.

```python
timesteps=5
```

Conversione dei dati di addestramento in un tensore 2D con una comprensione di liste annidata:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Conversione dei dati di test in un tensore 2D:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Selezione di input e output dai dati di addestramento e di test:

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

### Implementare l'SVR [^1]

Ora è il momento di implementare l'SVR. Per saperne di più su questa implementazione, consulta [questa documentazione](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Per la nostra implementazione, seguiamo questi passaggi:

  1. Definisci il modello chiamando `SVR()` e passando i parametri del modello: kernel, gamma, c ed epsilon
  2. Prepara il modello per i dati di addestramento chiamando la `fit()` funzione
  3. Fai previsioni chiamando la `predict()` funzione

Ora creiamo un modello SVR. Qui usiamo il [kernel RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)e impostiamo i parametri gamma, C ed epsilon rispettivamente su 0.5, 10 e 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Addestrare il modello sui dati di addestramento [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Fare previsioni con il modello [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

Hai creato il tuo SVR! Ora dobbiamo valutarlo.

### Valuta il modello [^1]

Per la valutazione, prima riporteremo i dati alla scala originale. Poi, per verificarne le prestazioni, tracceremo il grafico delle serie temporali originali e previste e stamperemo anche il risultato MAPE.

Riporta alla scala originale i dati previsti e quelli originali:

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

#### Verifica le prestazioni del modello sui dati di addestramento e di test [^1]

Estrarremo i timestamp dal set di dati per mostrarli sull'asse x del grafico. Tieni presente che usiamo i primi ```timesteps-1``` valori come input per il primo output, quindi i timestamp dell'output inizieranno dopo questi.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Traccia le previsioni per i dati di addestramento:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![previsione sui dati di addestramento](../../../../translated_images/it/train-data-predict.3c4ef4e78553104f.webp)

Stampa il MAPE per i dati di addestramento

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Traccia le previsioni per i dati di test

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![previsione sui dati di test](../../../../translated_images/it/test-data-predict.8afc47ee7e52874f.webp)

Stampa il MAPE per i dati di test

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

🏆 Hai ottenuto un ottimo risultato sul set di test!

### Verifica le prestazioni del modello sull'intero set di dati [^1]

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

![previsione sui dati completi](../../../../translated_images/it/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



🏆 Ottimi grafici, che mostrano un modello accurato. Ben fatto!

---

## 🚀Sfida

- Prova a modificare i parametri (gamma, C, epsilon) durante la creazione del modello e valuta i dati per vedere quale insieme di parametri produce i risultati migliori sui dati di test. Per saperne di più su questi parametri, consulta il documento [qui](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel). 
- Prova a usare diverse funzioni kernel per il modello e ad analizzarne le prestazioni sul set di dati. Puoi trovare un documento utile [qui](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Prova a usare valori diversi per `timesteps` per il modello, così da impostare quanto indietro guardare per fare una previsione.

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Ripasso e studio autonomo

Questa lezione ha introdotto l'applicazione dell'SVR alla previsione delle serie temporali. Per saperne di più sull'SVR, consulta [questo articolo](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Questa [documentazione su scikit-learn](https://scikit-learn.org/stable/modules/svm.html) fornisce una spiegazione più completa delle SVM in generale, [degli SVR](https://scikit-learn.org/stable/modules/svm.html#regression) e anche di altri dettagli di implementazione, come le diverse [funzioni kernel](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) utilizzabili e i relativi parametri.

## Compito

[Un nuovo modello SVR](assignment.md)



## Riconoscimenti


[^1]: Il testo, il codice e l'output di questa sezione sono stati forniti da [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Il testo, il codice e l'output di questa sezione sono stati tratti da [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->