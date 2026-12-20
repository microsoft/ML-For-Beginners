# Zeitreihenprognose mit Support Vector Regressor

In der vorherigen Lektion haben Sie gelernt, wie Sie mit einem ARIMA-Modell Zeitreihenprognosen erstellen. Jetzt lernen Sie das Support-Vector-Regressor-Modell kennen, ein Regressionsmodell zur Vorhersage kontinuierlicher Daten.

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Einführung

In dieser Lektion lernen Sie eine bestimmte Methode kennen, um Modelle mit [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) für Regression oder **SVR: Support Vector Regressor**. 

### SVR im Kontext von Zeitreihen [^1]

Bevor Sie die Bedeutung von SVR für Zeitreihenvorhersagen verstehen, sollten Sie einige wichtige Konzepte kennen:

- **Regression:** Eine überwachte Lernmethode zur Vorhersage kontinuierlicher Werte anhand einer vorgegebenen Menge von Eingaben. Ziel ist es, eine Kurve (oder eine Gerade) im Merkmalsraum so anzupassen, dass sie möglichst viele Datenpunkte enthält. [Hier klicken](https://en.wikipedia.org/wiki/Regression_analysis) für weitere Informationen.
- **Support Vector Machine (SVM):** Eine Art überwachtes maschinelles Lernmodell, das für Klassifizierung, Regression und die Erkennung von Ausreißern verwendet wird. Das Modell ist ein Hyperplane im Merkmalsraum, das bei der Klassifizierung als Grenze und bei der Regression als Gerade der besten Anpassung dient. Bei SVM wird im Allgemeinen eine Kernel-Funktion verwendet, um den Datensatz in einen höherdimensionalen Raum zu transformieren, sodass sich die Daten leichter trennen lassen. [Hier klicken](https://en.wikipedia.org/wiki/Support-vector_machine) für weitere Informationen zu SVMs.
- **Support Vector Regressor (SVR):** Eine Art von SVM, mit der die Gerade der besten Anpassung ermittelt wird (die im Fall von SVM ein Hyperplane ist) das möglichst viele Datenpunkte enthält.

### Warum SVR? [^1]

In der letzten Lektion haben Sie ARIMA kennengelernt, eine sehr erfolgreiche statistische lineare Methode zur Prognose von Zeitreihendaten. In vielen Fällen weisen Zeitreihendaten jedoch *Nichtlinearitäten*, auf, die sich nicht mit linearen Modellen abbilden lassen. In solchen Fällen ist SVR für Zeitreihenprognosen geeignet, da SVM Nichtlinearitäten in den Daten bei Regressionsaufgaben berücksichtigen kann.

## Übung – ein SVR-Modell erstellen

Die ersten Schritte der Datenaufbereitung sind dieselben wie in der vorherigen Lektion zu [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Öffnen Sie den [_/Arbeits_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) Ordner in dieser Lektion und suchen Sie die [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) Datei.[^2]

1. Führen Sie das Notebook aus und importieren Sie die erforderlichen Bibliotheken:  [^2]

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

2. Laden Sie die Daten aus der `/data/energy.csv` Datei in einen Pandas-DataFrame und sehen Sie sie sich an:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Stellen Sie alle verfügbaren Energiedaten von Januar 2012 bis Dezember 2014 grafisch dar: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![vollständige Daten](../../../../translated_images/de/full-data.a82ec9957e580e97.webp)

   Erstellen wir nun unser SVR-Modell.

### Trainings- und Testdatensätze erstellen

Teilen Sie die stündlichen Messwerte zeitlich auf, bevor Sie die Eingabefenster erstellen. Trainieren Sie mit den früheren Messwerten und testen Sie mit den späteren. Wenn Sie die Messwerte vor der Aufteilung mischen, könnte das Modell aus Daten lernen, die zum Zeitpunkt der Prognose noch in der Zukunft gelegen hätten. [^2]

1. Verwenden Sie den Zeitraum vom 1. November bis zum 29. Dezember 2014 für das Training. Verwenden Sie die letzten 48 Stunden, den 30. und 31. Dezember, für den Test: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Visualisieren Sie die Unterschiede: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![Trainings- und Testdaten](../../../../translated_images/de/train-test.ead0cecbfc341921.webp)



### Daten für das Training vorbereiten

Nun müssen Sie die Daten für das Training vorbereiten, indem Sie sie filtern und skalieren. Filtern Sie den Datensatz so, dass er nur die benötigten Zeiträume und Spalten enthält, und skalieren Sie die Daten, damit sie im Intervall 0,1 liegen.

1. Filtern Sie den ursprünglichen Datensatz so, dass er für jeden Satz nur die genannten Zeiträume sowie die benötigte Spalte 'load' und das Datum enthält: [^2]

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
   
2. Skalieren Sie die Trainingsdaten so, dass sie im Bereich (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. liegen. Skalieren Sie nun die Testdaten: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Daten mit Zeitschritten erstellen [^1]

Für den SVR transformieren Sie die Eingabedaten in die Form `[batch, timesteps]`. Formen Sie also die vorhandenen `train_data` und `test_data` so um, dass eine neue Dimension für die Zeitschritte entsteht. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

In diesem Beispiel verwenden wir `timesteps = 5`. Die Eingaben für das Modell sind also die Daten der ersten 4 Zeitschritte, und die Ausgabe sind die Daten des 5. Zeitschritts.

```python
timesteps=5
```

Trainingsdaten mithilfe einer verschachtelten Listenkomprehension in einen 2D-Tensor umwandeln:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Testdaten in einen 2D-Tensor umwandeln:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Eingaben und Ausgaben aus den Trainings- und Testdaten auswählen:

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

### SVR implementieren [^1]

Nun ist es an der Zeit, SVR zu implementieren. Weitere Informationen zu dieser Implementierung finden Sie in [dieser Dokumentation](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Bei unserer Implementierung gehen wir wie folgt vor:

  1. Definieren Sie das Modell durch Aufrufen von `SVR()` und übergeben Sie die Hyperparameter des Modells: kernel, gamma, c und epsilon
  2. Bereiten Sie das Modell für die Trainingsdaten vor, indem Sie die `fit()` Funktion aufrufen
  3. Erstellen Sie Vorhersagen, indem Sie die `predict()` Funktion aufrufen

Erstellen wir nun ein SVR-Modell. Hier verwenden wir den [RBF-Kernel](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)und setzen die Hyperparameter gamma, C und epsilon auf 0,5, 10 beziehungsweise 0,05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Modell mit den Trainingsdaten trainieren [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Modellvorhersagen erstellen [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` enthält angepasste Werte: Vorhersagen für dieselben Fenster, mit denen das Modell trainiert wurde. `y_test_pred` enthält 44 einzelne Ein-Stunden-Prognosen. Jede verwendet die vier vorhergehenden **beobachteten** Lastwerte; es handelt sich also nicht um eine einzelne 44-Stunden-Prognose.

### Modell bewerten [^1]

Für die Bewertung skalieren wir zunächst die Daten auf ihre ursprüngliche Skala zurück. Anschließend stellen wir die ursprüngliche und die vorhergesagte Zeitreihe grafisch dar und geben das MAPE-Ergebnis aus, um die Leistung zu überprüfen.

Skalieren Sie die vorhergesagten und ursprünglichen Ausgabewerte zurück:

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

#### Modellleistung anhand der Trainings- und Testdaten überprüfen [^1]

Wir extrahieren die Zeitstempel aus dem Datensatz, um sie auf der x-Achse unseres Diagramms anzuzeigen. Beachten Sie, dass wir die ersten ```timesteps-1``` Werte als Eingabe für die erste Ausgabe verwenden. Daher beginnen die Zeitstempel der Ausgabe erst danach.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Vorhersagen für die Trainingsdaten grafisch darstellen:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![Vorhersage für Trainingsdaten](../../../../translated_images/de/train-data-predict.3c4ef4e78553104f.webp)

MAPE für die Trainingsdaten ausgeben

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Vorhersagen für die Testdaten grafisch darstellen

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![Vorhersage für Testdaten](../../../../translated_images/de/test-data-predict.8afc47ee7e52874f.webp)

MAPE für die Testdaten ausgeben

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Wäre eine Vorhersage des jeweils letzten Lastwerts genauso gut? Verwenden Sie für jedes Testfenster dessen vierten Lastwert, um den fünften vorherzusagen. Vergleichen Sie den MAPE-Wert dieser Baseline mit dem MAPE-Wert des SVR für dieselben 44 Teststunden und in den ursprünglichen Last-Einheiten.

### Modellleistung anhand des vollständigen Datensatzes überprüfen [^1]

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

![Vorhersage für vollständige Daten](../../../../translated_images/de/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Mithilfe des Diagramms der gesamten Zeitreihe können Sie Zeiträume erkennen, in denen das Modell Änderungen der Last nicht erfasst. Der MAPE-Wert umfasst auch die Trainingsdaten. Verwenden Sie daher den separaten Testwert, um zu beurteilen, wie gut das Modell spätere Stunden prognostiziert hat.

---

## 🚀Herausforderung

- Halten Sie den letzten Teil des Trainingszeitraums zur Validierung zurück, um verschiedene Einstellungen auszuprobieren. Trainieren Sie mit dem früheren Teil und verwenden Sie die Validierungsstunden, um gamma, C und epsilon auszuwählen. Behalten Sie den Testzeitraum für eine abschließende Überprüfung nach der Auswahl Ihrer Einstellungen zurück. [Weitere Informationen zu diesen Hyperparametern](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Probieren Sie verschiedene Kernel-Funktionen für das Modell aus und analysieren Sie ihre Leistung mit dem Datensatz. Ein hilfreiches Dokument finden Sie [hier](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Versuchen Sie, verschiedene Werte für `timesteps` zu verwenden, um festzulegen, wie weit das Modell für eine Vorhersage zurückblicken soll.

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Wiederholung und Selbststudium

Diese Lektion sollte die Anwendung von SVR für Zeitreihenprognosen vorstellen. Weitere Informationen zu SVR finden Sie in [diesem Blog](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Diese [Dokumentation zu scikit-learn](https://scikit-learn.org/stable/modules/svm.html) bietet eine ausführlichere Erklärung zu SVMs im Allgemeinen, [SVRs](https://scikit-learn.org/stable/modules/svm.html#regression) sowie weiteren Implementierungsdetails, etwa zu den verschiedenen [Kernel-Funktionen](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) und ihren Parametern.

## Aufgabe

[Ein neues SVR-Modell](assignment.md)



## Danksagungen


[^1]: Der Text, der Code und die Ausgabe in diesem Abschnitt wurden beigesteuert von [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Der Text, der Code und die Ausgabe in diesem Abschnitt wurden übernommen aus [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->