# Napovedovanje časovnih vrst z regresorjem podpornih vektorjev

V prejšnji lekciji ste se naučili uporabljati model ARIMA za napovedovanje časovnih vrst. Zdaj boste spoznali model regresorja podpornih vektorjev, ki se uporablja za napovedovanje zveznih podatkov.

## [Kv iz pred začetkom lekcije](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Uvod

V tej lekciji boste spoznali poseben način gradnje modelov z uporabo [**SVM**: **P**odporni **v**ektorski **s**troj](https://en.wikipedia.org/wiki/Support-vector_machine) za regresijo oziroma **SVR: regresor podpornih vektorjev**. 

### SVR v kontekstu časovnih vrst [^1]

Preden spoznate pomen SVR pri napovedovanju časovnih vrst, je tukaj nekaj pomembnih konceptov, ki jih morate poznati:

- **Regresija:** Tehnika nadzorovanega učenja za napovedovanje zveznih vrednosti na podlagi danega nabora vhodnih podatkov. Ideja je prilagoditi krivuljo (ali premico) v prostoru značilk, ki vsebuje največje možno število podatkovnih točk. [Kliknite tukaj](https://en.wikipedia.org/wiki/Regression_analysis) za več informacij.
- **Metoda podpornih vektorjev (SVM):** Vrsta modela strojnega učenja z nadzorovanim učenjem, ki se uporablja za klasifikacijo, regresijo in zaznavanje osamelcev. Model je hiperravnina v prostoru značilk, ki pri klasifikaciji deluje kot meja, pri regresiji pa kot najbolje prilegajoča se premica. Pri metodi SVM se za preslikavo nabora podatkov v prostor z več razsežnostmi, kjer jih je mogoče lažje ločiti, običajno uporablja jedrna funkcija. [Kliknite tukaj](https://en.wikipedia.org/wiki/Support-vector_machine) za več informacij o metodah SVM.
- **Regresor podpornih vektorjev (SVR):** Vrsta metode SVM za iskanje najbolje prilegajoče se premice (ki je pri metodi SVM hiperravnina) z največjim možnim številom podatkovnih točk.

### Zakaj SVR? [^1]

V prejšnji lekciji ste spoznali ARIMA, zelo uspešno statistično linearno metodo za napovedovanje podatkov časovnih vrst. Vendar pa podatki časovnih vrst v številnih primerih vsebujejo *nelinearnost*, ki je ni mogoče modelirati z linearnimi modeli. V takih primerih je zmožnost metode SVM, da pri regresijskih nalogah upošteva nelinearnost podatkov, razlog za uspešnost SVR pri napovedovanju časovnih vrst.

## Vaja – izdelava modela SVR

Prvih nekaj korakov priprave podatkov je enakih kot v prejšnji lekciji o modelu [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Odprite [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) mapo v tej lekciji in poiščite datoteko [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Zaženite beležnico in uvozite potrebne knjižnice:  [^2]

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

2. Naložite podatke iz `/data/energy.csv` datoteke v Pandasov podatkovni okvir in si jih oglejte:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Prikažite vse razpoložljive podatke o energiji od januarja 2012 do decembra 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![celotni podatki](../../../../translated_images/sl/full-data.a82ec9957e580e97.webp)

   Zdaj izdelajmo model SVR.

### Ustvarite učne in testne nabore podatkov

Preden ustvarite vhodna okna, razdelite urne odčitke glede na čas. Učite model na zgodnejših odčitkih, testirajte pa ga na poznejših. Če bi odčitke pred razdelitvijo premešali, bi se model lahko učil iz datumov, ki bi bili v času napovedovanja še v prihodnosti. [^2]

1. Za učenje uporabite obdobje od 1. novembra do 29. decembra 2014. Zadnjih 48 ur, 30. in 31. december, prihranite za testiranje: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Vizualizirajte razlike: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![učni in testni podatki](../../../../translated_images/sl/train-test.ead0cecbfc341921.webp)



### Pripravite podatke za učenje

Zdaj morate podatke pripraviti za učenje tako, da jih filtrirate in skalirate. Nabor podatkov filtrirajte tako, da vključuje samo potrebna časovna obdobja in stolpce, nato pa podatke skalirajte, da bodo vrednosti v intervalu od 0 do 1.

1. Izvirni nabor podatkov filtrirajte tako, da za vsak nabor vključuje samo prej navedena časovna obdobja ter samo potrebni stolpec 'load' in datum: [^2]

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
   
2. Skalirajte učne podatke, da bodo vrednosti v razponu (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Zdaj skalirajte testne podatke: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Ustvarite podatke s časovnimi koraki [^1]

Pri modelu SVR vhodne podatke pretvorite v obliko `[batch, timesteps]`. Zato preoblikujte obstoječe podatke `train_data` in `test_data` tako, da dodate novo razsežnost, ki predstavlja časovne korake. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

V tem primeru uporabimo `timesteps = 5`. Vhodni podatki za model so torej podatki prvih 4 časovnih korakov, izhod pa bodo podatki 5. časovnega koraka.

```python
timesteps=5
```

Pretvarjanje učnih podatkov v 2D-tenzor z uporabo vgnezdenega izračuna seznama:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Pretvarjanje testnih podatkov v 2D-tenzor:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Izbiranje vhodnih in izhodnih podatkov iz učnih in testnih podatkov:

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

### Implementirajte SVR [^1]

Zdaj je čas za implementacijo SVR. Več o tej implementaciji si lahko preberete v [tej dokumentaciji](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Pri implementaciji bomo sledili tem korakom:

  1. Določite model s klicem funkcije `SVR()` in podajte hiperparametre modela: kernel, gamma, c in epsilon
  2. Model pripravite za učne podatke s klicem funkcije `fit()` funkcija
  3. Napovedi ustvarite s klicem funkcije `predict()` funkcija

Zdaj ustvarimo model SVR. Uporabimo [jedro RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)in nastavimo hiperparametre gamma, C in epsilon na 0.5, 10 oziroma 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Prilagodite model učnim podatkom [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Ustvarite napovedi modela [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` vsebuje prilegane vrednosti: napovedi za ista okna, na katerih se je model učil. `y_test_pred` vsebuje 44 ločenih enournih napovedi vnaprej. Vsaka uporablja štiri predhodne **izmerjene** vrednosti obremenitve, zato to ni ena sama 44-urna napoved.

### Ocenite model [^1]

Za ocenjevanje bomo najprej podatke pretvorili nazaj na prvotno merilo. Nato bomo za preverjanje uspešnosti prikazali časovni vrsti izvirnih in napovedanih podatkov ter izpisali rezultat MAPE.

Pretvorite napovedani in izvirni izhod nazaj na prvotno merilo:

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

#### Preverite uspešnost modela na učnih in testnih podatkih [^1]

Iz nabora podatkov pridobimo časovne žige za os x grafa. Upoštevajte, da za prvi izhod kot vhod uporabimo prvih ```timesteps-1``` vrednosti, zato se časovni žigi izhoda začnejo za tem.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Prikažite napovedi za učne podatke:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![napoved za učne podatke](../../../../translated_images/sl/train-data-predict.3c4ef4e78553104f.webp)

Izpišite MAPE za učne podatke

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Prikažite napovedi za testne podatke

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![napoved za testne podatke](../../../../translated_images/sl/test-data-predict.8afc47ee7e52874f.webp)

Izpišite MAPE za testne podatke

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Bi bila preprosta napoved najnovejše obremenitve enako uspešna? Za vsako testno okno uporabite četrto vrednost obremenitve za napoved pete. Primerjajte MAPE te osnovne napovedi z MAPE modela SVR za istih 44 testnih ur, pri čemer uporabite prvotne enote obremenitve.

### Preverite uspešnost modela na celotnem naboru podatkov [^1]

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

![napoved za celotne podatke](../../../../translated_images/sl/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Graf celotne časovne vrste pomaga prepoznati obdobja, ko model ne zazna sprememb obremenitve. Njegov MAPE vključuje učne podatke, zato za oceno uspešnosti napovedovanja poznejših ur uporabite ločen rezultat za testne podatke.

---

## 🚀Izziv

- Če želite preizkusiti različne nastavitve, zadnji del učnega obdobja namenite validaciji. Model prilagodite na zgodnejšem delu, validacijske ure pa uporabite za izbiro vrednosti gamma, C in epsilon. Testno obdobje prihranite za končno preverjanje po izbiri nastavitev. [Več o teh hiperparametrih](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Za model preizkusite različne jedrne funkcije in analizirajte njihovo uspešnost na naboru podatkov. Koristen dokument je na voljo [tukaj](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Preizkusite različne vrednosti za `timesteps` za določitev, koliko korakov nazaj naj model pogleda pri napovedovanju.

## [Kv iz po lekciji](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Ponovitev in samostojni študij

Namen te lekcije je bil predstaviti uporabo SVR za napovedovanje časovnih vrst. Več o SVR si lahko preberete v [tem zapisu na blogu](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Ta [dokumentacija za scikit-learn](https://scikit-learn.org/stable/modules/svm.html) vsebuje podrobnejšo razlago metod SVM na splošno, [metod SVR](https://scikit-learn.org/stable/modules/svm.html#regression) in drugih podrobnosti implementacije, kot so različne [jedrne funkcije](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) ki jih je mogoče uporabiti, ter njihovi parametri.

## Naloga

[Nov model SVR](assignment.md)



## Zasluge


[^1]: Besedilo, kodo in izhod v tem razdelku je prispeval [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Besedilo, kodo in izhod v tem razdelku smo povzeli iz vira [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->