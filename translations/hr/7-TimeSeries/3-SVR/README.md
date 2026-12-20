# Predviđanje vremenskih nizova regresorom potpornih vektora

U prethodnoj ste lekciji naučili kako pomoću modela ARIMA predviđati vremenske nizove. Sada ćete upoznati model regresora potpornih vektora, koji se koristi za predviđanje kontinuiranih podataka.

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Uvod

U ovoj ćete lekciji otkriti poseban način izrade modela pomoću [**SVM**: **s**troj **p**otpornih **v**ektora](https://en.wikipedia.org/wiki/Support-vector_machine) za regresiju, odnosno **SVR: regresor potpornih vektora**. 

### SVR u kontekstu vremenskih nizova [^1]

Prije nego što shvatite važnost SVR-a u predviđanju vremenskih nizova, evo nekoliko važnih pojmova koje trebate poznavati:

- **Regresija:** Tehnika nadziranog učenja za predviđanje kontinuiranih vrijednosti na temelju zadanog skupa ulaznih podataka. Ideja je prilagoditi krivulju (ili pravac) u prostoru značajki tako da prolazi kroz najveći mogući broj podatkovnih točaka. [Kliknite ovdje](https://en.wikipedia.org/wiki/Regression_analysis) za više informacija.
- **Stroj potpornih vektora (SVM):** Vrsta modela strojnog učenja s nadzorom koji se upotrebljava za klasifikaciju, regresiju i otkrivanje odstupajućih vrijednosti. Model je hiperravnina u prostoru značajki koja u slučaju klasifikacije služi kao granica, a u slučaju regresije kao pravac najboljeg pristajanja. U SVM-u se obično upotrebljava funkcija jezgre za preslikavanje skupa podataka u prostor s većim brojem dimenzija, kako bi se podaci mogli lako razdvojiti. [Kliknite ovdje](https://en.wikipedia.org/wiki/Support-vector_machine) za više informacija o SVM-ovima.
- **Regresor potpornih vektora (SVR):** Vrsta SVM-a koja pronalazi pravac najboljeg pristajanja (koji je u slučaju SVM-a hiperravnina) i prolazi kroz najveći mogući broj podatkovnih točaka.

### Zašto SVR? [^1]

U prethodnoj ste lekciji naučili o modelu ARIMA, vrlo uspješnoj linearnoj statističkoj metodi za predviđanje podataka vremenskih nizova. Međutim, u mnogim slučajevima podaci vremenskih nizova imaju *nelinearnost*, koju linearni modeli ne mogu obuhvatiti. U takvim slučajevima, mogućnost SVM-a da uzme u obzir nelinearnost podataka pri regresijskim zadacima čini SVR uspješnim u predviđanju vremenskih nizova.

## Vježba – izrada modela SVR

Prvih nekoliko koraka pripreme podataka jednako je kao u prethodnoj lekciji o modelu [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Otvorite [_/radnu_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) mapu u ovoj lekciji i pronađite datoteku [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Pokrenite bilježnicu i uvezite potrebne biblioteke:  [^2]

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

2. Učitajte podatke iz `/data/energy.csv` datoteke u Pandas podatkovni okvir i pregledajte ih:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Prikažite sve dostupne podatke o energiji od siječnja 2012. do prosinca 2014.: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![cjeloviti podaci](../../../../translated_images/hr/full-data.a82ec9957e580e97.webp)

   Sada izradimo model SVR.

### Izrada skupova za treniranje i testiranje

Prije izrade ulaznih prozora podijelite satna očitanja prema vremenu. Trenirajte na ranijim očitanjima, a testirajte na kasnijima. Ako promiješate očitanja prije podjele, model bi mogao učiti iz datuma koji su u budućnosti u odnosu na trenutak u kojem bi se prognoza izradila. [^2]

1. Za treniranje upotrijebite razdoblje od 1. studenoga do 29. prosinca 2014. Posljednjih 48 sati, 30. i 31. prosinca, ostavite za testiranje: [^2]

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

   ![podaci za treniranje i testiranje](../../../../translated_images/hr/train-test.ead0cecbfc341921.webp)



### Priprema podataka za treniranje

Sada pripremite podatke za treniranje filtriranjem i skaliranjem. Filtrirajte skup podataka tako da obuhvati samo potrebna vremenska razdoblja i stupce, a zatim skalirajte podatke kako biste ih preslikali u interval od 0 do 1.

1. Filtrirajte izvorni skup podataka tako da za svaki skup obuhvati samo prethodno navedena vremenska razdoblja i samo potreban stupac „load” te datum: [^2]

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
   
2. Skalirajte podatke za treniranje tako da budu u rasponu (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Sada skalirajte podatke za testiranje: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Izrada podataka s vremenskim koracima [^1]

Za SVR preoblikujte ulazne podatke tako da budu oblika `[batch, timesteps]`. Dakle, preoblikujte postojeće `train_data` i `test_data` tako da se doda nova dimenzija koja označava vremenske korake. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

U ovom primjeru uzimamo `timesteps = 5`. Ulazi u model stoga su podaci za prva 4 vremenska koraka, a izlaz su podaci za 5. vremenski korak.

```python
timesteps=5
```

Pretvaranje podataka za treniranje u 2D tenzor pomoću ugniježđenog razumijevanja popisa:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Pretvaranje podataka za testiranje u 2D tenzor:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Odabir ulaza i izlaza iz podataka za treniranje i testiranje:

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

### Implementacija SVR-a [^1]

Sada je vrijeme za implementaciju SVR-a. Više o ovoj implementaciji možete pročitati u [ovoj dokumentaciji](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). U našoj implementaciji slijedimo ove korake:

  1. Definirajte model pozivom funkcije `SVR()` i proslijedite hiperparametre modela: kernel, gamma, c i epsilon
  2. Pripremite model za podatke za treniranje pozivom `fit()` funkcije
  3. Izradite predviđanja pozivom `predict()` funkcije

Sada izrađujemo model SVR. Ovdje upotrebljavamo [RBF jezgru](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), a hiperparametre gamma, C i epsilon postavljamo na 0.5, 10 odnosno 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Prilagođavanje modela podacima za treniranje [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Izrada predviđanja modela [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` sadrži prilagođene vrijednosti: predviđanja za iste prozore iz kojih je model učio. `y_test_pred` sadrži 44 zasebne prognoze za jedan sat unaprijed. Svaka se temelji na prethodna četiri **opažena** opterećenja, pa se ne radi o jednoj prognozi za 44 sata.

### Procjena modela [^1]

Za procjenu ćemo najprije vratiti podatke na izvornu skalu. Zatim ćemo radi provjere uspješnosti prikazati izvorni i predviđeni vremenski niz te ispisati rezultat MAPE-a.

Vratite predviđeni i izvorni izlaz na izvornu skalu:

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

#### Provjera uspješnosti modela na podacima za treniranje i testiranje [^1]

Iz skupa podataka izdvajamo vremenske oznake koje ćemo prikazati na osi x grafikona. Imajte na umu da prve ```timesteps-1``` vrijednosti upotrebljavamo kao ulaz za prvi izlaz, pa vremenske oznake izlaza počinju nakon njih.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Prikažite predviđanja za podatke za treniranje:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![predviđanje za podatke za treniranje](../../../../translated_images/hr/train-data-predict.3c4ef4e78553104f.webp)

Ispišite MAPE za podatke za treniranje

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Prikažite predviđanja za podatke za testiranje

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![predviđanje za podatke za testiranje](../../../../translated_images/hr/test-data-predict.8afc47ee7e52874f.webp)

Ispišite MAPE za podatke za testiranje

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Bi li jednostavno predviđanje posljednjeg opterećenja bilo jednako dobro? Za svaki testni prozor upotrijebite njegovo četvrto opterećenje za predviđanje petoga. Usporedite MAPE te osnovne metode s MAPE-om SVR-a za istih 44 testna sata, koristeći izvorne jedinice opterećenja.

### Provjera uspješnosti modela na cijelom skupu podataka [^1]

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

![predviđanje za cjelovite podatke](../../../../translated_images/hr/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Grafikon cijelog niza pomaže uočiti razdoblja u kojima model ne uspijeva pratiti promjene opterećenja. Njegov MAPE uključuje podatke za treniranje, stoga za procjenu uspješnosti prognoze kasnijih sati upotrijebite zaseban rezultat za testiranje.

---

## 🚀Izazov

- Da biste isprobali različite postavke, rezervirajte završni dio razdoblja treniranja za validaciju. Trenirajte na ranijem dijelu, a sate validacije upotrijebite za odabir vrijednosti gamma, C i epsilon. Nakon odabira postavki sačuvajte testno razdoblje za završnu provjeru. [Saznajte više o tim hiperparametrima](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Isprobajte različite funkcije jezgre za model i analizirajte njihovu uspješnost na skupu podataka. Koristan dokument možete pronaći [ovdje](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Pokušajte upotrijebiti različite vrijednosti za `timesteps` kako biste odredili koliko će se unatrag model osvrnuti pri predviđanju.

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Ponavljanje i samostalno učenje

Ova je lekcija predstavila primjenu SVR-a za predviđanje vremenskih nizova. Više o SVR-u možete pročitati u [ovom blogu](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Ova [dokumentacija za scikit-learn](https://scikit-learn.org/stable/modules/svm.html) pruža opširnije objašnjenje SVM-ova općenito, [SVR-ova](https://scikit-learn.org/stable/modules/svm.html#regression) kao i drugih pojedinosti implementacije, primjerice različitih [funkcija jezgre](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) koje se mogu upotrijebiti i njihovih parametara.

## Zadatak

[Novi model SVR](assignment.md)



## Zasluge


[^1]: Tekst, kod i izlaz u ovom odjeljku priložio je [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Tekst, kod i izlaz u ovom odjeljku preuzeti su iz [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->