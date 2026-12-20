# Predpovedanie časových radov pomocou Support Vector Regressor

V predchádzajúcej lekcii ste sa naučili používať model ARIMA na predpovedanie časových radov. Teraz sa pozriete na model Support Vector Regressor, ktorý sa používa na predpovedanie spojitých údajov.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Úvod

V tejto lekcii sa oboznámite s konkrétnym spôsobom vytvárania modelov pomocou [**SVM**: **P**odporný **V**ektorový **S**troj](https://en.wikipedia.org/wiki/Support-vector_machine) na regresiu alebo **SVR: regresor s podpornými vektormi**. 

### SVR v kontexte časových radov [^1]

Skôr než pochopíte význam SVR pri predpovedaní časových radov, oboznámte sa s niekoľkými dôležitými pojmami:

- **Regresia:** Technika učenia s učiteľom na predpovedanie spojitých hodnôt na základe zadanej množiny vstupov. Cieľom je prispôsobiť krivku (alebo priamku) v priestore príznakov tak, aby na nej ležal čo najväčší počet dátových bodov. [Kliknite sem](https://en.wikipedia.org/wiki/Regression_analysis) a získajte ďalšie informácie.
- **Stroj s podpornými vektormi (SVM):** Typ modelu strojového učenia s učiteľom, ktorý sa používa na klasifikáciu, regresiu a detekciu odľahlých hodnôt. Model predstavuje nadrovina v priestore príznakov, ktorá pri klasifikácii slúži ako hranica a pri regresii ako priamka najlepšieho prispôsobenia. V SVM sa na transformáciu množiny údajov do priestoru s väčším počtom dimenzií zvyčajne používa jadrová funkcia, vďaka čomu sa dajú údaje ľahšie oddeliť. [Kliknite sem](https://en.wikipedia.org/wiki/Support-vector_machine) a získajte ďalšie informácie o SVM.
- **Regresor s podpornými vektormi (SVR):** Typ SVM, ktorý hľadá priamku najlepšieho prispôsobenia (ktorou je v prípade SVM nadrovina) na ktorej leží čo najväčší počet dátových bodov.

### Prečo SVR? [^1]

V predchádzajúcej lekcii ste sa dozvedeli o modeli ARIMA, čo je veľmi úspešná lineárna štatistická metóda na predpovedanie údajov časových radov. V mnohých prípadoch však údaje časových radov vykazujú *nelinearitu*, ktorú nemožno modelovať lineárnymi modelmi. V takých prípadoch je SVR úspešný pri predpovedaní časových radov, pretože SVM dokáže pri regresných úlohách zohľadniť nelinearitu údajov.

## Cvičenie – vytvorenie modelu SVR

Prvé kroky prípravy údajov sú rovnaké ako v predchádzajúcej lekcii o [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Otvorte [_/pracovný_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) priečinok tejto lekcie a nájdite súbor [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Spustite notebook a importujte potrebné knižnice:  [^2]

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

2. Načítajte údaje zo súboru `/data/energy.csv` do dátového rámca Pandas a prezrite si ich:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Vykreslite všetky dostupné údaje o energii od januára 2012 do decembra 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![celé údaje](../../../../translated_images/sk/full-data.a82ec9957e580e97.webp)

   Teraz vytvoríme náš model SVR.

### Vytvorenie trénovacej a testovacej množiny údajov

Pred vytvorením vstupných okien rozdeľte hodinové hodnoty podľa času. Trénujte na skorších hodnotách a testujte na neskorších. Zamiešanie hodnôt pred rozdelením by mohlo modelu umožniť učiť sa z dátumov, ktoré by v čase vytvorenia predpovede ešte len nastali. [^2]

1. Na trénovanie použite obdobie od 1. novembra do 29. decembra 2014. Posledných 48 hodín, teda 30. a 31. december, ponechajte na testovanie: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Znázornite rozdiely: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![trénovacie a testovacie údaje](../../../../translated_images/sk/train-test.ead0cecbfc341921.webp)



### Príprava údajov na trénovanie

Teraz je potrebné pripraviť údaje na trénovanie ich filtrovaním a škálovaním. Vyfiltrujte množinu údajov tak, aby obsahovala iba potrebné časové obdobia a stĺpce, a potom údaje škálujte, aby sa hodnoty nachádzali v intervale 0, 1.

1. Vyfiltrujte pôvodnú množinu údajov tak, aby pre každú množinu obsahovala iba vyššie uvedené časové obdobia a potrebný stĺpec „load“ spolu s dátumom: [^2]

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
   
2. Škálujte trénovacie údaje tak, aby boli v rozsahu (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Teraz škálujte testovacie údaje: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Vytvorenie údajov s časovými krokmi [^1]

V prípade SVR transformujete vstupné údaje do tvaru `[batch, timesteps]`. Teda zmeníte tvar existujúcich `train_data` a `test_data` tak, aby vznikla nová dimenzia označujúca časové kroky. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

V tomto príklade použijeme `timesteps = 5`. Vstupmi modelu sú teda údaje z prvých 4 časových krokov a výstupom budú údaje z 5. časového kroku.

```python
timesteps=5
```

Konverzia trénovacích údajov na 2D tenzor pomocou vnorenej komprehenzie zoznamu:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Konverzia testovacích údajov na 2D tenzor:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Výber vstupov a výstupov z trénovacích a testovacích údajov:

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

### Implementácia SVR [^1]

Teraz je čas implementovať SVR. Viac informácií o tejto implementácii nájdete v [tejto dokumentácii](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Pri implementácii postupujeme takto:

  1. Definujte model volaním `SVR()` a zadaním hyperparametrov modelu: kernel, gamma, c a epsilon
  2. Pripravte model na trénovanie pomocou údajov volaním funkcie `fit()` funkcie
  3. Vytvorte predpovede volaním funkcie `predict()` funkcie

Teraz vytvoríme model SVR. Použijeme [jadro RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)a nastavíme hyperparametre gamma, C a epsilon na hodnoty 0.5, 10 a 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Natrénovanie modelu na trénovacích údajoch [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Vytvorenie predpovedí modelu [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` obsahuje prispôsobené hodnoty: predpovede pre tie isté okná, z ktorých sa model učil. `y_test_pred` obsahuje 44 samostatných predpovedí na jednu hodinu dopredu. Každá využíva štyri predchádzajúce **pozorované** hodnoty zaťaženia, nejde teda o jedinú 44-hodinovú predpoveď.

### Vyhodnotenie modelu [^1]

Pri vyhodnocovaní najprv prevedieme údaje späť na pôvodnú mierku. Potom na kontrolu výkonnosti vykreslíme pôvodný a predpovedaný časový rad a vypíšeme aj hodnotu MAPE.

Preveďte predpovedaný a pôvodný výstup späť na pôvodnú mierku:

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

#### Kontrola výkonnosti modelu na trénovacích a testovacích údajoch [^1]

Z množiny údajov získame časové značky, ktoré zobrazíme na osi x grafu. Všimnite si, že ako vstup pre prvý výstup používame prvé ```timesteps-1``` hodnoty, takže časové značky výstupu začnú až po nich.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Vykreslite predpovede pre trénovacie údaje:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![predpoveď pre trénovacie údaje](../../../../translated_images/sk/train-data-predict.3c4ef4e78553104f.webp)

Vypíšte MAPE pre trénovacie údaje

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Vykreslite predpovede pre testovacie údaje

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![predpoveď pre testovacie údaje](../../../../translated_images/sk/test-data-predict.8afc47ee7e52874f.webp)

Vypíšte MAPE pre testovacie údaje

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Dosiahli by sme podobný výsledok, keby sme jednoducho predpovedali najnovšiu hodnotu zaťaženia? Pre každé testovacie okno použite jeho štvrtú hodnotu zaťaženia na predpovedanie piatej. Porovnajte MAPE tejto základnej predikcie s MAPE modelu SVR za rovnakých 44 testovacích hodín, pričom použite pôvodné jednotky zaťaženia.

### Kontrola výkonnosti modelu na celej množine údajov [^1]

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

![predpoveď pre celé údaje](../../../../translated_images/sk/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Graf celého časového radu vám pomôže nájsť obdobia, v ktorých model nezachytil zmeny zaťaženia. Jeho hodnota MAPE zahŕňa aj trénovacie údaje, preto na posúdenie toho, ako dobre model predpovedal neskoršie hodiny, použite samostatné skóre z testovania.

---

## 🚀Výzva

- Ak chcete vyskúšať rôzne nastavenia, vyhraďte poslednú časť trénovacieho obdobia na validáciu. Trénujte na skoršej časti a pomocou validačných hodín vyberte hodnoty gamma, C a epsilon. Testovacie obdobie si ponechajte na záverečné overenie po výbere nastavení. [Ďalšie informácie o týchto hyperparametroch](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Vyskúšajte pre model rôzne jadrové funkcie a analyzujte ich výkonnosť na množine údajov. Užitočný dokument nájdete [tu](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Vyskúšajte použiť rôzne hodnoty parametra `timesteps` určujúceho, ako ďaleko do minulosti sa má model pri predpovedaní pozrieť.

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Zhrnutie a samoštúdium

Cieľom tejto lekcie bolo predstaviť použitie SVR na predpovedanie časových radov. Viac informácií o SVR nájdete v [tomto blogovom príspevku](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Táto [dokumentácia knižnice scikit-learn](https://scikit-learn.org/stable/modules/svm.html) poskytuje podrobnejšie vysvetlenie SVM vo všeobecnosti, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) a tiež ďalšie podrobnosti o implementácii, napríklad o rôznych [jadrových funkciách](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) a ich parametroch.

## Zadanie

[Nový model SVR](assignment.md)



## Poďakovanie


[^1]: Text, kód a výstup v tejto časti poskytol [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Text, kód a výstup v tejto časti pochádzajú z [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->