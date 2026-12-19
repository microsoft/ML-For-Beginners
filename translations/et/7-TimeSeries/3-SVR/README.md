# Aegridade prognoosimine tugivektorregressoriga

Eelmises õppetükis õppisite, kuidas kasutada ARIMA-mudelit aegridade ennustamiseks. Nüüd vaatleme tugivektorregressori mudelit, mida kasutatakse pidevate andmete ennustamiseks.

## [Loengueelne test](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Sissejuhatus

Selles õppetükis tutvute ühe kindla viisiga, kuidas koostada mudeleid, kasutades [**SVM-i**: **T**ugivektor **V**ektor **M**asinat](https://en.wikipedia.org/wiki/Support-vector_machine) regressiooniks ehk **SVR-i ehk tugivektorregressoriga**. 

### SVR aegridade kontekstis [^1]

Enne SVR-i olulisuse mõistmist aegridade ennustamisel tutvuge mõne tähtsa mõistega:

- **Regressioon:** Juhendatud õppe meetod pidevate väärtuste ennustamiseks etteantud sisendite põhjal. Eesmärk on sobitada kõver (või sirge) tunnusruumis nii, et see läbiks võimalikult palju andmepunkte. [Klõpsake siin](https://en.wikipedia.org/wiki/Regression_analysis) lisateabe saamiseks.
- **Tugivektormasin (SVM):** Juhendatud masinõppe mudel, mida kasutatakse klassifitseerimiseks, regressiooniks ja erindite tuvastamiseks. Mudel on tunnusruumis hüpertasand, mis toimib klassifitseerimise puhul piirina ja regressiooni puhul kõige paremini sobituva sirgena. SVM-is kasutatakse andmestiku suurema mõõtmete arvuga ruumi teisendamiseks tavaliselt tuumafunktsiooni, et andmeid oleks lihtsam eraldada. [Klõpsake siin](https://en.wikipedia.org/wiki/Support-vector_machine) lisateabe saamiseks SVM-ide kohta.
- **Tugivektorregressor (SVR):** SVM-i tüüp, millega leitakse kõige paremini sobituv sirge (mis on SVM-i puhul hüpertasand) ja läbib võimalikult palju andmepunkte.

### Miks SVR? [^1]

Eelmises õppetükis tutvusite ARIMA-ga, mis on väga edukas statistiline lineaarne meetod aegridade andmete prognoosimiseks. Paljudel juhtudel on aegridade andmed aga *mittelineaarsed*, ning lineaarsed mudelid ei suuda neid esitada. Sellistel juhtudel muudab SVM-i võime arvestada regressiooniülesannetes andmete mittelineaarsusega SVR-i aegridade prognoosimisel edukaks.

## Harjutus – SVR-mudeli koostamine

Andmete ettevalmistamise esimesed sammud on samad mis eelmises õppetükis, kus käsitleti [ARIMA-t](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Avage selle õppetüki [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) kaust ja leidke sealt fail [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Käivitage märkmik ja importige vajalikud teegid:  [^2]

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

2. Laadige andmed failist `/data/energy.csv` Pandas DataFrame'i ja vaadake neid:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Kujutage graafikul kõiki saadaolevaid energiaandmeid perioodist jaanuar 2012 kuni detsember 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![täielikud andmed](../../../../translated_images/et/full-data.a82ec9957e580e97.webp)

   Nüüd koostame SVR-mudeli.

### Treening- ja testandmestike loomine

Jagage tunnipõhised näidud aja järgi enne sisendakende loomist. Treenige varasemate näitudega ja testige hilisematega. Näitude juhuslik segamine enne jagamist võib lasta mudelil õppida kuupäevadest, mis prognoosi tegemise ajal olid alles tulevikus. [^2]

1. Kasutage treenimiseks perioodi 1. novembrist kuni 29. detsembrini 2014. Jätke testimiseks viimased 48 tundi ehk 30. ja 31. detsember: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Kujutage erinevusi: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![treening- ja testandmed](../../../../translated_images/et/train-test.ead0cecbfc341921.webp)



### Andmete ettevalmistamine treenimiseks

Nüüd tuleb andmed treenimiseks ette valmistada, filtreerides ja skaleerides neid. Filtreerige andmestikku, et kaasata ainult vajalikud ajavahemikud ja veerud, ning skaleerige andmed nii, et nende väärtused jääksid vahemikku 0–1.

1. Filtreerige algset andmestikku nii, et iga komplekt sisaldaks ainult eespool nimetatud ajavahemikke ning vajalikku veergu „load“ ja kuupäeva: [^2]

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
   
2. Skaleerige treeningandmed vahemikku (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Nüüd skaleerige testandmed: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Ajasammudega andmete loomine [^1]

SVR-i jaoks teisendate sisendandmed järgmisele kujule `[batch, timesteps]`. Seega kujundate olemasolevad andmed ümber `train_data` ja `test_data` nii, et tekiks uus mõõde, mis tähistab ajasamme. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Selles näites kasutame väärtust `timesteps = 5`. Seega on mudeli sisenditeks andmed nelja esimese ajasammu kohta ja väljundiks viienda ajasammu andmed.

```python
timesteps=5
```

Treeningandmete teisendamine 2D-tensoriks pesastatud list comprehension'i abil:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Testandmete teisendamine 2D-tensoriks:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Treening- ja testandmetest sisendite ja väljundite valimine:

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

### SVR-i rakendamine [^1]

Nüüd on aeg SVR-i rakendada. Selle rakenduse kohta lisateabe saamiseks vaadake [seda dokumentatsiooni](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Rakendamisel järgime järgmisi samme:

  1. Määratlege mudel, kutsudes välja `SVR()` ja edastades mudeli hüperparameetrid: kernel, gamma, c ja epsilon
  2. Valmistage mudel treeningandmete jaoks ette, kutsudes välja `fit()` funktsiooni
  3. Tehke ennustused, kutsudes välja `predict()` funktsiooni

Nüüd loome SVR-mudeli. Kasutame [RBF-tuuma](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)ning määrame hüperparameetrite gamma, C ja epsilon väärtusteks vastavalt 0,5, 10 ja 0,05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Mudelile treeningandmete sobitamine [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Mudeliga ennustuste tegemine [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` sisaldab sobitatud väärtusi ehk ennustusi samade akende kohta, mille põhjal mudel õppis. `y_test_pred` sisaldab 44 eraldi ühe tunni võrra ette tehtud prognoosi. Iga prognoos kasutab nelja eelnevat **vaadeldud** koormusväärtust, seega pole tegemist ühe 44-tunnise prognoosiga.

### Mudeli hindamine [^1]

Hindamiseks skaleerime esmalt andmed tagasi algsesse skaalasse. Seejärel joonistame toimivuse kontrollimiseks algse ja ennustatud aegrida ning kuvame ka MAPE tulemuse.

Skaleerige ennustatud ja algne väljund tagasi:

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

#### Mudeli toimivuse kontrollimine treening- ja testandmetel [^1]

Võtame ajatemplid andmestikust, et kuvada need graafiku x-teljel. Pange tähele, et kasutame esimese väljundi sisendina esimesi ```timesteps-1``` väärtusi, seega algavad väljundi ajatemplid pärast neid.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Kujutage treeningandmete ennustusi:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![treeningandmete ennustus](../../../../translated_images/et/train-data-predict.3c4ef4e78553104f.webp)

Kuvage treeningandmete MAPE

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Kujutage testandmete ennustusi

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![testandmete ennustus](../../../../translated_images/et/test-data-predict.8afc47ee7e52874f.webp)

Kuvage testandmete MAPE

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Kas lihtsalt viimase koormusväärtuse ennustamine annaks sama hea tulemuse? Kasutage iga testakna puhul neljandat koormusväärtust viienda ennustamiseks. Võrrelge selle baastaseme MAPE-t SVR-i MAPE-ga samade 44 testtunni puhul, kasutades algseid koormusühikuid.

### Mudeli toimivuse kontrollimine kogu andmestikul [^1]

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

![täielike andmete ennustus](../../../../translated_images/et/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Kogu aegrida kujutav graafik aitab märgata ajavahemikke, kus mudel ei taba koormuse muutusi. Selle MAPE sisaldab ka treeningandmeid, seega hinnake mudeli hilisemate tundide prognoosivõimet eraldi testtulemuse põhjal.

---

## 🚀Väljakutse

- Erinevate seadistuste proovimiseks jätke treeningperioodi viimane osa valideerimiseks. Treenige mudelit varasema perioodi põhjal ning valige valideerimistundide abil gamma, C ja epsilon väärtused. Pärast seadistuste valimist jätke testperiood lõplikuks kontrolliks. [Lugege nende hüperparameetrite kohta lähemalt](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Proovige mudelis erinevaid tuumafunktsioone ja analüüsige nende toimivust andmestikul. Abiks oleva dokumendi leiate [siit](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Proovige mudeli jaoks erinevaid `timesteps` väärtusi, et määrata, kui kaugele tagasi ennustamisel vaadata.

## [Loengujärgne test](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Kokkuvõte ja iseseisev õpe

Selle õppetüki eesmärk oli tutvustada SVR-i kasutamist aegridade prognoosimisel. SVR-i kohta lisateabe saamiseks vaadake [seda blogipostitust](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). See [scikit-learni dokumentatsioon](https://scikit-learn.org/stable/modules/svm.html) annab põhjalikuma selgituse SVM-ide kohta üldiselt, [SVR-ide](https://scikit-learn.org/stable/modules/svm.html#regression) ning ka muude rakenduse üksikasjade, näiteks erinevate [tuumafunktsioonide](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) ja nende parameetrite kohta.

## Ülesanne

[Uus SVR-mudel](assignment.md)



## Autorid


[^1]: Selle jaotise teksti, koodi ja väljundi panustas [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Selle jaotise tekst, kood ja väljund pärinevad allikast [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->