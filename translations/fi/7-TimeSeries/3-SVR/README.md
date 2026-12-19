# Aikasarjojen ennustaminen tukivektoriregressiolla

Edellisessä oppitunnissa opit käyttämään ARIMA-mallia aikasarjojen ennustamiseen. Nyt tarkastelet tukivektoriregressiomallia, jolla ennustetaan jatkuvia arvoja.

## [Oppituntia edeltävä tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Johdanto

Tällä oppitunnilla tutustut tiettyyn tapaan rakentaa malleja käyttäen [**SVM**: **T**ukivektori **K**one **O**ppimista](https://en.wikipedia.org/wiki/Support-vector_machine) regressioon eli **SVR: tukivektoriregressio**. 

### SVR aikasarjojen yhteydessä [^1]

Ennen kuin perehdymme SVR:n merkitykseen aikasarjojen ennustamisessa, tässä on muutamia tärkeitä käsitteitä, jotka sinun on hyvä tuntea:

- **Regressio:** Ohjatun oppimisen menetelmä, jolla ennustetaan jatkuvia arvoja annettujen syötteiden perusteella. Tavoitteena on sovittaa käyrä (tai suora) piirreavaruuteen siten, että se sisältää mahdollisimman monta datapistettä. [Napsauta tästä](https://en.wikipedia.org/wiki/Regression_analysis) saadaksesi lisätietoja.
- **Tukivektorikone (SVM):** Ohjatun koneoppimisen malli, jota käytetään luokitteluun, regressioon ja poikkeamien tunnistamiseen. Malli on piirreavaruudessa oleva hypertaso, joka toimii luokittelussa rajana ja regressiossa parhaiten sopivana suorana. SVM:ssä ytimen funktiolla muunnetaan tietojoukko yleensä useampiulotteiseen avaruuteen, jotta pisteet voidaan erottaa toisistaan helpommin. [Napsauta tästä](https://en.wikipedia.org/wiki/Support-vector_machine) saadaksesi lisätietoja SVM:istä.
- **Tukivektoriregressio (SVR):** SVM:n tyyppi, jolla etsitään parhaiten sopiva suora (joka on SVM:ssä hypertaso) ja sisältää mahdollisimman monta datapistettä.

### Miksi SVR? [^1]

Edellisessä oppitunnissa opit ARIMA-mallista, joka on erittäin toimiva tilastollinen lineaarinen menetelmä aikasarjatietojen ennustamiseen. Monissa tapauksissa aikasarjatiedoissa on kuitenkin *epälineaarisuutta*, jota ei voida mallintaa lineaarisilla malleilla. Tällaisissa tapauksissa SVM:n kyky ottaa huomioon datan epälineaarisuus regressiotehtävissä tekee SVR:stä toimivan menetelmän aikasarjojen ennustamiseen.

## Harjoitus – rakenna SVR-malli

Datan valmistelun ensimmäiset vaiheet ovat samat kuin edellisessä oppitunnissa, jossa käsiteltiin [ARIMA-mallia](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Avaa tämän oppitunnin [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) -kansio ja etsi [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) -tiedosto.[^2]

1. Suorita muistikirja ja tuo tarvittavat kirjastot:  [^2]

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

2. Lataa data `/data/energy.csv` tiedostosta Pandas DataFrameen ja tarkastele sitä:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Piirrä kaikki saatavilla olevat energiankulutustiedot tammikuusta 2012 joulukuuhun 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![koko data](../../../../translated_images/fi/full-data.a82ec9957e580e97.webp)

   Rakennetaan nyt SVR-malli.

### Luo koulutus- ja testijoukot

Jaa tuntikohtaiset lukemat ajan mukaan ennen syöteikkunoiden luomista. Kouluta mallia aiemmilla lukemilla ja testaa sitä myöhemmillä. Lukemien sekoittaminen ennen jakoa voisi johtaa siihen, että malli oppii päivämääristä, jotka olivat ennustehetkellä vielä tulevaisuudessa. [^2]

1. Käytä koulutukseen ajanjaksoa 1. marraskuuta–29. joulukuuta 2014. Jätä viimeiset 48 tuntia, 30. ja 31. joulukuuta, testaukseen: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Havainnollista erot: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![koulutus- ja testidata](../../../../translated_images/fi/train-test.ead0cecbfc341921.webp)



### Valmistele data koulutusta varten

Seuraavaksi valmistele data koulutusta varten suodattamalla ja skaalaamalla se. Suodata tietojoukko sisältämään vain tarvitsemasi ajanjaksot ja sarakkeet sekä skaalaa data niin, että sen arvot ovat välillä 0–1.

1. Suodata alkuperäisestä tietojoukosta mukaan vain edellä mainitut ajanjaksot kullekin joukolle sekä tarvittava 'load'-sarake ja päivämäärä: [^2]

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
   
2. Skaalaa koulutusdata välille (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Skaalaa nyt testidata: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Luo data aikaväleineen [^1]

SVR:ää varten muunna syötedata muotoon `[batch, timesteps]`. Muotoile olemassa olevat `train_data` ja `test_data` niin, että mukana on uusi ulottuvuus, joka ilmaisee aikavälit. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Tässä esimerkissä käytämme arvoa `timesteps = 5`. Mallin syötteitä ovat siis neljän ensimmäisen aikavälin data, ja tulosteena on viidennen aikavälin data.

```python
timesteps=5
```

Muunna koulutusdata 2D-tensoriksi sisäkkäisellä listakoostamisella:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Muunna testidata 2D-tensoriksi:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Valitse syötteet ja tulosteet koulutus- ja testidatasta:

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

### Toteuta SVR [^1]

Nyt on aika toteuttaa SVR. Lisätietoja toteutuksesta saat tutustumalla [tähän dokumentaatioon](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Toteutamme mallin seuraavasti:

  1. Määritä malli kutsumalla `SVR()` ja välittämällä sille mallin hyperparametrit: kernel, gamma, c ja epsilon
  2. Valmistele malli koulutusdataa varten kutsumalla `fit()` -funktiota
  3. Tee ennusteet kutsumalla `predict()` -funktiota

Luodaan nyt SVR-malli. Käytämme tässä [RBF-ydintä](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)ja asetamme hyperparametreiksi gamman, C:n ja epsilonin arvot 0,5, 10 ja 0,05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Sovita malli koulutusdataan [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Tee mallin ennusteet [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` sisältää sovitetut arvot eli ennusteet samoille aikaikkunoille, joista malli oppi. `y_test_pred` sisältää 44 erillistä tunnin päähän tehtyä ennustetta. Kussakin käytetään neljää edeltävää **havaittua** kuormitusarvoa, joten kyseessä ei ole yksi 44 tunnin ennuste.

### Arvioi mallisi [^1]

Arviointia varten palautamme ensin datan alkuperäiseen mittakaavaan. Sen jälkeen tarkastelemme mallin suorituskykyä piirtämällä alkuperäisen ja ennustetun aikasarjan sekä tulostamalla MAPE-arvon.

Palauta ennustettu ja alkuperäinen tuloste alkuperäiseen mittakaavaan:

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

#### Tarkista mallin suorituskyky koulutus- ja testidatalla [^1]

Poimimme tietojoukosta aikaleimat kuvaajan x-akselia varten. Huomaa, että käytämme ensimmäisiä ```timesteps-1``` arvoja ensimmäisen tulosteen syötteinä, joten tulosteen aikaleimat alkavat niiden jälkeen.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Piirrä koulutusdatan ennusteet:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![koulutusdatan ennuste](../../../../translated_images/fi/train-data-predict.3c4ef4e78553104f.webp)

Tulosta koulutusdatan MAPE-arvo

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Piirrä testidatan ennusteet

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![testidatan ennuste](../../../../translated_images/fi/test-data-predict.8afc47ee7e52874f.webp)

Tulosta testidatan MAPE-arvo

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Olisiko pelkkä viimeisimmän kuormitusarvon ennustaminen yhtä hyvä tapa? Käytä kussakin testi-ikkunassa neljättä kuormitusarvoa viidennen ennustamiseen. Vertaa tämän vertailutason MAPE-arvoa SVR:n MAPE-arvoon samoilla 44 testitunnilla ja alkuperäisissä kuormitusyksiköissä.

### Tarkista mallin suorituskyky koko tietojoukolla [^1]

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

![koko datan ennuste](../../../../translated_images/fi/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Koko aikasarjan kuvaajasta näet, missä mallilta jää kuormituksen muutoksia havaitsematta. Sen MAPE-arvo sisältää koulutusdatan, joten arvioi myöhempien tuntien ennustamista erillisen testituloksen avulla.

---

## 🚀Haaste

- Kokeile eri asetuksia varaamalla koulutusjakson loppuosa validointia varten. Sovita malli jakson aiempaan osaan ja valitse gamman, C:n ja epsilonin arvot validointituntien avulla. Käytä testijaksoa lopulliseen tarkistukseen vasta valittuasi asetukset. [Lue lisää näistä hyperparametreista](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Kokeile mallissa eri kernel-funktioita ja analysoi niiden suorituskykyä tietojoukossa. Hyödyllinen dokumentti löytyy [täältä](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Kokeile käyttää mallissa eri arvoja parametrille `timesteps` joka määrittää, kuinka pitkältä ajalta malli tarkastelee aiempaa dataa ennustaessaan.

## [Oppitunnin jälkeinen tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Kertaus ja itsenäinen opiskelu

Tällä oppitunnilla esiteltiin SVR:n käyttöä aikasarjojen ennustamisessa. Lisätietoja SVR:stä löydät tutustumalla [tähän blogikirjoitukseen](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Tämä [scikit-learn-dokumentaatio](https://scikit-learn.org/stable/modules/svm.html) sisältää kattavamman yleiskatsauksen SVM:istä, [SVR:stä](https://scikit-learn.org/stable/modules/svm.html#regression) sekä muista toteutuksen yksityiskohdista, kuten erilaisista [kernelfunktioista](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) ja niiden parametreista.

## Tehtävä

[Uusi SVR-malli](assignment.md)



## Tekijät


[^1]: Tämän osion teksti, koodi ja tulosteet ovat peräisin käyttäjältä [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Tämän osion teksti, koodi ja tulosteet on poimittu lähteestä [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->