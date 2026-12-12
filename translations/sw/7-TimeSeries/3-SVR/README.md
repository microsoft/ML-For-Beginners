# Utabiri wa Mfululizo wa Muda kwa kutumia Support Vector Regressor

Katika somo lililopita, ulijifunza jinsi ya kutumia modeli ya ARIMA kufanya utabiri wa mfululizo wa muda. Sasa utajifunza kuhusu modeli ya Support Vector Regressor, ambayo ni modeli ya urejeshi inayotumika kutabiri data endelevu.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Utangulizi

Katika somo hili, utajifunza njia mahususi ya kujenga modeli kwa kutumia [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) kwa ajili ya urejeshi, au **SVR: Kirejeshi cha Vekta ya Usaidizi**. 

### SVR katika muktadha wa mfululizo wa muda [^1]

Kabla ya kuelewa umuhimu wa SVR katika utabiri wa mfululizo wa muda, hapa kuna baadhi ya dhana muhimu unazohitaji kujua:

- **Urejeshi:** Mbinu ya ujifunzaji unaosimamiwa ya kutabiri thamani endelevu kutoka kwa seti fulani ya ingizo. Wazo ni kulinganisha mkunjo (au mstari) katika nafasi ya vipengele ambao una idadi kubwa zaidi ya pointi za data. [Bofya hapa](https://en.wikipedia.org/wiki/Regression_analysis) kwa maelezo zaidi.
- **Mashine ya Vekta ya Usaidizi (SVM):** Aina ya modeli ya ujifunzaji wa mashine unaosimamiwa inayotumika kwa uainishaji, urejeshi na ugunduzi wa thamani potovu. Modeli hii ni hiperndege katika nafasi ya vipengele, ambayo katika uainishaji hutumika kama mpaka, na katika urejeshi hutumika kama mstari unaolingana vizuri zaidi. Katika SVM, kwa kawaida hutumika kazi ya Kernel kubadilisha seti ya data kuwa nafasi yenye vipimo vingi zaidi, ili iweze kutenganishwa kwa urahisi. [Bofya hapa](https://en.wikipedia.org/wiki/Support-vector_machine) kwa maelezo zaidi kuhusu SVM.
- **Kirejeshi cha Vekta ya Usaidizi (SVR):** Aina ya SVM inayotafuta mstari unaolingana vizuri zaidi (ambao katika SVM ni hiperndege) wenye idadi kubwa zaidi ya pointi za data.

### Kwa nini SVR? [^1]

Katika somo lililopita ulijifunza kuhusu ARIMA, ambayo ni mbinu ya kitakwimu ya mstari iliyofanikiwa sana katika kutabiri data za mfululizo wa muda. Hata hivyo, katika hali nyingi, data za mfululizo wa muda huwa na *uhusiano usio wa mstari*, ambao hauwezi kuwakilishwa na modeli za mstari. Katika hali hizo, uwezo wa SVM wa kuzingatia uhusiano usio wa mstari kwenye data kwa kazi za urejeshi huifanya SVR ifanikiwe katika utabiri wa mfululizo wa muda.

## Zoezi - jenga modeli ya SVR

Hatua chache za kwanza za kutayarisha data ni sawa na zile za somo lililopita kuhusu [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Fungua [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) folda katika somo hili na utafute faili [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Endesha daftari na uingize maktaba zinazohitajika:  [^2]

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

2. Pakia data kutoka kwenye faili ya `/data/energy.csv` kwenye dataframe ya Pandas kisha uitazame:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Chora grafu ya data yote ya nishati inayopatikana kuanzia Januari 2012 hadi Desemba 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![data kamili](../../../../translated_images/sw/full-data.a82ec9957e580e97.webp)

   Sasa, tujenge modeli yetu ya SVR.

### Unda seti za mafunzo na majaribio

Sasa data yako imepakiwa, kwa hivyo unaweza kuigawa katika seti za mafunzo na majaribio. Kisha utarekebisha umbo la data ili kuunda seti ya data inayotegemea hatua za muda, ambayo itahitajika kwa SVR. Utaufunza modeli yako kwa kutumia seti ya mafunzo. Baada ya modeli kumaliza mafunzo, utatathmini usahihi wake kwenye seti ya mafunzo, seti ya majaribio, na kisha seti nzima ya data ili kuona utendaji wa jumla. Unahitaji kuhakikisha kuwa seti ya majaribio inahusu kipindi cha baadaye kuliko seti ya mafunzo, ili modeli isipate taarifa kutoka vipindi vya baadaye [^2] (hali inayojulikana kama *Kujifunza kupita kiasi*).

1. Tenga kipindi cha miezi miwili, kuanzia Septemba 1 hadi Oktoba 31, 2014, kwa ajili ya seti ya mafunzo. Seti ya majaribio itajumuisha kipindi cha miezi miwili kuanzia Novemba 1 hadi Desemba 31, 2014: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Onyesha tofauti hizo kwa mchoro: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![data ya mafunzo na majaribio](../../../../translated_images/sw/train-test.ead0cecbfc341921.webp)



### Tayarisha data kwa ajili ya mafunzo

Sasa unahitaji kutayarisha data kwa ajili ya mafunzo kwa kuchuja na kuongeza skeli ya data yako. Chuja seti yako ya data ili ijumuishwe vipindi na safu wima unazohitaji pekee, kisha ongeza skeli ili kuhakikisha data inawakilishwa katika kipimo cha 0,1.

1. Chuja seti ya data asilia ili ijumuishwe vipindi vilivyotajwa hapo juu kwa kila seti, na safu wima inayohitajika pekee, 'load', pamoja na tarehe: [^2]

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
   
2. Ongeza skeli ya data ya mafunzo ili iwe katika masafa ya (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Sasa, ongeza skeli ya data ya majaribio: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Unda data yenye hatua za muda [^1]

Kwa ajili ya SVR, unabadilisha data ya ingizo iwe katika umbo la `[batch, timesteps]`. Kwa hivyo, unarekebisha umbo la zilizopo `train_data` na `test_data` ili kuwe na kipimo kipya kinachorejelea hatua za muda. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Kwa mfano huu, tunatumia `timesteps = 5`. Kwa hiyo, ingizo za modeli ni data ya hatua 4 za kwanza za muda, na towe litakuwa data ya hatua ya 5 ya muda.

```python
timesteps=5
```

Kubadilisha data ya mafunzo kuwa tenzori ya 2D kwa kutumia ufafanuzi wa orodha zilizopachikwa:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Kubadilisha data ya majaribio kuwa tenzori ya 2D:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Kuchagua ingizo na matokeo kutoka kwenye data ya mafunzo na majaribio:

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

### Tekeleza SVR [^1]

Sasa ni wakati wa kutekeleza SVR. Ili kusoma zaidi kuhusu utekelezaji huu, unaweza kurejelea [hati hizi](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Kwa utekelezaji wetu, tunafuata hatua hizi:

  1. Fafanua modeli kwa kuita `SVR()` na kupitisha vigezo vya hiper vya modeli: kernel, gamma, c na epsilon
  2. Andaa modeli kwa ajili ya data ya mafunzo kwa kuita `fit()` kazi
  3. Fanya utabiri kwa kuita `predict()` kazi

Sasa tunaunda modeli ya SVR. Hapa tunatumia [kernel ya RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), na kuweka vigezo vya hiper gamma, C na epsilon kuwa 0.5, 10 na 0.05 mtawalia.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Linganisha modeli na data ya mafunzo [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Fanya utabiri kwa kutumia modeli [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

Umeunda SVR yako! Sasa tunahitaji kuitathmini.

### Tathmini modeli yako [^1]

Kwa tathmini, kwanza tutarejesha data kwenye kipimo chake cha awali. Kisha, ili kukagua utendaji, tutachora grafu za mfululizo wa muda wa asili na uliotabiriwa, na pia kuchapisha matokeo ya MAPE.

Rejesha skeli ya matokeo yaliyotabiriwa na ya asili:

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

#### Kagua utendaji wa modeli kwenye data ya mafunzo na majaribio [^1]

Tunatoa mihuri ya muda kutoka kwenye seti ya data ili kuionyesha kwenye mhimili wa x wa grafu yetu. Kumbuka kuwa tunatumia thamani za kwanza ```timesteps-1``` kama ingizo letu kwa towe la kwanza, kwa hivyo mihuri ya muda ya matokeo itaanza baada ya hapo.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Chora grafu ya utabiri wa data ya mafunzo:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![utabiri wa data ya mafunzo](../../../../translated_images/sw/train-data-predict.3c4ef4e78553104f.webp)

Chapisha MAPE ya data ya mafunzo

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Chora grafu ya utabiri wa data ya majaribio

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![utabiri wa data ya majaribio](../../../../translated_images/sw/test-data-predict.8afc47ee7e52874f.webp)

Chapisha MAPE ya data ya majaribio

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

🏆 Umepata matokeo mazuri sana kwenye seti ya data ya majaribio!

### Kagua utendaji wa modeli kwenye seti nzima ya data [^1]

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

![utabiri wa data kamili](../../../../translated_images/sw/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



🏆 Grafu nzuri sana, zinazoonyesha modeli yenye usahihi mzuri. Hongera!

---

## 🚀Changamoto

- Jaribu kurekebisha vigezo vya hiper (gamma, C, epsilon) unapounda modeli, kisha tathmini data ili kuona ni seti gani ya vigezo vya hiper inayotoa matokeo bora zaidi kwenye data ya majaribio. Ili kujua zaidi kuhusu vigezo hivi vya hiper, unaweza kurejelea hati [hapa](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel). 
- Jaribu kutumia kazi tofauti za kernel kwa modeli na uchanganue utendaji wake kwenye seti ya data. Hati yenye manufaa inapatikana [hapa](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Jaribu kutumia thamani tofauti za `timesteps` ili modeli iangalie nyuma kabla ya kufanya utabiri.

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Marudio na Kujisomea

Somo hili lililenga kutambulisha matumizi ya SVR katika utabiri wa mfululizo wa muda. Ili kusoma zaidi kuhusu SVR, unaweza kurejelea [makala hii ya blogu](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Hati hii [ya scikit-learn](https://scikit-learn.org/stable/modules/svm.html) ina maelezo ya kina zaidi kuhusu SVM kwa ujumla, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) na pia maelezo mengine ya utekelezaji kama vile [kazi tofauti za kernel](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) zinazoweza kutumika, pamoja na vigezo vyake.

## Kazi ya nyumbani

[Modeli mpya ya SVR](assignment.md)



## Shukrani


[^1]: Maandishi, msimbo na matokeo katika sehemu hii yamechangia na [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Maandishi, msimbo na matokeo katika sehemu hii vimechukuliwa kutoka [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->