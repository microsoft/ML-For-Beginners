# సపోర్ట్ వెక్టర్ రిగ్రెసర్‌తో టైమ్ సిరీస్ అంచనా

మునుపటి పాఠంలో, టైమ్ సిరీస్ అంచనాలు చేయడానికి ARIMA మోడల్‌ను ఎలా ఉపయోగించాలో నేర్చుకున్నారు. ఇప్పుడు నిరంతర డేటాను అంచనా వేయడానికి ఉపయోగించే రిగ్రెసర్ మోడల్ అయిన సపోర్ట్ వెక్టర్ రిగ్రెసర్ మోడల్‌ను పరిశీలించబోతున్నారు.

## [పాఠానికి ముందు క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## పరిచయం

ఈ పాఠంలో, దీనితో మోడళ్లను రూపొందించే ఒక నిర్దిష్ట విధానాన్ని మీరు తెలుసుకుంటారు [**ఎస్‌వీఎం**: **స**పోర్ట్ **వె**క్టర్ **మె**షిన్](https://en.wikipedia.org/wiki/Support-vector_machine) రిగ్రెషన్ కోసం, లేదా **SVR: సపోర్ట్ వెక్టర్ రిగ్రెసర్**. 

### టైమ్ సిరీస్ సందర్భంలో SVR [^1]

టైమ్ సిరీస్ అంచనాలో SVR ప్రాముఖ్యతను అర్థం చేసుకునే ముందు, మీరు తెలుసుకోవాల్సిన కొన్ని ముఖ్యమైన భావనలు ఇవి:

- **రిగ్రెషన్:** ఇచ్చిన ఇన్‌పుట్‌ల సమితి నుంచి నిరంతర విలువలను అంచనా వేయడానికి ఉపయోగించే పర్యవేక్షిత అభ్యసన పద్ధతి. గరిష్ఠ సంఖ్యలో డేటా పాయింట్లు ఉండేలా ఒక వక్రరేఖను అమర్చడం దీని లక్ష్యం (లేదా రేఖను) ఫీచర్ స్పేస్‌లో. [ఇక్కడ క్లిక్ చేయండి](https://en.wikipedia.org/wiki/Regression_analysis) మరింత సమాచారం కోసం.
- **సపోర్ట్ వెక్టర్ మెషిన్ (SVM):** వర్గీకరణ, రిగ్రెషన్, అలాగే అవుట్‌లయర్‌లను గుర్తించడానికి ఉపయోగించే ఒక రకమైన పర్యవేక్షిత మెషీన్ లెర్నింగ్ మోడల్. ఈ మోడల్ ఫీచర్ స్పేస్‌లోని హైపర్‌ప్లేన్. వర్గీకరణలో ఇది సరిహద్దుగా, రిగ్రెషన్‌లో ఉత్తమంగా సరిపోయే రేఖగా పనిచేస్తుంది. SVMలో, డేటాసెట్‌ను ఎక్కువ పరిమాణాలున్న స్పేస్‌కు మార్చడానికి సాధారణంగా కెర్నల్ ఫంక్షన్‌ను ఉపయోగిస్తారు; అప్పుడు వాటిని సులభంగా వేరు చేయవచ్చు. [ఇక్కడ క్లిక్ చేయండి](https://en.wikipedia.org/wiki/Support-vector_machine) SVMల గురించి మరింత సమాచారం కోసం.
- **సపోర్ట్ వెక్టర్ రిగ్రెసర్ (SVR):** ఉత్తమంగా సరిపోయే రేఖను కనుగొనే ఒక రకమైన SVM (SVMలో ఇది హైపర్‌ప్లేన్‌గా ఉంటుంది) మరియు ఇందులో గరిష్ఠ సంఖ్యలో డేటా పాయింట్లు ఉంటాయి.

### SVR ఎందుకు? [^1]

గత పాఠంలో, టైమ్ సిరీస్ డేటాను అంచనా వేయడానికి చాలా విజయవంతమైన గణాంక లీనియర్ పద్ధతి అయిన ARIMA గురించి నేర్చుకున్నారు. అయితే, అనేక సందర్భాల్లో టైమ్ సిరీస్ డేటాలో *నాన్‌లీనియారిటీ*, ఉంటుంది; దీన్ని లీనియర్ మోడళ్లతో మ్యాప్ చేయలేం. ఇలాంటి సందర్భాల్లో, రిగ్రెషన్ పనుల కోసం డేటాలోని నాన్‌లీనియారిటీని పరిగణనలోకి తీసుకునే SVM సామర్థ్యం వల్ల టైమ్ సిరీస్ అంచనాలో SVR విజయవంతమవుతుంది.

## వ్యాయామం - SVR మోడల్‌ను రూపొందించండి

డేటా తయారీలోని మొదటి కొన్ని దశలు, మునుపటి పాఠంలోని [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

ఈ పాఠంలోని [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) ఫోల్డర్‌ను తెరిచి, ఈ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) ఫైల్‌ను కనుగొనండి.[^2]

1. నోట్‌బుక్‌ను రన్ చేసి, అవసరమైన లైబ్రరీలను దిగుమతి చేసుకోండి:  [^2]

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

2. డేటాను ఈ `/data/energy.csv` ఫైల్ నుంచి లోడ్ చేసి, Pandas డేటాఫ్రేమ్‌లో ఉంచి పరిశీలించండి:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. జనవరి 2012 నుంచి డిసెంబర్ 2014 వరకు అందుబాటులో ఉన్న మొత్తం శక్తి డేటాను ప్లాట్ చేయండి: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![పూర్తి డేటా](../../../../translated_images/te/full-data.a82ec9957e580e97.webp)

   ఇప్పుడు, మన SVR మోడల్‌ను రూపొందిద్దాం.

### శిక్షణ మరియు పరీక్ష డేటాసెట్‌లను సృష్టించండి

ఇన్‌పుట్ విండోలను సృష్టించే ముందు, గంటవారీ రీడింగ్‌లను సమయం ఆధారంగా విభజించండి. ముందరి రీడింగ్‌లపై శిక్షణ ఇచ్చి, తరువాతి రీడింగ్‌లపై పరీక్షించండి. విభజనకు ముందు రీడింగ్‌లను షఫుల్ చేస్తే, అంచనా వేసే సమయానికి భవిష్యత్తులో ఉండే తేదీల నుంచి మోడల్ నేర్చుకునే అవకాశం ఉంది. [^2]

1. శిక్షణ కోసం నవంబర్ 1 నుంచి డిసెంబర్ 29, 2014 వరకు ఉన్న డేటాను ఉపయోగించండి. చివరి 48 గంటలైన డిసెంబర్ 30, 31 తేదీలను పరీక్ష కోసం ఉంచండి: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. తేడాలను దృశ్యరూపంలో చూడండి: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![శిక్షణ మరియు పరీక్ష డేటా](../../../../translated_images/te/train-test.ead0cecbfc341921.webp)



### శిక్షణ కోసం డేటాను సిద్ధం చేయండి

ఇప్పుడు, డేటాను ఫిల్టర్ చేసి స్కేల్ చేయడం ద్వారా శిక్షణ కోసం సిద్ధం చేయాలి. మీకు అవసరమైన సమయ వ్యవధులు, కాలమ్‌లు మాత్రమే ఉండేలా డేటాసెట్‌ను ఫిల్టర్ చేయండి; డేటా 0,1 మధ్య పరిధిలోకి వచ్చేలా స్కేల్ చేయండి.

1. ప్రతి సెట్‌లో పైన పేర్కొన్న సమయ వ్యవధులు మాత్రమే, అలాగే తేదీతో పాటు అవసరమైన 'load' కాలమ్ మాత్రమే ఉండేలా అసలు డేటాసెట్‌ను ఫిల్టర్ చేయండి: [^2]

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
   
2. శిక్షణ డేటాను పరిధిలో ఉండేలా స్కేల్ చేయండి (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. ఇప్పుడు, పరీక్ష డేటాను స్కేల్ చేయండి: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### టైమ్-స్టెప్‌లతో డేటాను సృష్టించండి [^1]

SVR కోసం, ఇన్‌పుట్ డేటాను ఈ రూపంలోకి మారుస్తారు `[batch, timesteps]`. కాబట్టి, ఉన్న `train_data` మరియు `test_data` వాటిని రీషేప్ చేసి, టైమ్‌స్టెప్‌లను సూచించే కొత్త పరిమాణాన్ని జోడిస్తారు. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

ఈ ఉదాహరణ కోసం, మనం తీసుకునేది `timesteps = 5`. కాబట్టి, మోడల్‌కు ఇన్‌పుట్‌లుగా మొదటి 4 టైమ్‌స్టెప్‌ల డేటా అందుతుంది; అవుట్‌పుట్‌గా 5వ టైమ్‌స్టెప్ డేటా వస్తుంది.

```python
timesteps=5
```

నెస్టెడ్ లిస్ట్ కాంప్రిహెన్షన్‌ను ఉపయోగించి శిక్షణ డేటాను 2D టెన్సర్‌గా మారుస్తున్నారు:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

పరీక్ష డేటాను 2D టెన్సర్‌గా మారుస్తున్నారు:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 శిక్షణ, పరీక్ష డేటా నుంచి ఇన్‌పుట్‌లు మరియు అవుట్‌పుట్‌లను ఎంచుకుంటున్నారు:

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

### SVRను అమలు చేయండి [^1]

ఇప్పుడు SVRను అమలు చేసే సమయం. ఈ అమలు గురించి మరింత చదవడానికి, మీరు [ఈ డాక్యుమెంటేషన్‌ను](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)చూడవచ్చు. మన అమలులో ఈ దశలను అనుసరిస్తాం:

  1. దీనిని పిలిచి మోడల్‌ను నిర్వచించండి `SVR()` మరియు కెర్నల్, గామా, c, ఎప్సిలాన్ అనే మోడల్ హైపర్‌పారామీటర్‌లను అందించండి
  2. దీనిని పిలిచి శిక్షణ డేటా కోసం మోడల్‌ను సిద్ధం చేయండి `fit()` ఫంక్షన్
  3. దీనిని పిలిచి అంచనాలు చేయండి `predict()` ఫంక్షన్

ఇప్పుడు మనం SVR మోడల్‌ను సృష్టిస్తాం. ఇక్కడ మనం ఉపయోగించేది [RBF కెర్నల్](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel); హైపర్‌పారామీటర్‌లు గామా, C, ఎప్సిలాన్‌లను వరుసగా 0.5, 10, 0.05గా సెట్ చేస్తాం.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### శిక్షణ డేటాతో మోడల్‌కు శిక్షణ ఇవ్వండి [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### మోడల్ అంచనాలను రూపొందించండి [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` లో మోడల్ నేర్చుకున్న అదే విండోల కోసం అమర్చిన విలువలు, అంటే అంచనాలు ఉంటాయి. `y_test_pred` లో 44 వేర్వేరు ఒక గంట ముందస్తు అంచనాలు ఉంటాయి. ప్రతి అంచనాకు ముందున్న నాలుగు **గమనించిన** లోడ్‌లను ఉపయోగిస్తారు; కాబట్టి ఇది ఒకే 44 గంటల అంచనా కాదు.

### మీ మోడల్‌ను మూల్యాంకనం చేయండి [^1]

మూల్యాంకనం కోసం, ముందుగా డేటాను అసలు స్కేల్‌కు తిరిగి మారుస్తాం. ఆపై పనితీరును తనిఖీ చేయడానికి, అసలు మరియు అంచనా వేసిన టైమ్ సిరీస్‌లను ప్లాట్ చేసి, MAPE ఫలితాన్ని కూడా ప్రింట్ చేస్తాం.

అంచనా వేసిన, అసలు అవుట్‌పుట్‌లను స్కేల్ చేయండి:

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

#### శిక్షణ మరియు పరీక్ష డేటాపై మోడల్ పనితీరును తనిఖీ చేయండి [^1]

మా ప్లాట్‌లో x-అక్షంపై చూపించడానికి డేటాసెట్ నుంచి టైమ్‌స్టాంప్‌లను తీసుకుంటాం. మొదటి అవుట్‌పుట్ కోసం మొదటి ```timesteps-1``` విలువలను ఇన్‌పుట్‌గా ఉపయోగిస్తున్నాం కాబట్టి, అవుట్‌పుట్‌ల టైమ్‌స్టాంప్‌లు వాటి తర్వాతి సమయం నుంచి ప్రారంభమవుతాయని గమనించండి.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

శిక్షణ డేటా కోసం అంచనాలను ప్లాట్ చేయండి:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![శిక్షణ డేటా అంచనా](../../../../translated_images/te/train-data-predict.3c4ef4e78553104f.webp)

శిక్షణ డేటా కోసం MAPEని ప్రింట్ చేయండి

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

పరీక్ష డేటా కోసం అంచనాలను ప్లాట్ చేయండి

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![పరీక్ష డేటా అంచనా](../../../../translated_images/te/test-data-predict.8afc47ee7e52874f.webp)

పరీక్ష డేటా కోసం MAPEని ప్రింట్ చేయండి

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

ఇటీవలి లోడ్‌ను మాత్రమే అంచనా వేస్తే కూడా ఇదే ఫలితం వస్తుందా? ప్రతి పరీక్ష విండోలో, ఐదవ లోడ్‌ను అంచనా వేయడానికి దాని నాలుగవ లోడ్‌ను ఉపయోగించండి. అసలు లోడ్ యూనిట్‌లలోని అదే 44 పరీక్ష గంటల కోసం ఈ బేస్‌లైన్ MAPEని, SVR MAPEతో పోల్చండి.

### పూర్తి డేటాసెట్‌పై మోడల్ పనితీరును తనిఖీ చేయండి [^1]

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

![పూర్తి డేటా అంచనా](../../../../translated_images/te/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



లోడ్‌లో మార్పులను మోడల్ గుర్తించని కాలాలను పూర్తి-సిరీస్ ప్లాట్‌తో గుర్తించవచ్చు. ఇందులోని MAPEలో శిక్షణ డేటా కూడా ఉంటుంది; కాబట్టి తరువాతి గంటలను మోడల్ ఎంత బాగా అంచనా వేసిందో తెలుసుకోవడానికి ప్రత్యేక పరీక్ష స్కోర్‌ను ఉపయోగించండి.

---

## 🚀సవాలు

- విభిన్న సెట్టింగ్‌లను ప్రయత్నించడానికి, శిక్షణ వ్యవధిలోని చివరి భాగాన్ని ధ్రువీకరణ కోసం కేటాయించండి. ముందరి భాగంపై శిక్షణ ఇచ్చి, గామా, C, ఎప్సిలాన్‌లను ఎంచుకోవడానికి ధ్రువీకరణ గంటలను ఉపయోగించండి. సెట్టింగ్‌లను ఎంచుకున్న తర్వాత తుది తనిఖీ కోసం పరీక్ష వ్యవధిని అలాగే ఉంచండి. [ఈ హైపర్‌పారామీటర్‌ల గురించి మరింత తెలుసుకోండి](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- మోడల్ కోసం వేర్వేరు కెర్నల్ ఫంక్షన్‌లను ఉపయోగించి, డేటాసెట్‌పై వాటి పనితీరును విశ్లేషించండి. ఉపయోగకరమైన డాక్యుమెంట్‌ను [ఇక్కడ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- వేర్వేరు విలువలను ఉపయోగించి ప్రయత్నించండి `timesteps` అంచనా వేయడానికి మోడల్ గతాన్ని ఎంతవరకు పరిశీలించాలో నిర్ణయించడానికి.

## [పాఠం తర్వాత క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## పునఃసమీక్ష మరియు స్వయంఅధ్యయనం

ఈ పాఠం టైమ్ సిరీస్ అంచనా కోసం SVR వినియోగాన్ని పరిచయం చేసింది. SVR గురించి మరింత చదవడానికి, మీరు [ఈ బ్లాగ్‌ను](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)చూడవచ్చు. ఈ [scikit-learn డాక్యుమెంటేషన్](https://scikit-learn.org/stable/modules/svm.html) సాధారణంగా SVMల గురించి మరింత సమగ్ర వివరణను అందిస్తుంది, [SVRల](https://scikit-learn.org/stable/modules/svm.html#regression) గురించి, అలాగే వివిధ [కెర్నల్ ఫంక్షన్‌లు](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) మరియు వాటి పారామీటర్‌లు వంటి ఇతర అమలు వివరాల గురించి కూడా వివరిస్తుంది.

## అసైన్‌మెంట్

[కొత్త SVR మోడల్](assignment.md)



## కృతజ్ఞతలు


[^1]: ఈ విభాగంలోని పాఠ్యం, కోడ్, అవుట్‌పుట్‌లను అందించినవారు [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: ఈ విభాగంలోని పాఠ్యం, కోడ్, అవుట్‌పుట్‌లు ఇక్కడి నుంచి తీసుకోబడ్డాయి [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->