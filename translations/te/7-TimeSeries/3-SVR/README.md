# సపోర్ట్ వెక్టర్ రిగ్రెసర్‌తో టైమ్ సిరీస్ అంచనా

మునుపటి పాఠంలో, టైమ్ సిరీస్ అంచనాలు చేయడానికి ARIMA మోడల్‌ను ఎలా ఉపయోగించాలో మీరు నేర్చుకున్నారు. ఇప్పుడు నిరంతర డేటాను అంచనా వేయడానికి ఉపయోగించే రిగ్రెసర్ మోడల్ అయిన సపోర్ట్ వెక్టర్ రిగ్రెసర్ మోడల్‌ను పరిశీలించబోతున్నారు.

## [ఉపన్యాసానికి ముందు క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## పరిచయం

ఈ పాఠంలో, రిగ్రెషన్ కోసం [**SVM**: **మ**ద్దతు **వె**క్టర్ **య**ంత్రం](https://en.wikipedia.org/wiki/Support-vector_machine)తో మోడళ్లను నిర్మించడానికి ఒక ప్రత్యేకమైన పద్ధతిని లేదా **SVR: సపోర్ట్ వెక్టర్ రిగ్రెసర్** గురించి తెలుసుకుంటారు.

### టైమ్ సిరీస్ సందర్భంలో SVR [^1]

టైమ్ సిరీస్ అంచనాలో SVR ప్రాముఖ్యతను అర్థం చేసుకునే ముందు, మీరు తెలుసుకోవాల్సిన కొన్ని ముఖ్యమైన భావనలు ఇవి:

- **రిగ్రెషన్:** ఇచ్చిన ఇన్‌పుట్‌ల సమితి నుంచి నిరంతర విలువలను అంచనా వేయడానికి ఉపయోగించే పర్యవేక్షిత అభ్యాస పద్ధతి. ఫీచర్ స్పేస్‌లో గరిష్ఠ సంఖ్యలో డేటా పాయింట్లకు సరిపోయే వక్రరేఖను (లేదా రేఖను) అమర్చడం దీని ఉద్దేశం. మరింత సమాచారం కోసం [ఇక్కడ క్లిక్ చేయండి](https://en.wikipedia.org/wiki/Regression_analysis).
- **సపోర్ట్ వెక్టర్ మెషీన్ (SVM):** వర్గీకరణ, రిగ్రెషన్ మరియు అవుట్‌లయర్‌ల గుర్తింపు కోసం ఉపయోగించే ఒక రకమైన పర్యవేక్షిత మెషిన్ లెర్నింగ్ మోడల్. ఈ మోడల్ ఫీచర్ స్పేస్‌లోని ఒక హైపర్‌ప్లేన్. వర్గీకరణలో ఇది సరిహద్దుగా, రిగ్రెషన్‌లో ఉత్తమంగా సరిపోయే రేఖగా పనిచేస్తుంది. SVMలో, డేటాసెట్‌ను ఎక్కువ పరిమాణాలు కలిగిన స్పేస్‌కు మార్చడానికి సాధారణంగా కెర్నల్ ఫంక్షన్‌ను ఉపయోగిస్తారు, తద్వారా వాటిని సులభంగా వేరు చేయవచ్చు. SVMల గురించి మరింత సమాచారం కోసం [ఇక్కడ క్లిక్ చేయండి](https://en.wikipedia.org/wiki/Support-vector_machine).
- **సపోర్ట్ వెక్టర్ రిగ్రెసర్ (SVR):** SVMలోని హైపర్‌ప్లేన్ అయిన ఉత్తమంగా సరిపోయే రేఖను కనుగొనడానికి ఉపయోగించే ఒక రకమైన SVM. ఈ రేఖ గరిష్ఠ సంఖ్యలో డేటా పాయింట్లకు సరిపోతుంది.

### SVR ఎందుకు? [^1]

గత పాఠంలో, టైమ్ సిరీస్ డేటాను అంచనా వేయడానికి అత్యంత విజయవంతమైన గణాంక సరళ పద్ధతైన ARIMA గురించి మీరు నేర్చుకున్నారు. అయితే, అనేక సందర్భాల్లో టైమ్ సిరీస్ డేటాలో *సరళేతరత* ఉంటుంది, దీనిని సరళ మోడళ్లతో మ్యాప్ చేయలేము. అటువంటి సందర్భాల్లో, రిగ్రెషన్ పనుల కోసం డేటాలోని సరళేతరతను పరిగణనలోకి తీసుకునే SVM సామర్థ్యం టైమ్ సిరీస్ అంచనాలో SVR విజయవంతం కావడానికి దోహదపడుతుంది.

## అభ్యాసం - SVR మోడల్‌ను రూపొందించండి

డేటా తయారీకి సంబంధించిన మొదటి కొన్ని దశలు [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)పై మునుపటి పాఠంలో ఉన్నవే.

ఈ పాఠంలోని [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) ఫోల్డర్‌ను తెరిచి, [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) ఫైల్‌ను కనుగొనండి.[^2]

1. నోట్‌బుక్‌ను రన్ చేసి, అవసరమైన లైబ్రరీలను దిగుమతి చేసుకోండి: [^2]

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

2. `/data/energy.csv` ఫైల్ నుంచి డేటాను Pandas డేటాఫ్రేమ్‌లోకి లోడ్ చేసి, పరిశీలించండి: [^2]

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

ఇప్పుడు మీ డేటా లోడ్ అయింది, కాబట్టి దాన్ని శిక్షణ మరియు పరీక్ష సమితులుగా విభజించవచ్చు. ఆ తర్వాత, SVRకు అవసరమైన టైమ్-స్టెప్ ఆధారిత డేటాసెట్‌ను సృష్టించడానికి మీరు డేటాను మళ్లీ ఆకృతీకరిస్తారు. మీ మోడల్‌కు శిక్షణ సమితిపై శిక్షణ ఇస్తారు. మోడల్ శిక్షణ పూర్తయిన తర్వాత, దాని మొత్తం పనితీరును తెలుసుకోవడానికి శిక్షణ సమితి, పరీక్ష సమితి, ఆపై పూర్తి డేటాసెట్‌పై దాని ఖచ్చితత్వాన్ని మూల్యాంకనం చేస్తారు. భవిష్యత్తు కాల వ్యవధుల నుంచి మోడల్‌కు సమాచారం అందకుండా చూసేందుకు, పరీక్ష సమితి శిక్షణ సమితి కంటే తరువాతి కాల వ్యవధిని కలిగి ఉండేలా చూసుకోవాలి [^2] (దీనిని *ఓవర్‌ఫిట్టింగ్* అంటారు).

1. సెప్టెంబర్ 1 నుంచి అక్టోబర్ 31, 2014 వరకు ఉన్న రెండు నెలల వ్యవధిని శిక్షణ సమితికి కేటాయించండి. పరీక్ష సమితిలో నవంబర్ 1 నుంచి డిసెంబర్ 31, 2014 వరకు ఉన్న రెండు నెలల వ్యవధి ఉంటుంది: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. తేడాలను దృశ్యరూపంలో చూపండి: [^2]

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

ఇప్పుడు, మీ డేటాను ఫిల్టర్ చేసి స్కేల్ చేయడం ద్వారా శిక్షణ కోసం సిద్ధం చేయాలి. మీకు అవసరమైన కాల వ్యవధులు, నిలువు వరుసలు మాత్రమే ఉండేలా డేటాసెట్‌ను ఫిల్టర్ చేయండి. డేటా 0,1 విరామంలోకి ప్రక్షేపించబడేలా స్కేల్ చేయండి.

1. ప్రతి సమితికి పైన పేర్కొన్న కాల వ్యవధులు మాత్రమే ఉండేలా, అలాగే తేదీతో పాటు అవసరమైన 'load' నిలువు వరుస మాత్రమే ఉండేలా అసలు డేటాసెట్‌ను ఫిల్టర్ చేయండి: [^2]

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

2. శిక్షణ డేటాను (0, 1) పరిధిలో ఉండేలా స్కేల్ చేయండి: [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```

4. ఇప్పుడు, పరీక్ష డేటాను స్కేల్ చేయండి: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### టైమ్-స్టెప్‌లతో డేటాను సృష్టించండి [^1]

SVR కోసం, ఇన్‌పుట్ డేటాను `[batch, timesteps]` రూపంలో ఉండేలా మారుస్తారు. అందువల్ల, ఇప్పటికే ఉన్న `train_data` మరియు `test_data`లను మళ్లీ ఆకృతీకరించి, టైమ్‌స్టెప్‌లను సూచించే కొత్త పరిమాణాన్ని చేర్చుతారు.

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

ఈ ఉదాహరణ కోసం, `timesteps = 5` తీసుకుంటాం. కాబట్టి, మోడల్‌కు ఇన్‌పుట్‌లు మొదటి 4 టైమ్‌స్టెప్‌ల డేటా, మరియు అవుట్‌పుట్ 5వ టైమ్‌స్టెప్ డేటా అవుతుంది.

```python
timesteps=5
```

నెస్టెడ్ లిస్ట్ కాంప్రిహెన్షన్ ఉపయోగించి శిక్షణ డేటాను 2D టెన్సర్‌గా మార్చడం:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

పరీక్ష డేటాను 2D టెన్సర్‌గా మార్చడం:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

శిక్షణ మరియు పరీక్ష డేటా నుంచి ఇన్‌పుట్‌లు, అవుట్‌పుట్‌లను ఎంచుకోవడం:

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

ఇప్పుడు, SVRను అమలు చేసే సమయం వచ్చింది. ఈ అమలు గురించి మరింత చదవడానికి, [ఈ డాక్యుమెంటేషన్](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)ను చూడండి. మా అమలులో, ఈ దశలను అనుసరిస్తాం:

  1. `SVR()`ను పిలిచి, kernel, gamma, c మరియు epsilon మోడల్ హైపర్‌పారామీటర్‌లను అందించడం ద్వారా మోడల్‌ను నిర్వచించండి
  2. `fit()` ఫంక్షన్‌ను పిలిచి శిక్షణ డేటా కోసం మోడల్‌ను సిద్ధం చేయండి
  3. `predict()` ఫంక్షన్‌ను పిలిచి అంచనాలు చేయండి

ఇప్పుడు ఒక SVR మోడల్‌ను సృష్టిస్తాం. ఇక్కడ [RBF కెర్నల్](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)ను ఉపయోగించి, gamma, C మరియు epsilon హైపర్‌పారామీటర్‌లను వరుసగా 0.5, 10 మరియు 0.05గా సెట్ చేస్తాం.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### శిక్షణ డేటాపై మోడల్‌ను ఫిట్ చేయండి [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### మోడల్ అంచనాలు చేయండి [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

మీరు మీ SVRను రూపొందించారు! ఇప్పుడు దాన్ని మూల్యాంకనం చేయాలి.

### మీ మోడల్‌ను మూల్యాంకనం చేయండి [^1]

మూల్యాంకనం కోసం, ముందుగా డేటాను తిరిగి అసలు స్కేల్‌కు మారుస్తాం. ఆపై, పనితీరును తనిఖీ చేయడానికి అసలు మరియు అంచనా వేసిన టైమ్ సిరీస్‌లను ప్లాట్ చేసి, MAPE ఫలితాన్ని కూడా ప్రింట్ చేస్తాం.

అంచనా వేసిన మరియు అసలు అవుట్‌పుట్‌ను తిరిగి స్కేల్ చేయండి:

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

మా ప్లాట్‌లోని x-అక్షంపై చూపించడానికి, డేటాసెట్ నుంచి టైమ్‌స్టాంప్‌లను తీసుకుంటాం. మొదటి అవుట్‌పుట్ కోసం మొదటి ```timesteps-1``` విలువలను ఇన్‌పుట్‌గా ఉపయోగిస్తున్నామని గమనించండి. కాబట్టి, అవుట్‌పుట్ కోసం టైమ్‌స్టాంప్‌లు ఆ తర్వాతి స్థానం నుంచి ప్రారంభమవుతాయి.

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

శిక్షణ డేటా కోసం MAPEను ప్రింట్ చేయండి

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

పరీక్ష డేటా కోసం MAPEను ప్రింట్ చేయండి

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

🏆 పరీక్ష డేటాసెట్‌పై మీ ఫలితం చాలా బాగుంది!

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



🏆 చాలా చక్కని ప్లాట్‌లు; మంచి ఖచ్చితత్వం ఉన్న మోడల్‌ను చూపిస్తున్నాయి. బాగా చేశారు!

---

## 🚀సవాలు

- మోడల్‌ను సృష్టించేటప్పుడు హైపర్‌పారామీటర్‌లను (gamma, C, epsilon) మార్చి, పరీక్ష డేటాపై ఏ హైపర్‌పారామీటర్‌ల సమితి ఉత్తమ ఫలితాలను ఇస్తుందో తెలుసుకోవడానికి డేటాపై మూల్యాంకనం చేయండి. ఈ హైపర్‌పారామీటర్‌ల గురించి మరింత తెలుసుకోవడానికి, [ఇక్కడ](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel) ఉన్న డాక్యుమెంట్‌ను చూడండి.
- మోడల్ కోసం వేర్వేరు కెర్నల్ ఫంక్షన్‌లను ఉపయోగించి, డేటాసెట్‌పై వాటి పనితీరును విశ్లేషించండి. ఉపయోగకరమైన డాక్యుమెంట్ [ఇక్కడ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) ఉంది.
- అంచనా వేయడానికి మోడల్ గతాన్ని పరిశీలించేలా, `timesteps` కోసం వేర్వేరు విలువలను ఉపయోగించి చూడండి.

## [ఉపన్యాసం తర్వాత క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## సమీక్ష & స్వీయ అధ్యయనం

ఈ పాఠం టైమ్ సిరీస్ అంచనా కోసం SVR వినియోగాన్ని పరిచయం చేయడానికి ఉద్దేశించబడింది. SVR గురించి మరింత చదవడానికి, [ఈ బ్లాగ్](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)ను చూడండి. ఈ [scikit-learn డాక్యుమెంటేషన్](https://scikit-learn.org/stable/modules/svm.html) సాధారణంగా SVMల గురించి, [SVRల](https://scikit-learn.org/stable/modules/svm.html#regression) గురించి, అలాగే ఉపయోగించగల వివిధ [కెర్నల్ ఫంక్షన్‌లు](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) మరియు వాటి పరామితులు వంటి ఇతర అమలు వివరాల గురించి మరింత సమగ్రమైన వివరణను అందిస్తుంది.

## అసైన్‌మెంట్

[కొత్త SVR మోడల్](assignment.md)



## కృతజ్ఞతలు


[^1]: ఈ విభాగంలోని వచనం, కోడ్ మరియు అవుట్‌పుట్‌ను [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD) అందించారు
[^2]: ఈ విభాగంలోని వచనం, కోడ్ మరియు అవుట్‌పుట్ [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA) నుంచి తీసుకోబడ్డాయి

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->