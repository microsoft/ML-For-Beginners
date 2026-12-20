# ஆதரவு திசையன் பின்னடைவைப் பயன்படுத்திய காலத் தொடர் முன்னறிவிப்பு

முந்தைய பாடத்தில், காலத் தொடர் கணிப்புகளைச் செய்ய ARIMA மாதிரியை எவ்வாறு பயன்படுத்துவது என்பதை நீங்கள் கற்றீர்கள். இப்போது, தொடர்ச்சியான தரவைக் கணிக்கப் பயன்படும் பின்னடைவு மாதிரியான Support Vector Regressor மாதிரியைப் பார்ப்பீர்கள்.

## [பாடத்திற்கு முந்தைய வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## அறிமுகம்

இந்தப் பாடத்தில், மாதிரிகளை உருவாக்குவதற்கான ஒரு குறிப்பிட்ட வழியை நீங்கள் அறிந்துகொள்வீர்கள் [**SVM**: **ஆ**தரவு **தி**சையன் **இ**யந்திரம்](https://en.wikipedia.org/wiki/Support-vector_machine) பின்னடைவுக்காக; அல்லது **SVR: ஆதரவு திசையன் பின்னடைவு**. 

### காலத் தொடர்களின் சூழலில் SVR [^1]

காலத் தொடர் கணிப்பில் SVR-இன் முக்கியத்துவத்தைப் புரிந்துகொள்வதற்கு முன், நீங்கள் தெரிந்துகொள்ள வேண்டிய சில முக்கியக் கருத்துகள் இங்கே:

- **பின்னடைவு:** கொடுக்கப்பட்ட உள்ளீடுகளின் தொகுப்பிலிருந்து தொடர்ச்சியான மதிப்புகளைக் கணிக்கப் பயன்படும் மேற்பார்வைக் கற்றல் நுட்பம். தரவுப் புள்ளிகளில் அதிகபட்ச எண்ணிக்கையைக் கொண்ட ஒரு வளைவைப் பொருத்துவதே இதன் நோக்கம் (அல்லது கோட்டை) அம்ச வெளியில். [இங்கே சொடுக்கவும்](https://en.wikipedia.org/wiki/Regression_analysis) மேலும் தகவலுக்கு.
- **ஆதரவு திசையன் இயந்திரம் (SVM):** வகைப்பாடு, பின்னடைவு மற்றும் புறநிலை மதிப்புகளைக் கண்டறிதல் ஆகியவற்றுக்குப் பயன்படுத்தப்படும் ஒரு வகை மேற்பார்வை இயந்திரக் கற்றல் மாதிரி. இந்த மாதிரி அம்ச வெளியில் ஒரு மிகைத் தளமாகும்; வகைப்பாட்டில் இது எல்லையாகவும், பின்னடைவில் சிறந்த பொருத்தக் கோடாகவும் செயல்படுகிறது. SVM-இல், தரவுத்தொகுப்பை அதிக பரிமாணங்களைக் கொண்ட வெளிக்கு மாற்ற பொதுவாக கர்னல் செயல்பாடு பயன்படுத்தப்படுகிறது; இதனால் அவற்றை எளிதில் பிரிக்க முடியும். [இங்கே சொடுக்கவும்](https://en.wikipedia.org/wiki/Support-vector_machine) SVM-கள் பற்றிய மேலும் தகவலுக்கு.
- **ஆதரவு திசையன் பின்னடைவு (SVR):** சிறந்த பொருத்தக் கோட்டைக் கண்டறியும் ஒரு வகை SVM (SVM-இல் இது ஒரு மிகைத் தளமாக இருக்கும்) அதிகபட்ச எண்ணிக்கையிலான தரவுப் புள்ளிகளைக் கொண்டிருக்கும்.

### SVR ஏன்? [^1]

கடந்த பாடத்தில், காலத் தொடர் தரவைக் கணிப்பதற்கான மிகவும் வெற்றிகரமான புள்ளியியல் நேரியல் முறையான ARIMA பற்றி கற்றீர்கள். இருப்பினும், பல சூழல்களில் காலத் தொடர் தரவுகளில் *நேரியல்பற்ற தன்மை*, இருக்கும்; இதனை நேரியல் மாதிரிகளால் கையாள முடியாது. இத்தகைய சூழல்களில், பின்னடைவு பணிகளுக்காகத் தரவின் நேரியல்பற்ற தன்மையைக் கருத்தில் கொள்ளும் SVM-இன் திறன், காலத் தொடர் முன்னறிவிப்பில் SVR-ஐ வெற்றிகரமாக்குகிறது.

## பயிற்சி - SVR மாதிரியை உருவாக்குதல்

தரவைத் தயாரிப்பதற்கான முதல் சில படிகள், முந்தைய பாடத்தில் உள்ள [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

இந்தப் பாடத்திலுள்ள [_/வேலை_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) கோப்புறையைத் திறந்து, [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) கோப்பைக் கண்டறியவும்.[^2]

1. நோட்புக்கை இயக்கி, தேவையான நூலகங்களை இறக்குமதி செய்யவும்:  [^2]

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

2. தரவைக் `/data/energy.csv` கோப்பிலிருந்து ஏற்றி, Pandas தரவுச்சட்டகத்தில் வைத்து ஆய்வு செய்யவும்:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. ஜனவரி 2012 முதல் டிசம்பர் 2014 வரை கிடைக்கும் அனைத்து ஆற்றல் தரவுகளையும் வரைபடமாக்கவும்: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![முழுத் தரவு](../../../../translated_images/ta/full-data.a82ec9957e580e97.webp)

   இப்போது, நமது SVR மாதிரியை உருவாக்குவோம்.

### பயிற்சி மற்றும் சோதனைத் தரவுத்தொகுப்புகளை உருவாக்குதல்

உள்ளீட்டு சாளரங்களை உருவாக்குவதற்கு முன், மணிநேர அளவீடுகளை நேரத்தின் அடிப்படையில் பிரிக்கவும். முந்தைய அளவீடுகளில் பயிற்சியளித்து, பிந்தையவற்றில் சோதிக்கவும். பிரிப்பதற்கு முன் அளவீடுகளைக் கலந்தால், முன்னறிவிப்பு செய்யப்பட்டிருக்கும் நேரத்தில் எதிர்காலத்தில்தான் கிடைத்திருக்கக்கூடிய தேதிகளிலிருந்து மாதிரி கற்றுக்கொள்ளக்கூடும். [^2]

1. 2014 நவம்பர் 1 முதல் டிசம்பர் 29 வரையிலான தரவைப் பயிற்சிக்குப் பயன்படுத்தவும். இறுதி 48 மணிநேரங்களான டிசம்பர் 30 மற்றும் 31 ஆகியவற்றைச் சோதனைக்காக வைத்திருக்கவும்: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. வேறுபாடுகளைப் பார்வையிடவும்: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![பயிற்சி மற்றும் சோதனைத் தரவு](../../../../translated_images/ta/train-test.ead0cecbfc341921.webp)



### பயிற்சிக்கான தரவைத் தயாரித்தல்

இப்போது, தரவை வடிகட்டி அளவாக்குவதன் மூலம் பயிற்சிக்கான தரவைத் தயாரிக்க வேண்டும். உங்களுக்குத் தேவையான காலப்பகுதிகளையும் நெடுவரிசைகளையும் மட்டும் உள்ளடக்குமாறு தரவுத்தொகுப்பை வடிகட்டவும்; தரவு 0 முதல் 1 வரையிலான இடைவெளியில் வருமாறு அளவாக்கவும்.

1. ஒவ்வொரு தொகுப்பிலும் மேலே குறிப்பிட்ட காலப்பகுதிகளை மட்டுமே, மேலும் தேவையான 'load' நெடுவரிசையையும் தேதியையும் மட்டுமே உள்ளடக்குமாறு அசல் தரவுத்தொகுப்பை வடிகட்டவும்: [^2]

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
   
2. பயிற்சித் தரவை வரம்பிற்குள் வருமாறு அளவாக்கவும் (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. இப்போது, சோதனைத் தரவை அளவாக்கவும்: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### காலப் படிகளுடன் தரவை உருவாக்குதல் [^1]

SVR-க்காக, உள்ளீட்டுத் தரவை இந்த வடிவத்திற்கு மாற்றுகிறீர்கள் `[batch, timesteps]`. எனவே, ஏற்கனவே உள்ள `train_data` மற்றும் `test_data` காலப் படிகளைக் குறிக்கும் புதிய பரிமாணம் இருக்குமாறு மறுவடிவமைக்கவும். 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

இந்த எடுத்துக்காட்டில், நாம் பயன்படுத்துவது `timesteps = 5`. எனவே, மாதிரிக்கான உள்ளீடுகள் முதல் 4 காலப் படிகளின் தரவாகவும், வெளியீடு 5-ஆவது காலப் படியின் தரவாகவும் இருக்கும்.

```python
timesteps=5
```

உள்ளமைக்கப்பட்ட பட்டியல் புரிதலைப் பயன்படுத்தி பயிற்சித் தரவை 2D டென்சராக மாற்றுதல்:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

சோதனைத் தரவை 2D டென்சராக மாற்றுதல்:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 பயிற்சி மற்றும் சோதனைத் தரவிலிருந்து உள்ளீடுகளையும் வெளியீடுகளையும் தேர்ந்தெடுத்தல்:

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

### SVR-ஐச் செயல்படுத்துதல் [^1]

இப்போது, SVR-ஐச் செயல்படுத்த வேண்டிய நேரம். இந்தச் செயலாக்கம் குறித்து மேலும் படிக்க, இதைப் பார்க்கலாம் [இந்த ஆவணத்தை](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). நமது செயலாக்கத்திற்கு, பின்வரும் படிகளைப் பின்பற்றுகிறோம்:

  1. அழைப்பதன் மூலம் மாதிரியை வரையறுக்கவும் `SVR()` மேலும் kernel, gamma, c, epsilon ஆகிய மாதிரியின் மிகையளவுருக்களை வழங்கவும்
  2. அழைப்பதன் மூலம் பயிற்சித் தரவுக்கான மாதிரியைத் தயாரிக்கவும் `fit()` செயல்பாட்டை
  3. அழைத்து கணிப்புகளைச் செய்யவும் `predict()` செயல்பாட்டைப் பயன்படுத்தி

இப்போது SVR மாதிரியை உருவாக்குகிறோம். இங்கே நாம் பயன்படுத்துவது [RBF கர்னல்](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), மேலும் gamma, C, epsilon ஆகிய மிகையளவுருக்களை முறையே 0.5, 10, 0.05 என அமைக்கிறோம்.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### பயிற்சித் தரவில் மாதிரியைப் பொருத்துதல் [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### மாதிரிக் கணிப்புகளைச் செய்தல் [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` பொருத்தப்பட்ட மதிப்புகளைக் கொண்டுள்ளது: மாதிரி கற்றுக்கொண்ட அதே சாளரங்களுக்கான கணிப்புகள். `y_test_pred` 44 தனித்தனி, ஒரு மணிநேரத்திற்குப் பிந்தைய முன்னறிவிப்புகளைக் கொண்டுள்ளது. ஒவ்வொன்றும் அதற்கு முந்தைய நான்கு **கவனிக்கப்பட்ட** சுமை மதிப்புகளைப் பயன்படுத்துகிறது; எனவே இது ஒரே 44 மணிநேர முன்னறிவிப்பு அல்ல.

### உங்கள் மாதிரியை மதிப்பிடுங்கள் [^1]

மதிப்பீட்டிற்காக, முதலில் தரவை அதன் அசல் அளவுக்குத் திருப்புவோம். பின்னர் செயல்திறனைச் சரிபார்க்க, அசல் மற்றும் கணிக்கப்பட்ட காலத் தொடர்களை வரைபடமாக்கி, MAPE முடிவையும் அச்சிடுவோம்.

கணிக்கப்பட்ட மற்றும் அசல் வெளியீடுகளை மீண்டும் அளவாக்கவும்:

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

#### பயிற்சி மற்றும் சோதனைத் தரவுகளில் மாதிரியின் செயல்திறனைச் சரிபார்க்கவும் [^1]

வரைபடத்தின் x-அச்சில் காட்டுவதற்காக, தரவுத்தொகுப்பிலிருந்து நேரமுத்திரைகளைப் பெறுகிறோம். முதல் வெளியீட்டிற்கான உள்ளீடாக முதல் ```timesteps-1``` மதிப்புகளைப் பயன்படுத்துவதால், வெளியீட்டிற்கான நேரமுத்திரைகள் அதற்குப் பிறகுதான் தொடங்கும்.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

பயிற்சித் தரவுக்கான கணிப்புகளை வரைபடமாக்கவும்:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![பயிற்சித் தரவுக் கணிப்பு](../../../../translated_images/ta/train-data-predict.3c4ef4e78553104f.webp)

பயிற்சித் தரவுக்கான MAPE-ஐ அச்சிடவும்

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

சோதனைத் தரவுக்கான கணிப்புகளை வரைபடமாக்கவும்

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![சோதனைத் தரவுக் கணிப்பு](../../../../translated_images/ta/test-data-predict.8afc47ee7e52874f.webp)

சோதனைத் தரவுக்கான MAPE-ஐ அச்சிடவும்

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

மிக அண்மைய சுமையை மட்டும் கணிப்பதும் இதேபோல் சிறப்பாகச் செயல்படுமா? ஒவ்வொரு சோதனைச் சாளரத்திலும், அதன் நான்காவது சுமை மதிப்பைப் பயன்படுத்தி ஐந்தாவது மதிப்பைக் கணிக்கவும். அதே 44 சோதனை மணிநேரங்களுக்கான இந்த அடிப்படை முறையின் MAPE-ஐ, SVR-இன் MAPE-உடன் அசல் சுமை அலகுகளைப் பயன்படுத்தி ஒப்பிடவும்.

### முழுத் தரவுத்தொகுப்பில் மாதிரியின் செயல்திறனைச் சரிபார்க்கவும் [^1]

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

![முழுத் தரவுக் கணிப்பு](../../../../translated_images/ta/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



முழுத் தொடர் வரைபடம், சுமை மாற்றங்களை மாதிரி தவறவிடும் காலப்பகுதிகளைக் கண்டறிய உதவுகிறது. இதன் MAPE-இல் பயிற்சித் தரவும் அடங்கும்; ஆகவே, பிந்தைய மணிநேரங்களை மாதிரி எவ்வளவு நன்றாகக் கணித்தது என்பதைத் தீர்மானிக்க, தனியான சோதனை மதிப்பைப் பயன்படுத்தவும்.

---

## 🚀சவால்

- வெவ்வேறு அமைப்புகளை முயற்சிக்க, பயிற்சிக் காலத்தின் இறுதிப் பகுதியைச் சரிபார்ப்புக்காக ஒதுக்கவும். முந்தைய பகுதியைப் பயன்படுத்திப் பொருத்தி, gamma, C, epsilon ஆகியவற்றைத் தேர்ந்தெடுக்கச் சரிபார்ப்பு மணிநேரங்களைப் பயன்படுத்தவும். அமைப்புகளைத் தேர்ந்தெடுத்த பிறகு இறுதிச் சரிபார்ப்புக்காகச் சோதனைக் காலத்தை வைத்திருக்கவும். [இந்த மிகையளவுருக்கள் பற்றி மேலும் அறிக](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- மாதிரிக்கு வெவ்வேறு கர்னல் செயல்பாடுகளை முயன்று, தரவுத்தொகுப்பில் அவற்றின் செயல்திறனைப் பகுப்பாய்வு செய்யவும். உதவிகரமான ஆவணம் ஒன்றை இங்கே காணலாம் [இங்கே](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- வெவ்வேறு மதிப்புகளைப் பயன்படுத்திப் பாருங்கள் `timesteps` கணிப்பதற்காக மாதிரி எவ்வளவு பின்னோக்கிப் பார்க்க வேண்டும் என்பதற்கு.

## [பாடத்திற்குப் பிந்தைய வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## மீளாய்வு மற்றும் சுயபயிற்சி

இந்தப் பாடம், காலத் தொடர் முன்னறிவிப்பில் SVR-ஐப் பயன்படுத்துவதை அறிமுகப்படுத்தியது. SVR பற்றி மேலும் படிக்க, இதைப் பார்க்கலாம் [இந்த வலைப்பதிவு](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). இந்த [scikit-learn பற்றிய ஆவணம்](https://scikit-learn.org/stable/modules/svm.html) பொதுவாக SVM-கள் குறித்து இன்னும் விரிவான விளக்கத்தை வழங்குகிறது; [SVR-கள்](https://scikit-learn.org/stable/modules/svm.html#regression) மேலும் வெவ்வேறு [கர்னல் செயல்பாடுகள்](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) மற்றும் அவற்றின் அளவுருக்கள் போன்ற பிற செயலாக்க விவரங்களையும் வழங்குகிறது.

## பணி

[புதிய SVR மாதிரி](assignment.md)



## நன்றியுரை


[^1]: இந்தப் பகுதியிலுள்ள உரை, குறியீடு மற்றும் வெளியீட்டை வழங்கியவர் [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: இந்தப் பகுதியிலுள்ள உரை, குறியீடு மற்றும் வெளியீடு இதிலிருந்து எடுக்கப்பட்டது [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**மறுப்பு**:
இந்த ஆவணம் AI மொழிபெயர்ப்பு சேவை [Co-op Translator](https://github.com/Azure/co-op-translator) பயன்படுத்தி மொழிபெயர்க்கப்பட்டுள்ளது. நாங்கள் துல்லியத்திற்காக முயற்சி செய்துள்ளோம், ஆனால் தானாக செய்யப்படும் மொழிபெயர்ப்புகளில் பிழைகள் அல்லது தவறுகள் இருக்கலாம் என்பதை கவனத்தில் கொள்ளவும். அசல் ஆவணம் அதன் தாய்மொழியில் அதிகாரப்பூர்வ ஆதாரமாக கருதப்பட வேண்டும். முக்கியமான தகவல்களுக்கு, தொழில்நுட்பமான மனித மொழிபெயர்ப்பு பரிந்துரைக்கப்படுகிறது. இந்த மொழிபெயர்ப்பைப் பயன்படுத்துவதால் ஏற்படும் எந்த தவறான புரிதல்கள் அல்லது தவறான விளக்கத்திற்கும் நாங்கள் பொறுப்பில்வில்லை.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->