# ਸਪੋਰਟ ਵੈਕਟਰ ਰਿਗ੍ਰੈਸਰ ਨਾਲ ਸਮਾਂ ਲੜੀ ਦੀ ਭਵਿੱਖਬਾਣੀ

ਪਿਛਲੇ ਪਾਠ ਵਿੱਚ, ਤੁਸੀਂ ਸਿੱਖਿਆ ਸੀ ਕਿ ਸਮਾਂ ਲੜੀ ਦੀਆਂ ਭਵਿੱਖਬਾਣੀਆਂ ਕਰਨ ਲਈ ARIMA ਮਾਡਲ ਦੀ ਵਰਤੋਂ ਕਿਵੇਂ ਕਰਨੀ ਹੈ। ਹੁਣ ਤੁਸੀਂ ਸਪੋਰਟ ਵੈਕਟਰ ਰਿਗ੍ਰੈਸਰ ਮਾਡਲ ਬਾਰੇ ਸਿੱਖੋਗੇ, ਜੋ ਲਗਾਤਾਰ ਡਾਟੇ ਦੀ ਭਵਿੱਖਬਾਣੀ ਲਈ ਵਰਤਿਆ ਜਾਣ ਵਾਲਾ ਰਿਗ੍ਰੈਸਰ ਮਾਡਲ ਹੈ।

## [ਪਾਠ-ਪੂਰਵ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## ਜਾਣ-ਪਛਾਣ

ਇਸ ਪਾਠ ਵਿੱਚ, ਤੁਸੀਂ ਮਾਡਲ ਬਣਾਉਣ ਦਾ ਇੱਕ ਖ਼ਾਸ ਤਰੀਕਾ ਸਿੱਖੋਗੇ [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) ਰਿਗ੍ਰੈਸ਼ਨ ਲਈ, ਜਾਂ **SVR: ਸਪੋਰਟ ਵੈਕਟਰ ਰਿਗ੍ਰੈਸਰ**. 

### ਸਮਾਂ ਲੜੀ ਦੇ ਸੰਦਰਭ ਵਿੱਚ SVR [^1]

ਸਮਾਂ ਲੜੀ ਦੀ ਭਵਿੱਖਬਾਣੀ ਵਿੱਚ SVR ਦੀ ਮਹੱਤਤਾ ਸਮਝਣ ਤੋਂ ਪਹਿਲਾਂ, ਇੱਥੇ ਕੁਝ ਮਹੱਤਵਪੂਰਨ ਧਾਰਨਾਵਾਂ ਹਨ ਜਿਨ੍ਹਾਂ ਬਾਰੇ ਤੁਹਾਨੂੰ ਜਾਣਨ ਦੀ ਲੋੜ ਹੈ:

- **ਰਿਗ੍ਰੈਸ਼ਨ:** ਦਿੱਤੇ ਗਏ ਇਨਪੁੱਟਾਂ ਦੇ ਸਮੂਹ ਤੋਂ ਲਗਾਤਾਰ ਮੁੱਲਾਂ ਦੀ ਭਵਿੱਖਬਾਣੀ ਕਰਨ ਦੀ ਨਿਗਰਾਨੀ ਅਧੀਨ ਸਿੱਖਣ ਦੀ ਤਕਨੀਕ। ਇਸ ਦਾ ਮਕਸਦ ਇੱਕ ਵਕਰ ਨੂੰ ਫਿੱਟ ਕਰਨਾ ਹੈ (ਜਾਂ ਰੇਖਾ) ਵਿਸ਼ੇਸ਼ਤਾ ਸਪੇਸ ਵਿੱਚ, ਜਿਸ ਵਿੱਚ ਡਾਟਾ ਬਿੰਦੂਆਂ ਦੀ ਸਭ ਤੋਂ ਵੱਧ ਗਿਣਤੀ ਹੋਵੇ। [ਇੱਥੇ ਕਲਿੱਕ ਕਰੋ](https://en.wikipedia.org/wiki/Regression_analysis) ਹੋਰ ਜਾਣਕਾਰੀ ਲਈ।
- **ਸਪੋਰਟ ਵੈਕਟਰ ਮਸ਼ੀਨ (SVM):** ਨਿਗਰਾਨੀ ਅਧੀਨ ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਮਾਡਲ ਦੀ ਇੱਕ ਕਿਸਮ, ਜੋ ਵਰਗੀਕਰਨ, ਰਿਗ੍ਰੈਸ਼ਨ ਅਤੇ ਆਊਟਲਾਇਰ ਦੀ ਪਛਾਣ ਲਈ ਵਰਤੀ ਜਾਂਦੀ ਹੈ। ਇਹ ਮਾਡਲ ਵਿਸ਼ੇਸ਼ਤਾ ਸਪੇਸ ਵਿੱਚ ਇੱਕ ਹਾਈਪਰਪਲੇਨ ਹੁੰਦਾ ਹੈ, ਜੋ ਵਰਗੀਕਰਨ ਵੇਲੇ ਸੀਮਾ ਵਜੋਂ ਅਤੇ ਰਿਗ੍ਰੈਸ਼ਨ ਵੇਲੇ ਸਭ ਤੋਂ ਵਧੀਆ ਫਿੱਟ ਹੋਣ ਵਾਲੀ ਰੇਖਾ ਵਜੋਂ ਕੰਮ ਕਰਦਾ ਹੈ। SVM ਵਿੱਚ, ਡਾਟਾਸੈੱਟ ਨੂੰ ਵਧੇਰੇ ਅਯਾਮਾਂ ਵਾਲੀ ਸਪੇਸ ਵਿੱਚ ਬਦਲਣ ਲਈ ਆਮ ਤੌਰ 'ਤੇ Kernel ਫੰਕਸ਼ਨ ਵਰਤਿਆ ਜਾਂਦਾ ਹੈ, ਤਾਂ ਜੋ ਉਸ ਨੂੰ ਆਸਾਨੀ ਨਾਲ ਵੱਖ ਕੀਤਾ ਜਾ ਸਕੇ। [ਇੱਥੇ ਕਲਿੱਕ ਕਰੋ](https://en.wikipedia.org/wiki/Support-vector_machine) SVM ਬਾਰੇ ਹੋਰ ਜਾਣਕਾਰੀ ਲਈ।
- **ਸਪੋਰਟ ਵੈਕਟਰ ਰਿਗ੍ਰੈਸਰ (SVR):** SVM ਦੀ ਇੱਕ ਕਿਸਮ, ਜੋ ਸਭ ਤੋਂ ਵਧੀਆ ਫਿੱਟ ਹੋਣ ਵਾਲੀ ਰੇਖਾ ਲੱਭਦੀ ਹੈ (ਜੋ SVM ਵਿੱਚ ਇੱਕ ਹਾਈਪਰਪਲੇਨ ਹੁੰਦੀ ਹੈ) ਅਤੇ ਜਿਸ ਵਿੱਚ ਡਾਟਾ ਬਿੰਦੂਆਂ ਦੀ ਸਭ ਤੋਂ ਵੱਧ ਗਿਣਤੀ ਹੁੰਦੀ ਹੈ।

### SVR ਕਿਉਂ? [^1]

ਪਿਛਲੇ ਪਾਠ ਵਿੱਚ ਤੁਸੀਂ ARIMA ਬਾਰੇ ਸਿੱਖਿਆ ਸੀ, ਜੋ ਸਮਾਂ ਲੜੀ ਦੇ ਡਾਟੇ ਦੀ ਭਵਿੱਖਬਾਣੀ ਕਰਨ ਲਈ ਇੱਕ ਬਹੁਤ ਸਫਲ ਅੰਕੜਾ-ਆਧਾਰਿਤ ਰੇਖਿਕ ਤਰੀਕਾ ਹੈ। ਹਾਲਾਂਕਿ, ਕਈ ਮਾਮਲਿਆਂ ਵਿੱਚ ਸਮਾਂ ਲੜੀ ਦੇ ਡਾਟੇ ਵਿੱਚ *ਗੈਰ-ਰੇਖਿਕਤਾ*, ਹੁੰਦੀ ਹੈ, ਜਿਸ ਨੂੰ ਰੇਖਿਕ ਮਾਡਲਾਂ ਰਾਹੀਂ ਦਰਸਾਇਆ ਨਹੀਂ ਜਾ ਸਕਦਾ। ਅਜਿਹੇ ਮਾਮਲਿਆਂ ਵਿੱਚ, ਰਿਗ੍ਰੈਸ਼ਨ ਕਾਰਜਾਂ ਲਈ ਡਾਟੇ ਦੀ ਗੈਰ-ਰੇਖਿਕਤਾ ਨੂੰ ਧਿਆਨ ਵਿੱਚ ਰੱਖਣ ਦੀ SVM ਦੀ ਸਮਰੱਥਾ SVR ਨੂੰ ਸਮਾਂ ਲੜੀ ਦੀ ਭਵਿੱਖਬਾਣੀ ਲਈ ਪ੍ਰਭਾਵਸ਼ਾਲੀ ਬਣਾਉਂਦੀ ਹੈ।

## ਅਭਿਆਸ - ਇੱਕ SVR ਮਾਡਲ ਬਣਾਓ

ਡਾਟਾ ਤਿਆਰ ਕਰਨ ਦੇ ਪਹਿਲੇ ਕੁਝ ਕਦਮ ਪਿਛਲੇ ਪਾਠ ਵਿੱਚ [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

ਇਸ ਪਾਠ ਵਿੱਚ [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) ਫੋਲਡਰ ਖੋਲ੍ਹੋ ਅਤੇ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) ਫਾਈਲ ਲੱਭੋ।[^2]

1. ਨੋਟਬੁੱਕ ਚਲਾਓ ਅਤੇ ਲੋੜੀਂਦੀਆਂ ਲਾਇਬ੍ਰੇਰੀਆਂ ਇੰਪੋਰਟ ਕਰੋ:  [^2]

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

2. ਡਾਟਾ ਲੋਡ ਕਰੋ `/data/energy.csv` ਫਾਈਲ ਤੋਂ Pandas ਡਾਟਾਫ੍ਰੇਮ ਵਿੱਚ ਅਤੇ ਇਸਨੂੰ ਵੇਖੋ:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. ਜਨਵਰੀ 2012 ਤੋਂ ਦਸੰਬਰ 2014 ਤੱਕ ਦੇ ਸਾਰੇ ਉਪਲਬਧ ਊਰਜਾ ਡਾਟੇ ਦਾ ਪਲਾਟ ਬਣਾਓ: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![ਪੂਰਾ ਡਾਟਾ](../../../../translated_images/pa/full-data.a82ec9957e580e97.webp)

   ਹੁਣ, ਆਓ ਆਪਣਾ SVR ਮਾਡਲ ਬਣਾਈਏ।

### ਸਿਖਲਾਈ ਅਤੇ ਜਾਂਚ ਡਾਟਾਸੈੱਟ ਬਣਾਓ

ਇਨਪੁੱਟ ਵਿੰਡੋ ਬਣਾਉਣ ਤੋਂ ਪਹਿਲਾਂ, ਘੰਟਾਵਾਰ ਰੀਡਿੰਗਾਂ ਨੂੰ ਸਮੇਂ ਦੇ ਆਧਾਰ 'ਤੇ ਵੰਡੋ। ਪਹਿਲਾਂ ਦੀਆਂ ਰੀਡਿੰਗਾਂ ਨਾਲ ਸਿਖਲਾਈ ਦਿਓ ਅਤੇ ਬਾਅਦ ਦੀਆਂ ਰੀਡਿੰਗਾਂ ਨਾਲ ਜਾਂਚ ਕਰੋ। ਵੰਡਣ ਤੋਂ ਪਹਿਲਾਂ ਰੀਡਿੰਗਾਂ ਨੂੰ ਬੇਤਰਤੀਬ ਕਰਨਾ ਮਾਡਲ ਨੂੰ ਉਨ੍ਹਾਂ ਤਾਰੀਖਾਂ ਤੋਂ ਸਿੱਖਣ ਦੇ ਸਕਦਾ ਹੈ ਜੋ ਭਵਿੱਖਬਾਣੀ ਕੀਤੇ ਜਾਣ ਵਾਲੇ ਸਮੇਂ 'ਤੇ ਹਾਲੇ ਭਵਿੱਖ ਵਿੱਚ ਸਨ। [^2]

1. ਸਿਖਲਾਈ ਲਈ 1 ਨਵੰਬਰ ਤੋਂ 29 ਦਸੰਬਰ 2014 ਤੱਕ ਦਾ ਡਾਟਾ ਵਰਤੋ। ਜਾਂਚ ਲਈ ਆਖ਼ਰੀ 48 ਘੰਟੇ, 30 ਅਤੇ 31 ਦਸੰਬਰ, ਰੱਖੋ: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. ਫ਼ਰਕਾਂ ਨੂੰ ਦ੍ਰਿਸ਼ਮਾਨ ਕਰੋ: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![ਸਿਖਲਾਈ ਅਤੇ ਜਾਂਚ ਡਾਟਾ](../../../../translated_images/pa/train-test.ead0cecbfc341921.webp)



### ਸਿਖਲਾਈ ਲਈ ਡਾਟਾ ਤਿਆਰ ਕਰੋ

ਹੁਣ, ਤੁਹਾਨੂੰ ਆਪਣੇ ਡਾਟੇ ਨੂੰ ਫਿਲਟਰ ਅਤੇ ਸਕੇਲ ਕਰਕੇ ਸਿਖਲਾਈ ਲਈ ਤਿਆਰ ਕਰਨਾ ਹੈ। ਆਪਣੇ ਡਾਟਾਸੈੱਟ ਵਿੱਚ ਸਿਰਫ਼ ਲੋੜੀਂਦੇ ਸਮੇਂ ਦੇ ਅੰਤਰਾਲ ਅਤੇ ਕਾਲਮ ਸ਼ਾਮਲ ਕਰਨ ਲਈ ਇਸਨੂੰ ਫਿਲਟਰ ਕਰੋ, ਅਤੇ ਇਹ ਯਕੀਨੀ ਬਣਾਉਣ ਲਈ ਸਕੇਲ ਕਰੋ ਕਿ ਡਾਟਾ 0,1 ਦੇ ਅੰਤਰਾਲ ਵਿੱਚ ਆ ਜਾਵੇ।

1. ਮੂਲ ਡਾਟਾਸੈੱਟ ਨੂੰ ਫਿਲਟਰ ਕਰੋ ਤਾਂ ਜੋ ਇਸ ਵਿੱਚ ਹਰੇਕ ਸੈੱਟ ਲਈ ਉੱਪਰ ਦੱਸੇ ਸਮੇਂ ਦੇ ਅੰਤਰਾਲ ਅਤੇ ਸਿਰਫ਼ ਲੋੜੀਂਦਾ 'load' ਕਾਲਮ ਅਤੇ ਤਾਰੀਖ ਸ਼ਾਮਲ ਹੋਣ: [^2]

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
   
2. ਸਿਖਲਾਈ ਡਾਟੇ ਨੂੰ ਇਸ ਰੇਂਜ ਵਿੱਚ ਸਕੇਲ ਕਰੋ (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. ਹੁਣ, ਜਾਂਚ ਡਾਟੇ ਨੂੰ ਸਕੇਲ ਕਰੋ: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### ਸਮਾਂ-ਕਦਮਾਂ ਵਾਲਾ ਡਾਟਾ ਬਣਾਓ [^1]

SVR ਲਈ, ਤੁਸੀਂ ਇਨਪੁੱਟ ਡਾਟੇ ਨੂੰ ਇਸ ਰੂਪ ਵਿੱਚ ਬਦਲਦੇ ਹੋ `[batch, timesteps]`. ਇਸ ਲਈ, ਮੌਜੂਦਾ `train_data` ਅਤੇ `test_data` ਨੂੰ ਇਸ ਤਰ੍ਹਾਂ ਮੁੜ-ਆਕਾਰ ਦਿਓ ਕਿ ਸਮਾਂ-ਕਦਮਾਂ ਨੂੰ ਦਰਸਾਉਣ ਵਾਲਾ ਇੱਕ ਨਵਾਂ ਅਯਾਮ ਬਣ ਜਾਵੇ। 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

ਇਸ ਉਦਾਹਰਨ ਲਈ, ਅਸੀਂ ਲੈਂਦੇ ਹਾਂ `timesteps = 5`. ਇਸ ਲਈ, ਮਾਡਲ ਦੇ ਇਨਪੁੱਟ ਪਹਿਲੇ 4 ਸਮਾਂ-ਕਦਮਾਂ ਦਾ ਡਾਟਾ ਹਨ, ਅਤੇ ਆਉਟਪੁੱਟ 5ਵੇਂ ਸਮਾਂ-ਕਦਮ ਦਾ ਡਾਟਾ ਹੋਵੇਗੀ।

```python
timesteps=5
```

ਨੇਸਟਡ ਲਿਸਟ ਕੰਪ੍ਰਿਹੈਂਸ਼ਨ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਸਿਖਲਾਈ ਡਾਟੇ ਨੂੰ 2D ਟੈਂਸਰ ਵਿੱਚ ਬਦਲਣਾ:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

ਜਾਂਚ ਡਾਟੇ ਨੂੰ 2D ਟੈਂਸਰ ਵਿੱਚ ਬਦਲਣਾ:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 ਸਿਖਲਾਈ ਅਤੇ ਜਾਂਚ ਡਾਟੇ ਵਿੱਚੋਂ ਇਨਪੁੱਟ ਅਤੇ ਆਉਟਪੁੱਟ ਚੁਣਨਾ:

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

### SVR ਲਾਗੂ ਕਰੋ [^1]

ਹੁਣ, SVR ਲਾਗੂ ਕਰਨ ਦਾ ਸਮਾਂ ਹੈ। ਇਸ ਲਾਗੂਕਰਨ ਬਾਰੇ ਹੋਰ ਪੜ੍ਹਨ ਲਈ, ਤੁਸੀਂ ਵੇਖ ਸਕਦੇ ਹੋ [ਇਹ ਦਸਤਾਵੇਜ਼](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). ਆਪਣੇ ਲਾਗੂਕਰਨ ਲਈ, ਅਸੀਂ ਇਹ ਕਦਮ ਅਪਣਾਉਂਦੇ ਹਾਂ:

  1. ਕਾਲ ਕਰਕੇ ਮਾਡਲ ਪਰਿਭਾਸ਼ਿਤ ਕਰੋ `SVR()` ਅਤੇ ਮਾਡਲ ਦੇ ਹਾਈਪਰਪੈਰਾਮੀਟਰ ਦਿਓ: kernel, gamma, c ਅਤੇ epsilon
  2. ਕਾਲ ਕਰਕੇ ਮਾਡਲ ਨੂੰ ਸਿਖਲਾਈ ਡਾਟੇ ਲਈ ਤਿਆਰ ਕਰੋ `fit()` ਫੰਕਸ਼ਨ
  3. ਕਾਲ ਕਰਕੇ ਭਵਿੱਖਬਾਣੀਆਂ ਕਰੋ `predict()` ਫੰਕਸ਼ਨ

ਹੁਣ ਅਸੀਂ ਇੱਕ SVR ਮਾਡਲ ਬਣਾਉਂਦੇ ਹਾਂ। ਇੱਥੇ ਅਸੀਂ ਵਰਤਦੇ ਹਾਂ [RBF kernel](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), ਅਤੇ ਹਾਈਪਰਪੈਰਾਮੀਟਰ gamma, C ਅਤੇ epsilon ਨੂੰ ਕ੍ਰਮਵਾਰ 0.5, 10 ਅਤੇ 0.05 ਸੈੱਟ ਕਰਦੇ ਹਾਂ।

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### ਮਾਡਲ ਨੂੰ ਸਿਖਲਾਈ ਡਾਟੇ 'ਤੇ ਫਿੱਟ ਕਰੋ [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### ਮਾਡਲ ਦੀਆਂ ਭਵਿੱਖਬਾਣੀਆਂ ਕਰੋ [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` ਵਿੱਚ ਫਿੱਟ ਕੀਤੇ ਮੁੱਲ ਹਨ: ਉਨ੍ਹਾਂ ਹੀ ਵਿੰਡੋਜ਼ ਲਈ ਭਵਿੱਖਬਾਣੀਆਂ ਜਿਨ੍ਹਾਂ ਤੋਂ ਮਾਡਲ ਨੇ ਸਿੱਖਿਆ ਸੀ। `y_test_pred` ਵਿੱਚ ਅੱਗੇ ਆਉਣ ਵਾਲੇ ਇੱਕ ਘੰਟੇ ਲਈ 44 ਵੱਖ-ਵੱਖ ਭਵਿੱਖਬਾਣੀਆਂ ਹਨ। ਹਰ ਭਵਿੱਖਬਾਣੀ ਇਸ ਤੋਂ ਪਹਿਲਾਂ ਦੇ ਚਾਰ **ਦੇਖੇ ਗਏ** ਲੋਡਾਂ ਦੀ ਵਰਤੋਂ ਕਰਦੀ ਹੈ, ਇਸ ਲਈ ਇਹ ਇੱਕੋ 44-ਘੰਟਿਆਂ ਦੀ ਭਵਿੱਖਬਾਣੀ ਨਹੀਂ ਹੈ।

### ਆਪਣੇ ਮਾਡਲ ਦਾ ਮੁਲਾਂਕਣ ਕਰੋ [^1]

ਮੁਲਾਂਕਣ ਲਈ, ਪਹਿਲਾਂ ਅਸੀਂ ਡਾਟੇ ਨੂੰ ਮੁੜ ਇਸਦੇ ਮੂਲ ਸਕੇਲ 'ਤੇ ਲਿਆਵਾਂਗੇ। ਫਿਰ, ਕਾਰਗੁਜ਼ਾਰੀ ਜਾਂਚਣ ਲਈ, ਅਸੀਂ ਮੂਲ ਅਤੇ ਭਵਿੱਖਬਾਣੀ ਕੀਤੀ ਸਮਾਂ ਲੜੀ ਦਾ ਪਲਾਟ ਬਣਾਵਾਂਗੇ ਅਤੇ MAPE ਨਤੀਜਾ ਵੀ ਛਾਪਾਂਗੇ।

ਭਵਿੱਖਬਾਣੀ ਕੀਤੇ ਅਤੇ ਮੂਲ ਆਉਟਪੁੱਟ ਨੂੰ ਸਕੇਲ ਕਰੋ:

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

#### ਸਿਖਲਾਈ ਅਤੇ ਜਾਂਚ ਡਾਟੇ 'ਤੇ ਮਾਡਲ ਦੀ ਕਾਰਗੁਜ਼ਾਰੀ ਜਾਂਚੋ [^1]

ਆਪਣੇ ਪਲਾਟ ਦੇ x-ਧੁਰੇ 'ਤੇ ਦਿਖਾਉਣ ਲਈ ਅਸੀਂ ਡਾਟਾਸੈੱਟ ਵਿੱਚੋਂ ਸਮਾਂ-ਮੋਹਰਾਂ ਕੱਢਦੇ ਹਾਂ। ਧਿਆਨ ਦਿਓ ਕਿ ਪਹਿਲੇ ਆਉਟਪੁੱਟ ਲਈ ਇਨਪੁੱਟ ਵਜੋਂ ਅਸੀਂ ਪਹਿਲੇ ```timesteps-1``` ਮੁੱਲ ਵਰਤ ਰਹੇ ਹਾਂ, ਇਸ ਲਈ ਆਉਟਪੁੱਟ ਦੀਆਂ ਸਮਾਂ-ਮੋਹਰਾਂ ਉਸ ਤੋਂ ਬਾਅਦ ਸ਼ੁਰੂ ਹੋਣਗੀਆਂ।

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

ਸਿਖਲਾਈ ਡਾਟੇ ਲਈ ਭਵਿੱਖਬਾਣੀਆਂ ਦਾ ਪਲਾਟ ਬਣਾਓ:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![ਸਿਖਲਾਈ ਡਾਟੇ ਦੀ ਭਵਿੱਖਬਾਣੀ](../../../../translated_images/pa/train-data-predict.3c4ef4e78553104f.webp)

ਸਿਖਲਾਈ ਡਾਟੇ ਲਈ MAPE ਛਾਪੋ

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

ਜਾਂਚ ਡਾਟੇ ਲਈ ਭਵਿੱਖਬਾਣੀਆਂ ਦਾ ਪਲਾਟ ਬਣਾਓ

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![ਜਾਂਚ ਡਾਟੇ ਦੀ ਭਵਿੱਖਬਾਣੀ](../../../../translated_images/pa/test-data-predict.8afc47ee7e52874f.webp)

ਜਾਂਚ ਡਾਟੇ ਲਈ MAPE ਛਾਪੋ

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

ਕੀ ਸਭ ਤੋਂ ਤਾਜ਼ਾ ਲੋਡ ਦੀ ਭਵਿੱਖਬਾਣੀ ਕਰਨਾ ਵੀ ਇੰਨਾ ਹੀ ਚੰਗਾ ਰਹੇਗਾ? ਹਰ ਜਾਂਚ ਵਿੰਡੋ ਲਈ, ਇਸਦੇ ਚੌਥੇ ਲੋਡ ਨੂੰ ਪੰਜਵੇਂ ਲੋਡ ਦੀ ਭਵਿੱਖਬਾਣੀ ਵਜੋਂ ਵਰਤੋ। ਮੂਲ ਲੋਡ ਇਕਾਈਆਂ ਵਿੱਚ ਇਨ੍ਹਾਂ ਹੀ 44 ਜਾਂਚ ਘੰਟਿਆਂ ਲਈ ਇਸ ਬੇਸਲਾਈਨ ਦੇ MAPE ਦੀ ਤੁਲਨਾ SVR ਦੇ MAPE ਨਾਲ ਕਰੋ।

### ਪੂਰੇ ਡਾਟਾਸੈੱਟ 'ਤੇ ਮਾਡਲ ਦੀ ਕਾਰਗੁਜ਼ਾਰੀ ਜਾਂਚੋ [^1]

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

![ਪੂਰੇ ਡਾਟੇ ਦੀ ਭਵਿੱਖਬਾਣੀ](../../../../translated_images/pa/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



ਪੂਰੀ ਲੜੀ ਦਾ ਪਲਾਟ ਤੁਹਾਨੂੰ ਉਹ ਸਮੇਂ ਦੇਖਣ ਵਿੱਚ ਮਦਦ ਕਰਦਾ ਹੈ ਜਦੋਂ ਮਾਡਲ ਲੋਡ ਵਿੱਚ ਹੋਏ ਬਦਲਾਅ ਨੂੰ ਨਹੀਂ ਫੜ ਸਕਦਾ। ਇਸਦੇ MAPE ਵਿੱਚ ਸਿਖਲਾਈ ਡਾਟਾ ਵੀ ਸ਼ਾਮਲ ਹੈ, ਇਸ ਲਈ ਬਾਅਦ ਦੇ ਘੰਟਿਆਂ ਦੀ ਭਵਿੱਖਬਾਣੀ ਕਿੰਨੀ ਚੰਗੀ ਰਹੀ, ਇਹ ਪਰਖਣ ਲਈ ਵੱਖਰੇ ਜਾਂਚ ਸਕੋਰ ਦੀ ਵਰਤੋਂ ਕਰੋ।

---

## 🚀ਚੁਣੌਤੀ

- ਵੱਖ-ਵੱਖ ਸੈਟਿੰਗਾਂ ਅਜ਼ਮਾਉਣ ਲਈ, ਸਿਖਲਾਈ ਅਵਧੀ ਦਾ ਆਖ਼ਰੀ ਹਿੱਸਾ ਵੈਲੀਡੇਸ਼ਨ ਲਈ ਰੱਖੋ। ਪਹਿਲੇ ਹਿੱਸੇ ਨਾਲ ਮਾਡਲ ਫਿੱਟ ਕਰੋ ਅਤੇ gamma, C ਅਤੇ epsilon ਚੁਣਨ ਲਈ ਵੈਲੀਡੇਸ਼ਨ ਘੰਟਿਆਂ ਦੀ ਵਰਤੋਂ ਕਰੋ। ਸੈਟਿੰਗਾਂ ਚੁਣਨ ਤੋਂ ਬਾਅਦ ਆਖ਼ਰੀ ਜਾਂਚ ਲਈ ਟੈਸਟ ਅਵਧੀ ਨੂੰ ਵੱਖਰਾ ਰੱਖੋ। [ਇਨ੍ਹਾਂ ਹਾਈਪਰਪੈਰਾਮੀਟਰਾਂ ਬਾਰੇ ਹੋਰ ਜਾਣੋ](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- ਮਾਡਲ ਲਈ ਵੱਖ-ਵੱਖ kernel ਫੰਕਸ਼ਨ ਵਰਤਣ ਦੀ ਕੋਸ਼ਿਸ਼ ਕਰੋ ਅਤੇ ਡਾਟਾਸੈੱਟ 'ਤੇ ਉਨ੍ਹਾਂ ਦੀ ਕਾਰਗੁਜ਼ਾਰੀ ਦਾ ਵਿਸ਼ਲੇਸ਼ਣ ਕਰੋ। ਇੱਕ ਮਦਦਗਾਰ ਦਸਤਾਵੇਜ਼ ਇੱਥੇ ਮਿਲ ਸਕਦਾ ਹੈ [ਇੱਥੇ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- ਵੱਖ-ਵੱਖ ਮੁੱਲ ਵਰਤਣ ਦੀ ਕੋਸ਼ਿਸ਼ ਕਰੋ `timesteps` ਇਹ ਨਿਰਧਾਰਤ ਕਰਨ ਲਈ ਕਿ ਭਵਿੱਖਬਾਣੀ ਕਰਨ ਤੋਂ ਪਹਿਲਾਂ ਮਾਡਲ ਕਿੰਨੇ ਪਿਛਲੇ ਸਮਾਂ-ਕਦਮਾਂ ਨੂੰ ਵੇਖੇ।

## [ਪਾਠ-ਉਪਰੰਤ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## ਸਮੀਖਿਆ ਅਤੇ ਸਵੈ-ਅਧਿਐਨ

ਇਸ ਪਾਠ ਵਿੱਚ ਸਮਾਂ ਲੜੀ ਦੀ ਭਵਿੱਖਬਾਣੀ ਲਈ SVR ਦੀ ਵਰਤੋਂ ਨਾਲ ਜਾਣ-ਪਛਾਣ ਕਰਵਾਈ ਗਈ ਸੀ। SVR ਬਾਰੇ ਹੋਰ ਪੜ੍ਹਨ ਲਈ, ਤੁਸੀਂ ਵੇਖ ਸਕਦੇ ਹੋ [ਇਹ ਬਲੌਗ](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). ਇਹ [scikit-learn ਬਾਰੇ ਦਸਤਾਵੇਜ਼](https://scikit-learn.org/stable/modules/svm.html) ਆਮ ਤੌਰ 'ਤੇ SVM ਬਾਰੇ ਵਧੇਰੇ ਵਿਸਤ੍ਰਿਤ ਵਿਆਖਿਆ ਦਿੰਦਾ ਹੈ, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) ਅਤੇ ਲਾਗੂਕਰਨ ਦੇ ਹੋਰ ਵੇਰਵੇ ਵੀ, ਜਿਵੇਂ ਕਿ ਵੱਖ-ਵੱਖ [kernel ਫੰਕਸ਼ਨ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) ਜੋ ਵਰਤੇ ਜਾ ਸਕਦੇ ਹਨ, ਅਤੇ ਉਨ੍ਹਾਂ ਦੇ ਪੈਰਾਮੀਟਰ।

## ਅਸਾਈਨਮੈਂਟ

[ਇੱਕ ਨਵਾਂ SVR ਮਾਡਲ](assignment.md)



## ਸਿਹਰਾ


[^1]: ਇਸ ਭਾਗ ਦਾ ਪਾਠ, ਕੋਡ ਅਤੇ ਆਉਟਪੁੱਟ ਯੋਗਦਾਨ ਵਜੋਂ ਦਿੱਤੇ ਗਏ ਸਨ [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: ਇਸ ਭਾਗ ਦਾ ਪਾਠ, ਕੋਡ ਅਤੇ ਆਉਟਪੁੱਟ ਇੱਥੋਂ ਲਏ ਗਏ ਸਨ [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->