# ಸಪೋರ್ಟ್ ವೆಕ್ಟರ್ ರಿಗ್ರೆಸರ್‌ನೊಂದಿಗೆ ಕಾಲ ಸರಣಿ ಮುನ್ಸೂಚನೆ

ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ, ಕಾಲ ಸರಣಿಯ ಮುನ್ಸೂಚನೆಗಳನ್ನು ಮಾಡಲು ARIMA ಮಾದರಿಯನ್ನು ಹೇಗೆ ಬಳಸುವುದು ಎಂದು ನೀವು ಕಲಿತಿರಿ. ಈಗ ನಿರಂತರ ಡೇಟಾವನ್ನು ಊಹಿಸಲು ಬಳಸುವ ರಿಗ್ರೆಸರ್ ಮಾದರಿಯಾದ ಸಪೋರ್ಟ್ ವೆಕ್ಟರ್ ರಿಗ್ರೆಸರ್ ಮಾದರಿಯನ್ನು ನೀವು ಕಲಿಯುವಿರಿ.

## [ಪೂರ್ವ-ಉಪನ್ಯಾಸ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## ಪರಿಚಯ

ಈ ಪಾಠದಲ್ಲಿ, ಇದರೊಂದಿಗೆ ಮಾದರಿಗಳನ್ನು ನಿರ್ಮಿಸುವ ಒಂದು ನಿರ್ದಿಷ್ಟ ವಿಧಾನವನ್ನು ನೀವು ತಿಳಿಯುವಿರಿ [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) ರಿಗ್ರೆಷನ್‌ಗಾಗಿ, ಅಥವಾ **SVR: ಸಪೋರ್ಟ್ ವೆಕ್ಟರ್ ರಿಗ್ರೆಸರ್**. 

### ಕಾಲ ಸರಣಿಯ ಸಂದರ್ಭದಲ್ಲಿ SVR [^1]

ಕಾಲ ಸರಣಿಯ ಮುನ್ಸೂಚನೆಯಲ್ಲಿ SVR‌ನ ಪ್ರಾಮುಖ್ಯತೆಯನ್ನು ಅರ್ಥಮಾಡಿಕೊಳ್ಳುವ ಮೊದಲು, ನೀವು ತಿಳಿದಿರಬೇಕಾದ ಕೆಲವು ಪ್ರಮುಖ ಪರಿಕಲ್ಪನೆಗಳು ಇಲ್ಲಿವೆ:

- **ರಿಗ್ರೆಷನ್:** ನೀಡಲಾದ ಇನ್‌ಪುಟ್‌ಗಳ ಸಮೂಹದಿಂದ ನಿರಂತರ ಮೌಲ್ಯಗಳನ್ನು ಊಹಿಸುವ ಮೇಲ್ವಿಚಾರಿತ ಕಲಿಕಾ ತಂತ್ರ. ಗರಿಷ್ಠ ಸಂಖ್ಯೆಯ ಡೇಟಾ ಬಿಂದುಗಳನ್ನು ಹೊಂದಿರುವ ಒಂದು ವಕ್ರರೇಖೆಯನ್ನು ಹೊಂದಿಸುವುದು ಇದರ ಉದ್ದೇಶ (ಅಥವಾ ರೇಖೆಯನ್ನು) ವೈಶಿಷ್ಟ್ಯಗಳ ಜಾಗದಲ್ಲಿ. [ಇಲ್ಲಿ ಕ್ಲಿಕ್ ಮಾಡಿ](https://en.wikipedia.org/wiki/Regression_analysis) ಹೆಚ್ಚಿನ ಮಾಹಿತಿಗಾಗಿ.
- **ಸಪೋರ್ಟ್ ವೆಕ್ಟರ್ ಮೆಷಿನ್ (SVM):** ವರ್ಗೀಕರಣ, ರಿಗ್ರೆಷನ್ ಮತ್ತು ಹೊರಗಿನ ಮೌಲ್ಯಗಳ ಪತ್ತೆಗಾಗಿ ಬಳಸುವ ಒಂದು ರೀತಿಯ ಮೇಲ್ವಿಚಾರಿತ ಯಂತ್ರ ಕಲಿಕಾ ಮಾದರಿ. ಈ ಮಾದರಿಯು ವೈಶಿಷ್ಟ್ಯಗಳ ಜಾಗದಲ್ಲಿರುವ ಹೈಪರ್‌ಪ್ಲೇನ್ ಆಗಿದ್ದು, ವರ್ಗೀಕರಣದಲ್ಲಿ ಗಡಿಯಾಗಿ ಮತ್ತು ರಿಗ್ರೆಷನ್‌ನಲ್ಲಿ ಅತ್ಯುತ್ತಮ ಹೊಂದಾಣಿಕೆಯ ರೇಖೆಯಾಗಿ ಕಾರ್ಯನಿರ್ವಹಿಸುತ್ತದೆ. SVM‌ನಲ್ಲಿ, ಡೇಟಾಸೆಟ್ ಅನ್ನು ಹೆಚ್ಚಿನ ಆಯಾಮಗಳಿರುವ ಜಾಗಕ್ಕೆ ಪರಿವರ್ತಿಸಲು ಸಾಮಾನ್ಯವಾಗಿ ಕರ್ನಲ್ ಫಂಕ್ಷನ್ ಬಳಸಲಾಗುತ್ತದೆ; ಇದರಿಂದ ಅವುಗಳನ್ನು ಸುಲಭವಾಗಿ ಬೇರ್ಪಡಿಸಬಹುದು. [ಇಲ್ಲಿ ಕ್ಲಿಕ್ ಮಾಡಿ](https://en.wikipedia.org/wiki/Support-vector_machine) SVMಗಳ ಕುರಿತು ಹೆಚ್ಚಿನ ಮಾಹಿತಿಗಾಗಿ.
- **ಸಪೋರ್ಟ್ ವೆಕ್ಟರ್ ರಿಗ್ರೆಸರ್ (SVR):** ಅತ್ಯುತ್ತಮ ಹೊಂದಾಣಿಕೆಯ ರೇಖೆಯನ್ನು ಕಂಡುಹಿಡಿಯುವ ಒಂದು ರೀತಿಯ SVM (ಇದು SVM‌ನಲ್ಲಿ ಹೈಪರ್‌ಪ್ಲೇನ್ ಆಗಿರುತ್ತದೆ) ಮತ್ತು ಗರಿಷ್ಠ ಸಂಖ್ಯೆಯ ಡೇಟಾ ಬಿಂದುಗಳನ್ನು ಹೊಂದಿರುತ್ತದೆ.

### SVR ಏಕೆ? [^1]

ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ, ಕಾಲ ಸರಣಿ ಡೇಟಾವನ್ನು ಮುನ್ಸೂಚಿಸಲು ಬಹಳ ಯಶಸ್ವಿಯಾದ ಅಂಕಿಅಂಶಗಳ ರೇಖೀಯ ವಿಧಾನವಾದ ARIMA ಕುರಿತು ನೀವು ಕಲಿತಿರಿ. ಆದರೆ, ಅನೇಕ ಸಂದರ್ಭಗಳಲ್ಲಿ ಕಾಲ ಸರಣಿ ಡೇಟಾವು *ರೇಖೀಯವಲ್ಲದ ಗುಣವನ್ನು*, ಹೊಂದಿರುತ್ತದೆ; ರೇಖೀಯ ಮಾದರಿಗಳಿಂದ ಅದನ್ನು ಪ್ರತಿನಿಧಿಸಲಾಗುವುದಿಲ್ಲ. ಅಂತಹ ಸಂದರ್ಭಗಳಲ್ಲಿ, ರಿಗ್ರೆಷನ್ ಕಾರ್ಯಗಳಿಗಾಗಿ ಡೇಟಾದಲ್ಲಿನ ರೇಖೀಯವಲ್ಲದ ಗುಣವನ್ನು ಪರಿಗಣಿಸುವ SVM‌ನ ಸಾಮರ್ಥ್ಯವು ಕಾಲ ಸರಣಿ ಮುನ್ಸೂಚನೆಯಲ್ಲಿ SVR ಅನ್ನು ಯಶಸ್ವಿಗೊಳಿಸುತ್ತದೆ.

## ಅಭ್ಯಾಸ - SVR ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಿ

ಡೇಟಾ ಸಿದ್ಧಪಡಿಸುವ ಮೊದಲ ಕೆಲವು ಹಂತಗಳು ಹಿಂದಿನ ಪಾಠದ [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

ಈ ಪಾಠದಲ್ಲಿರುವ [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) ಫೋಲ್ಡರ್ ತೆರೆಯಿರಿ ಮತ್ತು [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) ಫೈಲ್ ಅನ್ನು ಹುಡುಕಿ.[^2]

1. ನೋಟ್‌ಬುಕ್ ಚಲಾಯಿಸಿ ಮತ್ತು ಅಗತ್ಯ ಗ್ರಂಥಾಲಯಗಳನ್ನು ಆಮದು ಮಾಡಿಕೊಳ್ಳಿ:  [^2]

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

2. ಇದರಿಂದ ಡೇಟಾವನ್ನು ಲೋಡ್ ಮಾಡಿ `/data/energy.csv` ಫೈಲ್ ಅನ್ನು Pandas ಡೇಟಾಫ್ರೇಮ್‌ಗೆ ಸೇರಿಸಿ, ನಂತರ ಪರಿಶೀಲಿಸಿ:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. ಜನವರಿ 2012ರಿಂದ ಡಿಸೆಂಬರ್ 2014ರವರೆಗಿನ ಲಭ್ಯವಿರುವ ಎಲ್ಲ ಇಂಧನ ಡೇಟಾವನ್ನು ಚಿತ್ರಿಸಿ: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![ಪೂರ್ಣ ಡೇಟಾ](../../../../translated_images/kn/full-data.a82ec9957e580e97.webp)

   ಈಗ, ನಮ್ಮ SVR ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸೋಣ.

### ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಡೇಟಾಸೆಟ್‌ಗಳನ್ನು ರಚಿಸಿ

ಇನ್‌ಪುಟ್ ವಿಂಡೋಗಳನ್ನು ರಚಿಸುವ ಮೊದಲು, ಗಂಟೆಗೊಮ್ಮೆ ದಾಖಲಾಗಿರುವ ಮೌಲ್ಯಗಳನ್ನು ಸಮಯದ ಆಧಾರದ ಮೇಲೆ ವಿಭಜಿಸಿ. ಹಿಂದಿನ ಮೌಲ್ಯಗಳ ಮೇಲೆ ತರಬೇತಿ ನೀಡಿ ಮತ್ತು ನಂತರದ ಮೌಲ್ಯಗಳ ಮೇಲೆ ಪರೀಕ್ಷಿಸಿ. ವಿಭಜಿಸುವ ಮೊದಲು ಮೌಲ್ಯಗಳನ್ನು ಕಲಸಿದರೆ, ಮುನ್ಸೂಚನೆ ಮಾಡಬೇಕಾಗಿದ್ದ ಸಮಯದಲ್ಲಿ ಭವಿಷ್ಯದಲ್ಲಿದ್ದ ದಿನಾಂಕಗಳಿಂದಲೂ ಮಾದರಿ ಕಲಿಯುವ ಸಾಧ್ಯತೆಯಿದೆ. [^2]

1. ತರಬೇತಿಗಾಗಿ ನವೆಂಬರ್ 1ರಿಂದ ಡಿಸೆಂಬರ್ 29, 2014ರವರೆಗಿನ ಡೇಟಾವನ್ನು ಬಳಸಿ. ಕೊನೆಯ 48 ಗಂಟೆಗಳಾದ ಡಿಸೆಂಬರ್ 30 ಮತ್ತು 31 ಅನ್ನು ಪರೀಕ್ಷೆಗಾಗಿ ಇರಿಸಿ: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. ವ್ಯತ್ಯಾಸಗಳನ್ನು ದೃಶ್ಯೀಕರಿಸಿ: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಡೇಟಾ](../../../../translated_images/kn/train-test.ead0cecbfc341921.webp)



### ತರಬೇತಿಗಾಗಿ ಡೇಟಾವನ್ನು ಸಿದ್ಧಪಡಿಸಿ

ಈಗ, ನಿಮ್ಮ ಡೇಟಾವನ್ನು ಫಿಲ್ಟರ್ ಮಾಡಿ ಮತ್ತು ಸ್ಕೇಲ್ ಮಾಡುವ ಮೂಲಕ ತರಬೇತಿಗಾಗಿ ಸಿದ್ಧಪಡಿಸಬೇಕು. ನಿಮಗೆ ಅಗತ್ಯವಿರುವ ಸಮಯಾವಧಿಗಳು ಮತ್ತು ಕಾಲಮ್‌ಗಳನ್ನು ಮಾತ್ರ ಒಳಗೊಂಡಂತೆ ಡೇಟಾಸೆಟ್ ಅನ್ನು ಫಿಲ್ಟರ್ ಮಾಡಿ; ಡೇಟಾ 0,1 ಮಧ್ಯಂತರದಲ್ಲಿ ಬರುವಂತೆ ಸ್ಕೇಲ್ ಮಾಡಿ.

1. ಮೂಲ ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ, ಪ್ರತಿ ಸಮೂಹಕ್ಕೆ ಮೇಲೆ ತಿಳಿಸಿದ ಸಮಯಾವಧಿಗಳನ್ನು ಮಾತ್ರ ಮತ್ತು ದಿನಾಂಕದ ಜೊತೆಗೆ ಅಗತ್ಯವಿರುವ 'load' ಕಾಲಮ್ ಅನ್ನು ಮಾತ್ರ ಸೇರಿಸಿ: [^2]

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
   
2. ತರಬೇತಿ ಡೇಟಾವನ್ನು ಈ ವ್ಯಾಪ್ತಿಗೆ ಸ್ಕೇಲ್ ಮಾಡಿ (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. ಈಗ, ಪರೀಕ್ಷಾ ಡೇಟಾವನ್ನು ಸ್ಕೇಲ್ ಮಾಡಿ: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### ಕಾಲದ ಹಂತಗಳೊಂದಿಗೆ ಡೇಟಾವನ್ನು ರಚಿಸಿ [^1]

SVR ಗಾಗಿ, ಇನ್‌ಪುಟ್ ಡೇಟಾವನ್ನು ಈ ರೂಪಕ್ಕೆ ಪರಿವರ್ತಿಸಿ `[batch, timesteps]`. ಆದ್ದರಿಂದ, ಇರುವ `train_data` ಮತ್ತು `test_data` ಅನ್ನು ಮರುರೂಪಿಸಿ, ಇದರಿಂದ ಕಾಲದ ಹಂತಗಳನ್ನು ಸೂಚಿಸುವ ಹೊಸ ಆಯಾಮ ಸೃಷ್ಟಿಯಾಗುತ್ತದೆ. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

ಈ ಉದಾಹರಣೆಗಾಗಿ, ನಾವು ತೆಗೆದುಕೊಳ್ಳುವುದು `timesteps = 5`. ಆದ್ದರಿಂದ, ಮಾದರಿಗೆ ಇನ್‌ಪುಟ್‌ಗಳು ಮೊದಲ 4 ಕಾಲದ ಹಂತಗಳ ಡೇಟಾ ಆಗಿರುತ್ತವೆ ಮತ್ತು ಔಟ್‌ಪುಟ್ 5ನೇ ಕಾಲದ ಹಂತದ ಡೇಟಾ ಆಗಿರುತ್ತದೆ.

```python
timesteps=5
```

ನೆಸ್ಟೆಡ್ ಲಿಸ್ಟ್ ಕಾಂಪ್ರಿಹೆನ್ಷನ್ ಬಳಸಿ ತರಬೇತಿ ಡೇಟಾವನ್ನು 2D ಟೆನ್ಸರ್‌ಗೆ ಪರಿವರ್ತಿಸುವುದು:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

ಪರೀಕ್ಷಾ ಡೇಟಾವನ್ನು 2D ಟೆನ್ಸರ್‌ಗೆ ಪರಿವರ್ತಿಸುವುದು:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಡೇಟಾದಿಂದ ಇನ್‌ಪುಟ್‌ಗಳು ಹಾಗೂ ಔಟ್‌ಪುಟ್‌ಗಳನ್ನು ಆಯ್ಕೆ ಮಾಡುವುದು:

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

### SVR ಅನ್ನು ಅಳವಡಿಸಿ [^1]

ಈಗ, SVR ಅನ್ನು ಅಳವಡಿಸುವ ಸಮಯ. ಈ ಅಳವಡಿಕೆಯ ಕುರಿತು ಇನ್ನಷ್ಟು ಓದಲು, ನೀವು ಉಲ್ಲೇಖಿಸಬಹುದು [ಈ ದಸ್ತಾವೇಜನ್ನು](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). ನಮ್ಮ ಅಳವಡಿಕೆಯಲ್ಲಿ, ನಾವು ಈ ಹಂತಗಳನ್ನು ಅನುಸರಿಸುತ್ತೇವೆ:

  1. ಇದನ್ನು ಕರೆದು ಮಾದರಿಯನ್ನು ವ್ಯಾಖ್ಯಾನಿಸಿ `SVR()` ಮತ್ತು ಮಾದರಿಯ ಹೈಪರ್‌ಪ್ಯಾರಾಮೀಟರ್‌ಗಳಾದ kernel, gamma, c ಮತ್ತು epsilon ಅನ್ನು ಒದಗಿಸಿ
  2. ಇದನ್ನು ಕರೆದು ತರಬೇತಿ ಡೇಟಾಕ್ಕಾಗಿ ಮಾದರಿಯನ್ನು ಸಿದ್ಧಪಡಿಸಿ `fit()` ಫಂಕ್ಷನ್
  3. ಇದನ್ನು ಕರೆದು ಮುನ್ಸೂಚನೆಗಳನ್ನು ಮಾಡಿ `predict()` ಫಂಕ್ಷನ್

ಈಗ ನಾವು SVR ಮಾದರಿಯನ್ನು ರಚಿಸುತ್ತೇವೆ. ಇಲ್ಲಿ ನಾವು ಬಳಸುವುದು [RBF ಕರ್ನಲ್](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), ಮತ್ತು gamma, C ಹಾಗೂ epsilon ಹೈಪರ್‌ಪ್ಯಾರಾಮೀಟರ್‌ಗಳನ್ನು ಕ್ರಮವಾಗಿ 0.5, 10 ಮತ್ತು 0.05 ಎಂದು ಹೊಂದಿಸುತ್ತೇವೆ.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### ತರಬೇತಿ ಡೇಟಾದ ಮೇಲೆ ಮಾದರಿಯನ್ನು ಹೊಂದಿಸಿ [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### ಮಾದರಿಯ ಮುನ್ಸೂಚನೆಗಳನ್ನು ಮಾಡಿ [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` ಹೊಂದಿಸಲಾದ ಮೌಲ್ಯಗಳನ್ನು ಒಳಗೊಂಡಿದೆ: ಮಾದರಿ ಕಲಿತ ಅದೇ ವಿಂಡೋಗಳಿಗಾಗಿ ಮಾಡಿದ ಮುನ್ಸೂಚನೆಗಳು. `y_test_pred` 44 ಪ್ರತ್ಯೇಕ, ಒಂದು ಗಂಟೆ ಮುಂದಿನ ಮುನ್ಸೂಚನೆಗಳನ್ನು ಒಳಗೊಂಡಿದೆ. ಪ್ರತಿಯೊಂದೂ ಹಿಂದಿನ ನಾಲ್ಕು **ಗಮನಿಸಿದ** ಲೋಡ್ ಮೌಲ್ಯಗಳನ್ನು ಬಳಸುತ್ತದೆ; ಆದ್ದರಿಂದ ಇದು ಒಂದೇ 44-ಗಂಟೆಗಳ ಮುನ್ಸೂಚನೆಯಲ್ಲ.

### ನಿಮ್ಮ ಮಾದರಿಯನ್ನು ಮೌಲ್ಯಮಾಪನ ಮಾಡಿ [^1]

ಮೌಲ್ಯಮಾಪನಕ್ಕಾಗಿ, ಮೊದಲು ಡೇಟಾವನ್ನು ಅದರ ಮೂಲ ಮಾಪಕಕ್ಕೆ ಹಿಂತಿರುಗಿಸುತ್ತೇವೆ. ನಂತರ, ಕಾರ್ಯಕ್ಷಮತೆಯನ್ನು ಪರಿಶೀಲಿಸಲು, ಮೂಲ ಮತ್ತು ಊಹಿಸಿದ ಕಾಲ ಸರಣಿಗಳನ್ನು ಚಿತ್ರಿಸಿ, MAPE ಫಲಿತಾಂಶವನ್ನೂ ಮುದ್ರಿಸುತ್ತೇವೆ.

ಊಹಿಸಿದ ಮತ್ತು ಮೂಲ ಔಟ್‌ಪುಟ್‌ಗಳನ್ನು ಸ್ಕೇಲ್ ಮಾಡಿ:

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

#### ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಡೇಟಾದಲ್ಲಿ ಮಾದರಿಯ ಕಾರ್ಯಕ್ಷಮತೆಯನ್ನು ಪರಿಶೀಲಿಸಿ [^1]

ನಮ್ಮ ಚಿತ್ರದಲ್ಲಿನ x-ಅಕ್ಷದಲ್ಲಿ ತೋರಿಸಲು ಡೇಟಾಸೆಟ್‌ನಿಂದ ಸಮಯಮುದ್ರಿಕೆಗಳನ್ನು ಪಡೆಯುತ್ತೇವೆ. ಮೊದಲ ಔಟ್‌ಪುಟ್‌ಗೆ ಇನ್‌ಪುಟ್ ಆಗಿ ಮೊದಲ ```timesteps-1``` ಮೌಲ್ಯಗಳನ್ನು ಬಳಸುತ್ತಿದ್ದೇವೆ; ಆದ್ದರಿಂದ ಔಟ್‌ಪುಟ್‌ಗಳ ಸಮಯಮುದ್ರಿಕೆಗಳು ಅದರ ನಂತರದಿಂದ ಪ್ರಾರಂಭವಾಗುತ್ತವೆ.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

ತರಬೇತಿ ಡೇಟಾದ ಮುನ್ಸೂಚನೆಗಳನ್ನು ಚಿತ್ರಿಸಿ:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![ತರಬೇತಿ ಡೇಟಾ ಮುನ್ಸೂಚನೆ](../../../../translated_images/kn/train-data-predict.3c4ef4e78553104f.webp)

ತರಬೇತಿ ಡೇಟಾಗಾಗಿ MAPE ಅನ್ನು ಮುದ್ರಿಸಿ

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

ಪರೀಕ್ಷಾ ಡೇಟಾದ ಮುನ್ಸೂಚನೆಗಳನ್ನು ಚಿತ್ರಿಸಿ

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![ಪರೀಕ್ಷಾ ಡೇಟಾ ಮುನ್ಸೂಚನೆ](../../../../translated_images/kn/test-data-predict.8afc47ee7e52874f.webp)

ಪರೀಕ್ಷಾ ಡೇಟಾಗಾಗಿ MAPE ಅನ್ನು ಮುದ್ರಿಸಿ

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

ಇತ್ತೀಚಿನ ಲೋಡ್ ಮೌಲ್ಯವನ್ನೇ ಊಹಿಸುವುದರಿಂದಲೂ ಇಷ್ಟೇ ಉತ್ತಮ ಫಲಿತಾಂಶ ಸಿಗುತ್ತದೆಯೇ? ಪ್ರತಿ ಪರೀಕ್ಷಾ ವಿಂಡೋದಲ್ಲಿ, ನಾಲ್ಕನೇ ಲೋಡ್ ಮೌಲ್ಯವನ್ನು ಬಳಸಿ ಐದನೆಯದನ್ನು ಊಹಿಸಿ. ಮೂಲ ಲೋಡ್ ಘಟಕಗಳನ್ನು ಬಳಸಿ, ಅದೇ 44 ಪರೀಕ್ಷಾ ಗಂಟೆಗಳಲ್ಲಿನ ಈ ಬೇಸ್‌ಲೈನ್‌ನ MAPE ಅನ್ನು SVR‌ನ MAPE ಜೊತೆ ಹೋಲಿಸಿ.

### ಪೂರ್ಣ ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ ಮಾದರಿಯ ಕಾರ್ಯಕ್ಷಮತೆಯನ್ನು ಪರಿಶೀಲಿಸಿ [^1]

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

![ಪೂರ್ಣ ಡೇಟಾ ಮುನ್ಸೂಚನೆ](../../../../translated_images/kn/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



ಪೂರ್ಣ ಸರಣಿಯ ಚಿತ್ರವು ಲೋಡ್‌ನಲ್ಲಿನ ಬದಲಾವಣೆಗಳನ್ನು ಮಾದರಿ ತಪ್ಪಿಸುವ ಅವಧಿಗಳನ್ನು ಗುರುತಿಸಲು ಸಹಾಯ ಮಾಡುತ್ತದೆ. ಇದರ MAPEಯಲ್ಲಿ ತರಬೇತಿ ಡೇಟಾವೂ ಸೇರಿದೆ; ಆದ್ದರಿಂದ, ನಂತರದ ಗಂಟೆಗಳನ್ನು ಮಾದರಿ ಎಷ್ಟು ಚೆನ್ನಾಗಿ ಮುನ್ಸೂಚಿಸಿತು ಎಂದು ನಿರ್ಧರಿಸಲು ಪ್ರತ್ಯೇಕ ಪರೀಕ್ಷಾ ಸ್ಕೋರ್ ಬಳಸಿ.

---

## 🚀ಸವಾಲು

- ವಿಭಿನ್ನ ಸೆಟ್ಟಿಂಗ್‌ಗಳನ್ನು ಪ್ರಯತ್ನಿಸಲು, ತರಬೇತಿ ಅವಧಿಯ ಕೊನೆಯ ಭಾಗವನ್ನು ಮೌಲ್ಯೀಕರಣಕ್ಕಾಗಿ ಮೀಸಲಿಡಿ. ಹಿಂದಿನ ಭಾಗದ ಮೇಲೆ ತರಬೇತಿ ನೀಡಿ, gamma, C ಮತ್ತು epsilon ಆಯ್ಕೆಮಾಡಲು ಮೌಲ್ಯೀಕರಣದ ಗಂಟೆಗಳನ್ನು ಬಳಸಿ. ಸೆಟ್ಟಿಂಗ್‌ಗಳನ್ನು ಆಯ್ಕೆ ಮಾಡಿದ ನಂತರ ಅಂತಿಮ ಪರಿಶೀಲನೆಗಾಗಿ ಪರೀಕ್ಷಾ ಅವಧಿಯನ್ನು ಹಾಗೆಯೇ ಇರಿಸಿ. [ಈ ಹೈಪರ್‌ಪ್ಯಾರಾಮೀಟರ್‌ಗಳ ಕುರಿತು ಇನ್ನಷ್ಟು ತಿಳಿಯಿರಿ](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- ಮಾದರಿಗಾಗಿ ವಿಭಿನ್ನ ಕರ್ನಲ್ ಫಂಕ್ಷನ್‌ಗಳನ್ನು ಪ್ರಯತ್ನಿಸಿ, ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿನ ಅವುಗಳ ಕಾರ್ಯಕ್ಷಮತೆಯನ್ನು ವಿಶ್ಲೇಷಿಸಿ. ಸಹಾಯಕವಾದ ದಾಖಲೆಯನ್ನು ಇಲ್ಲಿ ಕಾಣಬಹುದು [ಇಲ್ಲಿ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- ಇದಕ್ಕಾಗಿ ವಿಭಿನ್ನ ಮೌಲ್ಯಗಳನ್ನು ಪ್ರಯತ್ನಿಸಿ `timesteps` ಮುನ್ಸೂಚನೆ ಮಾಡಲು ಮಾದರಿ ಹಿಂದಿನ ಎಷ್ಟು ಕಾಲದ ಡೇಟಾವನ್ನು ನೋಡಬೇಕು ಎಂಬುದನ್ನು ನಿರ್ಧರಿಸಲು.

## [ಉಪನ್ಯಾಸಾನಂತರದ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## ಪುನರವಲೋಕನ ಮತ್ತು ಸ್ವಯಂ ಅಧ್ಯಯನ

ಈ ಪಾಠವು ಕಾಲ ಸರಣಿ ಮುನ್ಸೂಚನೆಗಾಗಿ SVR‌ನ ಅನ್ವಯವನ್ನು ಪರಿಚಯಿಸಿತು. SVR ಕುರಿತು ಇನ್ನಷ್ಟು ಓದಲು, ನೀವು ಉಲ್ಲೇಖಿಸಬಹುದು [ಈ ಬ್ಲಾಗ್](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). ಈ [scikit-learn ಕುರಿತ ದಸ್ತಾವೇಜು](https://scikit-learn.org/stable/modules/svm.html) ಸಾಮಾನ್ಯವಾಗಿ SVMಗಳ ಕುರಿತು ಹೆಚ್ಚು ಸಮಗ್ರ ವಿವರಣೆಯನ್ನು ಒದಗಿಸುತ್ತದೆ, [SVRಗಳ](https://scikit-learn.org/stable/modules/svm.html#regression) ಜೊತೆಗೆ ವಿಭಿನ್ನ [ಕರ್ನಲ್ ಫಂಕ್ಷನ್‌ಗಳ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) ಮತ್ತು ಅವುಗಳ ಪ್ಯಾರಾಮೀಟರ್‌ಗಳಂತಹ ಇತರ ಅಳವಡಿಕೆ ವಿವರಗಳನ್ನೂ ಒದಗಿಸುತ್ತದೆ.

## ಅಸೈನ್‌ಮೆಂಟ್

[ಹೊಸ SVR ಮಾದರಿ](assignment.md)



## ಕೃತಜ್ಞತೆಗಳು


[^1]: ಈ ವಿಭಾಗದಲ್ಲಿನ ಪಠ್ಯ, ಕೋಡ್ ಮತ್ತು ಔಟ್‌ಪುಟ್ ಅನ್ನು ಕೊಡುಗೆಯಾಗಿ ನೀಡಿದವರು [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: ಈ ವಿಭಾಗದಲ್ಲಿನ ಪಠ್ಯ, ಕೋಡ್ ಮತ್ತು ಔಟ್‌ಪುಟ್ ಅನ್ನು ಇಲ್ಲಿಂದ ತೆಗೆದುಕೊಳ್ಳಲಾಗಿದೆ [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->