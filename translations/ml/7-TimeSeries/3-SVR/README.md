# സപ്പോർട്ട് വെക്ടർ റിഗ്രസർ ഉപയോഗിച്ചുള്ള ടൈം സീരീസ് പ്രവചനം

മുൻപത്തെ പാഠത്തിൽ, ടൈം സീരീസ് പ്രവചനങ്ങൾ നടത്താൻ ARIMA മോഡൽ എങ്ങനെ ഉപയോഗിക്കാമെന്ന് നിങ്ങൾ പഠിച്ചു. ഇപ്പോൾ തുടർച്ചയായ ഡാറ്റ പ്രവചിക്കാൻ ഉപയോഗിക്കുന്ന റിഗ്രസർ മോഡലായ സപ്പോർട്ട് വെക്ടർ റിഗ്രസർ മോഡലിനെക്കുറിച്ച് പഠിക്കാം.

## [പാഠത്തിന് മുമ്പുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## ആമുഖം

ഈ പാഠത്തിൽ, മോഡലുകൾ നിർമ്മിക്കുന്നതിനുള്ള ഒരു പ്രത്യേക രീതി നിങ്ങൾ പഠിക്കും [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) റിഗ്രഷനായി, അഥവാ **SVR: സപ്പോർട്ട് വെക്ടർ റിഗ്രസർ**. 

### ടൈം സീരീസിന്റെ പശ്ചാത്തലത്തിൽ SVR [^1]

ടൈം സീരീസ് പ്രവചനത്തിൽ SVR-ന്റെ പ്രാധാന്യം മനസ്സിലാക്കുന്നതിനുമുമ്പ്, നിങ്ങൾ അറിയേണ്ട ചില പ്രധാന ആശയങ്ങൾ ഇതാ:

- **റിഗ്രഷൻ:** നൽകിയിരിക്കുന്ന ഇൻപുട്ടുകളുടെ ഒരു കൂട്ടത്തിൽ നിന്ന് തുടർച്ചയായ മൂല്യങ്ങൾ പ്രവചിക്കുന്നതിനുള്ള സൂപ്പർവൈസ്ഡ് ലേണിങ് സാങ്കേതികവിദ്യ. സാധ്യമായത്ര ഡാറ്റാ പോയിന്റുകൾ ഉൾക്കൊള്ളുന്ന ഒരു വളവ് (അല്ലെങ്കിൽ രേഖ) ഫീച്ചർ സ്പേസിൽ ഘടിപ്പിക്കുക എന്നതാണ് ആശയം. [ഇവിടെ ക്ലിക്ക് ചെയ്യുക](https://en.wikipedia.org/wiki/Regression_analysis) കൂടുതൽ വിവരങ്ങൾക്ക്.
- **സപ്പോർട്ട് വെക്ടർ മെഷീൻ (SVM):** വർഗ്ഗീകരണം, റിഗ്രഷൻ, ഔട്ട്‌ലിയർ കണ്ടെത്തൽ എന്നിവയ്ക്കായി ഉപയോഗിക്കുന്ന ഒരു തരം സൂപ്പർവൈസ്ഡ് മെഷീൻ ലേണിങ് മോഡൽ. ഫീച്ചർ സ്പേസിലെ ഒരു ഹൈപ്പർപ്ലെയിനാണ് ഈ മോഡൽ. വർഗ്ഗീകരണത്തിൽ ഇത് അതിർത്തിയായും റിഗ്രഷനിൽ ഏറ്റവും മികച്ച ഫിറ്റ് രേഖയായും പ്രവർത്തിക്കുന്നു. SVM-ൽ, ഡാറ്റാസെറ്റിനെ കൂടുതൽ അളവുകളുള്ള ഒരു സ്പേസിലേക്ക് മാറ്റാൻ സാധാരണയായി കേർണൽ ഫങ്ഷൻ ഉപയോഗിക്കുന്നു; അതുവഴി ഡാറ്റയെ എളുപ്പത്തിൽ വേർതിരിക്കാനാകും. [ഇവിടെ ക്ലിക്ക് ചെയ്യുക](https://en.wikipedia.org/wiki/Support-vector_machine) SVM-കളെക്കുറിച്ചുള്ള കൂടുതൽ വിവരങ്ങൾക്ക്.
- **സപ്പോർട്ട് വെക്ടർ റിഗ്രസർ (SVR):** ഏറ്റവും മികച്ച ഫിറ്റ് രേഖ കണ്ടെത്തുന്ന ഒരു തരം SVM (SVM-ൽ അത് ഒരു ഹൈപ്പർപ്ലെയിനാണ്) അതിൽ സാധ്യമായത്ര ഡാറ്റാ പോയിന്റുകൾ ഉൾപ്പെടുന്നു.

### എന്തുകൊണ്ട് SVR? [^1]

കഴിഞ്ഞ പാഠത്തിൽ, ടൈം സീരീസ് ഡാറ്റ പ്രവചിക്കാൻ വളരെ വിജയകരമായ ഒരു സ്റ്റാറ്റിസ്റ്റിക്കൽ ലീനിയർ രീതിയായ ARIMA-യെക്കുറിച്ച് നിങ്ങൾ പഠിച്ചു. എന്നാൽ പല സന്ദർഭങ്ങളിലും ടൈം സീരീസ് ഡാറ്റയിൽ *നോൺ-ലീനിയാരിറ്റി*, ഉണ്ടാകാം; അത് ലീനിയർ മോഡലുകൾക്ക് പ്രതിനിധീകരിക്കാനാവില്ല. അത്തരം സന്ദർഭങ്ങളിൽ, റിഗ്രഷൻ ജോലികൾക്കായി ഡാറ്റയിലെ നോൺ-ലീനിയാരിറ്റി പരിഗണിക്കാനുള്ള SVM-ന്റെ കഴിവ്, ടൈം സീരീസ് പ്രവചനത്തിൽ SVR-നെ വിജയകരമാക്കുന്നു.

## വ്യായാമം - ഒരു SVR മോഡൽ നിർമ്മിക്കുക

ഡാറ്റ തയ്യാറാക്കുന്നതിനുള്ള ആദ്യത്തെ ചില ഘട്ടങ്ങൾ മുൻപത്തെ പാഠത്തിലെ [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

ഈ പാഠത്തിലെ [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) ഫോൾഡർ തുറന്ന് [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) ഫയൽ കണ്ടെത്തുക.[^2]

1. നോട്ട്ബുക്ക് പ്രവർത്തിപ്പിച്ച് ആവശ്യമായ ലൈബ്രറികൾ ഇംപോർട്ട് ചെയ്യുക:  [^2]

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

2. ഡാറ്റ ഇതിൽ നിന്ന് ലോഡ് ചെയ്യുക `/data/energy.csv` ഫയൽ Pandas ഡാറ്റാഫ്രെയിമിലേക്ക് ലോഡ് ചെയ്ത് പരിശോധിക്കുക:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. 2012 ജനുവരി മുതൽ 2014 ഡിസംബർ വരെയുള്ള ലഭ്യമായ എല്ലാ ഊർജ ഡാറ്റയും പ്ലോട്ട് ചെയ്യുക: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![മുഴുവൻ ഡാറ്റ](../../../../translated_images/ml/full-data.a82ec9957e580e97.webp)

   ഇപ്പോൾ, നമ്മുടെ SVR മോഡൽ നിർമ്മിക്കാം.

### പരിശീലന, പരിശോധന ഡാറ്റാസെറ്റുകൾ സൃഷ്ടിക്കുക

ഇൻപുട്ട് വിൻഡോകൾ സൃഷ്ടിക്കുന്നതിന് മുമ്പ്, സമയക്രമമനുസരിച്ച് മണിക്കൂർ റീഡിങ്ങുകൾ വിഭജിക്കുക. ആദ്യകാല റീഡിങ്ങുകൾ ഉപയോഗിച്ച് പരിശീലിപ്പിക്കുകയും പിന്നീടുള്ളവ ഉപയോഗിച്ച് പരിശോധിക്കുകയും ചെയ്യുക. വിഭജനത്തിന് മുമ്പ് റീഡിങ്ങുകൾ ഷഫിൾ ചെയ്താൽ, പ്രവചനം നടത്തേണ്ട സമയത്ത് ഭാവിയിലായിരുന്ന തീയതികളിൽ നിന്ന് മോഡൽ പഠിക്കാൻ ഇടയാകും. [^2]

1. പരിശീലനത്തിനായി 2014 നവംബർ 1 മുതൽ ഡിസംബർ 29 വരെയുള്ള ഡാറ്റ ഉപയോഗിക്കുക. അവസാന 48 മണിക്കൂർ—ഡിസംബർ 30, 31—പരിശോധനയ്ക്കായി മാറ്റിവെക്കുക: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. വ്യത്യാസങ്ങൾ ദൃശ്യവൽക്കരിക്കുക: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![പരിശീലന, പരിശോധന ഡാറ്റ](../../../../translated_images/ml/train-test.ead0cecbfc341921.webp)



### പരിശീലനത്തിനായി ഡാറ്റ തയ്യാറാക്കുക

ഇപ്പോൾ, ഡാറ്റ ഫിൽട്ടർ ചെയ്യുകയും സ്കെയിൽ ചെയ്യുകയും ചെയ്ത് പരിശീലനത്തിനായി തയ്യാറാക്കണം. ആവശ്യമായ സമയപരിധികളും കോളങ്ങളും മാത്രം ഉൾപ്പെടുത്താൻ ഡാറ്റാസെറ്റ് ഫിൽട്ടർ ചെയ്യുക. ഡാറ്റ 0,1 ഇടവേളയിൽ വരുന്നതിന് സ്കെയിൽ ചെയ്യുക.

1. മുകളിൽ പറഞ്ഞ സമയപരിധികളും ആവശ്യമായ 'load' കോളവും തീയതിയും മാത്രം ഉൾപ്പെടുത്തുന്നതിനായി യഥാർത്ഥ ഡാറ്റാസെറ്റ് ഫിൽട്ടർ ചെയ്യുക: [^2]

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
   
2. പരിശീലന ഡാറ്റയെ പരിധിക്കുള്ളിൽ വരുന്നതായി സ്കെയിൽ ചെയ്യുക (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. ഇപ്പോൾ, പരിശോധനാ ഡാറ്റ സ്കെയിൽ ചെയ്യുക: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### ടൈം-സ്റ്റെപ്പുകളുള്ള ഡാറ്റ സൃഷ്ടിക്കുക [^1]

SVR-നായി, ഇൻപുട്ട് ഡാറ്റയെ ഈ രൂപത്തിലേക്ക് മാറ്റുക `[batch, timesteps]`. `train_data` കൂടാതെ `test_data` ടൈം സ്റ്റെപ്പുകളെ സൂചിപ്പിക്കുന്ന ഒരു പുതിയ അളവ് ഉണ്ടായിരിക്കുന്ന തരത്തിൽ. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

ഈ ഉദാഹരണത്തിനായി, നാം എടുക്കുന്നത് `timesteps = 5`. അതിനാൽ, മോഡലിലേക്കുള്ള ഇൻപുട്ടുകൾ ആദ്യത്തെ 4 ടൈം സ്റ്റെപ്പുകളിലെ ഡാറ്റയാണ്; ഔട്ട്പുട്ട് അഞ്ചാമത്തെ ടൈം സ്റ്റെപ്പിലെ ഡാറ്റയായിരിക്കും.

```python
timesteps=5
```

നെസ്റ്റഡ് ലിസ്റ്റ് കോംപ്രിഹെൻഷൻ ഉപയോഗിച്ച് പരിശീലന ഡാറ്റയെ 2D ടെൻസറാക്കി മാറ്റുക:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

പരിശോധനാ ഡാറ്റയെ 2D ടെൻസറാക്കി മാറ്റുക:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 പരിശീലന, പരിശോധന ഡാറ്റയിൽ നിന്ന് ഇൻപുട്ടുകളും ഔട്ട്പുട്ടുകളും തിരഞ്ഞെടുക്കുക:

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

### SVR നടപ്പിലാക്കുക [^1]

ഇപ്പോൾ SVR നടപ്പിലാക്കാം. ഈ നടപ്പാക്കലിനെക്കുറിച്ച് കൂടുതൽ വായിക്കാൻ, നിങ്ങൾക്ക് കാണാം [ഈ ഡോക്യുമെന്റേഷൻ](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). നടപ്പാക്കലിനായി, ഈ ഘട്ടങ്ങൾ പിന്തുടരാം:

  1. വിളിച്ച് മോഡൽ നിർവചിക്കുക `SVR()` മോഡൽ ഹൈപ്പർപാരാമീറ്ററുകൾ കൈമാറുക: kernel, gamma, c, epsilon
  2. വിളിച്ച് പരിശീലന ഡാറ്റയ്ക്കായി മോഡൽ തയ്യാറാക്കുക `fit()` ഫങ്ഷൻ
  3. വിളിച്ച് പ്രവചനങ്ങൾ നടത്തുക `predict()` ഫങ്ഷൻ

ഇപ്പോൾ നാം ഒരു SVR മോഡൽ സൃഷ്ടിക്കുന്നു. ഇവിടെ നാം ഉപയോഗിക്കുന്നത് [RBF കേർണൽ](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel); കൂടാതെ gamma, C, epsilon ഹൈപ്പർപാരാമീറ്ററുകൾ യഥാക്രമം 0.5, 10, 0.05 ആയി സജ്ജമാക്കുന്നു.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### പരിശീലന ഡാറ്റയിൽ മോഡൽ ഫിറ്റ് ചെയ്യുക [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### മോഡൽ പ്രവചനങ്ങൾ നടത്തുക [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` ഫിറ്റ് ചെയ്ത മൂല്യങ്ങൾ ഉൾക്കൊള്ളുന്നു: മോഡൽ പഠിച്ച അതേ വിൻഡോകൾക്കായുള്ള പ്രവചനങ്ങൾ. `y_test_pred` 44 വ്യത്യസ്തമായ ഒരു മണിക്കൂർ മുന്നോട്ടുള്ള പ്രവചനങ്ങൾ ഉൾക്കൊള്ളുന്നു. ഓരോന്നും മുമ്പുള്ള നാല് **നിരീക്ഷിച്ച** ലോഡുകൾ ഉപയോഗിക്കുന്നു; അതിനാൽ ഇത് ഒറ്റ 44 മണിക്കൂർ പ്രവചനമല്ല.

### നിങ്ങളുടെ മോഡൽ വിലയിരുത്തുക [^1]

വിലയിരുത്തലിനായി, ആദ്യം ഡാറ്റയെ യഥാർത്ഥ സ്കെയിലിലേക്ക് തിരികെ മാറ്റും. തുടർന്ന്, പ്രകടനം പരിശോധിക്കാൻ യഥാർത്ഥവും പ്രവചിച്ചതുമായ ടൈം സീരീസ് പ്ലോട്ട് വരയ്ക്കുകയും MAPE ഫലം പ്രിന്റ് ചെയ്യുകയും ചെയ്യും.

പ്രവചിച്ചതും യഥാർത്ഥവുമായ ഔട്ട്പുട്ട് സ്കെയിൽ ചെയ്യുക:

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

#### പരിശീലന, പരിശോധന ഡാറ്റയിലെ മോഡലിന്റെ പ്രകടനം പരിശോധിക്കുക [^1]

പ്ലോട്ടിന്റെ x-അക്ഷത്തിൽ കാണിക്കുന്നതിനായി ഡാറ്റാസെറ്റിൽ നിന്ന് ടൈംസ്റ്റാമ്പുകൾ എടുക്കുന്നു. ആദ്യ ഔട്ട്പുട്ടിനുള്ള ഇൻപുട്ടായി ആദ്യത്തെ ```timesteps-1``` മൂല്യങ്ങൾ ഉപയോഗിക്കുന്നതിനാൽ, ഔട്ട്പുട്ടിനുള്ള ടൈംസ്റ്റാമ്പുകൾ അതിനുശേഷമാണ് ആരംഭിക്കുക.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

പരിശീലന ഡാറ്റയ്ക്കുള്ള പ്രവചനങ്ങൾ പ്ലോട്ട് ചെയ്യുക:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![പരിശീലന ഡാറ്റയുടെ പ്രവചനം](../../../../translated_images/ml/train-data-predict.3c4ef4e78553104f.webp)

പരിശീലന ഡാറ്റയ്ക്കുള്ള MAPE പ്രിന്റ് ചെയ്യുക

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

പരിശോധനാ ഡാറ്റയ്ക്കുള്ള പ്രവചനങ്ങൾ പ്ലോട്ട് ചെയ്യുക

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![പരിശോധനാ ഡാറ്റയുടെ പ്രവചനം](../../../../translated_images/ml/test-data-predict.8afc47ee7e52874f.webp)

പരിശോധനാ ഡാറ്റയ്ക്കുള്ള MAPE പ്രിന്റ് ചെയ്യുക

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

ഏറ്റവും പുതിയ ലോഡ് മാത്രം പ്രവചിക്കുന്നത് ഇത്രതന്നെ നല്ലതാകുമോ? ഓരോ പരിശോധനാ വിൻഡോയിലും, അഞ്ചാമത്തെ ലോഡ് പ്രവചിക്കാൻ നാലാമത്തെ ലോഡ് ഉപയോഗിക്കുക. യഥാർത്ഥ ലോഡ് യൂണിറ്റുകളിൽ, അതേ 44 പരിശോധനാ മണിക്കൂറുകളിലെ ഈ അടിസ്ഥാനരീതിയുടെ MAPE-യും SVR-ന്റെ MAPE-യും താരതമ്യം ചെയ്യുക.

### മുഴുവൻ ഡാറ്റാസെറ്റിലെ മോഡലിന്റെ പ്രകടനം പരിശോധിക്കുക [^1]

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

![മുഴുവൻ ഡാറ്റയുടെ പ്രവചനം](../../../../translated_images/ml/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



മുഴുവൻ സീരീസിന്റെ പ്ലോട്ട്, ലോഡിലെ മാറ്റങ്ങൾ മോഡലിന് പിടികിട്ടാത്ത കാലയളവുകൾ കണ്ടെത്താൻ സഹായിക്കുന്നു. അതിന്റെ MAPE-യിൽ പരിശീലന ഡാറ്റയും ഉൾപ്പെടുന്നു; അതിനാൽ പിന്നീടുള്ള മണിക്കൂറുകൾ മോഡൽ എത്ര നന്നായി പ്രവചിച്ചുവെന്ന് വിലയിരുത്താൻ പ്രത്യേക പരിശോധനാ സ്കോർ ഉപയോഗിക്കുക.

---

## 🚀വെല്ലുവിളി

- വ്യത്യസ്ത ക്രമീകരണങ്ങൾ പരീക്ഷിക്കാൻ, പരിശീലന കാലയളവിന്റെ അവസാനഭാഗം വാലിഡേഷനായി മാറ്റിവെക്കുക. ആദ്യഭാഗം ഉപയോഗിച്ച് ഫിറ്റ് ചെയ്യുക; gamma, C, epsilon എന്നിവ തിരഞ്ഞെടുക്കാൻ വാലിഡേഷൻ മണിക്കൂറുകൾ ഉപയോഗിക്കുക. ക്രമീകരണങ്ങൾ തിരഞ്ഞെടുത്തശേഷം അന്തിമ പരിശോധനയ്ക്കായി ടെസ്റ്റ് കാലയളവ് മാറ്റിവെക്കുക. [ഈ ഹൈപ്പർപാരാമീറ്ററുകളെക്കുറിച്ച് കൂടുതലറിയുക](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- മോഡലിനായി വ്യത്യസ്ത കേർണൽ ഫങ്ഷനുകൾ ഉപയോഗിച്ച് ഡാറ്റാസെറ്റിലെ അവയുടെ പ്രകടനം വിശകലനം ചെയ്യുക. സഹായകരമായ ഒരു ഡോക്യുമെന്റ് ലഭ്യമാണ് [ഇവിടെ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- വ്യത്യസ്ത മൂല്യങ്ങൾ ഉപയോഗിക്കാൻ ശ്രമിക്കുക `timesteps` പ്രവചനം നടത്തുന്നതിന് മോഡൽ എത്രമാത്രം പിന്നോട്ടുള്ള ഡാറ്റ നോക്കണമെന്ന് നിശ്ചയിക്കാൻ.

## [പാഠത്തിന് ശേഷമുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## ആവർത്തനവും സ്വയംപഠനവും

ടൈം സീരീസ് പ്രവചനത്തിൽ SVR-ന്റെ പ്രയോഗം പരിചയപ്പെടുത്താനാണ് ഈ പാഠം. SVR-നെക്കുറിച്ച് കൂടുതൽ വായിക്കാൻ, നിങ്ങൾക്ക് കാണാം [ഈ ബ്ലോഗ്](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). ഈ [scikit-learn-നെക്കുറിച്ചുള്ള ഡോക്യുമെന്റേഷൻ](https://scikit-learn.org/stable/modules/svm.html) പൊതുവെ SVM-കളെക്കുറിച്ച് കൂടുതൽ വിശദമായ വിശദീകരണം നൽകുന്നു, [SVR-കളെക്കുറിച്ചും](https://scikit-learn.org/stable/modules/svm.html#regression) വ്യത്യസ്തമായ [കേർണൽ ഫങ്ഷനുകൾ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) അവയുടെ പാരാമീറ്ററുകൾ ഉൾപ്പെടെയുള്ള മറ്റു നടപ്പാക്കൽ വിശദാംശങ്ങളെക്കുറിച്ചും.

## അസൈൻമെന്റ്

[ഒരു പുതിയ SVR മോഡൽ](assignment.md)



## കടപ്പാടുകൾ


[^1]: ഈ വിഭാഗത്തിലെ വാചകം, കോഡ്, ഔട്ട്പുട്ട് എന്നിവ സംഭാവന ചെയ്തത് [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: ഈ വിഭാഗത്തിലെ വാചകം, കോഡ്, ഔട്ട്പുട്ട് എന്നിവ എടുത്തത് [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**അറിയിപ്പ്**:
ഈ രേഖ AI പരിഭാഷാ സേവനം [Co-op Translator](https://github.com/Azure/co-op-translator) ഉപയോഗിച്ച് പരിഭാഷപ്പെടുത്തിയതാണ്. ഞങ്ങൾ കൃത്യതയ്ക്കായി ശ്രമിക്കുന്നുവെങ്കിലും, ഓട്ടോമേറ്റഡ് പരിഭാഷകളിൽ പിഴവുകൾ അല്ലെങ്കിൽ തെറ്റായ വിവരങ്ങൾ ഉണ്ടാകാൻ സാധ്യതയുണ്ട്. അതിന്റെ സ്വാഭാവിക ഭാഷയിലുള്ള അസൽ രേഖയാണ് പ്രാമാണികമായ ഉറവിടമായി പരിഗണിക്കേണ്ടത്. നിർണായകമായ വിവരങ്ങൾക്ക്, പ്രൊഫഷണൽ മനുഷ്യ പരിഭാഷ ശുപാർശ ചെയ്യുന്നു. ഈ പരിഭാഷ ഉപയോഗിച്ച് ഉണ്ടാകുന്ന തെറ്റിദ്ധാരണകൾ അല്ലെങ്കിൽ തെറ്റായ വ്യാഖ്യാനങ്ങൾക്കായി ഞങ്ങൾ ഉത്തരവാദികളല്ല.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->