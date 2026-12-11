# സപ്പോർട്ട് വെക്റ്റർ റിഗ്രസർ ഉപയോഗിച്ചുള്ള സമയ ശ്രേണി പ്രവചനം

കഴിഞ്ഞ പാഠത്തിൽ, സമയ ശ്രേണി പ്രവചനങ്ങൾ നടത്താൻ ARIMA മോഡൽ എങ്ങനെ ഉപയോഗിക്കാമെന്ന് നിങ്ങൾ പഠിച്ചു. തുടർച്ചയായ ഡാറ്റ പ്രവചിക്കാൻ ഉപയോഗിക്കുന്ന ഒരു റിഗ്രസർ മോഡലായ സപ്പോർട്ട് വെക്റ്റർ റിഗ്രസർ മോഡലിനെക്കുറിച്ചാണ് ഇനി നിങ്ങൾ പഠിക്കുക.

## [പാഠത്തിന് മുമ്പുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## ആമുഖം

ഈ പാഠത്തിൽ, റിഗ്രഷനായി [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) ഉപയോഗിച്ച് മോഡലുകൾ നിർമ്മിക്കുന്ന ഒരു പ്രത്യേക രീതി, അതായത് **SVR: സപ്പോർട്ട് വെക്റ്റർ റിഗ്രസർ**, നിങ്ങൾ കണ്ടെത്തും.

### സമയ ശ്രേണിയുടെ പശ്ചാത്തലത്തിൽ SVR [^1]

സമയ ശ്രേണി പ്രവചനത്തിൽ SVR-ന്റെ പ്രാധാന്യം മനസ്സിലാക്കുന്നതിനുമുമ്പ്, നിങ്ങൾ അറിഞ്ഞിരിക്കേണ്ട പ്രധാനപ്പെട്ട ചില ആശയങ്ങൾ ഇവയാണ്:

- **റിഗ്രഷൻ:** നൽകിയിരിക്കുന്ന ഇൻപുട്ടുകളുടെ ഒരു കൂട്ടത്തിൽ നിന്ന് തുടർച്ചയായ മൂല്യങ്ങൾ പ്രവചിക്കാനുള്ള സൂപ്പർവൈസ്ഡ് ലേണിങ് സാങ്കേതികത. ഫീച്ചർ സ്പേസിൽ പരമാവധി ഡാറ്റാ പോയിന്റുകൾ ഉൾക്കൊള്ളുന്ന ഒരു വളവ് (അല്ലെങ്കിൽ രേഖ) ഘടിപ്പിക്കുകയാണ് ഇതിന്റെ ആശയം. കൂടുതൽ വിവരങ്ങൾക്ക് [ഇവിടെ ക്ലിക്ക് ചെയ്യുക](https://en.wikipedia.org/wiki/Regression_analysis).
- **സപ്പോർട്ട് വെക്റ്റർ മെഷീൻ (SVM):** വർഗ്ഗീകരണം, റിഗ്രഷൻ, ഔട്ട്‌ലയർ കണ്ടെത്തൽ എന്നിവയ്ക്കായി ഉപയോഗിക്കുന്ന ഒരു തരം സൂപ്പർവൈസ്ഡ് മെഷീൻ ലേണിങ് മോഡൽ. ഫീച്ചർ സ്പേസിലെ ഒരു ഹൈപ്പർപ്ലെയിനാണ് ഈ മോഡൽ; വർഗ്ഗീകരണത്തിൽ ഇത് ഒരു അതിരായും, റിഗ്രഷനിൽ ഏറ്റവും നന്നായി യോജിക്കുന്ന രേഖയായും പ്രവർത്തിക്കുന്നു. SVM-ൽ, ഡാറ്റാസെറ്റിനെ കൂടുതൽ അളവുകളുള്ള ഒരു സ്പേസിലേക്ക് മാറ്റാൻ പൊതുവെ കേർണൽ ഫങ്ഷൻ ഉപയോഗിക്കുന്നു, അതുവഴി അവയെ എളുപ്പത്തിൽ വേർതിരിക്കാനാകും. SVM-കളെക്കുറിച്ച് കൂടുതൽ വിവരങ്ങൾക്ക് [ഇവിടെ ക്ലിക്ക് ചെയ്യുക](https://en.wikipedia.org/wiki/Support-vector_machine).
- **സപ്പോർട്ട് വെക്റ്റർ റിഗ്രസർ (SVR):** ഏറ്റവും കൂടുതൽ ഡാറ്റാ പോയിന്റുകളുള്ള, ഏറ്റവും നന്നായി യോജിക്കുന്ന രേഖ (SVM-ന്റെ കാര്യത്തിൽ ഹൈപ്പർപ്ലെയിൻ) കണ്ടെത്തുന്ന ഒരു തരം SVM.

### എന്തുകൊണ്ട് SVR? [^1]

കഴിഞ്ഞ പാഠത്തിൽ, സമയ ശ്രേണി ഡാറ്റ പ്രവചിക്കാൻ വളരെ വിജയകരമായ ഒരു സ്റ്റാറ്റിസ്റ്റിക്കൽ ലീനിയർ രീതിയായ ARIMA-യെക്കുറിച്ച് നിങ്ങൾ പഠിച്ചു. എന്നിരുന്നാലും, പല സാഹചര്യങ്ങളിലും സമയ ശ്രേണി ഡാറ്റയ്ക്ക് *നോൺ-ലീനിയാരിറ്റി* ഉണ്ടായിരിക്കും, അത് ലീനിയർ മോഡലുകൾ ഉപയോഗിച്ച് മാപ്പ് ചെയ്യാൻ കഴിയില്ല. ഇത്തരം സന്ദർഭങ്ങളിൽ, റിഗ്രഷൻ ടാസ്കുകൾക്കായി ഡാറ്റയിലെ നോൺ-ലീനിയാരിറ്റി പരിഗണിക്കാനുള്ള SVM-ന്റെ കഴിവാണ് സമയ ശ്രേണി പ്രവചനത്തിൽ SVR-നെ വിജയകരമാക്കുന്നത്.

## അഭ്യാസം - ഒരു SVR മോഡൽ നിർമ്മിക്കുക

ഡാറ്റ തയ്യാറാക്കുന്നതിനുള്ള ആദ്യത്തെ കുറച്ച് ഘട്ടങ്ങൾ [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA) സംബന്ധിച്ച മുൻ പാഠത്തിലെ ഘട്ടങ്ങൾ പോലെയാണ്.

ഈ പാഠത്തിലെ [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) ഫോൾഡർ തുറന്ന് [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) ഫയൽ കണ്ടെത്തുക.[^2]

1. നോട്ട്ബുക്ക് പ്രവർത്തിപ്പിച്ച് ആവശ്യമായ ലൈബ്രറികൾ ഇംപോർട്ട് ചെയ്യുക: [^2]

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

2. `/data/energy.csv` ഫയലിൽ നിന്ന് ഡാറ്റ ലോഡ് ചെയ്ത് ഒരു Pandas ഡാറ്റാഫ്രെയിമിലേക്ക് ചേർക്കുക, തുടർന്ന് പരിശോധിക്കുക: [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. 2012 ജനുവരി മുതൽ 2014 ഡിസംബർ വരെയുള്ള ലഭ്യമായ എല്ലാ ഊർജ്ജ ഡാറ്റയും പ്ലോട്ട് ചെയ്യുക: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![മുഴുവൻ ഡാറ്റ](../../../../translated_images/ml/full-data.a82ec9957e580e97.webp)

   ഇനി, നമ്മുടെ SVR മോഡൽ നിർമ്മിക്കാം.

### പരിശീലന, പരിശോധന ഡാറ്റാസെറ്റുകൾ സൃഷ്ടിക്കുക

ഇപ്പോൾ നിങ്ങളുടെ ഡാറ്റ ലോഡ് ചെയ്തിട്ടുണ്ട്, അതിനാൽ അതിനെ പരിശീലന, പരിശോധന സെറ്റുകളായി വേർതിരിക്കാം. തുടർന്ന്, SVR-ന് ആവശ്യമായ സമയ-ഘട്ടത്തെ അടിസ്ഥാനമാക്കിയുള്ള ഡാറ്റാസെറ്റ് സൃഷ്ടിക്കാൻ ഡാറ്റയുടെ ആകൃതി മാറ്റും. പരിശീലന സെറ്റിൽ നിങ്ങളുടെ മോഡലിനെ പരിശീലിപ്പിക്കും. മോഡൽ പരിശീലനം പൂർത്തിയാക്കിയ ശേഷം, മൊത്തത്തിലുള്ള പ്രകടനം കാണാൻ പരിശീലന സെറ്റിലും പരിശോധന സെറ്റിലും തുടർന്ന് മുഴുവൻ ഡാറ്റാസെറ്റിലും അതിന്റെ കൃത്യത വിലയിരുത്തും. പരിശീലന സെറ്റിന് ശേഷമുള്ള ഒരു കാലയളവാണ് പരിശോധന സെറ്റിൽ ഉൾപ്പെട്ടിരിക്കുന്നതെന്ന് ഉറപ്പാക്കണം; അതുവഴി ഭാവിയിലെ സമയ കാലയളവുകളിൽ നിന്നുള്ള വിവരങ്ങൾ മോഡലിന് ലഭിക്കില്ല [^2] (ഇതിനെ *ഓവർഫിറ്റിങ്* എന്ന് വിളിക്കുന്നു).

1. 2014 സെപ്റ്റംബർ 1 മുതൽ ഒക്ടോബർ 31 വരെയുള്ള രണ്ട് മാസക്കാലയളവ് പരിശീലന സെറ്റിലേക്ക് മാറ്റിവെക്കുക. പരിശോധന സെറ്റിൽ 2014 നവംബർ 1 മുതൽ ഡിസംബർ 31 വരെയുള്ള രണ്ട് മാസക്കാലയളവ് ഉൾപ്പെടും: [^2]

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

ഇപ്പോൾ, ഡാറ്റ ഫിൽട്ടർ ചെയ്യുകയും സ്കെയിൽ ചെയ്യുകയും ചെയ്ത് പരിശീലനത്തിനായി തയ്യാറാക്കണം. ആവശ്യമായ സമയ കാലയളവുകളും കോളങ്ങളും മാത്രം ഉൾപ്പെടുത്താൻ ഡാറ്റാസെറ്റ് ഫിൽട്ടർ ചെയ്യുക; ഡാറ്റ 0,1 ഇടവേളയിൽ വരുമെന്ന് ഉറപ്പാക്കാൻ സ്കെയിൽ ചെയ്യുക.

1. മുകളിൽ പറഞ്ഞ കാലയളവുകൾ ഓരോ സെറ്റിലും ഉൾപ്പെടുത്തി, ആവശ്യമായ 'load' കോളവും തീയതിയും മാത്രം ഉൾക്കൊള്ളുന്ന രീതിയിൽ യഥാർത്ഥ ഡാറ്റാസെറ്റ് ഫിൽട്ടർ ചെയ്യുക: [^2]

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

2. പരിശീലന ഡാറ്റയെ (0, 1) പരിധിയിലാക്കുക: [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```

4. ഇനി, പരിശോധന ഡാറ്റ സ്കെയിൽ ചെയ്യുക: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### സമയ-ഘട്ടങ്ങളുള്ള ഡാറ്റ സൃഷ്ടിക്കുക [^1]

SVR-നായി, ഇൻപുട്ട് ഡാറ്റയെ `[batch, timesteps]` രൂപത്തിലേക്ക് മാറ്റുന്നു. അതിനായി, നിലവിലുള്ള `train_data`, `test_data` എന്നിവയുടെ ആകൃതി മാറ്റി, സമയ ഘട്ടങ്ങളെ സൂചിപ്പിക്കുന്ന ഒരു പുതിയ മാനം ചേർക്കുന്നു.

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

ഈ ഉദാഹരണത്തിനായി, `timesteps = 5` എടുക്കുന്നു. അതിനാൽ, മോഡലിലേക്കുള്ള ഇൻപുട്ടുകൾ ആദ്യത്തെ 4 സമയ ഘട്ടങ്ങളിലെ ഡാറ്റയാണ്, ഔട്ട്പുട്ട് അഞ്ചാമത്തെ സമയ ഘട്ടത്തിലെ ഡാറ്റയായിരിക്കും.

```python
timesteps=5
```

നെസ്റ്റഡ് ലിസ്റ്റ് കോംപ്രിഹെൻഷൻ ഉപയോഗിച്ച് പരിശീലന ഡാറ്റയെ 2D ടെൻസറാക്കി മാറ്റുന്നു:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

പരിശോധന ഡാറ്റയെ 2D ടെൻസറാക്കി മാറ്റുന്നു:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

പരിശീലന, പരിശോധന ഡാറ്റയിൽ നിന്ന് ഇൻപുട്ടുകളും ഔട്ട്പുട്ടുകളും തിരഞ്ഞെടുക്കുന്നു:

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

ഇപ്പോൾ, SVR നടപ്പിലാക്കാനുള്ള സമയമായി. ഈ നടപ്പാക്കലിനെക്കുറിച്ച് കൂടുതൽ വായിക്കാൻ, [ഈ ഡോക്യുമെന്റേഷൻ](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html) പരിശോധിക്കാം. നമ്മുടെ നടപ്പാക്കലിൽ, ഈ ഘട്ടങ്ങൾ പിന്തുടരുന്നു:

  1. `SVR()` വിളിച്ച്, kernel, gamma, c, epsilon എന്നീ മോഡൽ ഹൈപ്പർപാരാമീറ്ററുകൾ നൽകിക്കൊണ്ട് മോഡൽ നിർവചിക്കുക
  2. `fit()` ഫങ്ഷൻ വിളിച്ച് പരിശീലന ഡാറ്റയ്ക്കായി മോഡൽ തയ്യാറാക്കുക
  3. `predict()` ഫങ്ഷൻ വിളിച്ച് പ്രവചനങ്ങൾ നടത്തുക

ഇനി ഒരു SVR മോഡൽ സൃഷ്ടിക്കാം. ഇവിടെ [RBF കേർണൽ](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel) ഉപയോഗിച്ച്, gamma, C, epsilon ഹൈപ്പർപാരാമീറ്ററുകൾ യഥാക്രമം 0.5, 10, 0.05 ആയി സജ്ജമാക്കുന്നു.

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

നിങ്ങൾ SVR നിർമ്മിച്ചു! ഇനി അതിനെ വിലയിരുത്തണം.

### നിങ്ങളുടെ മോഡൽ വിലയിരുത്തുക [^1]

വിലയിരുത്തലിനായി, ആദ്യം ഡാറ്റയെ അതിന്റെ യഥാർത്ഥ സ്കെയിലിലേക്ക് തിരികെ മാറ്റും. തുടർന്ന്, പ്രകടനം പരിശോധിക്കാൻ യഥാർത്ഥവും പ്രവചിച്ചതുമായ സമയ ശ്രേണി പ്ലോട്ടുകൾ വരയ്ക്കുകയും MAPE ഫലം പ്രിന്റ് ചെയ്യുകയും ചെയ്യും.

പ്രവചിച്ച ഔട്ട്പുട്ടും യഥാർത്ഥ ഔട്ട്പുട്ടും സ്കെയിൽ ചെയ്യുക:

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

#### പരിശീലന, പരിശോധന ഡാറ്റയിലെ മോഡൽ പ്രകടനം പരിശോധിക്കുക [^1]

നമ്മുടെ പ്ലോട്ടിന്റെ x-അക്ഷത്തിൽ കാണിക്കാൻ ഡാറ്റാസെറ്റിൽ നിന്ന് ടൈംസ്റ്റാമ്പുകൾ എടുക്കുന്നു. ആദ്യത്തെ ഔട്ട്പുട്ടിനുള്ള ഇൻപുട്ടായി ആദ്യത്തെ ```timesteps-1``` മൂല്യങ്ങൾ ഉപയോഗിക്കുന്നതിനാൽ, ഔട്ട്പുട്ടിനുള്ള ടൈംസ്റ്റാമ്പുകൾ അതിന് ശേഷമാണ് ആരംഭിക്കുക എന്ന കാര്യം ശ്രദ്ധിക്കുക.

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

![പരിശീലന ഡാറ്റാ പ്രവചനം](../../../../translated_images/ml/train-data-predict.3c4ef4e78553104f.webp)

പരിശീലന ഡാറ്റയ്ക്കുള്ള MAPE പ്രിന്റ് ചെയ്യുക

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

പരിശോധന ഡാറ്റയ്ക്കുള്ള പ്രവചനങ്ങൾ പ്ലോട്ട് ചെയ്യുക

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![പരിശോധന ഡാറ്റാ പ്രവചനം](../../../../translated_images/ml/test-data-predict.8afc47ee7e52874f.webp)

പരിശോധന ഡാറ്റയ്ക്കുള്ള MAPE പ്രിന്റ് ചെയ്യുക

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

🏆 പരിശോധന ഡാറ്റാസെറ്റിൽ നിങ്ങൾക്ക് വളരെ നല്ല ഫലം ലഭിച്ചു!

### മുഴുവൻ ഡാറ്റാസെറ്റിലെ മോഡൽ പ്രകടനം പരിശോധിക്കുക [^1]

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

![മുഴുവൻ ഡാറ്റയ്ക്കുള്ള പ്രവചനം](../../../../translated_images/ml/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



🏆 മികച്ച പ്ലോട്ടുകൾ, നല്ല കൃത്യതയുള്ള ഒരു മോഡലിനെ കാണിക്കുന്നു. നന്നായി ചെയ്തു!

---

## 🚀വെല്ലുവിളി

- മോഡൽ സൃഷ്ടിക്കുമ്പോൾ ഹൈപ്പർപാരാമീറ്ററുകൾ (gamma, C, epsilon) മാറ്റിനോക്കി, പരിശോധന ഡാറ്റയിൽ ഏത് ഹൈപ്പർപാരാമീറ്റർ സെറ്റാണ് മികച്ച ഫലം നൽകുന്നതെന്ന് വിലയിരുത്തുക. ഈ ഹൈപ്പർപാരാമീറ്ററുകളെക്കുറിച്ച് കൂടുതൽ അറിയാൻ, [ഇവിടെയുള്ള](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel) ഡോക്യുമെന്റേഷൻ പരിശോധിക്കാം.
- മോഡലിനായി വ്യത്യസ്ത കേർണൽ ഫങ്ഷനുകൾ ഉപയോഗിച്ചുനോക്കി, ഡാറ്റാസെറ്റിലെ അവയുടെ പ്രകടനം വിശകലനം ചെയ്യുക. സഹായകരമായ ഒരു ഡോക്യുമെന്റ് [ഇവിടെ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) ലഭ്യമാണ്.
- പ്രവചനം നടത്താൻ മോഡൽ എത്ര സമയ ഘട്ടങ്ങൾ പിന്നിലേക്ക് നോക്കണമെന്ന് നിശ്ചയിക്കാൻ `timesteps`-ന് വ്യത്യസ്ത മൂല്യങ്ങൾ ഉപയോഗിച്ചുനോക്കുക.

## [പാഠത്തിനു ശേഷമുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## അവലോകനവും സ്വയം പഠനവും

സമയ ശ്രേണി പ്രവചനത്തിനായി SVR ഉപയോഗിക്കുന്നതിനെ പരിചയപ്പെടുത്താനാണ് ഈ പാഠം ലക്ഷ്യമിട്ടത്. SVR-നെക്കുറിച്ച് കൂടുതൽ വായിക്കാൻ, [ഈ ബ്ലോഗ്](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/) പരിശോധിക്കാം. ഈ [scikit-learn ഡോക്യുമെന്റേഷൻ](https://scikit-learn.org/stable/modules/svm.html) SVM-കളെക്കുറിച്ചുള്ള പൊതുവായും കൂടുതൽ സമഗ്രവുമായ വിശദീകരണവും, [SVR-കളെക്കുറിച്ചും](https://scikit-learn.org/stable/modules/svm.html#regression), ഉപയോഗിക്കാവുന്ന വ്യത്യസ്ത [കേർണൽ ഫങ്ഷനുകൾ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions), അവയുടെ പാരാമീറ്ററുകൾ തുടങ്ങിയ മറ്റ് നടപ്പാക്കൽ വിശദാംശങ്ങളും നൽകുന്നു.

## അസൈൻമെന്റ്

[ഒരു പുതിയ SVR മോഡൽ](assignment.md)



## കടപ്പാട്


[^1]: ഈ വിഭാഗത്തിലെ വാചകം, കോഡ്, ഔട്ട്പുട്ട് എന്നിവ [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD) സംഭാവന ചെയ്തതാണ്
[^2]: ഈ വിഭാഗത്തിലെ വാചകം, കോഡ്, ഔട്ട്പുട്ട് എന്നിവ [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)യിൽ നിന്ന് എടുത്തതാണ്

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**അറിയിപ്പ്**:
ഈ രേഖ AI പരിഭാഷാ സേവനം [Co-op Translator](https://github.com/Azure/co-op-translator) ഉപയോഗിച്ച് പരിഭാഷപ്പെടുത്തിയതാണ്. ഞങ്ങൾ കൃത്യതയ്ക്കായി ശ്രമിക്കുന്നുവെങ്കിലും, ഓട്ടോമേറ്റഡ് പരിഭാഷകളിൽ പിഴവുകൾ അല്ലെങ്കിൽ തെറ്റായ വിവരങ്ങൾ ഉണ്ടാകാൻ സാധ്യതയുണ്ട്. അതിന്റെ സ്വാഭാവിക ഭാഷയിലുള്ള അസൽ രേഖയാണ് പ്രാമാണികമായ ഉറവിടമായി പരിഗണിക്കേണ്ടത്. നിർണായകമായ വിവരങ്ങൾക്ക്, പ്രൊഫഷണൽ മനുഷ്യ പരിഭാഷ ശുപാർശ ചെയ്യുന്നു. ഈ പരിഭാഷ ഉപയോഗിച്ച് ഉണ്ടാകുന്ന തെറ്റിദ്ധാരണകൾ അല്ലെങ്കിൽ തെറ്റായ വ്യാഖ്യാനങ്ങൾക്കായി ഞങ്ങൾ ഉത്തരവാദികളല്ല.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->