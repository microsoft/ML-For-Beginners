# ပံ့ပိုးဗက်တာရီဂရက်ဆာကို အသုံးပြု၍ အချိန်စီးရီး ခန့်မှန်းခြင်း

ယခင်သင်ခန်းစာတွင် အချိန်စီးရီး ခန့်မှန်းချက်များပြုလုပ်ရန် ARIMA မော်ဒယ်ကို အသုံးပြုနည်းကို သင်လေ့လာခဲ့သည်။ ယခုတွင် ဆက်တိုက်တန်ဖိုးရှိသော ဒေတာများကို ခန့်မှန်းရန် အသုံးပြုသည့် ရီဂရက်ဆာမော်ဒယ်ဖြစ်သော Support Vector Regressor မော်ဒယ်ကို လေ့လာမည်။

## [သင်ခန်းစာမတိုင်မီ စာမေးပွဲ](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## နိဒါန်း

ဤသင်ခန်းစာတွင် မော်ဒယ်များတည်ဆောက်ရန် သတ်မှတ်ထားသောနည်းလမ်းတစ်ခုကို [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) ရီဂရက်ရှင်းအတွက် အသုံးပြုပုံ၊ သို့မဟုတ် **SVR: Support Vector Regressor**. 

### အချိန်စီးရီးအခြေအနေတွင် SVR [^1]

အချိန်စီးရီး ခန့်မှန်းမှုတွင် SVR ၏ အရေးပါမှုကို နားမလည်မီ သိထားသင့်သည့် အရေးကြီးသော အယူအဆအချို့မှာ အောက်ပါအတိုင်းဖြစ်သည်-

- **ရီဂရက်ရှင်း:** ပေးထားသော အဝင်တန်ဖိုးများမှ ဆက်တိုက်တန်ဖိုးများကို ခန့်မှန်းရန် ကြီးကြပ်သင်ယူမှုနည်းလမ်းတစ်ခုဖြစ်သည်။ အချက်အလက်များကို အများဆုံးပါဝင်စေသော မျဉ်းကွေးတစ်ခုကို အံကိုက်ဖြစ်အောင် ဆွဲခြင်း (သို့မဟုတ် မျဉ်းဖြောင့်) သည် အင်္ဂါရပ်နေရာရှိ ဒေတာအချက်အလက် အများဆုံးနှင့် ကိုက်ညီစေသည့် နည်းလမ်းဖြစ်သည်။ [ဤနေရာကို နှိပ်ပါ](https://en.wikipedia.org/wiki/Regression_analysis) အသေးစိတ်အချက်အလက်များအတွက်။
- **ပံ့ပိုးဗက်တာစက် (SVM):** အမျိုးအစားခွဲခြားခြင်း၊ ရီဂရက်ရှင်းနှင့် အစွန်းထွက်တန်ဖိုးများ ရှာဖွေခြင်းအတွက် အသုံးပြုသည့် ကြီးကြပ်သင်ယူမှု စက်သင်ယူမှုပုံစံတစ်မျိုးဖြစ်သည်။ မော်ဒယ်သည် အင်္ဂါရပ်နေရာရှိ ဟိုက်ပါလေယာဉ်တစ်ခုဖြစ်ပြီး၊ အမျိုးအစားခွဲခြားရာတွင် နယ်နိမိတ်အဖြစ်၊ ရီဂရက်ရှင်းတွင် အကောင်းဆုံးအံကိုက်မျဉ်းအဖြစ် လုပ်ဆောင်သည်။ SVM တွင် ဒေတာအစုကို အတိုင်းအတာပိုများသော နေရာသို့ ပြောင်းလဲရန် Kernel function ကို ယေဘုယျအားဖြင့် အသုံးပြုသည်။ ထိုသို့ဖြင့် ဒေတာများကို အလွယ်တကူ ခွဲခြားနိုင်သည်။ [ဤနေရာကို နှိပ်ပါ](https://en.wikipedia.org/wiki/Support-vector_machine) SVM များအကြောင်း အသေးစိတ်သိရှိရန်။
- **ပံ့ပိုးဗက်တာရီဂရက်ဆာ (SVR):** အကောင်းဆုံးအံကိုက်မျဉ်းကို ရှာဖွေရန် အသုံးပြုသော SVM အမျိုးအစားတစ်ခု (SVM တွင် ဟိုက်ပါလေယာဉ်ဖြစ်သည့်) ဒေတာအချက်အလက် အများဆုံးနှင့် ကိုက်ညီသော မျဉ်းဖြစ်သည်။

### SVR ကို ဘာကြောင့်သုံးသလဲ။ [^1]

ယခင်သင်ခန်းစာတွင် အချိန်စီးရီးဒေတာကို ခန့်မှန်းရန် အလွန်ထိရောက်သော ကိန်းဂဏန်းဆိုင်ရာ လိုင်းယားနည်းလမ်းဖြစ်သည့် ARIMA အကြောင်း သင်လေ့လာခဲ့သည်။ သို့သော် အချိန်စီးရီးဒေတာများသည် များစွာသောအခြေအနေများတွင် *လိုင်းယားမဟုတ်သော သဘောသဘာဝ*, ရှိပြီး လိုင်းယားမော်ဒယ်များဖြင့် ကိုယ်စားပြု၍မရနိုင်ပါ။ ထိုသို့သောအခြေအနေများတွင် ဒေတာ၏ လိုင်းယားမဟုတ်သော သဘောသဘာဝကို ရီဂရက်ရှင်းလုပ်ငန်းများ၌ ထည့်သွင်းစဉ်းစားနိုင်သည့် SVM ၏စွမ်းရည်ကြောင့် SVR သည် အချိန်စီးရီးခန့်မှန်းရာတွင် ထိရောက်မှုရှိသည်။

## လက်တွေ့လေ့ကျင့်ခန်း - SVR မော်ဒယ်တည်ဆောက်ခြင်း

ဒေတာပြင်ဆင်ခြင်း၏ ပထမအဆင့်အချို့သည် ယခင်သင်ခန်းစာရှိ [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

သင်ခန်းစာ၏ [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) ဖိုလ်ဒါကို ဖွင့်ပြီး [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) ဖိုင်ကို ရှာပါ။[^2]

1. notebook ကို ဖွင့်ပြီး လိုအပ်သော စာကြည့်တိုက်များကို ထည့်သွင်းပါ-  [^2]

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

2. ဒေတာကို `/data/energy.csv` ဖိုင်မှ တင်ပြီး Pandas dataframe ထဲသို့ ထည့်ကာ ကြည့်ရှုပါ-  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. ရရှိနိုင်သော စွမ်းအင်ဒေတာအားလုံးကို ၂၀၁၂ ဇန်နဝါရီမှ ၂၀၁၄ ဒီဇင်ဘာအထိ ပုံဖော်ပါ- [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![ဒေတာအပြည့်အစုံ](../../../../translated_images/my/full-data.a82ec9957e580e97.webp)

   ယခု SVR မော်ဒယ်ကို တည်ဆောက်ကြပါစို့။

### လေ့ကျင့်ရေးနှင့် စမ်းသပ်ရေး ဒေတာအစုများ ဖန်တီးခြင်း

အဝင်ဝင်းဒိုးများ မဖန်တီးမီ နာရီအလိုက်ဖတ်ရှုချက်များကို အချိန်အစဉ်အလိုက် ခွဲပါ။ အစောပိုင်းဖတ်ရှုချက်များဖြင့် လေ့ကျင့်ပြီး နောက်ပိုင်းဖတ်ရှုချက်များဖြင့် စမ်းသပ်ပါ။ ခွဲမချမီ ဖတ်ရှုချက်များကို ကျပန်းစီပါက ခန့်မှန်းမှုပြုလုပ်မည့်အချိန်တွင် အနာဂတ်၌ ရှိနေသေးသော ရက်စွဲများမှ မော်ဒယ်က သင်ယူသွားနိုင်သည်။ [^2]

1. ၂၀၁၄ နိုဝင်ဘာ ၁ ရက်မှ ဒီဇင်ဘာ ၂၉ ရက်အထိကို လေ့ကျင့်ရေးအတွက် အသုံးပြုပါ။ နောက်ဆုံး ၄၈ နာရီဖြစ်သော ဒီဇင်ဘာ ၃၀ နှင့် ၃၁ ရက်များကို စမ်းသပ်ရေးအတွက် ချန်ထားပါ- [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. ကွဲပြားမှုများကို ပုံဖော်ကြည့်ပါ- [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![လေ့ကျင့်ရေးနှင့် စမ်းသပ်ရေး ဒေတာ](../../../../translated_images/my/train-test.ead0cecbfc341921.webp)



### လေ့ကျင့်ရန် ဒေတာပြင်ဆင်ခြင်း

ယခု ဒေတာများကို စစ်ထုတ်ခြင်းနှင့် စကေးချိန်ညှိခြင်းဖြင့် လေ့ကျင့်ရန် ပြင်ဆင်ရမည်။ လိုအပ်သည့် အချိန်ကာလများနှင့် ကော်လံများသာ ပါဝင်စေရန် ဒေတာအစုကို စစ်ထုတ်ပြီး၊ ဒေတာများကို 0 နှင့် 1 ကြားအပိုင်းအခြားသို့ ရောက်စေရန် စကေးချိန်ညှိပါ။

1. မူရင်းဒေတာအစုမှ အထက်တွင်ဖော်ပြခဲ့သော အချိန်ကာလများနှင့် လိုအပ်သော 'load' ကော်လံအပြင် ရက်စွဲကိုသာ ပါဝင်စေရန် စစ်ထုတ်ပါ- [^2]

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
   
2. လေ့ကျင့်ရေးဒေတာကို 0 မှ 1 အတွင်းရှိစေရန် စကေးချိန်ညှိပါ (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. ယခု စမ်းသပ်ရေးဒေတာကို စကေးချိန်ညှိပါ- [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### အချိန်အဆင့်များပါသော ဒေတာဖန်တီးခြင်း [^1]

SVR အတွက် အဝင်ဒေတာကို အောက်ပါပုံစံဖြစ်အောင် ပြောင်းလဲရမည် `[batch, timesteps]`။ ထို့ကြောင့် ရှိပြီးသား `train_data` နှင့် `test_data` တို့ကို ပြန်လည်ပုံဖော်ပြီး အချိန်အဆင့်များကို ရည်ညွှန်းသည့် အတိုင်းအတာအသစ်တစ်ခု ထည့်ပါ။ 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

ဤဥပမာတွင် ကျွန်ုပ်တို့ယူမည့်တန်ဖိုးမှာ `timesteps = 5`ဖြစ်သည်။ ထို့ကြောင့် မော်ဒယ်၏အဝင်များမှာ ပထမအချိန်အဆင့် ၄ ခုအတွက် ဒေတာဖြစ်ပြီး၊ အထွက်မှာ ၅ ခုမြောက်အချိန်အဆင့်အတွက် ဒေတာဖြစ်မည်။

```python
timesteps=5
```

Nested list comprehension ကို အသုံးပြုပြီး လေ့ကျင့်ရေးဒေတာကို 2D tensor အဖြစ် ပြောင်းလဲခြင်း-

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

စမ်းသပ်ရေးဒေတာကို 2D tensor အဖြစ် ပြောင်းလဲခြင်း-

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 လေ့ကျင့်ရေးနှင့် စမ်းသပ်ရေးဒေတာများမှ အဝင်နှင့် အထွက်များကို ရွေးချယ်ခြင်း-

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

### SVR ကို အကောင်အထည်ဖော်ခြင်း [^1]

ယခု SVR ကို အကောင်အထည်ဖော်ရန် အချိန်ရောက်ပါပြီ။ ဤအကောင်အထည်ဖော်မှုအကြောင်း ပိုမိုဖတ်ရှုရန် [ဤစာရွက်စာတမ်း](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)ကို ကိုးကားနိုင်သည်။ ကျွန်ုပ်တို့၏ အကောင်အထည်ဖော်မှုအတွက် အောက်ပါအဆင့်များကို လိုက်နာပါ-

  1. ခေါ်ယူခြင်းဖြင့် မော်ဒယ်ကို သတ်မှတ်ပါ `SVR()` ပြီးလျှင် မော်ဒယ်၏ hyperparameter များဖြစ်သော kernel၊ gamma၊ c နှင့် epsilon တို့ကို ထည့်ပေးပါ
  2. ကို ခေါ်ယူခြင်းဖြင့် လေ့ကျင့်ရေးဒေတာအတွက် မော်ဒယ်ကို ပြင်ဆင်ပါ `fit()` လုပ်ဆောင်ချက်
  3. လုပ်ဆောင်ချက်ကို ခေါ်ယူပြီး ခန့်မှန်းပါ `predict()` လုပ်ဆောင်ချက်

ယခု SVR မော်ဒယ်တစ်ခု ဖန်တီးပါမည်။ ဤနေရာတွင် ကျွန်ုပ်တို့သည် [RBF kernel](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)ကို အသုံးပြုပြီး hyperparameter များဖြစ်သော gamma၊ C နှင့် epsilon တို့ကို အစဉ်လိုက် 0.5၊ 10 နှင့် 0.05 ဟု သတ်မှတ်ထားသည်။

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### လေ့ကျင့်ရေးဒေတာဖြင့် မော်ဒယ်ကို အံကိုက်လေ့ကျင့်ခြင်း [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### မော်ဒယ်ဖြင့် ခန့်မှန်းချက်များပြုလုပ်ခြင်း [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` တွင် အံကိုက်သင်ယူထားသော တန်ဖိုးများ ပါဝင်သည်- မော်ဒယ်သင်ယူခဲ့သည့် ဝင်းဒိုးများအတွက် ခန့်မှန်းချက်များဖြစ်သည်။ `y_test_pred` တွင် တစ်နာရီကြိုတင် ခန့်မှန်းချက် သီးခြား ၄၄ ခု ပါဝင်သည်။ တစ်ခုစီသည် ၎င်း၏ ရှေ့တွင်ရှိသော **လေ့လာတွေ့ရှိထားသည့်** load တန်ဖိုး ၄ ခုကို အသုံးပြုသောကြောင့် ၄၄ နာရီစာ ခန့်မှန်းချက်တစ်ခုတည်း မဟုတ်ပါ။

### မော်ဒယ်ကို အကဲဖြတ်ပါ [^1]

အကဲဖြတ်ရန် ဦးစွာဒေတာကို မူလစကေးသို့ ပြန်ပြောင်းပါမည်။ ထို့နောက် စွမ်းဆောင်ရည်ကို စစ်ဆေးရန် မူရင်းနှင့် ခန့်မှန်းထားသော အချိန်စီးရီးများကို ပုံဖော်ပြီး MAPE ရလဒ်ကိုလည်း ထုတ်ပြပါမည်။

ခန့်မှန်းထားသောနှင့် မူရင်းအထွက်ဒေတာများကို စကေးပြန်ချိန်ညှိပါ-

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

#### လေ့ကျင့်ရေးနှင့် စမ်းသပ်ရေးဒေတာများပေါ်ရှိ မော်ဒယ်စွမ်းဆောင်ရည်ကို စစ်ဆေးခြင်း [^1]

ဂရပ်၏ x ဝင်ရိုးတွင် ပြသရန် ဒေတာအစုမှ အချိန်မှတ်တမ်းများကို ထုတ်ယူပါမည်။ ပထမအထွက်ကို ခန့်မှန်းရန် ပထမ ```timesteps-1``` တန်ဖိုးများကို အဝင်အဖြစ် အသုံးပြုနေသောကြောင့် အထွက်အတွက် အချိန်မှတ်တမ်းများသည် ထိုနောက်မှ စတင်မည်ဖြစ်ကြောင်း သတိပြုပါ။

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

လေ့ကျင့်ရေးဒေတာအတွက် ခန့်မှန်းချက်များကို ပုံဖော်ပါ-

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![လေ့ကျင့်ရေးဒေတာ ခန့်မှန်းချက်](../../../../translated_images/my/train-data-predict.3c4ef4e78553104f.webp)

လေ့ကျင့်ရေးဒေတာအတွက် MAPE ကို ထုတ်ပြပါ

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

စမ်းသပ်ရေးဒေတာအတွက် ခန့်မှန်းချက်များကို ပုံဖော်ပါ

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![စမ်းသပ်ရေးဒေတာ ခန့်မှန်းချက်](../../../../translated_images/my/test-data-predict.8afc47ee7e52874f.webp)

စမ်းသပ်ရေးဒေတာအတွက် MAPE ကို ထုတ်ပြပါ

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

နောက်ဆုံး load တန်ဖိုးကို ရိုးရိုးခန့်မှန်းခြင်းကလည်း အလားတူရလဒ် ရနိုင်မလား။ စမ်းသပ်ဝင်းဒိုးတစ်ခုစီအတွက် ၎င်း၏ စတုတ္ထ load တန်ဖိုးကို အသုံးပြုပြီး ပဉ္စမတန်ဖိုးကို ခန့်မှန်းပါ။ မူရင်း load ယူနစ်များဖြင့် တူညီသော စမ်းသပ်နာရီ ၄၄ နာရီအပေါ် ဤအခြေခံခန့်မှန်းနည်း၏ MAPE ကို SVR ၏ MAPE နှင့် နှိုင်းယှဉ်ပါ။

### ဒေတာအပြည့်အစုံအပေါ် မော်ဒယ်စွမ်းဆောင်ရည်ကို စစ်ဆေးခြင်း [^1]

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

![ဒေတာအပြည့်အစုံ ခန့်မှန်းချက်](../../../../translated_images/my/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



စီးရီးတစ်ခုလုံး၏ ဂရပ်ကိုကြည့်ခြင်းဖြင့် load ပြောင်းလဲမှုများကို မော်ဒယ်က လွတ်သွားသည့်ကာလများကို ရှာဖွေနိုင်သည်။ ၎င်း၏ MAPE တွင် လေ့ကျင့်ရေးဒေတာများပါဝင်သောကြောင့် နောက်ပိုင်းနာရီများကို မော်ဒယ်က မည်မျှကောင်းစွာ ခန့်မှန်းနိုင်သည်ကို ဆုံးဖြတ်ရာတွင် သီးခြားစမ်းသပ်ရမှတ်ကို အသုံးပြုပါ။

---

## 🚀 စိန်ခေါ်မှု

- မတူညီသော ဆက်တင်များကို စမ်းသပ်ရန် လေ့ကျင့်ရေးကာလ၏ နောက်ဆုံးအပိုင်းကို validation အတွက် ချန်ထားပါ။ အစောပိုင်းအပိုင်းဖြင့် လေ့ကျင့်ပြီး gamma၊ C နှင့် epsilon ကို ရွေးချယ်ရန် validation နာရီများကို အသုံးပြုပါ။ ဆက်တင်များကို ရွေးပြီးမှ နောက်ဆုံးစစ်ဆေးမှုအတွက် စမ်းသပ်ကာလကို အသုံးပြုပါ။ [ဤ hyperparameter များအကြောင်း ပိုမိုလေ့လာပါ](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- မော်ဒယ်အတွက် မတူညီသော kernel function များကို စမ်းသုံးပြီး ဒေတာအစုအပေါ် ၎င်းတို့၏စွမ်းဆောင်ရည်ကို ဆန်းစစ်ပါ။ အထောက်အကူဖြစ်စေမည့် စာရွက်စာတမ်းကို [ဤနေရာတွင်](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- မော်ဒယ်သည် ခန့်မှန်းရန် နောက်ပြန်ကြည့်မည့် အချိန်အဆင့်အရေအတွက်အတွက် `timesteps` မတူညီသောတန်ဖိုးများကို စမ်းသုံးပါ။

## [သင်ခန်းစာပြီးနောက် စာမေးပွဲ](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## ပြန်လည်သုံးသပ်ခြင်းနှင့် ကိုယ်တိုင်လေ့လာခြင်း

ဤသင်ခန်းစာတွင် အချိန်စီးရီး ခန့်မှန်းမှုအတွက် SVR ကို အသုံးချပုံကို မိတ်ဆက်ပေးခဲ့သည်။ SVR အကြောင်း ပိုမိုဖတ်ရှုရန် [ဤဘလော့ဂ်](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)ကို ကိုးကားနိုင်သည်။ ဤ [scikit-learn ဆိုင်ရာ စာရွက်စာတမ်း](https://scikit-learn.org/stable/modules/svm.html) တွင် SVM များအကြောင်း ယေဘုယျအားဖြင့် ပိုမိုပြည့်စုံသော ရှင်းလင်းချက်၊ [SVR များ](https://scikit-learn.org/stable/modules/svm.html#regression) နှင့် အခြားအကောင်အထည်ဖော်မှုအသေးစိတ်များဖြစ်သည့် အသုံးပြုနိုင်သော မတူညီသည့် [kernel function များ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) နှင့် ၎င်းတို့၏ parameter များအကြောင်း ဖော်ပြထားသည်။

## တာဝန်

[SVR မော်ဒယ်အသစ်](assignment.md)



## ကျေးဇူးတင်လွှာ


[^1]: ဤအပိုင်းရှိ စာသား၊ ကုဒ်နှင့် ထွက်လာသောရလဒ်များကို ပံ့ပိုးပေးခဲ့သူမှာ [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: ဤအပိုင်းရှိ စာသား၊ ကုဒ်နှင့် ထွက်လာသောရလဒ်များကို ရယူထားသည့်နေရာမှာ [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ပြောကြားချက်**
ဤစာတမ်းကို AI ဘာသာပြန်ဝန်ဆောင်မှု [Co-op Translator](https://github.com/Azure/co-op-translator) အသုံးပြု၍ ဘာသာပြန်ထားပါသည်။ ကျွန်ုပ်တို့သည် တိကျမှန်ကန်မှုအတွက် ကြိုးပမ်းနေသော်လည်း၊ စက်ကိရိယာဘာသာပြန်ခြင်းများတွင် အမှားများ သို့မဟုတ် မှားယွင်းချက်များ ပါဝင်နိုင်ကြောင်း သတိပြုပါရန် လိုအပ်ပါသည်။ မူလစာတမ်းကို မူရင်းဘာသာဖြင့်သာ ယုံကြည်စိတ်ချရသော အချက်အလက်အဖြစ် သတ်မှတ်သင့်သည်။ အရေးကြီးသည့် သတင်းအချက်အလက်များအတွက် ပရော်ဖက်ရှင်နယ် လူသားဘာသာပြန်သူဝန်ဆောင်မှုကို အကြံပြုပါသည်။ ဤဘာသာပြန်ချက်ကို အသုံးပြုခြင်းမှ ဖြစ်ပေါ်လာသော နားလည်မှုကွာခြားမှုများ သို့မဟုတ် မမှန်ကန်သော အသုံးပြုမှုများအတွက် ကျွန်ုပ်တို့ တာဝန်မခံပါ။
<!-- CO-OP TRANSLATOR DISCLAIMER END -->