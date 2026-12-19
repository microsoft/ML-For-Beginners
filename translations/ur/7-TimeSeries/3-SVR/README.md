# سپورٹ ویکٹر ریگریسر کے ساتھ ٹائم سیریز کی پیش گوئی

پچھلے سبق میں آپ نے سیکھا کہ ٹائم سیریز کی پیش گوئیاں کرنے کے لیے ARIMA ماڈل کیسے استعمال کیا جاتا ہے۔ اب آپ سپورٹ ویکٹر ریگریسر ماڈل دیکھیں گے، جو مسلسل ڈیٹا کی پیش گوئی کے لیے استعمال ہونے والا ریگریسر ماڈل ہے۔

## [لیکچر سے پہلے کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## تعارف

اس سبق میں آپ ماڈل بنانے کا ایک مخصوص طریقہ سیکھیں گے، جس میں [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) کو ریگریشن کے لیے استعمال کیا جاتا ہے، یا **SVR: سپورٹ ویکٹر ریگریسر**. 

### ٹائم سیریز کے تناظر میں SVR [^1]

ٹائم سیریز کی پیش گوئی میں SVR کی اہمیت سمجھنے سے پہلے، یہاں چند اہم تصورات دیے گئے ہیں جن سے آپ کو واقف ہونا چاہیے:

- **ریگریشن:** نگرانی پر مبنی سیکھنے کی ایسی تکنیک جس میں دیے گئے ان پٹس کے مجموعے سے مسلسل قدروں کی پیش گوئی کی جاتی ہے۔ اس کا مقصد ایک منحنی لکیر کو فِٹ کرنا (یا سیدھی لکیر) ہے جو فیچر اسپیس میں زیادہ سے زیادہ ڈیٹا پوائنٹس سے گزرتی ہو۔ [مزید معلومات کے لیے یہاں کلک کریں](https://en.wikipedia.org/wiki/Regression_analysis) .
- **سپورٹ ویکٹر مشین (SVM):** مشین لرننگ کا ایک ایسا ماڈل جو درجہ بندی، ریگریشن اور آؤٹ لائرز کی شناخت کے لیے استعمال ہوتا ہے۔ یہ ماڈل فیچر اسپیس میں ایک ہائپرپلین ہوتا ہے، جو درجہ بندی کی صورت میں حد اور ریگریشن کی صورت میں بہترین فِٹ لائن کا کام کرتا ہے۔ SVM میں عموماً کرنل فنکشن کے ذریعے ڈیٹاسیٹ کو زیادہ ابعاد والی اسپیس میں تبدیل کیا جاتا ہے تاکہ اسے آسانی سے الگ کیا جا سکے۔ [SVMs کے بارے میں مزید معلومات کے لیے یہاں کلک کریں](https://en.wikipedia.org/wiki/Support-vector_machine) .
- **سپورٹ ویکٹر ریگریسر (SVR):** SVM کی ایک قسم، جو بہترین فِٹ لائن تلاش کرتی ہے (جو SVM کی صورت میں ایک ہائپرپلین ہوتی ہے) اور زیادہ سے زیادہ ڈیٹا پوائنٹس سے گزرتی ہے۔

### SVR کیوں؟ [^1]

پچھلے سبق میں آپ نے ARIMA کے بارے میں سیکھا، جو ٹائم سیریز ڈیٹا کی پیش گوئی کے لیے ایک نہایت کامیاب خطی شماریاتی طریقہ ہے۔ تاہم، بہت سے معاملات میں ٹائم سیریز ڈیٹا میں *غیر خطیت*, موجود ہوتی ہے جسے خطی ماڈلز کے ذریعے ظاہر نہیں کیا جا سکتا۔ ایسے حالات میں، ریگریشن کے کاموں کے لیے ڈیٹا کی غیر خطیت کو مدنظر رکھنے کی SVM کی صلاحیت SVR کو ٹائم سیریز کی پیش گوئی میں مؤثر بناتی ہے۔

## مشق - SVR ماڈل بنائیں

ڈیٹا کی تیاری کے ابتدائی چند مراحل پچھلے سبق کے ان مراحل جیسے ہی ہیں جو [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

اس سبق کے [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) فولڈر کو کھولیں اور [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) فائل تلاش کریں۔[^2]

1. نوٹ بک چلائیں اور ضروری لائبریریاں درآمد کریں:  [^2]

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

2. اس `/data/energy.csv` فائل سے ڈیٹا لوڈ کرکے اسے Pandas ڈیٹا فریم میں رکھیں اور اس کا جائزہ لیں:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. جنوری 2012 سے دسمبر 2014 تک توانائی کے دستیاب تمام ڈیٹا کا پلاٹ بنائیں: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![مکمل ڈیٹا](../../../../translated_images/ur/full-data.a82ec9957e580e97.webp)

   اب، اپنا SVR ماڈل بناتے ہیں۔

### تربیت اور جانچ کے ڈیٹاسیٹس بنائیں

ان پٹ ونڈوز بنانے سے پہلے، گھنٹہ وار ریڈنگز کو وقت کی ترتیب کے مطابق تقسیم کریں۔ پہلے والی ریڈنگز پر تربیت دیں اور بعد کی ریڈنگز پر جانچ کریں۔ تقسیم سے پہلے ریڈنگز کو شفل کرنے سے ماڈل ان تاریخوں سے سیکھ سکتا ہے جو پیش گوئی کیے جانے والے وقت پر ابھی مستقبل میں تھیں۔ [^2]

1. تربیت کے لیے 1 نومبر سے 29 دسمبر 2014 تک کا ڈیٹا استعمال کریں۔ آخری 48 گھنٹے، یعنی 30 اور 31 دسمبر، جانچ کے لیے رکھیں: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. فرق کو بصری طور پر دیکھیں: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![تربیت اور جانچ کا ڈیٹا](../../../../translated_images/ur/train-test.ead0cecbfc341921.webp)



### تربیت کے لیے ڈیٹا تیار کریں

اب، فلٹرنگ اور اسکیلنگ کے ذریعے ڈیٹا کو تربیت کے لیے تیار کریں۔ ڈیٹاسیٹ کو فلٹر کرکے صرف مطلوبہ اوقات اور کالم شامل کریں، اور اسکیلنگ کریں تاکہ ڈیٹا کی قدریں 0 سے 1 کے وقفے میں آ جائیں۔

1. اصل ڈیٹاسیٹ کو فلٹر کریں تاکہ ہر سیٹ کے لیے صرف مذکورہ اوقات اور مطلوبہ 'load' کالم کے ساتھ تاریخ شامل ہو: [^2]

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
   
2. تربیتی ڈیٹا کو اسکیل کریں تاکہ اس کی قدریں اس حد میں ہوں (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. اب، جانچ کے ڈیٹا کو اسکیل کریں: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### ٹائم اسٹیپس کے ساتھ ڈیٹا بنائیں [^1]

SVR کے لیے، آپ ان پٹ ڈیٹا کو اس شکل میں تبدیل کرتے ہیں `[batch, timesteps]`۔ اس لیے، موجودہ `train_data` اور `test_data` کو اس طرح نئی شکل دیں کہ ٹائم اسٹیپس کے لیے ایک نیا بُعد شامل ہو جائے۔ 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

اس مثال کے لیے، ہم `timesteps = 5`لیتے ہیں۔ اس طرح، ماڈل کے ان پٹس پہلے 4 ٹائم اسٹیپس کا ڈیٹا ہوں گے، اور آؤٹ پٹ 5ویں ٹائم اسٹیپ کا ڈیٹا ہوگا۔

```python
timesteps=5
```

نیسٹڈ لسٹ کمپریہینشن استعمال کرکے تربیتی ڈیٹا کو 2D ٹینسر میں تبدیل کرنا:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

جانچ کے ڈیٹا کو 2D ٹینسر میں تبدیل کرنا:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 تربیت اور جانچ کے ڈیٹا سے ان پٹس اور آؤٹ پٹس منتخب کرنا:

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

### SVR نافذ کریں [^1]

اب، SVR نافذ کرنے کا وقت ہے۔ اس نفاذ کے بارے میں مزید پڑھنے کے لیے، آپ [اس دستاویزات](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)سے رجوع کر سکتے ہیں۔ اپنے نفاذ کے لیے ہم ان مراحل پر عمل کرتے ہیں:

  1. کال کرکے ماڈل متعین کریں `SVR()` اور ماڈل کے ہائپرپیرامیٹرز: kernel، gamma، c اور epsilon فراہم کریں
  2. کال کرکے ماڈل کو تربیتی ڈیٹا کے لیے تیار کریں `fit()` فنکشن
  3. کال کرکے پیش گوئیاں کریں `predict()` فنکشن

اب ہم ایک SVR ماڈل بناتے ہیں۔ یہاں ہم [RBF کرنل](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)استعمال کرتے ہیں اور ہائپرپیرامیٹرز gamma، C اور epsilon بالترتیب 0.5، 10 اور 0.05 مقرر کرتے ہیں۔

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### ماڈل کو تربیتی ڈیٹا پر فِٹ کریں [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### ماڈل سے پیش گوئیاں کریں [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` میں فِٹ شدہ قدریں شامل ہیں: انہی ونڈوز کی پیش گوئیاں جن سے ماڈل نے سیکھا تھا۔ `y_test_pred` میں ایک گھنٹہ آگے کی 44 الگ الگ پیش گوئیاں شامل ہیں۔ ہر پیش گوئی میں اس سے پہلے کے چار **مشاہدہ شدہ** لوڈ استعمال ہوتے ہیں، اس لیے یہ مسلسل 44 گھنٹوں کی ایک پیش گوئی نہیں ہے۔

### اپنے ماڈل کا جائزہ لیں [^1]

جائزے کے لیے، پہلے ہم ڈیٹا کو اس کی اصل اسکیل پر واپس لائیں گے۔ پھر کارکردگی جانچنے کے لیے اصل اور پیش گوئی کردہ ٹائم سیریز کا پلاٹ بنائیں گے اور MAPE کا نتیجہ بھی پرنٹ کریں گے۔

پیش گوئی شدہ اور اصل آؤٹ پٹ کو اسکیل کریں:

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

#### تربیت اور جانچ کے ڈیٹا پر ماڈل کی کارکردگی جانچیں [^1]

اپنے پلاٹ کے x-axis پر دکھانے کے لیے ہم ڈیٹاسیٹ سے ٹائم اسٹیمپس نکالتے ہیں۔ نوٹ کریں کہ ہم پہلے آؤٹ پٹ کے لیے پہلے ```timesteps-1``` قدروں کو بطور ان پٹ استعمال کرتے ہیں، اس لیے آؤٹ پٹ کے ٹائم اسٹیمپس ان کے بعد شروع ہوں گے۔

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

تربیتی ڈیٹا کے لیے پیش گوئیوں کا پلاٹ بنائیں:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![تربیتی ڈیٹا کی پیش گوئی](../../../../translated_images/ur/train-data-predict.3c4ef4e78553104f.webp)

تربیتی ڈیٹا کے لیے MAPE پرنٹ کریں

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

جانچ کے ڈیٹا کے لیے پیش گوئیوں کا پلاٹ بنائیں

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![جانچ کے ڈیٹا کی پیش گوئی](../../../../translated_images/ur/test-data-predict.8afc47ee7e52874f.webp)

جانچ کے ڈیٹا کے لیے MAPE پرنٹ کریں

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

کیا صرف حالیہ ترین لوڈ کی پیش گوئی کرنا بھی اتنا ہی اچھا نتیجہ دے گا؟ ہر جانچ ونڈو کے لیے، پانچویں لوڈ کی پیش گوئی کے لیے اس کا چوتھا لوڈ استعمال کریں۔ اسی 44 جانچ کے گھنٹوں کے لیے اس بنیادی طریقے کے MAPE کا SVR کے MAPE سے موازنہ کریں، اور لوڈ کی اصل اکائیاں استعمال کریں۔

### مکمل ڈیٹاسیٹ پر ماڈل کی کارکردگی جانچیں [^1]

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

![مکمل ڈیٹا کی پیش گوئی](../../../../translated_images/ur/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



مکمل سیریز کا پلاٹ آپ کو ایسے اوقات کی نشاندہی کرنے میں مدد دیتا ہے جب ماڈل لوڈ میں ہونے والی تبدیلیاں نہیں پکڑ پاتا۔ اس کے MAPE میں تربیتی ڈیٹا بھی شامل ہے، اس لیے یہ جانچنے کے لیے کہ ماڈل نے بعد کے گھنٹوں کی کتنی اچھی پیش گوئی کی، جانچ کا الگ اسکور استعمال کریں۔

---

## 🚀چیلنج

- مختلف سیٹنگز آزمانے کے لیے، تربیتی مدت کے آخری حصے کو توثیق کے لیے الگ رکھیں۔ پہلے حصے پر ماڈل فِٹ کریں اور gamma، C اور epsilon منتخب کرنے کے لیے توثیق کے گھنٹے استعمال کریں۔ سیٹنگز منتخب کرنے کے بعد آخری جانچ کے لیے ٹیسٹ کی مدت محفوظ رکھیں۔ [ان ہائپرپیرامیٹرز کے بارے میں مزید جانیں](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- ماڈل کے لیے مختلف کرنل فنکشنز آزما کر ڈیٹاسیٹ پر ان کی کارکردگی کا تجزیہ کریں۔ ایک مفید دستاویز [یہاں](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- ماڈل کے لیے `timesteps` کی مختلف قدریں استعمال کرکے دیکھیں کہ پیش گوئی کرتے وقت ماڈل کتنے پچھلے ٹائم اسٹیپس کو دیکھے۔

## [لیکچر کے بعد کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## جائزہ اور خود مطالعہ

اس سبق میں ٹائم سیریز کی پیش گوئی کے لیے SVR کے استعمال کا تعارف پیش کیا گیا۔ SVR کے بارے میں مزید پڑھنے کے لیے، آپ [اس بلاگ](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)سے رجوع کر سکتے ہیں۔ یہ [scikit-learn کی دستاویزات](https://scikit-learn.org/stable/modules/svm.html) عمومی طور پر SVMs کی زیادہ جامع وضاحت فراہم کرتی ہیں، [SVRs](https://scikit-learn.org/stable/modules/svm.html#regression) اور نفاذ کی دیگر تفصیلات بھی، مثلاً مختلف [کرنل فنکشنز](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) جو استعمال کیے جا سکتے ہیں، اور ان کے پیرامیٹرز۔

## اسائنمنٹ

[ایک نیا SVR ماڈل](assignment.md)



## اعتراف


[^1]: اس حصے کا متن، کوڈ اور آؤٹ پٹ فراہم کیے [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: اس حصے کا متن، کوڈ اور آؤٹ پٹ ماخوذ ہیں [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->