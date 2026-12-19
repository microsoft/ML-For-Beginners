# پیش‌بینی سری‌های زمانی با رگرسور بردار پشتیبان

در درس قبلی یاد گرفتید چگونه از مدل ARIMA برای پیش‌بینی سری‌های زمانی استفاده کنید. اکنون با مدل رگرسور بردار پشتیبان آشنا می‌شوید؛ مدلی که برای پیش‌بینی داده‌های پیوسته به کار می‌رود.

## [آزمون پیش از درس](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## مقدمه

در این درس، روش مشخصی برای ساخت مدل با [**SVM**: **پ**شتیبان **ب**ردار **م**اشین](https://en.wikipedia.org/wiki/Support-vector_machine) برای رگرسیون، یا **SVR: رگرسور بردار پشتیبان**. 

### SVR در زمینهٔ سری‌های زمانی [^1]

پیش از درک اهمیت SVR در پیش‌بینی سری‌های زمانی، در ادامه چند مفهوم مهم را که باید بدانید آورده‌ایم:

- **رگرسیون:** روش یادگیری نظارت‌شده برای پیش‌بینی مقادیر پیوسته از مجموعه‌ای از ورودی‌ها. ایده این است که منحنی‌ای را برازش کنیم (یا خطی) در فضای ویژگی که بیشترین تعداد نقاط داده را دربرگیرد. [اینجا کلیک کنید](https://en.wikipedia.org/wiki/Regression_analysis) برای اطلاعات بیشتر.
- **ماشین بردار پشتیبان (SVM):** نوعی مدل یادگیری ماشین نظارت‌شده که برای دسته‌بندی، رگرسیون و شناسایی داده‌های پرت استفاده می‌شود. این مدل در فضای ویژگی یک ابرصفحه است که در دسته‌بندی نقش مرز را دارد و در رگرسیون به‌صورت خط برازش بهینه عمل می‌کند. در SVM معمولاً از تابع کرنل برای تبدیل مجموعه‌داده به فضایی با ابعاد بیشتر استفاده می‌شود تا جداسازی داده‌ها آسان‌تر باشد. [اینجا کلیک کنید](https://en.wikipedia.org/wiki/Support-vector_machine) برای اطلاعات بیشتر دربارهٔ SVMها.
- **رگرسور بردار پشتیبان (SVR):** نوعی SVM برای یافتن خط برازش بهینه (که در SVM یک ابرصفحه است) و بیشترین تعداد نقاط داده را دربرمی‌گیرد.

### چرا SVR؟ [^1]

در درس قبل دربارهٔ ARIMA یاد گرفتید؛ روشی آماری و خطی که برای پیش‌بینی داده‌های سری زمانی بسیار موفق است. بااین‌حال، در بسیاری از موارد، داده‌های سری زمانی دارای *غیرخطی‌بودن*, هستند و مدل‌های خطی نمی‌توانند آن را مدل کنند. در چنین مواردی، توانایی SVM در درنظرگرفتن غیرخطی‌بودن داده‌ها برای وظایف رگرسیون باعث می‌شود SVR در پیش‌بینی سری‌های زمانی موفق باشد.

## تمرین - ساخت مدل SVR

چند گام نخست آماده‌سازی داده همان گام‌های درس قبلی دربارهٔ [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

پوشهٔ [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) را در این درس باز کنید و فایل [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) را پیدا کنید.[^2]

1. دفترچه را اجرا و کتابخانه‌های لازم را وارد کنید:  [^2]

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

2. داده‌ها را از فایل `/data/energy.csv` بارگیری کنید، آن‌ها را در یک دیتافریم Pandas قرار دهید و نگاهی به آن بیندازید:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. همهٔ داده‌های انرژی موجود از ژانویهٔ ۲۰۱۲ تا دسامبر ۲۰۱۴ را رسم کنید: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![داده‌های کامل](../../../../translated_images/fa/full-data.a82ec9957e580e97.webp)

   حالا بیایید مدل SVR خود را بسازیم.

### ایجاد مجموعه‌داده‌های آموزش و آزمون

پیش از ایجاد پنجره‌های ورودی، قرائت‌های ساعتی را بر اساس زمان تقسیم کنید. مدل را با قرائت‌های قدیمی‌تر آموزش دهید و با قرائت‌های جدیدتر بیازمایید. درهم‌ریختن قرائت‌ها پیش از تقسیم ممکن است باعث شود مدل از تاریخ‌هایی یاد بگیرد که هنگام پیش‌بینی هنوز در آینده بوده‌اند. [^2]

1. از ۱ نوامبر تا ۲۹ دسامبر ۲۰۱۴ را برای آموزش در نظر بگیرید. ۴۸ ساعت پایانی، یعنی ۳۰ و ۳۱ دسامبر، را برای آزمون نگه دارید: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. تفاوت‌ها را به‌صورت بصری بررسی کنید: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![داده‌های آموزش و آزمون](../../../../translated_images/fa/train-test.ead0cecbfc341921.webp)



### آماده‌سازی داده‌ها برای آموزش

اکنون باید داده‌ها را با فیلترکردن و مقیاس‌بندی برای آموزش آماده کنید. مجموعه‌داده را طوری فیلتر کنید که فقط بازه‌های زمانی و ستون‌های موردنیاز را شامل شود، و داده‌ها را مقیاس‌بندی کنید تا در بازهٔ ۰ تا ۱ قرار گیرند.

1. مجموعه‌دادهٔ اصلی را فیلتر کنید تا برای هر بخش فقط بازه‌های زمانی یادشده و ستون موردنیاز 'load' به‌همراه تاریخ باقی بماند: [^2]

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
   
2. داده‌های آموزش را به بازهٔ (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. مقیاس‌بندی کنید. حالا داده‌های آزمون را مقیاس‌بندی کنید: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### ایجاد داده‌ها با گام‌های زمانی [^1]

برای SVR، داده‌های ورودی را به شکلی تبدیل می‌کنید که `[batch, timesteps]`باشد. بنابراین، داده‌های موجود را تغییر شکل می‌دهید `train_data` و `test_data` تا بُعد جدیدی برای گام‌های زمانی ایجاد شود. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

در این مثال، `timesteps = 5`را در نظر می‌گیریم. بنابراین، ورودی‌های مدل داده‌های چهار گام زمانی نخست هستند و خروجی، داده‌های گام زمانی پنجم خواهد بود.

```python
timesteps=5
```

تبدیل داده‌های آموزش به تانسور دوبعدی با استفاده از درک فهرست تودرتو:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

تبدیل داده‌های آزمون به تانسور دوبعدی:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 انتخاب ورودی‌ها و خروجی‌ها از داده‌های آموزش و آزمون:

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

### پیاده‌سازی SVR [^1]

اکنون زمان پیاده‌سازی SVR است. برای مطالعهٔ بیشتر دربارهٔ این پیاده‌سازی، می‌توانید به [این مستندات](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)مراجعه کنید. در پیاده‌سازی خود این گام‌ها را دنبال می‌کنیم:

  1. مدل را با فراخوانی `SVR()` تعریف کنید و ابرپارامترهای مدل را به آن بدهید: kernel، gamma، c و epsilon
  2. مدل را برای داده‌های آموزش با فراخوانی `fit()` آماده کنید
  3. با فراخوانی `predict()` پیش‌بینی انجام دهید

اکنون یک مدل SVR می‌سازیم. در اینجا از [کرنل RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)استفاده می‌کنیم و ابرپارامترهای gamma، C و epsilon را به‌ترتیب روی 0.5، 10 و 0.05 تنظیم می‌کنیم.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### برازش مدل روی داده‌های آموزش [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### پیش‌بینی با مدل [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` شامل مقادیر برازش‌شده است: پیش‌بینی‌هایی برای همان پنجره‌هایی که مدل از آن‌ها یاد گرفته است. `y_test_pred` شامل ۴۴ پیش‌بینی مجزای یک‌ساعت‌پیش است. هر پیش‌بینی از چهار **بار مشاهده‌شدهٔ** پیشین استفاده می‌کند؛ بنابراین این یک پیش‌بینی واحد برای ۴۴ ساعت نیست.

### ارزیابی مدل [^1]

برای ارزیابی، ابتدا داده‌ها را به مقیاس اصلی برمی‌گردانیم. سپس برای بررسی عملکرد، نمودار سری زمانی اصلی و پیش‌بینی‌شده را رسم می‌کنیم و مقدار MAPE را نیز چاپ می‌کنیم.

مقادیر خروجی پیش‌بینی‌شده و اصلی را به مقیاس اولیه برگردانید:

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

#### بررسی عملکرد مدل روی داده‌های آموزش و آزمون [^1]

مهرهای زمانی را از مجموعه‌داده استخراج می‌کنیم تا روی محور x نمودار نمایش دهیم. توجه کنید که از مقادیر نخستین ```timesteps-1``` به‌عنوان ورودی برای نخستین خروجی استفاده می‌کنیم؛ بنابراین مهرهای زمانی خروجی پس از آن‌ها آغاز می‌شوند.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

پیش‌بینی‌ها را برای داده‌های آموزش رسم کنید:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![پیش‌بینی داده‌های آموزش](../../../../translated_images/fa/train-data-predict.3c4ef4e78553104f.webp)

MAPE داده‌های آموزش را چاپ کنید

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

پیش‌بینی‌ها را برای داده‌های آزمون رسم کنید

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![پیش‌بینی داده‌های آزمون](../../../../translated_images/fa/test-data-predict.8afc47ee7e52874f.webp)

MAPE داده‌های آزمون را چاپ کنید

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

آیا پیش‌بینی سادهٔ آخرین مقدار بار مصرفی هم به همین خوبی عمل می‌کند؟ برای هر پنجرهٔ آزمون، از مقدار بار مصرفی چهارم آن برای پیش‌بینی مقدار پنجم استفاده کنید. MAPE این مبنا را با MAPE مدل SVR در همان ۴۴ ساعت آزمون و با واحدهای اصلی بار مصرفی مقایسه کنید.

### بررسی عملکرد مدل روی کل مجموعه‌داده [^1]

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

![پیش‌بینی داده‌های کامل](../../../../translated_images/fa/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



نمودار کل سری به شما کمک می‌کند دوره‌هایی را پیدا کنید که مدل تغییرات بار مصرفی را از دست می‌دهد. مقدار MAPE آن داده‌های آموزش را هم دربرمی‌گیرد؛ بنابراین برای سنجش کیفیت پیش‌بینی مدل در ساعات بعدی، از امتیاز آزمون جداگانه استفاده کنید.

---

## 🚀چالش

- برای آزمودن تنظیمات مختلف، بخش پایانی دورهٔ آموزش را برای اعتبارسنجی کنار بگذارید. مدل را با بخش ابتدایی‌تر آموزش دهید و از ساعات اعتبارسنجی برای انتخاب gamma، C و epsilon استفاده کنید. پس از انتخاب تنظیمات، دورهٔ آزمون را برای بررسی نهایی نگه دارید. [دربارهٔ این ابرپارامترها بیشتر بیاموزید](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- سعی کنید از توابع کرنل مختلف برای مدل استفاده کنید و عملکرد آن‌ها را روی مجموعه‌داده تحلیل کنید. سند مفیدی را می‌توانید [اینجا](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- مقادیر مختلف `timesteps` را امتحان کنید تا مدل برای پیش‌بینی به گذشته نگاه کند.

## [آزمون پس از درس](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## مرور و مطالعهٔ فردی

هدف این درس معرفی کاربرد SVR برای پیش‌بینی سری‌های زمانی بود. برای مطالعهٔ بیشتر دربارهٔ SVR، می‌توانید به [این وبلاگ](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)مراجعه کنید. این [مستندات scikit-learn](https://scikit-learn.org/stable/modules/svm.html) توضیح جامع‌تری دربارهٔ SVMها به‌طور کلی ارائه می‌دهد، [SVRها](https://scikit-learn.org/stable/modules/svm.html#regression) و همچنین جزئیات پیاده‌سازی دیگری مانند [توابع کرنل مختلف](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) قابل‌استفاده و پارامترهای آن‌ها را شرح می‌دهد.

## تکلیف

[یک مدل SVR جدید](assignment.md)



## قدردانی


[^1]: متن، کد و خروجی این بخش را [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: متن، کد و خروجی این بخش از [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->