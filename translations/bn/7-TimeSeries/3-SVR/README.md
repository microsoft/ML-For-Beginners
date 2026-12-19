# সাপোর্ট ভেক্টর রিগ্রেসর দিয়ে টাইম সিরিজ পূর্বাভাস

আগের পাঠে, টাইম সিরিজের পূর্বাভাস দিতে ARIMA মডেল কীভাবে ব্যবহার করতে হয় তা শিখেছেন। এখন আপনি সাপোর্ট ভেক্টর রিগ্রেসর মডেল সম্পর্কে জানবেন, যা ধারাবাহিক ডেটার পূর্বাভাস দিতে ব্যবহৃত একটি রিগ্রেসর মডেল।

## [পাঠ-পূর্ব কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## ভূমিকা

এই পাঠে, আপনি মডেল তৈরির একটি নির্দিষ্ট পদ্ধতি সম্পর্কে জানবেন [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) রিগ্রেশনের জন্য, অথবা **SVR: সাপোর্ট ভেক্টর রিগ্রেসর**. 

### টাইম সিরিজের প্রেক্ষাপটে SVR [^1]

টাইম সিরিজের পূর্বাভাসে SVR-এর গুরুত্ব বোঝার আগে, আপনার জানা দরকার এমন কিছু গুরুত্বপূর্ণ ধারণা নিচে দেওয়া হলো:

- **রিগ্রেশন:** প্রদত্ত ইনপুটের একটি সেট থেকে ধারাবাহিক মানের পূর্বাভাস দেওয়ার তত্ত্বাবধানে-শেখার কৌশল। এর ধারণাটি হলো একটি বক্ররেখার সঙ্গে ডেটা মেলানো (অথবা সরলরেখা) বৈশিষ্ট্য-স্থানে, যাতে সর্বাধিক সংখ্যক ডেটা পয়েন্ট থাকে। [এখানে ক্লিক করুন](https://en.wikipedia.org/wiki/Regression_analysis) আরও তথ্যের জন্য।
- **সাপোর্ট ভেক্টর মেশিন (SVM):** শ্রেণিবিন্যাস, রিগ্রেশন এবং আউটলাইয়ার শনাক্তকরণের জন্য ব্যবহৃত এক ধরনের তত্ত্বাবধানে-শেখা মেশিন লার্নিং মডেল। বৈশিষ্ট্য-স্থানে মডেলটি একটি হাইপারপ্লেন; শ্রেণিবিন্যাসের ক্ষেত্রে এটি সীমানা হিসেবে কাজ করে, আর রিগ্রেশনের ক্ষেত্রে সেরা-উপযোজিত রেখা হিসেবে কাজ করে। SVM-এ সাধারণত কার্নেল ফাংশন ব্যবহার করে ডেটাসেটকে বেশি মাত্রার একটি স্থানে রূপান্তর করা হয়, যাতে ডেটাগুলোকে সহজে পৃথক করা যায়। [এখানে ক্লিক করুন](https://en.wikipedia.org/wiki/Support-vector_machine) SVM সম্পর্কে আরও তথ্যের জন্য।
- **সাপোর্ট ভেক্টর রিগ্রেসর (SVR):** সেরা-উপযোজিত রেখা খুঁজে বের করার জন্য ব্যবহৃত এক ধরনের SVM (যা SVM-এর ক্ষেত্রে একটি হাইপারপ্লেন) যাতে সর্বাধিক সংখ্যক ডেটা পয়েন্ট থাকে।

### কেন SVR? [^1]

আগের পাঠে আপনি ARIMA সম্পর্কে শিখেছিলেন, যা টাইম সিরিজের ডেটার পূর্বাভাস দেওয়ার একটি অত্যন্ত কার্যকর পরিসংখ্যানভিত্তিক রৈখিক পদ্ধতি। তবে অনেক ক্ষেত্রে, টাইম সিরিজের ডেটায় থাকে *অরৈখিকতা*, যা রৈখিক মডেল দিয়ে উপস্থাপন করা যায় না। এমন ক্ষেত্রে, রিগ্রেশন-সংক্রান্ত কাজে ডেটার অরৈখিকতা বিবেচনা করার SVM-এর সক্ষমতা SVR-কে টাইম সিরিজের পূর্বাভাসে কার্যকর করে তোলে।

## অনুশীলন - একটি SVR মডেল তৈরি করুন

ডেটা প্রস্তুতির প্রথম কয়েকটি ধাপ আগের পাঠের [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

এই পাঠের [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) ফোল্ডারটি খুলুন এবং খুঁজে নিন [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) ফাইলটি।[^2]

1. নোটবুকটি চালান এবং প্রয়োজনীয় লাইব্রেরিগুলো ইমপোর্ট করুন:  [^2]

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

2. ডেটা লোড করুন `/data/energy.csv` ফাইল থেকে একটি Pandas ডেটাফ্রেমে নিয়ে দেখুন:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. জানুয়ারি ২০১২ থেকে ডিসেম্বর ২০১৪ পর্যন্ত উপলভ্য সব জ্বালানি-সংক্রান্ত ডেটা প্লট করুন: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![সম্পূর্ণ ডেটা](../../../../translated_images/bn/full-data.a82ec9957e580e97.webp)

   এখন, আমাদের SVR মডেল তৈরি করা যাক।

### প্রশিক্ষণ ও পরীক্ষার ডেটাসেট তৈরি করুন

ইনপুট উইন্ডো তৈরি করার আগে সময় অনুযায়ী ঘণ্টাভিত্তিক রিডিংগুলো ভাগ করুন। আগের রিডিংগুলো দিয়ে প্রশিক্ষণ দিন এবং পরেরগুলো দিয়ে পরীক্ষা করুন। ভাগ করার আগে রিডিংগুলো এলোমেলো করলে, পূর্বাভাস দেওয়ার সময় যেসব তারিখ তখনও ভবিষ্যতে ছিল, সেগুলো থেকে মডেলটি শিখে ফেলতে পারে। [^2]

1. প্রশিক্ষণের জন্য ২০১৪ সালের ১ নভেম্বর থেকে ২৯ ডিসেম্বর পর্যন্ত ব্যবহার করুন। পরীক্ষার জন্য শেষ ৪৮ ঘণ্টা—৩০ ও ৩১ ডিসেম্বর—রাখুন: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. পার্থক্যগুলো ভিজ্যুয়ালাইজ করুন: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![প্রশিক্ষণ ও পরীক্ষার ডেটা](../../../../translated_images/bn/train-test.ead0cecbfc341921.webp)



### প্রশিক্ষণের জন্য ডেটা প্রস্তুত করুন

এখন, ডেটা ফিল্টার ও স্কেল করে প্রশিক্ষণের জন্য প্রস্তুত করতে হবে। আপনার প্রয়োজনীয় সময়কাল ও কলামগুলো শুধু রাখতে ডেটাসেট ফিল্টার করুন, এবং ডেটা যেন ০ থেকে ১ ব্যবধানের মধ্যে থাকে তা নিশ্চিত করতে স্কেল করুন।

1. মূল ডেটাসেট ফিল্টার করে প্রতিটি সেটের জন্য শুধু উপরে উল্লেখিত সময়কালগুলো এবং প্রয়োজনীয় 'load' কলাম ও তারিখ রাখুন: [^2]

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
   
2. প্রশিক্ষণের ডেটা স্কেল করে এই পরিসরে রাখুন (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. এখন, পরীক্ষার ডেটা স্কেল করুন: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### টাইম-স্টেপসহ ডেটা তৈরি করুন [^1]

SVR-এর জন্য, ইনপুট ডেটাকে এই আকারে রূপান্তর করুন `[batch, timesteps]`। তাই বিদ্যমান `train_data` এবং `test_data` এমনভাবে পুনর্গঠন করুন, যাতে টাইম-স্টেপ নির্দেশকারী একটি নতুন মাত্রা থাকে। 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

এই উদাহরণে, আমরা ব্যবহার করছি `timesteps = 5`। সুতরাং, মডেলের ইনপুট হলো প্রথম ৪টি টাইম-স্টেপের ডেটা, আর আউটপুট হবে ৫ম টাইম-স্টেপের ডেটা।

```python
timesteps=5
```

নেস্টেড লিস্ট কমপ্রিহেনশন ব্যবহার করে প্রশিক্ষণের ডেটাকে 2D টেনসরে রূপান্তর করা:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

পরীক্ষার ডেটাকে 2D টেনসরে রূপান্তর করা:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 প্রশিক্ষণ ও পরীক্ষার ডেটা থেকে ইনপুট ও আউটপুট নির্বাচন করা:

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

### SVR বাস্তবায়ন করুন [^1]

এখন SVR বাস্তবায়নের সময়। এই বাস্তবায়ন সম্পর্কে আরও পড়তে, দেখতে পারেন [এই ডকুমেন্টেশন](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)। আমাদের বাস্তবায়নে, আমরা এই ধাপগুলো অনুসরণ করি:

  1. কল করে মডেলটি নির্ধারণ করুন `SVR()` এবং মডেলের হাইপারপ্যারামিটারগুলো—kernel, gamma, c ও epsilon—পাস করুন
  2. কল করে প্রশিক্ষণের ডেটার জন্য মডেলটি প্রস্তুত করুন `fit()` ফাংশনটি
  3. কল করে পূর্বাভাস তৈরি করুন `predict()` ফাংশনটি

এখন আমরা একটি SVR মডেল তৈরি করি। এখানে আমরা ব্যবহার করছি [RBF কার্নেল](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)এবং যথাক্রমে gamma, C ও epsilon হাইপারপ্যারামিটারের মান 0.5, 10 ও 0.05 নির্ধারণ করছি।

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### প্রশিক্ষণের ডেটা দিয়ে মডেলটি ফিট করুন [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### মডেলের পূর্বাভাস তৈরি করুন [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` এতে ফিট করা মান রয়েছে: মডেলটি যে একই উইন্ডোগুলো থেকে শিখেছে, সেগুলোর পূর্বাভাস। `y_test_pred` এতে ৪৪টি পৃথক এক ঘণ্টা-পরবর্তী পূর্বাভাস রয়েছে। প্রতিটিতে আগের চারটি **পর্যবেক্ষিত** লোড ব্যবহার করা হয়েছে, তাই এটি একটানা ৪৪ ঘণ্টার পূর্বাভাস নয়।

### আপনার মডেল মূল্যায়ন করুন [^1]

মূল্যায়নের জন্য, প্রথমে ডেটাকে আবার তার মূল স্কেলে ফিরিয়ে আনব। এরপর কর্মক্ষমতা যাচাই করতে মূল ও পূর্বাভাসকৃত টাইম সিরিজের প্লট তৈরি করব এবং MAPE ফলও দেখাব।

পূর্বাভাসকৃত ও মূল আউটপুটকে স্কেল করে আগের অবস্থায় ফিরিয়ে আনুন:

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

#### প্রশিক্ষণ ও পরীক্ষার ডেটায় মডেলের কর্মক্ষমতা যাচাই করুন [^1]

প্লটের x-অক্ষে দেখানোর জন্য আমরা ডেটাসেট থেকে টাইমস্ট্যাম্প বের করি। মনে রাখবেন, প্রথম আউটপুটের ইনপুট হিসেবে আমরা প্রথম ```timesteps-1``` মানগুলো ব্যবহার করছি, তাই আউটপুটের টাইমস্ট্যাম্প এর পরে শুরু হবে।

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

প্রশিক্ষণের ডেটার পূর্বাভাস প্লট করুন:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![প্রশিক্ষণের ডেটার পূর্বাভাস](../../../../translated_images/bn/train-data-predict.3c4ef4e78553104f.webp)

প্রশিক্ষণের ডেটার MAPE দেখান

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

পরীক্ষার ডেটার পূর্বাভাস প্লট করুন

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![পরীক্ষার ডেটার পূর্বাভাস](../../../../translated_images/bn/test-data-predict.8afc47ee7e52874f.webp)

পরীক্ষার ডেটার MAPE দেখান

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

সাম্প্রতিকতম লোডের পূর্বাভাস দিলেই কি একই ফল পাওয়া যেত? প্রতিটি পরীক্ষার উইন্ডোর ক্ষেত্রে, পঞ্চম লোডের পূর্বাভাস দিতে চতুর্থ লোডটি ব্যবহার করুন। একই ৪৪টি পরীক্ষার ঘণ্টার জন্য এই বেসলাইনের MAPE-এর সঙ্গে SVR-এর MAPE তুলনা করুন; মূল লোডের একক ব্যবহার করুন।

### সম্পূর্ণ ডেটাসেটে মডেলের কর্মক্ষমতা যাচাই করুন [^1]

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

![সম্পূর্ণ ডেটার পূর্বাভাস](../../../../translated_images/bn/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



সম্পূর্ণ সিরিজের প্লটটি দেখে বোঝা যায়, কোন সময়ে লোডের পরিবর্তন মডেল ধরতে পারেনি। এর MAPE-তে প্রশিক্ষণের ডেটাও অন্তর্ভুক্ত, তাই পরবর্তী ঘণ্টাগুলোর পূর্বাভাস কতটা ভালো হয়েছে তা বিচার করতে আলাদা পরীক্ষার স্কোরটি ব্যবহার করুন।

---

## 🚀চ্যালেঞ্জ

- বিভিন্ন সেটিংস পরীক্ষা করতে, প্রশিক্ষণ পর্বের শেষ অংশটি যাচাইয়ের জন্য সংরক্ষণ করুন। আগের অংশে মডেল ফিট করুন এবং gamma, C ও epsilon বেছে নিতে যাচাইয়ের ঘণ্টাগুলো ব্যবহার করুন। সেটিংস বেছে নেওয়ার পর চূড়ান্ত যাচাইয়ের জন্য পরীক্ষার পর্বটি সংরক্ষণ করুন। [এই হাইপারপ্যারামিটারগুলো সম্পর্কে আরও জানুন](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- মডেলের জন্য বিভিন্ন কার্নেল ফাংশন ব্যবহার করে দেখুন এবং ডেটাসেটে সেগুলোর কর্মক্ষমতা বিশ্লেষণ করুন। একটি সহায়ক নথি পাওয়া যাবে [এখানে](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- এর বিভিন্ন মান ব্যবহার করে দেখুন `timesteps` পূর্বাভাস দেওয়ার জন্য মডেলটি কত পেছনের ডেটা বিবেচনা করবে তা নির্ধারণ করতে।

## [পাঠ-পরবর্তী কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## পুনরালোচনা ও স্ব-অধ্যয়ন

এই পাঠে টাইম সিরিজের পূর্বাভাসে SVR-এর ব্যবহার পরিচয় করিয়ে দেওয়া হয়েছে। SVR সম্পর্কে আরও পড়তে, দেখতে পারেন [এই ব্লগটি](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)। এই [scikit-learn-এর ডকুমেন্টেশন](https://scikit-learn.org/stable/modules/svm.html) সাধারণভাবে SVM সম্পর্কে আরও বিস্তৃত ব্যাখ্যা দেয়, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) এবং বিভিন্ন [কার্নেল ফাংশন](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) ও সেগুলোর প্যারামিটারের মতো বাস্তবায়ন-সংক্রান্ত অন্যান্য বিবরণও দেয়।

## অ্যাসাইনমেন্ট

[একটি নতুন SVR মডেল](assignment.md)



## স্বীকৃতি


[^1]: এই অংশের লেখা, কোড ও আউটপুট অবদান রেখেছেন [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: এই অংশের লেখা, কোড ও আউটপুট নেওয়া হয়েছে [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->