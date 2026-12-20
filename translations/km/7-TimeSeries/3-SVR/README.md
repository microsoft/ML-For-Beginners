# ការព្យាករណ៍ស៊េរីពេលវេលាដោយប្រើ Support Vector Regressor

ក្នុងមេរៀនមុន អ្នកបានរៀនពីរបៀបប្រើម៉ូដែល ARIMA ដើម្បីធ្វើការព្យាករណ៍ស៊េរីពេលវេលា។ ឥឡូវនេះ អ្នកនឹងសិក្សាអំពីម៉ូដែល Support Vector Regressor ដែលជាម៉ូដែលតំរែតំរង់ប្រើសម្រាប់ព្យាករណ៍ទិន្នន័យបន្ត។

## [សំណួរសាកល្បងមុនមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## សេចក្តីផ្តើម

ក្នុងមេរៀននេះ អ្នកនឹងស្វែងយល់ពីវិធីជាក់លាក់មួយក្នុងការបង្កើតម៉ូដែលដោយប្រើ [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) សម្រាប់តំរែតំរង់ ឬ **SVR: Support Vector Regressor**. 

### SVR ក្នុងបរិបទនៃស៊េរីពេលវេលា [^1]

មុននឹងយល់ពីសារៈសំខាន់របស់ SVR ក្នុងការព្យាករណ៍ស៊េរីពេលវេលា ខាងក្រោមនេះជាគោលគំនិតសំខាន់ៗមួយចំនួនដែលអ្នកគួរដឹង៖

- **តំរែតំរង់:** បច្ចេកទេសរៀនដោយមានការត្រួតពិនិត្យ សម្រាប់ព្យាករណ៍តម្លៃបន្តពីសំណុំធាតុបញ្ចូលដែលបានផ្តល់ឱ្យ។ គោលគំនិតគឺត្រូវផ្គូផ្គងខ្សែកោង (ឬបន្ទាត់) នៅក្នុងលំហលក្ខណៈពិសេស ដែលមានចំណុចទិន្នន័យច្រើនបំផុត។ [ចុចទីនេះ](https://en.wikipedia.org/wiki/Regression_analysis) ដើម្បីទទួលបានព័ត៌មានបន្ថែម។
- **ម៉ាស៊ីនវ៉ិចទ័រគាំទ្រ (SVM):** ប្រភេទម៉ូដែលរៀនរបស់ម៉ាស៊ីនដោយមានការត្រួតពិនិត្យ ដែលប្រើសម្រាប់ចាត់ថ្នាក់ តំរែតំរង់ និងរកឃើញតម្លៃខុសប្រក្រតី។ ម៉ូដែលនេះជាប្លង់អ៊ីពែរនៅក្នុងលំហលក្ខណៈពិសេស ដែលក្នុងករណីចាត់ថ្នាក់ វាដើរតួជាព្រំដែន ហើយក្នុងករណីតំរែតំរង់ វាដើរតួជាបន្ទាត់សមបំផុត។ ក្នុង SVM ជាទូទៅ គេប្រើអនុគមន៍ Kernel ដើម្បីបម្លែងសំណុំទិន្នន័យទៅជាលំហដែលមានវិមាត្រច្រើនជាងមុន ដើម្បីឱ្យអាចបំបែកបានងាយ។ [ចុចទីនេះ](https://en.wikipedia.org/wiki/Support-vector_machine) ដើម្បីទទួលបានព័ត៌មានបន្ថែមអំពី SVM។
- **Support Vector Regressor (SVR):** ប្រភេទមួយនៃ SVM ដែលប្រើស្វែងរកបន្ទាត់សមបំផុត (ដែលក្នុង SVM គឺជាប្លង់អ៊ីពែរ) ដែលមានចំណុចទិន្នន័យច្រើនបំផុត។

### ហេតុអ្វីប្រើ SVR? [^1]

ក្នុងមេរៀនមុន អ្នកបានរៀនអំពី ARIMA ដែលជាវិធីសាស្ត្រលីនេអ៊ែរស្ថិតិដ៏មានប្រសិទ្ធភាពសម្រាប់ព្យាករណ៍ទិន្នន័យស៊េរីពេលវេលា។ ទោះជាយ៉ាងណា ក្នុងករណីជាច្រើន ទិន្នន័យស៊េរីពេលវេលាមានលក្ខណៈ *មិនមែនលីនេអ៊ែរ*, ដែលម៉ូដែលលីនេអ៊ែរមិនអាចផ្គូផ្គងបាន។ ក្នុងករណីបែបនេះ សមត្ថភាពរបស់ SVM ក្នុងការពិចារណាលក្ខណៈមិនមែនលីនេអ៊ែរនៃទិន្នន័យសម្រាប់ការងារតំរែតំរង់ ធ្វើឱ្យ SVR មានប្រសិទ្ធភាពក្នុងការព្យាករណ៍ស៊េរីពេលវេលា។

## លំហាត់ - បង្កើតម៉ូដែល SVR

ជំហានដំបូងៗមួយចំនួនសម្រាប់ការរៀបចំទិន្នន័យគឺដូចគ្នានឹងមេរៀនមុនអំពី [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

បើក [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) folder ក្នុងមេរៀននេះ ហើយស្វែងរកឯកសារ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) ។[^2]

1. ដំណើរការ notebook ហើយនាំចូលបណ្ណាល័យចាំបាច់៖  [^2]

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

2. ផ្ទុកទិន្នន័យពីឯកសារ `/data/energy.csv` ទៅក្នុង dataframe របស់ Pandas ហើយពិនិត្យមើល៖  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. គូសក្រាហ្វទិន្នន័យថាមពលទាំងអស់ដែលមាន ចាប់ពីខែមករា ឆ្នាំ 2012 ដល់ខែធ្នូ ឆ្នាំ 2014៖ [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![ទិន្នន័យទាំងមូល](../../../../translated_images/km/full-data.a82ec9957e580e97.webp)

   ឥឡូវនេះ តោះបង្កើតម៉ូដែល SVR របស់យើង។

### បង្កើតសំណុំទិន្នន័យហ្វឹកហាត់ និងសាកល្បង

បែងចែកការអានតាមម៉ោងតាមពេលវេលា មុនពេលបង្កើតបង្អួចធាតុបញ្ចូល។ ហ្វឹកហាត់លើការអានពីពេលមុន ហើយសាកល្បងលើការអាននៅពេលក្រោយ។ ការសាប់ការអានមុនការបែងចែកអាចធ្វើឱ្យម៉ូដែលរៀនពីកាលបរិច្ឆេទដែលនៅពេលនោះជាអនាគតសម្រាប់ការព្យាករណ៍។ [^2]

1. ប្រើទិន្នន័យចាប់ពីថ្ងៃទី 1 ខែវិច្ឆិកា ដល់ថ្ងៃទី 29 ខែធ្នូ ឆ្នាំ 2014 សម្រាប់ការហ្វឹកហាត់។ ទុក 48 ម៉ោងចុងក្រោយ គឺថ្ងៃទី 30 និង 31 ខែធ្នូ សម្រាប់ការសាកល្បង៖ [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. បង្ហាញភាពខុសគ្នាជាក្រាហ្វ៖ [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![ទិន្នន័យហ្វឹកហាត់ និងសាកល្បង](../../../../translated_images/km/train-test.ead0cecbfc341921.webp)



### រៀបចំទិន្នន័យសម្រាប់ការហ្វឹកហាត់

ឥឡូវនេះ អ្នកត្រូវរៀបចំទិន្នន័យសម្រាប់ការហ្វឹកហាត់ ដោយច្រោះ និងធ្វើមាត្រដ្ឋានទិន្នន័យ។ ច្រោះសំណុំទិន្នន័យរបស់អ្នកឱ្យរួមបញ្ចូលតែរយៈពេល និងជួរឈរដែលអ្នកត្រូវការ ហើយធ្វើមាត្រដ្ឋាន ដើម្បីធានាថាទិន្នន័យត្រូវបានបម្លែងទៅក្នុងចន្លោះ 0,1។

1. ច្រោះសំណុំទិន្នន័យដើម ដើម្បីរួមបញ្ចូលតែរយៈពេលដែលបានរៀបរាប់ខាងលើសម្រាប់សំណុំនីមួយៗ ហើយរួមបញ្ចូលតែជួរឈរដែលត្រូវការ គឺ 'load' ព្រមទាំងកាលបរិច្ឆេទ៖ [^2]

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
   
2. ធ្វើមាត្រដ្ឋានទិន្នន័យហ្វឹកហាត់ឱ្យស្ថិតក្នុងចន្លោះ (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. ឥឡូវនេះ ធ្វើមាត្រដ្ឋានទិន្នន័យសាកល្បង៖ [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### បង្កើតទិន្នន័យដែលមានជំហានពេលវេលា [^1]

សម្រាប់ SVR អ្នកបម្លែងទិន្នន័យធាតុបញ្ចូលឱ្យមានទម្រង់ជា `[batch, timesteps]`។ ដូច្នេះ អ្នករៀបចំទិន្នន័យដែលមានស្រាប់ឡើងវិញ `train_data` និង `test_data` ដើម្បីឱ្យមានវិមាត្រថ្មីមួយដែលតំណាងឱ្យជំហានពេលវេលា។ 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

សម្រាប់ឧទាហរណ៍នេះ យើងយក `timesteps = 5`។ ដូច្នេះ ធាតុបញ្ចូលទៅកាន់ម៉ូដែលគឺជាទិន្នន័យសម្រាប់ជំហានពេលវេលា 4 ជំហានដំបូង ហើយលទ្ធផលគឺជាទិន្នន័យសម្រាប់ជំហានទី 5។

```python
timesteps=5
```

បម្លែងទិន្នន័យហ្វឹកហាត់ទៅជា tensor 2D ដោយប្រើ nested list comprehension៖

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

បម្លែងទិន្នន័យសាកល្បងទៅជា tensor 2D៖

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 ជ្រើសរើសធាតុបញ្ចូល និងលទ្ធផលពីទិន្នន័យហ្វឹកហាត់ និងសាកល្បង៖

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

### អនុវត្ត SVR [^1]

ឥឡូវនេះ ដល់ពេលអនុវត្ត SVR ហើយ។ ដើម្បីអានបន្ថែមអំពីការអនុវត្តនេះ អ្នកអាចមើល [ឯកសារនេះ](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)។ សម្រាប់ការអនុវត្តរបស់យើង យើងអនុវត្តតាមជំហានទាំងនេះ៖

  1. កំណត់ម៉ូដែលដោយហៅ `SVR()` ហើយបញ្ចូលប៉ារ៉ាម៉ែត្រអ៊ីពែររបស់ម៉ូដែល៖ kernel, gamma, c និង epsilon
  2. រៀបចំម៉ូដែលសម្រាប់ទិន្នន័យហ្វឹកហាត់ ដោយហៅ `fit()` អនុគមន៍
  3. ធ្វើការព្យាករណ៍ដោយហៅ `predict()` អនុគមន៍

ឥឡូវនេះ យើងបង្កើតម៉ូដែល SVR មួយ។ នៅទីនេះ យើងប្រើ [RBF kernel](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)ហើយកំណត់ប៉ារ៉ាម៉ែត្រអ៊ីពែរ gamma, C និង epsilon ឱ្យស្មើនឹង 0.5, 10 និង 0.05 រៀងគ្នា។

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### ផ្គូផ្គងម៉ូដែលទៅនឹងទិន្នន័យហ្វឹកហាត់ [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### ធ្វើការព្យាករណ៍ដោយម៉ូដែល [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` មានតម្លៃដែលបានផ្គូផ្គង៖ ការព្យាករណ៍សម្រាប់បង្អួចដដែលៗដែលម៉ូដែលបានរៀនពីមុន។ `y_test_pred` មានការព្យាករណ៍មួយម៉ោងទៅមុខចំនួន 44 ដាច់ដោយឡែកពីគ្នា។ ការព្យាករណ៍នីមួយៗប្រើទិន្នន័យ **ដែលបានសង្កេត** ចំនួន 4 មុន ដូច្នេះវាមិនមែនជាការព្យាករណ៍តែមួយដែលមានរយៈពេល 44 ម៉ោងទេ។

### វាយតម្លៃម៉ូដែលរបស់អ្នក [^1]

សម្រាប់ការវាយតម្លៃ ដំបូងយើងនឹងបម្លែងទិន្នន័យត្រឡប់ទៅមាត្រដ្ឋានដើម។ បន្ទាប់មក ដើម្បីពិនិត្យប្រសិទ្ធភាព យើងនឹងគូសក្រាហ្វស៊េរីពេលវេលាដើម និងស៊េរីដែលបានព្យាករណ៍ ហើយបង្ហាញលទ្ធផល MAPE ផងដែរ។

បម្លែងលទ្ធផលដែលបានព្យាករណ៍ និងលទ្ធផលដើមត្រឡប់ទៅមាត្រដ្ឋានដើម៖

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

#### ពិនិត្យប្រសិទ្ធភាពម៉ូដែលលើទិន្នន័យហ្វឹកហាត់ និងសាកល្បង [^1]

យើងដកស្រង់ត្រាពេលវេលាពីសំណុំទិន្នន័យ ដើម្បីបង្ហាញលើអ័ក្ស x នៃក្រាហ្វរបស់យើង។ ចំណាំថា យើងប្រើតម្លៃ ```timesteps-1``` ជាធាតុបញ្ចូលសម្រាប់លទ្ធផលដំបូង ដូច្នេះត្រាពេលវេលាសម្រាប់លទ្ធផលនឹងចាប់ផ្តើមបន្ទាប់ពីតម្លៃទាំងនោះ។

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

គូសក្រាហ្វការព្យាករណ៍សម្រាប់ទិន្នន័យហ្វឹកហាត់៖

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![ការព្យាករណ៍ទិន្នន័យហ្វឹកហាត់](../../../../translated_images/km/train-data-predict.3c4ef4e78553104f.webp)

បង្ហាញ MAPE សម្រាប់ទិន្នន័យហ្វឹកហាត់

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

គូសក្រាហ្វការព្យាករណ៍សម្រាប់ទិន្នន័យសាកល្បង

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![ការព្យាករណ៍ទិន្នន័យសាកល្បង](../../../../translated_images/km/test-data-predict.8afc47ee7e52874f.webp)

បង្ហាញ MAPE សម្រាប់ទិន្នន័យសាកល្បង

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

តើការព្យាករណ៍តម្លៃ load ថ្មីបំផុតសាមញ្ញៗ អាចមានប្រសិទ្ធភាពដូចគ្នាដែរឬទេ? សម្រាប់បង្អួចសាកល្បងនីមួយៗ ប្រើតម្លៃ load ទីបួនរបស់វា ដើម្បីព្យាករណ៍តម្លៃទីប្រាំ។ ប្រៀបធៀប MAPE នៃវិធីគោលនេះជាមួយ MAPE របស់ SVR លើម៉ោងសាកល្បង 44 ម៉ោងដូចគ្នា ដោយប្រើឯកតា load ដើម។

### ពិនិត្យប្រសិទ្ធភាពម៉ូដែលលើសំណុំទិន្នន័យទាំងមូល [^1]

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

![ការព្យាករណ៍ទិន្នន័យទាំងមូល](../../../../translated_images/km/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



ក្រាហ្វស៊េរីទាំងមូលជួយឱ្យអ្នករកឃើញរយៈពេលដែលម៉ូដែលមិនអាចចាប់បានការផ្លាស់ប្តូរ load។ MAPE របស់វារួមបញ្ចូលទិន្នន័យហ្វឹកហាត់ ដូច្នេះសូមប្រើពិន្ទុសាកល្បងដាច់ដោយឡែក ដើម្បីវាយតម្លៃថាម៉ូដែលព្យាករណ៍ម៉ោងនៅពេលក្រោយបានល្អប៉ុណ្ណា។

---

## 🚀 បញ្ហាប្រឈម

- ដើម្បីសាកល្បងការកំណត់ផ្សេងៗ សូមបម្រុងទុកផ្នែកចុងក្រោយនៃរយៈពេលហ្វឹកហាត់សម្រាប់ការផ្ទៀងផ្ទាត់។ ហ្វឹកហាត់លើផ្នែកដំបូង ហើយប្រើម៉ោងផ្ទៀងផ្ទាត់ដើម្បីជ្រើសរើស gamma, C និង epsilon។ បន្ទាប់ពីជ្រើសរើសការកំណត់រួច សូមទុករយៈពេលសាកល្បងសម្រាប់ការត្រួតពិនិត្យចុងក្រោយ។ [ស្វែងយល់បន្ថែមអំពីប៉ារ៉ាម៉ែត្រអ៊ីពែរទាំងនេះ](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- សាកល្បងប្រើអនុគមន៍ kernel ផ្សេងៗសម្រាប់ម៉ូដែល ហើយវិភាគប្រសិទ្ធភាពរបស់វាលើសំណុំទិន្នន័យ។ អ្នកអាចរកឯកសារមានប្រយោជន៍បាន [នៅទីនេះ](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- សាកល្បងប្រើតម្លៃផ្សេងៗសម្រាប់ `timesteps` ដើម្បីឱ្យម៉ូដែលមើលទៅកាន់ក្រោយសម្រាប់ធ្វើការព្យាករណ៍។

## [សំណួរសាកល្បងក្រោយមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## ពិនិត្យឡើងវិញ និងសិក្សាដោយខ្លួនឯង

មេរៀននេះមានគោលបំណងណែនាំពីការអនុវត្ត SVR សម្រាប់ការព្យាករណ៍ស៊េរីពេលវេលា។ ដើម្បីអានបន្ថែមអំពី SVR អ្នកអាចមើល [អត្ថបទប្លក់នេះ](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)។ ឯកសារ [អំពី scikit-learn នេះ](https://scikit-learn.org/stable/modules/svm.html) ផ្តល់ការពន្យល់ទូលំទូលាយជាងនេះអំពី SVM ជាទូទៅ [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) និងព័ត៌មានលម្អិតផ្សេងៗអំពីការអនុវត្ត ដូចជា [អនុគមន៍ kernel](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) ផ្សេងៗដែលអាចប្រើបាន និងប៉ារ៉ាម៉ែត្ររបស់វា។

## កិច្ចការដាក់ជូន

[ម៉ូដែល SVR ថ្មី](assignment.md)



## ការទទួលស្គាល់


[^1]: អត្ថបទ កូដ និងលទ្ធផលក្នុងផ្នែកនេះ ត្រូវបានចូលរួមចំណែកដោយ [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: អត្ថបទ កូដ និងលទ្ធផលក្នុងផ្នែកនេះ ត្រូវបានយកមកពី [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ការបដិសេធ**:
ឯកសារនេះត្រូវបានបម្លែងភាសា ដោយប្រើសេវាបម្លែងភាសា AI [Co-op Translator](https://github.com/Azure/co-op-translator)។ ទោះយើងខ្ញុំមានក្តីប្រាថ្នាឱ្យបានច្បាស់លាស់ តែសូមយល់ដឹងថាការបម្លែងដោយស្វ័យប្រវត្តិក៏អាចមានកំហុសឬភាពមិនត្រឹមត្រូវ។ ឯកសារដើមជាភាសាទីតាំងគួរត្រូវបានគេប្រើជាប្រភពច្បាស់លាស់។ សម្រាប់ព័ត៌មានសំខាន់ៗ សូមណែនាំឱ្យប្រើប្រាស់ការប្រែដោយមនុស្សជំនាញ។ យើងខ្ញុំមិនទទួលខុសត្រូវចំពោះការយល់ច្រឡំ ឬការបកស្រាយខុសបន្ទាប់ពីការប្រើប្រាស់ការបម្លែងនេះនោះទេ។
<!-- CO-OP TRANSLATOR DISCLAIMER END -->