# Forecasting Time Series wit Support Vector Regressor

For di lesson wey pass, you learn how to use ARIMA model make prediction for time series. Now you go look Support Vector Regressor model, wey be regression model wey dem dey use predict continuous data.

## [Quiz before lecture](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Introduction

For dis lesson, you go learn one particular way to build models wit [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) for regression, or **SVR: Support Vector Regressor**. 

### SVR for time series [^1]

Before you understand why SVR matter for time series prediction, na some important concepts you need sabi:

- **Regression:** One supervised learning method to predict continuous values from one set of inputs. Di idea na to fit one curve (or line) for di feature space wey get di highest number of data points. [Click here](https://en.wikipedia.org/wiki/Regression_analysis) to get more information.
- **Support Vector Machine (SVM):** One kind supervised machine learning model wey dem dey use for classification, regression and to detect outliers. Di model na hyperplane for di feature space; for classification e dey act as boundary, and for regression e dey act as di best-fit line. For SVM, dem normally dey use Kernel function to transform di dataset enter space wey get more dimensions, so dem fit separate am easily. [Click here](https://en.wikipedia.org/wiki/Support-vector_machine) to get more information about SVMs.
- **Support Vector Regressor (SVR):** One kind SVM wey dey find di best-fit line (wey be hyperplane for SVM) wey get di highest number of data points.

### Why SVR? [^1]

For di last lesson, you learn about ARIMA, wey be very successful statistical linear method to forecast time series data. But for plenty cases, time series data get *non-linearity*, wey linear models no fit represent. For cases like dis, SVM fit consider non-linearity for di data during regression tasks, and na wetin make SVR successful for time series forecasting.

## Exercise - build SVR model

Di first few steps to prepare di data na di same as di ones for di previous lesson about [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Open di [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) folder for dis lesson and find di [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) file.[^2]

1. Run di notebook and import di libraries wey you need:  [^2]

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

2. Load di data from di `/data/energy.csv` file enter Pandas dataframe and check am:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Plot all di energy data wey dey available from January 2012 reach December 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![full data](../../../../translated_images/pcm/full-data.a82ec9957e580e97.webp)

   Now, make we build our SVR model.

### Create training and testing datasets

Split di hourly readings according to time before you create di input windows. Train wit di earlier readings and test wit di later ones. If you shuffle di readings before di split, di model fit learn from dates wey still dey for future at di time wey person suppose don make forecast. [^2]

1. Use November 1 reach December 29, 2014 for training. Keep di last 48 hours, December 30 and 31, for testing: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Show di differences: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![training and testing data](../../../../translated_images/pcm/train-test.ead0cecbfc341921.webp)



### Prepare di data for training

Now, you need prepare di data for training by filtering and scaling am. Filter your dataset make e include only di time periods and columns wey you need, and scale am make sure di data dey inside di range 0,1.

1. Filter di original dataset make e include only di time periods wey we mention for each set, and only di column wey you need, 'load', plus di date: [^2]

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
   
2. Scale di training data make e dey inside di range (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Now, scale di testing data: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Create data wit time-steps [^1]

For SVR, you go transform di input data make e get dis form `[batch, timesteps]`. So, reshape di `train_data` and `test_data` wey already dey, make new dimension show di time-steps. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

For dis example, we go use `timesteps = 5`. So, di model inputs na di data for di first 4 time-steps, and di output go be di data for di 5th time-step.

```python
timesteps=5
```

Converting training data to 2D tensor wit nested list comprehension:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Converting testing data to 2D tensor:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Selecting inputs and outputs from training and testing data:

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

### Implement SVR [^1]

Now, na time to implement SVR. To read more about dis implementation, you fit check [dis documentation](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). For our implementation, we go follow dis steps:

  1. Define di model by calling `SVR()` and pass di model hyperparameters: kernel, gamma, c and epsilon
  2. Prepare di model for di training data by calling di `fit()` function
  3. Make predictions by calling di `predict()` function

Now we go create SVR model. Here we go use di [RBF kernel](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), and set di hyperparameters gamma, C and epsilon to 0.5, 10 and 0.05, in dat order.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Fit di model wit training data [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Make model predictions [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` get fitted values: predictions for di same windows wey di model learn from. `y_test_pred` get 44 separate one-hour-ahead forecasts. Each one dey use di four previous **observed** loads, so dis no be one 44-hour forecast.

### Evaluate your model [^1]

To evaluate am, first we go scale di data back to di original scale. Then, to check di performance, we go plot di original and predicted time series, and also print di MAPE result.

Scale di predicted and original output:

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

#### Check how di model perform on training and testing data [^1]

We go extract di timestamps from di dataset to show for di x-axis of our plot. Note say we dey use di first ```timesteps-1``` values as our input for di first output, so di output timestamps go start after dat.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Plot di predictions for training data:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![training data prediction](../../../../translated_images/pcm/train-data-predict.3c4ef4e78553104f.webp)

Print MAPE for training data

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Plot di predictions for testing data

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![testing data prediction](../../../../translated_images/pcm/test-data-predict.8afc47ee7e52874f.webp)

Print MAPE for testing data

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

E go perform just as well if we simply predict di latest load? For each test window, use di fourth load to predict di fifth one. Compare di MAPE for dis baseline wit SVR MAPE for di same 44 test hours, using di original load units.

### Check how di model perform on full dataset [^1]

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

![full data prediction](../../../../translated_images/pcm/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Di full-series plot fit help you spot periods wey di model no catch changes for load. E MAPE include training data, so use di separate test score to judge how well di model forecast later hours.

---

## 🚀Challenge

- To try different settings, reserve di last part of di training period for validation. Fit di model wit di earlier part and use di validation hours to choose gamma, C and epsilon. Keep di test period for di final check after you choose your settings. [Learn more about dese hyperparameters](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Try different kernel functions for di model and analyze how dem perform on di dataset. You fit find one useful document [here](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Try different values for `timesteps` make di model look back before e make prediction.

## [Quiz after lecture](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Review & Self Study

Dis lesson introduce how to use SVR for Time Series Forecasting. To read more about SVR, you fit check [dis blog](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Dis [documentation about scikit-learn](https://scikit-learn.org/stable/modules/svm.html) give more complete explanation about SVMs in general, [SVRs](https://scikit-learn.org/stable/modules/svm.html#regression) and other details about implementation, like di different [kernel functions](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) wey person fit use, and dia parameters.

## Assignment

[One new SVR model](assignment.md)



## Credits


[^1]: AnirbanMukherjeeXD contribute di text, code and output for dis section [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Dem take di text, code and output for dis section from [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->