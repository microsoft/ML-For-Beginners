# Time Series Forecasting with Support Vector Regressor

In the previous lesson, you learned how to use an ARIMA model to make time series predictions. Now you'll look at the Support Vector Regressor, a regression model used to predict continuous data.

## [Pre-lecture quiz](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Introduction

In this lesson, you will discover a specific way to build models with [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) for regression, or **SVR: Support Vector Regressor**. 

### SVR in the context of time series [^1]

Before understanding the importance of SVR in time series prediction, here are some important concepts you need to know:

- **Regression:** A supervised learning technique for predicting continuous values from a given set of inputs. The idea is to fit a curve (or line) in the feature space that contains the maximum number of data points. [Click here](https://en.wikipedia.org/wiki/Regression_analysis) for more information.
- **Support Vector Machine (SVM):** A type of supervised machine learning model used for classification, regression, and outlier detection. The model is a hyperplane in the feature space. For classification, it acts as a boundary, and for regression, it acts as the best-fit line. In SVM, a kernel function is generally used to transform the dataset into a higher-dimensional space, where it can be easily separated. [Click here](https://en.wikipedia.org/wiki/Support-vector_machine) for more information on SVMs.
- **Support Vector Regressor (SVR):** A type of SVM used to find the best-fit line (which, in the case of SVM, is a hyperplane) that contains the maximum number of data points.

### Why SVR? [^1]

In the last lesson, you learned about ARIMA, a very successful statistical linear method for forecasting time series data. However, in many cases, time series data have *non-linearity*, that cannot be captured by linear models. In such cases, the ability of SVM to account for non-linearity in regression tasks makes SVR successful in time series forecasting.

## Exercise - build an SVR model

The first few steps for data preparation are the same as those in the previous lesson on [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Open the [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) folder in this lesson and find the [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) file.[^2]

1. Run the notebook and import the necessary libraries:  [^2]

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

2. Load the data from the `/data/energy.csv` file into a Pandas dataframe and take a look:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Plot all the available energy data from January 2012 to December 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![full data](../../../../translated_images/en/full-data.a82ec9957e580e97.webp)

   Now, let's build our SVR model.

### Create training and testing datasets

Split the hourly readings by time before creating the input windows. Train on the earlier readings and test on the later ones. Shuffling the readings before the split could let the model learn from dates that were still in the future when a forecast would have been made. [^2]

1. Use November 1 through December 29, 2014, for training. Keep the final 48 hours, December 30 and 31, for testing: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Visualize the differences: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![training and testing data](../../../../translated_images/en/train-test.ead0cecbfc341921.webp)



### Prepare the data for training

Now, prepare the data for training by filtering and scaling it. Filter your dataset to include only the time periods and columns you need, and scale it so the data falls within the interval 0 to 1.

1. Filter the original dataset to include only the aforementioned time periods for each set, and include only the required 'load' column and the date: [^2]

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
   
2. Scale the training data to be in the range (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Now, scale the testing data: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Create data with time-steps [^1]

For the SVR, transform the input data into the form `[batch, timesteps]`. So, reshape the existing `train_data` and `test_data` so that there is a new dimension representing the time steps. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

For this example, we use `timesteps = 5`. So, the inputs to the model are the data for the first 4 time steps, and the output is the data for the 5th time step.

```python
timesteps=5
```

Convert the training data to a 2D tensor using nested list comprehension:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Convert the testing data to a 2D tensor:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Select inputs and outputs from the training and testing data:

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

Now it's time to implement SVR. To read more about this implementation, refer to [this documentation](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). For our implementation, we follow these steps:

  1. Define the model by calling `SVR()` and passing in the model hyperparameters: kernel, gamma, C, and epsilon
  2. Prepare the model for the training data by calling the `fit()` function
  3. Make predictions by calling the `predict()` function

Now we create an SVR model. Here we use the [RBF kernel](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), and set the hyperparameters gamma, C, and epsilon to 0.5, 10, and 0.05, respectively.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Fit the model on the training data [^1]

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

`y_train_pred` contains fitted values: predictions for the same windows the model learned from. `y_test_pred` contains 44 separate one-hour-ahead forecasts. Each uses the four preceding **observed** loads, so this is not a single 44-hour forecast.

### Evaluate your model [^1]

For evaluation, we will first scale the data back to its original scale. Then, to check performance, we will plot the original and predicted time series and print the MAPE result.

Scale the predicted and original outputs:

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

#### Check model performance on training and testing data [^1]

We extract the timestamps from the dataset to show on the x-axis of our plot. Note that we use the first ```timesteps-1``` values as input for the first output, so the output timestamps start after that.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Plot the predictions for the training data:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![training data prediction](../../../../translated_images/en/train-data-predict.3c4ef4e78553104f.webp)

Print MAPE for the training data

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Plot the predictions for the testing data

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![testing data prediction](../../../../translated_images/en/test-data-predict.8afc47ee7e52874f.webp)

Print MAPE for the testing data

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Would simply predicting the most recent load do as well? For each test window, use its fourth load to predict the fifth. Compare this baseline's MAPE with the SVR's MAPE on the same 44 test hours, using the original load units.

### Check model performance on the full dataset [^1]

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

![full data prediction](../../../../translated_images/en/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



The full-series plot helps you spot periods where the model misses changes in load. Its MAPE includes training data, so use the separate test score to judge how well the model forecast later hours.

---

## 🚀Challenge

- To try different settings, reserve the last part of the training period for validation. Fit on the earlier part and use the validation hours to choose gamma, C, and epsilon. Keep the test period for a final check after choosing your settings. [Learn more about these hyperparameters](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Try using different kernel functions for the model and analyze their performance on the dataset. You can find a helpful document [here](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Try using different values for `timesteps` the number of time steps the model looks back to make a prediction.

## [Post-lecture quiz](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Review & Self Study

This lesson introduced the application of SVR to time series forecasting. To read more about SVR, refer to [this blog](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). This [documentation on scikit-learn](https://scikit-learn.org/stable/modules/svm.html) provides a more comprehensive explanation of SVMs in general, [SVRs](https://scikit-learn.org/stable/modules/svm.html#regression) and other implementation details, such as the different [kernel functions](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) that can be used, and their parameters.

## Assignment

[A new SVR model](assignment.md)



## Credits


[^1]: The text, code, and output in this section were contributed by [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: The text, code, and output in this section were taken from [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
This document has been translated using AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). While we strive for accuracy, please be aware that automated translations may contain errors or inaccuracies. The original document in its native language should be considered the authoritative source. For critical information, professional human translation is recommended. We are not liable for any misunderstandings or misinterpretations arising from the use of this translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->