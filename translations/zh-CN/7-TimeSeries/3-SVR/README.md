# 使用支持向量回归器进行时间序列预测

在上一课中，你学习了如何使用 ARIMA 模型进行时间序列预测。现在，你将了解支持向量回归器模型，这是一种用于预测连续数据的回归模型。

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## 简介

在本课中，你将了解一种使用 [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) 进行回归建模的具体方法，即 **SVR：支持向量回归器**. 

### 时间序列中的 SVR [^1]

在了解 SVR 对时间序列预测的重要性之前，先来了解一些需要掌握的重要概念：

- **回归:** 一种监督学习技术，用于根据给定的一组输入预测连续值。其思路是在特征空间中拟合一条曲线 (或直线) ，使尽可能多的数据点落在其上。 [点击此处](https://en.wikipedia.org/wiki/Regression_analysis) 了解更多信息。
- **支持向量机 (SVM):** 一种用于分类、回归和异常值检测的监督式机器学习模型。该模型在特征空间中表现为一个超平面；在分类中，它充当边界，在回归中，它充当最佳拟合线。在 SVM 中，通常使用核函数将数据集转换到维度更高的空间，以便更容易地将数据分开。 [点击此处](https://en.wikipedia.org/wiki/Support-vector_machine) 了解有关 SVM 的更多信息。
- **支持向量回归器 (SVR):** 一种 SVM，用于找出最佳拟合线 (在 SVM 中，该线是一个超平面) ，其上包含尽可能多的数据点。

### 为什么使用 SVR？ [^1]

在上一课中，你学习了 ARIMA，这是一种非常成功的统计线性方法，可用于预测时间序列数据。然而，在许多情况下，时间序列数据具有 <em>非线性</em>, 特征，无法用线性模型表示。在这种情况下，SVM 能够在回归任务中考虑数据的非线性，因此 SVR 可用于成功预测时间序列。

## 练习 - 构建 SVR 模型

数据准备的前几个步骤与上一课中的 [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

打开本课中的 [_/工作_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) 文件夹，然后找到 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) 文件。[^2]

1. 运行笔记本并导入所需的库：  [^2]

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

2. 从 `/data/energy.csv` 文件中加载数据，将其放入 Pandas DataFrame 中并查看：  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. 绘制 2012 年 1 月至 2014 年 12 月的所有可用能耗数据： [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![完整数据](../../../../translated_images/zh-CN/full-data.a82ec9957e580e97.webp)

   现在，让我们构建 SVR 模型。

### 创建训练集和测试集

在创建输入窗口之前，按时间顺序拆分每小时读数。使用较早的读数进行训练，较晚的读数用于测试。如果在拆分前打乱读数，模型可能会从预测时尚未发生的日期中学习。 [^2]

1. 使用 2014 年 11 月 1 日至 12 月 29 日的数据进行训练。将最后 48 小时，即 12 月 30 日和 31 日，留作测试： [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. 可视化差异： [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![训练数据和测试数据](../../../../translated_images/zh-CN/train-test.ead0cecbfc341921.webp)



### 为训练准备数据

现在，你需要通过筛选和缩放数据来为训练做准备。筛选数据集，只保留所需的时间段和列；缩放数据则可确保数据映射到 0 到 1 的区间。

1. 筛选原始数据集，每个数据集仅保留上述时间段，并且只包含所需的“load”列和日期： [^2]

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
   
2. 将训练数据缩放到 (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. 现在，缩放测试数据： [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### 创建时间步数据 [^1]

对于 SVR，你需要将输入数据转换为以下形式： `[batch, timesteps]`。因此，你需要对现有的 `train_data` 和 `test_data` 进行重塑，使其具有一个表示时间步的新维度。 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

在此示例中，我们取 `timesteps = 5`。因此，模型的输入是前 4 个时间步的数据，输出则是第 5 个时间步的数据。

```python
timesteps=5
```

使用嵌套列表推导式将训练数据转换为二维张量：

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

将测试数据转换为二维张量：

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 从训练数据和测试数据中选取输入和输出：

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

### 实现 SVR [^1]

现在该实现 SVR 了。若要进一步了解此实现，可以参考 [此文档](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)。在实现中，我们按以下步骤操作：

  1. 调用 `SVR()` 并传入模型超参数：kernel、gamma、c 和 epsilon，以定义模型
  2. 调用 `fit()` 函数，为训练数据准备模型
  3. 调用 `predict()` 函数进行预测

现在我们创建一个 SVR 模型。这里使用 [RBF 核](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)，并将超参数 gamma、C 和 epsilon 分别设为 0.5、10 和 0.05。

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### 使用训练数据拟合模型 [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### 进行模型预测 [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` 包含拟合值：模型从相同数据窗口中学习后得出的预测值。 `y_test_pred` 包含 44 个独立的、提前一小时的预测。每次预测都使用前四个 <strong>观测到的</strong> 负荷值，因此这并不是一次性预测未来 44 小时。

### 评估模型 [^1]

评估时，我们先将数据缩放回原始尺度。然后，为了检查模型性能，我们会绘制原始时间序列和预测时间序列，并打印 MAPE 结果。

将预测输出和原始输出缩放回原始尺度：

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

#### 检查模型在训练数据和测试数据上的表现 [^1]

我们从数据集中提取时间戳，以显示在图表的 x 轴上。注意，我们将前 ```timesteps-1``` 个值作为第一个输出的输入，因此输出的时间戳将从这之后开始。

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

绘制训练数据的预测结果：

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![训练数据预测结果](../../../../translated_images/zh-CN/train-data-predict.3c4ef4e78553104f.webp)

打印训练数据的 MAPE

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

绘制测试数据的预测结果

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![测试数据预测结果](../../../../translated_images/zh-CN/test-data-predict.8afc47ee7e52874f.webp)

打印测试数据的 MAPE

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

仅预测最近的负荷值，效果会不会一样好？对于每个测试窗口，使用第四个负荷值预测第五个。使用原始负荷单位，将此基线模型的 MAPE 与 SVR 在相同 44 个测试小时上的 MAPE 进行比较。

### 检查模型在完整数据集上的表现 [^1]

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

![完整数据预测结果](../../../../translated_images/zh-CN/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



完整时间序列图有助于你发现模型未能捕捉负荷变化的时段。其 MAPE 包含训练数据，因此请使用单独的测试分数来判断模型对后续时段的预测效果。

---

## 🚀挑战

- 若要尝试不同的设置，请将训练期的最后一部分留作验证集。在较早的部分上拟合模型，并使用验证时段来选择 gamma、C 和 epsilon。选定设置后，再使用测试期进行最终检查。 [了解有关这些超参数的更多信息](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- 尝试为模型使用不同的核函数，并分析它们在数据集上的表现。这里有一份有用的文档： [此处](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- 尝试为模型使用不同的 `timesteps` 取值，以调整模型用于预测时回看的时间步数。

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## 回顾与自主学习

本课介绍了 SVR 在时间序列预测中的应用。若要进一步了解 SVR，可以参考 [这篇博客](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)。这份 [scikit-learn 文档](https://scikit-learn.org/stable/modules/svm.html) 对 SVM 作了更全面的说明， [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) 以及其他实现细节，例如不同的 [核函数](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) 及其可用参数。

## 作业

[新的 SVR 模型](assignment.md)



## 致谢


[^1]: 本节的文本、代码和输出由以下人员贡献： [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: 本节的文本、代码和输出摘自 [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->