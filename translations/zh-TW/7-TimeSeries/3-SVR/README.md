# 使用支援向量迴歸進行時間序列預測

在上一課中，你學會了如何使用 ARIMA 模型進行時間序列預測。現在你將了解支援向量迴歸模型，這是一種用來預測連續資料的迴歸模型。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## 簡介

在本課中，你將了解一種使用 [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) 進行迴歸的方法，也就是 **SVR：支援向量迴歸**. 

### 時間序列中的 SVR [^1]

在了解 SVR 對時間序列預測的重要性之前，以下是你需要知道的一些重要概念：

- **迴歸:** 一種監督式學習技術，可根據給定的一組輸入預測連續值。其概念是在特徵空間中擬合一條曲線 (或直線) 使其包含最多的資料點。 [按此處](https://en.wikipedia.org/wiki/Regression_analysis) 了解更多資訊。
- **支援向量機 (SVM):** 一種用於分類、迴歸和離群值偵測的監督式機器學習模型。在特徵空間中，模型是一個超平面；在分類中，它會作為邊界，在迴歸中則會作為最佳擬合線。在 SVM 中，通常會使用核函數將資料集轉換到維度較高的空間，讓資料更容易分離。 [按此處](https://en.wikipedia.org/wiki/Support-vector_machine) 進一步了解 SVM。
- **支援向量迴歸 (SVR):** 一種 SVM，用來找出最佳擬合線 (在 SVM 中，這條線是超平面) 且其包含最多的資料點。

### 為什麼使用 SVR？ [^1]

在上一課中，你學到了 ARIMA，這是一種非常成功的統計線性方法，可用於預測時間序列資料。然而，在許多情況下，時間序列資料具有 <em>非線性</em>, 而線性模型無法表示這種特性。在這種情況下，SVM 能在迴歸任務中考量資料的非線性，因此 SVR 能有效進行時間序列預測。

## 練習 - 建立 SVR 模型

資料準備的前幾個步驟與上一課的 [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

開啟本課的 [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) 資料夾，並找到 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) 檔案。[^2]

1. 執行筆記本並匯入必要的程式庫：  [^2]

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

2. 從 `/data/energy.csv` 檔案載入資料至 Pandas 資料框，並查看資料：  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. 繪製 2012 年 1 月至 2014 年 12 月的所有可用能源資料： [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![完整資料](../../../../translated_images/zh-TW/full-data.a82ec9957e580e97.webp)

   現在，讓我們來建立 SVR 模型。

### 建立訓練集和測試集

建立輸入視窗前，先依時間順序切分每小時的讀數。使用較早的讀數進行訓練，較晚的讀數進行測試。切分前若先將讀數打亂，模型可能會從預測時尚未發生的日期中學習。 [^2]

1. 使用 2014 年 11 月 1 日至 12 月 29 日的資料進行訓練。將最後 48 小時，也就是 12 月 30 日和 31 日，保留作為測試資料： [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. 將差異視覺化： [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![訓練與測試資料](../../../../translated_images/zh-TW/train-test.ead0cecbfc341921.webp)



### 準備訓練資料

現在，你需要透過篩選及縮放資料來準備訓練資料。篩選資料集，只保留所需的時間區段和欄位；並縮放資料，確保資料映射至 0 到 1 的範圍。

1. 篩選原始資料集，只保留上述各資料集所需的時間區段，以及必要的「load」欄位和日期： [^2]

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
   
2. 將訓練資料縮放至範圍 (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. 現在，縮放測試資料： [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### 建立含時間步長的資料 [^1]

對於 SVR，你需要將輸入資料轉換為以下形式 `[batch, timesteps]`。因此，你要重新塑形現有的 `train_data` 和 `test_data` ，使其新增一個代表時間步長的維度。 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

在此範例中，我們使用 `timesteps = 5`。因此，模型的輸入是前 4 個時間步長的資料，輸出則是第 5 個時間步長的資料。

```python
timesteps=5
```

使用巢狀清單推導式將訓練資料轉換為 2D 張量：

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

將測試資料轉換為 2D 張量：

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 從訓練和測試資料中選取輸入與輸出：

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

### 實作 SVR [^1]

現在，是時候實作 SVR 了。若要進一步了解這項實作，請參閱 [這份文件](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)。在實作中，我們按照以下步驟進行：

  1. 呼叫 `SVR()` 並傳入模型超參數：kernel、gamma、c 和 epsilon，以定義模型
  2. 呼叫 `fit()` 函式，準備模型以使用訓練資料進行訓練
  3. 呼叫 `predict()` 函式進行預測

現在我們建立 SVR 模型。此處使用 [RBF 核函數](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)，並將超參數 gamma、C 和 epsilon 分別設為 0.5、10 和 0.05。

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### 使用訓練資料擬合模型 [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### 進行模型預測 [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` 包含擬合值：模型曾用來學習的相同視窗之預測結果。 `y_test_pred` 包含 44 個獨立的提前一小時預測。每個預測都使用前四個 <strong>觀測到的</strong> 負載值，因此這不是單一的 44 小時預測。

### 評估模型 [^1]

評估時，我們會先將資料縮放回原始尺度。接著，為了檢查模型效能，我們會繪製原始與預測時間序列圖，並輸出 MAPE 結果。

將預測值和原始輸出縮放回原始尺度：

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

#### 檢查模型在訓練和測試資料上的效能 [^1]

我們從資料集中擷取時間戳記，並將其顯示在圖表的 x 軸上。請注意，我們使用前 ```timesteps-1``` 個值作為第一個輸出的輸入，因此輸出的時間戳記會從這之後開始。

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

繪製訓練資料的預測結果：

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![訓練資料預測](../../../../translated_images/zh-TW/train-data-predict.3c4ef4e78553104f.webp)

輸出訓練資料的 MAPE

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

繪製測試資料的預測結果

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![測試資料預測](../../../../translated_images/zh-TW/test-data-predict.8afc47ee7e52874f.webp)

輸出測試資料的 MAPE

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

只預測最近的負載值，效果會不會一樣好？對每個測試視窗，使用第四個負載值預測第五個。使用原始負載單位，比較此基準方法與 SVR 在相同 44 個測試小時上的 MAPE。

### 檢查模型在完整資料集上的效能 [^1]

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

![完整資料預測](../../../../translated_images/zh-TW/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



完整時間序列圖有助於你找出模型未能掌握負載變化的時段。其 MAPE 包含訓練資料，因此請使用獨立的測試分數來判斷模型預測後續時數的效果。

---

## 🚀挑戰

- 若要嘗試不同設定，請將訓練期間的最後一部分保留作為驗證集。使用較早的資料進行擬合，再利用驗證時數選擇 gamma、C 和 epsilon。選定設定後，保留測試期間作為最後的評估。 [進一步了解這些超參數](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- 嘗試為模型使用不同的核函數，並分析它們在資料集上的效能。你可以在 [這裡](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- 嘗試為模型使用不同的 `timesteps` 數值，設定模型回看多少資料來進行預測。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## 複習與自學

本課介紹了 SVR 在時間序列預測中的應用。若要進一步了解 SVR，請參閱 [這篇部落格文章](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)。這份 [scikit-learn 文件](https://scikit-learn.org/stable/modules/svm.html) 更完整地說明了 SVM 的一般概念、 [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) 以及其他實作細節，例如不同的 [核函數](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) 及其可用參數。

## 作業

[新的 SVR 模型](assignment.md)



## 致謝


[^1]: 本節的文字、程式碼和輸出由以下人員提供： [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: 本節的文字、程式碼和輸出取自 [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->