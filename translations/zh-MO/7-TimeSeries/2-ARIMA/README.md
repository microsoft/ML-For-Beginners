# 使用 ARIMA 進行時間序列預測

在上一課中，你初步認識了時間序列預測，並載入了一個顯示某段時間內電力負載波動的資料集。

[![ARIMA 簡介](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 按一下上方的圖片觀看影片：ARIMA 模型簡介。例子使用 R 編寫，但其概念適用於各種情況。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## 簡介

在本課中，你將了解一種使用以下方法建立模型的特定方式： [ARIMA： *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)。ARIMA 模型尤其適合擬合呈現 [非平穩性](https://wikipedia.org/wiki/Stationary_process).

## 基本概念

要使用 ARIMA，你需要了解以下一些概念：

- 🎓 <strong>平穩性</strong>. 從統計學角度而言，平穩性是指資料的分佈不會因時間上的平移而改變。因此，非平穩資料會因趨勢而出現波動，必須經過轉換才能進行分析。舉例來說，季節性可能會令資料出現波動，而「季節性差分」程序可以消除這種波動。

- 🎓 **[差分](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. 同樣從統計學角度而言，差分是指透過移除非恆定趨勢，將非平穩資料轉換為平穩資料的過程。「差分會消除時間序列水平的變化，去除趨勢和季節性，從而穩定時間序列的平均值。」 [Shixiong 等人的論文](https://arxiv.org/abs/1904.07632)

## 時間序列中的 ARIMA

讓我們拆解 ARIMA 的各個部分，更深入了解它如何協助我們為時間序列建模及作出預測。

- **AR——自迴歸（AutoRegressive）**. 顧名思義，自迴歸模型會回溯過去，分析資料中的先前數值，並據此作出假設。這些先前數值稱為「滯後值」。例如，某組資料顯示每月鉛筆銷量。每月的銷售總額都會被視為資料集中的「演變變數」。此模型會以「感興趣的演變變數對其自身的滯後 (即先前的) 數值進行回歸」的方式建立。 [維基百科](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I——整合（Integrated）**. 與類似的「ARMA」模型不同，ARIMA 中的「I」指的是其 *[整合](https://wikipedia.org/wiki/Order_of_integration)* 部分。當套用差分步驟以消除非平穩性時，資料便會被「整合」。

- **MA——移動平均（Moving Average）**. 此模型的 [移動平均](https://wikipedia.org/wiki/Moving-average_model) 部分，是指透過觀察滯後值的當前值及過去值來確定輸出變數。

總括而言：ARIMA 用於盡可能貼合時間序列資料的特殊形式，建立模型。

## 練習——建立 ARIMA 模型

開啟本課的 [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) 資料夾，並找到 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) 檔案。

1. 執行筆記本以載入 `statsmodels` Python 程式庫；建立 ARIMA 模型時會用到它。

1. 載入所需的程式庫

1. 接着，再載入幾個有助於繪製資料圖表的程式庫：

    ```python
    import os
    import warnings
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import datetime as dt
    import math

    from pandas.plotting import autocorrelation_plot
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.preprocessing import MinMaxScaler
    from common.utils import load_data, mape
    from IPython.display import Image

    %matplotlib inline
    pd.options.display.float_format = '{:,.2f}'.format
    np.set_printoptions(precision=2)
    warnings.filterwarnings("ignore") # specify to ignore warning messages
    ```

1. 從 `/data/energy.csv` 檔案載入資料至 Pandas dataframe，並查看資料：

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. 繪製 2012 年 1 月至 2014 年 12 月期間所有可用能源資料的圖表。結果應不會令人意外，因為我們在上一課已看過這些資料：

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    現在，讓我們建立模型!

### 建立訓練集和測試集

按時間拆分每小時讀數，不要打亂資料。先使用較早的讀數進行訓練，再以較後期的資料檢查預測結果；作出每次預測時，這些較後期的資料尚未可用。

1. 使用 2014 年 11 月 1 日至 12 月 29 日的資料進行訓練。保留最後 48 小時，即 12 月 30 日和 31 日的資料作測試：

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. 將差異視覺化：

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![訓練和測試資料](../../../../translated_images/zh-MO/train-test.8928d14e5b91fc94.webp)

### 準備訓練資料

現在，你需要透過篩選和縮放資料來準備訓練資料。篩選資料集，只保留所需的時段和欄位；並縮放資料，確保資料映射至 0 至 1 的範圍。

1. 篩選原始資料集，只保留上述各資料集所需的時段，以及所需的「load」欄和日期：

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    你可以查看資料的形狀：

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. 將資料縮放至 (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. 範圍內：

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![將原始資料與縮放後的資料視覺化比較：](../../../../translated_images/zh-MO/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/zh-MO/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. 現在已完成縮放資料的校準，可以縮放測試資料：

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### 實作 ARIMA

現在開始實作 ARIMA! 接下來，你會使用之前安裝的 `statsmodels` 程式庫。

現在需要按以下幾個步驟操作

   1. 呼叫 `SARIMAX()` 來定義模型，並傳入模型參數：p、d 和 q 參數，以及 P、D 和 Q 參數。
   2. 呼叫 fit() 函數，為訓練資料擬合模型。
   3. 呼叫 `forecast()` 函數作出預測，並指定步數 (即要預測的 `horizon`) 。

> 🎓 這些參數有甚麼作用？ARIMA 模型使用 3 個參數來協助模擬時間序列的主要特徵：季節性、趨勢和雜訊。這些參數如下：

`p`：與模型的自迴歸部分相關的參數，會納入 <em>過去的</em> 數值。
`d`：與模型的整合部分相關的參數，會影響要執行的 <em>差分</em> (🎓 還記得差分嗎👆？) 次數。
`q`：與模型的移動平均部分相關的參數。

> 注意：如果資料具有季節性——本例正是如此——我們會使用季節性 ARIMA 模型 (SARIMA)。此時需要使用另一組參數： `P`, `D`，以及 `Q` ，它們描述的關聯與 `p`, `d`，以及 `q`相同，但對應於模型中的季節性部分。

1. 先設定你想要的預測範圍值。試試 3 小時：

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    為 ARIMA 模型選出最佳參數值可能頗具挑戰，因為這多少帶有主觀性，而且很耗時。你可以考慮使用 `auto_arima()` 函數，來自 [`pyramid` 程式庫](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. 目前，試試手動選取一些值，找出合適的模型。

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    系統會輸出結果表格。

你已建立第一個模型! 現在需要找出評估模型的方法。

### 評估模型

以上摘要說明了模型對訓練資料的擬合情況。要了解模型對較後時段的預測效果，請使用 <strong>逐步向前評估</strong>. 以下迴圈會使用最近 720 個小時的讀數擬合模型，並在取得接下來三小時的負載資料前，先預測這三小時的負載。

每次預測後，只加入最新觀察到的第一個負載值，並移除最舊的讀數。下一次預測會從一小時後開始，而不是三小時後。這樣可保持訓練視窗大小不變，但每一步都重新擬合模型需要時間。

1. 首先，為每個 HORIZON 步驟建立一個測試資料點。

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | load | load+1 | load+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. 使用這種滑動視窗方法，在一個與測試資料長度相同的迴圈中，對測試資料作出預測：

    ```python
    %%time
    training_window = 720 # dedicate 30 days (720 hours) for training

    train_ts = train['load']
    test_ts = test_shifted

    history = [x for x in train_ts]
    history = history[(-training_window):]

    predictions = list()

    order = (2, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    for t in range(test_ts.shape[0]):
        model = SARIMAX(endog=history, order=order, seasonal_order=seasonal_order)
        model_fit = model.fit()
        yhat = model_fit.forecast(steps = HORIZON)
        predictions.append(yhat)
        obs = list(test_ts.iloc[t])
        # move the training window
        history.append(obs[0])
        history.pop(0)
        print(test_ts.index[t])
        print(t+1, ': predicted =', yhat, 'expected =', obs)
    ```

    你可以查看訓練過程：

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. 比較預測值與實際負載：

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    輸出
    |     |            | timestamp | h   | prediction | actual   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### 檢查模型準確度

使用平均絕對百分比誤差檢查模型的準確度 (MAPE) ，並計算所有預測的整體結果。

> **🧮 看看數學原理**
>
> ![MAPE](../../../../translated_images/zh-MO/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) 用作以比率表示預測準確度，其定義如上式所示。實際值<sub>t</sub> 與預測值<sub>t</sub> 之間的差異除以實際值<sub>t</sub>。「這項計算所得的絕對值會對每個預測時間點求和，再除以擬合點數目 n。」 [維基百科](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. 以程式碼表示方程式：

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. 計算單一步驟的 MAPE：

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    單步預測 MAPE：0.5570581332313952 %

1. 輸出多步預測的 MAPE：

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE 越低越好。作為基準，可以在每次預測的三小時內，都預測為最後觀察到的負載值。逐個預測範圍比較其誤差與模型在相同測試時段的誤差。

1. 不過，一如既往，透過圖表更容易查看這類準確度指標，因此讓我們繪製圖表：

    ```python
    if(HORIZON == 1):
        ## Plotting single step forecast
        eval_df.plot(x='timestamp', y=['actual', 'prediction'], style=['r', 'b'], figsize=(15, 8))

    else:
        ## Plotting multi step forecast
        plot_df = eval_df[(eval_df.h=='t+1')][['timestamp', 'actual']]
        for t in range(1, HORIZON+1):
            plot_df['t+'+str(t)] = eval_df[(eval_df.h=='t+'+str(t))]['prediction'].values

        fig = plt.figure(figsize=(15, 8))
        ax = fig.add_subplot(111)
        ax.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![時間序列模型](../../../../translated_images/zh-MO/accuracy.2c47fe1bf15f44b3.webp)

預測在哪些時段貼近負載變化，又在哪些時段未能捕捉到峰值？

---

## 🚀挑戰

深入研究測試時間序列模型準確度的方法。本課介紹了 MAPE，但還有沒有其他可用的方法？請搜尋相關資料並作註釋。你可以參考 [這裡](https://otexts.com/fpp2/accuracy.html)

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## 複習與自學

本課只涉及 ARIMA 時間序列預測的基本內容。花些時間深入了解，探索 [此儲存庫](https://microsoft.github.io/forecasting/) 及其各種模型類型，了解構建時間序列模型的其他方法。

## 作業

[一個新的 ARIMA 模型](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->