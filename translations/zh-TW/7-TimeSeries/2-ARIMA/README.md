# 使用 ARIMA 進行時間序列預測

在上一堂課中，你稍微了解了時間序列預測，並載入了一個資料集，呈現一段時間內電力負載的波動。

[![ARIMA 簡介](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 點擊上方圖片觀看影片：ARIMA 模型簡介。範例使用 R 完成，但這些概念具有普遍性。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## 簡介

在這堂課中，你將了解一種使用 [ARIMA： <em>自</em>我<em>迴</em>歸 <em>整</em>合 <em>移</em>動 <em>平</em>均](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)來建立模型的特定方法。ARIMA 模型特別適合用來擬合呈現 [非定態](https://wikipedia.org/wiki/Stationary_process).

## 一般概念

若要使用 ARIMA，你需要先了解一些概念：

- 🎓 <strong>定態性</strong>. 從統計學的角度來看，定態性是指資料的分布不會因時間位移而改變。非定態資料則會因趨勢而波動，必須先轉換才能進行分析。例如，季節性可能會造成資料波動，而這種波動可透過「季節差分」程序消除。

- 🎓 **[差分](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. 同樣從統計學的角度來看，差分是指透過移除非固定趨勢，將非定態資料轉換為定態資料的過程。「差分會消除時間序列水準的變化，去除趨勢與季節性，進而穩定時間序列的平均值。」 [Shixiong 等人的論文](https://arxiv.org/abs/1904.07632)

## 時間序列中的 ARIMA

讓我們拆解 ARIMA 的各個部分，以便更了解它如何協助我們建立時間序列模型，並據此進行預測。

- **AR－自迴歸**. 顧名思義，自迴歸模型會回頭查看過去的資料值並進行分析，進而做出假設。這些過去的值稱為「落後值」。例如，資料呈現每月鉛筆銷售量時，每個月的銷售總額都會被視為資料集中的「演變變數」。此模型的建立方式是，將「關注的演變變數迴歸至其自身的落後 (也就是先前的) 值。」 [維基百科](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I－整合**. 與類似的「ARMA」模型不同，ARIMA 中的「I」指的是它的 *[整合](https://wikipedia.org/wiki/Order_of_integration)* 部分。套用差分步驟以消除非定態性後，資料就會成為「整合」資料。

- **MA－移動平均**. 此模型的 [移動平均](https://wikipedia.org/wiki/Moving-average_model) 部分，是指透過觀察落後值的目前值與過去值來決定輸出變數。

簡而言之，ARIMA 用來讓模型盡可能貼合具有特殊形式的時間序列資料。

## 練習－建立 ARIMA 模型

開啟本課程中的 [_/工作_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) 資料夾，並找到 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) 檔案。

1. 執行筆記本以載入 `statsmodels` Python 程式庫；建立 ARIMA 模型時會用到它。

1. 載入必要的程式庫

1. 接著再載入幾個有助於繪製資料圖表的程式庫：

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

1. 從 `/data/energy.csv` 檔案載入資料至 Pandas 資料框，並查看資料：

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. 繪製 2012 年 1 月至 2014 年 12 月所有可用的能源資料。應該不會有意外，因為我們在上一堂課已看過這些資料：

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    現在來建立模型!

### 建立訓練集與測試集

依時間切分每小時的讀數，不要打亂順序。先用較早的讀數進行訓練，再以較晚的讀數檢查預測；這些較晚的讀數在當時做出預測時尚不可用。

1. 使用 2014 年 11 月 1 日至 12 月 29 日的資料進行訓練。保留最後 48 小時，也就是 12 月 30 日與 31 日，作為測試資料：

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

    ![訓練與測試資料](../../../../translated_images/zh-TW/train-test.8928d14e5b91fc94.webp)

### 準備訓練資料

現在，你需要透過篩選與縮放來準備訓練資料。篩選資料集，只保留所需的時間範圍與欄位；並縮放資料，確保資料映射到 0 到 1 的區間。

1. 篩選原始資料集，讓每個集合只包含上述時間範圍，並僅保留所需的「load」欄位與日期：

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

1. 將原始資料與縮放後的資料視覺化比較：

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![原始資料](../../../../translated_images/zh-TW/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/zh-TW/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. 縮放資料校準完成後，就可以縮放測試資料：

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### 實作 ARIMA

現在要實作 ARIMA 了! 接下來會使用先前安裝的 `statsmodels` 程式庫。

接下來請依序完成幾個步驟

   1. 呼叫 `SARIMAX()` 並傳入模型參數：p、d、q，以及 P、D、Q。
   2. 呼叫 fit() 函式，讓模型使用訓練資料進行擬合。
   3. 呼叫 `forecast()` 函式進行預測，並指定步數 (要預測的 `horizon`) 。

> 🎓 這些參數各代表什麼？在 ARIMA 模型中，有 3 個參數用於協助模型處理時間序列的主要特性：季節性、趨勢與雜訊。這些參數如下：

`p`：與模型的自迴歸部分相關的參數，用來納入 <em>過去的</em> 值。
`d`：與模型的整合部分相關的參數，會影響 <em>差分</em> (🎓 還記得差分嗎 👆？) 時間序列時所套用的次數。
`q`：與模型的移動平均部分相關的參數。

> 注意：如果資料具有季節性（本例就是如此），我們會使用季節性 ARIMA 模型 (SARIMA)。此時需要使用另一組參數： `P`, `D`和 `Q` 用來描述與 `p`, `d`和 `q`相同的關聯性，但對應的是模型中的季節性成分。

1. 先設定你想要的預測範圍。試試 3 小時：

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    要為 ARIMA 模型選出最佳參數值可能不容易，因為這有些主觀，也很耗時。你可以考慮使用 `auto_arima()` 中的函式 [`pyramid` 程式庫](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. 現在先手動嘗試一些設定，找出合適的模型。

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    系統會列印結果表格。

你已建立第一個模型! 現在需要找出評估模型的方法。

### 評估模型

上方的摘要描述模型對訓練資料的擬合結果。若要了解模型預測後續時段的效果，請使用 <strong>逐步向前評估</strong>. 下方的迴圈會使用最近 720 筆每小時讀數擬合模型，並在尚未看到接下來三小時的負載值之前，先預測這三小時。

每次預測後，只加入第一筆新觀測到的負載值，並移除最舊的一筆讀數。下一次預測從一小時後開始，而不是三小時後。這樣能讓訓練視窗維持相同大小，不過每一步都重新擬合模型需要時間。

1. 首先，為每個 HORIZON 步驟建立一個測試資料點。

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | 負載 | 負載+1 | 負載+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. 使用這種滑動視窗方法，在與測試資料長度相同的迴圈中，對測試資料進行預測：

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

    你可以觀察訓練過程：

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
    |     |            | 時間戳記 | 小時   | 預測值 | 實際值   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### 檢查模型準確度

使用平均絕對百分比誤差來檢查模型的準確度 (MAPE) 並計算所有預測值的誤差。

> **🧮 數學公式說明**
>
> ![MAPE](../../../../translated_images/zh-TW/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) 用來以比率表示預測準確度，定義如上方公式所示。實際值<sub>t</sub> 與預測值<sub>t</sub> 之間的差異除以實際值<sub>t</sub>。「計算時，會將每個預測時間點的絕對值加總，再除以擬合點的數量 n。」 [維基百科](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. 將公式寫成程式碼：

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

1. 列印多步預測的 MAPE：

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE 越低越好。作為基準，可以在每次預測的三小時內，都使用最後觀測到的負載值來預測。逐一比較每個預測範圍中，這種基準預測與模型在相同測試時段的誤差。

1. 不過一如往常，透過圖表更容易看出這類準確度指標的意義，所以讓我們把結果繪製出來：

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

    ![時間序列模型](../../../../translated_images/zh-TW/accuracy.2c47fe1bf15f44b3.webp)

預測在哪些地方貼近負載，在哪些地方錯過了高峰？

---

## 🚀挑戰

深入探討測試時間序列模型準確度的方法。本課程介紹了 MAPE，但你還能使用哪些其他方法？請研究並加以註記。你可以在此找到一份實用文件 [此處](https://otexts.com/fpp2/accuracy.html)

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## 複習與自學

本課程僅介紹使用 ARIMA 進行時間序列預測的基礎。請花些時間深入探索 [此儲存庫](https://microsoft.github.io/forecasting/) 及其各種模型類型，了解建立時間序列模型的其他方法。

## 作業

[一個新的 ARIMA 模型](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->