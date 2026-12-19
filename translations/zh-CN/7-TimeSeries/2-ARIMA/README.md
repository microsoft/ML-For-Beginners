# 使用 ARIMA 进行时间序列预测

在上一课中，你了解了一些时间序列预测知识，并加载了一个展示一段时间内电力负荷波动的数据集。

[![ARIMA 简介](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 点击上方图片观看视频：ARIMA 模型简介。示例使用 R 完成，但这些概念具有普遍适用性。

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## 简介

在本课中，你将了解一种使用 [ARIMA： <em>自</em>回归<em>差</em>分 <em>移</em>动 <em>平</em>均 *（*）](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)的特定建模方法。ARIMA 模型尤其适合拟合呈现 [非平稳性](https://wikipedia.org/wiki/Stationary_process).

## 一般概念

要使用 ARIMA，你需要了解一些概念：

- 🎓 <strong>平稳性</strong>. 从统计学角度看，平稳性指数据的分布在时间平移后不会发生变化。因此，非平稳数据会因趋势而出现波动，必须经过转换才能进行分析。例如，季节性会导致数据波动，可以通过“季节差分”过程消除。

- 🎓 **[差分](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. 同样从统计学角度看，差分是通过去除非平稳数据中不恒定的趋势，将其转换为平稳数据的过程。“差分会消除时间序列水平的变化，从而消除趋势和季节性，进而稳定时间序列的均值。” [Shixiong 等人的论文](https://arxiv.org/abs/1904.07632)

## 时间序列中的 ARIMA

让我们拆解 ARIMA 的各个部分，更好地理解它如何帮助我们为时间序列建模并据此进行预测。

- **AR——自回归（AutoRegressive）**. 顾名思义，自回归模型会“回看”过去，分析数据中的先前值并据此做出假设。这些先前值称为“滞后值”。例如，某组数据展示了每月的铅笔销量。每个月的总销量都可视为数据集中的一个“演变变量”。该模型的构建方式是：“将感兴趣的演变变量对其自身的滞后 (即先前的) 值进行回归。” [维基百科](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I——差分（Integrated）**. 与类似的“ARMA”模型不同，ARIMA 中的“I”指的是其 *[差分](https://wikipedia.org/wiki/Order_of_integration)* 部分。对数据应用差分步骤以消除非平稳性后，数据便是“差分化”的。

- **MA——移动平均（Moving Average）**. 该模型的 [移动平均](https://wikipedia.org/wiki/Moving-average_model) 部分指的是通过观察滞后值的当前值和过去值来确定输出变量。

总之，ARIMA 用于尽可能贴合时间序列数据的特殊形式来建立模型。

## 练习——构建 ARIMA 模型

打开本课的 [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) 文件夹，并找到 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) 文件。

1. 运行笔记本以加载 `statsmodels` Python 库；使用 ARIMA 模型时需要它。

1. 加载所需的库

1. 现在，再加载几个用于绘制数据图表的库：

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

1. 从 `/data/energy.csv` 文件加载数据，将其放入 Pandas dataframe 中并查看：

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. 绘制 2012 年 1 月至 2014 年 12 月的所有可用能源数据。应该不会有意外，因为我们在上一课中已经看过这些数据：

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    现在，让我们构建一个模型!

### 创建训练集和测试集

按时间拆分每小时读数，不要打乱顺序。用较早的读数进行训练，然后将预测结果与之后的读数进行比较；在进行每次预测时，这些之后的读数尚不可用。

1. 使用 2014 年 11 月 1 日至 12 月 29 日的数据进行训练。将最后 48 小时，即 12 月 30 日和 31 日，留作测试：

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. 可视化差异：

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![训练数据和测试数据](../../../../translated_images/zh-CN/train-test.8928d14e5b91fc94.webp)

### 准备训练数据

现在，你需要通过筛选和缩放来准备训练数据。筛选数据集，仅保留所需的时间段和列；缩放数据则可确保数据映射到 0 到 1 的区间。

1. 筛选原始数据集，使每个集合仅包含上述时间段，并且只包含所需的“load”列和日期：

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    可以查看数据的形状：

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. 将数据缩放到以下范围 (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. 可视化原始数据与缩放后的数据：

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![原始数据](../../../../translated_images/zh-CN/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/zh-CN/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. 现在，你已经校准了缩放后的数据，可以缩放测试数据了：

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### 实现 ARIMA

现在开始实现 ARIMA! 接下来，你将使用之前安装的 `statsmodels` 库。

现在需要按以下几个步骤操作

   1. 通过调用 `SARIMAX()` 来定义模型，并传入模型参数：p、d 和 q 参数，以及 P、D 和 Q 参数。
   2. 调用 fit() 函数，为训练数据准备模型。
   3. 调用 `forecast()` 函数进行预测，并指定预测步数 (，即 `horizon`) 需要预测的时间步数。

> 🎓 这些参数分别有什么作用？ARIMA 模型使用 3 个参数来帮助建模时间序列的主要特征：季节性、趋势和噪声。这些参数是：

`p`：与模型自回归部分相关的参数，该部分会纳入 <em>过去的</em> 值。
`d`：与模型差分部分相关的参数，它会影响需要进行的 <em>差分</em> (🎓 还记得差分吗 👆？) 次数。
`q`：与模型移动平均部分相关的参数。

> 注意：如果数据具有季节性——本例就是如此——我们会使用季节性 ARIMA 模型 (SARIMA)。在这种情况下，你还需要使用另一组参数： `P`, `D`，以及 `Q` 它们描述的关系与 `p`, `d`，以及 `q`相同，但对应的是模型的季节性组成部分。

1. 首先设置你希望的预测时域值。试试 3 小时：

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    为 ARIMA 模型的参数选择最佳值可能很有挑战性，因为这在一定程度上带有主观性，而且耗时。你可以考虑使用 `auto_arima()` 中的函数 [`pyramid` 库](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. 现在先手动选择一些值，找到一个合适的模型。

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    系统会打印出结果表。

你已经构建了第一个模型! 现在需要找到评估模型的方法。

### 评估模型

上面的摘要描述了对训练数据的拟合情况。若要了解模型对之后时段的预测效果，可以使用 <strong>滚动预测评估</strong>. 下面的循环会使用最近 720 个小时的读数拟合模型，并在尚未看到接下来三小时的负荷数据前，对这三小时进行预测。

每次预测后，只添加刚观察到的第一个负荷值，并删除最早的读数。下一次预测从一小时后开始，而不是三小时后。这样可以保持训练窗口大小不变，不过每一步都重新拟合模型会比较耗时。

1. 首先，为每个 HORIZON 步创建一个测试数据点。

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | 负荷 | 负荷+1 | 负荷+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. 使用这种滑动窗口方法，在一个长度与测试数据相同的循环中，对测试数据进行预测：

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

    你可以观察训练过程：

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. 将预测结果与实际负荷进行比较：

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    输出
    |     |            | 时间戳 | h   | 预测值 | 实际值   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### 检查模型准确度

通过测试模型的平均绝对百分比误差 (MAPE) 来检查模型对所有预测的准确度。

> **🧮 给我看看公式**
>
> ![MAPE](../../../../translated_images/zh-CN/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) 用于表示预测准确度，是一个由上方公式定义的比率。实际值<sub>t</sub> 与预测值<sub>t</sub> 之间的差除以实际值<sub>t</sub>。“将每个预测时间点的计算结果取绝对值后求和，再除以拟合点数 n。” [维基百科](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. 将公式写成代码：

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. 计算单步 MAPE：

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    单步预测 MAPE：0.5570581332313952 %

1. 打印多步预测的 MAPE：

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE 越低越好。作为基准，可以尝试将每次预测时最近观测到的负荷值作为接下来三小时的预测值。针对相同的测试时段，逐个预测时域比较其误差与模型误差。

1. 不过，一如既往，这类准确度指标通过图表更容易看懂，所以让我们把它绘制出来：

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

    ![时间序列模型](../../../../translated_images/zh-CN/accuracy.2c47fe1bf15f44b3.webp)

预测在哪些地方紧跟负荷变化，又在哪些地方漏掉了峰值？

---

## 🚀挑战

深入研究测试时间序列模型准确度的方法。本课介绍了 MAPE，但还有其他可用的方法吗？请研究并为它们添加注释。你可以在这里找到一份有帮助的文档： [此处](https://otexts.com/fpp2/accuracy.html)

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## 复习与自主学习

本课程仅介绍了使用 ARIMA 进行时间序列预测的基础知识。花些时间深入研究 [此代码库](https://microsoft.github.io/forecasting/) 及其各种模型类型，了解构建时间序列模型的其他方法。

## 作业

[一个新的 ARIMA 模型](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->