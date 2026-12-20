# 时间序列预测简介

![手绘笔记中的时间序列摘要](../../../../translated_images/zh-CN/ml-timeseries.fb98d25f1013fc0c.webp)

> 手绘笔记作者： [Tomomi Imura](https://www.twitter.com/girlie_mac)

在本课以及下一课中，你将初步了解时间序列预测。这是机器学习科学家知识体系中一个有趣且实用、但不如其他主题广为人知的领域。时间序列预测有点像“水晶球”：根据价格等变量过去的表现，你可以预测它未来可能达到的值。

[![时间序列预测简介](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 点击上方图片，观看有关时间序列预测的视频

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/41)

这是一个实用且有趣的领域，对商业有实际价值，因为它可以直接应用于定价、库存和供应链问题。虽然深度学习技术已开始用于获取更多见解，以便更好地预测未来表现，但时间序列预测仍然是一个主要依靠经典机器学习技术的领域。

> 宾夕法尼亚州立大学提供的实用时间序列课程可在 [此处](https://online.stat.psu.edu/stat510/Lesson01)

## 简介

假设你维护着一组智能停车计时器，它们会提供有关使用频率以及每次使用时长的数据。

> 如果你能根据计时器过去的表现，按照供需规律预测其未来的价值，会怎么样？

准确预测何时采取行动以实现目标是一项挑战，而时间序列预测可以帮助应对这一挑战。在繁忙时段，人们正在寻找停车位时提高收费，不会让他们高兴，但这将是清扫街道的一种可靠收入来源!

让我们来了解一些时间序列算法，并开始编写笔记本来清理和准备数据。你将分析的数据取自 GEFCom2014 预测竞赛。它包含 2012 至 2014 年间连续 3 年的每小时电力负荷和温度值。根据电力负荷和温度的历史模式，你可以预测未来的电力负荷值。

本课中，你将绘制历史负荷图，而不是进行预测。对于简单的提前一小时预测，你可以将本小时的负荷作为下一小时的预测值。这就是一个 <strong>基准</strong>: 用于与模型进行比较的简单预测。

## 一些定义

遇到“时间序列”这个术语时，你需要了解它在几种不同语境中的含义。

🎓 <strong>时间序列</strong>

在数学中，“时间序列是一系列按时间索引 (或按时间顺序列出或绘制的) 数据点。最常见的情况是，时间序列是按时间间隔相等的连续时点取值形成的序列。”时间序列的一个例子是 [道琼斯工业平均指数](https://wikipedia.org/wiki/Time_series)的每日收盘值。时间序列图和统计建模常见于信号处理、天气预报、地震预测，以及其他事件随时间发生、数据点可按时间绘制的领域。

🎓 <strong>时间序列分析</strong>

时间序列分析是对上述时间序列数据的分析。时间序列数据可以有不同形式，包括“中断时间序列”，用于检测某个中断事件发生前后时间序列演变中的模式。对时间序列进行何种分析，取决于数据的性质。时间序列数据本身可以是数字序列或字符序列。

要进行的分析会使用多种方法，包括频域和时域方法、线性和非线性方法等。 [了解更多](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) 关于分析此类数据的多种方法。

🎓 <strong>时间序列预测</strong>

时间序列预测是利用模型，根据过去收集的数据所呈现的模式来预测未来值。虽然可以使用回归模型来探索时间序列数据，并在图中将时间索引作为 x 变量，但这类数据最好使用专门的模型进行分析。

时间序列数据是一组按顺序排列的观测值，不同于可以用线性回归分析的数据。最常见的模型是 ARIMA，这是“自回归积分滑动平均”（Autoregressive Integrated Moving Average）的缩写。

[ARIMA 模型](https://online.stat.psu.edu/stat510/Lesson01) “将序列的当前值与过去的值和过去的预测误差联系起来。”它们最适合分析时域数据，即按时间顺序排列的数据。

> ARIMA 模型有多种类型，你可以在 [此处](https://people.duke.edu/~rnau/411arim.htm) 了解，下一课中你也会接触到这些模型。

在下一课中，你将使用 [单变量时间序列](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm)构建 ARIMA 模型，它关注的是一个随时间变化的变量。这类数据的一个例子是 [这个数据集](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) 它记录了莫纳罗亚天文台每月的 CO2 浓度：

|  CO2   | 年月 | 年份  | 月份 |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ 找出此数据集中随时间变化的变量

## 需要考虑的时间序列数据特征

查看时间序列数据时，你可能会注意到它具有 [某些特征](https://online.stat.psu.edu/stat510/Lesson01) 你需要考虑并处理这些特征，以便更好地理解其中的模式。如果将时间序列数据视为你想要分析的“信号”，那么这些特征可以看作“噪声”。你通常需要使用一些统计技术抵消这些特征，以减少这种“噪声”。

以下是你需要了解的一些概念，以便处理时间序列：

🎓 <strong>趋势</strong>

趋势是指随时间推移可测量的增加或减少。 [阅读更多](https://machinelearningmastery.com/time-series-trends-in-python)在时间序列语境中，这涉及如何利用趋势，并在必要时从时间序列中去除趋势。

🎓 **[季节性](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

季节性是指周期性波动，例如节假日购物高峰可能会影响销售。 [看看](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) 不同类型的图表如何展示数据中的季节性。

🎓 <strong>离群值</strong>

离群值与标准数据波动范围相距甚远。

🎓 <strong>长期周期</strong>

数据可能会显示长期周期，例如持续超过一年的经济衰退；这与季节性无关。

🎓 <strong>方差恒定</strong>

有些数据会随时间呈现恒定波动，例如昼夜能源使用量。

🎓 <strong>突变</strong>

数据可能会出现需要进一步分析的突变。例如，因 COVID 而导致企业突然停业，就会引起数据变化。

✅ 这里有一个 [时间序列图示例](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) 展示了几年间每日游戏内货币的消费情况。你能在这些数据中找出上面列出的特征吗？

![游戏内货币消费](../../../../translated_images/zh-CN/currency.e7429812bfc8c608.webp)

## 练习 - 开始使用电力数据

让我们从过去的电力使用情况中寻找模式，看看它们能否帮助我们预测未来的用电量。

> 本例中的数据取自 GEFCom2014 预测竞赛。它包含 2012 至 2014 年间连续 3 年的每小时电力负荷和温度值。
>
> Tao Hong、Pierre Pinson、Shu Fan、Hamidreza Zareipour、Alberto Troccoli 和 Rob J. Hyndman，《概率能源预测：全球能源预测竞赛 2014 及后续发展》，《国际预测学杂志》，第 32 卷，第 3 期，第 896–913 页，2016 年 7 月至 9 月。

1. 在本课的 `working` 文件夹中，打开 _notebook.ipynb_ 文件。首先添加一些库，以帮助你加载和可视化数据

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    请注意，你正在使用附带的 `common` 文件夹中的文件；该文件夹会设置环境并处理数据下载。

2. 接下来，通过调用 `load_data()` 将数据检查为数据框，并且 `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    你可以看到其中有两列，分别表示日期和负荷：

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. 现在，通过调用 `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![绘制数据图](../../../../translated_images/zh-CN/energy-plot.5fdac3f397a910bc.webp)

4. 现在，将 2014 年 7 月的第一周作为输入传递给 `energy` ，按照 `[from date]: [to date]` 模式绘制图表：

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![七月](../../../../translated_images/zh-CN/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

下一课中，你将创建一个 ARIMA 模型来进行预测。

---

## 🚀挑战

列出你能想到的所有能够从时间序列预测中受益的行业和研究领域。你能想到这些技术在艺术领域中的应用吗？计量经济学呢？生态学？零售业？工业？金融？还有哪些领域？

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## 复习与自主学习

虽然本课程不会讲解神经网络，但有时会使用它们来增强经典时间序列预测方法。阅读这篇文章 [了解更多](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## 作业

[再可视化一些时间序列](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->