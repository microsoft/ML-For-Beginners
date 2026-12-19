# 使用 Scikit-learn 构建回归模型：准备和可视化数据

![数据可视化信息图](../../../../translated_images/zh-CN/data-visualization.54e56dded7c1a804.webp)

信息图作者： [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [本课提供 R 语言版本！!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## 简介

现在，你已经准备好了使用 Scikit-learn 构建机器学习模型所需的工具，可以开始向数据提出问题了。在处理数据并应用机器学习解决方案时，了解如何提出恰当的问题非常重要，这样才能充分发掘数据集的潜力。

本课将介绍：

- 如何为模型构建准备数据。
- 如何使用 Matplotlib 可视化数据。
- 如何使用 Seaborn 创建更具表现力的数据可视化。

## 向数据提出恰当的问题

你需要得到解答的问题将决定你要采用哪种机器学习算法。而你得到的答案质量，在很大程度上取决于数据的性质。

看看本课提供的 [数据](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) 。你可以在 VS Code 中打开这个 .csv 文件。快速浏览一下就会发现，数据中既有空白项，也混杂着字符串和数值数据。还有一列名为“Package”的奇怪字段，其中的数据混杂着“sacks”“bins”和其他值。事实上，这些数据有点杂乱。

[![机器学习初学者 - 如何分析和清理数据集](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 点击上方图片，观看一个简短视频，了解如何为本课准备数据。

事实上，完全准备好、开箱即用来创建机器学习模型的数据集并不常见。本课将介绍如何使用标准 Python 库准备原始数据集。你还将学习多种数据可视化技巧。

## 案例研究：“南瓜市场”

在此文件夹的根目录中，你会找到一个 .csv 文件 `data` ，名为 [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) ，其中包含有关南瓜市场的 1757 行数据，并按城市分组。这些原始数据提取自美国农业部发布的 [特色农产品终端市场标准报告](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) 。

### 准备数据

这些数据属于公有领域。你可以从 USDA 网站按城市分别下载多个文件。为避免产生过多单独文件，我们已将所有城市的数据合并到一个电子表格中，因此我们已经对数据做了一些 _准备_ 。接下来，让我们仔细看看这些数据。

### 南瓜数据——初步结论

你注意到这些数据有什么特点？你已经看到其中混杂着字符串、数字、空白项和一些需要弄清含义的奇怪值。

你可以使用回归技术，根据这些数据提出什么问题？比如“预测某个月份出售的南瓜价格”。再次查看数据后会发现，为了创建完成这项任务所需的数据结构，你还需要做一些调整。
## 练习——分析南瓜数据

让我们使用 [Pandas](https://pandas.pydata.org/), (它的名称代表 `Python Data Analysis`) 这个非常适合整理数据的工具，来分析和准备这些南瓜数据。

### 首先，检查缺失的日期

首先，你需要采取一些步骤来检查是否存在缺失的日期：

1. 将日期转换为月份格式 (这些是美国日期，因此格式为 `MM/DD/YYYY`).
2. 将月份提取到新列中。

在 Visual Studio Code 中打开 _notebook.ipynb_ 文件，并将电子表格导入到新的 Pandas 数据框中。

1. 使用 `head()` 函数查看前五行。

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ 要查看最后五行，你会使用哪个函数？

1. 检查当前数据框中是否有缺失数据：

    ```python
    pumpkins.isnull().sum()
    ```

    这里有缺失数据，但它可能不会影响当前任务。

1. 为了更方便地处理数据框，请使用 `loc` 函数从原始数据框中提取一组行 (作为第一个参数传入) ，并提取列 (作为第二个参数传入)。表达式 `:` 在下面的示例中表示“所有行”。

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### 其次，确定南瓜的平均价格

想想如何确定某个月份南瓜的平均价格。你会为这项任务选择哪些列？提示：需要 3 列。

解决方法：对 `Low Price` 和 `High Price` 列取平均值，以填充新的 Price 列，并将 Date 列转换为只显示月份。幸运的是，根据上面的检查，日期和价格都没有缺失数据。

1. 要计算平均值，请添加以下代码：

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ 欢迎使用 `print(month)`.

2. 打印任何你想检查的数据

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    打印数据框后，你会看到一个干净、整洁的数据集，可用于构建新的回归模型。

### 等等! 这里有点奇怪

如果你查看 `Package` 列，就会发现南瓜有许多不同的销售规格。有些按“1 1/9 蒲式耳”计量，有些按“1/2 蒲式耳”计量；有些按个出售，有些按磅出售，还有些装在宽度各异的大箱子里。

> 南瓜似乎很难做到一致称重

深入查看原始数据后会发现，有趣的是，任何 `Unit of Sale` 等于“EACH”或“PER BIN”的记录，也会有按英寸、按箱或按个计量的 `Package` 类型。南瓜似乎很难做到一致称重，因此我们将筛选数据，只选择其 `Package` 列中含有字符串“bushel”的南瓜。

1. 在文件开头的 .csv 导入语句下方添加筛选器：

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    现在打印数据，你会发现结果只有大约 415 行，即按蒲式耳计量的南瓜数据。

### 等等! 还有一件事要做

你注意到每行的蒲式耳数量都不一样吗？你需要对价格进行标准化，使其表示每蒲式耳的价格，因此要做一些计算来统一单位。

1. 在创建 new_pumpkins 数据框的代码块后面添加以下几行：

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ 根据 [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308)的说法，蒲式耳的重量取决于农产品的种类，因为它是容量单位。“例如，一蒲式耳西红柿应重 56 磅……叶菜和绿叶蔬菜体积较大、重量较轻，因此一蒲式耳菠菜只有 20 磅。”情况相当复杂! 我们不必费心将蒲式耳换算成磅，而是直接按蒲式耳计价。不过，对南瓜蒲式耳的研究说明，了解数据的性质是多么重要!

现在，你可以根据蒲式耳计量单位分析单价。再打印一次数据，就能看到数据已标准化。

✅ 你注意到按半蒲式耳出售的南瓜非常贵吗？你能弄明白原因吗？提示：小南瓜比大南瓜贵得多，这可能是因为每蒲式耳能装下更多小南瓜，而一个又大又空心的派用南瓜会占去不少空间。

## 可视化策略

数据科学家的职责之一，是展示所处理数据的质量和性质。为此，他们经常创建有趣的可视化图形、绘图、图表和图形，以展现数据的不同方面。这样，他们就能直观地呈现那些难以发现的关系和差异。

[![机器学习初学者 - 如何使用 Matplotlib 可视化数据](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 点击上方图片，观看一个简短视频，了解如何可视化本课的数据。

可视化也有助于确定最适合数据的机器学习技术。例如，如果散点图的点似乎沿着一条直线分布，就表明这些数据适合进行线性回归。

一种适用于 Jupyter 笔记本的数据可视化库是 [Matplotlib](https://matplotlib.org/) (你在上一课也见过它).

> 通过以下教程进一步学习数据可视化 [这些教程](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## 练习——尝试使用 Matplotlib

试着创建一些基本图表来展示刚才创建的新数据框。基本折线图会显示什么？

1. 在文件顶部的 Pandas 导入语句下方导入 Matplotlib：

    ```python
    import matplotlib.pyplot as plt
    ```

1. 重新运行整个笔记本以刷新内容。
1. 在笔记本底部添加一个单元格，将数据绘制成箱线图：

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![展示价格与月份关系的散点图](../../../../translated_images/zh-CN/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### 让图表更有用

要让图表展示有用的数据，通常需要以某种方式对数据分组。让我们试着创建一个图表，使 y 轴显示月份，并通过数据展示其分布情况。

1. 添加一个单元格来创建分组条形图：

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![展示价格与月份关系的条形图](../../../../translated_images/zh-CN/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## 练习——尝试使用 Seaborn

Matplotlib 功能强大，但要制作精美的图表，可能需要编写大量代码。 [Seaborn](https://seaborn.pydata.org/) 是一个构建 _在_ Matplotlib 之上的库，专为统计数据可视化而设计。它可以直接处理 Pandas 数据框，应用美观的默认样式，并以少得多的代码创建信息丰富的图表。由于 Seaborn 返回的是 Matplotlib 对象，你仍然可以使用熟悉的 Matplotlib 功能来微调结果。

> 如果你还没有安装 Seaborn，请使用以下命令安装 `pip install seaborn`.

1. 在笔记本顶部的其他导入语句下方导入 Seaborn。按照惯例，它通常被导入为 `sns`:

    ```python
    import seaborn as sns
    ```

### 使用散点图展示关系

在构建模型之前探索数据，其中很重要的一部分是寻找变量之间的 _关系_ 。 [散点图](https://en.wikipedia.org/wiki/Scatter_plot) 是最适合此用途的工具之一：如果数据点似乎沿着一条直线分布，那么这两个变量可能存在相关性，这说明线性回归模型可能适用。

1. 这次使用 Seaborn 的 [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (关系图)，直接利用数据框中的列，重新绘制之前的价格与月份散点图：

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![展示价格与月份关系的 Seaborn 散点图](../../../../translated_images/zh-CN/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. 传入 `kind="line"`即可切换为折线图。Seaborn 甚至会绘制阴影带，显示直线周围的置信区间：

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![展示价格与月份关系的 Seaborn 折线图](../../../../translated_images/zh-CN/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### 用于展示分布的条形图

之前，你手动对数据进行分组，并使用 Matplotlib 创建条形图。Seaborn 的 [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (分类图) 可以为你完成分组和聚合。默认情况下， `kind="bar"` 会显示每个类别的均值，并用黑线标示置信区间。

1. 创建一个按月份显示平均价格的条形图：

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Seaborn 条形图，展示每个月的价格分布](../../../../translated_images/zh-CN/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### 用于展示相关性的热力图

散点图一次比较两个变量。当你有多个数值列时， [热力图](https://en.wikipedia.org/wiki/Heat_map) 可以让你同时查看 _每一_ 对列之间关系的强弱。这是选定要输入模型的特征之前，找出相关性最高的特征的一种常见方法 (分类任务中也会用同类图表来展示混淆矩阵).

1. 使用 Pandas 构建相关矩阵，然后用 Seaborn 的 [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)绘制。 `annot=True` 选项会在每个单元格中显示相关系数：

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Seaborn 热力图，展示数值列之间的相关性](../../../../translated_images/zh-CN/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib 还是 Seaborn？

这两个库都值得了解：

- **Matplotlib** 让你能够精细控制图表的每个元素，而且几乎所有其他 Python 绘图库都以它为基础构建。
- **Seaborn** 提供更高级的函数和美观的统计图表默认样式，能够直接处理数据框，并且通常能更快地完成探索性数据分析。

常见的工作流程是先使用 Seaborn 快速探索数据，然后在需要自定义细节时再使用 Matplotlib。

---

## 🚀挑战

探索 Matplotlib 和 Seaborn 提供的不同可视化类型。哪些类型最适合回归问题？

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## 复习与自学

了解可视化数据的多种方式。列出各种可用的库，并记下哪些库最适合特定类型的任务，例如二维可视化与三维可视化。你有什么发现？

## 作业

[探索可视化](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->