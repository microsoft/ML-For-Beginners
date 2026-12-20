# 使用 Scikit-learn 构建回归模型：四种回归方法

## 新手提示

当我们想要预测 <strong>数值</strong> (例如房价、温度或销售额).
它通过找到一条最能表示输入特征与输出之间关系的直线来实现这一点。

本课将重点介绍这一概念，然后再探索更高级的回归技术。
![线性回归与多项式回归信息图](../../../../translated_images/zh-CN/linear-polynomial.5523c7cb6576ccab.webp)
> 信息图作者： [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [本课也提供 R 语言版本!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### 简介 

到目前为止，你已经通过我们将在本课中使用的南瓜定价数据集中的示例数据，了解了回归的含义。你还使用 Matplotlib 对数据进行了可视化。

现在，你已经准备好深入了解机器学习中的回归了。可视化能帮助你理解数据，而机器学习真正的强大之处在于 _训练模型_. 模型使用历史数据进行训练，以自动捕捉数据中的依赖关系；它们还能帮助你预测模型从未见过的新数据的结果。

本课将进一步介绍两种回归： _基本线性回归_ 和 _多项式回归_, 以及这些技术背后的一些数学知识。这些模型能让我们根据不同的输入数据预测南瓜价格。 

[![机器学习入门——理解线性回归](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 点击上方图片，观看线性回归的简短概述视频。

> 在整个课程中，我们假设学习者只具备最基础的数学知识，并努力让来自其他领域的学生也能轻松理解。因此，请留意说明、🧮 数学提示框、图表和其他有助于理解的学习工具。

### 先决条件

现在你应该已经熟悉了我们正在研究的南瓜数据的结构。你可以在本课的 _notebook.ipynb_ 文件中找到预加载并预先清理好的数据。在该文件中，南瓜价格按蒲式耳显示在一个新的数据框中。请确保你能在 Visual Studio Code 的内核中运行这些笔记本。

### 准备工作

提醒一下，加载这些数据是为了对它们提出问题。 

- 什么时候买南瓜最合适？ 
- 买一箱迷你南瓜大概需要多少钱？
- 我应该买半蒲式耳装的篮子，还是买 1 1/9 蒲式耳装的箱子？
让我们继续深入研究这些数据。

在上一课中，你创建了一个 Pandas 数据框，并将原始数据集的一部分填入其中，同时将价格统一换算为每蒲式耳的价格。不过，这样你只能获得大约 400 个数据点，而且只涵盖秋季月份。 

请查看本课配套笔记本中预加载的数据。数据已经预加载，并绘制了初始散点图来显示月份数据。也许进一步清理数据，能让我们更详细地了解数据的特征。

## 线性回归线

正如你在第 1 课中学到的，线性回归的目标是绘制一条直线，以便：

- <strong>显示变量关系</strong>. 显示变量之间的关系
- <strong>进行预测</strong>. 准确预测一个新数据点相对于这条直线的位置。 
 
通常， <strong>最小二乘回归</strong> 会绘制这种直线。“最小二乘”指的是将模型中的总误差降至最低的过程。对于每个数据点，我们都要测量其与回归线之间的垂直距离， (这个距离称为残差，) 也就是实际数据点与回归线之间的距离。  

我们对这些距离求平方，主要有两个原因：  

1. **关注大小而非方向:** 我们希望将 -5 的误差与 +5 的误差同等对待。平方会使所有值变为正数。  

2. **加大对离群值的惩罚:** 平方会赋予较大误差更高的权重，促使直线更靠近那些距离较远的点。  

接着，我们把所有这些平方值相加。我们的目标是找到一条特定的直线，使最终的总和达到最小值， (也就是可能的最小值)——这就是“最小二乘”这个名称的由来。  

> **🧮 数学原理详解** 
> 
> 这条称为 _最佳拟合线_ 可以用 [一个方程](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` 是“解释变量”。 `Y` 是“因变量”。直线的斜率为 `b` 而 `a` 是 y 轴截距，指的是当 `Y` 时的值 `X = 0`. 
>
>![计算斜率](../../../../translated_images/zh-CN/slope.f3c9d5910ddbfcf9.webp)
>
> 首先，计算斜率 `b`。信息图作者： [Jen Looper](https://twitter.com/jenlooper)
>
> 换句话说，结合南瓜数据最初的问题——“按月份预测每蒲式耳南瓜的价格”—— `X` 表示价格，而 `Y` 表示销售月份。 
>
>![完成方程](../../../../translated_images/zh-CN/calculation.a209813050a1ddb1.webp)
>
> 计算 Y 的值。如果你支付的价格约为 $4，那一定是四月! 信息图作者： [Jen Looper](https://twitter.com/jenlooper)
>
> 用于计算这条直线的数学方法必须体现直线的斜率，而斜率也取决于截距，即 `Y` 在 `X = 0`.
>
> 时的位置 [你可以在](https://www.mathsisfun.com/data/least-squares-regression.html) Math is Fun [网站上查看这些值的计算方法。也可以访问](https://www.mathsisfun.com/data/least-squares-calculator.html) 这个最小二乘计算器，观察数值如何影响直线。

## 相关性

另一个需要了解的术语是 <strong>相关系数</strong> 它表示给定的 X 和 Y 变量之间的关系。借助散点图，你可以快速直观地了解这个系数。数据点沿着整齐的直线分布的图具有较高的相关性；而数据点在 X 和 Y 之间到处散布的图则具有较低的相关性。

一个好的线性回归模型应该具有较高的 (更接近 1 而不是 0) 使用最小二乘回归方法和回归线计算出的相关系数。

✅ 运行本课配套的笔记本，查看“月份”与“价格”的散点图。根据你对散点图的直观判断，南瓜销售数据中的月份与价格之间似乎具有较高还是较低的相关性？如果使用更精细的度量，而不是 `Month`，例如 <em>一年中的第几天</em> (即自年初以来的天数)?

在下面的代码中，我们假设已经清理好数据，并得到了一个名为 `new_pumpkins`的数据框，类似于以下内容：

ID | 月份 | 一年中的第几天 | 品种 | 城市 | 包装 | 最低价格 | 最高价格 | 价格
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | 派型 | 巴尔的摩 | 1 1/9 蒲式耳装的纸箱 | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | 派型 | 巴尔的摩 | 1 1/9 蒲式耳装的纸箱 | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | 派型 | 巴尔的摩 | 1 1/9 蒲式耳装的纸箱 | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | 派型 | 巴尔的摩 | 1 1/9 蒲式耳装的纸箱 | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | 派型 | 巴尔的摩 | 1 1/9 蒲式耳装的纸箱 | 15.0 | 15.0 | 13.636364

> 清理数据的代码位于 [`notebook.ipynb`](notebook.ipynb)。我们执行了与上一课相同的清理步骤，并使用以下表达式计算了 `DayOfYear` 列： 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

现在你已经了解了线性回归背后的数学原理，让我们创建一个回归模型，看看能否预测哪种包装的南瓜价格最实惠。为节日南瓜园购买南瓜的人可能会需要这些信息，以便优化购买的南瓜包装。

## 寻找相关性

[![机器学习入门——寻找相关性：线性回归的关键](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 点击上方图片，观看相关性的简短概述视频。

从上一课中你可能已经看到，不同月份的平均价格如下所示：

<img alt="Average price by month" src="../../../../translated_images/zh-CN/barchart.a833ea9194346d76.webp" width="50%"/>

这表明数据可能存在某种相关性，我们可以尝试训练线性回归模型来预测 `Month` 与 `Price`之间的关系，或 `DayOfYear` 与 `Price`之间的关系。下面的散点图显示了后一种关系：

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/zh-CN/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

让我们使用 `corr` 函数来看看是否存在相关性：

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

相关性似乎很小，按 `Month` 计算为 -0.15，按 `DayOfYear`计算为 -0.17，不过可能还存在另一种重要关系。不同南瓜品种对应的价格似乎形成了不同的簇。为了验证这一假设，我们用不同颜色绘制每种南瓜类别。向 `ax` 参数传入 `scatter` 绘图函数后，我们就可以在同一张图上绘制所有数据点：

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/zh-CN/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

我们的研究表明，品种对总体价格的影响大于实际销售日期。我们可以通过柱状图看到这一点：

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/zh-CN/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

目前先只关注一种南瓜品种——“派型”，看看日期对价格有什么影响：

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/zh-CN/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

如果现在计算 `Price` 与 `DayOfYear` 之间的相关性，使用 `corr` 函数，我们会得到类似于 `-0.27` 的结果——这意味着训练预测模型是有意义的。

> 在训练线性回归模型之前，务必确保数据干净。线性回归无法很好地处理缺失值，因此最好删除所有空单元格：

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

另一种方法是用对应列的平均值填充这些空值。

## 简单线性回归

[![机器学习入门——使用 Scikit-learn 进行线性回归和多项式回归](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 点击上方图片，观看线性回归和多项式回归的简短概述视频。

为了训练线性回归模型，我们将使用 **Scikit-learn** 库。

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

首先将输入值 (特征) 和预期输出 (标签) 分别拆分到不同的 numpy 数组中：

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> 请注意，我们必须对输入数据执行 `reshape` 才能让线性回归程序正确识别数据。线性回归要求输入为二维数组，其中数组的每一行对应一个输入特征向量。我们的输入只有一个特征，因此需要一个形状为 N&times;× 1 的数组，其中 N 是数据集的大小。

接下来，我们需要将数据拆分为训练集和测试集，以便在训练后验证模型：

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

最后，训练实际的线性回归模型只需两行代码。我们定义 `LinearRegression` 对象，然后使用 `fit` 方法将其拟合到数据上：

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

该 `LinearRegression` 对象在 `fit`拟合后包含回归的所有系数，可使用 `.coef_` 属性访问。在我们的例子中，只有一个系数，其值应约为 `-0.017`。这意味着价格似乎会随着时间略有下降，但幅度不大，每天约下降 2 美分。我们还可以使用 `lin_reg.intercept_` 访问回归线与 Y 轴的交点，它在 `21` 左右，表示年初的价格。

要查看模型的准确性，我们可以在测试数据集上预测价格，然后衡量预测值与预期值有多接近。这可以使用均方根误差 (RMSE) 指标来完成，它是所有预期值与预测值之差的平方的均值的平方根。

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

我们的误差似乎约为 2 个点，也就是 ~17%。不太理想。衡量模型质量的另一个指标是 <strong>决定系数</strong>, 可以这样计算：

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
如果该值为 0，意味着模型没有考虑输入数据，而是充当 <em>最差的线性预测器</em>, 也就是简单地取结果的平均值。值为 1 则意味着我们可以完美预测所有预期输出。在我们的例子中，系数约为 0.06，相当低。

我们还可以将测试数据与回归线一起绘制出来，以便更好地了解回归在我们这个例子中的效果：

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/zh-CN/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## 多项式回归

线性回归还有另一种形式，即多项式回归。有时变量之间存在线性关系——南瓜体积越大，价格越高；但有时，这些关系无法用平面或直线表示。 

✅ 以下是 [更多示例](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) 这些数据可以使用多项式回归处理

再看看日期与价格之间的关系。这个散点图一定要用直线来分析吗？价格难道不会波动吗？在这种情况下，可以尝试多项式回归。

✅ 多项式是由一个或多个变量和系数组成的数学表达式

多项式回归会拟合出一条曲线，以更好地贴合非线性数据。在我们的例子中，如果在输入数据中加入一个平方 `DayOfYear` 变量，我们就应该能够用抛物线拟合数据，并且这条抛物线会在年内某个点达到最小值。

Scikit-learn 提供了一个实用的 [流水线 API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) 可将不同的数据处理步骤组合起来。一个 <strong>流水线</strong> 是由多个 <strong>估算器</strong>. 串联而成的。在我们的例子中，我们将创建一个流水线，先为模型添加多项式特征，然后训练回归模型：

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

使用 `PolynomialFeatures(2)` 意味着我们会纳入输入数据中所有二阶多项式。在我们的例子中，这只意味着 `DayOfYear`<sup>2</sup>，但如果有两个输入变量 X 和 Y，还会添加 X<sup>2</sup>、XY 和 Y<sup>2</sup>。如果需要，也可以使用更高阶的多项式。

流水线可以像原来的 `LinearRegression` 对象一样使用，也就是说，我们可以 `fit` 该流水线，然后使用 `predict` 来获取预测结果：

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

要绘制平滑的近似曲线，我们使用 `np.linspace` 生成均匀分布的输入值范围，而不是直接在无序的测试数据上绘图 (否则会产生锯齿线):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

下图展示了测试数据和近似曲线：

<img alt="Polynomial regression" src="../../../../translated_images/zh-CN/poly-results.ee587348f0f1f60b.webp" width="50%" />

使用多项式回归后，RMSE 略有降低，决定系数略有提高，但变化并不显著。我们还需要考虑其他特征!

> 可以看到，南瓜的最低价格出现在万圣节前后。你如何解释这一现象？ 

🎃 恭喜你，你刚刚创建了一个可以帮助预测派南瓜价格的模型。你或许可以对所有南瓜品种重复同样的步骤，但那会很繁琐。现在我们来学习如何在模型中考虑南瓜品种!

## 类别特征

理想情况下，我们希望能用同一个模型预测不同南瓜品种的价格。不过， `Variety` 列与 `Month`等列有所不同，因为它包含非数值。这样的列称为 <strong>类别特征</strong>.

[![面向初学者的机器学习 - 使用线性回归预测类别特征](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 点击上方图片，观看关于使用类别特征的简短视频介绍。

这里可以看到平均价格与品种之间的关系：

<img alt="Average price by variety" src="../../../../translated_images/zh-CN/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

要将品种纳入考虑，首先需要将其转换为数值形式，也就是对其进行 <strong>编码</strong> 。有几种方法可以做到这一点：

* 简单的 <strong>数值编码</strong> 会创建一张不同品种的表，然后用该表中的索引替换品种名称。这不是线性回归的最佳选择，因为线性回归会使用索引的实际数值，并乘以某个系数后加到结果中。在我们的例子中，即使我们确保索引按某种特定顺序排列，索引与价格之间的关系显然仍然是非线性的。
* <strong>独热编码</strong> 会将 `Variety` 列替换为 4 个不同的列，每个品种对应一列。每列的值为 `1` 表示对应行属于某个品种，为 `0` 则表示不属于。这意味着线性回归中会有四个系数，每个南瓜品种对应一个系数，负责表示其“起始价格” (或者更准确地说，是“额外价格”) ，适用于该特定品种。

下面的代码展示了如何对品种进行独热编码：

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 编号 | 童话 | 迷你 | 混合传家品种 | 派用型
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

要使用独热编码后的品种作为输入来训练线性回归，只需正确初始化 `X` 并正确处理 `y` 数据：

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

其余代码与上面用于训练线性回归的代码相同。如果尝试运行，就会发现均方误差大致相同，但决定系数高得多 (~77%)。要获得更准确的预测，我们可以考虑更多类别特征，以及诸如 `Month` 或 `DayOfYear`这样的数值特征。要将特征合并成一个大数组，可以使用 `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

这里我们还考虑了 `City` 和 `Package` 类型，得到 RMSE 2.84 (10.5%)，决定系数为 0.94!

## 综合运用

要构建最佳模型，我们可以将上面示例中的 (独热编码类别特征 + 数值特征) 数据与多项式回归结合起来。下面是完整代码，供你参考：

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

这样应该可以得到最佳的决定系数，接近 97%，RMSE=2.23 (~预测误差为 8%).

| 模型 | RMSE | 决定系数 |
|-------|-----|---------------|
| `DayOfYear` 线性 | 2.77 (17.2%) | 0.07 |
| `DayOfYear` 多项式 | 2.73 (17.0%) | 0.08 |
| `Variety` 线性 | 5.24 (19.7%) | 0.77 |
| 所有特征（线性） | 2.84 (10.5%) | 0.94 |
| 所有特征（多项式） | 2.23 (8.25%) | 0.97 |

🏆 做得好! 你在一节课中创建了四个回归模型，并将模型质量提高到了 97%。在回归部分的最后一节中，你将学习逻辑回归，以确定类别。 

---
## 🚀挑战

在此笔记本中测试几个不同的变量，看看相关性与模型准确度之间有什么关系。

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## 复习与自学

本课中我们学习了线性回归。还有其他重要的回归类型。阅读有关逐步回归、岭回归、Lasso 和 Elasticnet 方法的介绍。要深入学习，一个不错的课程是 [斯坦福统计学习课程](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## 作业 

[构建模型](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->