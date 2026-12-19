# 使用逻辑回归预测类别

![逻辑回归与线性回归信息图](../../../../translated_images/zh-CN/linear-vs-logistic.ba180bf95e7ee667.webp)

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [本课程提供 R 版本!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## 简介

在这最后一节回归课程中，我们将了解一种基础的 _经典_ 机器学习技术——逻辑回归。你可以使用这种技术发现模式，从而预测二元类别。糖果是巧克力的吗？这种疾病会传染吗？这位顾客会选择这款产品吗？ 

在本课中，你将学习：

- 一个用于数据可视化的新库
- 逻辑回归技术

✅ 深入了解如何使用这类回归方法，请参阅此 [学习模块](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## 先决条件

处理过南瓜数据后，我们现在已经足够熟悉这些数据，并意识到有一个二元类别可以用于建模： `Color`.

让我们构建一个逻辑回归模型，根据一些变量来预测 _某个南瓜可能是什么颜色_ (橙色 🎃 还是白色 👻).

> 为什么在回归专题中讨论二元分类？这只是语言表达上的方便，因为逻辑回归 [实际上是一种分类方法](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)，尽管它是基于线性模型的。请在下一个专题中了解其他数据分类方法。

## 明确问题

在本例中，我们将类别表示为二元值：“白色”或“非白色”。数据集中还有一个“条纹”类别，但样本很少，因此我们不会使用它。无论如何，从数据集中删除空值后，这个类别就会消失。

> 🎃 有趣的是，我们有时会把白色南瓜称为“幽灵”南瓜。它们不太容易雕刻，因此不像橙色南瓜那么受欢迎，不过看起来很酷! 所以我们也可以把问题改写为：“幽灵”或“非幽灵”。👻

## 关于逻辑回归

逻辑回归与之前学过的线性回归有几个重要区别。

[![机器学习初学者 - 了解用于机器学习分类的逻辑回归](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 点击上方图片，观看逻辑回归的简短视频概述。

### 二元分类

逻辑回归不具备与线性回归相同的特性。前者用于预测二元类别 (“白色或非白色”) 而后者能够预测连续值，例如根据南瓜的产地和收获时间， _预测它的价格会涨多少_.

![南瓜分类模型](../../../../translated_images/zh-CN/pumpkin-classifier.562771f104ad5436.webp)
> 信息图作者： [Dasani Madipalli](https://twitter.com/dasani_decoded)

### 其他分类方式

逻辑回归还有其他类型，包括多项式和有序逻辑回归：

- <strong>多项式</strong>, 涉及两个以上的类别——“橙色、白色和条纹”。
- <strong>有序</strong>, 涉及有序类别；如果我们想按逻辑顺序排列结果，这种方法就很有用，例如按有限的尺寸等级排列南瓜 (迷你、小、中、大、特大、超大).

![多项式回归与有序回归](../../../../translated_images/zh-CN/multinomial-vs-ordinal.36701b4850e37d86.webp)

### 变量不必相关

还记得在线性回归中，变量相关性越强，效果就越好吗？逻辑回归正好相反——变量不必彼此相关。这适用于这组相关性较弱的数据。

### 你需要大量干净的数据

使用更多数据时，逻辑回归会给出更准确的结果；我们的数据集较小，并不适合这项任务，因此请记住这一点。

[![机器学习初学者 - 逻辑回归的数据分析与准备](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 点击上方图片，观看为线性回归准备数据的简短视频概述

✅ 思考一下，哪些类型的数据适合使用逻辑回归

## 练习 - 整理数据

首先，稍微清理一下数据，删除空值，并只选取部分列：

1. 添加以下代码：

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    你随时可以查看一下新的数据框：

    ```python
    pumpkins.info
    ```

### 可视化 - 分类图

到目前为止，你已经再次加载了包含南瓜数据的 [入门笔记本](./notebook.ipynb) 并对数据进行了清理，以保留一个包含若干变量的数据集，其中包括 `Color`。让我们在笔记本中使用另一个库来可视化数据： [Seaborn](https://seaborn.pydata.org/index.html)，它基于我们之前使用过的 Matplotlib。 

Seaborn 提供了一些简洁的数据可视化方法。例如，你可以在分类图中比较各 `Variety` 以及 `Color` 的数据分布。

1. 使用 `catplot` 函数创建这样的图，并使用我们的南瓜数据 `pumpkins`，同时为每种南瓜类别指定颜色映射 (橙色或白色):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![可视化数据网格](../../../../translated_images/zh-CN/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### 数据预处理：特征和标签编码
我们的南瓜数据集所有列中的值都是字符串。人类可以直观地处理分类数据，但机器不行。机器学习算法更适合处理数字。因此，编码是数据预处理阶段中非常重要的一步，因为它可以让我们将分类数据转换为数值数据，同时不丢失任何信息。良好的编码有助于构建出色的模型。

特征编码主要有两种编码器：

1. 有序编码器：适用于有序变量，也就是数据具有逻辑顺序的分类变量，例如数据集中的 `Item Size` 列。它会建立一种映射，让每个类别由一个数字表示，该数字表示该类别在列中的顺序。

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. 分类编码器：适用于名义变量，也就是数据不具有逻辑顺序的分类变量，例如数据集中除 `Item Size` 之外的所有特征。它采用独热编码，这意味着每个类别都由一个二元列表示：如果南瓜属于该 Variety，该编码变量就等于 1，否则等于 0。

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
接着， `ColumnTransformer` 用于将多个编码器合并为一个步骤，并将它们应用于相应的列。

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
另一方面，要对标签进行编码，我们使用 scikit-learn 的 `LabelEncoder` 类，这是一个用于规范化标签的实用类，可确保标签只包含 0 到 n_classes-1 (之间的值；此处为 0 和 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
对特征和标签编码后，我们可以将它们合并到一个新的数据框中 `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ 使用有序编码器处理 `Item Size` 列有什么优点？

### 分析变量之间的关系

现在我们已经预处理了数据，可以分析特征与标签之间的关系，从而大致了解模型根据特征预测标签的效果。
进行这类分析的最佳方式是绘制数据图。我们将再次使用 Seaborn 的 `catplot` 函数来可视化 `Item Size`,  `Variety` 和 `Color` 之间的关系。为了更好地绘制数据，我们将使用编码后的 `Item Size` 列和未编码的 `Variety` 列。

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![数据可视化猫图](../../../../translated_images/zh-CN/pumpkins_catplot_2.87a354447880b388.webp)

### 使用蜂群图

由于 Color 是一个二元类别 (白色或非白色)，因此需要采用一种“ [专门的方法](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) 进行可视化”。还有其他方法可以展示该类别与其他变量之间的关系。 

你可以使用 Seaborn 绘图并排可视化变量。

1. 尝试使用“蜂群”图来展示数值分布：

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![数据可视化蜂群图](../../../../translated_images/zh-CN/swarm_2.efeacfca536c2b57.webp)

<strong>注意</strong>: 上面的代码可能会生成警告，因为 seaborn 无法在蜂群图中表示这么多数据点。一个可能的解决办法是使用“size”参数减小标记尺寸。不过请注意，这会影响图表的可读性。


> **🧮 数学原理**
>
> 逻辑回归依赖于“最大似然”的概念，并使用 [sigmoid 函数](https://wikipedia.org/wiki/Sigmoid_function)。“Sigmoid 函数”在图上看起来像字母“S”。它会接收一个值，并将其映射到 0 到 1 之间的某个位置。它的曲线也称为“逻辑曲线”。其公式如下：
>
> ![逻辑函数](../../../../translated_images/zh-CN/sigmoid.8b7ba9d095c789cf.webp)
>
> 其中，sigmoid 函数的中点位于 x = 0 处，L 是曲线的最大值，k 是曲线的陡峭程度。如果函数的结果大于 0.5，相应标签就会被赋予二元选项中的类别“1”；否则就会被分类为“0”。

## 构建模型

在 Scikit-learn 中，构建模型来完成这类二元分类出乎意料地简单。

[![机器学习初学者 - 使用逻辑回归对数据进行分类](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 点击上方图片，观看构建线性回归模型的简短视频概述

1. 选择要用于分类模型的变量，然后调用相应函数来划分训练集和测试集 `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. 现在可以调用相应函数来训练模型 `fit()` 并使用训练数据，然后打印结果：

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    看看模型的成绩单。考虑到你只有大约 1000 行数据，结果还不错：

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## 通过混淆矩阵加深理解

虽然你可以通过打印上面的项目来获取成绩报告 [术语](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) 但使用 [混淆矩阵](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) 可能会让你更容易理解模型的表现。

> 🎓“[混淆矩阵](https://wikipedia.org/wiki/Confusion_matrix)' (或“误差矩阵”) 是一个用于展示模型真阳性、假阳性、真阴性和假阴性的表格，从而衡量预测的准确性。

1. 要使用混淆矩阵，请调用 `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    看看模型的混淆矩阵：

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

在 Scikit-learn 中，混淆矩阵的行 (轴 0) 表示真实标签，列 (轴 1) 表示预测标签。

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

这是怎么回事？假设我们的模型需要将南瓜分为两个二元类别：“白色”和“非白色”。

- 如果模型将南瓜预测为非白色，而它实际上也属于“非白色”类别，我们就称之为真阴性，对应左上方的数字。
- 如果模型将南瓜预测为白色，而它实际上属于“非白色”类别，我们就称之为假阴性，对应左下方的数字。 
- 如果模型将南瓜预测为非白色，而它实际上属于“白色”类别，我们就称之为假阳性，对应右上方的数字。 
- 如果模型将南瓜预测为白色，而它实际上也属于“白色”类别，我们就称之为真阳性，对应右下方的数字。

你可能已经猜到了，真阳性和真阴性的数量越多越好，而假阳性和假阴性的数量越少越好，这说明模型的表现更佳。

混淆矩阵与精确率和召回率有什么关系？还记得上面打印的分类报告显示，精确率为 (0.85) ，召回率为 (0.67).

精确率 = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

召回率 = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ 问：根据混淆矩阵，模型表现如何？答：还不错；有不少真负例，但也有少数假负例。 

让我们借助混淆矩阵对 TP/TN 和 FP/FN 的映射，重新回顾一下之前见过的术语：

🎓 精确率：TP/(TP + FP) 检索到的实例中相关实例所占的比例 (例如，标签被正确标注的比例)

🎓 召回率：TP/(TP + FN) 相关实例中被检索到的比例，无论其是否被正确标注

🎓 F1 分数： (2 * 精确率 * 召回率)/(精确率 + 召回率) 精确率和召回率的加权平均值，最佳为 1，最差为 0

🎓 支持度：检索到的每个标签出现的次数

🎓 准确率： (TP + TN)/(TP + TN + FP + FN) 样本中预测准确的标签所占的百分比。

🎓 宏平均：计算每个标签指标的未加权平均值，不考虑标签不平衡。

🎓 加权平均：计算每个标签指标的平均值，并根据其支持度加权，从而考虑标签不平衡 (每个标签的真实实例数量).

✅ 你能想到，如果想让模型减少假负例的数量，应该关注哪个指标吗？

## 可视化该模型的 ROC 曲线

[![面向初学者的机器学习——使用 ROC 曲线分析逻辑回归的性能](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 点击上方图片，观看 ROC 曲线的简短概述视频

我们再做一次可视化，看看所谓的“ROC”曲线：

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

使用 Matplotlib 绘制模型的 [接收者操作特征](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) 曲线（简称 ROC）。ROC 曲线常用于观察分类器输出中的真阳性与假阳性。“ROC 曲线通常以真阳性率为 Y 轴，以假阳性率为 X 轴。”因此，曲线的陡峭程度以及曲线与中点线之间的空间都很重要：你希望曲线迅速向上并越过这条线。在我们的例子中，一开始会出现假阳性，随后曲线向上并恰当地越过这条线：

![ROC](../../../../translated_images/zh-CN/ROC_2.777f20cdfc4988ca.webp)

最后，使用 Scikit-learn 的 [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) 计算实际的“曲线下面积” (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
结果为 `0.9749908725812341`。鉴于 AUC 的范围为 0 到 1，分数越高越好，因为预测完全正确的模型其 AUC 为 1；在这个例子中，模型表现 _相当不错_. 

在今后的分类课程中，你将学习如何反复迭代以提高模型得分。但现在，恭喜你! 你已完成这些回归课程!

---
## 🚀挑战

关于逻辑回归，还有很多内容值得深入探讨! 但学习的最佳方式是亲自尝试。找一个适合此类分析的数据集，并用它构建一个模型。你有什么发现？提示：试试 [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) 那里有很多有趣的数据集。

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## 复习与自学

阅读 [这篇斯坦福大学的论文](https://web.stanford.edu/~jurafsky/slp3/5.pdf) 了解逻辑回归的一些实际用途。思考一下，到目前为止我们学过的两种回归任务中，哪些任务更适合其中一种。哪种方法效果最好？

## 作业 

[重试此回归](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->