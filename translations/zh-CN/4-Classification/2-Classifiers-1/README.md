# 美食分类器 1

在本课中，你将使用上一课保存的数据集，其中包含经过清理且类别不平衡的美食数据。

你将使用此数据集和多种分类器来 _根据一组食材预测某个国家或地区的美食_. 在此过程中，你还将进一步了解算法如何用于分类任务。

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# 准备工作

假设你已完成 [第 1 课](../1-Introduction/README.md)，请确保有一个 _已清理的_cuisines.csv_ 文件位于这四节课的根 `/data` 目录中。

## 练习 - 预测某个国家或地区的美食

1. 在本课的 _notebook.ipynb_ 文件夹中，导入该文件和 Pandas 库：

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    数据如下所示：

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. 现在，再导入几个库：

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. 将 X 和 y 坐标拆分到两个数据框中，用于训练。 `cuisine` 可以作为标签数据框：

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    结果如下所示：

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. 删除该 `Unnamed: 0` 列和 `cuisine` 列，并将其命名为 `drop()`。将其余数据保存为可训练特征：

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    你的特征如下所示：

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

现在，你已准备好训练模型了!

## 选择分类器

现在，数据已经清理完毕并可用于训练，你需要决定使用哪种算法。 

Scikit-learn 将分类归入监督学习，在这一类别中，你会发现许多分类方法。 [种类繁多](https://scikit-learn.org/stable/supervised_learning.html) 乍看之下令人眼花缭乱。以下方法都包含分类技术：

- 线性模型
- 支持向量机
- 随机梯度下降
- 最近邻
- 高斯过程
- 决策树
- 集成方法 (投票分类器)
- 多类别和多输出算法 (多类别和多标签分类、多类别多输出分类)

> 你还可以使用 [神经网络对数据进行分类](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification)，但这超出了本课的范围。

### 该选择哪种分类器？

那么，你应该选择哪种分类器？通常，逐一尝试几种分类器并寻找效果良好的结果是一种测试方法。Scikit-learn 提供了一个 [并排比较](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) ，在创建的数据集上比较 KNeighbors、两种 SVC、GaussianProcessClassifier、DecisionTreeClassifier、RandomForestClassifier、MLPClassifier、AdaBoostClassifier、GaussianNB 和 QuadraticDiscrinationAnalysis，并以可视化方式展示结果： 

![分类器比较](../../../../translated_images/zh-CN/comparison.edfab56193a85e7f.webp)
> 根据 Scikit-learn 文档生成的图表

> AutoML 通过在云端运行这些比较，妥善解决了这个问题，让你可以为数据选择最佳算法。点击 [此处](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### 更好的方法

不过，比起盲目猜测，更好的方法是参考这份可下载的 [机器学习速查表](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)。在这里，我们会发现，对于多类别问题，有几种可选方案：

![多类别问题速查表](../../../../translated_images/zh-CN/cheatsheet.07a475ea444d2223.webp)
> Microsoft 算法速查表中的一部分，介绍了多类别分类选项

✅ 下载这份速查表，将它打印出来并挂在墙上!

### 分析思路

让我们根据现有的限制，尝试推理出不同方法是否可行：

- <strong>神经网络的开销过大</strong>. 考虑到我们的数据集干净但规模很小，而且我们通过笔记本在本地运行训练，神经网络对于这项任务来说开销过大。
- <strong>二分类器需要采用多类别策略</strong>. 我们可以使用一对多策略，为每种美食训练一个二分类器，将该类与其他所有类别区分开。
- <strong>决策树或逻辑回归可能适用</strong>. 决策树可能适用，多类别数据也可以使用逻辑回归。 
- <strong>多类别提升决策树解决的是不同的问题</strong>. 多类别提升决策树最适用于非参数任务，例如旨在构建排名的任务，因此不适用于我们。

### 使用 Scikit-learn 

我们将使用 Scikit-learn 分析数据。不过，在 Scikit-learn 中使用逻辑回归有许多方法。请查看要传入的 [参数](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

我们需要选择一种多类别策略，并设置一个 `solver` 参数，然后让 Scikit-learn 执行逻辑回归。求解器决定使用哪种算法来拟合模型。 `multi_class` 参数在 Scikit-learn 1.5 中已弃用，之后也已移除，因此我们使用 `OneVsRestClassifier` 来显式选择一对多策略。

根据文档，在多类别情况下，训练算法会：

- **在 (OvR) 方案中使用一对多** 当 `LogisticRegression` 被封装在 [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)中时。此方法会为每个类别训练一个二分类器，使我们能够使用只支持二分类的 `liblinear` 求解器。
- <strong>使用多项式交叉熵损失</strong> 当 `LogisticRegression` 直接与支持多类别分类的求解器搭配使用时，例如 `lbfgs`, `sag`, `saga`或 `newton-cg`.

> 🎓 此处的“方案”可以是“ovr”（ (一对多) ）或“multinomial”（多项式）。由于逻辑回归本质上是为支持二分类而设计的，这些方案可以帮助它更好地处理多类别分类任务。 [来源](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 “求解器”定义为“优化问题中要使用的算法”。 [来源](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn 提供了下表，用于说明求解器如何应对不同类型数据结构所带来的挑战：

![求解器](../../../../translated_images/zh-CN/solvers.5fc648618529e627.webp)

## 练习 - 拆分数据

在第一次训练尝试中，我们可以重点使用逻辑回归，因为你最近在之前的一课中学过它。
通过调用 `train_test_split()`将数据拆分为训练集和测试集，同时使用 `stratify`保留各类别的比例。然后仅对训练数据应用 SMOTE：

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

切勿对测试集重新采样：测试集应只包含具有自然类别分布的原始配方。在拆分之前应用 SMOTE 会导致训练集和测试集之间的信息泄漏，并可能使评估分数虚高。

## 练习 - 应用逻辑回归

由于你处理的是多类别情况，因此需要选择要使用的 _方案_ 以及要设置的 _求解器_ 。将 LogisticRegression 封装在 OneVsRestClassifier 中，并使用 **liblinear** 求解器进行训练。

1. 创建一个一对多逻辑回归模型，并将求解器设置为 `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ 尝试使用其他求解器，例如 `lbfgs`，它通常是默认设置

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. 你可以通过测试一行数据来查看该模型的实际表现 (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    结果如下：

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ 尝试其他行号并查看结果

1. 深入探究一下，你可以检查此预测的准确性：

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    结果如下——模型最有可能的预测是韩餐，且概率较高：

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. 像在回归课程中那样，打印分类报告以获取更多详细信息：

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | 精确率 | 召回率 | F1 分数 | 支持数 |
    | ------------ | --------- | ------ | -------- | ------- |
    | 中餐      | 0.72      | 0.71   | 0.72     | 133     |
    | 印度菜       | 0.92      | 0.95   | 0.94     | 179     |
    | 日本料理     | 0.62      | 0.68   | 0.65     | 96      |
    | 韩餐       | 0.85      | 0.77   | 0.81     | 240     |
    | 泰餐         | 0.70      | 0.77   | 0.73     | 87      |
    | 准确率     |           |        | 0.79     | 735     |
    | 宏平均    | 0.76      | 0.78   | 0.77     | 735     |
    | 加权平均 | 0.80      | 0.79   | 0.79     | 735     |

## 🚀挑战

在本课中，你使用清理后的数据构建了一个机器学习模型，该模型可以根据一系列食材预测菜肴所属的国家或地区。花些时间阅读 Scikit-learn 提供的各种数据分类方法。深入了解“求解器”这一概念，以理解幕后发生的事情。

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## 复习与自学

进一步了解逻辑回归背后的数学原理，请参阅 [本课](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## 作业 

[学习各种求解器](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->