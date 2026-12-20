# 使用 Python 和 Scikit-learn 开始构建回归模型

![回归概览手绘笔记](../../../../translated_images/zh-CN/ml-regression.4e4f70e3b3ed446e.webp)

> 手绘笔记作者： [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [本课程也提供 R 版本!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## 简介

在这四节课中，你将了解如何构建回归模型。我们稍后会讨论它们的用途。但在开始之前，请确保已准备好合适的工具!

在本课中，你将学习如何：

- 配置计算机，以便在本地执行机器学习任务。
- 使用 Jupyter Notebook。
- 使用 Scikit-learn，包括安装它。
- 通过实践练习探索线性回归。

## 安装与配置

[![面向初学者的机器学习——准备好工具，开始构建机器学习模型](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 点击上方图片，观看一段简短视频，了解如何配置计算机以进行机器学习。

1. **安装 Python**. 确保 [Python](https://www.python.org/downloads/) 已安装在你的计算机上。你将在许多数据科学和机器学习任务中使用 Python。大多数计算机系统都已安装 Python。如需了解安装步骤，请参阅 [Visual Studio Code 的 Python 教程](https://code.visualstudio.com/docs/python/python-tutorial).

   然而，有些 Python 用法需要某个特定版本的软件，而其他用法则需要不同版本。因此，最好在一个 [虚拟环境](https://docs.python.org/3/library/venv.html).

2. **安装 Visual Studio Code**. 确保已在计算机上安装 Visual Studio Code。请按照以下说明 [安装 Visual Studio Code](https://code.visualstudio.com/) 以完成基本安装。本课程中你将使用 Visual Studio Code 编写 Python，因此你可能还想了解如何 [在 Visual Studio Code 中使用 Python](https://code.visualstudio.com/docs/python/python-tutorial).

   > 通过学习以下系列内容，熟悉 Python： [学习模块](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![在 Visual Studio Code 中配置 Python](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 点击上方图片观看视频：在 VS Code 中使用 Python。

3. **安装 Scikit-learn**, 请按照 [这些说明](https://scikit-learn.org/stable/install.html)进行安装。由于你需要确保使用 Python 3，因此建议使用虚拟环境。注意，如果要在 M1 Mac 上安装此库，请查看上方链接页面中的特别说明。

1. **安装 Jupyter Notebook**. 你需要 [安装 Jupyter 软件包](https://pypi.org/project/jupyter/).

## 你的机器学习开发环境

你将使用 <strong>笔记本</strong> 来编写 Python 代码并创建机器学习模型。这类文件是数据科学家常用的工具，可以通过其后缀或扩展名识别 `.ipynb`.

笔记本是一种交互式环境，开发者可以在其中编写代码、添加注释，并围绕代码撰写文档，这对实验或研究类项目很有帮助。

[![面向初学者的机器学习——设置 Jupyter Notebook，开始构建回归模型](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 点击上方图片，观看一段简短视频，了解本练习的操作过程。

### 练习——使用笔记本

在此文件夹中，你会找到文件 _notebook.ipynb_.

1. 打开 _notebook.ipynb_ 并在 Visual Studio Code 中使用它。

   Jupyter 服务器将启动，并使用 Python 3 或更高版本。你会在笔记本中看到可以 `run`的区域，也就是代码片段。你可以选择看起来像播放按钮的图标来运行代码块。

1. 选择 `md` 图标并添加一些 Markdown，然后输入以下文本 **# 欢迎使用你的笔记本**.

   接下来，添加一些 Python 代码。

1. 输入 **print('hello notebook')** 并将其放入代码块中。
1. 选择箭头来运行代码。

   你应该会看到打印出的语句：

    ```output
    hello notebook
    ```

![打开了笔记本的 VS Code](../../../../translated_images/zh-CN/notebook.4a3ee31f396b8832.webp)

你可以在代码中穿插注释，为笔记本添加说明。

✅ 想一想，Web 开发人员的工作环境与数据科学家的工作环境有何不同。

## 开始使用 Scikit-learn

现在，你已经在本地环境中设置好了 Python，也熟悉了 Jupyter Notebook，接下来让我们同样熟悉 Scikit-learn (读作 `sci` 就像 `science`)。Scikit-learn 提供了一个 [丰富的 API](https://scikit-learn.org/stable/modules/classes.html#api-ref) 来帮助你执行机器学习任务。

根据其 [网站](https://scikit-learn.org/stable/getting_started.html)的介绍：“Scikit-learn 是一个开源机器学习库，支持监督学习和无监督学习。它还提供各种工具，用于模型拟合、数据预处理、模型选择和评估，以及许多其他实用功能。”

在本课程中，你将使用 Scikit-learn 和其他工具构建机器学习模型，以完成我们所说的“传统机器学习”任务。我们有意避开了神经网络和深度学习，因为这些内容更适合在即将推出的“人工智能入门”课程中讲解。

Scikit-learn 让模型的构建和评估变得简单。它主要用于处理数值数据，并包含多个可用于学习的现成数据集，还提供了预先构建的模型供学生尝试。让我们探索如何加载预打包的数据，并使用内置估算器和一些基础数据，通过 Scikit-learn 创建你的第一个机器学习模型。

## 练习——你的第一个 Scikit-learn 笔记本

> 本教程的灵感来自 [线性回归示例](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) （位于 Scikit-learn 网站上）。


[![面向初学者的机器学习——你的第一个 Python 线性回归项目](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 点击上方图片，观看一段简短视频，了解本练习的操作过程。

与本课关联的 _notebook.ipynb_ 文件中，点击“垃圾桶”图标清除所有单元格。

在本节中，你将使用 Scikit-learn 内置的一个小型糖尿病数据集，该数据集用于学习。假设你想测试一种针对糖尿病患者的疗法。机器学习模型或许能根据多个变量的组合，帮助你确定哪些患者对该疗法的反应会更好。即使是非常基础的回归模型，在可视化之后，也可能显示出有助于你安排理论临床试验的变量信息。

✅ 回归方法有很多种，选择哪一种取决于你想要得到什么答案。如果你想预测某个年龄的人可能达到的身高，就应该使用线性回归，因为你要预测的是一个 <strong>数值</strong>. 如果你想判断某种菜系是否应该被视为纯素食，你要寻找的是 <strong>类别归属</strong> 因此你应该使用逻辑回归。稍后你会进一步了解逻辑回归。想一想你可以向数据提出哪些问题，以及这些方法中哪一种更适合。

让我们开始这项任务。

### 导入库

在这项任务中，我们将导入一些库：

- **matplotlib**. 这是一个实用的 [绘图工具](https://matplotlib.org/) 我们将用它创建折线图。
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) 是一个用于在 Python 中处理数值数据的实用库。
- **sklearn**. 这是 [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) 库。

导入一些库来帮助你完成任务。

1. 输入以下代码来添加导入语句：

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   上面的代码导入了 `matplotlib`, `numpy` 并且导入了 `datasets`, `linear_model` 以及 `model_selection` 来自 `sklearn`. `model_selection` 用于将数据拆分为训练集和测试集。

### 糖尿病数据集

内置的 [糖尿病数据集](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) 包含 442 个与糖尿病相关的数据样本和 10 个特征变量，其中包括：

- age：年龄（岁）
- bmi：身体质量指数
- bp：平均血压
- s1 tc：T 细胞 (一种白细胞)

✅ 此数据集将“性别”作为一个特征变量，这对糖尿病相关研究很重要。许多医学数据集都包含这类二元分类。想一想，这种分类方式可能会如何导致某些群体被排除在治疗之外。

现在，加载 X 和 y 数据。

> 🎓 请记住，这是监督学习，我们需要一个命名为“y”的目标变量。

在新的代码单元格中，调用以下内容来加载糖尿病数据集 `load_diabetes()`。输入 `return_X_y=True` 表示 `X` 将是一个数据矩阵，而 `y` 将是回归目标。

1. 添加一些打印命令，以显示数据矩阵的形状及其第一个元素：

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    返回的结果是一个元组。你要做的是将元组中的前两个值分别赋给 `X` 和 `y` 。了解更多关于 [元组](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ 想一想数据与回归目标之间的关系。线性回归会预测特征 X 和目标变量 y 之间的关系。你能在糖尿病数据集的文档中找到 [目标](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) 吗？根据该目标，这个数据集展示了什么？

2. 接下来，选择此数据集的一部分进行绘图，方法是选取数据集的第 3 列。你可以使用 `:` 运算符选择所有行，然后使用索引选择第 3 列 (2)。你也可以使用 `reshape(n_rows, n_columns)`将数据重塑为 2D 数组（绘图所需的格式）。如果其中一个参数是 -1，则会自动计算对应的维度。

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ 随时打印数据，检查其形状。

3. 现在你已经准备好了要绘制的数据，可以看看机器是否能帮助你确定这个数据集中数字之间的合理分界。为此，你需要将数据 (X) 和目标 (y) 拆分为测试集和训练集。Scikit-learn 提供了一种简单的方法来完成此操作；你可以在指定的位置拆分测试数据。

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. 现在，你已准备好训练模型! 加载线性回归模型，并使用 X 和 y 训练集对其进行训练，方法是使用 `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` 是一个函数，你会在 TensorFlow 等许多机器学习库中见到它

5. 然后，使用测试数据调用函数 `predict()`来创建预测。此预测将用于绘制数据组之间的线

    ```python
    y_pred = model.predict(X_test)
    ```

6. 现在是时候在图表中展示数据了。Matplotlib 是完成这项任务的实用工具。为所有 X 和 y 测试数据创建散点图，并使用预测结果在最合适的位置绘制一条线，穿过模型划分的数据组。

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![展示糖尿病数据点分布的散点图](../../../../translated_images/zh-CN/scatterplot.ad8b356bcbb33be6.webp)

   ✅ 想一想这里发生了什么。一条直线穿过许多小数据点，但它具体在做什么？你能看出如何利用这条线，根据图表的 y 轴预测一个新的、尚未见过的数据点应该位于何处吗？试着用文字描述这个模型的实际用途。

恭喜你，你构建了第一个线性回归模型，用它进行了预测，并在图表中展示了结果!

---
## 🚀挑战

绘制此数据集中的另一个变量。提示：编辑这一行： `X = X[:,2]`。根据此数据集的目标变量，你能发现糖尿病这种疾病的进展情况吗？
## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## 复习与自学

在本教程中，你使用的是简单线性回归，而不是单变量或多元线性回归。阅读一些关于这些方法差异的内容，或者看看 [这个视频](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

进一步了解回归的概念，并思考这种技术能够回答哪些类型的问题。阅读这篇 [教程](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) 以加深你的理解。

## 作业

[另一个数据集](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->