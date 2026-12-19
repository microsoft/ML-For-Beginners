# 分类简介

在这四节课中，你将探索经典机器学习的一个核心主题—— _分类_. 我们将使用一个包含亚洲和印度各种精彩美食的数据集，演示如何运用多种分类算法。希望你已经饿了!

![只需少许!](../../../../translated_images/zh-CN/pinch.1b035ec9ba7e0d40.webp)

> 在这些课程中，一起品味泛亚洲美食! 图片作者： [Jen Looper](https://twitter.com/jenlooper)

分类是一种 [监督学习](https://wikipedia.org/wiki/Supervised_learning) 形式，与回归技术有很多共同之处。如果说机器学习的核心是利用数据集来预测数值或名称，那么分类通常分为两类： _二元分类_ 和 _多类别分类_.

[![分类简介](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 点击上方图片观看视频：MIT 的 John Guttag 介绍分类

请记住：

- <strong>线性回归</strong> 帮助你预测变量之间的关系，并准确预测新数据点相对于这条直线的位置。因此，例如，你可以预测 _南瓜在九月和十二月的价格_, 。
- <strong>逻辑回归</strong> 帮助你找出“二元类别”：在这个价格点上， _这个南瓜是橙色还是非橙色_?

分类使用各种算法来确定数据点标签或类别的其他方式。让我们使用这个美食数据集，看看能否通过观察一组食材来确定其菜系来源。

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [本课程提供 R 语言版本!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### 简介

分类是机器学习研究人员和数据科学家的一项基本工作。从对二元值进行基本分类 (“这封邮件是垃圾邮件还是非垃圾邮件？”)，到使用计算机视觉进行复杂的图像分类和分割，能够将数据归入不同类别并对其提出问题，总是很有用的。

用更科学的方式来说，分类方法会创建一个预测模型，使你能够映射输入变量与输出变量之间的关系。

![二元分类与多类别分类](../../../../translated_images/zh-CN/binary-multiclass.b56d0c86c81105a6.webp)

> 分类算法需要处理的二元分类与多类别分类问题。信息图作者： [Jen Looper](https://twitter.com/jenlooper)

在开始清理数据、将其可视化并为机器学习任务做准备之前，我们先来了解一下机器学习可用于分类数据的各种方式。

源自 [统计学](https://wikipedia.org/wiki/Statistical_classification)，经典机器学习中的分类会使用特征，例如 `smoker`, `weight`，以及 `age` 来确定 _罹患 X 疾病的可能性_. 作为一种与之前回归练习类似的监督学习技术，你的数据带有标签，而机器学习算法会利用这些标签来对数据集进行分类并预测类别 (或“特征”) ，并将其分配到某个组或结果中。

✅ 花点时间想象一个关于美食的数据集。多类别模型能够回答什么问题？二元模型又能回答什么问题？如果你想判断某种菜系是否可能使用葫芦巴，该怎么办？如果你拿到一袋装满八角、洋蓟、花椰菜和辣根的食材，想知道能否用它们做出一道典型的印度菜，又该怎么办？

[![疯狂的神秘食材篮](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 点击上方图片观看视频。《Chopped》节目的核心环节是“神秘食材篮”：厨师必须用随机挑选的食材做出一道菜。有个机器学习模型肯定会帮上忙!

## 你好，“分类器”

对于这个美食数据集，我们真正想提出的问题是一个 <strong>多类别问题</strong>, 因为我们有多个可能的国家菜系可供选择。给定一批食材，数据会属于这些类别中的哪一个？

Scikit-learn 提供了多种不同的算法来对数据进行分类，具体取决于你要解决的问题类型。在接下来的两节课中，你将了解其中几种算法。

## 练习 - 清理并平衡数据

开始这个项目前，首先要清理数据，并了解如何 <strong>平衡</strong> 数据。从此文件夹根目录中的空白 _notebook.ipynb_ 文件开始。

首先要安装 [imblearn](https://imbalanced-learn.org/stable/)。这是一个 Scikit-learn 软件包，可帮助你更好地平衡数据 (稍后你会进一步了解这项任务).

1. 要安装 `imblearn`，请运行 `pip install`，如下所示：

    ```python
    pip install imblearn
    ```

1. 导入用于导入和可视化数据所需的软件包，同时还要导入 `SMOTE` 来自 `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    现在已准备就绪，接下来可以读取并导入数据。

1. 下一步是导入数据：

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   使用 `read_csv()` 将读取 csv 文件的内容 _cusines.csv_ 并将其放入变量 `df`.

1. 中。检查数据的形状：

    ```python
    df.head()
    ```

   前五行如下所示：

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. 调用以下命令获取有关此数据的信息 `info()`:

    ```python
    df.info()
    ```

    你的输出类似于：

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## 练习 - 了解美食数据

现在，工作开始变得更有趣了。让我们了解各菜系的数据分布 

1. 调用以下命令，将数据绘制为条形图 `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![菜系数据分布](../../../../translated_images/zh-CN/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. 找出每个菜系有多少数据，并将结果打印出来：

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    输出如下所示：

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## 探索食材

现在可以深入研究数据，了解每种菜系的典型食材。你应该清理会造成菜系混淆的重复数据，因此我们来了解一下这个问题。

1. 创建一个函数 `create_ingredient()` ，在 Python 中创建一个食材数据框。这个函数会先删除一个无用的列，然后按数量对食材进行排序：

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   现在可以使用这个函数，了解每种菜系中最常见的十种食材。

1. 调用 `create_ingredient()` 并调用以下命令绘制图表 `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![泰国菜](../../../../translated_images/zh-CN/thai.0269dbab2e78bd38.webp)

1. 对日本菜数据执行相同操作：

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![日本菜](../../../../translated_images/zh-CN/japanese.30260486f2a05c46.webp)

1. 接下来查看中国菜的食材：

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![中国菜](../../../../translated_images/zh-CN/chinese.e62cafa5309f111a.webp)

1. 绘制印度菜食材图：

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![印度菜](../../../../translated_images/zh-CN/indian.2c4292002af1a1f9.webp)

1. 最后，绘制韩国菜食材图：

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![韩国菜](../../../../translated_images/zh-CN/korean.4a4f0274f3d9805a.webp)

1. 现在，调用以下命令删除那些会造成不同菜系之间混淆的常见食材 `drop()`: 

   人人都喜欢米饭、大蒜和生姜!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## 平衡数据集

现在已经清理好数据，使用 [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) ——“合成少数类过采样技术”——来平衡数据。

这只是演示：我们将保存清理后的原始数据，而不是这些合成样本。在接下来的课程中，应先拆分数据，再仅对训练集应用 SMOTE。在拆分之前进行重采样会导致训练样本与测试样本之间的信息泄漏，并可能虚增评估分数。测试集应仅包含原始样本，并保持其自然类别分布。进行交叉验证时，请使用一个 `imblearn` 管道，让 SMOTE 仅在每个训练折内部运行。

1. 调用 `fit_resample()`，这种策略会通过插值生成新样本。

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    平衡数据后，分类结果会更好。想一想二元分类：如果大多数数据属于某个类别，机器学习模型就会更频繁地预测该类别，仅仅因为这个类别的数据更多。平衡数据可以处理偏斜的数据，帮助消除这种不平衡。 

1. 现在可以检查每种食材对应的标签数量：

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    输出如下所示：

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    数据现在干净、平衡，而且非常美味! 

1. 最后一步是合并原始标签与清理后的特征，同时保留未平衡的数据，以供后续课程使用：

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. 你可以使用以下命令再查看一次数据 `cleaned_df.head()` 和 `cleaned_df.info()`。保存一份数据副本，以供后续课程使用：

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    这个全新的 CSV 文件现在可以在 data 根目录中找到。

---

## 🚀挑战

本课程包含几个有趣的数据集。仔细浏览 `data` 文件夹，看看其中是否有适合进行二元或多类别分类的数据集？你会针对这些数据集提出什么问题？

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## 复习与自学

探索 SMOTE 的 API。它最适用于哪些用例？它能解决什么问题？

## 作业 

[探索分类方法](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->