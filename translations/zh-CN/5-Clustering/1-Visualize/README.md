# 聚类简介

聚类是一种 [无监督学习](https://wikipedia.org/wiki/Unsupervised_learning) 方法，它假定数据集未标记，或其输入与预定义的输出不匹配。它使用各种算法筛查未标记的数据，并根据从数据中识别出的模式进行分组。 

[![PSquare 演唱的《No One Like You》](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 点击上方图片观看视频。学习机器学习中的聚类时，不妨欣赏几首尼日利亚舞厅音乐——这是 PSquare 于 2014 年推出的一首广受好评的歌曲。

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### 简介

[聚类](https://doi.org/10.1007/978-0-387-30164-8_124) 对于数据探索非常有用。让我们看看它能否帮助我们发现尼日利亚听众消费音乐的趋势和模式。

✅ 花一分钟想想聚类有哪些用途。在现实生活中，每当你面对一堆待洗衣物，需要分拣家人的衣服时 🧦👕👖🩲，就用到了聚类。在数据科学中，分析用户偏好或确定任何未标记数据集的特征时，也会用到聚类。聚类在某种程度上有助于理清混乱，就像整理袜子抽屉一样。

[![机器学习简介](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 点击上方图片观看视频：MIT 的 John Guttag 将介绍聚类

在专业场景中，聚类可用于确定市场细分，例如判断哪些年龄群体会购买哪些商品。另一种用途是异常检测，比如从信用卡交易数据集中检测欺诈行为。你也可以用聚类在一批医学扫描图像中识别肿瘤。 

✅ 花一分钟想想，你可能在银行、电商或商业场景中如何在实际应用中遇到过聚类。

> 🎓 有趣的是，聚类分析起源于 20 世纪 30 年代的人类学和心理学领域。你能想象它当时可能如何使用吗？

或者，你也可以用它对搜索结果进行分组，例如按购物链接、图片或评论分组。当你拥有一个大型数据集，并希望缩减它、再进行更细致的分析时，聚类就很有用。因此，可以在构建其他模型之前，先用这种技术了解数据。

✅ 将数据整理成簇后，你可以为其分配一个簇 ID。这种技术在保护数据集隐私时很有用：你可以用数据点所属的簇 ID 来指代它，而不是使用更容易泄露身份的信息。你能想到还有哪些理由让你用簇 ID，而不是簇中的其他元素来标识它吗？

通过此 [学习模块深入了解聚类技术](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## 聚类入门

[Scikit-learn 提供了大量](https://scikit-learn.org/stable/modules/clustering.html) 用于执行聚类的方法。具体选择哪种方法取决于你的使用场景。根据文档，每种方法都有不同的优点。下面是 Scikit-learn 支持的方法及其适用场景的简化表格：

| 方法名称                  | 使用场景                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | 通用、归纳式                                             |
| 亲和传播         | 多个大小不均的簇、归纳式                                       |
| 均值漂移                   | 多个大小不均的簇、归纳式                                       |
| 谱聚类          | 少量大小均匀的簇、转导式                                       |
| Ward 层次聚类 | 多个受约束的簇、转导式                               |
| 凝聚聚类     | 多个受约束的簇、非欧几里得距离、转导式               |
| DBSCAN                       | 非平坦几何、大小不均的簇、转导式                       |
| OPTICS                       | 非平坦几何、密度不均的簇、转导式 |
| 高斯混合            | 平坦几何、归纳式                                               |
| BIRCH                        | 含离群值的大型数据集、归纳式                                 |

> 🎓 聚类的创建方式与我们如何将数据点收集成组密切相关。下面来解释一些术语：
>
> 🎓 [“转导式”与“归纳式”](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> 转导推理是根据观测到的训练样本得出的，这些样本映射到特定的测试样本。归纳推理则是根据训练样本推导出一般规则，然后再将这些规则应用于测试样本。 
> 
> 举个例子：假设你有一个只经过部分标记的数据集。其中有些是“黑胶唱片”，有些是“CD”，还有些没有标记。你的任务是为未标记的数据补上标签。如果选择归纳式方法，你会训练一个模型来识别“黑胶唱片”和“CD”，然后将这些标签应用于未标记的数据。这种方法难以对实际上是“盒式磁带”的物品进行分类。另一方面，转导式方法在处理这类未知数据时更有效，因为它会将相似的物品归为一组，然后给整组数据贴上标签。在这个例子中，聚类可能会将物品分成“圆形的音乐物品”和“方形的音乐物品”。 
> 
> 🎓 [“非平坦”与“平坦”几何](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> 根据数学术语，“非平坦”与“平坦”几何指的是使用“平坦” ([欧几里得](https://wikipedia.org/wiki/Euclidean_geometry)) 或“非平坦” (非欧几里得) 几何方法来测量点之间的距离。 
>
>此处的“平坦”指欧几里得几何 (其中一部分会作为“平面”几何来教授)；“非平坦”则指非欧几里得几何。几何学与机器学习有什么关系？这两个领域都以数学为基础，因此必然有一种共同的方法来测量簇中点与点之间的距离；根据数据的性质，可以用“平坦”或“非平坦”的方式来测量。 [欧几里得距离](https://wikipedia.org/wiki/Euclidean_distance) 是两点之间线段的长度。 [非欧几里得距离](https://wikipedia.org/wiki/Non-Euclidean_geometry) 沿曲线测量。如果将数据可视化后发现它似乎不在平面上，你可能需要使用专门的算法来处理它。
>
![平坦与非平坦几何信息图](../../../../translated_images/zh-CN/flat-nonflat.d1c8c6e2a96110c1.webp)
> 信息图作者： [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [“距离”](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> 簇由其距离矩阵定义，例如点与点之间的距离。距离可以通过几种方式测量。欧几里得簇由点值的平均值定义，并包含一个“质心”或中心点。因此，距离是根据各点到该质心的距离来测量的。非欧几里得距离对应“簇中心点”，即与其他点距离最近的点。簇中心点也可以用不同方式定义。
> 
> 🎓 [“受约束”](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [受约束聚类](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) 将“半监督”学习引入这种无监督方法。点与点之间的关系会被标记为“不能连接”或“必须连接”，从而对数据集施加一些规则。
>
>举个例子：如果让算法自由处理一批未标记或部分标记的数据，它生成的簇可能质量不佳。在上面的例子中，簇可能会把“圆形的音乐物品”“方形的音乐物品”“三角形物品”和“饼干”分在一起。如果设置一些约束或规则， (“物品必须由塑料制成”“物品必须能够发出音乐”) 就可以帮助“约束”算法，使其做出更好的选择。
> 
> 🎓“密度”
> 
> “嘈杂”的数据被认为是“密集”的。检查各个簇中的点间距离后，可能会发现密度各不相同，也就是有的簇更“拥挤”。因此，需要使用适当的聚类方法来分析这类数据。 [本文](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) 展示了使用 K-Means 聚类与 HDBSCAN 算法探索密度不均的嘈杂数据集时，两者之间的区别。

## 聚类算法

聚类算法有 100 多种，具体使用哪一种取决于手头数据的性质。下面介绍几种主要算法：

- <strong>层次聚类</strong>. 如果根据某个对象与附近对象的接近程度，而不是与较远对象的接近程度来对其分类，就会根据簇中各成员与其他对象之间的距离形成簇。Scikit-learn 的凝聚聚类属于层次聚类。

   ![层次聚类信息图](../../../../translated_images/zh-CN/hierarchical.bf59403aa43c8c47.webp)
   > 信息图作者： [Dasani Madipalli](https://twitter.com/dasani_decoded)

- <strong>质心聚类</strong>. 这种广受欢迎的算法要求先选择“k”，也就是要形成的簇的数量；之后，算法会确定簇的中心点，并将周围的数据归入该簇。 [K-means 聚类](https://wikipedia.org/wiki/K-means_clustering) 是质心聚类的一种流行算法。中心由最近的均值确定，因此得名。该算法会使簇内的平方距离最小化。

   ![质心聚类信息图](../../../../translated_images/zh-CN/centroid.097fde836cf6c918.webp)
   > 信息图作者： [Dasani Madipalli](https://twitter.com/dasani_decoded)

- <strong>基于分布的聚类</strong>. 基于统计建模，基于分布的聚类会计算某个数据点属于某个簇的概率，并据此分配该数据点。高斯混合方法属于这一类。

- <strong>基于密度的聚类</strong>. 根据数据点的密度，或它们彼此聚集的程度，将其分配到各个簇中。远离群体的数据点会被视为离群值或噪声。DBSCAN、Mean-shift 和 OPTICS 都属于这种聚类方法。

- <strong>基于网格的聚类</strong>. 对于多维数据集，会先创建一个网格，再将数据划分到网格的各个单元中，从而形成簇。

## 练习——对数据进行聚类

通过恰当的可视化可以大大提升聚类技术的效果，所以让我们开始可视化音乐数据吧。通过本练习，我们将判断哪些聚类方法最适合这类数据。

1. 打开此 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) 文件。

1. 导入 `Seaborn` 用于良好数据可视化的软件包。

    ```python
    !pip install seaborn
    ```

1. 追加来自 [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv)的歌曲数据。加载包含一些歌曲信息的数据框。导入相关库并输出数据，为探索数据做好准备：

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    查看数据的前几行：

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. 通过调用以下内容获取有关数据框的信息 `info()`:

    ```python
    df.info()
    ```

   输出如下所示：

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 530 entries, 0 to 529
    Data columns (total 16 columns):
     #   Column            Non-Null Count  Dtype  
    ---  ------            --------------  -----  
     0   name              530 non-null    object 
     1   album             530 non-null    object 
     2   artist            530 non-null    object 
     3   artist_top_genre  530 non-null    object 
     4   release_date      530 non-null    int64  
     5   length            530 non-null    int64  
     6   popularity        530 non-null    int64  
     7   danceability      530 non-null    float64
     8   acousticness      530 non-null    float64
     9   energy            530 non-null    float64
     10  instrumentalness  530 non-null    float64
     11  liveness          530 non-null    float64
     12  loudness          530 non-null    float64
     13  speechiness       530 non-null    float64
     14  tempo             530 non-null    float64
     15  time_signature    530 non-null    int64  
    dtypes: float64(8), int64(4), object(4)
    memory usage: 66.4+ KB
    ```

1. 通过调用以下内容再次检查空值 `isnull()` 并确认总和为 0：

    ```python
    df.isnull().sum()
    ```

    看起来不错：

    ```output
    name                0
    album               0
    artist              0
    artist_top_genre    0
    release_date        0
    length              0
    popularity          0
    danceability        0
    acousticness        0
    energy              0
    instrumentalness    0
    liveness            0
    loudness            0
    speechiness         0
    tempo               0
    time_signature      0
    dtype: int64
    ```

1. 描述数据：

    ```python
    df.describe()
    ```

    |       | release_date | 长度      | 人气 | 舞蹈性 | 原声度 | 能量   | 器乐度 | 现场感 | 响度  | 语音性 | 速度      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | 计数 | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | 均值  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | 标准差   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | 最小值   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | 最大值   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 如果我们使用的是聚类这种不需要标记数据的无监督方法，为什么还要用标签展示这些数据？在数据探索阶段，标签很有用，但聚类算法并不需要标签才能运行。你也可以删除列标题，改用列号来指代数据。 

查看数据的大致取值。请注意，人气可能为“0”，这表示歌曲没有排名。我们很快就会删除这些数据。

1. 使用条形图找出最受欢迎的流派：

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![最受欢迎](../../../../translated_images/zh-CN/popular.9c48d84b3386705f.webp)

✅ 如果想查看更多排名靠前的值，可以将 top `[:5]` 设为更大的值，或者删除它以查看全部数据。

请注意，如果排名第一的流派显示为“Missing”，那就表示 Spotify 没有对其进行分类，因此我们把它删除。

1. 通过筛选来删除缺失数据

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    现在再次检查流派：

    ![most popular](../../../../translated_images/zh-CN/all-genres.1d56ef06cefbfcd6.webp)

1. 前三大流派在这个数据集中占据了绝大部分。让我们重点关注 `afro dancehall`, `afropop`，以及 `nigerian pop`，另外筛选数据集，删除人气值为 0 的所有项目 (这表示它在数据集中没有被归类为具有人气，因此就我们的目的而言，可以视为噪声):

    ```python
    # value_counts() lists genres from most to least common; keep the names of the top three
    top_genres = df['artist_top_genre'].value_counts().index[:3]
    # Keep rows in one of those genres (isin) that also have a popularity above 0
    df = df[df['artist_top_genre'].isin(top_genres) & (df['popularity'] > 0)]
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

1. 快速检查一下数据之间是否存在特别强的相关性：

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![相关性](../../../../translated_images/zh-CN/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

这个数据集中，歌曲的感知人气和舞蹈性是否存在某种趋同现象？FacetGrid 显示，无论流派如何，数据点都排列成同心圆。对于这种流派，尼日利亚人的品味是否会在某个舞蹈性水平上趋于一致？  

✅ 尝试不同的数据点 (能量、响度、语音性) 以及更多或不同的音乐流派。你能发现什么？查看 `df.describe()` 表格，了解数据点的大致分布。

### 练习 - 数据分布

根据人气来看，人们对这三种流派的舞蹈性的感知是否存在显著差异？

1. 沿给定的 x 轴和 y 轴，检查排名前三的流派在人气和舞蹈性方面的数据分布。

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    你可以发现数据点围绕一个大致的趋同点形成同心圆，从而展示其分布情况。

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/zh-CN/distribution.9be11df42356ca95.webp)

1. 创建散点图：

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    使用相同坐标轴绘制散点图，也能看出类似的趋同模式

    ![Facetgrid](../../../../translated_images/zh-CN/facetgrid.9b2e65ce707eba1f.webp)

一般来说，在聚类任务中，你可以用散点图展示数据簇，因此掌握这种可视化方式非常有用。在下一课中，我们将使用这些经过筛选的数据进行 k-means 聚类，从中发现一些以有趣方式相互重叠的群组。

---

## 🚀挑战

为下一课做准备，请制作一张图表，介绍你可能会在生产环境中发现并使用的各种聚类算法。聚类试图解决哪些类型的问题？

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## 复习与自主学习

正如我们所学，在应用聚类算法之前，最好先了解数据集的性质。关于这个主题的更多内容，请阅读 [此处](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[这篇实用文章](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) 将介绍在不同数据形状下，各种聚类算法的不同表现方式。

## 作业

[研究其他用于聚类的可视化方法](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->