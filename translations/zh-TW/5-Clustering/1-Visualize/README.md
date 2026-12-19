# 聚類簡介

聚類是一種 [非監督式學習](https://wikipedia.org/wiki/Unsupervised_learning) ，其前提是資料集沒有標籤，或輸入資料未與預先定義的輸出相對應。它會使用各種演算法處理未標記的資料，並根據資料中辨識出的模式進行分組。 

[![PSquare 的《No One Like You》](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 點擊上方圖片觀看影片。在學習機器學習中的聚類時，不妨欣賞幾首奈及利亞舞廳音樂——這是 PSquare 於 2014 年推出的一首高評價歌曲。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### 簡介

[聚類](https://doi.org/10.1007/978-0-387-30164-8_124) 對探索資料非常有用。讓我們看看它能否協助我們找出奈及利亞聽眾消費音樂的趨勢與模式。

✅ 花一分鐘想想聚類有哪些用途。現實生活中，只要你面對一堆待洗衣物，並需要分出家人的衣服🧦👕👖🩲，就會用到聚類。在資料科學中，分析使用者偏好或判斷未標記資料集的特性時，也會用到聚類。某種程度上，聚類能幫助我們理清混亂，就像整理襪子抽屜一樣。

[![機器學習簡介](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 點擊上方圖片觀看影片：MIT 的 John Guttag 介紹聚類

在專業領域中，聚類可用來判斷市場區隔，例如了解哪些年齡層會購買哪些商品。另一種用途是異常偵測，例如從信用卡交易資料集中偵測詐欺。你也可以利用聚類，從一批醫療掃描影像中找出腫瘤。 

✅ 花一分鐘想想，你可能曾在銀行、電子商務或商業情境中，在哪些地方遇過「實際應用」的聚類。

> 🎓 有趣的是，集群分析起源於 1930 年代的人類學與心理學領域。你能想像它當時可能如何運用嗎？

你也可以用它來分組搜尋結果，例如購物連結、圖片或評論。當你有大型資料集，想要縮減資料並進行更細緻的分析時，聚類就很有用。因此，在建立其他模型之前，可以先用這項技術了解資料。

✅ 將資料整理成集群後，你可以為它指定一個集群 ID。這項技術在保護資料集隱私時也很有用；你可以用集群 ID 來指稱資料點，而不是使用更容易識別個人身分的資料。你還想得到其他理由，說明為什麼會用集群 ID，而非集群中的其他元素來識別資料嗎？

透過這個模組，深入了解聚類技術 [學習模組](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## 聚類入門

[Scikit-learn 提供了大量](https://scikit-learn.org/stable/modules/clustering.html) 聚類方法。你選擇的方法取決於使用情境。根據說明文件，每種方法都有不同優點。以下是 Scikit-learn 支援的方法及其適用情境的簡化表格：

| 方法名稱                  | 使用情境                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | 通用、歸納式                                             |
| Affinity propagation         | 多個、不均勻的集群，歸納式                                       |
| Mean-shift                   | 多個、不均勻的集群，歸納式                                       |
| Spectral clustering          | 少數、均勻的集群，傳導式                                       |
| Ward 階層式聚類 | 多個、受限的集群，傳導式                               |
| Agglomerative clustering     | 多個、受限的集群；非歐幾里得距離，傳導式               |
| DBSCAN                       | 非平坦幾何、不均勻的集群，傳導式                       |
| OPTICS                       | 非平坦幾何、密度不一的不均勻集群，傳導式 |
| Gaussian mixtures            | 平坦幾何，歸納式                                               |
| BIRCH                        | 含離群值的大型資料集，歸納式                                 |

> 🎓 建立集群的方式，與我們如何將資料點集合成組息息相關。讓我們來了解一些術語：
>
> 🎓 [「傳導式」與「歸納式」](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> 傳導式推論是從觀察到的訓練案例推導而來，這些案例會對應到特定的測試案例。歸納式推論則是從訓練案例推導出一般規則，再將這些規則套用到測試案例。 
> 
> 舉例來說：假設你有一個只標記了一部分的資料集。有些項目是「黑膠唱片」，有些是「CD」，有些則是空白。你的工作是為空白項目加上標籤。如果選擇歸納式方法，你會訓練模型辨識「黑膠唱片」和「CD」，再將這些標籤套用到未標記的資料。這種方法無法妥善分類實際上是「卡帶」的項目。另一方面，傳導式方法能更有效地處理這些未知資料，因為它會先將相似項目分組，再為群組加上標籤。在這個例子中，集群可能會反映「圓形的音樂物品」和「方形的音樂物品」。 
> 
> 🎓 [「非平坦」與「平坦」幾何](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> 源自數學術語，「非平坦幾何」與「平坦幾何」指的是以「平坦」的方式測量點之間的距離，或以 ([歐幾里得](https://wikipedia.org/wiki/Euclidean_geometry)) 或「非平坦」的方式 (非歐幾里得) 幾何方法來測量。 
>
>在這個情境中，「平坦」指的是歐幾里得幾何 (其中部分內容會以「平面」幾何的形式教授)；而非平坦則指非歐幾里得幾何。幾何和機器學習有什麼關係？這兩個領域都以數學為基礎，因此必然有共同的方法來測量集群中各點之間的距離。視資料的性質而定，這些距離可以用「平坦」或「非平坦」的方式測量。 [歐幾里得距離](https://wikipedia.org/wiki/Euclidean_distance) 是以兩點之間線段的長度來測量。 [非歐幾里得距離](https://wikipedia.org/wiki/Non-Euclidean_geometry) 是沿著曲線測量的。如果將資料視覺化後，發現它似乎不位於平面上，你可能需要使用專門的演算法來處理。
>
![平坦與非平坦幾何資訊圖表](../../../../translated_images/zh-TW/flat-nonflat.d1c8c6e2a96110c1.webp)
> 資訊圖表作者： [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [「距離」](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> 集群是由其距離矩陣定義的，例如點與點之間的距離。這些距離有幾種測量方式。歐幾里得集群是以點值的平均值來定義，並包含一個「質心」或中心點。因此，距離是以到該質心的距離來測量。非歐幾里得距離則使用「集群中心點」，也就是最接近其他點的點。集群中心點可以用多種方式定義。
> 
> 🎓 [「受限」](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [受限式聚類](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) 將「半監督式」學習引入這種非監督式方法。點與點之間的關係會標示為「不可連結」或「必須連結」，藉此對資料集施加一些規則。
>
>舉例來說：如果讓演算法自由處理一批未標記或半標記的資料，產生的集群品質可能不佳。在上面的例子中，集群可能會將「圓形的音樂物品」、「方形的音樂物品」、「三角形物品」和「餅乾」分在一起。如果設定一些限制或規則， (「物品必須由塑膠製成」、「物品必須能發出音樂」) 就能協助「限制」演算法，讓它做出更好的選擇。
> 
> 🎓「密度」
> 
> 「含雜訊」的資料被視為「密集」。仔細檢視後，集群中各點之間的距離可能顯示資料有不同程度的密集，也就是「擁擠」；因此，需要使用適當的聚類方法來分析這些資料。 [這篇文章](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) 說明了使用 K-Means 聚類與 HDBSCAN 演算法探索集群密度不均的含雜訊資料集時，兩者有何不同。

## 聚類演算法

聚類演算法超過 100 種，實際使用哪一種取決於手邊資料的性質。以下介紹幾種主要演算法：

- <strong>階層式聚類</strong>. 如果物件是依據與附近物件的接近程度，而非與較遠物件的接近程度來分類，便會根據集群成員彼此之間及與其他物件之間的距離來形成集群。Scikit-learn 的凝聚式聚類屬於階層式聚類。

   ![階層式聚類資訊圖表](../../../../translated_images/zh-TW/hierarchical.bf59403aa43c8c47.webp)
   > 資訊圖表作者： [Dasani Madipalli](https://twitter.com/dasani_decoded)

- <strong>質心式聚類</strong>. 這種熱門演算法需要先選擇「k」，也就是要形成的集群數量。接著，演算法會找出集群的中心點，並將周圍的資料聚集到該點附近。 [K-means 聚類](https://wikipedia.org/wiki/K-means_clustering) 是質心式聚類的一種熱門方法。中心點由最近的平均值決定，因此得名。它會將集群的平方距離降至最低。

   ![質心式聚類資訊圖表](../../../../translated_images/zh-TW/centroid.097fde836cf6c918.webp)
   > 資訊圖表作者： [Dasani Madipalli](https://twitter.com/dasani_decoded)

- <strong>分布式聚類</strong>. 分布式聚類以統計模型為基礎，著重於判斷資料點屬於某個集群的機率，並據此指派集群。Gaussian mixture 方法屬於此類。

- <strong>密度式聚類</strong>. 資料點會依據其密度，也就是彼此聚集的程度來指派至各個集群。遠離群組的資料點會被視為離群值或雜訊。DBSCAN、Mean-shift 和 OPTICS 都屬於此類聚類方法。

- <strong>網格式聚類</strong>. 對於多維資料集，會建立網格並將資料分配到網格的儲存格中，藉此形成集群。

## 練習——將資料分群

適當的視覺化能大幅提升聚類技術的效果，因此讓我們從視覺化音樂資料開始。這項練習會幫助我們判斷，針對這些資料的性質，最適合使用哪種聚類方法。

1. 開啟此資料夾中的 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) 檔案。

1. 匯入 `Seaborn` 套件，以便進行良好的資料視覺化。

    ```python
    !pip install seaborn
    ```

1. 從 [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv)附加歌曲資料。載入包含歌曲相關資料的 dataframe。匯入程式庫並輸出資料，準備探索這些資料：

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    查看資料的前幾行：

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. 取得資料框的相關資訊，呼叫 `info()`:

    ```python
    df.info()
    ```

   輸出如下：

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

1. 呼叫以下內容，再次確認是否有空值 `isnull()` 並確認總和為 0：

    ```python
    df.isnull().sum()
    ```

    看起來不錯：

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

1. 描述資料：

    ```python
    df.describe()
    ```

    |       | release_date | length      | popularity | danceability | acousticness | energy   | instrumentalness | liveness | loudness  | speechiness | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | count | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | mean  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | std   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | min   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | max   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 如果我們使用的是分群這種不需要標記資料的非監督式方法，為什麼要顯示帶有標籤的資料？在資料探索階段，這些標籤很方便，但分群演算法不需要它們也能運作。你也可以移除欄標題，改用欄位編號來指稱資料。 

查看資料的大致數值。請注意，人氣值可能是「0」，表示這些歌曲沒有排名。稍後我們會移除這些項目。

1. 使用長條圖找出最受歡迎的類型：

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![最受歡迎](../../../../translated_images/zh-TW/popular.9c48d84b3386705f.webp)

✅ 若想查看更多排名靠前的值，請將 top `[:5]` 設為較大的值，或移除它以查看全部。

請注意，如果排名第一的類型標示為「Missing」，代表 Spotify 未將它分類，因此我們來把它移除。

1. 篩選並移除缺失資料

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    現在再次檢查類型：

    ![most popular](../../../../translated_images/zh-TW/all-genres.1d56ef06cefbfcd6.webp)

1. 排名前三的類型在這個資料集中占了絕大多數。我們來聚焦於 `afro dancehall`, `afropop`，以及 `nigerian pop`，另外篩選資料集，移除人氣值為 0 的項目 (也就是資料集中未獲得人氣評分的項目；就我們的用途而言，可以視為雜訊):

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

1. 快速檢查資料是否有任何特別強的相關性：

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![相關性](../../../../translated_images/zh-TW/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

這個資料集中的歌曲，其主觀感受的人氣與舞蹈適合度之間是否有任何趨同性？FacetGrid 顯示有一些同心圓彼此對齊，不受類型影響。奈及利亞聽眾對這類音樂的喜好，會不會在某個舞蹈適合度程度上趨於一致？  

✅ 試試不同的資料點 (energy、loudness、speechiness) 以及更多或不同的音樂類型。你能發現什麼？看看 `df.describe()` 表格，了解資料點的大致分布情形。

### 練習 - 資料分布

根據人氣來看，這三種類型在舞蹈適合度的感受上是否有顯著差異？

1. 檢視排名前三的類型資料，觀察它們在指定 x 軸和 y 軸上的人氣與舞蹈適合度分布。

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    你可以看到圍繞著大致趨同點的同心圓，呈現資料點的分布情形。

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/zh-TW/distribution.9be11df42356ca95.webp)

1. 建立散佈圖：

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    以相同座標軸繪製的散佈圖，也呈現出類似的趨同模式

    ![Facetgrid](../../../../translated_images/zh-TW/facetgrid.9b2e65ce707eba1f.webp)

一般來說，分群時可以使用散佈圖呈現資料群集，因此熟悉這種視覺化方式非常實用。在下一堂課中，我們會使用這份篩選後的資料進行 k-means 分群，找出資料中以有趣方式重疊的群組。

---

## 🚀挑戰

為下一堂課做準備，請製作一張圖表，介紹你可能會在正式環境中探索及使用的各種分群演算法。分群試圖解決哪些問題？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## 複習與自學

如同我們所學，在套用分群演算法之前，先了解資料集的特性是個好主意。請在以下連結閱讀更多相關內容： [此處](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[這篇實用的文章](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) 將引導你了解不同分群演算法在面對各種資料形狀時的行為方式。

## 作業

[研究其他用於分群的視覺化方式](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->