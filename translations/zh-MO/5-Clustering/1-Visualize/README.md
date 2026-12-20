# 聚類簡介

聚類是一種 [非監督式學習](https://wikipedia.org/wiki/Unsupervised_learning) ，它假設資料集沒有標籤，或輸入資料與預先定義的輸出資料並不匹配。聚類會使用各種演算法分析未標記的資料，並根據從資料中辨識出的模式進行分組。 

[![PSquare 的《No One Like You》](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 點擊上方圖片觀看影片。學習機器學習中的聚類時，不妨欣賞一些尼日利亞舞廳音樂——這是 PSquare 於 2014 年推出的一首高評價歌曲。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### 簡介

[聚類](https://doi.org/10.1007/978-0-387-30164-8_124) 對探索資料非常有用。看看它能否幫助我們發現尼日利亞聽眾消費音樂的趨勢和模式。

✅ 花一分鐘想想聚類的用途。日常生活中，當你面對一堆待洗衣物，需要把家人的衣服分類時 🧦👕👖🩲，就會用到聚類。在數據科學中，分析使用者偏好，或判斷任何未標記資料集的特徵時，也會用到聚類。某程度上，聚類有助理清混亂，就像整理襪子抽屜一樣。

[![機器學習簡介](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 點擊上方圖片觀看影片：MIT 的 John Guttag 介紹聚類

在專業環境中，聚類可用於判斷市場細分情況，例如了解哪些年齡組別會購買哪些商品。另一種用途是異常偵測，例如從信用卡交易資料集中偵測欺詐。你也可以使用聚類，從一批醫學掃描圖像中找出腫瘤。 

✅ 花一分鐘想想，你可能曾在哪些實際情境中接觸過聚類，例如銀行、電子商務或商業環境。

> 🎓 有趣的是，聚類分析起源於 1930 年代的人類學和心理學領域。你能想像當時人們會如何使用它嗎？

你也可以用聚類來整理搜尋結果，例如按購物連結、圖片或評論分類。當你有大型資料集，想要縮減資料並進行更深入細緻的分析時，聚類就很有用。因此，在建立其他模型之前，可以先用這種技術了解資料。

✅ 將資料整理成群集後，你會為它指定一個群集 ID。若要保護資料集的私隱，這種技術也很有用；你可以改為用群集 ID 指代某個資料點，而非使用更容易識別身分的資料。你能想到其他原因，解釋為何要用群集 ID，而不是群集中的其他元素來識別它嗎？

透過這個課程模組，進一步了解聚類技術： [學習模組](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## 聚類入門

[Scikit-learn 提供大量](https://scikit-learn.org/stable/modules/clustering.html) 聚類方法。你選用的方法取決於使用情境。根據說明文件，每種方法都有不同優點。以下是 Scikit-learn 支援的方法及其適用情境的簡化表格：

| 方法名稱                  | 使用情境                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | 一般用途、歸納式                                             |
| 親和力傳播         | 多個、不均勻的群集、歸納式                                       |
| Mean-shift                   | 多個、不均勻的群集、歸納式                                       |
| 譜聚類          | 少量、均勻的群集、轉導式                                       |
| Ward 階層式聚類 | 多個、受約束的群集、轉導式                               |
| 凝聚式聚類     | 多個、受約束、非歐幾里得距離、轉導式               |
| DBSCAN                       | 非平坦幾何形狀、不均勻的群集、轉導式                       |
| OPTICS                       | 非平坦幾何形狀、密度不一的群集、轉導式 |
| 高斯混合模型            | 平坦幾何形狀、歸納式                                               |
| BIRCH                        | 含離群值的大型資料集、歸納式                                 |

> 🎓 群集的建立方式，與我們如何將資料點集合並分組有很大關係。讓我們來了解一些術語：
>
> 🎓 [「轉導式」與「歸納式」](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> 轉導式推論是根據觀察到的訓練案例推導而來，並對應至特定測試案例。歸納式推論則是根據訓練案例推導一般規則，然後才將這些規則應用於測試案例。 
> 
> 舉例來說：想像你有一個只標記了部分資料的資料集。有些項目是「黑膠唱片」，有些是「CD」，有些則是空白。你的工作是為空白項目加上標籤。如果採用歸納式方法，你會訓練模型辨認「黑膠唱片」和「CD」，再將這些標籤套用至未標記資料。這種方法難以將實際上的「卡式帶」分類。相較之下，轉導式方法能更有效處理這些未知資料，因為它會先將相似項目分組，再為群組加上標籤。在這種情況下，群集可能代表「圓形的音樂物品」和「方形的音樂物品」。 
> 
> 🎓 [「非平坦」與「平坦」幾何形狀](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> 「非平坦」與「平坦」幾何形狀源自數學術語，指的是以「平坦」的 ([歐幾里得](https://wikipedia.org/wiki/Euclidean_geometry)) 或「非平坦」的 (非歐幾里得) 幾何方法來量度點與點之間的距離。 
>
>這裡的「平坦」指歐幾里得幾何 (其中部分內容會以「平面」幾何教授)；而「非平坦」則指非歐幾里得幾何。幾何與機器學習有甚麼關係？這兩個領域都以數學為基礎，因此必定有共同的方法來量度群集中各點之間的距離。視乎資料的性質，可以用「平坦」或「非平坦」的方式量度。 [歐幾里得距離](https://wikipedia.org/wiki/Euclidean_distance) 是兩點之間線段的長度。 [非歐幾里得距離](https://wikipedia.org/wiki/Non-Euclidean_geometry) 則沿曲線量度。如果將資料視覺化後，發現它似乎不在平面上，你可能需要使用專門的演算法來處理。
>
![平坦與非平坦幾何資訊圖](../../../../translated_images/zh-MO/flat-nonflat.d1c8c6e2a96110c1.webp)
> 資訊圖由 [Dasani Madipalli 製作](https://twitter.com/dasani_decoded)
> 
> 🎓 [「距離」](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> 群集由其距離矩陣定義，例如各點之間的距離。距離可以用幾種方式量度。歐幾里得群集以點值的平均值定義，並包含一個「質心」或中心點。因此，距離是以到該質心的距離量度。非歐幾里得距離則涉及「群集中心點」（clustroid），也就是最接近其他點的點。群集中心點也有多種定義方式。
> 
> 🎓 [「受約束」](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [受約束聚類](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) 將「半監督式」學習引入這種非監督式方法。各點之間的關係會標記為「不能連結」或「必須連結」，從而為資料集施加一些規則。
>
>舉例來說：如果讓演算法自由處理一批未標記或部分標記的資料，所產生的群集可能品質欠佳。在上面的例子中，群集可能會將資料分為「圓形的音樂物品」、「方形的音樂物品」、「三角形物品」和「餅乾」。如果提供一些限制或規則，要求演算法遵守 (「物品必須由塑膠製成」、「物品必須能夠發出音樂」) 就能幫助「限制」演算法，讓它作出更好的選擇。
> 
> 🎓「密度」
> 
> 「嘈雜」的資料會被視為「密集」。檢視各群集中的點與點之間的距離後，可能會發現資料密度有高有低，也就是有些地方更「擁擠」，因此需要使用合適的聚類方法來分析這些資料。 [這篇文章](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) 說明了使用 K-Means 聚類與 HDBSCAN 演算法探索群集密度不均的嘈雜資料集時，兩者有何分別。

## 聚類演算法

聚類演算法超過 100 種，如何使用取決於手頭資料的性質。讓我們討論幾種主要方法：

- <strong>階層式聚類</strong>. 如果物件是根據與附近物件的接近程度，而不是與較遠物件的接近程度來分類，群集便會根據成員彼此之間的距離形成。Scikit-learn 的凝聚式聚類屬於階層式聚類。

   ![階層式聚類資訊圖](../../../../translated_images/zh-MO/hierarchical.bf59403aa43c8c47.webp)
   > 資訊圖由 [Dasani Madipalli 製作](https://twitter.com/dasani_decoded)

- <strong>質心聚類</strong>. 這種熱門演算法需要選定「k」，即要形成的群集數量。之後，演算法會找出群集的中心點，並將周邊資料聚集起來。 [K-means 聚類](https://wikipedia.org/wiki/K-means_clustering) 是常見的質心聚類方法。中心點由最近的平均值決定，因此得名。群集內的平方距離會被最小化。

   ![質心聚類資訊圖](../../../../translated_images/zh-MO/centroid.097fde836cf6c918.webp)
   > 資訊圖由 [Dasani Madipalli 製作](https://twitter.com/dasani_decoded)

- <strong>分佈式聚類</strong>. 分佈式聚類以統計建模為基礎，著重判斷某個資料點屬於某個群集的機率，並據此進行分類。高斯混合方法便屬於這一類。

- <strong>密度式聚類</strong>. 資料點會根據密度，或彼此聚集的情況分配至不同群集。遠離群組的資料點會被視為離群值或雜訊。DBSCAN、Mean-shift 和 OPTICS 都屬於這類聚類方法。

- <strong>網格式聚類</strong>. 對於多維資料集，會先建立網格，再將資料分配到網格的各個儲存格中，從而形成群集。

## 練習——將資料分群

適當的視覺化能大大提升聚類技術的效果，因此讓我們開始將音樂資料視覺化。這項練習會幫助我們判斷，哪種聚類方法最適合這些資料的特性。

1. 開啟此資料夾中的 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) 檔案。

1. 匯入 `Seaborn` 套件，以便進行良好的資料視覺化。

    ```python
    !pip install seaborn
    ```

1. 從 [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv)匯入歌曲資料。載入包含歌曲資料的資料框。匯入程式庫並輸出資料，為探索資料做好準備：

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    查看資料的首幾行：

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. 取得一些有關資料框的資訊，呼叫 `info()`:

    ```python
    df.info()
    ```

   輸出結果如下：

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

1. 透過呼叫再次檢查是否有空值 `isnull()` 並確認總和為 0：

    ```python
    df.isnull().sum()
    ```

    看來不錯：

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

1. 描述數據：

    ```python
    df.describe()
    ```

    |       | release_date | 長度      | 受歡迎程度 | 舞蹈性 | 原聲度 | 能量   | 純器樂度 | 現場感 | 響度  | 語音性 | 速度      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | 計數 | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | 平均值  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | 標準差   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | 最小值   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | 最大值   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 如果我們正在使用聚類這種不需要已標記數據的非監督式方法，為甚麼要以標籤顯示這些數據？在數據探索階段，標籤很有用，但聚類演算法並不需要它們也能運作。你也可以移除欄標題，改用欄編號來識別數據。 

看看數據的大致數值。請注意，受歡迎程度可以是「0」，代表歌曲沒有排名。我們稍後會將這些歌曲移除。

1. 使用條形圖找出最受歡迎的音樂類型：

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![最受歡迎](../../../../translated_images/zh-MO/popular.9c48d84b3386705f.webp)

✅ 如果想查看更多排名靠前的項目，請將 top `[:5]` 改成較大的值，或移除它以查看全部。

請注意，若排名第一的音樂類型標示為「Missing」，表示 Spotify 並未為它分類，因此我們將它移除。

1. 篩選並移除缺失數據

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    現在再次檢查音樂類型：

    ![most popular](../../../../translated_images/zh-MO/all-genres.1d56ef06cefbfcd6.webp)

1. 排名前三的音樂類型在這個數據集中遠遠佔據主導地位。我們集中分析 `afro dancehall`, `afropop`和 `nigerian pop`，並進一步篩選數據集，移除受歡迎程度為 0 的項目 (這表示它們在數據集中沒有受歡迎程度分類；就我們的用途而言，可視為雜訊):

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

1. 快速測試一下，看看數據之間是否存在特別強的相關性：

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![相關性](../../../../translated_images/zh-MO/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

在這個數據集中，歌曲的感知受歡迎程度與舞蹈性是否有任何趨同現象？FacetGrid 顯示有一些同心圓排列在一起，而且不受音樂類型影響。對這種音樂類型而言，尼日利亞人的品味是否會在某個舞蹈性水平上趨於一致？  

✅ 試試不同的數據點 (energy、loudness、speechiness) 以及更多或不同的音樂類型。你能發現甚麼？看看 `df.describe()` 表格，了解數據點的大致分佈。

### 練習 — 數據分佈

根據受歡迎程度，這三種音樂類型在舞蹈性的感知上是否有顯著差異？

1. 查看排名前三的音樂類型在受歡迎程度和舞蹈性上的數據分佈，並以指定的 x 軸和 y 軸呈現。

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    你可以在大致的趨同點周圍看到同心圓，呈現數據點的分佈。

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/zh-MO/distribution.9be11df42356ca95.webp)

1. 建立散佈圖：

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    以相同座標軸繪製的散佈圖呈現出類似的趨同模式

    ![Facetgrid](../../../../translated_images/zh-MO/facetgrid.9b2e65ce707eba1f.webp)

一般而言，在聚類中，你可以使用散佈圖呈現數據群集，因此熟練掌握這類視覺化方式非常有用。在下一課，我們會使用這些經過篩選的數據，透過 k-means 聚類找出其中以有趣方式重疊的群組。

---

## 🚀挑戰

為下一課作準備，請製作一張圖表，介紹你可能會在正式環境中發現和使用的各種聚類演算法。聚類要解決的是哪類問題？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## 複習與自學

正如我們所學，在套用聚類演算法之前，先了解數據集的特性是個好主意。請在 [此處](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[這篇實用文章](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) 會逐步介紹在不同數據形狀下，各種聚類演算法的不同表現方式。

## 作業

[研究其他用於聚類的視覺化方式](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->