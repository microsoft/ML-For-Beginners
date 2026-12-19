# 分群簡介

分群是一種 [無監督式學習](https://wikipedia.org/wiki/Unsupervised_learning) ，其假設資料集沒有標籤，或輸入資料未與預先定義的輸出配對。分群會使用各種演算法整理未標記的資料，並根據資料中辨識出的模式進行分組。 

[![No One Like You by PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 按一下上方圖片觀看影片。學習以分群進行機器學習時，不妨欣賞一些尼日利亞舞廳音樂——這是 PSquare 於 2014 年推出、廣受好評的歌曲。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### 簡介

[分群](https://doi.org/10.1007/978-0-387-30164-8_124) 對探索資料非常有用。看看它能否幫助我們發現尼日利亞聽眾消費音樂的趨勢和模式。

✅ 花一點時間想想分群的用途。現實生活中，每當你有一堆洗好的衣物，需要把家人的衣服分類時，分群就派上用場 🧦👕👖🩲。在資料科學中，分析使用者的喜好或判斷未標記資料集的特徵時，也會用到分群。分群在某程度上有助理清混亂的事物，就像整理襪子抽屜一樣。

[![機器學習簡介](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 按一下上方圖片觀看影片：MIT 的 John Guttag 介紹分群

在專業場合，分群可用於市場細分，例如判斷哪些年齡組別會購買哪些商品。另一個用途是異常偵測，例如從信用卡交易資料集中偵測詐騙。你也可以利用分群，在一批醫學掃描影像中找出腫瘤。 

✅ 花一點時間想想你可能曾在現實生活中的銀行、電子商貿或商業情境中遇到分群。

> 🎓 有趣的是，分群分析於 1930 年代起源於人類學和心理學領域。你能想像當時可能如何運用它嗎？

另外，你也可以用它來將搜尋結果分組，例如按購物連結、圖片或評論分類。當你有大型資料集，想縮減資料集並進行更細緻的分析時，分群就很有用。因此，在建立其他模型之前，可以先用這種技術了解資料。

✅ 將資料整理成群組後，你可以為資料指定一個群組 ID。這種技術在保護資料集私隱時很有用；你可以改為透過群組 ID 引用資料點，而不是使用更容易揭示身分的資料。你還想得到其他理由，說明為何要用群組 ID，而非群組中的其他元素來識別資料嗎？

透過這個模組深入了解分群技術 [學習模組](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## 開始使用分群

[Scikit-learn 提供種類繁多](https://scikit-learn.org/stable/modules/clustering.html) 的分群方法。你選擇哪一種，取決於你的使用情境。根據文件說明，每種方法都有不同優點。以下是 Scikit-learn 支援的方法及其合適使用情境的簡化表格：

| 方法名稱                  | 使用情境                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | 一般用途、歸納式                                             |
| 親和傳播         | 多個大小不一的群組、歸納式                                       |
| 均值漂移                   | 多個大小不一的群組、歸納式                                       |
| 譜分群          | 少量大小相近的群組、直推式                                       |
| Ward 階層式分群 | 多個受限制的群組、直推式                               |
| 凝聚式分群     | 多個受限制的群組、非歐幾里得距離、直推式               |
| DBSCAN                       | 非平坦幾何、大小不一的群組、直推式                       |
| OPTICS                       | 非平坦幾何、密度不一的群組、直推式 |
| 高斯混合            | 平坦幾何、歸納式                                               |
| BIRCH                        | 含離群值的大型資料集、歸納式                                 |

> 🎓 群組的建立方式，與我們如何將資料點整理成組息息相關。以下解釋一些詞彙：
>
> 🎓 [「直推式」與「歸納式」](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> 直推式推論源自已觀察到的訓練案例，並對應至特定測試案例。歸納式推論則源自訓練案例，歸納出一般規則，再將這些規則套用至測試案例。 
> 
> 舉例來說：假設你有一個只標記了部分資料的資料集。有些項目是「黑膠唱片」，有些是「CD」，有些則是空白。你的工作是為空白項目加上標籤。如果採用歸納式方法，你會訓練模型識別「黑膠唱片」和「CD」，再將這些標籤套用至未標記的資料。這種方法難以將實際上是「卡式帶」的項目分類。另一方面，直推式方法能更有效地處理這些未知資料，因為它會將相似項目分組，再為整組套用標籤。在這個例子中，群組可能代表「圓形的音樂物品」和「方形的音樂物品」。 
> 
> 🎓 [「非平坦」與「平坦」幾何](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> 「非平坦」與「平坦」幾何源自數學術語，指以「平坦」的 ([歐幾里得](https://wikipedia.org/wiki/Euclidean_geometry)) 或「非平坦」的 (非歐幾里得) 幾何方法量度點與點之間的距離。 
>
>在這個語境中，「平坦」指歐幾里得幾何 (其中部分內容會以「平面」幾何教授)；而非平坦則指非歐幾里得幾何。幾何與機器學習有甚麼關係？兩者同樣以數學為基礎，因此必須有共同的方法量度群組中各點之間的距離；視乎資料性質，可以用「平坦」或「非平坦」的方式量度。 [歐幾里得距離](https://wikipedia.org/wiki/Euclidean_distance) 是兩點之間線段的長度。 [非歐幾里得距離](https://wikipedia.org/wiki/Non-Euclidean_geometry) 則沿曲線量度。如果將資料視覺化後，發現它似乎不在平面上，你可能需要使用專門的演算法處理。
>
![平坦與非平坦幾何資訊圖表](../../../../translated_images/zh-HK/flat-nonflat.d1c8c6e2a96110c1.webp)
> 資訊圖表由 [Dasani Madipalli 製作](https://twitter.com/dasani_decoded)
> 
> 🎓 [「距離」](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> 群組由其距離矩陣定義，例如各點之間的距離。量度距離的方法有幾種。歐幾里得群組以各點值的平均值定義，並有一個「質心」或中心點。因此，距離是以各點至該質心的距離量度。非歐幾里得距離則會參照「群組中心點」，即最接近其他點的點。群組中心點也可以用不同方式定義。
> 
> 🎓 [「受限制」](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [受限制分群](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) 將「半監督式」學習引入這種無監督式方法。各點之間的關係會標示為「不可連結」或「必須連結」，從而對資料集強制套用一些規則。
>
>舉例來說：如果讓演算法自由處理一批未標記或半標記的資料，它產生的群組可能質素欠佳。在上面的例子中，群組可能會分成「圓形的音樂物品」、「方形的音樂物品」、「三角形物品」和「曲奇」。如果提供一些限制或規則， (「物品必須由塑膠製成」、「物品必須能夠播放音樂」) 就能幫助「限制」演算法，令它作出更好的選擇。
> 
> 🎓「密度」
> 
> 「嘈雜」的資料會被視為「密集」。仔細檢視後，各群組中點與點之間的距離可能會顯得較密或較疏，亦即「擠迫」程度不同，因此需要採用合適的分群方法分析這些資料。 [這篇文章](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) 展示了使用 K-Means 分群與 HDBSCAN 演算法探索群組密度不均的嘈雜資料集時，兩者的差異。

## 分群演算法

分群演算法超過 100 種，使用哪一種取決於手頭資料的性質。以下討論一些主要方法：

- <strong>階層式分群</strong>. 如果物件是按與附近物件的距離，而非較遠物件的距離來分類，群組便會根據各成員與其他物件之間的距離形成。Scikit-learn 的凝聚式分群屬於階層式分群。

   ![階層式分群資訊圖表](../../../../translated_images/zh-HK/hierarchical.bf59403aa43c8c47.webp)
   > 資訊圖表由 [Dasani Madipalli 製作](https://twitter.com/dasani_decoded)

- <strong>質心分群</strong>. 這種常用演算法需要先選擇「k」，即要形成的群組數目；之後，演算法會找出群組的中心點，並將該點周圍的資料歸入群組。 [K-means 分群](https://wikipedia.org/wiki/K-means_clustering) 是常用的質心分群方法。中心點由最近的平均值決定，因此得名。群組的平方距離會盡量縮小。

   ![質心分群資訊圖表](../../../../translated_images/zh-HK/centroid.097fde836cf6c918.webp)
   > 資訊圖表由 [Dasani Madipalli 製作](https://twitter.com/dasani_decoded)

- <strong>基於分佈的分群</strong>. 基於統計模型的分佈式分群，着重判斷資料點屬於某個群組的機率，並據此將資料點歸入群組。高斯混合方法屬於這類分群。

- <strong>基於密度的分群</strong>. 資料點會根據其密度，或彼此聚集的情況分配至群組。遠離群組的資料點會被視為離群值或雜訊。DBSCAN、均值漂移和 OPTICS 都屬於這類分群。

- <strong>基於網格的分群</strong>. 對於多維資料集，會建立一個網格，並將資料分配到網格的各個儲存格中，從而形成群組。

## 練習——為資料分群

適當的視覺化能大大提升分群技術的效果，因此讓我們開始將音樂資料視覺化。這項練習會幫助我們判斷，哪種分群方法最適合這些資料的性質。

1. 開啟 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) 這個資料夾中的檔案。

1. 匯入 `Seaborn` 這個套件以便進行良好的資料視覺化。

    ```python
    !pip install seaborn
    ```

1. 附加歌曲資料 [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv)。載入包含一些歌曲資料的資料框。匯入程式庫並輸出資料，準備探索這些資料：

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

1. 取得有關資料框的資訊，呼叫 `info()`:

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

1. 呼叫 `isnull()` 並確認總和為 0：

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

> 🤔 如果我們使用的是分群這種不需要標籤資料的無監督方法，為甚麼還要以標籤顯示這些資料？在資料探索階段，標籤很有用，但分群演算法並不需要它們才能運作。你也可以移除欄標題，改用欄編號來參照資料。 

查看資料的大致數值。請注意，知名度可以是「0」，表示歌曲沒有排名。我們稍後會移除這些資料。

1. 使用長條圖找出最受歡迎的音樂類型：

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![最受歡迎](../../../../translated_images/zh-HK/popular.9c48d84b3386705f.webp)

✅ 如果你想查看更多排名靠前的值，請將 top `[:5]` 改為較大的值，或移除它以查看全部。

請注意，當最熱門的音樂類型標示為「Missing」時，代表 Spotify 沒有為它分類，所以我們要把它移除。

1. 篩選並移除缺失資料

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    現在再次查看音樂類型：

    ![most popular](../../../../translated_images/zh-HK/all-genres.1d56ef06cefbfcd6.webp)

1. 最熱門的三種音樂類型遠遠佔據了這個資料集的大部分。讓我們集中分析 `afro dancehall`, `afropop`和 `nigerian pop`，另外篩選資料集，移除知名度為 0 的項目 (這表示它在資料集中沒有知名度分類，就我們的用途而言可視為雜訊):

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

1. 快速測試一下資料之間是否有任何特別強的相關性：

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![相關性](../../../../translated_images/zh-HK/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

在這個資料集中，歌曲的感知知名度和舞蹈性之間是否有任何趨同現象？FacetGrid 顯示，不論音樂類型為何，都有一些排列整齊的同心圓。對於這種音樂類型，尼日利亞人的喜好會否在某個舞蹈性水平上趨於一致？  

✅ 試試不同的資料點 (energy、loudness、speechiness) 以及更多或不同的音樂類型。你能發現甚麼？查看 `df.describe()` 表格，了解資料點的整體分佈。

### 練習 - 資料分佈

根據知名度來看，這三種音樂類型在舞蹈性的感知上是否有顯著差異？

1. 沿着指定的 x 軸和 y 軸，檢視最熱門三種音樂類型在知名度和舞蹈性方面的資料分佈。

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    你會發現圍繞大致匯聚點排列的同心圓，顯示各資料點的分佈。

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/zh-HK/distribution.9be11df42356ca95.webp)

1. 建立散佈圖：

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    以相同座標軸繪製的散佈圖顯示出類似的趨同模式

    ![Facetgrid](../../../../translated_images/zh-HK/facetgrid.9b2e65ce707eba1f.webp)

一般而言，分群時可以使用散佈圖顯示資料群集，因此熟習這種視覺化方式非常有用。在下一課，我們會使用這些篩選後的資料進行 k-means 分群，找出資料中以有趣方式重疊的群組。

---

## 🚀挑戰

為下一課作準備，請製作一張圖表，列出你可能會在生產環境中發現和使用的各種分群演算法。分群試圖解決甚麼類型的問題？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## 複習及自學

正如我們所學，在套用分群演算法之前，先了解資料集的性質是個好主意。有關這個主題的更多內容，請參閱 [此處](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[這篇實用文章](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) 會帶你了解不同分群演算法在面對不同資料形狀時的各種行為方式。

## 作業

[研究其他用於分群的視覺化方式](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->