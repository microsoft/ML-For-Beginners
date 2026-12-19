# Introduction to clustering

Clustering na kind of [Unsupervised Learning](https://wikipedia.org/wiki/Unsupervised_learning) wey dey assume say dataset no get label or say e no match the inputs with outputs wey don set before. E dey use different algorithms take sort data wey no get label and group am according to patterns wey e see for the data. 

[![No One Like You by PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Click the image wey dey up for video. As you dey study machine learning with clustering, enjoy some Nigerian Dance Hall tracks - na highly rated song from 2014 by PSquare be this.

## [Pre-lecture quiz](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Introduction

[Clustering](https://doi.org/10.1007/978-0-387-30164-8_124) dey useful well-well for exploring data. Make we see whether e fit help discover trends and patterns for how Nigerian audiences dey listen to music.

✅ Take one minute think about wetin person fit use clustering do. For real life, clustering dey happen any time you get plenty laundry and need sort your family members' clothes 🧦👕👖🩲. For data science, clustering dey happen when person dey try analyze wetin user like, or find the features of any dataset wey no get label. Clustering, somehow, dey help make sense from confusion, like sock drawer.

[![Introduction to ML](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Click the image wey dey up for video: John Guttag from MIT dey introduce clustering

For professional setting, person fit use clustering find things like market segmentation, or determine which age groups dey buy which items, for example. Another use na anomaly detection, maybe to detect fraud from dataset of credit card transactions. Or you fit use clustering find tumors for batch of medical scans. 

✅ Take one minute think about where you fit don see clustering 'in the wild', for bank, e-commerce, or business setting.

> 🎓 E interesting say cluster analysis start for Anthropology and Psychology fields for 1930s. You fit imagine how dem fit don use am?

Another option, you fit use am group search results - for example, by shopping links, images, or reviews. Clustering dey useful when you get large dataset wey you wan reduce and do more detailed analysis on top, so person fit use the technique learn about data before dem build other models.

✅ Once you don arrange your data into clusters, you go give am cluster Id, and this technique fit help protect the privacy of dataset; instead, you fit refer to data point by im cluster id, instead of using data wey fit show im identity more clearly. You fit think of other reasons why you go refer to cluster Id instead of other things inside the cluster to identify am?

Understand clustering techniques better with this [Learn module](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Getting started with clustering

[Scikit-learn get plenty different](https://scikit-learn.org/stable/modules/clustering.html) methods wey person fit use do clustering. The kind wey you choose go depend on wetin you wan use am do. According to the documentation, each method get different benefits. Na here simplified table show the methods wey Scikit-learn support and the kind work wey dem fit use am do:

| Method name                  | Use case                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | general purpose, inductive                                             |
| Affinity propagation         | many, uneven clusters, inductive                                       |
| Mean-shift                   | many, uneven clusters, inductive                                       |
| Spectral clustering          | few, even clusters, transductive                                       |
| Ward hierarchical clustering | many, constrained clusters, transductive                               |
| Agglomerative clustering     | many, constrained, non Euclidean distances, transductive               |
| DBSCAN                       | non-flat geometry, uneven clusters, transductive                       |
| OPTICS                       | non-flat geometry, uneven clusters with variable density, transductive |
| Gaussian mixtures            | flat geometry, inductive                                               |
| BIRCH                        | large dataset with outliers, inductive                                 |

> 🎓 The way wey we take create clusters get plenty to do with how we gather data points into groups. Make we explain some vocabulary:
>
> 🎓 ['Transductive' vs. 'inductive'](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transductive inference dey come from training cases wey person don observe and wey match specific test cases. Inductive inference dey come from training cases wey match general rules, and na after that dem apply the rules to test cases. 
> 
> Example: Imagine say you get dataset wey only some parts get label. Some things na 'records', some na 'cds', and some no get label. Your work na to give the blank ones label. If you choose inductive approach, you go train model to find 'records' and 'cds', then apply those labels to your data wey no get label. E go hard for this approach to classify things wey actually be 'cassettes'. But transductive approach fit handle this unknown data better because e dey group similar items together first, then e go give group label. For this example, clusters fit show 'round musical things' and 'square musical things'. 
> 
> 🎓 ['Non-flat' vs. 'flat' geometry](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Based on mathematical terminology, non-flat vs. flat geometry mean how person dey measure distance between points, either with 'flat' ([Euclidean](https://wikipedia.org/wiki/Euclidean_geometry)) or 'non-flat' (non-Euclidean) geometrical methods. 
>
>'Flat' for this context mean Euclidean geometry (some parts of am dem dey teach as 'plane' geometry), and non-flat mean non-Euclidean geometry. Wetin geometry get to do with machine learning? Well, since both fields get root for mathematics, dem suppose get common way to measure distance between points inside clusters, and person fit do am in 'flat' or 'non-flat' way, depending on the kind of data. [Euclidean distances](https://wikipedia.org/wiki/Euclidean_distance) dem dey measure am as the length of line segment between two points. [Non-Euclidean distances](https://wikipedia.org/wiki/Non-Euclidean_geometry) dem dey measure am along curve. If e look like your data no dey on plane when you visualize am, you fit need use special algorithm to handle am.
>
![Flat vs Nonflat Geometry Infographic](../../../../translated_images/pcm/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infographic by [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 ['Distances'](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Distance matrix dey define clusters, for example, the distances between points. Person fit measure this distance in a few ways. Euclidean clusters dey define am with the average of the point values, and dem get 'centroid' or center point. So dem dey measure distance from that centroid. Non-Euclidean distances mean 'clustroids', the point wey dey closest to the other points. Person fit define clustroids in different ways.
> 
> 🎓 ['Constrained'](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Constrained Clustering](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) dey bring 'semi-supervised' learning enter this unsupervised method. Dem dey mark the relationships between points as 'cannot link' or 'must-link' so some rules go apply to the dataset.
>
>Example: If person leave algorithm make e work freely on batch of data wey no get label or get label for only some parts, the clusters wey e produce fit no good. For the example above, the clusters fit group 'round music things', 'square music things', 'triangular things' and 'cookies'. If person give am some limits, or rules to follow ("the item must be made of plastic", "the item needs to be able to produce music") this fit help 'constrain' the algorithm to make better choices.
> 
> 🎓 'Density'
> 
> Dem dey call data wey get 'noise' 'dense'. When person check am, the distances between points for each cluster fit show say dem dey more or less dense, or 'crowded', so dem need analyze this data with the right clustering method. [This article](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) dey show the difference between using K-Means clustering and HDBSCAN algorithms to explore noisy dataset wey get uneven cluster density.

## Clustering algorithms

More than 100 clustering algorithms dey, and the one wey person go use depend on the kind data wey e get. Make we talk about some important ones:

- **Hierarchical clustering**. If person classify one object based on how near e dey to another object, instead of one wey far away, clusters go form based on how far their members dey from other objects. Scikit-learn's agglomerative clustering na hierarchical.

   ![Hierarchical clustering Infographic](../../../../translated_images/pcm/hierarchical.bf59403aa43c8c47.webp)
   > Infographic by [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Centroid clustering**. To use this popular algorithm, person need choose 'k', or the number of clusters to create. After that, the algorithm go find the center point of one cluster and gather data around that point. [K-means clustering](https://wikipedia.org/wiki/K-means_clustering) na popular kind of centroid clustering. Dem dey find the center using the nearest mean, na why dem call am that name. Dem dey minimize the squared distance from the cluster.

   ![Centroid clustering Infographic](../../../../translated_images/pcm/centroid.097fde836cf6c918.webp)
   > Infographic by [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Distribution-based clustering**. This clustering method dey based on statistical modeling and dey focus on finding the probability say data point belong to one cluster, then assign am there. Gaussian mixture methods dey belong to this type.

- **Density-based clustering**. Dem dey assign data points to clusters based on their density, or how dem group around one another. Data points wey far from the group dem dey consider as outliers or noise. DBSCAN, Mean-shift and OPTICS dey belong to this kind of clustering.

- **Grid-based clustering**. For datasets wey get many dimensions, dem dey create grid and divide the data between the grid cells, so clusters go form.

## Exercise - cluster your data

Correct visualization dey help clustering technique well-well, so make we start by visualizing our music data. This exercise go help us decide which clustering methods we fit use best for this kind of data.

1. Open the [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) file wey dey this folder.

1. Import the `Seaborn` package wey go help visualize data well.

    ```python
    !pip install seaborn
    ```

1. Add the song data from [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Load dataframe wey get some information about the songs. Make you ready to explore this data by importing the libraries and showing the data:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Check the first few lines of data:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Get some information about the dataframe by calling `info()`:

    ```python
    df.info()
    ```

   The output go look like this:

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

1. Double-check say null values no dey by calling `isnull()` and confirm say the sum na 0:

    ```python
    df.isnull().sum()
    ```

    E look good:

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

1. Describe the data:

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

> 🤔 If we dey work with clustering, wey be unsupervised method wey no need labeled data, why we dey show this data with labels? For the data exploration stage, dem dey useful, but clustering algorithms no need dem to work. You fit remove the column headers and refer to the data by column number instead. 

Look the general values of the data. Note say popularity fit be '0', wey show songs wey no get ranking. Make we remove those soon.

1. Use barplot find out the genres wey popular pass:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![most popular](../../../../translated_images/pcm/popular.9c48d84b3386705f.webp)

✅ If you wan see more top values, change the top `[:5]` to bigger value, or remove am to see everything.

Note, when the top genre show as 'Missing', e mean say Spotify no classify am, so make we remove am.

1. Remove missing data by filtering am out

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Now check the genres again:

    ![most popular](../../../../translated_images/pcm/all-genres.1d56ef06cefbfcd6.webp)

1. The top three genres dey dominate this dataset by far. Make we focus on `afro dancehall`, `afropop`and `nigerian pop`, plus filter the dataset to remove anything wey get 0 popularity value (meaning say dem no classify am with popularity for the dataset, so we fit treat am as noise for wetin we dey do):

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

1. Do quick test to see whether the data get any especially strong correlation:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![correlations](../../../../translated_images/pcm/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Any convergence dey for this dataset around how people see one song popularity and danceability? A FacetGrid show say concentric circles dey line up, no matter the genre. E fit be say Nigerian taste dey converge at one level of danceability for this genre?  

✅ Try different datapoints (energy, loudness, speechiness) and more or different music genres. Wetin you fit discover? Check the `df.describe()` table to see the general spread of the data points.

### Exercise - data distribution

Based on their popularity, do people see these three genres as significantly different in their danceability?

1. Check how popularity and danceability data for our top three genres dey distribute along one x and y axis.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    You fit discover concentric circles around one general convergence point, wey show how the points dey distribute.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/pcm/distribution.9be11df42356ca95.webp)

1. Create scatter plot:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Scatterplot of the same axes show similar convergence pattern

    ![Facetgrid](../../../../translated_images/pcm/facetgrid.9b2e65ce707eba1f.webp)

Generally, for clustering, you fit use scatterplots to show clusters of data, so e dey very useful to master this kind visualization. For the next lesson, we go use this filtered data with k-means clustering to find groups in the data wey seem to overlap in interesting ways.

---

## 🚀Challenge

As preparation for the next lesson, make chart about the different clustering algorithms wey you fit discover and use for production environment. Wetin kind problems the clustering dey try solve?

## [Post-lecture quiz](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Review & Self Study

Before you use clustering algorithms, as we don learn, e good make you understand the nature of your dataset. Read more about this topic [here](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[This helpful article](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) go guide you through the different ways various clustering algorithms dey behave, based on different data shapes.

## Assignment

[Research other visualizations for clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->