# Pagkakumpol gamit ang K-Means

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Sa araling ito, matututuhan mo kung paano gumawa ng mga kumpol gamit ang Scikit-learn at ang dataset ng musikang Nigerian na in-import mo kanina. Tatalakayin natin ang mga pangunahing kaalaman sa K-Means para sa pagkakumpol. Tandaan na, gaya ng natutuhan mo sa naunang aralin, maraming paraan para gumawa ng mga kumpol, at nakadepende sa iyong data ang paraang gagamitin mo. Susubukan natin ang K-Means dahil ito ang pinakakaraniwang pamamaraan ng pagkakumpol. Magsimula na tayo!

Mga terminong matututuhan mo:

- Pagmamarka ng silhouette
- Pamamaraang elbow
- Inertia
- Variance

## Panimula

[Pagkakumpol gamit ang K-Means](https://wikipedia.org/wiki/K-means_clustering) ay isang pamamaraang nagmula sa larangan ng pagpoproseso ng signal. Ginagamit ito upang hatiin at pangkatin ang mga grupo ng data sa 'k' na kumpol gamit ang sunod-sunod na obserbasyon. Sa bawat obserbasyon, ipinapangkat ang isang partikular na datapoint sa pinakamalapit nitong 'mean', o gitnang punto ng isang kumpol.

Maaaring ilarawan sa biswal ang mga kumpol bilang [mga diagramang Voronoi](https://wikipedia.org/wiki/Voronoi_diagram), na kinabibilangan ng isang punto (o 'seed') at ang katumbas nitong rehiyon. 

![diagramang Voronoi](../../../../translated_images/tl/voronoi.1dc1613fb0439b95.webp)

> infograpiko ni [Jen Looper](https://twitter.com/jenlooper)

Ang proseso ng pagkakumpol gamit ang K-Means [ay isinasagawa sa tatlong hakbang](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Pumipili ang algorithm ng k na bilang ng mga sentrong punto sa pamamagitan ng pagsasample mula sa dataset. Pagkatapos nito, paulit-ulit nitong ginagawa ang mga sumusunod:
    1. Itinatalaga nito ang bawat sample sa pinakamalapit na centroid.
    2. Gumagawa ito ng mga bagong centroid sa pamamagitan ng pagkuha sa mean ng lahat ng sample na itinalaga sa mga naunang centroid.
    3. Pagkatapos, kinakalkula nito ang pagkakaiba ng mga bago at lumang centroid at inuulit ito hanggang maging matatag ang mga centroid.

Isa sa mga disbentahe ng paggamit ng K-Means ay kailangan mong itakda ang 'k', ibig sabihin, ang bilang ng mga centroid. Mabuti na lang at nakatutulong ang 'pamamaraang elbow' na tantiyahin ang magandang panimulang halaga para sa 'k'. Susubukan mo ito maya-maya.

## Kinakailangan

Gagamitin mo sa araling ito ang [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) file na naglalaman ng pag-import ng data at paunang paglilinis na ginawa mo sa nakaraang aralin.

## Pagsasanay - paghahanda

Magsimula sa muling pagtingin sa data ng mga kanta.

1. Gumawa ng boxplot, gamit ang `boxplot()` para sa bawat column:

    ```python
    plt.figure(figsize=(20,20), dpi=200)
    
    plt.subplot(4,3,1)
    sns.boxplot(x = 'popularity', data = df)
    
    plt.subplot(4,3,2)
    sns.boxplot(x = 'acousticness', data = df)
    
    plt.subplot(4,3,3)
    sns.boxplot(x = 'energy', data = df)
    
    plt.subplot(4,3,4)
    sns.boxplot(x = 'instrumentalness', data = df)
    
    plt.subplot(4,3,5)
    sns.boxplot(x = 'liveness', data = df)
    
    plt.subplot(4,3,6)
    sns.boxplot(x = 'loudness', data = df)
    
    plt.subplot(4,3,7)
    sns.boxplot(x = 'speechiness', data = df)
    
    plt.subplot(4,3,8)
    sns.boxplot(x = 'tempo', data = df)
    
    plt.subplot(4,3,9)
    sns.boxplot(x = 'time_signature', data = df)
    
    plt.subplot(4,3,10)
    sns.boxplot(x = 'danceability', data = df)
    
    plt.subplot(4,3,11)
    sns.boxplot(x = 'length', data = df)
    
    plt.subplot(4,3,12)
    sns.boxplot(x = 'release_date', data = df)
    ```

    Medyo maingay ang data na ito: kapag tiningnan mo ang bawat column bilang boxplot, makikita mo ang mga outlier.

    ![outliers](../../../../translated_images/tl/boxplots.8228c29dabd0f292.webp)

Maaari mong suriin ang dataset at alisin ang mga outlier na ito, pero magiging napakakaunti naman ng matitirang data.

1. Sa ngayon, piliin kung aling mga column ang gagamitin mo sa pagsasanay sa pagkakumpol. Pumili ng mga column na may magkakahawig na range at i-encode ang `artist_top_genre` column bilang numerikong data:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Ngayon, kailangan mong piliin kung ilang kumpol ang gagamitin. Alam mong may 3 genre ng kanta na pinili natin mula sa dataset, kaya subukan natin ang 3:

    ```python
    from sklearn.cluster import KMeans
    
    nclusters = 3 
    seed = 0
    
    km = KMeans(n_clusters=nclusters, random_state=seed)
    km.fit(X)
    
    # Predict the cluster for each data point
    
    y_cluster_kmeans = km.predict(X)
    y_cluster_kmeans
    ```

Makakakita ka ng naka-print na array na may mga hinulaang kumpol (0, 1, o 2) para sa bawat row ng dataframe.

1. Gamitin ang array na ito para kalkulahin ang 'silhouette score':

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silhouette score

Humanap ng silhouette score na mas malapit sa 1. Nag-iiba ang score na ito mula -1 hanggang 1. Kung 1 ang score, siksik ang kumpol at malinaw ang pagkakahiwalay nito sa ibang mga kumpol. Ang halagang malapit sa 0 ay kumakatawan sa magkakapatong na mga kumpol, kung saan napakalapit ng mga sample sa hangganan ng pagpapasya ng mga katabing kumpol. [(Pinagmulan)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Ang score natin ay **.53**, kaya nasa gitna ito. Ipinahihiwatig nito na hindi gaanong angkop ang data natin sa ganitong uri ng pagkakumpol, pero magpatuloy tayo.

### Pagsasanay - bumuo ng modelo

1. I-import ang `KMeans` at simulan ang proseso ng pagkakumpol.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    May ilang bahagi rito na kailangang ipaliwanag.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Pamamaraang elbow

Kanina, ipinalagay mo na dahil 3 genre ng kanta ang pinili mo, dapat kang pumili ng 3 kumpol. Pero ganoon nga ba?

1. Gamitin ang 'pamamaraang elbow' para makatiyak.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Gamitin ang `wcss` baryabol na ginawa mo sa nakaraang hakbang para gumawa ng chart na nagpapakita kung saan ang 'liko' ng elbow, na nagpapahiwatig ng pinakamainam na bilang ng mga kumpol. Baka **nga** 3!

    ![elbow method](../../../../translated_images/tl/elbow.72676169eed744ff.webp)

## Pagsasanay - ipakita ang mga kumpol

1. Subukan muli ang proseso, sa pagkakataong ito ay magtakda ng tatlong kumpol at ipakita ang mga ito bilang scatterplot:

    ```python
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters = 3)
    kmeans.fit(X)
    labels = kmeans.predict(X)
    plt.scatter(df['popularity'],df['danceability'],c = labels)
    plt.xlabel('popularity')
    plt.ylabel('danceability')
    plt.show()
    ```

1. Suriin ang katumpakan ng modelo:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Hindi gaanong maganda ang katumpakan ng modelong ito, at ipinahihiwatig ng hugis ng mga kumpol kung bakit. 

    ![clusters](../../../../translated_images/tl/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/tl/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Variance

Ang variance ay binibigyang-kahulugan bilang “ang karaniwang halaga ng mga squared na pagkakaiba mula sa Mean” [(Pinagmulan)](https://www.mathsisfun.com/data/standard-deviation.html). Sa konteksto ng problemang ito sa pagkakumpol, tumutukoy ito sa data kung saan malaki-laki ang paglihis ng mga numero sa dataset natin mula sa mean. 

✅ Magandang pagkakataon ito para pag-isipan ang lahat ng paraang maaari mong gamitin para itama ang isyung ito. Baguhin pa nang kaunti ang data? Gumamit ng ibang mga column? Gumamit ng ibang algorithm? Pahiwatig: Subukan ang [pag-scale ng iyong data](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) para i-normalize ito at subukan ang iba pang mga column.

> Subukan ang '[calculator ng variance](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' para mas maunawaan pa ang konsepto.

---

## 🚀Hamon

Maglaan ng ilang oras sa notebook na ito at baguhin ang mga parameter. Mapagbubuti mo ba ang katumpakan ng modelo sa pamamagitan ng higit pang paglilinis sa data (halimbawa, sa pag-aalis ng mga outlier)? Maaari kang gumamit ng mga weight para bigyan ng mas malaking bigat ang ilang partikular na sample ng data. Ano pa ang maaari mong gawin para makabuo ng mas mahusay na mga kumpol?

Pahiwatig: Subukang i-scale ang iyong data. May naka-komentong code sa notebook na nagdaragdag ng standard scaling para mas magkalapit ang mga range ng mga column ng data. Mapapansin mong bababa man ang silhouette score, mas magiging makinis naman ang 'liko' sa elbow graph. Ito ay dahil kapag hindi naka-scale ang data, mas nagkakaroon ng bigat ang data na may mas mababang variance. Magbasa pa tungkol sa problemang ito [dito](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Pagsusulit pagkatapos ng aralin](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Pagbabalik-aral at sariling pag-aaral

Tingnan ang isang K-Means Simulator [gaya nito](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Magagamit mo ang tool na ito para makita sa biswal ang mga sample na punto ng data at matukoy ang mga centroid ng mga ito. Maaari mong baguhin ang randomness ng data, ang bilang ng mga kumpol, at ang bilang ng mga centroid. Nakakatulong ba ito para maunawaan mo kung paano mapapangkat ang data?

Tingnan din ang [handout na ito tungkol sa K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) mula sa Stanford.

## Takdang-aralin

[Subukan ang iba't ibang pamamaraan ng pagkakumpol](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->