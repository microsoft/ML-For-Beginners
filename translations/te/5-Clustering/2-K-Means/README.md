# K-Means క్లస్టరింగ్

## [పాఠానికి ముందు క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/29)

ఈ పాఠంలో, మీరు Scikit-learn మరియు ఇంతకుముందు దిగుమతి చేసుకున్న నైజీరియన్ సంగీత డేటాసెట్‌ను ఉపయోగించి క్లస్టర్‌లను ఎలా సృష్టించాలో నేర్చుకుంటారు. క్లస్టరింగ్ కోసం K-Means ప్రాథమికాలను తెలుసుకుంటాం. మునుపటి పాఠంలో మీరు నేర్చుకున్నట్లుగా, క్లస్టర్‌లతో పనిచేయడానికి అనేక మార్గాలు ఉన్నాయి; మీరు ఉపయోగించే పద్ధతి మీ డేటాపై ఆధారపడి ఉంటుంది. అత్యంత సాధారణ క్లస్టరింగ్ పద్ధతి కాబట్టి K-Means‌ను ప్రయత్నిద్దాం. ప్రారంభిద్దాం!

మీరు నేర్చుకోబోయే పదాలు:

- సిల్హౌట్ స్కోరింగ్
- ఎల్బో పద్ధతి
- ఇనర్షియా
- వేరియన్స్

## పరిచయం

[K-Means క్లస్టరింగ్](https://wikipedia.org/wiki/K-means_clustering) సిగ్నల్ ప్రాసెసింగ్ రంగం నుంచి ఉద్భవించిన ఒక పద్ధతి. పరిశీలనల శ్రేణిని ఉపయోగించి, డేటా సమూహాలను 'k' క్లస్టర్‌లుగా విభజించడానికి ఇది ఉపయోగపడుతుంది. ప్రతి పరిశీలన, ఇచ్చిన డేటా పాయింట్‌కు అత్యంత దగ్గరగా ఉన్న 'సగటు'కు, అంటే క్లస్టర్ కేంద్ర బిందువుకు, దాన్ని సమూహపరుస్తుంది.

క్లస్టర్‌లను ఇలా దృశ్యరూపంలో చూపవచ్చు [వొరోనోయ్ రేఖాచిత్రాలు](https://wikipedia.org/wiki/Voronoi_diagram), వీటిలో ఒక బిందువు (లేదా 'సీడ్') మరియు దానికి అనుగుణమైన ప్రాంతం ఉంటాయి. 

![వొరోనోయ్ రేఖాచిత్రం](../../../../translated_images/te/voronoi.1dc1613fb0439b95.webp)

> ఇన్ఫోగ్రాఫిక్ రూపొందించినవారు [జెన్ లూపర్](https://twitter.com/jenlooper)

K-Means క్లస్టరింగ్ ప్రక్రియ [మూడు దశల్లో జరుగుతుంది](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. డేటాసెట్ నుంచి నమూనాలను తీసుకుని, అల్గారిథమ్ k కేంద్ర బిందువులను ఎంచుకుంటుంది. ఆ తర్వాత ఇది ఇలా పునరావృతమవుతుంది:
    1. ప్రతి నమూనాను దానికి అత్యంత దగ్గరలోని సెంట్రాయిడ్‌కు కేటాయిస్తుంది.
    2. మునుపటి సెంట్రాయిడ్‌లకు కేటాయించిన అన్ని నమూనాల సగటు విలువను తీసుకుని కొత్త సెంట్రాయిడ్‌లను సృష్టిస్తుంది.
    3. ఆ తర్వాత కొత్త, పాత సెంట్రాయిడ్‌ల మధ్య తేడాను లెక్కించి, సెంట్రాయిడ్‌లు స్థిరపడే వరకు పునరావృతం చేస్తుంది.

K-Means‌ను ఉపయోగించడంలో ఒక లోపం ఏమిటంటే, 'k' అంటే సెంట్రాయిడ్‌ల సంఖ్యను మీరు ముందుగా నిర్ణయించాలి. అదృష్టవశాత్తూ, 'ఎల్బో పద్ధతి' 'k'కి మంచి ప్రారంభ విలువను అంచనా వేయడంలో సహాయపడుతుంది. కాసేపట్లో మీరు దీన్ని ప్రయత్నిస్తారు.

## ముందస్తు అవసరం

ఈ పాఠంలో మీరు [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) ఫైల్‌లో పని చేస్తారు. ఇందులో గత పాఠంలో చేసిన డేటా దిగుమతి, ప్రాథమిక శుభ్రపరిచే పనులు ఉన్నాయి.

## వ్యాయామం - సన్నాహం

ముందుగా పాటల డేటాను మరోసారి పరిశీలించండి.

1. ప్రతి కాలమ్‌కు `boxplot()` ను ఉపయోగించి బాక్స్‌ప్లాట్‌ను సృష్టించండి:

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

    ఈ డేటాలో కొంత శబ్దం ఉంది: ప్రతి కాలమ్‌ను బాక్స్‌ప్లాట్‌గా పరిశీలిస్తే, అసాధారణ విలువలు కనిపిస్తాయి.

    ![outliers](../../../../translated_images/te/boxplots.8228c29dabd0f292.webp)

మీరు డేటాసెట్‌లోని ఈ అసాధారణ విలువలను తొలగించవచ్చు, కానీ అలా చేస్తే డేటా చాలా తక్కువగా మిగులుతుంది.

1. ప్రస్తుతానికి, క్లస్టరింగ్ వ్యాయామంలో ఏ కాలమ్‌లను ఉపయోగించాలో ఎంచుకోండి. ఒకే విధమైన పరిధులు ఉన్న వాటిని ఎంచుకుని, `artist_top_genre` కాలమ్‌ను సంఖ్యాత్మక డేటాగా ఎన్‌కోడ్ చేయండి:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. ఇప్పుడు ఎన్ని క్లస్టర్‌లు లక్ష్యంగా పెట్టుకోవాలో ఎంచుకోవాలి. డేటాసెట్ నుంచి 3 పాటల జానర్‌లను వేరు చేశామని మీకు తెలుసు, కాబట్టి 3ని ప్రయత్నిద్దాం:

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

ప్రతి డేటాఫ్రేమ్ వరుసకు అంచనా వేసిన క్లస్టర్‌లతో కూడిన ఒక అర్రే (0, 1 లేదా 2) ముద్రించబడటం మీరు చూస్తారు.

1. 'సిల్హౌట్ స్కోర్'ను లెక్కించడానికి ఈ అర్రేను ఉపయోగించండి:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## సిల్హౌట్ స్కోర్

1కి దగ్గరగా ఉన్న సిల్హౌట్ స్కోర్ కోసం చూడండి. ఈ స్కోర్ -1 నుంచి 1 వరకు మారుతుంది. స్కోర్ 1 అయితే, క్లస్టర్ సాంద్రంగా ఉండి ఇతర క్లస్టర్‌ల నుంచి స్పష్టంగా వేరుగా ఉంటుంది. 0కి దగ్గరగా ఉన్న విలువ, నమూనాలు పొరుగు క్లస్టర్‌ల నిర్ణయ సరిహద్దుకు చాలా దగ్గరగా ఉండే అతివ్యాప్తి క్లస్టర్‌లను సూచిస్తుంది. [(మూలం)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

మన స్కోర్ **.53**, కాబట్టి సరిగ్గా మధ్యలో ఉంది. ఈ రకమైన క్లస్టరింగ్‌కు మన డేటా ప్రత్యేకంగా అనుకూలంగా లేదని ఇది సూచిస్తుంది, అయినప్పటికీ కొనసాగిద్దాం.

### వ్యాయామం - మోడల్‌ను రూపొందించండి

1. దిగుమతి చేయండి `KMeans` మరియు క్లస్టరింగ్ ప్రక్రియను ప్రారంభించండి.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    ఇక్కడ వివరించాల్సిన కొన్ని అంశాలు ఉన్నాయి.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### ఎల్బో పద్ధతి

మీరు 3 పాటల జానర్‌లను లక్ష్యంగా పెట్టుకున్నందున 3 క్లస్టర్‌లను ఎంచుకోవాలని ముందుగా ఊహించారు. అయితే నిజంగా అదే సరైనదా?

1. 'ఎల్బో పద్ధతి'ని ఉపయోగించి నిర్ధారించుకోండి.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    ఉపయోగించండి `wcss` మునుపటి దశలో రూపొందించిన వేరియబుల్‌ను ఉపయోగించి, ఎల్బోలోని 'వంపు' ఎక్కడ ఉందో చూపించే చార్ట్‌ను సృష్టించండి. అది క్లస్టర్‌ల సరైన సంఖ్యను సూచిస్తుంది. బహుశా అది **సంఖ్య** 3!

    ![elbow method](../../../../translated_images/te/elbow.72676169eed744ff.webp)

## వ్యాయామం - క్లస్టర్‌లను చూపించండి

1. ఈసారి మూడు క్లస్టర్‌లను సెట్ చేసి, క్లస్టర్‌లను స్కాటర్‌ప్లాట్‌గా చూపిస్తూ, ప్రక్రియను మళ్లీ ప్రయత్నించండి:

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

1. మోడల్ ఖచ్చితత్వాన్ని పరిశీలించండి:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    ఈ మోడల్ ఖచ్చితత్వం అంత బాగా లేదు; క్లస్టర్‌ల ఆకారం అందుకు కారణాన్ని సూచిస్తుంది. 

    ![clusters](../../../../translated_images/te/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/te/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## వేరియన్స్

వేరియన్స్‌ను “సగటు నుంచి తీసిన తేడాల వర్గాల సగటు”గా నిర్వచిస్తారు [(మూలం)](https://www.mathsisfun.com/data/standard-deviation.html). ఈ క్లస్టరింగ్ సమస్య సందర్భంలో, మన డేటాసెట్‌లోని సంఖ్యలు సగటు నుంచి కొంచెం ఎక్కువగా దూరమవుతున్న డేటాను ఇది సూచిస్తుంది. 

✅ ఈ సమస్యను సరిచేయడానికి ఉన్న అన్ని మార్గాల గురించి ఆలోచించడానికి ఇది మంచి సందర్భం. డేటాను మరికొంత సవరించాలా? వేరే కాలమ్‌లను ఉపయోగించాలా? మరో అల్గారిథమ్‌ను ఉపయోగించాలా? సూచన: ప్రయత్నించండి [మీ డేటాను స్కేల్ చేయడం](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) దాన్ని సాధారణీకరించి, ఇతర కాలమ్‌లను పరీక్షించడానికి.

> ఈ '[వేరియన్స్ కాలిక్యులేటర్](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)'ను ఉపయోగించి, ఈ భావనను మరింతగా అర్థం చేసుకోండి.

---

## 🚀సవాలు

ఈ నోట్‌బుక్‌తో కొంత సమయం గడుపుతూ, పారామీటర్‌లను సవరించండి. డేటాను మరింత శుభ్రపరచడం ద్వారా మోడల్ ఖచ్చితత్వాన్ని మెరుగుపరచగలరా (ఉదాహరణకు, అసాధారణ విలువలను తొలగించడం ద్వారా)? నిర్దిష్ట డేటా నమూనాలకు ఎక్కువ ప్రాధాన్యత ఇవ్వడానికి వెయిట్‌లను ఉపయోగించవచ్చు. మెరుగైన క్లస్టర్‌లను సృష్టించడానికి ఇంకేం చేయవచ్చు?

సూచన: మీ డేటాను స్కేల్ చేయడానికి ప్రయత్నించండి. డేటా కాలమ్‌ల పరిధులు ఒకదానికొకటి మరింత దగ్గరగా ఉండేలా చేసే స్టాండర్డ్ స్కేలింగ్ కోడ్ నోట్‌బుక్‌లో వ్యాఖ్యగా ఉంది. సిల్హౌట్ స్కోర్ తగ్గినా, ఎల్బో గ్రాఫ్‌లోని 'వంపు' సున్నితంగా మారుతుందని మీరు గమనిస్తారు. ఎందుకంటే డేటాను స్కేల్ చేయకుండా వదిలేస్తే, తక్కువ వేరియన్స్ ఉన్న డేటాకు ఎక్కువ ప్రాధాన్యత లభిస్తుంది. ఈ సమస్య గురించి మరింత చదవండి [ఇక్కడ](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [పాఠం తర్వాత క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## సమీక్ష మరియు స్వయంఅధ్యయనం

K-Means సిమ్యులేటర్‌ను పరిశీలించండి [ఉదాహరణకు, దీన్ని](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). నమూనా డేటా పాయింట్‌లను దృశ్యరూపంలో చూపించి, వాటి సెంట్రాయిడ్‌లను గుర్తించడానికి ఈ సాధనాన్ని ఉపయోగించవచ్చు. డేటాలోని యాదృచ్ఛికత, క్లస్టర్‌ల సంఖ్య, సెంట్రాయిడ్‌ల సంఖ్యను మార్చవచ్చు. డేటాను ఎలా సమూహపరచవచ్చో అర్థం చేసుకోవడానికి ఇది సహాయపడుతుందా?

అలాగే, పరిశీలించండి [K-Means గురించిన ఈ హ్యాండౌట్‌ను](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) స్టాన్‌ఫోర్డ్ నుంచి.

## అసైన్‌మెంట్

[వివిధ క్లస్టరింగ్ పద్ధతులను ప్రయత్నించండి](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->