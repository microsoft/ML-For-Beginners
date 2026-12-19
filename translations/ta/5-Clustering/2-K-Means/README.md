# K-Means குழுவாக்கம்

## [முன்பாட வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/29)

இந்தப் பாடத்தில், நீங்கள் Scikit-learn மற்றும் முன்பு இறக்குமதி செய்த நைஜீரிய இசைத்தரவுத்தொகுப்பைப் பயன்படுத்திக் குழுக்களை எவ்வாறு உருவாக்குவது என்பதைக் கற்றுக்கொள்வீர்கள். குழுவாக்கத்திற்கான K-Means முறையின் அடிப்படைகளைப் பார்ப்போம். முந்தைய பாடத்தில் நீங்கள் கற்றதுபோல், குழுக்களுடன் பணியாற்றப் பல வழிகள் உள்ளன; நீங்கள் பயன்படுத்தும் முறை உங்கள் தரவைப் பொறுத்தது என்பதை நினைவில் கொள்ளுங்கள். மிகவும் பொதுவாகப் பயன்படுத்தப்படும் குழுவாக்க நுட்பம் என்பதால் K-Means முறையை முயற்சிப்போம். தொடங்கலாம்!

நீங்கள் அறிந்துகொள்ளும் சொற்கள்:

- சில்ஹவுட் மதிப்பீடு
- முழங்கை முறை
- நிலைமம்
- மாறுபாடு

## அறிமுகம்

[K-Means குழுவாக்கம்](https://wikipedia.org/wiki/K-means_clustering) என்பது சமிக்ஞை செயலாக்கத் துறையிலிருந்து உருவான ஒரு முறையாகும். தொடர்ச்சியான அவதானிப்புகளைப் பயன்படுத்தி, தரவுக் குழுக்களை 'k' குழுக்களாகப் பிரிக்கவும் பகுக்கவும் இது பயன்படுகிறது. ஒவ்வொரு அவதானிப்பும், கொடுக்கப்பட்ட தரவுப்புள்ளியை அதற்கு மிக அருகிலுள்ள 'சராசரி'க்கு, அல்லது ஒரு குழுவின் மையப்புள்ளிக்கு, மிக அருகில் உள்ள குழுவில் சேர்க்கிறது.

குழுக்களை இவ்வாறு காட்சிப்படுத்தலாம் [வொரோனாய் வரைபடங்கள்](https://wikipedia.org/wiki/Voronoi_diagram), அவற்றில் ஒரு புள்ளி (அல்லது 'விதை') மற்றும் அதற்குரிய பகுதி இடம்பெறும். 

![வொரோனாய் வரைபடம்](../../../../translated_images/ta/voronoi.1dc1613fb0439b95.webp)

> விளக்கப்படம்: [Jen Looper](https://twitter.com/jenlooper)

K-Means குழுவாக்கச் செயல்முறை [மூன்று படிநிலைகளைக் கொண்ட செயல்முறையாக நடைபெறுகிறது](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. தரவுத்தொகுப்பிலிருந்து மாதிரிகளைத் தேர்ந்தெடுத்து, மையப்புள்ளிகளின் எண்ணிக்கையான k-ஐ அல்காரிதம் தேர்ந்தெடுக்கிறது. இதற்குப் பிறகு, அது பின்வருமாறு மீண்டும் மீண்டும் செயல்படுகிறது:
    1. ஒவ்வொரு மாதிரியையும் அருகிலுள்ள மையப்புள்ளியுடன் இது இணைக்கிறது.
    2. முந்தைய மையப்புள்ளிகளுடன் இணைக்கப்பட்டுள்ள எல்லா மாதிரிகளின் சராசரி மதிப்பைக் கொண்டு புதிய மையப்புள்ளிகளை இது உருவாக்குகிறது.
    3. பின்னர், புதிய மற்றும் பழைய மையப்புள்ளிகளுக்கு இடையிலான வேறுபாட்டைக் கணக்கிட்டு, மையப்புள்ளிகள் நிலைபெறும் வரை மீண்டும் செய்கிறது.

K-Means முறையைப் பயன்படுத்துவதில் உள்ள ஒரு குறைபாடு என்னவென்றால், 'k' எனப்படும் மையப்புள்ளிகளின் எண்ணிக்கையை நீங்கள் தீர்மானிக்க வேண்டும். அதிர்ஷ்டவசமாக, 'முழங்கை முறை' 'k'க்கான நல்ல தொடக்க மதிப்பை மதிப்பிட உதவுகிறது. இன்னும் சிறிது நேரத்தில் இதை முயற்சிப்பீர்கள்.

## முன்தேவை

இந்தப் பாடத்தில், நீங்கள் [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) கோப்பில் பணியாற்றுவீர்கள்; அதில் தரவு இறக்குமதியும் முந்தைய பாடத்தில் நீங்கள் செய்த தொடக்கநிலைத் தூய்மைப்படுத்தலும் இடம்பெற்றுள்ளன.

## பயிற்சி - தயாரிப்பு

முதலில் பாடல்களின் தரவை மீண்டும் பாருங்கள்.

1. ஒவ்வொரு நெடுவரிசைக்கும் `boxplot()` அழைத்து ஒரு பெட்டிப்படத்தை உருவாக்குங்கள்:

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

    இந்தத் தரவில் சிறிதளவு இரைச்சல் உள்ளது: ஒவ்வொரு நெடுவரிசையையும் பெட்டிப்படமாகப் பார்ப்பதன் மூலம், மிகைத்தரவு மதிப்புகளைக் காணலாம்.

    ![outliers](../../../../translated_images/ta/boxplots.8228c29dabd0f292.webp)

தரவுத்தொகுப்பை ஆராய்ந்து இந்த மிகைத்தரவு மதிப்புகளை நீக்கலாம்; ஆனால் அப்படிச் செய்தால் தரவு மிகவும் குறைந்துவிடும்.

1. இப்போதைக்கு, குழுவாக்கப் பயிற்சியில் எந்த நெடுவரிசைகளைப் பயன்படுத்துவது என்பதைத் தேர்ந்தெடுக்கவும். ஒத்த வரம்புகளைக் கொண்டவற்றைத் தேர்ந்தெடுத்து, `artist_top_genre` நெடுவரிசையை எண் தரவாகக் குறியீடாக்கவும்:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. இப்போது எத்தனை குழுக்களை இலக்காகக் கொள்வது என்பதைத் தேர்ந்தெடுக்க வேண்டும். தரவுத்தொகுப்பிலிருந்து 3 பாடல் வகைகளைப் பிரித்துள்ளீர்கள் என்பது தெரியும்; எனவே 3-ஐ முயற்சிப்போம்:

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

கணிக்கப்பட்ட குழுக்களைக் கொண்ட ஓர் அணிவரிசை அச்சிடப்படுவதைப் பார்க்கிறீர்கள் (0, 1 அல்லது 2) தரவுசட்டகத்தின் ஒவ்வொரு வரிக்கும்.

1. இந்த அணிவரிசையைப் பயன்படுத்தி 'சில்ஹவுட் மதிப்பெண்ணைக்' கணக்கிடுங்கள்:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## சில்ஹவுட் மதிப்பெண்

1-க்கு நெருக்கமான சில்ஹவுட் மதிப்பெண்ணைப் பாருங்கள். இந்த மதிப்பெண் -1 முதல் 1 வரை மாறுபடும்; மதிப்பெண் 1 ஆக இருந்தால், குழு அடர்த்தியாகவும் மற்ற குழுக்களிலிருந்து நன்கு பிரிக்கப்பட்டும் இருக்கும். 0-க்கு அருகிலுள்ள மதிப்பு, ஒன்றுடன் ஒன்று மேற்பொருந்தும் குழுக்களையும், அண்டைக் குழுக்களின் முடிவெடுக்கும் எல்லைக்கு மிக அருகிலுள்ள மாதிரிகளையும் குறிக்கிறது. [(மூலம்)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

நமது மதிப்பெண் **.53**, எனவே அது நடுநிலையிலேயே உள்ளது. இந்த வகையான குழுவாக்கத்திற்கு நமது தரவு குறிப்பாகப் பொருத்தமானதல்ல என்பதை இது காட்டுகிறது; இருப்பினும் தொடர்வோம்.

### பயிற்சி - மாதிரியை உருவாக்குதல்

1. இறக்குமதி செய்து, `KMeans` குழுவாக்கச் செயல்முறையைத் தொடங்குங்கள்.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    இங்கே விளக்கத் தேவையான சில பகுதிகள் உள்ளன.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### முழங்கை முறை

முன்பு, 3 பாடல் வகைகளை இலக்காகக் கொண்டுள்ளதால் 3 குழுக்களைத் தேர்ந்தெடுக்க வேண்டும் என்று நீங்கள் ஊகித்தீர்கள். ஆனால் உண்மையிலேயே அப்படித்தானா?

1. 'முழங்கை முறையைப்' பயன்படுத்தி உறுதிப்படுத்துங்கள்.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    முந்தைய படிநிலையில் உருவாக்கிய `wcss` மாறியைப் பயன்படுத்தி, முழங்கையின் 'வளைவு' எங்கே உள்ளது என்பதைக் காட்டும் ஒரு வரைபடத்தை உருவாக்குங்கள்; அது உகந்த குழுக்களின் எண்ணிக்கையைக் குறிக்கும். ஒருவேளை அது **என்பது** 3!

    ![elbow method](../../../../translated_images/ta/elbow.72676169eed744ff.webp)

## பயிற்சி - குழுக்களைக் காட்டுதல்

1. இம்முறை மூன்று குழுக்களை அமைத்து, குழுக்களைச் சிதறல் வரைபடமாகக் காட்டி, செயல்முறையை மீண்டும் முயற்சிக்கவும்:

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

1. மாதிரியின் துல்லியத்தைச் சரிபார்க்கவும்:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    இந்த மாதிரியின் துல்லியம் அவ்வளவு சிறப்பாக இல்லை; குழுக்களின் வடிவம் அதற்கான காரணத்தை உணர்த்துகிறது. 

    ![clusters](../../../../translated_images/ta/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/ta/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## மாறுபாடு

மாறுபாடு என்பது “சராசரியிலிருந்து உள்ள வேறுபாடுகளின் வர்க்கங்களின் சராசரி” என வரையறுக்கப்படுகிறது [(மூலம்)](https://www.mathsisfun.com/data/standard-deviation.html). இந்தக் குழுவாக்கச் சிக்கலின் சூழலில், நமது தரவுத்தொகுப்பிலுள்ள எண்கள் சராசரியிலிருந்து சற்றே அதிகமாக விலகும் தரவைக் குறிக்கிறது. 

✅ இந்தச் சிக்கலைச் சரிசெய்வதற்கான எல்லா வழிகளையும் சிந்திக்க இது ஒரு சிறந்த தருணம். தரவை இன்னும் கொஞ்சம் மாற்றியமைக்கலாமா? வேறு நெடுவரிசைகளைப் பயன்படுத்தலாமா? வேறு அல்காரிதத்தைப் பயன்படுத்தலாமா? குறிப்பு: [உங்கள் தரவை அளவிடுங்கள்](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) அதை இயல்பாக்கி, பிற நெடுவரிசைகளைச் சோதிக்க.

> இந்தக் கருத்தைச் சற்றுக் கூடுதலாகப் புரிந்துகொள்ள, இந்த '[மாறுபாட்டுக் கணிப்பானை](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' முயற்சிக்கவும்.

---

## 🚀சவால்

இந்தக் குறிப்பேட்டில் அளவுருக்களை மாற்றியமைத்துச் சிறிது நேரம் செலவிடுங்கள். தரவை இன்னும் நன்றாகத் தூய்மைப்படுத்துவதன் மூலம் மாதிரியின் துல்லியத்தை மேம்படுத்த முடியுமா (எடுத்துக்காட்டாக, மிகைத்தரவு மதிப்புகளை நீக்குவதன் மூலம்)? குறிப்பிட்ட தரவு மாதிரிகளுக்கு அதிக எடை வழங்க, எடைகளைப் பயன்படுத்தலாம். சிறந்த குழுக்களை உருவாக்க வேறு என்ன செய்யலாம்?

குறிப்பு: உங்கள் தரவை அளவிட முயற்சிக்கவும். தரவு நெடுவரிசைகளின் வரம்புகளை ஒன்றுக்கொன்று நெருக்கமாக்க, தரப்படுத்தப்பட்ட அளவீட்டைச் சேர்க்கும் குறியீடு குறிப்பேட்டில் கருத்துரையாக உள்ளது. சில்ஹவுட் மதிப்பெண் குறைந்தாலும், முழங்கை வரைபடத்தின் 'வளைவு' மென்மையாவதைக் காண்பீர்கள். ஏனெனில், தரவை அளவிடாமல் விடும்போது குறைந்த மாறுபாடு கொண்ட தரவு அதிக எடையைப் பெறுகிறது. இந்தச் சிக்கலைப் பற்றி மேலும் படிக்கவும் [இங்கே](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [பாடத்திற்குப் பிந்தைய வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## மீளாய்வு & சுயபயிற்சி

K-Means சிமுலேட்டரைப் பாருங்கள் [இதுபோன்ற ஒன்றை](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). மாதிரித் தரவுப் புள்ளிகளைக் காட்சிப்படுத்தவும் அவற்றின் மையப்புள்ளிகளைக் கண்டறியவும் இந்தக் கருவியைப் பயன்படுத்தலாம். தரவின் சீரற்ற தன்மை, குழுக்களின் எண்ணிக்கை, மையப்புள்ளிகளின் எண்ணிக்கை ஆகியவற்றை மாற்றலாம். தரவை எப்படிக் குழுவாக்கலாம் என்பதைப் புரிந்துகொள்ள இது உதவுகிறதா?

மேலும், [K-Means பற்றிய இந்தக் கையேட்டையும்](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) Stanford-இலிருந்து பாருங்கள்.

## பணி

[வெவ்வேறு குழுவாக்க முறைகளை முயற்சிக்கவும்](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**மறுப்பு**:
இந்த ஆவணம் AI மொழிபெயர்ப்பு சேவை [Co-op Translator](https://github.com/Azure/co-op-translator) பயன்படுத்தி மொழிபெயர்க்கப்பட்டுள்ளது. நாங்கள் துல்லியத்திற்காக முயற்சி செய்துள்ளோம், ஆனால் தானாக செய்யப்படும் மொழிபெயர்ப்புகளில் பிழைகள் அல்லது தவறுகள் இருக்கலாம் என்பதை கவனத்தில் கொள்ளவும். அசல் ஆவணம் அதன் தாய்மொழியில் அதிகாரப்பூர்வ ஆதாரமாக கருதப்பட வேண்டும். முக்கியமான தகவல்களுக்கு, தொழில்நுட்பமான மனித மொழிபெயர்ப்பு பரிந்துரைக்கப்படுகிறது. இந்த மொழிபெயர்ப்பைப் பயன்படுத்துவதால் ஏற்படும் எந்த தவறான புரிதல்கள் அல்லது தவறான விளக்கத்திற்கும் நாங்கள் பொறுப்பில்வில்லை.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->