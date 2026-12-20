# K-Means ക്ലസ്റ്ററിംഗ്

## [പാഠത്തിന് മുമ്പുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/29)

ഈ പാഠത്തിൽ, നിങ്ങൾ മുമ്പ് ഇറക്കുമതി ചെയ്ത Scikit-learn-ഉം നൈജീരിയൻ സംഗീത ഡാറ്റാസെറ്റും ഉപയോഗിച്ച് ക്ലസ്റ്ററുകൾ സൃഷ്ടിക്കുന്നത് പഠിക്കും. ക്ലസ്റ്ററിംഗിനുള്ള K-Means-ന്റെ അടിസ്ഥാന കാര്യങ്ങൾ നാം പരിചയപ്പെടും. മുമ്പത്തെ പാഠത്തിൽ പഠിച്ചതുപോലെ, ക്ലസ്റ്ററുകളിൽ പ്രവർത്തിക്കാൻ പല മാർഗങ്ങളുണ്ട്; നിങ്ങൾ ഉപയോഗിക്കുന്ന രീതി നിങ്ങളുടെ ഡാറ്റയെ ആശ്രയിച്ചിരിക്കും. ഏറ്റവും സാധാരണമായ ക്ലസ്റ്ററിംഗ് സാങ്കേതികതയായതിനാൽ നാം K-Means പരീക്ഷിക്കും. നമുക്ക് തുടങ്ങാം!

നിങ്ങൾ പഠിക്കുന്ന പദങ്ങൾ:

- സിലൂയറ്റ് സ്കോറിംഗ്
- എൽബോ രീതി
- ഇനേർഷ്യ
- വേരിയൻസ്

## ആമുഖം

[K-Means ക്ലസ്റ്ററിംഗ്](https://wikipedia.org/wiki/K-means_clustering) സിഗ്നൽ പ്രോസസ്സിംഗ് മേഖലയിലെ ഒരു രീതിയിൽ നിന്നാണ് ഉരുത്തിരിഞ്ഞത്. നിരീക്ഷണങ്ങളുടെ ഒരു ശ്രേണി ഉപയോഗിച്ച് ഡാറ്റാ ഗ്രൂപ്പുകളെ 'k' ക്ലസ്റ്ററുകളായി വിഭജിക്കാനും വേർതിരിക്കാനും ഇത് ഉപയോഗിക്കുന്നു. ഓരോ നിരീക്ഷണവും ഒരു നിശ്ചിത ഡാറ്റാ പോയിന്റിനെ അതിനടുത്തുള്ള 'ശരാശരി'യിലേക്കോ ക്ലസ്റ്ററിന്റെ കേന്ദ്രബിന്ദുവിലേക്കോ ഗ്രൂപ്പുചെയ്യുന്നു.

ക്ലസ്റ്ററുകളെ ഇങ്ങനെ ദൃശ്യവൽക്കരിക്കാം [വോറോനോയ് ഡയഗ്രങ്ങൾ](https://wikipedia.org/wiki/Voronoi_diagram), അവയിൽ ഒരു ബിന്ദുവും ഉൾപ്പെടുന്നു (അല്ലെങ്കിൽ 'സീഡ്') അതിന് അനുബന്ധമായ പ്രദേശവും. 

![വോറോനോയ് ഡയഗ്രം](../../../../translated_images/ml/voronoi.1dc1613fb0439b95.webp)

> ഇൻഫോഗ്രാഫിക് തയ്യാറാക്കിയത് [ജെൻ ലൂപ്പർ](https://twitter.com/jenlooper)

K-Means ക്ലസ്റ്ററിംഗ് പ്രക്രിയ [മൂന്ന് ഘട്ടങ്ങളിലായാണ് നടക്കുന്നത്](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. ഡാറ്റാസെറ്റിൽ നിന്ന് സാമ്പിൾ എടുത്ത് അൽഗോരിതം k എണ്ണം കേന്ദ്രബിന്ദുക്കൾ തിരഞ്ഞെടുക്കുന്നു. അതിനുശേഷം ഇത് ആവർത്തിക്കുന്നു:
    1. ഓരോ സാമ്പിളിനെയും ഏറ്റവും അടുത്ത സെൻട്രോയിഡിലേക്ക് ഇത് നിയോഗിക്കുന്നു.
    2. മുമ്പത്തെ സെൻട്രോയിഡുകളിലേക്ക് നിയോഗിച്ച എല്ലാ സാമ്പിളുകളുടെയും ശരാശരി മൂല്യം കണക്കാക്കി ഇത് പുതിയ സെൻട്രോയിഡുകൾ സൃഷ്ടിക്കുന്നു.
    3. തുടർന്ന്, പുതിയതും പഴയതുമായ സെൻട്രോയിഡുകൾ തമ്മിലുള്ള വ്യത്യാസം കണക്കാക്കി സെൻട്രോയിഡുകൾ സ്ഥിരമാകുന്നതുവരെ ആവർത്തിക്കുന്നു.

K-Means ഉപയോഗിക്കുന്നതിന്റെ ഒരു പോരായ്മ, സെൻട്രോയിഡുകളുടെ എണ്ണം സൂചിപ്പിക്കുന്ന 'k' നിങ്ങൾ നിശ്ചയിക്കേണ്ടതുണ്ട് എന്നതാണ്. ഭാഗ്യവശാൽ, 'എൽബോ രീതി' 'k'-യുടെ നല്ല പ്രാരംഭ മൂല്യം കണക്കാക്കാൻ സഹായിക്കുന്നു. അല്പസമയത്തിനകം നിങ്ങൾ ഇത് പരീക്ഷിക്കും.

## മുൻവ്യവസ്ഥ

ഈ പാഠത്തിൽ നിങ്ങൾ പ്രവർത്തിക്കുക [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) ഫയലിലാണ്; അതിൽ ഡാറ്റ ഇറക്കുമതിയും കഴിഞ്ഞ പാഠത്തിൽ നിങ്ങൾ നടത്തിയ പ്രാഥമിക ശുചീകരണവും ഉൾപ്പെടുന്നു.

## വ്യായാമം - തയ്യാറെടുപ്പ്

ആദ്യം, പാട്ടുകളുടെ ഡാറ്റ വീണ്ടും പരിശോധിക്കുക.

1. ഓരോ കോളത്തിനും `boxplot()` വിളിച്ച് ഒരു ബോക്സ്‌പ്ലോട്ട് സൃഷ്ടിക്കുക:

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

    ഈ ഡാറ്റയിൽ കുറച്ച് ശബ്ദമുണ്ട്: ഓരോ കോളവും ബോക്സ്‌പ്ലോട്ടായി പരിശോധിക്കുമ്പോൾ, അപവാദ മൂല്യങ്ങൾ കാണാം.

    ![outliers](../../../../translated_images/ml/boxplots.8228c29dabd0f292.webp)

ഡാറ്റാസെറ്റിലൂടെ കടന്ന് ഈ അപവാദ മൂല്യങ്ങൾ നീക്കം ചെയ്യാം, പക്ഷേ അങ്ങനെ ചെയ്താൽ ഡാറ്റ വളരെ പരിമിതമാകും.

1. ഇപ്പോൾ, ക്ലസ്റ്ററിംഗ് വ്യായാമത്തിൽ ഉപയോഗിക്കേണ്ട കോളങ്ങൾ തിരഞ്ഞെടുക്കുക. സമാന ശ്രേണികളുള്ളവ തിരഞ്ഞെടുക്കുകയും `artist_top_genre` കോളത്തെ സംഖ്യാത്മക ഡാറ്റയായി എൻകോഡ് ചെയ്യുകയും ചെയ്യുക:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. ഇനി എത്ര ക്ലസ്റ്ററുകളാണ് ലക്ഷ്യമിടേണ്ടതെന്ന് തിരഞ്ഞെടുക്കണം. ഡാറ്റാസെറ്റിൽ നിന്ന് വേർതിരിച്ചെടുത്തത് 3 പാട്ട് വിഭാഗങ്ങളാണെന്ന് നിങ്ങൾക്കറിയാം; അതിനാൽ 3 പരീക്ഷിക്കാം:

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

ഓരോ വരിയിലും പ്രവചിച്ച ക്ലസ്റ്ററുകളുള്ള ഒരു അറേ പ്രിന്റ് ചെയ്തതായി കാണാം (0, 1, അല്ലെങ്കിൽ 2) ഡാറ്റാഫ്രെയിമിലെ ഓരോ വരിക്കും.

1. ഈ അറേ ഉപയോഗിച്ച് ഒരു 'സിലൂയറ്റ് സ്കോർ' കണക്കാക്കുക:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## സിലൂയറ്റ് സ്കോർ

1-നോട് അടുത്ത സിലൂയറ്റ് സ്കോർ കണ്ടെത്തുക. ഈ സ്കോർ -1 മുതൽ 1 വരെ വ്യത്യാസപ്പെടും; സ്കോർ 1 ആണെങ്കിൽ, ക്ലസ്റ്റർ സാന്ദ്രവും മറ്റ് ക്ലസ്റ്ററുകളിൽ നിന്ന് നന്നായി വേർതിരിക്കപ്പെട്ടതുമാണ്. 0-ന് അടുത്ത മൂല്യം, അയൽ ക്ലസ്റ്ററുകളുടെ തീരുമാന അതിർത്തിക്ക് വളരെ അടുത്തുള്ള സാമ്പിളുകളോടുകൂടിയ, പരസ്പരം ഓവർലാപ്പ് ചെയ്യുന്ന ക്ലസ്റ്ററുകളെ സൂചിപ്പിക്കുന്നു. [(ഉറവിടം)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

നമ്മുടെ സ്കോർ **.53**, ആയതിനാൽ കൃത്യം മധ്യത്തിലാണ്. ഇത്തരത്തിലുള്ള ക്ലസ്റ്ററിംഗിന് നമ്മുടെ ഡാറ്റ പ്രത്യേകിച്ച് അനുയോജ്യമല്ലെന്ന് ഇത് സൂചിപ്പിക്കുന്നു; എന്നാലും നമുക്ക് തുടരാം.

### വ്യായാമം - ഒരു മോഡൽ നിർമ്മിക്കുക

1. ഇറക്കുമതി ചെയ്യുക `KMeans` ക്ലസ്റ്ററിംഗ് പ്രക്രിയ ആരംഭിക്കുക.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    ഇവിടെ വിശദീകരിക്കേണ്ട ചില ഭാഗങ്ങളുണ്ട്.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### എൽബോ രീതി

3 പാട്ട് വിഭാഗങ്ങളാണ് ലക്ഷ്യമിടുന്നതെന്നതിനാൽ 3 ക്ലസ്റ്ററുകൾ തിരഞ്ഞെടുക്കണമെന്നാണ് നിങ്ങൾ മുമ്പ് അനുമാനിച്ചത്. എന്നാൽ അത് ശരിയാണോ?

1. 'എൽബോ രീതി' ഉപയോഗിച്ച് ഉറപ്പാക്കുക.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    ഉപയോഗിക്കുക `wcss` മുമ്പത്തെ ഘട്ടത്തിൽ നിങ്ങൾ നിർമ്മിച്ച വേരിയബിൾ ഉപയോഗിച്ച്, എൽബോയിലെ 'വളവ്' എവിടെയാണെന്ന് കാണിക്കുന്ന ഒരു ചാർട്ട് സൃഷ്ടിക്കുക. അത് ക്ലസ്റ്ററുകളുടെ ഏറ്റവും അനുയോജ്യമായ എണ്ണം സൂചിപ്പിക്കുന്നു. ഒരുപക്ഷേ അത് **ആണ്** 3!

    ![elbow method](../../../../translated_images/ml/elbow.72676169eed744ff.webp)

## വ്യായാമം - ക്ലസ്റ്ററുകൾ പ്രദർശിപ്പിക്കുക

1. പ്രക്രിയ വീണ്ടും പരീക്ഷിക്കുക; ഇത്തവണ മൂന്ന് ക്ലസ്റ്ററുകൾ സജ്ജമാക്കി ക്ലസ്റ്ററുകളെ ഒരു സ്കാറ്റർപ്ലോട്ടായി പ്രദർശിപ്പിക്കുക:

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

1. മോഡലിന്റെ കൃത്യത പരിശോധിക്കുക:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    ഈ മോഡലിന്റെ കൃത്യത അത്ര നല്ലതല്ല; ക്ലസ്റ്ററുകളുടെ ആകൃതി അതിന്റെ കാരണം സൂചിപ്പിക്കുന്നു. 

    ![clusters](../../../../translated_images/ml/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/ml/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## വേരിയൻസ്

വേരിയൻസിനെ "ശരാശരിയിൽ നിന്നുള്ള വർഗ്ഗവ്യത്യാസങ്ങളുടെ ശരാശരി" എന്നാണ് നിർവചിക്കുന്നത് [(ഉറവിടം)](https://www.mathsisfun.com/data/standard-deviation.html). ഈ ക്ലസ്റ്ററിംഗ് പ്രശ്നത്തിന്റെ പശ്ചാത്തലത്തിൽ, നമ്മുടെ ഡാറ്റാസെറ്റിലെ സംഖ്യകൾ ശരാശരിയിൽ നിന്ന് കുറച്ചധികം വ്യതിചലിക്കുന്നുവെന്നാണ് ഇതിന്റെ അർത്ഥം. 

✅ ഈ പ്രശ്നം പരിഹരിക്കാനുള്ള എല്ലാ മാർഗങ്ങളെക്കുറിച്ചും ചിന്തിക്കാൻ പറ്റിയ സമയമാണിത്. ഡാറ്റ കുറച്ചുകൂടി ക്രമീകരിക്കാമോ? വ്യത്യസ്ത കോളങ്ങൾ ഉപയോഗിക്കാമോ? മറ്റൊരു അൽഗോരിതം പരീക്ഷിക്കാമോ? സൂചന: ശ്രമിക്കുക [നിങ്ങളുടെ ഡാറ്റ സ്കെയിൽ ചെയ്യുന്നത്](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) അത് നോർമലൈസ് ചെയ്യാനും മറ്റ് കോളങ്ങൾ പരീക്ഷിക്കാനും.

> ഈ '[വേരിയൻസ് കാൽക്കുലേറ്റർ](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' ഉപയോഗിച്ച് ഈ ആശയം കുറച്ചുകൂടി മനസ്സിലാക്കുക.

---

## 🚀വെല്ലുവിളി

ഈ നോട്ട്ബുക്കിൽ കുറച്ചുസമയം ചെലവഴിച്ച് പാരാമീറ്ററുകൾ മാറ്റിനോക്കുക. ഡാറ്റ കൂടുതൽ വൃത്തിയാക്കി മോഡലിന്റെ കൃത്യത മെച്ചപ്പെടുത്താനാകുമോ (ഉദാഹരണത്തിന്, അപവാദ മൂല്യങ്ങൾ നീക്കംചെയ്ത്)? നിർദ്ദിഷ്ട ഡാറ്റാ സാമ്പിളുകൾക്ക് കൂടുതൽ ഭാരം നൽകാൻ വെയ്റ്റുകൾ ഉപയോഗിക്കാം. മികച്ച ക്ലസ്റ്ററുകൾ സൃഷ്ടിക്കാൻ മറ്റെന്തെല്ലാം ചെയ്യാം?

സൂചന: നിങ്ങളുടെ ഡാറ്റ സ്കെയിൽ ചെയ്യാൻ ശ്രമിക്കുക. ഡാറ്റാ കോളങ്ങളുടെ ശ്രേണികൾ പരസ്പരം കൂടുതൽ അടുത്തതാക്കാൻ സ്റ്റാൻഡേർഡ് സ്കെയിലിംഗ് ചേർക്കുന്ന കമന്റ് ചെയ്ത കോഡ് നോട്ട്ബുക്കിലുണ്ട്. സിലൂയറ്റ് സ്കോർ കുറയുമ്പോഴും എൽബോ ഗ്രാഫിലെ 'വളവ്' മിനുസമാകുന്നത് നിങ്ങൾ കാണും. സ്കെയിൽ ചെയ്യാത്ത ഡാറ്റ ഉപയോഗിക്കുമ്പോൾ കുറഞ്ഞ വേരിയൻസുള്ള ഡാറ്റയ്ക്ക് കൂടുതൽ ഭാരം ലഭിക്കുന്നതാണ് ഇതിന് കാരണം. ഈ പ്രശ്നത്തെക്കുറിച്ച് കുറച്ചുകൂടി വായിക്കുക [ഇവിടെ](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [പാഠാനന്തര ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## ആവർത്തനപഠനവും സ്വയംപഠനവും

ഒരു K-Means സിമുലേറ്റർ പരിശോധിക്കുക [ഇതുപോലുള്ളത്](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). സാമ്പിൾ ഡാറ്റാ പോയിന്റുകൾ ദൃശ്യവൽക്കരിക്കാനും അവയുടെ സെൻട്രോയിഡുകൾ കണ്ടെത്താനും ഈ ഉപകരണം ഉപയോഗിക്കാം. ഡാറ്റയുടെ യാദൃച്ഛികത, ക്ലസ്റ്ററുകളുടെ എണ്ണം, സെൻട്രോയിഡുകളുടെ എണ്ണം എന്നിവ മാറ്റാം. ഡാറ്റയെ എങ്ങനെ ഗ്രൂപ്പുചെയ്യാമെന്ന് മനസ്സിലാക്കാൻ ഇത് സഹായിക്കുന്നുണ്ടോ?

കൂടാതെ, പരിശോധിക്കുക [K-Means-നെക്കുറിച്ചുള്ള ഈ കൈപ്പുസ്തകം](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) സ്റ്റാൻഫോർഡിൽ നിന്നുള്ളത്.

## അസൈൻമെന്റ്

[വ്യത്യസ്ത ക്ലസ്റ്ററിംഗ് രീതികൾ പരീക്ഷിക്കുക](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**അറിയിപ്പ്**:
ഈ രേഖ AI പരിഭാഷാ സേവനം [Co-op Translator](https://github.com/Azure/co-op-translator) ഉപയോഗിച്ച് പരിഭാഷപ്പെടുത്തിയതാണ്. ഞങ്ങൾ കൃത്യതയ്ക്കായി ശ്രമിക്കുന്നുവെങ്കിലും, ഓട്ടോമേറ്റഡ് പരിഭാഷകളിൽ പിഴവുകൾ അല്ലെങ്കിൽ തെറ്റായ വിവരങ്ങൾ ഉണ്ടാകാൻ സാധ്യതയുണ്ട്. അതിന്റെ സ്വാഭാവിക ഭാഷയിലുള്ള അസൽ രേഖയാണ് പ്രാമാണികമായ ഉറവിടമായി പരിഗണിക്കേണ്ടത്. നിർണായകമായ വിവരങ്ങൾക്ക്, പ്രൊഫഷണൽ മനുഷ്യ പരിഭാഷ ശുപാർശ ചെയ്യുന്നു. ഈ പരിഭാഷ ഉപയോഗിച്ച് ഉണ്ടാകുന്ന തെറ്റിദ്ധാരണകൾ അല്ലെങ്കിൽ തെറ്റായ വ്യാഖ്യാനങ്ങൾക്കായി ഞങ്ങൾ ഉത്തരവാദികളല്ല.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->