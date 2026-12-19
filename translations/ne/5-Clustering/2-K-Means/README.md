# K-Means क्लस्टरिङ

## [पाठअघिको क्विज](https://ff-quizzes.netlify.app/en/ml/quiz/29)

यस पाठमा, तपाईंले पहिले आयात गर्नुभएको Scikit-learn र नाइजेरियाली सङ्गीत डेटासेट प्रयोग गरेर क्लस्टरहरू कसरी बनाउने भन्ने सिक्नुहुनेछ। हामी क्लस्टरिङका लागि K-Means का आधारभूत कुराहरू समेट्नेछौँ। अघिल्लो पाठमा तपाईंले सिक्नुभएझैँ, क्लस्टरहरूसँग काम गर्ने धेरै तरिका छन् र तपाईंले प्रयोग गर्ने विधि तपाईंको डेटामा निर्भर गर्छ। K-Means सबैभन्दा प्रचलित क्लस्टरिङ प्रविधि भएकाले हामी यसलाई प्रयास गर्नेछौँ। सुरु गरौँ!

तपाईंले सिक्ने शब्दहरू:

- सिल्हुएट स्कोरिङ
- एल्बो विधि
- इनर्शिया
- भेरियन्स

## परिचय

[K-Means क्लस्टरिङ](https://wikipedia.org/wiki/K-means_clustering) सिग्नल प्रोसेसिङको क्षेत्रबाट आएको एउटा विधि हो। अवलोकनहरूको शृङ्खला प्रयोग गरेर डेटाका समूहहरूलाई 'k' क्लस्टरमा विभाजन गर्न र छुट्याउन यसलाई प्रयोग गरिन्छ। प्रत्येक अवलोकनले दिइएको डेटा बिन्दुलाई सबैभन्दा नजिकको 'मीन' अर्थात् क्लस्टरको केन्द्रबिन्दुमा रहेको बिन्दुको आधारमा समूहमा राख्न मद्दत गर्छ।

क्लस्टरहरूलाई [Voronoi आरेखहरू](https://wikipedia.org/wiki/Voronoi_diagram)का रूपमा देखाउन सकिन्छ, जसमा एउटा बिन्दु (वा 'बीज') र त्यससँग सम्बन्धित क्षेत्र समावेश हुन्छ। 

![Voronoi आरेख](../../../../translated_images/ne/voronoi.1dc1613fb0439b95.webp)

> इन्फोग्राफिक: [Jen Looper](https://twitter.com/jenlooper)

K-Means क्लस्टरिङ प्रक्रिया [तीन चरणमा अघि बढ्छ](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. एल्गोरिदमले डेटासेटबाट नमुना लिएर k वटा केन्द्रबिन्दु छान्छ। त्यसपछि यसले निम्न प्रक्रिया दोहोर्‍याउँछ:
    1. यसले प्रत्येक नमुनालाई सबैभन्दा नजिकको सेन्ट्रोइडमा राख्छ।
    2. अघिल्ला सेन्ट्रोइडमा राखिएका सबै नमुनाको औसत मान लिएर यसले नयाँ सेन्ट्रोइडहरू बनाउँछ।
    3. त्यसपछि, यसले नयाँ र पुराना सेन्ट्रोइडबीचको भिन्नता गणना गर्छ र सेन्ट्रोइडहरू स्थिर नहुँदासम्म प्रक्रिया दोहोर्‍याउँछ।

K-Means प्रयोग गर्नुको एउटा कमजोरी भनेको तपाईंले 'k' अर्थात् सेन्ट्रोइडहरूको सङ्ख्या तय गर्नुपर्ने हुन्छ। सौभाग्यवश, 'एल्बो विधि' ले 'k' का लागि राम्रो प्रारम्भिक मानको अनुमान लगाउन मद्दत गर्छ। तपाईं यसलाई केही बेरमा प्रयास गर्नुहुनेछ।

## पूर्वापेक्षा

यस पाठमा तपाईंले [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) फाइलमा काम गर्नुहुनेछ, जसमा अघिल्लो पाठमा तपाईंले गर्नुभएको डेटा आयात र प्रारम्भिक सफाइ समावेश छ।

## अभ्यास - तयारी

गीतहरूको डेटालाई फेरि एकपटक हेरेर सुरु गर्नुहोस्।

1. प्रत्येक स्तम्भका लागि `boxplot()` प्रयोग गरेर एउटा बक्सप्लट बनाउनुहोस्:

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

    यो डेटामा केही आवाज छ: प्रत्येक स्तम्भलाई बक्सप्लटका रूपमा हेर्दा तपाईंले अपवाद मानहरू देख्न सक्नुहुन्छ।

    ![outliers](../../../../translated_images/ne/boxplots.8228c29dabd0f292.webp)

तपाईं डेटासेटमा गएर यी अपवाद मानहरू हटाउन सक्नुहुन्छ, तर त्यसो गर्दा डेटा निकै सीमित हुनेछ।

1. अहिलेका लागि, क्लस्टरिङ अभ्यासमा प्रयोग गर्ने स्तम्भहरू छान्नुहोस्। समान दायरा भएका स्तम्भहरू छान्नुहोस् र `artist_top_genre` स्तम्भलाई सङ्ख्यात्मक डेटाका रूपमा सङ्केत गर्नुहोस्:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. अब तपाईंले कति वटा क्लस्टर बनाउने भन्ने छान्नुपर्छ। डेटासेटबाट छुट्याइएका गीतका 3 विधा छन् भन्ने तपाईंलाई थाहा छ, त्यसैले 3 वटा प्रयास गरौँ:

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

तपाईंले प्रत्येक पङ्क्तिका लागि अनुमानित क्लस्टरहरू (0, 1 वा 2) देखाइएको एउटा एरे छापिएको देख्नुहुनेछ।

1. यो एरे प्रयोग गरेर 'सिल्हुएट स्कोर' गणना गर्नुहोस्:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## सिल्हुएट स्कोर

1 नजिकको सिल्हुएट स्कोर खोज्नुहोस्। यो स्कोर -1 देखि 1 सम्म हुन्छ, र स्कोर 1 भएमा क्लस्टर घना हुन्छ र अन्य क्लस्टरहरूबाट राम्रोसँग छुट्टिएको हुन्छ। 0 नजिकको मानले एकअर्कासँग ओभरल्याप भएका क्लस्टरहरू जनाउँछ, जसका नमुनाहरू छिमेकी क्लस्टरहरूको निर्णय सीमाको निकै नजिक हुन्छन्। [(स्रोत)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

हाम्रो स्कोर **.53**, त्यसैले ठीक बीचमा छ। यसले हाम्रो डेटा यस प्रकारको क्लस्टरिङका लागि विशेष उपयुक्त छैन भन्ने देखाउँछ, तर अगाडि बढौँ।

### अभ्यास - मोडेल बनाउनुहोस्

1. आयात गर्नुहोस् `KMeans` र क्लस्टरिङ प्रक्रिया सुरु गर्नुहोस्।

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    यहाँ व्याख्या गर्नुपर्ने केही भागहरू छन्।

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### एल्बो विधि

पहिले, तपाईंले गीतका 3 विधा लक्षित गरेकाले 3 वटा क्लस्टर छान्नुपर्छ भन्ने अनुमान गर्नुभएको थियो। तर के त्यही सही हो?

1. 'एल्बो विधि' प्रयोग गरेर पक्का गर्नुहोस्।

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    अघिल्लो चरणमा बनाएको `wcss` चल प्रयोग गरेर एल्बोको 'मोड' कहाँ छ भन्ने देखाउने चार्ट बनाउनुहोस्। यसले क्लस्टरहरूको इष्टतम सङ्ख्या देखाउँछ। सायद यो **हो** 3!

    ![elbow method](../../../../translated_images/ne/elbow.72676169eed744ff.webp)

## अभ्यास - क्लस्टरहरू देखाउनुहोस्

1. प्रक्रिया फेरि प्रयास गर्नुहोस्। यसपटक तीनवटा क्लस्टर राख्नुहोस् र क्लस्टरहरूलाई स्क्याटरप्लटका रूपमा देखाउनुहोस्:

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

1. मोडेलको शुद्धता जाँच गर्नुहोस्:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    यो मोडेलको शुद्धता त्यति राम्रो छैन, र क्लस्टरहरूको आकारले यसको कारणबारे सङ्केत गर्छ। 

    ![clusters](../../../../translated_images/ne/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/ne/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## भेरियन्स

भेरियन्सलाई "मीनबाटका वर्गीकृत भिन्नताहरूको औसत" भनेर परिभाषित गरिन्छ [(स्रोत)](https://www.mathsisfun.com/data/standard-deviation.html)। यस क्लस्टरिङ समस्याको सन्दर्भमा, यसको अर्थ हाम्रो डेटासेटका सङ्ख्याहरू मीनबाट केही धेरै नै टाढा जान्छन् भन्ने हो। 

✅ यो समस्या समाधान गर्ने सबै तरिकाहरूबारे सोच्ने राम्रो अवसर हो। डेटालाई अलि थप परिमार्जन गर्ने? फरक स्तम्भहरू प्रयोग गर्ने? फरक एल्गोरिदम प्रयोग गर्ने? सङ्केत: यसलाई सामान्यीकरण गर्न [आफ्नो डेटा स्केल गर्नुहोस्](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) र अन्य स्तम्भहरू परीक्षण गर्नुहोस्।

> अवधारणालाई अझ राम्ररी बुझ्न यो '[भेरियन्स क्याल्कुलेटर](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' प्रयास गर्नुहोस्।

---

## 🚀चुनौती

यो नोटबुकमा केही समय बिताएर प्यारामिटरहरू परिमार्जन गर्नुहोस्। थप डेटा सफा गरेर मोडेलको शुद्धता सुधार गर्न सक्नुहुन्छ (उदाहरणका लागि, अपवाद मानहरू हटाएर)? दिइएका डेटा नमुनालाई बढी महत्त्व दिन तपाईंले तौल प्रयोग गर्न सक्नुहुन्छ। अझ राम्रो क्लस्टर बनाउन अरू के गर्न सक्नुहुन्छ?

सङ्केत: आफ्नो डेटा स्केल गर्ने प्रयास गर्नुहोस्। नोटबुकमा टिप्पणी गरिएको कोड छ, जसले डेटा स्तम्भहरूको दायरा एकअर्कासँग अझ मिल्दोजुल्दो बनाउन मानक स्केलिङ थप्छ। सिल्हुएट स्कोर घटे पनि एल्बो ग्राफको 'मोड' चिल्लो भएको तपाईंले देख्नुहुनेछ। यस्तो हुनुको कारण, डेटा स्केल नगर्दा कम भेरियन्स भएको डेटाले बढी भार पाउनु हो। यस समस्याबारे यहाँ [अझ पढ्नुहोस्](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [पाठपछिको क्विज](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## पुनरावलोकन र स्व-अध्ययन

K-Means सिम्युलेटर [जस्तै यो एउटा](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/)हेर्नुहोस्। नमुना डेटा बिन्दुहरू देखाउन र तिनका सेन्ट्रोइडहरू पत्ता लगाउन तपाईं यो उपकरण प्रयोग गर्न सक्नुहुन्छ। तपाईं डेटाको अनियमितता, क्लस्टरहरूको सङ्ख्या र सेन्ट्रोइडहरूको सङ्ख्या सम्पादन गर्न सक्नुहुन्छ। यसले डेटालाई कसरी समूहमा राख्न सकिन्छ भन्ने बुझ्न मद्दत गर्छ?

साथै, [K-Means सम्बन्धी यो ह्यान्डआउट](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) Stanford बाट हेर्नुहोस्।

## असाइनमेन्ट

[विभिन्न क्लस्टरिङ विधिहरू प्रयास गर्नुहोस्](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
यो दस्तावेज़ AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) प्रयोग गरेर अनुवाद गरिएको हो। हामी सही हुन प्रयास गर्छौं, तर कृपया जानकार हुनुस् कि स्वचालित अनुवादमा त्रुटिहरू वा अशुद्धताहरू हुन सक्छन्। मूल दस्तावेज़ यसको मूल भाषामा आधिकारिक स्रोत मानिनुपर्छ। महत्वपूर्ण जानकारीका लागि व्यावसायिक मानव अनुवाद सिफारिस गरिन्छ। यस अनुवादको प्रयोगबाट उत्पन्न कुनै पनि गलत बुझाइ वा त्रुटिको लागि हामी जिम्मेवार छैनौं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->