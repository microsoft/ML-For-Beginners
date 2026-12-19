# K-Means क्लस्टरिंग

## [पूर्वतयारी प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/29)

या धड्यात, Scikit-learn आणि तुम्ही यापूर्वी आयात केलेल्या नायजेरियन संगीत डेटासेटचा वापर करून क्लस्टर्स कसे तयार करायचे हे शिकाल. क्लस्टरिंगसाठी K-Means ची मूलतत्त्वे आपण पाहू. मागील धड्यात तुम्ही शिकल्याप्रमाणे, क्लस्टर्ससोबत काम करण्याचे अनेक मार्ग आहेत आणि तुम्ही वापरत असलेली पद्धत तुमच्या डेटावर अवलंबून असते, हे लक्षात ठेवा. K-Means हे सर्वाधिक वापरले जाणारे क्लस्टरिंग तंत्र असल्याने आपण ते वापरून पाहू. चला सुरुवात करूया!

तुम्ही शिकणार असलेल्या संज्ञा:

- सिल्हूट स्कोअरिंग
- एल्बो पद्धत
- इनर्शिया
- व्हेरियन्स

## परिचय

[K-Means क्लस्टरिंग](https://wikipedia.org/wiki/K-means_clustering) ही सिग्नल प्रोसेसिंग क्षेत्रातून आलेली पद्धत आहे. निरीक्षणांच्या मालिकेचा वापर करून डेटाचे गट विभागण्यासाठी आणि त्यांचे 'k' क्लस्टर्समध्ये विभाजन करण्यासाठी ती वापरली जाते. प्रत्येक निरीक्षण दिलेला डेटा पॉइंट त्याच्या सर्वात जवळच्या 'मीन' अर्थात क्लस्टरच्या केंद्रबिंदूजवळ गटबद्ध करण्यास मदत करते.

क्लस्टर्सचे दृश्यरूप [व्होरोनॉय आकृत्यांमध्ये](https://wikipedia.org/wiki/Voronoi_diagram)दाखवता येते, ज्यात एक बिंदू (किंवा 'बीज') आणि त्याचा संबंधित प्रदेश समाविष्ट असतो. 

![व्होरोनॉय आकृती](../../../../translated_images/mr/voronoi.1dc1613fb0439b95.webp)

> इन्फोग्राफिकचे श्रेय [Jen Looper](https://twitter.com/jenlooper)

K-Means क्लस्टरिंग प्रक्रिया [तीन टप्प्यांत पार पडते](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. अल्गोरिदम डेटासेटमधून नमुने घेऊन k केंद्रबिंदू निवडतो. त्यानंतर तो पुढील प्रक्रिया पुन्हा करतो:
    1. तो प्रत्येक नमुना सर्वात जवळच्या सेंट्रॉइडला नेमून देतो.
    2. मागील सेंट्रॉइडना नेमून दिलेल्या सर्व नमुन्यांची सरासरी काढून तो नवीन सेंट्रॉइड तयार करतो.
    3. त्यानंतर, तो नवीन आणि जुन्या सेंट्रॉइडमधील फरक मोजतो आणि सेंट्रॉइड स्थिर होईपर्यंत ही प्रक्रिया पुन्हा करतो.

K-Means वापरण्याचा एक तोटा म्हणजे तुम्हाला 'k' म्हणजेच सेंट्रॉइडची संख्या निश्चित करावी लागते. सुदैवाने, 'एल्बो पद्धत' 'k' साठी चांगले प्रारंभिक मूल्य ठरवण्यास मदत करते. तुम्ही ती थोड्याच वेळात वापरून पाहाल.

## पूर्वतयारी

या धड्यात तुम्ही या फाइलमध्ये काम कराल: [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) या फाइलमध्ये मागील धड्यात केलेले डेटा आयात आणि प्राथमिक स्वच्छतेचे काम समाविष्ट आहे.

## सराव - तयारी

सुरुवातीला गाण्यांच्या डेटाकडे पुन्हा एकदा पाहा.

1. प्रत्येक स्तंभासाठी boxplot तयार करा आणि `boxplot()` ला कॉल करा:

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

    या डेटामध्ये थोडा गोंगाट आहे: प्रत्येक स्तंभाचे boxplot म्हणून निरीक्षण केल्यावर तुम्हाला आउटलायर्स दिसतील.

    ![outliers](../../../../translated_images/mr/boxplots.8228c29dabd0f292.webp)

तुम्ही डेटासेटमधून जाऊन हे आउटलायर्स काढून टाकू शकता, पण त्यामुळे डेटा खूपच कमी उरेल.

1. आत्तासाठी, क्लस्टरिंगच्या सरावासाठी कोणते स्तंभ वापरायचे ते ठरवा. समान श्रेणी असलेले स्तंभ निवडा आणि `artist_top_genre` स्तंभाला संख्यात्मक डेटा म्हणून एन्कोड करा:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. आता किती क्लस्टर्स लक्ष्य करायचे ते निवडायचे आहे. डेटासेटमधून आपण 3 गाण्यांचे प्रकार वेगळे केले आहेत, त्यामुळे 3 वापरून पाहूया:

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

प्रत्येक डेटा फ्रेम पंक्तीसाठी अनुमानित क्लस्टर्स (0, 1 किंवा 2) असलेला अ‍ॅरे मुद्रित झालेला तुम्हाला दिसेल.

1. या अ‍ॅरेचा वापर करून 'सिल्हूट स्कोअर' मोजा:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## सिल्हूट स्कोअर

1 च्या जवळचा सिल्हूट स्कोअर शोधा. हा स्कोअर -1 ते 1 पर्यंत बदलतो. स्कोअर 1 असल्यास क्लस्टर घन आणि इतर क्लस्टर्सपासून स्पष्टपणे वेगळा असतो. 0 जवळचे मूल्य हे एकमेकांवर आच्छादित होणारे क्लस्टर्स दर्शवते, ज्यांतील नमुने शेजारच्या क्लस्टर्सच्या निर्णयसीमेच्या अगदी जवळ असतात. [(स्रोत)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

आपला स्कोअर **.53**, आहे, म्हणजे अगदी मधोमध. यावरून दिसते की आपला डेटा या प्रकारच्या क्लस्टरिंगसाठी विशेष अनुकूल नाही, पण तरीही पुढे सुरू ठेवूया.

### सराव - मॉडेल तयार करा

1. आयात करा `KMeans` आणि क्लस्टरिंग प्रक्रिया सुरू करा.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    इथल्या काही भागांचे स्पष्टीकरण देणे आवश्यक आहे.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### एल्बो पद्धत

तुम्ही 3 गाण्यांचे प्रकार लक्ष्य केले असल्यामुळे 3 क्लस्टर्स निवडायला हवेत, असा निष्कर्ष तुम्ही आधी काढला. पण खरोखर तसे आहे का?

1. 'एल्बो पद्धत' वापरून खात्री करा.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    मागील टप्प्यात तयार केलेला `wcss` व्हेरिएबल वापरून, एल्बोमधील 'वळण' कुठे आहे हे दाखवणारा चार्ट तयार करा. ते क्लस्टर्सची इष्टतम संख्या दर्शवते. कदाचित ते **असेल** 3!

    ![elbow method](../../../../translated_images/mr/elbow.72676169eed744ff.webp)

## सराव - क्लस्टर्स दाखवा

1. प्रक्रिया पुन्हा करून पाहा. यावेळी तीन क्लस्टर्स सेट करा आणि क्लस्टर्स स्कॅटरप्लॉटच्या स्वरूपात दाखवा:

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

1. मॉडेलची अचूकता तपासा:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    या मॉडेलची अचूकता फार चांगली नाही आणि क्लस्टर्सचा आकार त्यामागचे कारण सूचित करतो. 

    ![clusters](../../../../translated_images/mr/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/mr/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## व्हेरियन्स

व्हेरियन्सची व्याख्या म्हणजे “मीनपासूनच्या वर्ग केलेल्या फरकांची सरासरी” [(स्रोत)](https://www.mathsisfun.com/data/standard-deviation.html)अशी आहे. या क्लस्टरिंग समस्येच्या संदर्भात, आपल्या डेटासेटमधील संख्यांचा मीनपासूनचा फरक काहीसा जास्त आहे, असा याचा अर्थ होतो. 

✅ ही समस्या दुरुस्त करण्याच्या सर्व मार्गांचा विचार करण्यासाठी ही उत्तम वेळ आहे. डेटामध्ये आणखी थोडे बदल करा? वेगळे स्तंभ वापरा? वेगळा अल्गोरिदम वापरा? सूचना: प्रयत्न करा [तुमचा डेटा स्केल करण्याचा](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) त्याचे सामान्यीकरण करण्यासाठी आणि इतर स्तंभांची चाचणी घेण्यासाठी.

> ही '[व्हेरियन्स कॅल्क्युलेटर](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' संकल्पना आणखी चांगल्या प्रकारे समजून घेण्यासाठी वापरून पाहा.

---

## 🚀आव्हान

या नोटबुकसोबत थोडा वेळ घालवा आणि पॅरामीटर्समध्ये बदल करून पाहा. डेटा आणखी स्वच्छ करून तुम्ही मॉडेलची अचूकता सुधारू शकता का (उदाहरणार्थ, आउटलायर्स काढून टाकून)? विशिष्ट डेटा नमुन्यांना अधिक महत्त्व देण्यासाठी तुम्ही वेट्स वापरू शकता. अधिक चांगले क्लस्टर्स तयार करण्यासाठी आणखी काय करू शकता?

सूचना: तुमचा डेटा स्केल करून पाहा. नोटबुकमध्ये कमेंट केलेला कोड आहे, जो डेटा स्तंभांच्या श्रेणी एकमेकांशी अधिक जुळवण्यासाठी स्टँडर्ड स्केलिंग जोडतो. सिल्हूट स्कोअर कमी होत असला तरी एल्बो आलेखातील 'वळण' गुळगुळीत होते, हे तुमच्या लक्षात येईल. कारण डेटा स्केल न करता ठेवल्यास कमी व्हेरियन्स असलेल्या डेटाला अधिक महत्त्व मिळते. या समस्येबद्दल आणखी थोडे वाचा [येथे](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [धड्यानंतरची प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## पुनरावलोकन आणि स्व-अभ्यास

K-Means सिम्युलेटर पाहा [उदाहरणार्थ, हे](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/)साधन वापरून तुम्ही नमुना डेटा पॉइंट्सचे दृश्यरूप पाहू शकता आणि त्यांचे सेंट्रॉइड ठरवू शकता. तुम्ही डेटाची यादृच्छिकता, क्लस्टर्सची संख्या आणि सेंट्रॉइडची संख्या संपादित करू शकता. डेटा कशा प्रकारे गटबद्ध केला जाऊ शकतो याची कल्पना येण्यास यामुळे मदत होते का?

तसेच, [K-Means वरील हे हँडआउट](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) Stanford कडून पाहा.

## असाइनमेंट

[वेगवेगळ्या क्लस्टरिंग पद्धती वापरून पाहा](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
हा दस्तऐवज AI भाषांतर सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) चा वापर करून अनुवादित केला आहे. जरी आम्ही अचूकतेसाठी प्रयत्न करतो, तरी कृपया लक्षात घ्या की स्वयंचलित भाषांतरांमध्ये त्रुटी किंवा अचूकतेची कमतरता असू शकते. मूळ दस्तऐवज त्याच्या मूळ भाषेत अधिकृत स्रोत मानला पाहिजे. महत्त्वाची माहिती असल्यास, व्यावसायिक मानवी भाषांतराची शिफारस केली जाते. या भाषांतराच्या वापरामुळे उद्भवणाऱ्या कोणत्याही गैरसमज किंवा चुकीच्या अर्थलावणीसाठी आम्ही जबाबदार नाही.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->