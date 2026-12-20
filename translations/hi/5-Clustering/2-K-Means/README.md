# K-Means क्लस्टरिंग

## [प्री-लेक्चर क्विज़](https://ff-quizzes.netlify.app/en/ml/quiz/29)

इस पाठ में, आप सीखेंगे कि Scikit-learn और पहले आयात किए गए नाइजीरियाई संगीत डेटासेट का उपयोग करके क्लस्टर कैसे बनाए जाते हैं। हम क्लस्टरिंग के लिए K-Means की मूल बातें समझेंगे। ध्यान रखें कि जैसा आपने पिछले पाठ में सीखा था, क्लस्टर के साथ काम करने के कई तरीके हैं और आप कौन-सा तरीका इस्तेमाल करते हैं, यह आपके डेटा पर निर्भर करता है। हम K-Means आज़माएँगे, क्योंकि यह सबसे आम क्लस्टरिंग तकनीक है। चलिए शुरू करते हैं!

आप इन शब्दों के बारे में सीखेंगे:

- सिल्हूट स्कोरिंग
- एल्बो विधि
- इनर्शिया
- वैरिएंस

## परिचय

[K-Means क्लस्टरिंग](https://wikipedia.org/wiki/K-means_clustering) सिग्नल प्रोसेसिंग के क्षेत्र से ली गई एक विधि है। इसका उपयोग कई प्रेक्षणों की शृंखला के आधार पर डेटा के समूहों को 'k' क्लस्टरों में बाँटने और विभाजित करने के लिए किया जाता है। प्रत्येक प्रेक्षण किसी दिए गए डेटा पॉइंट को उसके निकटतम 'माध्य' या क्लस्टर के केंद्र बिंदु के सबसे पास वाले समूह में रखने में मदद करता है।

क्लस्टरों को इस रूप में देखा जा सकता है [वोरोनोई आरेख](https://wikipedia.org/wiki/Voronoi_diagram), जिसमें शामिल होते हैं एक बिंदु (या 'सीड') और उससे संबंधित क्षेत्र। 

![वोरोनोई आरेख](../../../../translated_images/hi/voronoi.1dc1613fb0439b95.webp)

> इन्फोग्राफ़िक: [Jen Looper](https://twitter.com/jenlooper)

K-Means क्लस्टरिंग प्रक्रिया [तीन चरणों में पूरी होती है](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. एल्गोरिदम डेटासेट से नमूने लेकर k संख्या में केंद्र बिंदु चुनता है। इसके बाद, यह एक चक्र चलाता है:
    1. यह प्रत्येक नमूने को निकटतम सेंट्रॉइड को सौंपता है।
    2. यह पिछले सेंट्रॉइड को सौंपे गए सभी नमूनों के माध्य मान से नए सेंट्रॉइड बनाता है।
    3. फिर, यह नए और पुराने सेंट्रॉइड के बीच का अंतर निकालता है और तब तक दोहराता है, जब तक सेंट्रॉइड स्थिर न हो जाएँ।

K-Means के उपयोग की एक कमी यह है कि आपको 'k', यानी सेंट्रॉइड की संख्या तय करनी होगी। सौभाग्य से, 'एल्बो विधि' 'k' के लिए एक अच्छा शुरुआती मान अनुमानित करने में मदद करती है। आप इसे थोड़ी देर में आज़माएँगे।

## पूर्वापेक्षा

इस पाठ में आप इस [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) फ़ाइल पर काम करेंगे, जिसमें पिछले पाठ में किया गया डेटा आयात और शुरुआती सफ़ाई शामिल है।

## अभ्यास - तैयारी

शुरुआत में गानों के डेटा पर एक बार फिर नज़र डालें।

1. एक बॉक्सप्लॉट बनाएँ और इसके लिए `boxplot()` हर कॉलम पर चलाएँ:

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

    इस डेटा में थोड़ा शोर है: हर कॉलम को बॉक्सप्लॉट के रूप में देखने पर आपको आउटलायर दिखाई देंगे।

    ![outliers](../../../../translated_images/hi/boxplots.8228c29dabd0f292.webp)

आप डेटासेट में जाकर इन आउटलायर को हटा सकते हैं, लेकिन इससे डेटा काफ़ी कम रह जाएगा।

1. अभी के लिए, चुनें कि क्लस्टरिंग अभ्यास में आप किन कॉलम का उपयोग करेंगे। समान रेंज वाले कॉलम चुनें और `artist_top_genre` कॉलम को संख्यात्मक डेटा के रूप में एन्कोड करें:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. अब आपको चुनना है कि कितने क्लस्टर रखने हैं। आपको पता है कि डेटासेट से हमने गानों की 3 शैलियाँ निकाली हैं, तो चलिए 3 आज़माते हैं:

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

आपको अनुमानित क्लस्टरों के साथ एक प्रिंट किया हुआ ऐरे दिखाई देता है (0, 1 या 2) डेटाफ़्रेम की हर पंक्ति के लिए।

1. इस ऐरे का उपयोग करके 'सिल्हूट स्कोर' की गणना करें:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## सिल्हूट स्कोर

ऐसा सिल्हूट स्कोर देखें जो 1 के करीब हो। यह स्कोर -1 से 1 तक होता है। यदि स्कोर 1 है, तो क्लस्टर सघन है और अन्य क्लस्टरों से अच्छी तरह अलग है। 0 के पास का मान ऐसे ओवरलैप करने वाले क्लस्टरों को दर्शाता है जिनके नमूने पड़ोसी क्लस्टरों की निर्णय सीमा के बहुत करीब होते हैं। [(स्रोत)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

हमारा स्कोर **.53**, है, यानी ठीक बीच में। इससे पता चलता है कि हमारा डेटा इस प्रकार की क्लस्टरिंग के लिए विशेष रूप से उपयुक्त नहीं है, लेकिन चलिए आगे बढ़ते हैं।

### अभ्यास - मॉडल बनाएँ

1. आयात करें `KMeans` और क्लस्टरिंग प्रक्रिया शुरू करें।

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    यहाँ कुछ ऐसी बातें हैं जिनकी व्याख्या करना ज़रूरी है।

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### एल्बो विधि

पहले, आपने अनुमान लगाया था कि चूँकि आपने गानों की 3 शैलियाँ चुनी हैं, इसलिए आपको 3 क्लस्टर चुनने चाहिए। लेकिन क्या वाकई ऐसा है?

1. इसकी पुष्टि के लिए 'एल्बो विधि' का उपयोग करें।

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    पिछले चरण में बनाए गए `wcss` वेरिएबल का उपयोग करके एक चार्ट बनाएँ, जो दिखाए कि एल्बो में 'मोड़' कहाँ है। यही क्लस्टरों की सर्वोत्तम संख्या बताता है। शायद यह **है** 3!

    ![elbow method](../../../../translated_images/hi/elbow.72676169eed744ff.webp)

## अभ्यास - क्लस्टर दिखाएँ

1. इस प्रक्रिया को फिर से आज़माएँ। इस बार तीन क्लस्टर सेट करें और क्लस्टरों को स्कैटरप्लॉट के रूप में दिखाएँ:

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

1. मॉडल की सटीकता जाँचें:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    इस मॉडल की सटीकता बहुत अच्छी नहीं है, और क्लस्टरों का आकार आपको इसकी वजह का संकेत देता है। 

    ![clusters](../../../../translated_images/hi/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/hi/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## वैरिएंस

वैरिएंस की परिभाषा है: "माध्य से वर्गित अंतरों का औसत" [(स्रोत)](https://www.mathsisfun.com/data/standard-deviation.html). इस क्लस्टरिंग समस्या के संदर्भ में, इसका मतलब है कि हमारे डेटासेट की संख्याएँ माध्य से कुछ ज़्यादा ही दूर जाती हैं। 

✅ इस समस्या को ठीक करने के सभी तरीकों पर विचार करने का यह अच्छा समय है। डेटा में थोड़े और बदलाव करें? अलग-अलग कॉलम इस्तेमाल करें? कोई दूसरा एल्गोरिदम आज़माएँ? संकेत: इसे सामान्यीकृत करने और दूसरे कॉलम जाँचने के लिए [अपने डेटा को स्केल करके देखें](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) .

> इस अवधारणा को थोड़ा और समझने के लिए इस '[वैरिएंस कैलकुलेटर](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' को आज़माएँ।

---

## 🚀चुनौती

इस नोटबुक के साथ कुछ समय बिताएँ और पैरामीटर में बदलाव करें। क्या आप डेटा को और साफ़ करके मॉडल की सटीकता बेहतर कर सकते हैं (उदाहरण के लिए, आउटलायर हटाकर)? आप दिए गए डेटा नमूनों को ज़्यादा महत्व देने के लिए वेट का उपयोग कर सकते हैं। बेहतर क्लस्टर बनाने के लिए आप और क्या कर सकते हैं?

संकेत: अपने डेटा को स्केल करके देखें। नोटबुक में ऐसा कोड टिप्पणी के रूप में मौजूद है जो डेटा कॉलम की रेंज को एक-दूसरे के और करीब लाने के लिए स्टैंडर्ड स्केलिंग जोड़ता है। आप देखेंगे कि सिल्हूट स्कोर घटने के बावजूद, एल्बो ग्राफ़ का 'मोड़' अधिक सहज हो जाता है। ऐसा इसलिए है क्योंकि डेटा को बिना स्केल किए छोड़ने पर कम वैरिएंस वाला डेटा अधिक वज़न पा जाता है। इस समस्या के बारे में थोड़ा और पढ़ें [यहाँ](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [पोस्ट-लेक्चर क्विज़](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## दोहराएँ और स्व-अध्ययन करें

K-Means सिम्युलेटर देखें [जैसे यह वाला](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). इस टूल की मदद से आप नमूना डेटा पॉइंट देख सकते हैं और उनके सेंट्रॉइड निर्धारित कर सकते हैं। आप डेटा की रैंडमनेस, क्लस्टरों की संख्या और सेंट्रॉइड की संख्या बदल सकते हैं। क्या इससे आपको यह समझने में मदद मिलती है कि डेटा को समूहों में कैसे बाँटा जा सकता है?

इसके अलावा, देखें [K-Means पर यह हैंडआउट](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) जो Stanford का है।

## असाइनमेंट

[क्लस्टरिंग के अलग-अलग तरीकों को आज़माएँ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->