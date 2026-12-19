# Uchanganuzi wa makundi wa K-Means

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Katika somo hili, utajifunza jinsi ya kuunda makundi kwa kutumia Scikit-learn na seti ya data ya muziki wa Nigeria uliyoingiza awali. Tutajadili misingi ya K-Means ya kuunda makundi. Kumbuka kwamba, kama ulivyojifunza katika somo lililopita, kuna njia nyingi za kufanya kazi na makundi, na njia utakayotumia hutegemea data yako. Tutajaribu K-Means kwa kuwa ndiyo mbinu inayotumiwa zaidi ya kuunda makundi. Tuanze!

Maneno utakayojifunza:

- Upimaji wa Silhouette
- Mbinu ya kiwiko
- Inertia
- Tofauti

## Utangulizi

[Uchanganuzi wa Makundi wa K-Means](https://wikipedia.org/wiki/K-means_clustering) ni mbinu iliyotokana na uga wa uchakataji wa mawimbi. Hutumiwa kugawanya data katika makundi ya 'k' kwa kutumia mfululizo wa uchunguzi. Kila uchunguzi husaidia kupanga nukta fulani ya data kwenye 'wastani' ulio karibu nayo zaidi, yaani kitovu cha kundi.

Makundi yanaweza kuonyeshwa kwa taswira kama [michoro ya Voronoi](https://wikipedia.org/wiki/Voronoi_diagram), inayojumuisha nukta (au 'mbegu') na eneo lake linalolingana. 

![mchoro wa Voronoi](../../../../translated_images/sw/voronoi.1dc1613fb0439b95.webp)

> infografia ya [Jen Looper](https://twitter.com/jenlooper)

Mchakato wa kuunda makundi wa K-Means [hufanyika kwa hatua tatu](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoriti huchagua idadi ya k ya vitovu kwa kuchukua sampuli kutoka kwenye seti ya data. Baada ya hapo, hurudia hatua hizi:
    1. Huweka kila sampuli kwenye kitovu kilicho karibu zaidi.
    2. Huunda vitovu vipya kwa kukokotoa wastani wa thamani za sampuli zote zilizowekwa kwenye vitovu vya awali.
    3. Kisha hukokotoa tofauti kati ya vitovu vipya na vya awali, na kurudia hatua hiyo hadi vitovu vitulie.

Kasoro moja ya kutumia K-Means ni kwamba utahitaji kubainisha 'k', yaani idadi ya vitovu. Kwa bahati nzuri, 'mbinu ya kiwiko' husaidia kukadiria thamani nzuri ya kuanzia ya 'k'. Utaijaribu baada ya muda mfupi.

## Sharti la awali

Katika somo hili utafanya kazi kwenye faili [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) linalojumuisha uingizaji wa data na usafishaji wa awali uliofanya katika somo lililopita.

## Zoezi - maandalizi

Anza kwa kutazama tena data ya nyimbo.

1. Unda mchoro wa kisanduku kwa kutumia `boxplot()` kwa kila safu wima:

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

    Data hii ina kelele kiasi: ukichunguza kila safu wima kama mchoro wa kisanduku, unaweza kuona thamani za nje.

    ![outliers](../../../../translated_images/sw/boxplots.8228c29dabd0f292.webp)

Unaweza kupitia seti ya data na kuondoa thamani hizi za nje, lakini hilo lingefanya data iwe chache sana.

1. Kwa sasa, chagua safu wima utakazotumia katika zoezi lako la kuunda makundi. Chagua zilizo na masafa yanayofanana na usimbue safu wima ya `artist_top_genre` kama data ya nambari:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Sasa unahitaji kuchagua idadi ya makundi unayolenga. Unajua kuwa kuna aina 3 za muziki wa nyimbo tulizotenga kutoka kwenye seti ya data, kwa hiyo tujaribu 3:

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

Unaona safu ya makundi yaliyotabiriwa (0, 1, au 2) kwa kila safu mlalo ya fremu ya data.

1. Tumia safu hii kukokotoa 'alama ya silhouette':

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Alama ya Silhouette

Tafuta alama ya silhouette iliyo karibu zaidi na 1. Alama hii hutofautiana kutoka -1 hadi 1, na ikiwa alama ni 1, kundi limejikusanya vizuri na limetenganishwa vyema na makundi mengine. Thamani iliyo karibu na 0 huwakilisha makundi yanayopishana, huku sampuli zikiwa karibu sana na mpaka wa uamuzi wa makundi jirani. [(Chanzo)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Alama yetu ni **.53**, kwa hiyo iko katikati kabisa. Hii inaonyesha kuwa data yetu haifai sana kwa aina hii ya uundaji wa makundi, lakini tuendelee.

### Zoezi - tengeneza modeli

1. Ingiza `KMeans` kisha anza mchakato wa kuunda makundi.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Kuna vipengele vichache hapa vinavyohitaji maelezo.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Mbinu ya kiwiko

Hapo awali, ulikisia kwamba kwa kuwa umelenga aina 3 za muziki wa nyimbo, unapaswa kuchagua makundi 3. Lakini je, ndivyo ilivyo?

1. Tumia 'mbinu ya kiwiko' kuhakikisha.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Tumia kigezo cha `wcss` ulichounda katika hatua iliyotangulia kuunda chati inayoonyesha mahali ambapo kuna 'mkunjo' wa kiwiko, unaoashiria idadi bora ya makundi. Labda **ni** 3!

    ![elbow method](../../../../translated_images/sw/elbow.72676169eed744ff.webp)

## Zoezi - onyesha makundi

1. Jaribu mchakato huo tena, safari hii ukiweka makundi matatu, na uonyeshe makundi kama mchoro wa mtawanyiko:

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

1. Angalia usahihi wa modeli:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Usahihi wa modeli hii si mzuri sana, na umbo la makundi linakupa dokezo la sababu yake. 

    ![clusters](../../../../translated_images/sw/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/sw/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Tofauti

Tofauti hufafanuliwa kama "wastani wa tofauti zilizopandishwa mraba kutoka kwenye Wastani" [(Chanzo)](https://www.mathsisfun.com/data/standard-deviation.html). Katika muktadha wa tatizo hili la kuunda makundi, inarejelea data ambayo nambari za seti yetu ya data hutofautiana mno na wastani. 

✅ Huu ni wakati mzuri wa kufikiria njia zote unazoweza kutumia kurekebisha tatizo hili. Rekebisha data zaidi kidogo? Tumia safu wima tofauti? Tumia algoriti tofauti? Dokezo: Jaribu [kusawazisha data yako](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) ili kuifanya iwe sanifu na ujaribu safu wima nyingine.

> Jaribu hiki '[kikokotoo cha tofauti](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' ili kuelewa dhana hii zaidi.

---

## 🚀Changamoto

Tumia muda kwenye daftari hili na urekebishe vigezo. Je, unaweza kuboresha usahihi wa modeli kwa kusafisha data (zaidi, kwa mfano kwa kuondoa thamani za nje)? Unaweza kutumia uzani ili kuzipa sampuli fulani za data uzito zaidi. Ni nini kingine unachoweza kufanya ili kuunda makundi bora zaidi?

Dokezo: Jaribu kusawazisha data yako. Kuna msimbo uliowekwa maoni kwenye daftari ambao huongeza usawazishaji sanifu ili kufanya safu wima za data zifanane zaidi kwa masafa. Utagundua kuwa ingawa alama ya silhouette inashuka, 'mkunjo' katika grafu ya kiwiko huwa laini zaidi. Hii ni kwa sababu kuacha data bila kusawazishwa huruhusu data yenye tofauti ndogo kuwa na uzito zaidi. Soma zaidi kuhusu tatizo hili [hapa](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Mapitio na kujisomea

Tazama Kiigaji cha K-Means [kama hiki](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Unaweza kutumia zana hii kuonyesha nukta za data za sampuli na kubaini vitovu vyake. Unaweza kuhariri nasibu ya data, idadi ya makundi na idadi ya vitovu. Je, hii inakusaidia kuelewa jinsi data inavyoweza kupangwa katika makundi?

Pia, tazama [kijitabu hiki kuhusu K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) kutoka Stanford.

## Kazi ya nyumbani

[Jaribu mbinu tofauti za kuunda makundi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->