# K-Means kümeleme

## [Ders öncesi sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Bu derste, Scikit-learn'i ve daha önce içe aktardığınız Nijerya müzik veri kümesini kullanarak kümeler oluşturmayı öğreneceksiniz. Kümeleme için K-Means'in temellerini ele alacağız. Önceki derste öğrendiğiniz gibi, kümelerle çalışmanın birçok yolu olduğunu ve kullanacağınız yöntemin verilerinize bağlı olduğunu unutmayın. En yaygın kümeleme tekniği olduğu için K-Means'i deneyeceğiz. Hadi başlayalım!

Öğreneceğiniz terimler:

- Silüet puanı
- Dirsek yöntemi
- Atalet
- Varyans

## Giriş

[K-Means Kümeleme](https://wikipedia.org/wiki/K-means_clustering) sinyal işleme alanından türetilmiş bir yöntemdir. Bir dizi gözlem kullanarak veri gruplarını 'k' kümeye bölmek ve paylaştırmak için kullanılır. Her gözlem, belirli bir veri noktasını en yakın 'ortalamasına' veya kümenin merkez noktasına en yakın grupta toplar.

Kümeler şu şekilde görselleştirilebilir: [Voronoi diyagramları](https://wikipedia.org/wiki/Voronoi_diagram), bunlar bir nokta (ya da 'tohum') ve buna karşılık gelen bölgeyi içerir. 

![Voronoi diyagramı](../../../../translated_images/tr/voronoi.1dc1613fb0439b95.webp)

> İnfografik: [Jen Looper](https://twitter.com/jenlooper)

K-Means kümeleme süreci [üç adımlı bir süreçle yürütülür](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritma, veri kümesinden örnekleme yaparak k sayıda merkez noktası seçer. Ardından döngüye girer:
    1. Her örneği en yakın merkez noktaya atar.
    2. Önceki merkez noktalara atanmış tüm örneklerin ortalama değerini alarak yeni merkez noktalar oluşturur.
    3. Ardından yeni ve eski merkez noktalar arasındaki farkı hesaplar ve merkez noktalar sabitlenene kadar tekrarlar.

K-Means kullanmanın dezavantajlarından biri, 'k' değerini, yani merkez noktaların sayısını belirlemeniz gerekmesidir. Neyse ki 'dirsek yöntemi', 'k' için iyi bir başlangıç değeri tahmin etmenize yardımcı olur. Birazdan deneyeceksiniz.

## Ön koşul

Bu derste şu dosya üzerinde çalışacaksınız: [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) Bu dosyada, önceki derste yaptığınız veri içe aktarma ve ön temizleme işlemleri yer alıyor.

## Alıştırma - hazırlık

Önce şarkı verilerine bir kez daha göz atın.

1. Her sütun için `boxplot()` çağırarak bir kutu grafiği oluşturun:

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

    Bu veriler biraz gürültülü: Her sütunu kutu grafiği olarak gözlemleyerek aykırı değerleri görebilirsiniz.

    ![outliers](../../../../translated_images/tr/boxplots.8228c29dabd0f292.webp)

Veri kümesini inceleyip bu aykırı değerleri kaldırabilirsiniz, ancak bu durumda geriye çok az veri kalır.

1. Şimdilik kümeleme alıştırmanızda kullanacağınız sütunları seçin. Benzer aralıklara sahip olanları seçin ve `artist_top_genre` sütununu sayısal veri olarak kodlayın:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Şimdi hedefleyeceğiniz küme sayısını seçmeniz gerekiyor. Veri kümesinden ayırdığımız 3 şarkı türü olduğunu biliyorsunuz; o hâlde 3'ü deneyelim:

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

Her veri çerçevesi satırı için tahmin edilen kümeleri gösteren bir dizi yazdırıldığını (0, 1 veya 2) görürsünüz.

1. Bu diziyi kullanarak bir 'silüet puanı' hesaplayın:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silüet puanı

1'e yakın bir silüet puanı arayın. Bu puan -1 ile 1 arasında değişir. Puan 1 ise küme yoğundur ve diğer kümelerden iyi ayrılmıştır. 0'a yakın bir değer, örneklerin komşu kümelerin karar sınırına çok yakın olduğu, örtüşen kümeleri gösterir. [(Kaynak)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Puanımız **.53**, yani tam ortada. Bu, verilerimizin bu tür kümelemeye pek uygun olmadığını gösteriyor; ancak devam edelim.

### Alıştırma - model oluşturma

1. İçe aktarın `KMeans` ve kümeleme sürecini başlatın.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Burada açıklanmaya değer birkaç bölüm var.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Dirsek yöntemi

Daha önce, 3 şarkı türü hedeflediğiniz için 3 küme seçmeniz gerektiği sonucuna vardınız. Peki gerçekten öyle mi?

1. Emin olmak için 'dirsek yöntemini' kullanın.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Önceki adımda oluşturduğunuz `wcss` değişkenini kullanarak dirsekteki 'bükülmenin' nerede olduğunu gösteren bir grafik oluşturun; bu, en uygun küme sayısını belirtir. Belki **öyledir** 3!

    ![elbow method](../../../../translated_images/tr/elbow.72676169eed744ff.webp)

## Alıştırma - kümeleri görüntüleme

1. Bu kez üç küme belirleyerek işlemi tekrar deneyin ve kümeleri bir dağılım grafiği olarak görüntüleyin:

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

1. Modelin doğruluğunu kontrol edin:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Bu modelin doğruluğu pek iyi değil ve kümelerin şekli size bunun nedenine dair ipucu veriyor. 

    ![clusters](../../../../translated_images/tr/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/tr/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varyans

Varyans, "Ortalamadan farkların karelerinin ortalaması" olarak tanımlanır [(Kaynak)](https://www.mathsisfun.com/data/standard-deviation.html). Bu kümeleme problemi bağlamında, veri kümemizdeki değerlerin ortalamadan biraz fazla sapma eğiliminde olduğunu ifade eder. 

✅ Bu sorunu düzeltmenin tüm yollarını düşünmek için harika bir fırsat. Verileri biraz daha mı düzenlemeli? Farklı sütunlar mı kullanmalı? Farklı bir algoritma mı denemeli? İpucu: [verilerinizi ölçeklendirmeyi](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) deneyerek normalleştirin ve başka sütunları test edin.

> Kavramı biraz daha iyi anlamak için şu '[varyans hesaplayıcısını](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' deneyin.

---

## 🚀Meydan okuma

Bu not defterinde biraz zaman geçirip parametreleri değiştirin. Verileri daha fazla temizleyerek modelin doğruluğunu artırabilir misiniz (örneğin aykırı değerleri kaldırarak)? Belirli veri örneklerine daha fazla ağırlık vermek için ağırlıklar kullanabilirsiniz. Daha iyi kümeler oluşturmak için başka neler yapabilirsiniz?

İpucu: Verilerinizi ölçeklendirmeyi deneyin. Not defterinde, veri sütunlarının aralıklarını birbirine daha çok benzeten standart ölçeklendirmeyi ekleyen açıklama satırına alınmış bir kod var. Silüet puanının düştüğünü, ancak dirsek grafiğindeki 'kıvrımın' yumuşadığını göreceksiniz. Bunun nedeni, verileri ölçeklendirmeden bırakmanın daha az varyansa sahip verilerin daha fazla ağırlık taşımasına yol açmasıdır. Bu sorun hakkında biraz daha bilgi edinin [buradan](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Ders sonrası sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Gözden Geçirme ve Bireysel Çalışma

Bir K-Means simülatörüne göz atın [örneğin buna](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Örnek veri noktalarını görselleştirmek ve merkez noktalarını belirlemek için bu aracı kullanabilirsiniz. Verilerin rastgeleliğini, küme sayısını ve merkez noktaların sayısını düzenleyebilirsiniz. Bu, verilerin nasıl gruplanabileceği hakkında fikir edinmenize yardımcı oluyor mu?

Ayrıca şuna da göz atın: [K-Means hakkındaki bu bilgilendirme belgesine](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) Stanford'dan.

## Ödev

[Farklı kümeleme yöntemlerini deneyin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->