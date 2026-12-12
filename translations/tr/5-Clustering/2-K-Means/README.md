# K-Means kümeleme

## [Ders öncesi sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Bu derste Scikit-learn ve daha önce içe aktardığınız Nijerya müzik veri kümesini kullanarak kümeler oluşturmayı öğreneceksiniz. Kümeleme için K-Means'in temellerini ele alacağız. Önceki derste öğrendiğiniz gibi kümelerle çalışmanın birçok yolu olduğunu ve kullanacağınız yöntemin verilerinize bağlı olduğunu unutmayın. En yaygın kümeleme tekniği olduğu için K-Means'i deneyeceğiz. Haydi başlayalım!

Öğreneceğiniz terimler:

- Silüet puanlaması
- Dirsek yöntemi
- Atalet
- Varyans

## Giriş

[K-Means kümeleme](https://wikipedia.org/wiki/K-means_clustering) sinyal işleme alanından türetilmiş bir yöntemdir. Bir dizi gözlem kullanarak veri gruplarını 'k' kümeye ayırmak ve bölümlere ayırmak için kullanılır. Her gözlem, belirli bir veri noktasını en yakın 'ortalamaya' ya da bir kümenin merkez noktasına en yakın olacak şekilde gruplandırır.

Kümeler şu şekilde görselleştirilebilir: [Voronoi diyagramları](https://wikipedia.org/wiki/Voronoi_diagram), bunlar bir nokta (ya da 'tohum') ve buna karşılık gelen bölgeyi içerir. 

![Voronoi diyagramı](../../../../translated_images/tr/voronoi.1dc1613fb0439b95.webp)

> bilgi görseli [Jen Looper](https://twitter.com/jenlooper)

K-Means kümeleme süreci [üç adımlı bir süreç olarak yürütülür](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritma, veri kümesinden örnekler seçerek k sayıda merkez noktası belirler. Ardından döngüye girer:
    1. Her örneği en yakın merkeze atar.
    2. Önceki merkezlere atanmış tüm örneklerin ortalama değerini alarak yeni merkezler oluşturur.
    3. Ardından yeni ve eski merkezler arasındaki farkı hesaplar ve merkezler sabitlenene kadar tekrarlar.

K-Means kullanmanın dezavantajlarından biri, 'k' değerini, yani merkez sayısını belirlemeniz gerekmesidir. Neyse ki 'dirsek yöntemi', 'k' için iyi bir başlangıç değerini tahmin etmeye yardımcı olur. Bunu birazdan deneyeceksiniz.

## Ön koşul

Bu derste [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) dosyasında çalışacaksınız; bu dosyada, önceki derste yaptığınız veri içe aktarma ve ön temizleme işlemleri yer alıyor.

## Alıştırma - hazırlık

Şarkı verilerine yeniden göz atarak başlayın.

1. Bir kutu grafiği oluşturun ve her sütun için `boxplot()` çağrısını yapın:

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

    Bu veriler biraz gürültülü: Her sütunu kutu grafiği olarak gözlemlediğinizde aykırı değerleri görebilirsiniz.

    ![outliers](../../../../translated_images/tr/boxplots.8228c29dabd0f292.webp)

Veri kümesini inceleyip bu aykırı değerleri kaldırabilirsiniz, ancak bu, geriye oldukça az veri bırakır.

1. Şimdilik kümeleme alıştırmanızda hangi sütunları kullanacağınızı seçin. Benzer aralıklara sahip olanları seçin ve `artist_top_genre` sütununu sayısal veri olarak kodlayın:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Şimdi kaç kümeyi hedefleyeceğinizi seçmeniz gerekiyor. Veri kümesinden ayırdığımız 3 şarkı türü olduğunu biliyorsunuz; öyleyse 3'ü deneyelim:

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

Her satır için tahmin edilen kümeleri gösteren bir dizi yazdırıldığını görürsünüz (0, 1 veya 2) dataframe'in.

1. Bu diziyi bir 'silüet puanı' hesaplamak için kullanın:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silüet puanı

1'e yakın bir silüet puanı arayın. Bu puan -1 ile 1 arasında değişir. Puan 1 ise küme yoğundur ve diğer kümelerden iyi ayrılmıştır. 0'a yakın bir değer, örneklerin komşu kümelerin karar sınırlarına çok yakın olduğu, örtüşen kümeleri gösterir. [(Kaynak)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Puanımız **.53**, olduğundan tam ortalarda. Bu, verilerimizin bu tür kümelendirmeye pek uygun olmadığını gösteriyor; yine de devam edelim.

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

    Burada açıklamaya değer birkaç bölüm var.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Dirsek yöntemi

Daha önce, 3 şarkı türünü hedeflediğiniz için 3 küme seçmeniz gerektiği sonucuna varmıştınız. Peki gerçekten öyle mi?

1. Emin olmak için 'dirsek yöntemini' kullanın.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Kullandığınız `wcss` değişkeniyle, dirseğin 'kıvrımının' nerede olduğunu gösteren bir grafik oluşturun; bu, en uygun küme sayısını belirtir. Belki de **gerçekten** 3!

    ![elbow method](../../../../translated_images/tr/elbow.72676169eed744ff.webp)

## Alıştırma - kümeleri görüntüleme

1. Bu kez üç küme belirleyerek süreci yeniden deneyin ve kümeleri dağılım grafiği olarak görüntüleyin:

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

    Bu modelin doğruluğu pek iyi değil ve kümelerin şekli bunun nedenine dair bir ipucu veriyor. 

    ![clusters](../../../../translated_images/tr/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/tr/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varyans

Varyans, "ortalamadan olan kare farklarının ortalaması" olarak tanımlanır [(Kaynak)](https://www.mathsisfun.com/data/standard-deviation.html). Bu kümeleme problemi bağlamında, veri kümemizdeki sayıların ortalamadan biraz fazla sapma eğiliminde olduğu anlamına gelir. 

✅ Bu, bu sorunu çözmenin tüm yollarını düşünmek için harika bir fırsat. Verileri biraz daha düzenleyin mi? Farklı sütunlar mı kullanın? Farklı bir algoritma mı deneyin? İpucu: [verilerinizi ölçeklendirmeyi](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) ve normalleştirip başka sütunları denemeyi deneyin.

> Bu kavramı biraz daha iyi anlamak için şu '[varyans hesaplayıcısını](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' deneyin.

---

## 🚀Meydan okuma

Bu not defteri üzerinde biraz çalışıp parametreleri değiştirin. Örneğin verileri daha fazla temizleyerek modelin doğruluğunu artırabilir misiniz (aykırı değerleri kaldırarak)? Belirli veri örneklerine daha fazla ağırlık vermek için ağırlıklar kullanabilirsiniz. Daha iyi kümeler oluşturmak için başka ne yapabilirsiniz?

İpucu: Verilerinizi ölçeklendirmeyi deneyin. Not defterinde, veri sütunlarının aralıklarını birbirine daha çok benzetmek için standart ölçekleme uygulayan, yorum satırına alınmış bir kod var. Silüet puanının düşerken dirsek grafiğindeki 'kıvrımın' yumuşadığını göreceksiniz. Bunun nedeni, verileri ölçeklendirmeden bırakmanın daha düşük varyansa sahip verilerin daha fazla ağırlık taşımasına yol açmasıdır. Bu sorun hakkında biraz daha fazla bilgi edinin [buradan](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Ders sonrası sınavı](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Gözden geçirme ve bireysel çalışma

Bir K-Means simülatörüne göz atın [örneğin buna](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Örnek veri noktalarını görselleştirmek ve merkezlerini belirlemek için bu aracı kullanabilirsiniz. Verilerin rastgeleliğini, küme sayısını ve merkez sayısını düzenleyebilirsiniz. Bu, verilerin nasıl gruplanabileceği konusunda fikir edinmenize yardımcı oluyor mu?

Ayrıca [K-Means hakkındaki bu bilgilendirme belgesine](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) Stanford'dan, göz atın.

## Ödev

[Farklı kümeleme yöntemlerini deneyin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->