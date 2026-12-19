# Pengelompokan K-Means

## [Kuiz prakuliah](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Dalam pelajaran ini, anda akan belajar cara mencipta kelompok menggunakan Scikit-learn dan set data muzik Nigeria yang anda import sebelum ini. Kita akan membincangkan asas K-Means untuk pengelompokan. Perlu diingat bahawa, seperti yang anda pelajari dalam pelajaran terdahulu, terdapat banyak cara untuk mengendalikan kelompok dan kaedah yang anda gunakan bergantung pada data anda. Kita akan mencuba K-Means kerana teknik ini merupakan kaedah pengelompokan yang paling lazim. Mari kita mulakan!

Istilah yang akan anda pelajari:

- Pemarkahan siluet
- Kaedah siku
- Inersia
- Varians

## Pengenalan

[Pengelompokan K-Means](https://wikipedia.org/wiki/K-means_clustering) ialah kaedah yang berasal daripada bidang pemprosesan isyarat. Kaedah ini digunakan untuk membahagikan dan mengelompokkan kumpulan data kepada 'k' kelompok menggunakan serangkaian pemerhatian. Setiap pemerhatian membantu mengelompokkan titik data yang diberikan dengan purata terdekatnya, atau titik tengah sesuatu kelompok.

Kelompok-kelompok itu boleh digambarkan sebagai [gambar rajah Voronoi](https://wikipedia.org/wiki/Voronoi_diagram), yang merangkumi satu titik (atau 'benih') dan rantau sepadannya. 

![gambar rajah Voronoi](../../../../translated_images/ms/voronoi.1dc1613fb0439b95.webp)

> infografik oleh [Jen Looper](https://twitter.com/jenlooper)

Proses pengelompokan K-Means [dilaksanakan dalam tiga langkah](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritma memilih k bilangan titik pusat dengan mengambil sampel daripada set data. Selepas itu, algoritma mengulang langkah berikut:
    1. Algoritma menetapkan setiap sampel kepada centroid yang terdekat.
    2. Algoritma mencipta centroid baharu dengan mengambil nilai min semua sampel yang ditetapkan kepada centroid sebelumnya.
    3. Kemudian, algoritma mengira perbezaan antara centroid baharu dengan centroid lama dan mengulanginya sehingga centroid menjadi stabil.

Salah satu kelemahan menggunakan K-Means ialah anda perlu menetapkan 'k', iaitu bilangan centroid. Mujurlah, 'kaedah siku' membantu menganggarkan nilai permulaan yang baik untuk 'k'. Anda akan mencubanya sebentar lagi.

## Prasyarat

Dalam pelajaran ini, anda akan menggunakan [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) fail yang mengandungi import data dan pembersihan awal yang anda lakukan dalam pelajaran lepas.

## Latihan - persediaan

Mulakan dengan melihat semula data lagu.

1. Cipta plot kotak dengan memanggil `boxplot()` untuk setiap lajur:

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

    Data ini agak bising: dengan memerhatikan setiap lajur sebagai plot kotak, anda boleh melihat pencilan.

    ![outliers](../../../../translated_images/ms/boxplots.8228c29dabd0f292.webp)

Anda boleh menyemak seluruh set data dan mengalih keluar pencilan ini, tetapi itu akan menyebabkan data menjadi sangat sedikit.

1. Buat masa ini, pilih lajur yang akan anda gunakan untuk latihan pengelompokan. Pilih lajur yang julatnya serupa dan kodkan `artist_top_genre` lajur itu sebagai data berangka:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Sekarang anda perlu memilih bilangan kelompok sasaran. Anda tahu terdapat 3 genre lagu yang kita asingkan daripada set data, jadi mari kita cuba 3:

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

Anda akan melihat tatasusunan yang dicetak dengan kelompok yang diramalkan (0, 1 atau 2) bagi setiap baris bingkai data.

1. Gunakan tatasusunan ini untuk mengira 'skor siluet':

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Skor siluet

Cari skor siluet yang lebih hampir kepada 1. Skor ini berjulat dari -1 hingga 1, dan jika skornya 1, kelompok itu padat dan terpisah dengan baik daripada kelompok lain. Nilai yang hampir kepada 0 menunjukkan kelompok yang bertindih, dengan sampel yang sangat hampir kepada sempadan keputusan kelompok bersebelahan. [(Sumber)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Skor kita ialah **.53**, jadi tepat di tengah-tengah. Ini menunjukkan bahawa data kita tidak begitu sesuai untuk jenis pengelompokan ini, tetapi mari kita teruskan.

### Latihan - bina model

1. Import `KMeans` dan mulakan proses pengelompokan.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Terdapat beberapa bahagian di sini yang perlu diterangkan.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Kaedah siku

Sebelum ini, anda membuat kesimpulan bahawa memandangkan anda menyasarkan 3 genre lagu, anda patut memilih 3 kelompok. Tetapi benarkah begitu?

1. Gunakan 'kaedah siku' untuk memastikannya.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Gunakan `wcss` pemboleh ubah yang anda bina dalam langkah sebelumnya untuk mencipta carta yang menunjukkan lokasi 'lekukan' pada graf siku, yang menandakan bilangan kelompok optimum. Mungkin nilainya **ialah** 3!

    ![elbow method](../../../../translated_images/ms/elbow.72676169eed744ff.webp)

## Latihan - paparkan kelompok

1. Cuba proses itu sekali lagi, kali ini tetapkan tiga kelompok dan paparkan kelompok sebagai plot serakan:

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

1. Semak ketepatan model:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Ketepatan model ini tidak begitu baik, dan bentuk kelompok memberikan petunjuk sebabnya. 

    ![clusters](../../../../translated_images/ms/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/ms/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varians

Varians ditakrifkan sebagai "purata perbezaan kuasa dua daripada Min" [(Sumber)](https://www.mathsisfun.com/data/standard-deviation.html). Dalam konteks masalah pengelompokan ini, istilah ini merujuk kepada keadaan apabila nombor dalam set data kita cenderung menyimpang terlalu jauh daripada min. 

✅ Ini masa yang sesuai untuk memikirkan semua cara anda boleh membetulkan masalah ini. Ubah data sedikit lagi? Gunakan lajur yang berbeza? Gunakan algoritma yang berbeza? Petunjuk: Cuba [menskalakan data anda](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) untuk menormalkannya dan menguji lajur lain.

> Cuba '[kalkulator varians](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' ini untuk memahami konsep tersebut dengan lebih lanjut.

---

## 🚀Cabaran

Luangkan sedikit masa menggunakan buku nota ini sambil mengubah parameter. Bolehkah anda meningkatkan ketepatan model dengan membersihkan data dengan lebih teliti (contohnya dengan mengalih keluar pencilan)? Anda boleh menggunakan pemberat untuk memberikan pemberat yang lebih tinggi kepada sampel data tertentu. Apa lagi yang boleh anda lakukan untuk menghasilkan kelompok yang lebih baik?

Petunjuk: Cuba skala data anda. Terdapat kod yang dijadikan ulasan dalam buku nota yang menambahkan penskalaan piawai supaya julat lajur data lebih serupa antara satu sama lain. Anda akan mendapati bahawa walaupun skor siluet menurun, 'lekuk' pada graf siku menjadi lebih lancar. Hal ini demikian kerana data yang tidak diskalakan membolehkan data dengan varians yang lebih rendah membawa pemberat yang lebih besar. Baca lebih lanjut tentang masalah ini [di sini](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Kuiz pascakuliahan](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Ulang kaji & pembelajaran kendiri

Lihat Simulator K-Means [seperti yang ini](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Anda boleh menggunakan alat ini untuk menggambarkan titik data sampel dan menentukan centroidnya. Anda boleh mengubah kerawakan data, bilangan kelompok dan bilangan centroid. Adakah alat ini membantu anda memahami cara data boleh dikelompokkan?

Selain itu, lihat juga [risalah tentang K-Means ini](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) daripada Stanford.

## Tugasan

[Cuba kaedah pengelompokan yang berbeza](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->