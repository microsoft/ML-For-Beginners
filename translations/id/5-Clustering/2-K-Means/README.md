# Pengelompokan K-Means

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Dalam pelajaran ini, Anda akan belajar cara membuat klaster menggunakan Scikit-learn dan dataset musik Nigeria yang telah diimpor sebelumnya. Kita akan membahas dasar-dasar K-Means untuk pengelompokan. Ingat, seperti yang telah Anda pelajari pada pelajaran sebelumnya, ada banyak cara untuk bekerja dengan klaster dan metode yang Anda gunakan bergantung pada data Anda. Kita akan mencoba K-Means karena ini adalah teknik pengelompokan yang paling umum. Mari kita mulai!

Istilah yang akan Anda pelajari:

- Skor siluet
- Metode siku
- Inersia
- Varians

## Pendahuluan

[Pengelompokan K-Means](https://wikipedia.org/wiki/K-means_clustering) adalah metode yang berasal dari bidang pemrosesan sinyal. Metode ini digunakan untuk membagi dan mengelompokkan sekumpulan data menjadi klaster 'k' menggunakan serangkaian observasi. Setiap observasi digunakan untuk mengelompokkan titik data tertentu ke 'rata-rata' terdekatnya, atau titik pusat suatu klaster.

Klaster dapat divisualisasikan sebagai [diagram Voronoi](https://wikipedia.org/wiki/Voronoi_diagram), yang mencakup sebuah titik (atau 'benih') beserta wilayah yang sesuai dengannya. 

![diagram Voronoi](../../../../translated_images/id/voronoi.1dc1613fb0439b95.webp)

> infografik oleh [Jen Looper](https://twitter.com/jenlooper)

Proses pengelompokan K-Means [berlangsung dalam tiga tahap](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritme memilih sejumlah k titik pusat dengan mengambil sampel dari dataset. Setelah itu, prosesnya berulang:
    1. Algoritme menetapkan setiap sampel ke centroid terdekat.
    2. Algoritme membuat centroid baru dengan menghitung nilai rata-rata semua sampel yang ditetapkan ke centroid sebelumnya.
    3. Kemudian, algoritme menghitung selisih antara centroid baru dan lama, lalu mengulanginya sampai centroid stabil.

Salah satu kelemahan K-Means adalah Anda perlu menentukan 'k', yaitu jumlah centroid. Untungnya, 'metode siku' membantu memperkirakan nilai awal 'k' yang baik. Anda akan mencobanya sebentar lagi.

## Prasyarat

Dalam pelajaran ini, Anda akan menggunakan [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) file yang mencakup impor data dan pembersihan awal yang Anda lakukan pada pelajaran sebelumnya.

## Latihan - persiapan

Mulailah dengan melihat kembali data lagu.

1. Buat plot kotak dengan memanggil `boxplot()` untuk setiap kolom:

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

    Data ini agak bising: dengan mengamati setiap kolom sebagai plot kotak, Anda dapat melihat pencilan.

    ![outliers](../../../../translated_images/id/boxplots.8228c29dabd0f292.webp)

Anda dapat menelusuri dataset dan menghapus pencilan tersebut, tetapi itu akan membuat data menjadi sangat sedikit.

1. Untuk saat ini, pilih kolom yang akan Anda gunakan untuk latihan pengelompokan. Pilih kolom dengan rentang serupa dan enkode kolom `artist_top_genre` sebagai data numerik:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Sekarang Anda perlu memilih jumlah klaster yang ditargetkan. Anda tahu ada 3 genre lagu yang kita pisahkan dari dataset, jadi mari kita coba 3:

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

Anda akan melihat larik yang dicetak dengan prediksi klaster (0, 1, atau 2) untuk setiap baris dataframe.

1. Gunakan larik ini untuk menghitung 'skor siluet':

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Skor siluet

Carilah skor siluet yang mendekati 1. Skor ini berkisar dari -1 hingga 1. Jika skornya 1, klaster tersebut padat dan terpisah dengan baik dari klaster lain. Nilai yang mendekati 0 menunjukkan klaster yang tumpang tindih, dengan sampel yang sangat dekat dengan batas keputusan klaster tetangga. [(Sumber)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Skor kita adalah **.53**, jadi tepat di tengah. Ini menunjukkan bahwa data kita tidak terlalu cocok untuk jenis pengelompokan ini, tetapi mari kita lanjutkan.

### Latihan - membangun model

1. Impor `KMeans` dan mulai proses pengelompokan.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Ada beberapa bagian di sini yang perlu dijelaskan.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Metode siku

Sebelumnya, Anda menyimpulkan bahwa karena menargetkan 3 genre lagu, Anda harus memilih 3 klaster. Namun, benarkah demikian?

1. Gunakan 'metode siku' untuk memastikannya.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Gunakan variabel `wcss` yang Anda buat pada langkah sebelumnya untuk membuat diagram yang menunjukkan letak 'tekukan' pada siku, yang menandakan jumlah klaster optimal. Mungkin nilainya **adalah** 3!

    ![elbow method](../../../../translated_images/id/elbow.72676169eed744ff.webp)

## 3!

1. Coba prosesnya lagi, kali ini tetapkan tiga klaster dan tampilkan klaster sebagai diagram sebar:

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

1. Periksa akurasi model:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Akurasi model ini tidak terlalu baik, dan bentuk klasternya memberi petunjuk alasannya. 

    ![clusters](../../../../translated_images/id/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/id/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varians

Varians didefinisikan sebagai "rata-rata selisih kuadrat dari nilai rata-rata" [(Sumber)](https://www.mathsisfun.com/data/standard-deviation.html). Dalam konteks masalah pengelompokan ini, istilah tersebut merujuk pada data yang angkanya cenderung menyimpang terlalu jauh dari rata-rata. 

✅ Inilah saat yang tepat untuk memikirkan semua cara yang dapat Anda lakukan untuk mengatasi masalah ini. Ubah datanya sedikit lagi? Gunakan kolom yang berbeda? Gunakan algoritme lain? Petunjuk: Cobalah [melakukan penskalaan pada data](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) untuk menormalkannya dan menguji kolom lain.

> Coba '[kalkulator varians](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' ini untuk lebih memahami konsepnya.

---

## 🚀Tantangan

Luangkan waktu untuk mengutak-atik parameter pada notebook ini. Dapatkah Anda meningkatkan akurasi model dengan membersihkan data lebih lanjut (misalnya, dengan menghapus pencilan)? Anda dapat menggunakan bobot untuk memberi bobot lebih besar pada sampel data tertentu. Apa lagi yang dapat Anda lakukan untuk membuat klaster yang lebih baik?

Petunjuk: Cobalah melakukan penskalaan pada data. Ada kode yang dikomentari dalam notebook yang menambahkan penskalaan standar agar rentang kolom data menjadi lebih serupa. Anda akan melihat bahwa meskipun skor siluet menurun, 'tekukan' pada diagram siku menjadi lebih halus. Ini karena membiarkan data tanpa penskalaan membuat data dengan varians lebih kecil memiliki bobot lebih besar. Baca lebih lanjut tentang masalah ini [di sini](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Kuis setelah pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Tinjauan & Belajar Mandiri

Lihat Simulator K-Means [seperti yang ini](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Anda dapat menggunakan alat ini untuk memvisualisasikan titik data sampel dan menentukan centroid-nya. Anda dapat mengubah keacakan data, jumlah klaster, dan jumlah centroid. Apakah ini membantu Anda memahami cara data dapat dikelompokkan?

Selain itu, lihat juga [handout tentang K-Means ini](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) dari Stanford.

## Tugas

[Cobalah berbagai metode pengelompokan](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->