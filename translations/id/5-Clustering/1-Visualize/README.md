# Pengantar clustering

Clustering adalah jenis [Pembelajaran Tanpa Pengawasan](https://wikipedia.org/wiki/Unsupervised_learning) yang mengasumsikan bahwa suatu kumpulan data tidak berlabel atau inputnya tidak dipasangkan dengan output yang telah ditentukan. Clustering menggunakan berbagai algoritme untuk memilah data tanpa label dan mengelompokkannya berdasarkan pola yang ditemukan dalam data. 

[![No One Like You oleh PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Klik gambar di atas untuk menonton video. Sambil mempelajari machine learning dengan clustering, nikmati lagu-lagu Nigerian Dance Hall—ini adalah lagu PSquare yang mendapat rating tinggi pada tahun 2014.

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Pengantar

[Clustering](https://doi.org/10.1007/978-0-387-30164-8_124) sangat berguna untuk eksplorasi data. Mari kita lihat apakah clustering dapat membantu menemukan tren dan pola dalam cara audiens Nigeria menikmati musik.

✅ Luangkan waktu sejenak untuk memikirkan kegunaan clustering. Dalam kehidupan nyata, clustering terjadi setiap kali Anda memiliki setumpuk cucian dan perlu memilah pakaian anggota keluarga 🧦👕👖🩲. Dalam ilmu data, clustering dilakukan saat mencoba menganalisis preferensi pengguna atau menentukan karakteristik kumpulan data yang tidak berlabel. Clustering membantu memahami kekacauan, seperti laci kaus kaki.

[![Pengantar ML](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Klik gambar di atas untuk menonton video: John Guttag dari MIT memperkenalkan clustering

Dalam lingkungan profesional, clustering dapat digunakan untuk menentukan hal-hal seperti segmentasi pasar, misalnya menentukan kelompok usia yang membeli barang tertentu. Kegunaan lainnya adalah mendeteksi anomali, misalnya mendeteksi penipuan dari kumpulan data transaksi kartu kredit. Anda juga dapat menggunakan clustering untuk menemukan tumor dalam sekumpulan hasil pemindaian medis. 

✅ Luangkan waktu sejenak untuk memikirkan bagaimana Anda mungkin pernah menjumpai clustering 'di dunia nyata', dalam konteks perbankan, e-commerce, atau bisnis.

> 🎓 Menariknya, analisis cluster bermula dari bidang Antropologi dan Psikologi pada tahun 1930-an. Bisakah Anda membayangkan bagaimana analisis ini mungkin digunakan?

Sebagai alternatif, Anda dapat menggunakannya untuk mengelompokkan hasil pencarian—misalnya berdasarkan tautan belanja, gambar, atau ulasan. Clustering berguna saat Anda memiliki kumpulan data besar yang ingin diperkecil dan dianalisis secara lebih terperinci. Karena itu, teknik ini dapat digunakan untuk mempelajari data sebelum model lain dibuat.

✅ Setelah data Anda diatur ke dalam cluster, Anda memberinya ID cluster. Teknik ini dapat berguna untuk menjaga privasi kumpulan data; Anda dapat merujuk ke suatu titik data menggunakan ID clusternya, bukan dengan data pengenal lain yang lebih mengungkapkan identitas. Dapatkah Anda memikirkan alasan lain untuk merujuk ke ID cluster alih-alih elemen lain dalam cluster saat mengidentifikasinya?

Perdalam pemahaman Anda tentang teknik clustering dalam [Modul Pembelajaran](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Memulai dengan clustering

[Scikit-learn menawarkan beragam pilihan](https://scikit-learn.org/stable/modules/clustering.html) metode untuk melakukan clustering. Jenis yang Anda pilih bergantung pada kasus penggunaan Anda. Menurut dokumentasi, setiap metode memiliki beragam manfaat. Berikut tabel sederhana tentang metode yang didukung Scikit-learn dan kasus penggunaannya yang sesuai:

| Nama metode                  | Kasus penggunaan                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | serbaguna, induktif                                             |
| Propagasi afinitas         | banyak cluster dengan ukuran tidak merata, induktif                                       |
| Mean-shift                   | banyak cluster dengan ukuran tidak merata, induktif                                       |
| Clustering spektral          | sedikit cluster dengan ukuran merata, transduktif                                       |
| Clustering hierarkis Ward | banyak cluster dengan batasan, transduktif                               |
| Clustering aglomeratif     | banyak cluster dengan batasan, jarak non-Euclidean, transduktif               |
| DBSCAN                       | geometri non-datar, cluster dengan ukuran tidak merata, transduktif                       |
| OPTICS                       | geometri non-datar, cluster dengan ukuran tidak merata dan kepadatan bervariasi, transduktif |
| Campuran Gaussian            | geometri datar, induktif                                               |
| BIRCH                        | kumpulan data besar dengan pencilan, induktif                                 |

> 🎓 Cara kita membuat cluster sangat berkaitan dengan cara mengumpulkan titik data ke dalam kelompok. Mari kita bahas beberapa istilah:
>
> 🎓 ['Transduktif' vs. 'induktif'](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Inferensi transduktif berasal dari kasus pelatihan yang diamati dan dipetakan ke kasus pengujian tertentu. Inferensi induktif berasal dari kasus pelatihan yang dipetakan ke aturan umum, yang kemudian diterapkan ke kasus pengujian. 
> 
> Contoh: Bayangkan Anda memiliki kumpulan data yang hanya diberi label sebagian. Beberapa hal adalah 'rekaman piringan hitam', beberapa 'CD', dan beberapa tidak berlabel. Tugas Anda adalah memberi label pada bagian yang kosong. Jika memilih pendekatan induktif, Anda akan melatih model untuk mengenali 'rekaman piringan hitam' dan 'CD', lalu menerapkan label tersebut ke data yang tidak berlabel. Pendekatan ini akan kesulitan mengklasifikasikan benda yang sebenarnya adalah 'kaset'. Sebaliknya, pendekatan transduktif menangani data yang tidak dikenal ini dengan lebih efektif karena pendekatan tersebut mengelompokkan benda-benda serupa, lalu memberikan label pada kelompoknya. Dalam kasus ini, cluster mungkin mencerminkan 'benda musik berbentuk bulat' dan 'benda musik berbentuk persegi'. 
> 
> 🎓 ['Geometri non-datar' vs. 'datar'](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Berasal dari terminologi matematika, geometri non-datar vs. datar mengacu pada pengukuran jarak antara titik-titik dengan metode 'datar' ([Euclidean](https://wikipedia.org/wiki/Euclidean_geometry)) atau 'non-datar' (non-Euclidean) geometris. 
>
>'Datar' dalam konteks ini mengacu pada geometri Euclidean (yang sebagian materinya diajarkan sebagai geometri 'bidang datar'), sedangkan non-datar mengacu pada geometri non-Euclidean. Apa kaitan geometri dengan machine learning? Karena keduanya berakar pada matematika, tentu ada cara yang sama untuk mengukur jarak antara titik-titik dalam cluster. Pengukuran itu dapat dilakukan dengan cara 'datar' atau 'non-datar', bergantung pada sifat datanya. [Jarak Euclidean](https://wikipedia.org/wiki/Euclidean_distance) diukur sebagai panjang ruas garis antara dua titik. [Jarak non-Euclidean](https://wikipedia.org/wiki/Non-Euclidean_geometry) diukur sepanjang kurva. Jika data Anda, setelah divisualisasikan, tampaknya tidak berada pada bidang datar, Anda mungkin perlu menggunakan algoritme khusus untuk menanganinya.
>
![Infografik Geometri Datar vs. Non-datar](../../../../translated_images/id/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografik oleh [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 ['Jarak'](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Cluster ditentukan oleh matriks jaraknya, misalnya jarak antara titik-titik. Jarak ini dapat diukur dengan beberapa cara. Cluster Euclidean ditentukan berdasarkan nilai rata-rata titik-titiknya dan memiliki 'centroid' atau titik pusat. Jadi, jarak diukur berdasarkan jarak ke centroid tersebut. Jarak non-Euclidean merujuk pada 'clustroid', yaitu titik yang paling dekat dengan titik-titik lainnya. Clustroid dapat ditentukan dengan berbagai cara.
> 
> 🎓 ['Berbatasan'](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Clustering dengan batasan](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) memperkenalkan pembelajaran 'semi-supervised' ke dalam metode unsupervised ini. Hubungan antartitik ditandai sebagai 'tidak boleh dihubungkan' atau 'harus dihubungkan', sehingga beberapa aturan diterapkan pada kumpulan data.
>
>Contoh: Jika suatu algoritme dibiarkan bekerja bebas pada sekumpulan data tanpa label atau dengan label sebagian, cluster yang dihasilkan mungkin berkualitas rendah. Pada contoh di atas, cluster mungkin mengelompokkan 'benda musik berbentuk bulat', 'benda musik berbentuk persegi', 'benda berbentuk segitiga', dan 'kue'. Jika diberi beberapa batasan atau aturan yang harus diikuti ("benda harus terbuat dari plastik", "benda harus bisa menghasilkan musik") hal ini dapat membantu 'membatasi' algoritme agar menghasilkan pilihan yang lebih baik.
> 
> 🎓 'Kepadatan'
> 
> Data yang 'bising' dianggap 'padat'. Setelah diperiksa, jarak antara titik-titik di setiap clusternya mungkin menunjukkan tingkat kepadatan yang berbeda-beda, atau 'keramaian'. Karena itu, data ini perlu dianalisis dengan metode clustering yang sesuai. [Artikel ini](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) menunjukkan perbedaan penggunaan algoritme clustering K-Means dan HDBSCAN untuk mengeksplorasi kumpulan data bising dengan kepadatan cluster yang tidak merata.

## Algoritme clustering

Ada lebih dari 100 algoritme clustering, dan penggunaannya bergantung pada sifat data yang tersedia. Mari kita bahas beberapa algoritme utama:

- **Clustering hierarkis**. Jika suatu objek diklasifikasikan berdasarkan kedekatannya dengan objek lain yang berada di dekatnya, bukan dengan objek yang lebih jauh, cluster dibentuk berdasarkan jarak antaranggotanya. Clustering aglomeratif Scikit-learn bersifat hierarkis.

   ![Infografik clustering hierarkis](../../../../translated_images/id/hierarchical.bf59403aa43c8c47.webp)
   > Infografik oleh [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Clustering centroid**. Algoritme populer ini mengharuskan Anda memilih 'k', atau jumlah cluster yang akan dibentuk. Setelah itu, algoritme menentukan titik pusat cluster dan mengumpulkan data di sekitarnya. [Clustering K-means](https://wikipedia.org/wiki/K-means_clustering) adalah jenis clustering centroid yang populer. Pusatnya ditentukan berdasarkan nilai rata-rata terdekat, sesuai namanya. Jarak kuadrat dari cluster diminimalkan.

   ![Infografik clustering centroid](../../../../translated_images/id/centroid.097fde836cf6c918.webp)
   > Infografik oleh [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Clustering berbasis distribusi**. Berlandaskan pemodelan statistik, clustering berbasis distribusi berfokus pada penentuan probabilitas bahwa suatu titik data termasuk dalam sebuah cluster, lalu mengelompokkannya sesuai probabilitas tersebut. Metode campuran Gaussian termasuk jenis ini.

- **Clustering berbasis kepadatan**. Titik data dikelompokkan berdasarkan kepadatannya, atau berdasarkan pengelompokannya di sekitar titik-titik lain. Titik data yang jauh dari kelompok dianggap sebagai pencilan atau derau. DBSCAN, Mean-shift, dan OPTICS termasuk jenis clustering ini.

- **Clustering berbasis grid**. Untuk kumpulan data multidimensi, grid dibuat dan data dibagi ke dalam sel-sel grid, sehingga terbentuk cluster.

## Latihan - kelompokkan data Anda

Clustering sebagai teknik sangat terbantu oleh visualisasi yang tepat. Jadi, mari mulai dengan memvisualisasikan data musik kita. Latihan ini akan membantu kita menentukan metode clustering mana yang paling sesuai dengan sifat data ini.

1. Buka [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) file di folder ini.

1. Impor `Seaborn` paket untuk visualisasi data yang baik.

    ```python
    !pip install seaborn
    ```

1. Tambahkan data lagu dari [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Muat dataframe dengan beberapa data tentang lagu-lagu tersebut. Bersiaplah untuk mengeksplorasi data ini dengan mengimpor pustaka dan menampilkan datanya:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Periksa beberapa baris pertama data:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Dapatkan beberapa informasi tentang dataframe dengan memanggil `info()`:

    ```python
    df.info()
    ```

   Hasilnya terlihat seperti ini:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 530 entries, 0 to 529
    Data columns (total 16 columns):
     #   Column            Non-Null Count  Dtype  
    ---  ------            --------------  -----  
     0   name              530 non-null    object 
     1   album             530 non-null    object 
     2   artist            530 non-null    object 
     3   artist_top_genre  530 non-null    object 
     4   release_date      530 non-null    int64  
     5   length            530 non-null    int64  
     6   popularity        530 non-null    int64  
     7   danceability      530 non-null    float64
     8   acousticness      530 non-null    float64
     9   energy            530 non-null    float64
     10  instrumentalness  530 non-null    float64
     11  liveness          530 non-null    float64
     12  loudness          530 non-null    float64
     13  speechiness       530 non-null    float64
     14  tempo             530 non-null    float64
     15  time_signature    530 non-null    int64  
    dtypes: float64(8), int64(4), object(4)
    memory usage: 66.4+ KB
    ```

1. Periksa kembali nilai null dengan memanggil `isnull()` dan memastikan jumlahnya 0:

    ```python
    df.isnull().sum()
    ```

    Terlihat bagus:

    ```output
    name                0
    album               0
    artist              0
    artist_top_genre    0
    release_date        0
    length              0
    popularity          0
    danceability        0
    acousticness        0
    energy              0
    instrumentalness    0
    liveness            0
    loudness            0
    speechiness         0
    tempo               0
    time_signature      0
    dtype: int64
    ```

1. Deskripsikan datanya:

    ```python
    df.describe()
    ```

    |       | release_date | length      | popularity | danceability | acousticness | energy   | instrumentalness | liveness | loudness  | speechiness | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | count | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | mean  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | std   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | min   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | max   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Jika kita bekerja dengan clustering, metode tanpa supervisi yang tidak memerlukan data berlabel, mengapa kita menampilkan data ini dengan label? Dalam fase eksplorasi data, label-label ini berguna, tetapi tidak diperlukan agar algoritme clustering dapat bekerja. Anda juga bisa menghapus header kolom dan merujuk data berdasarkan nomor kolom. 

Perhatikan nilai umum datanya. Perhatikan bahwa popularity bisa bernilai '0', yang menunjukkan lagu-lagu yang tidak memiliki peringkat. Sebentar lagi kita akan menghapusnya.

1. Gunakan barplot untuk mengetahui genre yang paling populer:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![paling populer](../../../../translated_images/id/popular.9c48d84b3386705f.webp)

✅ Jika Anda ingin melihat lebih banyak nilai teratas, ubah nilai top `[:5]` menjadi lebih besar, atau hapus agar semua nilai terlihat.

Perhatikan, jika genre teratas ditulis sebagai 'Missing', artinya Spotify tidak mengklasifikasikannya, jadi mari kita hapus.

1. Hapus data yang hilang dengan memfilternya

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Sekarang periksa kembali genre-genre tersebut:

    ![most popular](../../../../translated_images/id/all-genres.1d56ef06cefbfcd6.webp)

1. Tiga genre teratas sangat mendominasi dataset ini. Mari kita fokus pada `afro dancehall`, `afropop`, dan `nigerian pop`, sekaligus menyaring dataset untuk menghapus apa pun yang memiliki nilai popularity 0 (yang berarti data tersebut tidak diberi klasifikasi popularity dalam dataset dan dapat dianggap sebagai noise untuk keperluan kita):

    ```python
    # value_counts() lists genres from most to least common; keep the names of the top three
    top_genres = df['artist_top_genre'].value_counts().index[:3]
    # Keep rows in one of those genres (isin) that also have a popularity above 0
    df = df[df['artist_top_genre'].isin(top_genres) & (df['popularity'] > 0)]
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

1. Lakukan pengujian singkat untuk melihat apakah data memiliki korelasi yang sangat kuat dalam cara tertentu:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korelasi](../../../../translated_images/id/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Apakah ada konvergensi dalam dataset ini terkait persepsi popularitas dan danceability sebuah lagu? FacetGrid menunjukkan bahwa ada lingkaran-lingkaran konsentris yang sejajar, apa pun genrenya. Mungkinkah selera warga Nigeria bertemu pada tingkat danceability tertentu untuk genre ini?  

✅ Coba titik data yang berbeda (energy, loudness, speechiness) serta genre musik lain atau lebih banyak genre. Apa yang bisa Anda temukan? Lihat `df.describe()` tabel untuk mengetahui sebaran umum titik-titik data tersebut.

### Latihan - distribusi data

Apakah ketiga genre ini berbeda secara signifikan dalam persepsi danceability berdasarkan popularitasnya?

1. Periksa distribusi data tiga genre teratas kita untuk popularitas dan danceability pada sumbu x dan y tertentu.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Anda dapat menemukan lingkaran-lingkaran konsentris di sekitar titik konvergensi umum, yang menunjukkan sebaran titik-titik data.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/id/distribution.9be11df42356ca95.webp)

1. Buat scatter plot:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Scatterplot dengan sumbu yang sama menunjukkan pola konvergensi serupa

    ![Facetgrid](../../../../translated_images/id/facetgrid.9b2e65ce707eba1f.webp)

Secara umum, untuk clustering, Anda dapat menggunakan scatterplot untuk menampilkan klaster data, jadi menguasai jenis visualisasi ini sangat berguna. Pada pelajaran berikutnya, kita akan menggunakan data yang telah difilter ini dan menerapkan k-means clustering untuk menemukan kelompok-kelompok dalam data yang tampaknya saling tumpang tindih dengan cara yang menarik.

---

## 🚀 Tantangan

Sebagai persiapan untuk pelajaran berikutnya, buatlah bagan tentang berbagai algoritme clustering yang mungkin Anda temukan dan gunakan di lingkungan produksi. Jenis masalah apa yang ingin ditangani oleh clustering?

## [Kuis setelah pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Tinjauan & Belajar Mandiri

Sebelum menerapkan algoritme clustering, seperti yang telah kita pelajari, sebaiknya pahami karakteristik dataset Anda. Baca lebih lanjut tentang topik ini [di sini](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Artikel yang bermanfaat ini](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) menjelaskan berbagai cara kerja algoritme clustering yang berbeda berdasarkan bentuk data yang berbeda pula.

## Tugas

[Teliti visualisasi lain untuk clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->