# Pengenalan kepada pengelompokan

Pengelompokan ialah sejenis [Pembelajaran tanpa penyeliaan](https://wikipedia.org/wiki/Unsupervised_learning) yang mengandaikan bahawa set data tidak berlabel atau inputnya tidak dipadankan dengan output yang telah ditentukan. Pengelompokan menggunakan pelbagai algoritma untuk meneliti data tidak berlabel dan membentuk kumpulan berdasarkan corak yang dikenal pasti dalam data. 

[![No One Like You oleh PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Klik imej di atas untuk menonton video. Sambil anda mempelajari pembelajaran mesin menggunakan pengelompokan, nikmati lagu-lagu Nigerian Dance Hall — ini lagu PSquare yang mendapat penarafan tinggi pada tahun 2014.

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Pengenalan

[Pengelompokan](https://doi.org/10.1007/978-0-387-30164-8_124) sangat berguna untuk meneroka data. Mari lihat sama ada ia boleh membantu menemui trend dan corak dalam cara khalayak Nigeria menikmati muzik.

✅ Luangkan sedikit masa untuk memikirkan kegunaan pengelompokan. Dalam kehidupan sebenar, pengelompokan berlaku setiap kali anda mempunyai timbunan pakaian yang perlu diasingkan mengikut ahli keluarga 🧦👕👖🩲. Dalam sains data, pengelompokan digunakan apabila cuba menganalisis keutamaan pengguna atau menentukan ciri-ciri set data yang tidak berlabel. Pengelompokan membantu menjadikan keadaan yang huru-hara lebih teratur, seperti laci stoking.

[![Pengenalan kepada ML](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Klik imej di atas untuk menonton video: John Guttag dari MIT memperkenalkan pengelompokan

Dalam persekitaran profesional, pengelompokan boleh digunakan untuk menentukan perkara seperti segmentasi pasaran, contohnya menentukan kumpulan umur yang membeli barangan tertentu. Kegunaan lain ialah pengesanan anomali, mungkin untuk mengesan penipuan dalam set data transaksi kad kredit. Anda juga boleh menggunakan pengelompokan untuk mengenal pasti tumor dalam sekumpulan imbasan perubatan. 

✅ Luangkan sedikit masa untuk memikirkan bagaimana anda mungkin pernah menemui pengelompokan ‘dalam situasi sebenar’, dalam persekitaran perbankan, e-dagang atau perniagaan.

> 🎓 Menariknya, analisis kelompok bermula dalam bidang Antropologi dan Psikologi pada tahun 1930-an. Bolehkah anda bayangkan bagaimana ia mungkin digunakan?

Sebagai pilihan lain, anda boleh menggunakannya untuk mengumpulkan hasil carian — contohnya mengikut pautan beli-belah, imej atau ulasan. Pengelompokan berguna apabila anda mempunyai set data yang besar yang ingin dikecilkan dan dianalisis dengan lebih terperinci. Oleh itu, teknik ini boleh digunakan untuk mempelajari data sebelum model lain dibina.

✅ Setelah data anda disusun dalam kelompok, anda memberikan Id kelompok kepadanya. Teknik ini berguna untuk mengekalkan privasi set data; anda boleh merujuk titik data menggunakan Id kelompoknya, bukannya data pengenalan diri yang lebih mendedahkan. Bolehkah anda fikirkan sebab lain untuk merujuk Id kelompok dan bukannya unsur lain dalam kelompok bagi mengenal pastinya?

Perdalam pemahaman anda tentang teknik pengelompokan dalam [modul pembelajaran ini](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Bermula dengan pengelompokan

[Scikit-learn menawarkan pelbagai pilihan](https://scikit-learn.org/stable/modules/clustering.html) kaedah untuk melakukan pengelompokan. Kaedah yang anda pilih bergantung pada kes penggunaan anda. Menurut dokumentasi, setiap kaedah mempunyai pelbagai kelebihan. Berikut ialah jadual ringkas kaedah yang disokong oleh Scikit-learn serta kes penggunaan yang sesuai:

| Nama kaedah                  | Kes penggunaan                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | tujuan umum, induktif                                             |
| Penyebaran afiniti         | banyak kelompok tidak sekata, induktif                                       |
| Anjakan min                   | banyak kelompok tidak sekata, induktif                                       |
| Pengelompokan spektrum          | beberapa kelompok sekata, transduktif                                       |
| Pengelompokan hierarki Ward | banyak kelompok terkekang, transduktif                               |
| Pengelompokan aglomeratif     | banyak kelompok terkekang, jarak bukan Euclidean, transduktif               |
| DBSCAN                       | geometri bukan rata, kelompok tidak sekata, transduktif                       |
| OPTICS                       | geometri bukan rata, kelompok tidak sekata dengan ketumpatan berubah-ubah, transduktif |
| Campuran Gaussian            | geometri rata, induktif                                               |
| BIRCH                        | set data besar dengan pencilan, induktif                                 |

> 🎓 Cara kita membentuk kelompok banyak bergantung pada cara kita mengumpulkan titik data ke dalam kumpulan. Mari kita teliti beberapa istilah:
>
> 🎓 [‘Transduktif’ berbanding ‘induktif’](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Inferens transduktif diterbitkan daripada kes latihan yang diperhatikan dan dipetakan kepada kes ujian tertentu. Inferens induktif diterbitkan daripada kes latihan yang dipetakan kepada peraturan umum, yang kemudiannya digunakan pada kes ujian. 
> 
> Contohnya: Bayangkan anda mempunyai set data yang hanya dilabel sebahagiannya. Sesetengah item ialah ‘rekod’, sesetengahnya ‘CD’, dan ada yang kosong. Tugas anda adalah memberikan label kepada item yang kosong. Jika anda memilih pendekatan induktif, anda akan melatih model untuk mencari ‘rekod’ dan ‘CD’, kemudian menggunakan label tersebut pada data yang tidak berlabel. Pendekatan ini sukar mengelaskan item yang sebenarnya ialah ‘kaset’. Sebaliknya, pendekatan transduktif mengendalikan data yang tidak diketahui ini dengan lebih berkesan kerana ia mengumpulkan item yang serupa, kemudian memberikan label kepada kumpulan tersebut. Dalam kes ini, kelompok mungkin menggambarkan ‘benda muzik berbentuk bulat’ dan ‘benda muzik berbentuk segi empat’. 
> 
> 🎓 [Geometri ‘bukan rata’ berbanding ‘rata’](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Berasal daripada istilah matematik, geometri bukan rata berbanding rata merujuk kepada ukuran jarak antara titik menggunakan kaedah ‘rata’ ([Euclidean](https://wikipedia.org/wiki/Euclidean_geometry)) atau ‘bukan rata’ (bukan Euclidean) geometri. 
>
>‘Rata’ dalam konteks ini merujuk kepada geometri Euclidean (yang sebahagiannya diajar sebagai geometri ‘satah’), manakala bukan rata merujuk kepada geometri bukan Euclidean. Apakah kaitan geometri dengan pembelajaran mesin? Oleh sebab kedua-dua bidang berasaskan matematik, pastinya terdapat cara yang sama untuk mengukur jarak antara titik dalam kelompok, dan hal ini boleh dilakukan dengan cara ‘rata’ atau ‘bukan rata’, bergantung pada sifat data. [Jarak Euclidean](https://wikipedia.org/wiki/Euclidean_distance) diukur sebagai panjang segmen garis antara dua titik. [Jarak bukan Euclidean](https://wikipedia.org/wiki/Non-Euclidean_geometry) diukur sepanjang lengkung. Jika data anda, apabila divisualisasikan, kelihatan tidak berada pada satah, anda mungkin perlu menggunakan algoritma khusus untuk mengendalikannya.
>
![Infografik Geometri Rata berbanding Bukan Rata](../../../../translated_images/ms/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografik oleh [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [‘Jarak’](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Kelompok ditentukan oleh matriks jaraknya, contohnya jarak antara titik. Jarak ini boleh diukur dengan beberapa cara. Kelompok Euclidean ditentukan berdasarkan purata nilai titik dan mempunyai ‘sentroid’ atau titik pusat. Oleh itu, jarak diukur dari sentroid tersebut. Jarak bukan Euclidean merujuk kepada ‘klustroid’, iaitu titik yang paling hampir dengan titik-titik lain. Klustroid pula boleh ditentukan dengan pelbagai cara.
> 
> 🎓 [‘Terkekang’](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Pengelompokan terkekang](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) memperkenalkan pembelajaran ‘separa terselia’ ke dalam kaedah tanpa penyeliaan ini. Hubungan antara titik ditandakan sebagai ‘tidak boleh dipautkan’ atau ‘mesti dipautkan’, lalu beberapa peraturan dikenakan pada set data.
>
>Contohnya: Jika algoritma dibiarkan bebas mengendalikan sekumpulan data yang tidak berlabel atau berlabel separa, kelompok yang dihasilkannya mungkin kurang berkualiti. Dalam contoh di atas, kelompok mungkin mengumpulkan ‘benda muzik berbentuk bulat’, ‘benda muzik berbentuk segi empat’, ‘benda berbentuk segi tiga’ dan ‘biskut’. Jika diberikan beberapa kekangan atau peraturan untuk dipatuhi (“item itu mesti diperbuat daripada plastik”, “item itu perlu dapat menghasilkan muzik”) ini dapat membantu ‘mengekang’ algoritma supaya membuat pilihan yang lebih baik.
> 
> 🎓 ‘Ketumpatan’
> 
> Data yang ‘bising’ dianggap ‘padat’. Apabila diteliti, jarak antara titik dalam setiap kelompoknya mungkin menunjukkan ketumpatan yang berbeza-beza, atau keadaan yang ‘sesak’. Oleh itu, data ini perlu dianalisis menggunakan kaedah pengelompokan yang sesuai. [Artikel ini](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) menunjukkan perbezaan antara penggunaan pengelompokan K-Means dengan algoritma HDBSCAN untuk meneroka set data bising yang mempunyai ketumpatan kelompok tidak sekata.

## Algoritma pengelompokan

Terdapat lebih daripada 100 algoritma pengelompokan, dan penggunaannya bergantung pada sifat data yang ada. Mari kita bincangkan beberapa algoritma utama:

- **Pengelompokan hierarki**. Jika sesuatu objek dikelaskan berdasarkan kedekatannya dengan objek berdekatan dan bukannya objek yang lebih jauh, kelompok dibentuk berdasarkan jarak antara setiap ahlinya dengan objek lain. Pengelompokan aglomeratif Scikit-learn ialah kaedah hierarki.

   ![Infografik Pengelompokan Hierarki](../../../../translated_images/ms/hierarchical.bf59403aa43c8c47.webp)
   > Infografik oleh [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Pengelompokan sentroid**. Algoritma popular ini memerlukan pilihan ‘k’, iaitu bilangan kelompok yang akan dibentuk. Selepas itu, algoritma menentukan titik pusat sesuatu kelompok dan mengumpulkan data di sekeliling titik tersebut. [Pengelompokan K-means](https://wikipedia.org/wiki/K-means_clustering) ialah kaedah pengelompokan sentroid yang popular. Pusat ditentukan menggunakan min terdekat, sebab itulah namanya. Jumlah kuasa dua jarak daripada kelompok diminimumkan.

   ![Infografik Pengelompokan Sentroid](../../../../translated_images/ms/centroid.097fde836cf6c918.webp)
   > Infografik oleh [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Pengelompokan berasaskan taburan**. Berdasarkan pemodelan statistik, pengelompokan berasaskan taburan menumpukan pada penentuan kebarangkalian sesuatu titik data tergolong dalam sesebuah kelompok, lalu menetapkannya sewajarnya. Kaedah campuran Gaussian tergolong dalam jenis ini.

- **Pengelompokan berasaskan ketumpatan**. Titik data diberikan kepada kelompok berdasarkan ketumpatannya atau cara titik-titik itu berkumpul antara satu sama lain. Titik data yang jauh daripada kumpulan dianggap sebagai pencilan atau hingar. DBSCAN, Mean-shift dan OPTICS tergolong dalam jenis pengelompokan ini.

- **Pengelompokan berasaskan grid**. Bagi set data berbilang dimensi, grid dibina dan data dibahagikan antara sel-sel grid tersebut, lalu membentuk kelompok.

## Latihan - kelompokkan data anda

Pengelompokan sebagai teknik sangat dibantu oleh visualisasi yang sesuai. Jadi, mari mulakan dengan memvisualisasikan data muzik kita. Latihan ini akan membantu kita menentukan kaedah pengelompokan yang paling sesuai digunakan berdasarkan sifat data ini.

1. Buka [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) fail dalam folder ini.

1. Import `Seaborn` pakej untuk visualisasi data yang baik.

    ```python
    !pip install seaborn
    ```

1. Tambahkan data lagu daripada [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Muatkan beberapa data tentang lagu ke dalam bingkai data. Bersedia untuk meneroka data ini dengan mengimport pustaka dan memaparkan data:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Semak beberapa baris pertama data:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Dapatkan beberapa maklumat tentang dataframe dengan memanggil `info()`:

    ```python
    df.info()
    ```

   Outputnya kelihatan seperti berikut:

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

1. Semak semula nilai null dengan memanggil `isnull()` dan mengesahkan bahawa jumlahnya ialah 0:

    ```python
    df.isnull().sum()
    ```

    Nampak baik:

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

1. Huraikan data:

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

> 🤔 Jika kita menggunakan pengelompokan, iaitu kaedah tanpa penyeliaan yang tidak memerlukan data berlabel, mengapa kita memaparkan data ini dengan label? Dalam fasa penerokaan data, label ini berguna, tetapi tidak diperlukan untuk algoritma pengelompokan berfungsi. Anda juga boleh membuang tajuk lajur dan merujuk data mengikut nombor lajur. 

Lihat nilai umum data. Perhatikan bahawa populariti boleh bernilai '0', yang menunjukkan lagu yang tiada kedudukan. Kita akan membuangnya sebentar lagi.

1. Gunakan plot bar untuk mengetahui genre yang paling popular:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![paling popular](../../../../translated_images/ms/popular.9c48d84b3386705f.webp)

✅ Jika anda mahu melihat lebih banyak nilai teratas, ubah nilai top `[:5]` kepada nilai yang lebih besar, atau buangkannya untuk melihat semuanya.

Perhatikan bahawa apabila genre teratas dinyatakan sebagai 'Missing', ini bermakna Spotify tidak mengelaskannya. Jadi, mari kita buangkannya.

1. Buang data yang tiada dengan menapisnya keluar

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Sekarang semak semula genre:

    ![most popular](../../../../translated_images/ms/all-genres.1d56ef06cefbfcd6.webp)

1. Tiga genre teratas mendominasi set data ini dengan ketara. Mari tumpukan perhatian pada `afro dancehall`, `afropop`, dan `nigerian pop`, serta tapis set data untuk membuang semua nilai populariti 0 (yang bermakna genre itu tidak diberikan nilai populariti dalam set data dan boleh dianggap sebagai hingar untuk tujuan kita):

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

1. Lakukan ujian ringkas untuk melihat sama ada data mempunyai korelasi yang sangat kuat dalam apa-apa cara:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korelasi](../../../../translated_images/ms/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Adakah terdapat sebarang penumpuan dalam set data ini berkaitan dengan populariti dan kebolehtarian sesebuah lagu yang dirasakan? FacetGrid menunjukkan bulatan sepusat yang sejajar, tanpa mengira genre. Mungkinkah cita rasa warga Nigeria tertumpu pada tahap kebolehtarian tertentu bagi genre ini?  

✅ Cuba titik data yang berbeza (energy, loudness, speechiness) serta lebih banyak atau genre muzik yang berbeza. Apakah yang dapat anda temui? Lihat `df.describe()` jadual untuk melihat taburan umum titik data.

### Latihan - taburan data

Adakah ketiga-tiga genre ini berbeza dengan ketara dari segi tanggapan terhadap kebolehtariannya, berdasarkan populariti?

1. Teliti taburan populariti dan kebolehtarian data tiga genre teratas kita pada paksi x dan y yang diberikan.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Anda boleh melihat bulatan sepusat di sekeliling titik penumpuan umum, yang menunjukkan taburan titik.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/ms/distribution.9be11df42356ca95.webp)

1. Cipta plot serakan:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Plot serakan dengan paksi yang sama menunjukkan corak penumpuan yang serupa

    ![Facetgrid](../../../../translated_images/ms/facetgrid.9b2e65ce707eba1f.webp)

Secara umum, untuk pengelompokan, anda boleh menggunakan plot serakan untuk memaparkan kelompok data. Oleh itu, menguasai jenis visualisasi ini amat berguna. Dalam pelajaran seterusnya, kita akan menggunakan data yang telah ditapis ini dan pengelompokan k-means untuk menemukan kumpulan dalam data ini yang kelihatan bertindih dengan cara yang menarik.

---

## 🚀 Cabaran

Sebagai persediaan untuk pelajaran seterusnya, buat carta tentang pelbagai algoritma pengelompokan yang mungkin anda temui dan gunakan dalam persekitaran produksi. Apakah jenis masalah yang cuba ditangani oleh pengelompokan?

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Ulasan & Pembelajaran Kendiri

Sebelum menggunakan algoritma pengelompokan, seperti yang telah kita pelajari, ada baiknya anda memahami sifat set data anda. Baca lebih lanjut tentang topik ini [di sini](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Artikel yang berguna ini](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) menerangkan pelbagai cara algoritma pengelompokan berkelakuan apabila berhadapan dengan bentuk data yang berbeza.

## Tugasan

[Kaji visualisasi lain untuk pengelompokan](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->