# Membangun model regresi menggunakan Scikit-learn: menyiapkan dan memvisualisasikan data

![Infografik visualisasi data](../../../../translated_images/id/data-visualization.54e56dded7c1a804.webp)

Infografik oleh [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Pelajaran ini tersedia dalam R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Pendahuluan

Kini setelah Anda menyiapkan alat yang dibutuhkan untuk mulai membangun model machine learning dengan Scikit-learn, Anda siap mulai mengajukan pertanyaan tentang data Anda. Saat bekerja dengan data dan menerapkan solusi ML, sangat penting untuk memahami cara mengajukan pertanyaan yang tepat agar potensi dataset Anda dapat dimanfaatkan secara optimal.

Dalam pelajaran ini, Anda akan mempelajari:

- Cara menyiapkan data untuk membangun model.
- Cara menggunakan Matplotlib untuk visualisasi data.
- Cara menggunakan Seaborn untuk visualisasi data yang lebih ekspresif.

## Mengajukan pertanyaan yang tepat tentang data Anda

Pertanyaan yang perlu Anda jawab akan menentukan jenis algoritme ML yang akan digunakan. Kualitas jawaban yang diperoleh akan sangat bergantung pada sifat data Anda.

Lihatlah [data](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) yang disediakan untuk pelajaran ini. Anda dapat membuka file .csv ini di VS Code. Sekilas saja sudah terlihat bahwa ada nilai kosong serta campuran data string dan numerik. Ada juga kolom aneh bernama 'Package' yang datanya merupakan campuran 'sacks', 'bins', dan nilai lainnya. Faktanya, data ini agak berantakan.

[![ML untuk pemula - Cara Menganalisis dan Membersihkan Dataset](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Klik gambar di atas untuk menonton video singkat tentang cara menyiapkan data untuk pelajaran ini.

Faktanya, dataset yang sepenuhnya siap digunakan untuk membuat model ML begitu saja jarang sekali diberikan kepada kita. Dalam pelajaran ini, Anda akan mempelajari cara menyiapkan dataset mentah menggunakan pustaka Python standar. Anda juga akan mempelajari berbagai teknik untuk memvisualisasikan data.

## Studi kasus: 'pasar labu'

Di folder ini, Anda akan menemukan file .csv di `data` folder utama bernama [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) yang memuat 1757 baris data tentang pasar labu, yang dikelompokkan berdasarkan kota. Ini adalah data mentah yang diambil dari [Laporan Standar Pasar Terminal Komoditas Tanaman Khusus](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) yang diterbitkan oleh Departemen Pertanian Amerika Serikat.

### Menyiapkan data

Data ini berada di domain publik. Data ini dapat diunduh dalam banyak file terpisah, masing-masing untuk satu kota, dari situs web USDA. Agar tidak terlalu banyak file terpisah, kami menggabungkan semua data kota ke dalam satu spreadsheet, sehingga sebagian data sudah kami _siapkan_ sebelumnya. Selanjutnya, mari kita cermati datanya lebih dekat.

### Data labu - kesimpulan awal

Apa yang Anda perhatikan dari data ini? Anda sudah melihat bahwa ada campuran string, angka, nilai kosong, dan nilai aneh yang perlu dipahami.

Pertanyaan apa yang dapat Anda ajukan tentang data ini dengan menggunakan teknik regresi? Bagaimana dengan "Memprediksi harga labu yang dijual pada bulan tertentu"? Jika melihat kembali datanya, ada beberapa perubahan yang perlu dilakukan untuk membuat struktur data yang diperlukan bagi tugas tersebut.
## Latihan - menganalisis data labu

Mari gunakan [Pandas](https://pandas.pydata.org/), (yang merupakan kependekan dari `Python Data Analysis`) alat yang sangat berguna untuk membentuk data, guna menganalisis dan menyiapkan data labu ini.

### Pertama, periksa tanggal yang hilang

Pertama, Anda perlu melakukan langkah-langkah untuk memeriksa tanggal yang hilang:

1. Ubah tanggal ke format bulan (tanggal ini menggunakan format AS, jadi formatnya adalah `MM/DD/YYYY`).
2. Ekstrak bulan ke kolom baru.

Buka file _notebook.ipynb_ di Visual Studio Code dan impor spreadsheet ke dalam dataframe Pandas baru.

1. Gunakan `head()` fungsi untuk menampilkan lima baris pertama.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Fungsi apa yang akan Anda gunakan untuk melihat lima baris terakhir?

1. Periksa apakah ada data yang hilang dalam dataframe saat ini:

    ```python
    pumpkins.isnull().sum()
    ```

    Ada data yang hilang, tetapi mungkin tidak akan berpengaruh pada tugas ini.

1. Agar dataframe Anda lebih mudah digunakan, pilih hanya kolom yang diperlukan menggunakan `loc` fungsi yang mengambil sekelompok baris dari dataframe asli (yang diberikan sebagai parameter pertama) dan kolom (yang diberikan sebagai parameter kedua). Ekspresi `:` pada contoh di bawah berarti "semua baris".

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Kedua, tentukan harga rata-rata labu

Pikirkan cara menentukan harga rata-rata labu pada bulan tertentu. Kolom apa yang akan Anda pilih untuk tugas ini? Petunjuk: Anda memerlukan 3 kolom.

Solusi: hitung rata-rata dari kolom `Low Price` dan `High Price` untuk mengisi kolom Price yang baru, lalu ubah kolom Date agar hanya menampilkan bulannya. Untungnya, berdasarkan pemeriksaan di atas, tidak ada data tanggal atau harga yang hilang.

1. Untuk menghitung rata-ratanya, tambahkan kode berikut:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Silakan cetak data apa pun yang ingin Anda periksa menggunakan `print(month)`.

2. Sekarang, salin data yang telah diubah ke dataframe Pandas baru:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Dengan mencetak dataframe, Anda akan melihat dataset yang bersih dan rapi untuk digunakan dalam membangun model regresi baru.

### Tunggu dulu! Ada yang aneh di sini

Jika Anda melihat kolom `Package` , labu dijual dalam berbagai macam ukuran. Ada yang dijual dengan takaran '1 1/9 bushel', ada yang dengan takaran '1/2 bushel', ada yang per buah, per pon, dan ada pula yang dalam kotak besar dengan lebar yang bervariasi.

> Sepertinya labu sangat sulit ditimbang secara konsisten

Setelah menelusuri data aslinya, menarik bahwa semua data yang memiliki `Unit of Sale` bernilai 'EACH' atau 'PER BIN' juga memiliki tipe `Package` per inci, per bin, atau 'each'. Labu tampaknya sangat sulit ditimbang secara konsisten, jadi mari kita saring dengan memilih hanya labu yang memiliki string 'bushel' di kolom `Package` .

1. Tambahkan filter di bagian atas file, di bawah impor .csv awal:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Jika sekarang Anda mencetak datanya, Anda akan melihat bahwa yang diperoleh hanya sekitar 415 baris data berisi labu yang dijual per bushel.

### Tunggu dulu! Masih ada satu hal lagi yang perlu dilakukan

Apakah Anda menyadari bahwa takaran bushel berbeda-beda di setiap baris? Anda perlu menormalkan harga agar ditampilkan per bushel, jadi lakukan perhitungan untuk menyeragamkannya.

1. Tambahkan baris-baris ini setelah blok yang membuat new_pumpkins dataframe:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Menurut [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), berat satu bushel bergantung pada jenis hasil bumi karena bushel merupakan ukuran volume. "Sebagai contoh, satu bushel tomat seharusnya berbobot 56 pon... Daun dan sayuran hijau memakan lebih banyak ruang dengan bobot yang lebih ringan, jadi satu bushel bayam hanya berbobot 20 pon." Semuanya cukup rumit! Mari kita abaikan konversi bushel ke pon dan gunakan harga per bushel saja. Namun, seluruh pembahasan tentang bushel labu ini menunjukkan betapa pentingnya memahami sifat data Anda!

Sekarang, Anda dapat menganalisis harga per unit berdasarkan takaran bushelnya. Jika Anda mencetak data sekali lagi, Anda akan melihat bahwa ukurannya telah diseragamkan.

✅ Apakah Anda menyadari bahwa labu yang dijual dalam takaran setengah bushel harganya sangat mahal? Bisakah Anda menebak alasannya? Petunjuk: labu kecil jauh lebih mahal daripada labu besar, mungkin karena jumlahnya jauh lebih banyak dalam satu bushel, mengingat labu pai besar yang berongga menyisakan banyak ruang kosong.

## Strategi Visualisasi

Salah satu peran ilmuwan data adalah menunjukkan kualitas dan sifat data yang sedang mereka kerjakan. Untuk melakukannya, mereka sering membuat visualisasi yang menarik, seperti plot, grafik, dan bagan yang memperlihatkan berbagai aspek data. Dengan cara ini, mereka dapat menunjukkan secara visual hubungan dan kesenjangan yang sulit ditemukan dengan cara lain.

[![ML untuk pemula - Cara Memvisualisasikan Data dengan Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Klik gambar di atas untuk menonton video singkat tentang cara memvisualisasikan data untuk pelajaran ini.

Visualisasi juga dapat membantu menentukan teknik machine learning yang paling sesuai untuk data. Misalnya, scatterplot yang tampak mengikuti garis menunjukkan bahwa data tersebut cocok untuk latihan regresi linear.

Salah satu pustaka visualisasi data yang berfungsi baik di notebook Jupyter adalah [Matplotlib](https://matplotlib.org/) (yang juga Anda lihat pada pelajaran sebelumnya).

> Pelajari lebih lanjut tentang visualisasi data melalui [tutorial berikut](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Latihan - bereksperimen dengan Matplotlib

Cobalah membuat beberapa plot dasar untuk menampilkan dataframe baru yang baru saja Anda buat. Apa yang akan ditunjukkan oleh plot garis dasar?

1. Impor Matplotlib di bagian atas file, di bawah impor Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Jalankan ulang seluruh notebook untuk memperbarui data.
1. Di bagian bawah notebook, tambahkan sel untuk memplot data sebagai kotak:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Scatterplot yang menunjukkan hubungan harga dengan bulan](../../../../translated_images/id/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Jadikan lebih bermanfaat

Agar bagan menampilkan data yang bermanfaat, biasanya Anda perlu mengelompokkan data dengan cara tertentu. Mari coba membuat plot dengan sumbu y yang menunjukkan bulan dan data yang memperlihatkan distribusi data.

1. Tambahkan sel untuk membuat diagram batang berkelompok:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Diagram batang yang menunjukkan hubungan harga dengan bulan](../../../../translated_images/id/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Latihan - bereksperimen dengan Seaborn

Matplotlib sangat canggih, tetapi diperlukan banyak kode untuk menghasilkan bagan yang tampilannya rapi. [Seaborn](https://seaborn.pydata.org/) adalah pustaka yang dibangun _di atas_ Matplotlib dan dirancang untuk visualisasi data statistik. Pustaka ini bekerja langsung dengan dataframe Pandas, menerapkan gaya bawaan yang menarik, serta memungkinkan Anda membuat plot informatif dengan jauh lebih sedikit kode. Karena Seaborn menghasilkan objek Matplotlib, Anda tetap dapat menggunakan semua yang sudah Anda ketahui tentang Matplotlib untuk menyempurnakan hasilnya.

> Jika Seaborn belum terpasang, pasang dengan `pip install seaborn`.

1. Impor Seaborn di bagian atas notebook, di bawah impor lainnya. Secara konvensional, pustaka ini diimpor sebagai `sns`:

    ```python
    import seaborn as sns
    ```

### Scatter plot untuk menunjukkan hubungan

Bagian penting dari eksplorasi data sebelum membangun model adalah mencari _hubungan_ antarvariabel. Sebuah [scatter plot](https://en.wikipedia.org/wiki/Scatter_plot) adalah salah satu alat terbaik untuk ini: jika titik-titik tampak mengikuti garis, kedua variabel mungkin berkorelasi, yang merupakan tanda baik bahwa model regresi linear dapat digunakan.

1. Buat kembali scatter plot hubungan harga dengan bulan dari sebelumnya, kali ini menggunakan [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (plot relasional)milik Seaborn, yang bekerja langsung dengan kolom dataframe Anda:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Scatterplot Seaborn yang menunjukkan hubungan harga dengan bulan](../../../../translated_images/id/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Anda dapat beralih ke plot garis dengan memberikan `kind="line"`. Seaborn bahkan menggambar pita berbayang yang menunjukkan interval kepercayaan di sekitar garis:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Plot garis Seaborn yang menunjukkan hubungan harga dengan bulan](../../../../translated_images/id/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Diagram batang untuk menampilkan distribusi

Sebelumnya, Anda mengelompokkan data secara manual untuk membuat diagram batang dengan Matplotlib. [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (plot kategoris) dapat melakukan pengelompokan dan agregasi untuk Anda. Secara default, `kind="bar"` menampilkan rata-rata setiap kategori beserta garis hitam yang menunjukkan interval kepercayaan.

1. Buat diagram batang harga rata-rata per bulan:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Diagram batang Seaborn yang menunjukkan distribusi harga per bulan](../../../../translated_images/id/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Peta panas untuk menunjukkan korelasi

Plot sebar membandingkan dua variabel sekaligus. Jika Anda memiliki beberapa kolom numerik, sebuah [peta panas](https://en.wikipedia.org/wiki/Heat_map) memungkinkan Anda melihat kekuatan hubungan antara _setiap_ pasangan kolom sekaligus. Ini cara yang umum untuk mengetahui fitur mana yang paling berkorelasi sebelum memilih data yang akan diberikan ke model (dan jenis diagram yang sama nantinya digunakan untuk menampilkan matriks kebingungan dalam klasifikasi).

1. Buat matriks korelasi dengan Pandas, lalu gambarkan dengan [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Opsi `annot=True` menampilkan nilai korelasi pada setiap sel:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Peta panas Seaborn yang menunjukkan korelasi antara kolom-kolom numerik](../../../../translated_images/id/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib atau Seaborn?

Kedua pustaka ini layak dipelajari:

- **Matplotlib** memberi Anda kendali terperinci atas setiap elemen diagram dan menjadi dasar bagi hampir semua pustaka plotting Python lainnya.
- **Seaborn** menyediakan fungsi tingkat tinggi dan pengaturan bawaan yang menarik untuk diagram statistik, dapat digunakan langsung dengan dataframe, dan sering kali lebih cepat untuk analisis data eksploratif.

Alur kerja yang umum adalah menggunakan Seaborn untuk menjelajahi data dengan cepat, lalu beralih ke Matplotlib saat Anda perlu menyesuaikan detailnya.

---

## 🚀Tantangan

Jelajahi berbagai jenis visualisasi yang ditawarkan Matplotlib dan Seaborn. Jenis mana yang paling sesuai untuk masalah regresi?

## [Kuis setelah kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Tinjauan & Belajar Mandiri

Lihatlah berbagai cara untuk memvisualisasikan data. Buat daftar berbagai pustaka yang tersedia dan catat pustaka mana yang paling sesuai untuk jenis tugas tertentu, misalnya visualisasi 2D dibandingkan dengan visualisasi 3D. Apa yang Anda temukan?

## Tugas

[Menjelajahi visualisasi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->