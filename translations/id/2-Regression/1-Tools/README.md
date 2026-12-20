# Mulai menggunakan Python dan Scikit-learn untuk model regresi

![Ringkasan regresi dalam sketchnote](../../../../translated_images/id/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote oleh [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kuis prapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Pelajaran ini tersedia dalam R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Pendahuluan

Dalam empat pelajaran ini, Anda akan mengetahui cara membangun model regresi. Sebentar lagi kita akan membahas kegunaannya. Namun, sebelum mulai, pastikan Anda memiliki alat yang tepat untuk memulai!

Dalam pelajaran ini, Anda akan belajar cara:

- Mengonfigurasi komputer untuk tugas pembelajaran mesin lokal.
- Menggunakan Jupyter Notebooks.
- Menggunakan Scikit-learn, termasuk menginstalnya.
- Menjelajahi regresi linear melalui latihan langsung.

## Instalasi dan konfigurasi

[![ML untuk pemula - Siapkan alat Anda untuk membangun model Machine Learning](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Klik gambar di atas untuk menonton video singkat tentang konfigurasi komputer untuk ML.

1. **Instal Python**. Pastikan [Python](https://www.python.org/downloads/) sudah terinstal di komputer Anda. Anda akan menggunakan Python untuk banyak tugas ilmu data dan pembelajaran mesin. Sebagian besar sistem komputer sudah menyertakan instalasi Python. Untuk panduan penyiapan, ikuti [tutorial Python untuk Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Namun, beberapa penggunaan Python memerlukan versi perangkat lunak tertentu, sementara penggunaan lainnya memerlukan versi yang berbeda. Karena itu, sebaiknya gunakan [lingkungan virtual](https://docs.python.org/3/library/venv.html).

2. **Instal Visual Studio Code**. Pastikan Visual Studio Code sudah terinstal di komputer Anda. Ikuti petunjuk ini untuk [menginstal Visual Studio Code](https://code.visualstudio.com/) dengan instalasi dasar. Dalam kursus ini, Anda akan menggunakan Python di Visual Studio Code, jadi Anda mungkin ingin mempelajari cara [menggunakan Python di Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Biasakan diri menggunakan Python dengan mempelajari kumpulan [modul pembelajaran](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Menyiapkan Python dengan Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Klik gambar di atas untuk menonton video tentang penggunaan Python di VS Code.

3. **Instal Scikit-learn**, dengan mengikuti [petunjuk ini](https://scikit-learn.org/stable/install.html). Karena Anda perlu memastikan bahwa Anda menggunakan Python 3, sebaiknya gunakan lingkungan virtual. Catatan: jika Anda menginstal pustaka ini di Mac M1, terdapat petunjuk khusus di halaman yang ditautkan di atas.

1. **Instal Jupyter Notebook**. Anda perlu [menginstal paket Jupyter](https://pypi.org/project/jupyter/).

## Lingkungan penulisan ML Anda

Anda akan menggunakan **notebook** untuk mengembangkan kode Python dan membuat model pembelajaran mesin. Jenis berkas ini merupakan alat yang umum digunakan oleh ilmuwan data, dan dapat dikenali dari akhiran atau ekstensi berkasnya `.ipynb`.

Notebook adalah lingkungan interaktif yang memungkinkan pengembang menulis kode, menambahkan catatan, dan menulis dokumentasi seputar kode. Ini sangat berguna untuk proyek eksperimental atau yang berorientasi pada penelitian.

[![ML untuk pemula - Siapkan Jupyter Notebooks untuk mulai membangun model regresi](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Klik gambar di atas untuk menonton video singkat yang memandu Anda mengerjakan latihan ini.

### Latihan - bekerja dengan notebook

Di folder ini, Anda akan menemukan berkas _notebook.ipynb_.

1. Buka _notebook.ipynb_ di Visual Studio Code.

   Server Jupyter akan dimulai dengan Python 3+ berjalan. Di notebook, Anda akan menemukan bagian yang dapat `run`, berupa potongan kode. Anda dapat menjalankan blok kode dengan mengeklik ikon yang menyerupai tombol putar.

1. Pilih `md` ikon dan tambahkan sedikit markdown, lalu teks berikut **# Selamat datang di notebook Anda**.

   Selanjutnya, tambahkan kode Python.

1. Ketik **print('hello notebook')** di blok kode.
1. Pilih panah untuk menjalankan kode.

   Anda akan melihat pernyataan yang dicetak:

    ```output
    hello notebook
    ```

![VS Code dengan notebook yang terbuka](../../../../translated_images/id/notebook.4a3ee31f396b8832.webp)

Anda dapat menyisipkan komentar di antara kode untuk mendokumentasikan notebook.

✅ Luangkan waktu sejenak untuk memikirkan perbedaan lingkungan kerja pengembang web dengan lingkungan kerja ilmuwan data.

## Mulai menggunakan Scikit-learn

Sekarang Python sudah disiapkan di lingkungan lokal Anda dan Anda sudah terbiasa dengan Jupyter Notebooks, mari kita sama-sama membiasakan diri menggunakan Scikit-learn (ucapkan `sci` seperti `science`). Scikit-learn menyediakan [API yang luas](https://scikit-learn.org/stable/modules/classes.html#api-ref) untuk membantu Anda menjalankan tugas ML.

Menurut [situs web mereka](https://scikit-learn.org/stable/getting_started.html), “Scikit-learn adalah pustaka pembelajaran mesin sumber terbuka yang mendukung pembelajaran terawasi dan tak terawasi. Pustaka ini juga menyediakan berbagai alat untuk penyesuaian model, prapemrosesan data, pemilihan dan evaluasi model, serta banyak utilitas lainnya.”

Dalam kursus ini, Anda akan menggunakan Scikit-learn dan alat lainnya untuk membangun model pembelajaran mesin guna menjalankan tugas yang disebut “pembelajaran mesin tradisional”. Kami sengaja tidak membahas jaringan saraf dan pembelajaran mendalam, karena topik tersebut akan dibahas lebih tepat dalam kurikulum “AI untuk Pemula” yang akan datang.

Scikit-learn memudahkan pembuatan dan evaluasi model untuk digunakan. Fokus utamanya adalah penggunaan data numerik dan pustaka ini berisi beberapa himpunan data siap pakai sebagai sarana pembelajaran. Pustaka ini juga menyertakan model siap pakai untuk dicoba oleh siswa. Mari kita pelajari proses memuat data yang telah dikemas dan menggunakan estimator bawaan untuk membuat model ML pertama Anda dengan Scikit-learn menggunakan data dasar.

## Latihan - notebook Scikit-learn pertama Anda

> Tutorial ini terinspirasi oleh [contoh regresi linear](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) di situs web Scikit-learn.


[![ML untuk pemula - Proyek Regresi Linear Pertama Anda di Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Klik gambar di atas untuk menonton video singkat yang memandu Anda mengerjakan latihan ini.

Dalam berkas _notebook.ipynb_ yang terkait dengan pelajaran ini, hapus semua sel dengan mengeklik ikon “tempat sampah”.

Di bagian ini, Anda akan menggunakan himpunan data kecil tentang diabetes yang disertakan dalam Scikit-learn untuk tujuan pembelajaran. Bayangkan Anda ingin menguji pengobatan untuk pasien diabetes. Model pembelajaran mesin dapat membantu menentukan pasien mana yang kemungkinan besar akan merespons pengobatan dengan lebih baik, berdasarkan kombinasi variabel. Bahkan model regresi yang sangat dasar, jika divisualisasikan, dapat menampilkan informasi tentang variabel yang membantu Anda menyusun uji klinis teoretis.

✅ Ada banyak jenis metode regresi, dan pilihan metode bergantung pada jawaban yang Anda cari. Jika ingin memprediksi perkiraan tinggi seseorang berdasarkan usia tertentu, Anda akan menggunakan regresi linear karena yang dicari adalah **nilai numerik**. Jika Anda ingin mengetahui apakah suatu jenis masakan tergolong vegan atau tidak, yang Anda cari adalah **penetapan kategori** jadi Anda akan menggunakan regresi logistik. Anda akan mempelajari lebih lanjut tentang regresi logistik nanti. Pikirkan beberapa pertanyaan yang dapat Anda ajukan terhadap data, dan metode mana yang paling sesuai.

Mari kita mulai mengerjakan tugas ini.

### Impor pustaka

Untuk tugas ini, kita akan mengimpor beberapa pustaka:

- **matplotlib**. Ini adalah [alat pembuatan grafik](https://matplotlib.org/) yang berguna dan akan kita gunakan untuk membuat grafik garis.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) adalah pustaka yang berguna untuk menangani data numerik di Python.
- **sklearn**. Ini adalah pustaka [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Impor beberapa pustaka untuk membantu mengerjakan tugas Anda.

1. Tambahkan impor dengan mengetik kode berikut:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Di atas, Anda mengimpor `matplotlib`, `numpy` dan Anda mengimpor `datasets`, `linear_model` dan `model_selection` dari `sklearn`. `model_selection` digunakan untuk membagi data menjadi set pelatihan dan pengujian.

### Himpunan data diabetes

Himpunan data bawaan [diabetes](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) berisi 442 sampel data terkait diabetes, dengan 10 variabel fitur, beberapa di antaranya meliputi:

- age: usia dalam tahun
- bmi: indeks massa tubuh
- bp: tekanan darah rata-rata
- s1 tc: Sel T (sejenis sel darah putih)

✅ Himpunan data ini mencakup konsep “jenis kelamin” sebagai variabel fitur yang penting bagi penelitian diabetes. Banyak himpunan data medis memuat jenis klasifikasi biner ini. Pikirkan bagaimana pengelompokan seperti ini dapat menyebabkan bagian tertentu dari populasi tidak mendapatkan pengobatan.

Sekarang, muat data X dan y.

> 🎓 Ingat, ini adalah pembelajaran terawasi, dan kita memerlukan target bernama 'y'.

Di sel kode baru, muat himpunan data diabetes dengan memanggil `load_diabetes()`. Masukan `return_X_y=True` menunjukkan bahwa `X` akan berupa matriks data, dan `y` akan menjadi target regresi.

1. Tambahkan beberapa perintah print untuk menampilkan bentuk matriks data dan elemen pertamanya:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Nilai yang Anda dapatkan sebagai respons adalah sebuah tuple. Yang Anda lakukan adalah menetapkan dua nilai pertama tuple tersebut ke `X` dan `y` secara berurutan. Pelajari lebih lanjut [tentang tuple](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Pikirkan hubungan antara data dan target regresi. Regresi linear memprediksi hubungan antara fitur X dan variabel target y. Dapatkah Anda menemukan [target](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) untuk himpunan data diabetes di dokumentasi? Berdasarkan target tersebut, apa yang ditunjukkan oleh himpunan data ini?

2. Selanjutnya, pilih sebagian dari himpunan data ini untuk dibuat grafiknya dengan memilih kolom ke-3. Anda dapat melakukannya dengan menggunakan operator `:` untuk memilih semua baris, lalu memilih kolom ke-3 menggunakan indeks (2). Anda juga dapat mengubah bentuk data menjadi larik 2D—seperti yang diperlukan untuk pembuatan grafik—dengan menggunakan `reshape(n_rows, n_columns)`. Jika salah satu parameter bernilai -1, dimensi terkait akan dihitung secara otomatis.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Anda dapat mencetak data kapan saja untuk memeriksa bentuknya.

3. Sekarang data siap dibuat grafiknya, Anda dapat melihat apakah mesin dapat membantu menentukan pemisahan yang logis di antara angka-angka dalam himpunan data ini. Untuk melakukannya, Anda perlu membagi data (X) dan target (y) menjadi set pengujian dan pelatihan. Scikit-learn menyediakan cara mudah untuk melakukannya; Anda dapat membagi data pengujian pada titik tertentu.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Sekarang Anda siap melatih model! Muat model regresi linear dan latih dengan set pelatihan X dan y menggunakan `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` adalah fungsi yang akan Anda temukan di banyak pustaka ML, seperti TensorFlow

5. Selanjutnya, buat prediksi menggunakan data pengujian dengan fungsi `predict()`. Fungsi ini akan digunakan untuk menggambar garis di antara kelompok data

    ```python
    y_pred = model.predict(X_test)
    ```

6. Sekarang saatnya menampilkan data dalam grafik. Matplotlib adalah alat yang sangat berguna untuk tugas ini. Buat diagram sebar dari semua data pengujian X dan y, lalu gunakan prediksi untuk menggambar garis di tempat yang paling sesuai, di antara kelompok data model.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![diagram sebar yang menampilkan titik-titik data terkait diabetes](../../../../translated_images/id/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Pikirkan apa yang sedang terjadi di sini. Sebuah garis lurus melewati banyak titik data kecil, tetapi apa tepatnya yang dilakukan garis itu? Dapatkah Anda melihat bagaimana garis ini dapat digunakan untuk memprediksi posisi titik data baru yang belum pernah terlihat, relatif terhadap sumbu y pada grafik? Coba jelaskan kegunaan praktis model ini.

Selamat, Anda telah membangun model regresi linear pertama, membuat prediksi dengannya, dan menampilkannya dalam grafik!

---
## 🚀Tantangan

Buat grafik variabel lain dari himpunan data ini. Petunjuk: ubah baris ini: `X = X[:,2]`. Berdasarkan target himpunan data ini, apa yang dapat Anda ketahui tentang perkembangan diabetes sebagai penyakit?
## [Kuis pascapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Tinjauan & Belajar Mandiri

Dalam tutorial ini, Anda menggunakan regresi linear sederhana, bukan regresi linear univariat atau multivariat. Bacalah sedikit tentang perbedaan metode-metode ini, atau tonton [video ini](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Baca lebih lanjut tentang konsep regresi dan pikirkan jenis pertanyaan apa yang dapat dijawab dengan teknik ini. Ikuti [tutorial](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) untuk memperdalam pemahaman Anda.

## Tugas

[Dataset yang berbeda](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->