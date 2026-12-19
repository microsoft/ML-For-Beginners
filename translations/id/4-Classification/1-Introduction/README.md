# Pengantar klasifikasi

Dalam empat pelajaran ini, Anda akan mempelajari fokus mendasar dalam pembelajaran mesin klasik, yaitu _klasifikasi_. Kita akan membahas penggunaan berbagai algoritma klasifikasi dengan kumpulan data tentang aneka hidangan Asia dan India yang lezat. Semoga Anda lapar!

![sejumput saja!](../../../../translated_images/id/pinch.1b035ec9ba7e0d40.webp)

> Rayakan aneka hidangan Asia dalam pelajaran ini! Gambar oleh [Jen Looper](https://twitter.com/jenlooper)

Klasifikasi adalah salah satu bentuk [pembelajaran terawasi](https://wikipedia.org/wiki/Supervised_learning) yang memiliki banyak kesamaan dengan teknik regresi. Jika pembelajaran mesin bertujuan memprediksi nilai atau nama suatu hal menggunakan kumpulan data, klasifikasi umumnya terbagi menjadi dua kelompok: _klasifikasi biner_ dan _klasifikasi multikelas_.

[![Pengantar klasifikasi](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Klik gambar di atas untuk menonton video: John Guttag dari MIT memperkenalkan klasifikasi

Ingat:

- **Regresi linear** membantu Anda memprediksi hubungan antarvariabel dan memperkirakan secara akurat posisi titik data baru terhadap garis tersebut. Jadi, misalnya, Anda dapat memprediksi _berapa harga labu pada bulan September dibandingkan dengan Desember_, .
- **Regresi logistik** membantu Anda menemukan “kategori biner”: pada titik harga ini, _apakah labu ini berwarna oranye atau bukan_?

Klasifikasi menggunakan berbagai algoritma untuk menentukan label atau kelas lain bagi suatu titik data. Mari gunakan data hidangan ini untuk melihat apakah kita dapat menentukan asal hidangan berdasarkan sekumpulan bahan.

## [Kuis prapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Pelajaran ini tersedia dalam R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Pengantar

Klasifikasi adalah salah satu aktivitas mendasar bagi peneliti pembelajaran mesin dan ilmuwan data. Mulai dari klasifikasi nilai biner yang sederhana (“apakah email ini spam atau bukan?”)hingga klasifikasi dan segmentasi gambar yang rumit menggunakan visi komputer, kemampuan mengelompokkan data ke dalam kelas dan mengajukan pertanyaan tentangnya selalu berguna.

Secara lebih ilmiah, metode klasifikasi Anda membuat model prediktif yang memungkinkan Anda memetakan hubungan antara variabel masukan dan variabel keluaran.

![klasifikasi biner vs. multikelas](../../../../translated_images/id/binary-multiclass.b56d0c86c81105a6.webp)

> Masalah biner vs. multikelas yang ditangani oleh algoritma klasifikasi. Infografik oleh [Jen Looper](https://twitter.com/jenlooper)

Sebelum mulai membersihkan, memvisualisasikan, dan menyiapkan data untuk tugas pembelajaran mesin, mari pelajari beberapa cara pembelajaran mesin dapat dimanfaatkan untuk mengklasifikasikan data.

Berasal dari [statistik](https://wikipedia.org/wiki/Statistical_classification), klasifikasi dengan pembelajaran mesin klasik menggunakan fitur, seperti `smoker`, `weight`, dan `age` untuk menentukan _kemungkinan terkena penyakit X_. Sebagai teknik pembelajaran terawasi yang mirip dengan latihan regresi yang Anda kerjakan sebelumnya, data Anda diberi label dan algoritma pembelajaran mesin menggunakan label tersebut untuk mengklasifikasikan dan memprediksi kelas (atau “fitur”) dalam suatu kumpulan data dan menetapkannya ke dalam kelompok atau hasil.

✅ Luangkan waktu sejenak untuk membayangkan kumpulan data tentang hidangan. Pertanyaan apa yang dapat dijawab oleh model multikelas? Bagaimana dengan model biner? Bagaimana jika Anda ingin mengetahui apakah suatu hidangan kemungkinan menggunakan kelabat? Bagaimana jika Anda ingin mengetahui apakah, dengan sekantong bahan makanan berisi bunga lawang, artichoke, kembang kol, dan lobak pedas, Anda dapat membuat hidangan khas India?

[![Keranjang misteri yang membingungkan](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Klik gambar di atas untuk menonton video. Gagasan utama acara “Chopped” adalah “keranjang misteri”, tempat para koki harus membuat hidangan dari bahan-bahan pilihan secara acak. Tentunya, model pembelajaran mesin akan sangat membantu!

## Halo, “pengklasifikasi”

Pertanyaan yang ingin kita ajukan tentang kumpulan data hidangan ini sebenarnya adalah pertanyaan **multikelas**, karena ada beberapa hidangan nasional yang bisa kita gunakan. Dengan sekumpulan bahan, kelas mana yang paling cocok untuk data tersebut?

Scikit-learn menawarkan beberapa algoritma berbeda untuk mengklasifikasikan data, bergantung pada jenis masalah yang ingin Anda selesaikan. Dalam dua pelajaran berikutnya, Anda akan mempelajari beberapa algoritma tersebut.

## Latihan - bersihkan dan seimbangkan data Anda

Tugas pertama sebelum memulai proyek ini adalah membersihkan data dan mempelajari cara **menyeimbangkan** data. Mulailah dengan berkas kosong _notebook.ipynb_ di direktori akar folder ini.

Hal pertama yang perlu dipasang adalah [imblearn](https://imbalanced-learn.org/stable/). Ini adalah paket Scikit-learn yang memungkinkan Anda menyeimbangkan data dengan lebih baik (Anda akan mempelajari tugas ini lebih lanjut sebentar lagi).

1. Untuk memasang `imblearn`, jalankan `pip install`, seperti berikut:

    ```python
    pip install imblearn
    ```

1. Impor paket yang diperlukan untuk mengimpor dan memvisualisasikan data, serta impor `SMOTE` dari `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Sekarang Anda siap membaca dan mengimpor data berikutnya.

1. Tugas berikutnya adalah mengimpor data:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Dengan menggunakan `read_csv()` Anda akan membaca isi berkas csv _cusines.csv_ dan menyimpannya dalam variabel `df`.

1. Periksa bentuk data:

    ```python
    df.head()
    ```

   Berikut tampilan lima baris pertama:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Dapatkan info tentang data ini dengan memanggil `info()`:

    ```python
    df.info()
    ```

    Hasil keluarannya mirip seperti ini:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Latihan - mempelajari hidangan

Sekarang pekerjaan mulai semakin menarik. Mari lihat sebaran data untuk setiap jenis hidangan 

1. Plot data sebagai batang dengan memanggil `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![sebaran data hidangan](../../../../translated_images/id/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Cari tahu jumlah data yang tersedia untuk setiap jenis hidangan dan cetak hasilnya:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    keluarannya akan terlihat seperti ini:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Menemukan bahan

Sekarang Anda dapat menyelami data lebih dalam dan mempelajari bahan-bahan yang umum digunakan untuk setiap jenis hidangan. Anda perlu menghapus data berulang yang membingungkan perbedaan antarjenis hidangan, jadi mari pelajari masalah ini.

1. Buat sebuah fungsi `create_ingredient()` dalam Python untuk membuat dataframe bahan. Fungsi ini akan dimulai dengan menghapus kolom yang tidak berguna dan mengurutkan bahan berdasarkan jumlahnya:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Sekarang Anda dapat menggunakan fungsi itu untuk mengetahui sepuluh bahan terpopuler untuk setiap jenis hidangan.

1. Panggil `create_ingredient()` dan buat plot dengan memanggil `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![hidangan Thailand](../../../../translated_images/id/thai.0269dbab2e78bd38.webp)

1. Lakukan hal yang sama untuk data hidangan Jepang:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![hidangan Jepang](../../../../translated_images/id/japanese.30260486f2a05c46.webp)

1. Selanjutnya, lihat bahan-bahan hidangan Tiongkok:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![hidangan Tiongkok](../../../../translated_images/id/chinese.e62cafa5309f111a.webp)

1. Buat plot bahan-bahan hidangan India:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![hidangan India](../../../../translated_images/id/indian.2c4292002af1a1f9.webp)

1. Terakhir, buat plot bahan-bahan hidangan Korea:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![hidangan Korea](../../../../translated_images/id/korean.4a4f0274f3d9805a.webp)

1. Sekarang, hapus bahan-bahan yang paling umum dan menimbulkan kebingungan di antara jenis hidangan yang berbeda dengan memanggil `drop()`: 

   Semua orang suka nasi, bawang putih, dan jahe!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Seimbangkan kumpulan data

Setelah membersihkan data, gunakan [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) - “Teknik Peningkatan Sampel Minoritas Sintetis” - untuk menyeimbangkannya.

Ini hanya demonstrasi: kita akan menyimpan data asli yang sudah dibersihkan, bukan sampel sintetis ini. Dalam pelajaran berikutnya, bagi data terlebih dahulu, lalu terapkan SMOTE hanya pada set pelatihan. Melakukan pengambilan sampel ulang sebelum membagi data menyebabkan kebocoran informasi antara sampel pelatihan dan pengujian serta dapat meningkatkan skor evaluasi secara semu. Set pengujian hanya boleh berisi sampel asli dengan sebaran kelas alaminya. Untuk validasi silang, gunakan `imblearn` pipeline agar SMOTE hanya berjalan di dalam setiap lipatan pelatihan.

1. Panggil `fit_resample()`, strategi ini menghasilkan sampel baru melalui interpolasi.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Dengan menyeimbangkan data, hasil klasifikasinya akan lebih baik. Pikirkan tentang klasifikasi biner. Jika sebagian besar data Anda termasuk dalam satu kelas, model pembelajaran mesin akan lebih sering memprediksi kelas tersebut hanya karena jumlah datanya lebih banyak. Penyeimbangan data membantu mengatasi data yang timpang dan mengurangi ketidakseimbangan ini. 

1. Sekarang Anda dapat memeriksa jumlah label untuk setiap bahan:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Hasil keluaran Anda akan terlihat seperti ini:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    Datanya kini bersih dan seimbang, serta sangat lezat! 

1. Langkah terakhir adalah menggabungkan label asli dan fitur yang sudah dibersihkan, dengan tetap mempertahankan data yang tidak seimbang untuk pelajaran mendatang:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Anda dapat melihat data sekali lagi menggunakan `cleaned_df.head()` dan `cleaned_df.info()`. Simpan salinan data ini untuk digunakan dalam pelajaran mendatang:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Berkas CSV yang baru ini kini dapat ditemukan di direktori akar folder data.

---

## 🚀Tantangan

Kurikulum ini berisi beberapa kumpulan data yang menarik. Telusuri folder `data` dan cari apakah ada yang berisi kumpulan data yang cocok untuk klasifikasi biner atau multikelas. Pertanyaan apa yang akan Anda ajukan tentang kumpulan data ini?

## [Kuis pascapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Tinjauan & Belajar Mandiri

Jelajahi API SMOTE. Untuk kasus penggunaan apa metode ini paling cocok? Masalah apa yang diselesaikannya?

## Tugas 

[Jelajahi metode klasifikasi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->