# Pengenalan kepada pengelasan

Dalam empat pelajaran ini, anda akan meneroka fokus asas pembelajaran mesin klasik - _pengelasan_. Kita akan membincangkan penggunaan pelbagai algoritma pengelasan dengan set data tentang pelbagai masakan hebat dari Asia dan India. Semoga anda berselera!

![secubit sahaja!](../../../../translated_images/ms/pinch.1b035ec9ba7e0d40.webp)

> Raikan masakan pan-Asia dalam pelajaran ini! Imej oleh [Jen Looper](https://twitter.com/jenlooper)

Pengelasan ialah satu bentuk [pembelajaran terselia](https://wikipedia.org/wiki/Supervised_learning) yang mempunyai banyak persamaan dengan teknik regresi. Jika pembelajaran mesin berkaitan dengan ramalan nilai atau nama bagi sesuatu menggunakan set data, pengelasan biasanya terbahagi kepada dua kumpulan: _pengelasan binari_ dan _pengelasan berbilang kelas_.

[![Pengenalan kepada pengelasan](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Klik imej di atas untuk menonton video: John Guttag dari MIT memperkenalkan pengelasan

Ingat:

- **Regresi linear** membantu anda meramalkan hubungan antara pemboleh ubah dan membuat ramalan tepat tentang kedudukan titik data baharu berbanding garis tersebut. Jadi, anda boleh meramalkan _berapa harga labu pada bulan September berbanding bulan Disember_, sebagai contoh.
- **Regresi logistik** membantu anda mengenal pasti “kategori binari”: pada titik harga ini, _adakah labu ini berwarna jingga atau bukan jingga_?

Pengelasan menggunakan pelbagai algoritma untuk menentukan cara lain bagi mengenal pasti label atau kelas sesuatu titik data. Mari kita gunakan data masakan ini untuk melihat sama ada kita boleh menentukan asal masakannya dengan memerhatikan sekumpulan bahan.

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Pelajaran ini tersedia dalam R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Pengenalan

Pengelasan ialah salah satu aktiviti asas penyelidik pembelajaran mesin dan saintis data. Daripada pengelasan nilai binari yang ringkas (“adakah e-mel ini spam atau bukan?”), hingga pengelasan dan pembahagian imej yang kompleks menggunakan penglihatan komputer, keupayaan mengisih data ke dalam kelas dan mengajukan soalan mengenainya sentiasa berguna.

Secara lebih saintifik, kaedah pengelasan anda mencipta model ramalan yang membolehkan anda memetakan hubungan antara pemboleh ubah input dengan pemboleh ubah output.

![pengelasan binari berbanding berbilang kelas](../../../../translated_images/ms/binary-multiclass.b56d0c86c81105a6.webp)

> Masalah binari berbanding berbilang kelas yang perlu ditangani oleh algoritma pengelasan. Infografik oleh [Jen Looper](https://twitter.com/jenlooper)

Sebelum memulakan proses membersihkan, menggambarkan dan menyediakan data kita untuk tugasan pembelajaran mesin, mari kita pelajari sedikit tentang pelbagai cara pembelajaran mesin boleh digunakan untuk mengelaskan data.

Berasaskan [statistik](https://wikipedia.org/wiki/Statistical_classification), pengelasan menggunakan pembelajaran mesin klasik menggunakan ciri-ciri seperti `smoker`, `weight`, dan `age` untuk menentukan _kemungkinan menghidap penyakit X_. Sebagai teknik pembelajaran terselia yang serupa dengan latihan regresi yang anda lakukan sebelum ini, data anda dilabelkan dan algoritma pembelajaran mesin menggunakan label tersebut untuk mengelaskan serta meramalkan kelas (atau 'ciri') dalam set data dan menetapkannya kepada kumpulan atau hasil.

✅ Luangkan masa untuk membayangkan set data tentang masakan. Apakah yang boleh dijawab oleh model berbilang kelas? Apakah yang boleh dijawab oleh model binari? Bagaimana pula jika anda ingin menentukan sama ada sesuatu masakan berkemungkinan menggunakan halba? Bagaimana jika anda ingin melihat sama ada anda boleh menyediakan hidangan tipikal India dengan sebungkus barangan runcit berisi bunga lawang, articok, kubis bunga dan lobak pedas?

[![Bakul misteri yang mengelirukan](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Klik imej di atas untuk menonton video. Keseluruhan konsep rancangan 'Chopped' ialah 'bakul misteri', yang mengharuskan cef menyediakan hidangan daripada pilihan bahan yang rawak. Tentu sekali model pembelajaran mesin dapat membantu!

## Helo, “pengelas”

Soalan yang ingin kita ajukan tentang set data masakan ini sebenarnya ialah soalan **berbilang kelas**, kerana kita mempunyai beberapa masakan kebangsaan yang berpotensi untuk digunakan. Dengan sekumpulan bahan, kelas manakah antara kelas yang ada ini sepadan dengan data tersebut?

Scikit-learn menawarkan beberapa algoritma berbeza untuk mengelaskan data, bergantung pada jenis masalah yang ingin anda selesaikan. Dalam dua pelajaran seterusnya, anda akan mempelajari beberapa algoritma ini.

## Latihan - bersihkan dan seimbangkan data anda

Tugas pertama sebelum memulakan projek ini ialah membersihkan data anda dan meneroka cara **mengimbangkannya** Mulakan dengan fail kosong _notebook.ipynb_ dalam folder akar ini.

Perkara pertama yang perlu dipasang ialah [imblearn](https://imbalanced-learn.org/stable/). Ini ialah pakej Scikit-learn yang membolehkan anda mengimbangkan data dengan lebih baik (anda akan mempelajari lebih lanjut tentang tugas ini sebentar lagi).

1. Untuk memasang `imblearn`, jalankan `pip install`, seperti berikut:

    ```python
    pip install imblearn
    ```

1. Import pakej yang diperlukan untuk mengimport dan menggambarkan data anda; import juga `SMOTE` daripada `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Kini anda sudah bersedia untuk membaca dan mengimport data seterusnya.

1. Tugas seterusnya ialah mengimport data:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Dengan menggunakan `read_csv()` anda akan membaca kandungan fail csv _cusines.csv_ dan meletakkannya dalam pemboleh ubah `df`.

1. Semak bentuk data:

    ```python
    df.head()
    ```

   Lima baris pertama kelihatan seperti ini:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Dapatkan maklumat tentang data ini dengan memanggil `info()`:

    ```python
    df.info()
    ```

    Output anda kelihatan seperti ini:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Latihan - pelajari tentang masakan

Sekarang kerja ini mula menjadi lebih menarik. Mari kita ketahui taburan data bagi setiap masakan 

1. Plotkan data sebagai bar dengan memanggil `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![taburan data masakan](../../../../translated_images/ms/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Ketahui jumlah data yang tersedia bagi setiap masakan dan cetakkannya:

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

    output kelihatan seperti berikut:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Meneliti bahan-bahan

Kini anda boleh menyelami data dengan lebih mendalam dan mengetahui bahan-bahan lazim bagi setiap masakan. Anda patut membuang data berulang yang mengelirukan antara masakan, jadi mari kita pelajari masalah ini.

1. Cipta fungsi `create_ingredient()` dalam Python untuk mencipta rangka data bahan. Fungsi ini akan bermula dengan menggugurkan lajur yang tidak membantu dan mengisih bahan mengikut bilangannya:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Kini anda boleh menggunakan fungsi itu untuk mengetahui sepuluh bahan paling popular bagi setiap masakan.

1. Panggil `create_ingredient()` dan plotkannya dengan memanggil `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![Thai](../../../../translated_images/ms/thai.0269dbab2e78bd38.webp)

1. Lakukan perkara yang sama untuk data Jepun:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![Jepun](../../../../translated_images/ms/japanese.30260486f2a05c46.webp)

1. Seterusnya, bahan-bahan Cina:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![Cina](../../../../translated_images/ms/chinese.e62cafa5309f111a.webp)

1. Plotkan bahan-bahan India:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![India](../../../../translated_images/ms/indian.2c4292002af1a1f9.webp)

1. Akhir sekali, plotkan bahan-bahan Korea:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![Korea](../../../../translated_images/ms/korean.4a4f0274f3d9805a.webp)

1. Sekarang, gugurkan bahan yang paling lazim dan menyebabkan kekeliruan antara masakan yang berbeza dengan memanggil `drop()`: 

   Semua orang suka nasi, bawang putih dan halia!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Seimbangkan set data

Sekarang setelah anda membersihkan data, gunakan [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) - “Teknik Pensampelan Lebih bagi Kelas Minoriti Sintetik” - untuk mengimbangkannya.

Ini hanyalah demonstrasi: kita akan menyimpan data asal yang telah dibersihkan, bukannya sampel sintetik ini. Dalam pelajaran seterusnya, bahagikan data terlebih dahulu dan gunakan SMOTE hanya pada set latihan. Pensampelan semula sebelum pembahagian menyebabkan maklumat daripada sampel latihan bocor ke sampel ujian dan boleh meningkatkan skor penilaian secara buatan. Set ujian sepatutnya mengandungi sampel asal sahaja dengan taburan kelas semula jadinya. Untuk pengesahan silang, gunakan `imblearn` saluran paip supaya SMOTE hanya dijalankan dalam setiap lipatan latihan.

1. Panggil `fit_resample()`, strategi ini menjana sampel baharu melalui interpolasi.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Dengan mengimbangkan data, anda akan mendapat hasil yang lebih baik semasa mengelaskannya. Fikirkan tentang pengelasan binari. Jika kebanyakan data anda tergolong dalam satu kelas, model pembelajaran mesin akan meramalkan kelas itu dengan lebih kerap, semata-mata kerana terdapat lebih banyak data untuknya. Pengimbangan data membantu mengurangkan kecondongan dan ketidakseimbangan data. 

1. Kini anda boleh menyemak bilangan label bagi setiap bahan:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Output anda kelihatan seperti berikut:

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

    Data ini sudah bersih, seimbang dan sangat menyelerakan! 

1. Langkah terakhir ialah menggabungkan label asal dengan ciri yang telah dibersihkan, sambil mengekalkan data tidak seimbang untuk pelajaran akan datang:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Anda boleh melihat data sekali lagi menggunakan `cleaned_df.head()` dan `cleaned_df.info()`. Simpan salinan data ini untuk digunakan dalam pelajaran akan datang:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Fail CSV baharu ini kini boleh ditemukan dalam folder data akar.

---

## 🚀Cabaran

Kurikulum ini mengandungi beberapa set data yang menarik. Teliti `data` folder dan lihat sama ada terdapat set data yang sesuai untuk pengelasan binari atau berbilang kelas. Apakah soalan yang akan anda ajukan tentang set data ini?

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Ulang Kaji & Pembelajaran Kendiri

Terokai API SMOTE. Untuk kes penggunaan apakah API ini paling sesuai? Apakah masalah yang diselesaikannya?

## Tugasan 

[Terokai kaedah pengelasan](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->