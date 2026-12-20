# Mulakan dengan Python dan Scikit-learn untuk model regresi

![Ringkasan regresi dalam bentuk nota lakaran](../../../../translated_images/ms/ml-regression.4e4f70e3b3ed446e.webp)

> Nota lakaran oleh [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kuiz prasyarahan](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Pelajaran ini tersedia dalam R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Pengenalan

Dalam empat pelajaran ini, anda akan mempelajari cara membina model regresi. Kita akan membincangkan kegunaannya sebentar lagi. Namun, sebelum memulakan apa-apa, pastikan anda mempunyai alat yang sesuai untuk memulakan proses ini!

Dalam pelajaran ini, anda akan mempelajari cara untuk:

- Konfigurasikan komputer anda untuk tugasan pembelajaran mesin setempat.
- Bekerja dengan Jupyter Notebooks.
- Gunakan Scikit-learn, termasuk memasangnya.
- Terokai regresi linear melalui latihan amali.

## Pemasangan dan konfigurasi

[![ML untuk pemula - Sediakan alat anda untuk membina model Pembelajaran Mesin](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Klik imej di atas untuk menonton video ringkas yang menunjukkan cara mengkonfigurasikan komputer anda untuk ML.

1. **Pasang Python**. Pastikan [Python](https://www.python.org/downloads/) telah dipasang pada komputer anda. Anda akan menggunakan Python untuk pelbagai tugasan sains data dan pembelajaran mesin. Kebanyakan sistem komputer sudah disertakan dengan pemasangan Python. Untuk panduan persediaan, ikuti [tutorial Python untuk Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Walau bagaimanapun, sesetengah penggunaan Python memerlukan satu versi perisian, manakala yang lain memerlukan versi yang berbeza. Oleh itu, anda disarankan untuk bekerja dalam [persekitaran maya](https://docs.python.org/3/library/venv.html).

2. **Pasang Visual Studio Code**. Pastikan Visual Studio Code telah dipasang pada komputer anda. Ikuti arahan ini untuk [memasang Visual Studio Code](https://code.visualstudio.com/) bagi pemasangan asas. Anda akan menggunakan Python dalam Visual Studio Code untuk kursus ini, jadi anda mungkin mahu mempelajari cara [menggunakan Python dalam Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Biasakan diri dengan Python melalui koleksi [modul pembelajaran](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Sediakan Python dengan Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Klik imej di atas untuk menonton video tentang penggunaan Python dalam VS Code.

3. **Pasang Scikit-learn**, dengan mengikuti [arahan ini](https://scikit-learn.org/stable/install.html). Oleh sebab anda perlu memastikan bahawa anda menggunakan Python 3, anda disarankan menggunakan persekitaran maya. Harap maklum, jika anda memasang pustaka ini pada Mac M1, terdapat arahan khas pada halaman yang dipautkan di atas.

1. **Pasang Jupyter Notebook**. Anda perlu [memasang pakej Jupyter](https://pypi.org/project/jupyter/).

## Persekitaran penghasilan ML anda

Anda akan menggunakan **buku nota** untuk membangunkan kod Python dan mencipta model pembelajaran mesin. Jenis fail ini ialah alat yang lazim digunakan oleh saintis data, dan fail ini boleh dikenal pasti melalui akhiran atau sambungannya `.ipynb`.

Buku nota ialah persekitaran interaktif yang membolehkan pembangun menulis kod, menambah nota dan mendokumentasikan kod tersebut. Ini amat berguna untuk projek yang bersifat eksperimen atau penyelidikan.

[![ML untuk pemula - Sediakan Jupyter Notebooks untuk mula membina model regresi](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Klik imej di atas untuk menonton video ringkas yang menerangkan latihan ini.

### Latihan - bekerja dengan buku nota

Dalam folder ini, anda akan menemui fail _notebook.ipynb_.

1. Buka _notebook.ipynb_ dalam Visual Studio Code.

   Pelayan Jupyter akan dimulakan bersama Python 3+. Anda akan menemui bahagian dalam buku nota yang boleh `run`, iaitu cebisan kod. Anda boleh menjalankan blok kod dengan memilih ikon yang kelihatan seperti butang main.

1. Pilih `md` ikon dan tambah sedikit Markdown, kemudian teks berikut **# Selamat datang ke buku nota anda**.

   Seterusnya, tambah sedikit kod Python.

1. Taip **print('hello notebook')** dalam blok kod.
1. Pilih anak panah untuk menjalankan kod.

   Anda sepatutnya melihat pernyataan yang dicetak:

    ```output
    hello notebook
    ```

![VS Code dengan buku nota terbuka](../../../../translated_images/ms/notebook.4a3ee31f396b8832.webp)

Anda boleh menyelang-selikan kod dengan ulasan untuk mendokumenkan buku nota itu sendiri.

✅ Fikirkan sejenak tentang perbezaan antara persekitaran kerja pembangun web dengan persekitaran kerja saintis data.

## Bermula dengan Scikit-learn

Memandangkan Python telah disediakan dalam persekitaran setempat anda dan anda sudah selesa menggunakan Jupyter Notebooks, mari kita biasakan diri dengan Scikit-learn juga (sebut `sci` seperti `science`). Scikit-learn menyediakan [API yang menyeluruh](https://scikit-learn.org/stable/modules/classes.html#api-ref) untuk membantu anda melaksanakan tugasan ML.

Menurut [laman web mereka](https://scikit-learn.org/stable/getting_started.html), “Scikit-learn ialah pustaka pembelajaran mesin sumber terbuka yang menyokong pembelajaran terselia dan tidak terselia. Pustaka ini turut menyediakan pelbagai alat untuk pemadanan model, prapemprosesan data, pemilihan dan penilaian model serta banyak utiliti lain.”

Dalam kursus ini, anda akan menggunakan Scikit-learn dan alat lain untuk membina model pembelajaran mesin bagi melaksanakan tugasan yang kami panggil 'pembelajaran mesin tradisional'. Kami sengaja tidak membincangkan rangkaian neural dan pembelajaran mendalam kerana kedua-duanya lebih sesuai dibincangkan dalam kurikulum 'AI untuk Pemula' kami yang akan datang.

Scikit-learn memudahkan proses membina model dan menilai kesesuaiannya. Pustaka ini terutamanya berfokus pada penggunaan data berangka dan mengandungi beberapa set data sedia guna untuk dijadikan bahan pembelajaran. Pustaka ini turut merangkumi model prabina untuk dicuba oleh pelajar. Mari kita terokai proses memuatkan data yang telah dipakejkan dan menggunakan penganggar terbina dalam untuk mencipta model ML pertama anda dengan Scikit-learn menggunakan data asas.

## Latihan - buku nota Scikit-learn pertama anda

> Tutorial ini diinspirasikan oleh [contoh regresi linear](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) di laman web Scikit-learn.


[![ML untuk pemula - Projek Regresi Linear Pertama Anda dalam Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Klik imej di atas untuk menonton video ringkas yang menerangkan latihan ini.

Dalam fail _notebook.ipynb_ yang dikaitkan dengan pelajaran ini, kosongkan semua sel dengan menekan ikon 'tong sampah'.

Dalam bahagian ini, anda akan menggunakan set data kecil tentang diabetes yang terbina dalam Scikit-learn untuk tujuan pembelajaran. Bayangkan anda ingin menguji rawatan untuk pesakit diabetes. Model Pembelajaran Mesin mungkin dapat membantu anda menentukan pesakit yang lebih berkemungkinan memberikan tindak balas yang baik terhadap rawatan tersebut, berdasarkan gabungan pemboleh ubah. Model regresi yang sangat asas pun, apabila divisualisasikan, mungkin dapat menunjukkan maklumat tentang pemboleh ubah yang boleh membantu anda menyusun percubaan klinikal secara teori.

✅ Terdapat pelbagai jenis kaedah regresi, dan kaedah yang anda pilih bergantung pada jawapan yang dicari. Jika anda ingin meramalkan ketinggian yang mungkin bagi seseorang pada umur tertentu, anda akan menggunakan regresi linear kerana anda mencari **nilai berangka**. Jika anda ingin mengetahui sama ada sesuatu jenis masakan patut dianggap vegan atau tidak, anda sedang mencari **penetapan kategori** jadi anda akan menggunakan regresi logistik. Anda akan mempelajari lebih lanjut tentang regresi logistik kemudian. Fikirkan beberapa soalan yang boleh anda kemukakan tentang data dan kaedah yang lebih sesuai digunakan.

Mari kita mulakan tugasan ini.

### Import pustaka

Untuk tugasan ini, kita akan mengimport beberapa pustaka:

- **matplotlib**. Ia merupakan [alat graf](https://matplotlib.org/) yang berguna dan akan kita gunakan untuk mencipta plot garis.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) ialah pustaka yang berguna untuk mengendalikan data berangka dalam Python.
- **sklearn**. Ini ialah pustaka [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Import beberapa pustaka untuk membantu anda melaksanakan tugasan.

1. Tambah arahan import dengan menaip kod berikut:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Di atas, anda sedang mengimport `matplotlib`, `numpy` dan anda sedang mengimport `datasets`, `linear_model` dan `model_selection` daripada `sklearn`. `model_selection` digunakan untuk membahagikan data kepada set latihan dan ujian.

### Set data diabetes

Set data terbina dalam [set data diabetes](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) mengandungi 442 sampel data tentang diabetes, dengan 10 pemboleh ubah ciri, antaranya:

- age: umur dalam tahun
- bmi: indeks jisim badan
- bp: tekanan darah purata
- s1 tc: Sel T (sejenis sel darah putih)

✅ Set data ini merangkumi konsep 'jantina' sebagai pemboleh ubah ciri yang penting dalam penyelidikan diabetes. Banyak set data perubatan merangkumi pengelasan binari seperti ini. Fikirkan bagaimana pengkategorian sebegini mungkin mengecualikan golongan tertentu daripada rawatan.

Sekarang, muatkan data X dan y.

> 🎓 Ingat, ini ialah pembelajaran terselia dan kita memerlukan sasaran bernama 'y'.

Dalam sel kod baharu, muatkan set data diabetes dengan memanggil `load_diabetes()`. Input `return_X_y=True` menandakan bahawa `X` akan menjadi matriks data, manakala `y` akan menjadi sasaran regresi.

1. Tambah beberapa arahan cetak untuk memaparkan bentuk matriks data dan unsur pertamanya:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Nilai yang anda terima sebagai respons ialah tupel. Anda memberikan dua nilai pertama tupel kepada `X` dan `y` masing-masing. Ketahui lebih lanjut [tentang tupel](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Fikirkan sejenak tentang hubungan antara data dengan sasaran regresi. Regresi linear meramalkan hubungan antara ciri X dengan pemboleh ubah sasaran y. Bolehkah anda mencari [sasaran](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) bagi set data diabetes dalam dokumentasi? Apakah yang ditunjukkan oleh set data ini berdasarkan sasaran tersebut?

2. Seterusnya, pilih sebahagian daripada set data ini untuk diplot dengan memilih lajur ketiga set data tersebut. Anda boleh melakukannya dengan menggunakan `:` operator untuk memilih semua baris, kemudian memilih lajur ketiga menggunakan indeks (2). Anda juga boleh membentuk semula data sebagai tatasusunan 2D — seperti yang diperlukan untuk pemplotan — dengan menggunakan `reshape(n_rows, n_columns)`. Jika salah satu parameter bernilai -1, dimensi yang berkenaan akan dikira secara automatik.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Pada bila-bila masa, paparkan data untuk menyemak bentuknya.

3. Setelah data sedia untuk diplot, anda boleh melihat sama ada mesin dapat membantu menentukan pemisahan yang munasabah antara nombor dalam set data ini. Untuk melakukannya, anda perlu membahagikan kedua-dua data (X) dan sasaran (y) kepada set ujian dan latihan. Scikit-learn menyediakan cara mudah untuk melakukannya; anda boleh membahagikan data ujian pada titik tertentu.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Sekarang anda sedia untuk melatih model anda! Muatkan model regresi linear dan latih model itu menggunakan set latihan X dan y anda dengan `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` ialah fungsi yang akan anda temui dalam banyak pustaka ML seperti TensorFlow

5. Kemudian, buat ramalan menggunakan data ujian dengan fungsi `predict()`. Ramalan ini akan digunakan untuk melukis garis antara kumpulan data

    ```python
    y_pred = model.predict(X_test)
    ```

6. Sekarang tiba masanya untuk memaparkan data dalam plot. Matplotlib ialah alat yang sangat berguna untuk tugasan ini. Cipta plot serakan bagi semua data ujian X dan y, kemudian gunakan ramalan untuk melukis garis di tempat yang paling sesuai, antara pengelompokan data model.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![plot serakan yang menunjukkan titik data tentang diabetes](../../../../translated_images/ms/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Fikirkan sejenak tentang perkara yang sedang berlaku di sini. Garis lurus merentasi banyak titik data kecil, tetapi apakah sebenarnya fungsinya? Dapatkah anda melihat cara menggunakan garis ini untuk meramalkan kedudukan titik data baharu yang belum dilihat berbanding paksi y plot? Cuba huraikan kegunaan praktikal model ini.

Tahniah, anda telah membina model regresi linear pertama anda, membuat ramalan dengannya dan memaparkannya dalam plot!

---
## 🚀Cabaran

Plotkan pemboleh ubah lain daripada set data ini. Petunjuk: edit baris ini: `X = X[:,2]`. Berdasarkan sasaran set data ini, apakah yang dapat anda temui tentang perkembangan diabetes sebagai penyakit?
## [Kuiz pascapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Ulasan & Pembelajaran Kendiri

Dalam tutorial ini, anda menggunakan regresi linear ringkas, bukannya regresi linear univariat atau berbilang. Baca sedikit tentang perbezaan antara kaedah ini, atau tonton [video ini](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Baca lebih lanjut tentang konsep regresi dan fikirkan jenis soalan yang boleh dijawab dengan teknik ini. Ikuti [tutorial](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) ini untuk memperdalam pemahaman anda.

## Tugasan

[Set data yang berbeza](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->