# Pengklasifikasi masakan 1

Dalam pelajaran ini, Anda akan menggunakan dataset yang disimpan dari pelajaran sebelumnya, berisi data bersih dan tidak seimbang tentang berbagai masakan.

Anda akan menggunakan dataset ini dengan berbagai pengklasifikasi untuk _memprediksi masakan nasional berdasarkan sekumpulan bahan_. Sambil melakukannya, Anda akan mempelajari lebih lanjut beberapa cara algoritma dapat dimanfaatkan untuk tugas klasifikasi.

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Persiapan

Dengan asumsi Anda telah menyelesaikan [Pelajaran 1](../1-Introduction/README.md), pastikan ada file _yang telah dibersihkan_cuisines.csv_ di direktori utama `/data` untuk keempat pelajaran ini.

## Latihan - memprediksi masakan nasional

1. Bekerja di folder _notebook.ipynb_ pelajaran ini, impor file tersebut bersama pustaka Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Datanya terlihat seperti ini:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Sekarang, impor beberapa pustaka lainnya:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Bagi koordinat X dan y menjadi dua dataframe untuk pelatihan. `cuisine` dapat menjadi dataframe label:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Hasilnya akan terlihat seperti ini:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Hapus `Unnamed: 0` kolom dan `cuisine` kolom, lalu beri nama `drop()`. Simpan sisa data sebagai fitur yang dapat dilatih:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Fitur Anda terlihat seperti ini:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Sekarang Anda siap melatih model!

## Memilih pengklasifikasi

Setelah data Anda bersih dan siap untuk pelatihan, Anda harus memutuskan algoritma yang akan digunakan. 

Scikit-learn mengelompokkan klasifikasi dalam Pembelajaran Terawasi, dan dalam kategori tersebut Anda akan menemukan banyak cara untuk melakukan klasifikasi. [Keragamannya](https://scikit-learn.org/stable/supervised_learning.html) cukup membingungkan saat pertama kali dilihat. Metode berikut semuanya mencakup teknik klasifikasi:

- Model Linear
- Mesin Vektor Pendukung
- Penurunan Gradien Stokastik
- Tetangga Terdekat
- Proses Gaussian
- Pohon Keputusan
- Metode Ensemble (Pengklasifikasi voting)
- Algoritma multikelas dan multioutput (klasifikasi multikelas dan multilabel, klasifikasi multioutput multikelas)

> Anda juga dapat menggunakan [jaringan saraf untuk mengklasifikasikan data](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), tetapi hal itu di luar cakupan pelajaran ini.

### Pengklasifikasi mana yang sebaiknya dipilih?

Jadi, pengklasifikasi mana yang sebaiknya dipilih? Sering kali, mencoba beberapa pilihan dan mencari hasil yang baik merupakan cara untuk mengujinya. Scikit-learn menyediakan [perbandingan berdampingan](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) pada dataset yang dibuat, dengan membandingkan KNeighbors, SVC dalam dua cara, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB, dan QuadraticDiscrinationAnalysis, serta menampilkan hasilnya secara visual: 

![perbandingan pengklasifikasi](../../../../translated_images/id/comparison.edfab56193a85e7f.webp)
> Plot yang dihasilkan dalam dokumentasi Scikit-learn

> AutoML mengatasi masalah ini dengan mudah, dengan menjalankan perbandingan tersebut di cloud sehingga Anda dapat memilih algoritma terbaik untuk data Anda. Cobalah [di sini](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Pendekatan yang lebih baik

Namun, cara yang lebih baik daripada menebak-nebak adalah mengikuti panduan pada lembar contekan ML yang dapat diunduh ini [Lembar Contekan ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Di sini, kita mengetahui bahwa untuk masalah multikelas, ada beberapa pilihan:

![lembar contekan untuk masalah multikelas](../../../../translated_images/id/cheatsheet.07a475ea444d2223.webp)
> Bagian dari Lembar Contekan Algoritma Microsoft yang merinci pilihan klasifikasi multikelas

✅ Unduh lembar contekan ini, cetak, lalu tempelkan di dinding!

### Penalaran

Mari kita lihat apakah kita dapat menentukan pendekatan yang tepat berdasarkan batasan yang ada:

- **Jaringan saraf terlalu berat**. Dengan dataset kita yang bersih tetapi minim, serta fakta bahwa pelatihan dijalankan secara lokal melalui notebook, jaringan saraf terlalu berat untuk tugas ini.
- **Pengklasifikasi dua kelas memerlukan strategi multikelas**. Kita dapat menggunakan one-vs-rest untuk melatih pengklasifikasi biner bagi setiap masakan dibandingkan dengan semua masakan lainnya.
- **Pohon keputusan atau regresi logistik dapat digunakan**. Pohon keputusan mungkin dapat digunakan, begitu pula regresi logistik untuk data multikelas. 
- **Pohon Keputusan Boosting Multikelas menyelesaikan masalah yang berbeda**. Pohon keputusan boosted multikelas paling sesuai untuk tugas nonparametrik, misalnya tugas yang dirancang untuk membuat peringkat, sehingga tidak berguna bagi kita.

### Menggunakan Scikit-learn 

Kita akan menggunakan Scikit-learn untuk menganalisis data. Namun, ada banyak cara untuk menggunakan regresi logistik di Scikit-learn. Lihat [parameter yang dapat diteruskan](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Kita perlu memilih strategi multikelas dan `solver` saat meminta Scikit-learn menjalankan regresi logistik. Solver menentukan algoritma yang digunakan untuk menyesuaikan model. Parameter `multi_class` sudah usang di Scikit-learn 1.5 dan telah dihapus, jadi kita menggunakan `OneVsRestClassifier` untuk memilih strategi one-vs-rest secara eksplisit.

Menurut dokumentasi, dalam kasus multikelas, algoritma pelatihan:

- **Menggunakan skema one-vs-rest (OvR) jika** saat `LogisticRegression` dibungkus dengan [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Ini melatih satu pengklasifikasi biner untuk setiap kelas dan memungkinkan kita menggunakan `liblinear` solver, yang hanya mendukung klasifikasi biner.
- **Menggunakan fungsi loss cross-entropy multinomial** jika `LogisticRegression` digunakan langsung dengan solver yang mendukung klasifikasi multikelas, seperti `lbfgs`, `sag`, `saga`, atau `newton-cg`.

> 🎓 'Skema' di sini dapat berupa 'ovr' (one-vs-rest) atau 'multinomial'. Karena regresi logistik sebenarnya dirancang untuk mendukung klasifikasi biner, skema ini memungkinkannya menangani tugas klasifikasi multikelas dengan lebih baik. [sumber](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'Solver' didefinisikan sebagai "algoritma yang digunakan dalam masalah optimisasi". [sumber](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn menyediakan tabel ini untuk menjelaskan cara solver menangani berbagai tantangan yang ditimbulkan oleh beragam jenis struktur data:

![solver](../../../../translated_images/id/solvers.5fc648618529e627.webp)

## Latihan - membagi data

Kita dapat berfokus pada regresi logistik untuk uji coba pelatihan pertama, karena Anda baru saja mempelajarinya di pelajaran sebelumnya.
Bagi data Anda menjadi kelompok pelatihan dan pengujian dengan memanggil `train_test_split()`, sambil mempertahankan proporsi kelas menggunakan `stratify`. Lalu terapkan SMOTE hanya pada data pelatihan:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Jangan pernah melakukan pengambilan sampel ulang pada set pengujian: set tersebut seharusnya hanya berisi resep asli dengan distribusi kelas alaminya. Menerapkan SMOTE sebelum membagi data akan membocorkan informasi antara set pelatihan dan pengujian serta dapat meningkatkan skor evaluasi secara artifisial.

## Latihan - menerapkan regresi logistik

Karena Anda menggunakan kasus multikelas, Anda perlu memilih _skema_ yang akan digunakan dan _solver_ yang akan ditetapkan. Bungkus LogisticRegression dalam OneVsRestClassifier dan gunakan solver **liblinear** untuk melatihnya.

1. Buat regresi logistik one-vs-rest dengan solver yang ditetapkan ke `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Coba solver lain seperti `lbfgs`, yang sering kali ditetapkan sebagai nilai default

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Anda dapat melihat model ini beraksi dengan menguji satu baris data (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Hasilnya dicetak:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Coba nomor baris yang berbeda dan periksa hasilnya

1. Untuk menggali lebih dalam, Anda dapat memeriksa akurasi prediksi ini:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Hasilnya dicetak — tebakan terbaiknya adalah masakan Korea, dengan probabilitas yang tinggi:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Dapatkan detail lebih lanjut dengan mencetak laporan klasifikasi, seperti yang Anda lakukan dalam pelajaran regresi:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | presisi | recall | skor F1 | dukungan |
    | ------------ | --------- | ------ | -------- | ------- |
    | masakan Tionghoa      | 0.72      | 0.71   | 0.72     | 133     |
    | masakan India       | 0.92      | 0.95   | 0.94     | 179     |
    | masakan Jepang     | 0.62      | 0.68   | 0.65     | 96      |
    | masakan Korea       | 0.85      | 0.77   | 0.81     | 240     |
    | masakan Thailand         | 0.70      | 0.77   | 0.73     | 87      |
    | akurasi     |           |        | 0.79     | 735     |
    | rata-rata makro    | 0.76      | 0.78   | 0.77     | 735     |
    | rata-rata berbobot | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Tantangan

Dalam pelajaran ini, Anda menggunakan data yang telah dibersihkan untuk membangun model pembelajaran mesin yang dapat memprediksi masakan suatu negara berdasarkan sekumpulan bahan. Luangkan waktu untuk membaca berbagai opsi yang disediakan Scikit-learn untuk mengklasifikasikan data. Pelajari lebih dalam konsep 'solver' untuk memahami proses yang terjadi di balik layar.

## [Kuis pascapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Tinjauan & Belajar Mandiri

Pelajari lebih lanjut matematika di balik regresi logistik dalam [pelajaran ini](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Tugas 

[Pelajari solver](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->