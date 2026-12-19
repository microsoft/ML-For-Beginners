# Regresi logistik untuk memprediksi kategori

![Infografik regresi logistik vs. regresi linear](../../../../translated_images/id/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Pelajaran ini tersedia dalam R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Pendahuluan

Dalam pelajaran terakhir tentang Regresi ini, kita akan membahas salah satu teknik ML _klasik_ lainnya, yaitu Regresi Logistik. Teknik ini digunakan untuk menemukan pola guna memprediksi kategori biner. Apakah permen ini cokelat atau bukan? Apakah penyakit ini menular atau tidak? Apakah pelanggan ini akan memilih produk ini atau tidak? 

Dalam pelajaran ini, Anda akan mempelajari:

- Pustaka baru untuk visualisasi data
- Teknik untuk regresi logistik

✅ Perdalam pemahaman Anda tentang cara bekerja dengan jenis regresi ini dalam [Modul pembelajaran](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Prasyarat

Setelah bekerja dengan data labu, kini kita cukup mengenalnya hingga menyadari bahwa ada satu kategori biner yang dapat kita gunakan: `Color`.

Mari kita buat model regresi logistik untuk memprediksi, berdasarkan beberapa variabel, _warna yang kemungkinan dimiliki labu tertentu_ (oranye 🎃 atau putih 👻).

> Mengapa kita membahas klasifikasi biner dalam kelompok pelajaran tentang regresi? Hanya demi kemudahan istilah, karena regresi logistik [sebenarnya adalah metode klasifikasi](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), meskipun berbasis linear. Pelajari cara lain untuk mengklasifikasikan data dalam kelompok pelajaran berikutnya.

## Tentukan pertanyaannya

Untuk keperluan kita, kita akan menyatakannya sebagai biner: 'Putih' atau 'Bukan Putih'. Dalam dataset kita juga terdapat kategori 'bergaris', tetapi jumlahnya hanya sedikit, jadi kita tidak akan menggunakannya. Kategori ini juga menghilang setelah kita menghapus nilai null dari dataset.

> 🎃 Fakta menarik, labu putih terkadang kita sebut labu 'hantu'. Labu ini tidak mudah diukir, jadi tidak sepopuler labu oranye, tetapi tampilannya keren! Jadi, kita juga bisa merumuskan ulang pertanyaan kita sebagai: 'Hantu' atau 'Bukan Hantu'. 👻

## Tentang regresi logistik

Regresi logistik berbeda dari regresi linear yang telah Anda pelajari sebelumnya dalam beberapa hal penting.

[![ML untuk pemula - Memahami Regresi Logistik untuk Klasifikasi Pembelajaran Mesin](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Klik gambar di atas untuk melihat ikhtisar singkat video tentang regresi logistik.

### Klasifikasi biner

Regresi logistik tidak menawarkan fitur yang sama dengan regresi linear. Metode pertama menghasilkan prediksi tentang kategori biner ("putih atau bukan putih") sedangkan metode kedua mampu memprediksi nilai kontinu, misalnya berdasarkan asal labu dan waktu panen, _seberapa besar harganya akan naik_.

![Model klasifikasi labu](../../../../translated_images/id/pumpkin-classifier.562771f104ad5436.webp)
> Infografik oleh [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Klasifikasi lainnya

Ada jenis regresi logistik lainnya, termasuk multinomial dan ordinal:

- **Multinomial**, yang melibatkan lebih dari satu kategori - "Oranye, Putih, dan Bergaris".
- **Ordinal**, yang melibatkan kategori berurutan, berguna jika kita ingin mengurutkan hasil secara logis, seperti labu kita yang diurutkan berdasarkan sejumlah ukuran yang terbatas (mini,sm,med,lg,xl,xxl).

![Regresi multinomial vs. ordinal](../../../../translated_images/id/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Variabel TIDAK HARUS berkorelasi

Ingat bagaimana regresi linear bekerja lebih baik dengan variabel yang lebih berkorelasi? Regresi logistik justru sebaliknya - variabelnya tidak harus selaras. Ini cocok untuk data ini, yang korelasinya agak lemah.

### Anda membutuhkan banyak data yang bersih

Regresi logistik akan memberikan hasil yang lebih akurat jika menggunakan lebih banyak data; dataset kecil kita tidak optimal untuk tugas ini, jadi ingatlah hal tersebut.

[![ML untuk pemula - Analisis dan Persiapan Data untuk Regresi Logistik](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Klik gambar di atas untuk melihat ikhtisar singkat video tentang menyiapkan data untuk regresi linear

✅ Pikirkan jenis data yang cocok untuk regresi logistik

## Latihan - rapikan data

Pertama, bersihkan sedikit datanya dengan menghapus nilai null dan memilih hanya beberapa kolom:

1. Tambahkan kode berikut:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Anda selalu dapat melihat sekilas dataframe baru Anda:

    ```python
    pumpkins.info
    ```

### Visualisasi - plot kategoris

Sekarang Anda telah memuat [notebook awal](./notebook.ipynb) dengan data labu sekali lagi dan membersihkannya agar tetap berisi dataset dengan beberapa variabel, termasuk `Color`. Mari visualisasikan dataframe di notebook menggunakan pustaka lain: [Seaborn](https://seaborn.pydata.org/index.html), yang dibangun di atas Matplotlib yang kita gunakan sebelumnya. 

Seaborn menawarkan beberapa cara praktis untuk memvisualisasikan data Anda. Misalnya, Anda dapat membandingkan distribusi data untuk setiap `Variety` dan `Color` dalam plot kategoris.

1. Buat plot semacam itu dengan menggunakan fungsi `catplot` , menggunakan data labu kita `pumpkins`, dan menetapkan pemetaan warna untuk setiap kategori labu (oranye atau putih):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![Kisi data yang divisualisasikan](../../../../translated_images/id/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Prapemrosesan data: pengodean fitur dan label
Dataset labu kita berisi nilai string di semua kolomnya. Bekerja dengan data kategoris terasa intuitif bagi manusia, tetapi tidak bagi mesin. Algoritme pembelajaran mesin bekerja dengan baik menggunakan angka. Karena itu, pengodean merupakan langkah yang sangat penting dalam tahap prapemrosesan data, karena memungkinkan kita mengubah data kategoris menjadi data numerik tanpa kehilangan informasi apa pun. Pengodean yang baik menghasilkan model yang baik.

Untuk pengodean fitur, ada dua jenis utama encoder:

1. Encoder ordinal: cocok untuk variabel ordinal, yaitu variabel kategoris yang datanya mengikuti urutan logis, seperti kolom `Item Size` dalam dataset kita. Encoder ini membuat pemetaan sehingga setiap kategori diwakili oleh angka yang menunjukkan urutan kategori tersebut dalam kolom.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Encoder kategoris: cocok untuk variabel nominal, yaitu variabel kategoris yang datanya tidak mengikuti urutan logis, seperti semua fitur selain `Item Size` dalam dataset kita. Ini adalah pengodean one-hot, yang berarti setiap kategori diwakili oleh kolom biner: variabel yang dikodekan bernilai 1 jika labu termasuk dalam Variety tersebut dan 0 jika tidak.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Kemudian, `ColumnTransformer` digunakan untuk menggabungkan beberapa encoder menjadi satu langkah dan menerapkannya ke kolom yang sesuai.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Di sisi lain, untuk mengodekan label, kita menggunakan kelas scikit-learn `LabelEncoder` , yaitu kelas utilitas untuk membantu menormalkan label agar hanya berisi nilai antara 0 dan n_classes-1 (di sini, 0 dan 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Setelah mengodekan fitur dan label, kita dapat menggabungkannya ke dalam dataframe baru `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Apa keuntungan menggunakan encoder ordinal untuk kolom `Item Size` ?

### Analisis hubungan antarvariabel

Setelah mempraproses data, kita dapat menganalisis hubungan antara fitur dan label untuk memahami seberapa baik model dapat memprediksi label berdasarkan fitur.
Cara terbaik untuk melakukan analisis semacam ini adalah dengan memplot data. Kita akan menggunakan lagi fungsi Seaborn `catplot` , untuk memvisualisasikan hubungan antara `Item Size`,  `Variety` dan `Color` dalam plot kategoris. Agar data dapat diplot dengan lebih baik, kita akan menggunakan kolom terkodekan `Item Size` dan kolom yang tidak dikodekan `Variety` .

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Catplot dari data yang divisualisasikan](../../../../translated_images/id/pumpkins_catplot_2.87a354447880b388.webp)

### Gunakan plot swarm

Karena Color merupakan kategori biner (Putih atau Bukan), diperlukan 'pendekatan [khusus](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) untuk visualisasi'. Ada cara lain untuk memvisualisasikan hubungan kategori ini dengan variabel lain. 

Anda dapat memvisualisasikan variabel secara berdampingan dengan plot Seaborn.

1. Coba plot 'swarm' untuk menunjukkan distribusi nilai:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Sekumpulan data yang divisualisasikan](../../../../translated_images/id/swarm_2.efeacfca536c2b57.webp)

**Perhatian**: kode di atas mungkin menghasilkan peringatan karena seaborn tidak mampu merepresentasikan begitu banyak titik data dalam plot swarm. Salah satu solusi yang mungkin adalah memperkecil ukuran penanda dengan menggunakan parameter 'size'. Namun, perlu diketahui bahwa hal ini memengaruhi keterbacaan plot.


> **🧮 Mari kita lihat matematikanya**
>
> Regresi logistik mengandalkan konsep 'kemungkinan maksimum' menggunakan [fungsi sigmoid](https://wikipedia.org/wiki/Sigmoid_function). 'Fungsi sigmoid' pada plot terlihat seperti huruf 'S'. Fungsi ini mengambil suatu nilai dan memetakannya ke nilai antara 0 dan 1. Kurvanya juga disebut 'kurva logistik'. Rumusnya seperti berikut:
>
> ![fungsi logistik](../../../../translated_images/id/sigmoid.8b7ba9d095c789cf.webp)
>
> dengan titik tengah sigmoid berada pada titik x = 0, L adalah nilai maksimum kurva, dan k adalah kecuraman kurva. Jika hasil fungsi lebih dari 0.5, label yang dimaksud akan diberi kelas '1' dari pilihan biner. Jika tidak, label tersebut akan diklasifikasikan sebagai '0'.

## Bangun model Anda

Membangun model untuk melakukan klasifikasi biner ini ternyata cukup mudah di Scikit-learn.

[![ML untuk pemula - Regresi Logistik untuk klasifikasi data](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Klik gambar di atas untuk melihat ikhtisar singkat video tentang membangun model regresi linear

1. Pilih variabel yang ingin Anda gunakan dalam model klasifikasi, lalu pisahkan set pelatihan dan pengujian dengan memanggil `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Sekarang Anda dapat melatih model dengan memanggil `fit()` menggunakan data pelatihan Anda, lalu mencetak hasilnya:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Lihat papan skor model Anda. Hasilnya tidak buruk, mengingat data Anda hanya sekitar 1000 baris:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Pemahaman yang lebih baik melalui matriks konfusi

Meskipun Anda dapat memperoleh laporan papan skor [istilah](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) dengan mencetak item di atas, Anda mungkin dapat memahami model dengan lebih mudah menggunakan [matriks konfusi](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) untuk membantu kita memahami kinerja model.

> 🎓 '[matriks konfusi](https://wikipedia.org/wiki/Confusion_matrix)' (atau 'matriks kesalahan') adalah tabel yang menyatakan positif dan negatif benar vs. salah dari model Anda, sehingga mengukur keakuratan prediksi.

1. Untuk menggunakan metrik konfusi, panggil `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Lihat matriks konfusi model Anda:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

Di Scikit-learn, baris matriks konfusi (sumbu 0) adalah label aktual dan kolom (sumbu 1) adalah label prediksi.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Apa yang terjadi di sini? Misalkan model kita diminta mengklasifikasikan labu ke dalam dua kategori biner, kategori 'putih' dan 'bukan putih'.

- Jika model Anda memprediksi labu bukan putih dan kenyataannya termasuk kategori 'bukan putih', kita menyebutnya negatif benar, yang ditunjukkan oleh angka kiri atas.
- Jika model Anda memprediksi labu berwarna putih dan kenyataannya termasuk kategori 'bukan putih', kita menyebutnya negatif palsu, yang ditunjukkan oleh angka kiri bawah. 
- Jika model Anda memprediksi labu bukan putih dan kenyataannya termasuk kategori 'putih', kita menyebutnya positif palsu, yang ditunjukkan oleh angka kanan atas. 
- Jika model Anda memprediksi labu berwarna putih dan kenyataannya termasuk kategori 'putih', kita menyebutnya positif benar, yang ditunjukkan oleh angka kanan bawah.

Seperti yang mungkin Anda duga, lebih baik memiliki jumlah positif benar dan negatif benar yang lebih besar serta jumlah positif palsu dan negatif palsu yang lebih kecil, yang berarti model berkinerja lebih baik.

Bagaimana matriks konfusi berkaitan dengan presisi dan recall? Ingat, laporan klasifikasi yang dicetak di atas menunjukkan presisi (0.85) dan recall (0.67).

Presisi = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Recall = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ T: Berdasarkan matriks konfusi, bagaimana kinerja modelnya? J: Lumayan; ada cukup banyak negatif sejati, tetapi juga beberapa negatif palsu. 

Mari kita tinjau kembali istilah yang kita lihat sebelumnya dengan bantuan pemetaan TP pada matriks konfusi/TN dan FP/FN:

🎓 Presisi: TP/(TP + FP) Proporsi instance yang relevan di antara instance yang ditemukan (misalnya label mana yang diberi label dengan benar)

🎓 Recall: TP/(TP + FN) Proporsi instance relevan yang ditemukan, baik diberi label dengan benar maupun tidak

🎓 Skor f1: (2 * presisi * recall)/(presisi + recall) Rata-rata tertimbang presisi dan recall, dengan nilai terbaik 1 dan terburuk 0

🎓 Dukungan: Jumlah kemunculan setiap label yang ditemukan

🎓 Akurasi: (TP + TN)/(TP + TN + FP + FN) Persentase label yang diprediksi dengan akurat untuk sebuah sampel.

🎓 Rata-rata makro: Perhitungan metrik rata-rata tanpa bobot untuk setiap label, tanpa memperhitungkan ketidakseimbangan label.

🎓 Rata-rata tertimbang: Perhitungan metrik rata-rata untuk setiap label, dengan memperhitungkan ketidakseimbangan label melalui pembobotan berdasarkan dukungannya (jumlah instance sejati untuk setiap label).

✅ Menurut Anda, metrik mana yang perlu diperhatikan jika ingin model Anda mengurangi jumlah negatif palsu?

## Visualisasikan kurva ROC model ini

[![ML untuk pemula - Menganalisis Kinerja Regresi Logistik dengan Kurva ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Klik gambar di atas untuk melihat ikhtisar singkat tentang kurva ROC

Mari buat satu visualisasi lagi untuk melihat apa yang disebut kurva 'ROC':

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

Dengan Matplotlib, plot [Karakteristik Operasi Penerima](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) model atau ROC. Kurva ROC sering digunakan untuk melihat keluaran pengklasifikasi dalam hal positif sejati dibandingkan positif palsu. "Kurva ROC biasanya menampilkan tingkat positif sejati pada sumbu Y dan tingkat positif palsu pada sumbu X." Karena itu, kecuraman kurva dan jarak antara garis titik tengah dan kurva penting: Anda menginginkan kurva yang dengan cepat naik dan melewati garis tersebut. Dalam kasus kita, ada positif palsu di awal, lalu garis naik dan melewati garis tersebut dengan baik:

![ROC](../../../../translated_images/id/ROC_2.777f20cdfc4988ca.webp)

Terakhir, gunakan [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) Scikit-learn untuk menghitung 'Area di Bawah Kurva' yang sebenarnya (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Hasilnya adalah `0.9749908725812341`. Karena rentang AUC adalah 0 hingga 1, Anda menginginkan skor yang tinggi, sebab model yang prediksinya 100% benar akan memiliki AUC 1; dalam kasus ini, model tersebut _cukup baik_. 

Dalam pelajaran mendatang tentang klasifikasi, Anda akan mempelajari cara melakukan iterasi untuk meningkatkan skor model. Namun untuk saat ini, selamat! Anda telah menyelesaikan pelajaran regresi ini!

---
## 🚀Tantangan

Masih banyak hal yang dapat dibahas tentang regresi logistik! Namun, cara terbaik untuk belajar adalah bereksperimen. Temukan kumpulan data yang cocok untuk jenis analisis ini dan buat model dengannya. Apa yang Anda pelajari? Petunjuk: coba [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) untuk menemukan kumpulan data yang menarik.

## [Kuis pascapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Tinjauan & Belajar Mandiri

Baca beberapa halaman pertama dari [makalah dari Stanford ini](https://web.stanford.edu/~jurafsky/slp3/5.pdf) tentang beberapa penggunaan praktis regresi logistik. Pikirkan tugas-tugas yang lebih cocok untuk salah satu jenis regresi yang telah kita pelajari sejauh ini. Mana yang paling sesuai?

## Tugas 

[Mengulang regresi ini](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->