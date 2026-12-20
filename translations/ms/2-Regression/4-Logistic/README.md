# Regresi logistik untuk meramalkan kategori

![Infografik regresi logistik berbanding regresi linear](../../../../translated_images/ms/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Pelajaran ini tersedia dalam R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Pengenalan

Dalam pelajaran terakhir tentang Regresi ini, salah satu teknik ML asas yang _klasik_ akan kita pelajari ialah Regresi Logistik. Teknik ini digunakan untuk menemukan corak bagi meramalkan kategori binari. Adakah gula-gula ini coklat atau bukan? Adakah penyakit ini berjangkit atau tidak? Adakah pelanggan ini akan memilih produk ini atau tidak? 

Dalam pelajaran ini, anda akan mempelajari:

- Pustaka baharu untuk visualisasi data
- Teknik untuk regresi logistik

✅ Dalami pemahaman anda tentang penggunaan jenis regresi ini dalam [modul pembelajaran ini](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Prasyarat

Setelah bekerja dengan data labu, kini kita cukup mengenalinya untuk menyedari bahawa terdapat satu kategori binari yang boleh kita gunakan: `Color`.

Mari bina model regresi logistik untuk meramalkan, berdasarkan beberapa pemboleh ubah, _warna yang berkemungkinan bagi sesebuah labu_ (jingga 🎃 atau putih 👻).

> Mengapa kita membincangkan pengelasan binari dalam kumpulan pelajaran tentang regresi? Hanya demi kemudahan istilah, kerana regresi logistik [sebenarnya ialah kaedah pengelasan](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), walaupun berasaskan linear. Ketahui cara lain untuk mengelaskan data dalam kumpulan pelajaran seterusnya.

## Tentukan soalan

Untuk tujuan kita, kita akan menyatakannya sebagai binari: 'Putih' atau 'Bukan Putih'. Set data kita juga mempunyai kategori 'berjalur', tetapi bilangannya sedikit, jadi kita tidak akan menggunakannya. Kategori itu juga akan hilang apabila kita membuang nilai nol daripada set data.

> 🎃 Fakta menarik, kadangkala kita memanggil labu putih sebagai labu 'hantu'. Labu ini tidak begitu mudah diukir, jadi ia tidak sepopular labu jingga, tetapi rupanya menarik! Jadi, kita juga boleh merumuskan semula soalan kita sebagai: 'Hantu' atau 'Bukan Hantu'. 👻

## Tentang regresi logistik

Regresi logistik berbeza daripada regresi linear yang telah anda pelajari sebelum ini dalam beberapa aspek penting.

[![ML untuk pemula - Memahami Regresi Logistik untuk Pengelasan Pembelajaran Mesin](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Klik imej di atas untuk melihat gambaran ringkas video tentang regresi logistik.

### Pengelasan binari

Regresi logistik tidak menawarkan ciri yang sama seperti regresi linear. Regresi logistik meramalkan kategori binari ("putih atau bukan putih") manakala regresi linear boleh meramalkan nilai berterusan, contohnya berdasarkan tempat asal labu dan waktu penuaian, _berapa banyak harganya akan meningkat_.

![Model Pengelasan Labu](../../../../translated_images/ms/pumpkin-classifier.562771f104ad5436.webp)
> Infografik oleh [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Pengelasan lain

Terdapat jenis regresi logistik lain, termasuk multinomial dan ordinal:

- **Multinomial**, yang melibatkan lebih daripada satu kategori - "Jingga, Putih dan Berjalur".
- **Ordinal**, yang melibatkan kategori tersusun, berguna jika kita mahu menyusun hasil secara logik, seperti labu kita yang disusun mengikut bilangan saiz yang terhad (mini,sm,med,lg,xl,xxl).

![Regresi multinomial berbanding ordinal](../../../../translated_images/ms/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Pemboleh ubah TIDAK PERLU berkorelasi

Ingat bagaimana regresi linear berfungsi dengan lebih baik apabila pemboleh ubah lebih berkorelasi? Regresi logistik adalah sebaliknya - pemboleh ubah tidak perlu sejajar. Ini sesuai untuk data ini yang mempunyai korelasi yang agak lemah.

### Anda memerlukan banyak data yang bersih

Regresi logistik memberikan hasil yang lebih tepat jika anda menggunakan lebih banyak data; set data kecil kita tidak optimum untuk tugas ini, jadi ingatlah perkara itu.

[![ML untuk pemula - Analisis dan Penyediaan Data untuk Regresi Logistik](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Klik imej di atas untuk melihat gambaran ringkas video tentang penyediaan data bagi regresi linear

✅ Fikirkan jenis data yang sesuai digunakan dengan regresi logistik

## Latihan - kemaskan data

Mula-mula, bersihkan sedikit data dengan menggugurkan nilai nol dan memilih beberapa lajur sahaja:

1. Tambahkan kod berikut:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Anda sentiasa boleh melihat sepintas lalu dataframe baharu anda:

    ```python
    pumpkins.info
    ```

### Visualisasi - plot kategori

Setakat ini, anda telah memuatkan [notebook permulaan](./notebook.ipynb) dengan data labu sekali lagi dan membersihkannya supaya set data yang mengandungi beberapa pemboleh ubah dapat dikekalkan, termasuk `Color`. Mari visualisasikan dataframe dalam notebook menggunakan pustaka yang berbeza: [Seaborn](https://seaborn.pydata.org/index.html), yang dibina berasaskan Matplotlib yang telah kita gunakan sebelum ini. 

Seaborn menawarkan beberapa cara menarik untuk memvisualisasikan data anda. Contohnya, anda boleh membandingkan taburan data bagi setiap `Variety` dan `Color` dalam plot kategori.

1. Hasilkan plot sedemikian menggunakan `catplot` fungsi itu, dengan menggunakan data labu kita `pumpkins`, serta menentukan pemetaan warna bagi setiap kategori labu (jingga atau putih):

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

    ![Grid data yang divisualisasikan](../../../../translated_images/ms/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Prapemprosesan data: pengekodan ciri dan label
Set data labu kita mengandungi nilai rentetan bagi semua lajurnya. Bekerja dengan data kategori mudah difahami oleh manusia, tetapi tidak oleh mesin. Algoritma pembelajaran mesin berfungsi dengan baik menggunakan nombor. Sebab itulah pengekodan merupakan langkah yang sangat penting dalam fasa prapemprosesan data, kerana langkah ini membolehkan kita menukar data kategori menjadi data berangka tanpa kehilangan sebarang maklumat. Pengekodan yang baik membantu membina model yang baik.

Terdapat dua jenis utama pengekod untuk pengekodan ciri:

1. Pengekod ordinal: sesuai untuk pemboleh ubah ordinal, iaitu pemboleh ubah kategori yang datanya mengikut susunan logik, seperti lajur `Item Size` dalam set data kita. Pengekod ini menghasilkan pemetaan supaya setiap kategori diwakili oleh nombor, iaitu kedudukan kategori dalam lajur tersebut.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Pengekod kategori: sesuai untuk pemboleh ubah nominal, iaitu pemboleh ubah kategori yang datanya tidak mengikut susunan logik, seperti semua ciri selain `Item Size` dalam set data kita. Ini ialah pengekodan one-hot, yang bermaksud setiap kategori diwakili oleh lajur binari: nilai pemboleh ubah yang dikodkan ialah 1 jika labu tergolong dalam Variety tersebut dan 0 jika tidak.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Kemudian, `ColumnTransformer` digunakan untuk menggabungkan berbilang pengekod menjadi satu langkah dan menerapkannya pada lajur yang sesuai.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Sebaliknya, untuk mengekod label, kita menggunakan `LabelEncoder` class daripada scikit-learn, iaitu kelas utiliti yang membantu menormalkan label supaya hanya mengandungi nilai antara 0 dengan n_classes-1 (di sini, 0 dan 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Setelah ciri dan label dikodkan, kita boleh menggabungkannya ke dalam dataframe baharu `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Apakah kelebihan menggunakan pengekod ordinal untuk lajur `Item Size` ?

### Analisis hubungan antara pemboleh ubah

Kini data kita telah dipraproses, kita boleh menganalisis hubungan antara ciri dengan label untuk mendapatkan gambaran tentang sejauh mana model dapat meramalkan label berdasarkan ciri-ciri tersebut.
Cara terbaik untuk melakukan analisis sebegini adalah dengan memplot data. Sekali lagi, kita akan menggunakan fungsi Seaborn `catplot` untuk menggambarkan hubungan antara `Item Size`,  `Variety` dan `Color` dalam plot kategori. Untuk memplot data dengan lebih baik, kita akan menggunakan lajur yang dikodkan `Item Size` dan lajur yang tidak dikodkan `Variety` .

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
![Plot catplot bagi data yang divisualisasikan](../../../../translated_images/ms/pumpkins_catplot_2.87a354447880b388.webp)

### Gunakan plot swarm

Memandangkan Color ialah kategori binari (Putih atau Bukan), ia memerlukan 'pendekatan [khusus](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) untuk visualisasi'. Terdapat cara lain untuk memvisualisasikan hubungan kategori ini dengan pemboleh ubah lain. 

Anda boleh memvisualisasikan pemboleh ubah secara bersebelahan menggunakan plot Seaborn.

1. Cuba plot 'swarm' untuk menunjukkan taburan nilai:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Swarm data yang divisualisasikan](../../../../translated_images/ms/swarm_2.efeacfca536c2b57.webp)

**Perhatian**: kod di atas mungkin mengeluarkan amaran kerana seaborn tidak dapat memaparkan terlalu banyak titik data dalam plot swarm. Satu penyelesaian yang mungkin ialah mengurangkan saiz penanda dengan menggunakan parameter 'size'. Walau bagaimanapun, ketahui bahawa tindakan ini menjejaskan kebolehbacaan plot.


> **🧮 Tunjukkan Pengiraan Matematik**
>
> Regresi logistik bergantung pada konsep 'kemungkinan maksimum' dengan menggunakan [fungsi sigmoid](https://wikipedia.org/wiki/Sigmoid_function). 'Fungsi Sigmoid' pada plot berbentuk seperti huruf 'S'. Fungsi ini mengambil satu nilai lalu memetakannya ke suatu nilai antara 0 dengan 1. Lengkungnya juga dipanggil 'lengkung logistik'. Rumusnya kelihatan seperti berikut:
>
> ![fungsi logistik](../../../../translated_images/ms/sigmoid.8b7ba9d095c789cf.webp)
>
> dengan titik tengah sigmoid berada pada titik x=0, L ialah nilai maksimum lengkung, dan k ialah kecuraman lengkung. Jika hasil fungsi melebihi 0.5, label berkenaan akan diberikan kelas '1' dalam pilihan binari itu. Jika tidak, label itu akan dikelaskan sebagai '0'.

## Bina model anda

Membina model untuk mencari pengelasan binari ini ternyata mudah dalam Scikit-learn.

[![ML untuk pemula - Regresi Logistik untuk pengelasan data](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Klik imej di atas untuk melihat gambaran ringkas video tentang pembinaan model regresi linear

1. Pilih pemboleh ubah yang ingin digunakan dalam model pengelasan anda dan bahagikan set latihan dan ujian dengan memanggil `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Kini anda boleh melatih model dengan memanggil `fit()` menggunakan data latihan anda, kemudian mencetak hasilnya:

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

    Lihat papan skor model anda. Hasilnya tidak buruk, memandangkan anda hanya mempunyai kira-kira 1000 baris data:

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

## Pemahaman yang lebih baik melalui matriks kekeliruan

Walaupun anda boleh mendapatkan laporan papan skor [istilah](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) dengan mencetak item di atas, anda mungkin dapat memahami model dengan lebih mudah menggunakan [matriks kekeliruan](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) untuk membantu kita memahami prestasi model.

> 🎓 Sebuah '[matriks kekeliruan](https://wikipedia.org/wiki/Confusion_matrix)' (atau 'matriks ralat') ialah jadual yang menunjukkan positif dan negatif benar berbanding positif dan negatif palsu bagi model anda, sekali gus mengukur ketepatan ramalan.

1. Untuk menggunakan metrik kekeliruan, panggil `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Lihat matriks kekeliruan model anda:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

Dalam Scikit-learn, baris matriks kekeliruan (paksi 0) ialah label sebenar dan lajur (paksi 1) ialah label yang diramalkan.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Apa yang berlaku di sini? Katakan model kita diminta mengelaskan labu kepada dua kategori binari, iaitu kategori 'putih' dan 'bukan putih'.

- Jika model anda meramalkan labu sebagai bukan putih dan pada hakikatnya labu itu tergolong dalam kategori 'bukan putih', kita menyebutnya negatif benar, seperti yang ditunjukkan oleh nombor di bahagian atas kiri.
- Jika model anda meramalkan labu sebagai putih sedangkan pada hakikatnya labu itu tergolong dalam kategori 'bukan putih', kita menyebutnya negatif palsu, seperti yang ditunjukkan oleh nombor di bahagian bawah kiri. 
- Jika model anda meramalkan labu sebagai bukan putih sedangkan pada hakikatnya labu itu tergolong dalam kategori 'putih', kita menyebutnya positif palsu, seperti yang ditunjukkan oleh nombor di bahagian atas kanan. 
- Jika model anda meramalkan labu sebagai putih dan pada hakikatnya labu itu tergolong dalam kategori 'putih', kita menyebutnya positif benar, seperti yang ditunjukkan oleh nombor di bahagian bawah kanan.

Seperti yang mungkin anda jangkakan, lebih baik jika bilangan positif benar dan negatif benar lebih besar, manakala bilangan positif palsu dan negatif palsu lebih kecil. Ini menunjukkan bahawa prestasi model lebih baik.

Bagaimanakah matriks kekeliruan berkaitan dengan kejituan dan dapatan semula? Ingat, laporan pengelasan yang dicetak di atas menunjukkan kejituan (0.85) dan dapatan semula (0.67).

Kejituan = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Dapatan semula = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ S: Berdasarkan matriks kekeliruan, bagaimanakah prestasi model ini? J: Tidak teruk; terdapat banyak negatif benar tetapi juga beberapa negatif palsu. 

Mari kita tinjau semula istilah yang kita lihat sebelum ini dengan bantuan pemetaan matriks kekeliruan bagi TP/TN dan FP/FN:

🎓 Kejituan: TP/(TP + FP) Pecahan kejadian relevan dalam kalangan kejadian yang diperoleh semula (cth., label yang dilabel dengan betul)

🎓 Kecapaian: TP/(TP + FN) Pecahan kejadian relevan yang diperoleh semula, sama ada dilabel dengan betul atau tidak

🎓 Skor F1: (2 * kejituan * kecapaian)/(kejituan + kecapaian) Purata berwajaran bagi kejituan dan kecapaian, dengan nilai terbaik ialah 1 dan nilai terburuk ialah 0

🎓 Sokongan: Bilangan kemunculan setiap label yang diperoleh semula

🎓 Ketepatan: (TP + TN)/(TP + TN + FP + FN) Peratusan label yang diramalkan dengan tepat bagi suatu sampel.

🎓 Purata Makro: Pengiraan min metrik tanpa pemberat bagi setiap label, tanpa mengambil kira ketakseimbangan label.

🎓 Purata Berwajaran: Pengiraan min metrik bagi setiap label, dengan mengambil kira ketakseimbangan label melalui pemberat berdasarkan sokongannya (bilangan kejadian benar bagi setiap label).

✅ Bolehkah anda fikirkan metrik yang patut dipantau jika anda mahu model anda mengurangkan bilangan negatif palsu?

## Gambarkan lengkung ROC model ini

[![Pembelajaran Mesin untuk Pemula - Menganalisis Prestasi Regresi Logistik dengan Lengkung ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Klik imej di atas untuk melihat gambaran ringkas tentang lengkung ROC

Mari kita hasilkan satu lagi gambaran untuk melihat lengkung yang dipanggil 'ROC':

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

Dengan menggunakan Matplotlib, plotkan [Ciri Operasi Penerima](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) atau ROC. Lengkung ROC sering digunakan untuk melihat output pengelas dari segi positif benar berbanding positif palsu. “Lengkung ROC biasanya menunjukkan kadar positif benar pada paksi Y dan kadar positif palsu pada paksi X.” Oleh itu, kecerunan lengkung dan ruang antara garisan titik tengah dengan lengkung adalah penting: anda mahukan lengkung yang naik dengan cepat dan melepasi garisan itu. Dalam kes kita, terdapat positif palsu pada mulanya, kemudian garisan itu naik dan melepasi garisan tersebut dengan baik:

![ROC](../../../../translated_images/ms/ROC_2.777f20cdfc4988ca.webp)

Akhir sekali, gunakan [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) Scikit-learn untuk mengira 'Luas Di Bawah Lengkung' sebenar (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Hasilnya ialah `0.9749908725812341`. Memandangkan AUC berada dalam julat 0 hingga 1, anda mahukan skor yang tinggi, kerana model yang ramalannya 100% tepat akan memperoleh AUC 1; dalam kes ini, model ini _agak baik_. 

Dalam pelajaran akan datang tentang pengelasan, anda akan belajar cara mengulangi proses untuk meningkatkan skor model anda. Namun buat masa ini, tahniah! Anda telah menamatkan pelajaran regresi ini!

---
## 🚀 Cabaran

Masih banyak lagi yang boleh diterokai tentang regresi logistik! Namun, cara terbaik untuk belajar adalah dengan bereksperimen. Cari set data yang sesuai untuk jenis analisis ini dan bina model dengannya. Apakah yang anda pelajari? Petua: cuba [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) untuk mencari set data yang menarik.

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Ulang Kaji & Pembelajaran Kendiri

Baca beberapa halaman pertama [kertas kerja ini daripada Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) tentang beberapa kegunaan praktikal regresi logistik. Fikirkan tugasan yang lebih sesuai untuk salah satu daripada jenis tugasan regresi yang telah kita kaji setakat ini. Yang manakah paling sesuai?

## Tugasan 

[Cuba Semula Regresi Ini](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->