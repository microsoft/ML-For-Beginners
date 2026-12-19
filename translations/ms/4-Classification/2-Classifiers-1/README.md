# Pengelas Cuisine 1

Dalam pelajaran ini, anda akan menggunakan set data yang disimpan daripada pelajaran lepas, yang mengandungi data bersih dan tidak seimbang tentang masakan.

Anda akan menggunakan set data ini dengan pelbagai pengelas untuk _meramalkan masakan kebangsaan tertentu berdasarkan sekumpulan ramuan_. Semasa berbuat demikian, anda akan mempelajari lebih lanjut tentang beberapa cara algoritma boleh dimanfaatkan untuk tugas pengelasan.

## [Kuiz pra-kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Persediaan

Dengan andaian anda telah menyelesaikan [Pelajaran 1](../1-Introduction/README.md), pastikan fail _yang telah dibersihkan_cuisines.csv_ wujud dalam folder akar `/data` bagi keempat-empat pelajaran ini.

## Latihan - ramalkan masakan kebangsaan

1. Dalam folder _notebook.ipynb_ pelajaran ini, import fail itu bersama-sama pustaka Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Data kelihatan seperti berikut:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Sekarang, import beberapa pustaka lagi:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Bahagikan koordinat X dan y kepada dua kerangka data untuk latihan. `cuisine` boleh menjadi kerangka data label:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Hasilnya akan kelihatan seperti berikut:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Gugurkan `Unnamed: 0` lajur itu dan `cuisine` lajur itu, dengan menamakannya `drop()`. Simpan baki data sebagai ciri yang boleh dilatih:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Ciri anda kelihatan seperti berikut:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Sekarang anda bersedia untuk melatih model anda!

## Memilih pengelas

Setelah data anda bersih dan sedia untuk latihan, anda perlu menentukan algoritma yang hendak digunakan. 

Scikit-learn mengelaskan pengelasan di bawah Pembelajaran Terselia, dan dalam kategori itu terdapat banyak cara untuk mengelaskan data. [Kepelbagaian](https://scikit-learn.org/stable/supervised_learning.html) pilihan mungkin agak membingungkan pada pandangan pertama. Semua kaedah berikut merangkumi teknik pengelasan:

- Model Linear
- Mesin Vektor Sokongan
- Penurunan Kecerunan Stokastik
- Jiran Terdekat
- Proses Gaussian
- Pepohon Keputusan
- Kaedah Ensembel (Pengelas Pengundian)
- Algoritma Berbilang Kelas dan Berbilang Output (pengelasan berbilang kelas dan berbilang label, pengelasan berbilang kelas-berbilang output)

> Anda juga boleh menggunakan [rangkaian neural untuk mengelaskan data](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), tetapi perkara itu di luar skop pelajaran ini.

### Pengelas yang mana patut dipilih?

Jadi, pengelas yang manakah patut anda pilih? Lazimnya, menjalankan beberapa pengelas dan mencari hasil yang baik ialah cara untuk mengujinya. Scikit-learn menawarkan [perbandingan sebelah-menyebelah](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) pada set data yang dicipta, dengan membandingkan KNeighbors, SVC dalam dua cara, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB dan QuadraticDiscrinationAnalysis serta memaparkan hasilnya secara visual: 

![perbandingan pengelas](../../../../translated_images/ms/comparison.edfab56193a85e7f.webp)
> Plot yang dijana dalam dokumentasi Scikit-learn

> AutoML menyelesaikan masalah ini dengan mudah dengan menjalankan perbandingan ini dalam awan, membolehkan anda memilih algoritma terbaik untuk data anda. Cuba [di sini](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Pendekatan yang lebih baik

Namun, cara yang lebih baik daripada membuat tekaan secara rambang ialah mengikuti panduan dalam helaian ringkas ML yang boleh dimuat turun ini [Helaian Ringkas ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Di sini, kita dapati bahawa untuk masalah berbilang kelas, terdapat beberapa pilihan:

![helaian ringkas untuk masalah berbilang kelas](../../../../translated_images/ms/cheatsheet.07a475ea444d2223.webp)
> Bahagian daripada Helaian Ringkas Algoritma Microsoft yang memperincikan pilihan pengelasan berbilang kelas

✅ Muat turun helaian ringkas ini, cetak dan gantungkannya pada dinding anda!

### Penaakulan

Mari kita lihat sama ada kita boleh menentukan pendekatan yang sesuai berdasarkan kekangan yang ada:

- **Rangkaian neural terlalu berat**. Memandangkan set data kita bersih tetapi kecil, dan latihan dijalankan secara setempat melalui notebook, rangkaian neural terlalu membebankan untuk tugas ini.
- **Pengelas dua kelas memerlukan strategi berbilang kelas**. Kita boleh menggunakan strategi satu-lawan-selebihnya untuk melatih pengelas binari bagi setiap masakan berbanding semua masakan yang lain.
- **Pepohon keputusan atau regresi logistik mungkin sesuai**. Pepohon keputusan mungkin sesuai, begitu juga regresi logistik untuk data berbilang kelas. 
- **Pepohon Keputusan Dipertingkat Berbilang Kelas menyelesaikan masalah yang berbeza**. Pepohon keputusan dipertingkat berbilang kelas paling sesuai untuk tugas bukan parametrik, contohnya tugas yang direka untuk membina pemeringkatan, jadi ia tidak berguna untuk kita.

### Menggunakan Scikit-learn 

Kita akan menggunakan Scikit-learn untuk menganalisis data. Walau bagaimanapun, terdapat banyak cara untuk menggunakan regresi logistik dalam Scikit-learn. Lihat [parameter yang perlu diberikan](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Kita perlu memilih strategi berbilang kelas dan `solver` apabila meminta Scikit-learn melaksanakan regresi logistik. Solver menentukan algoritma yang digunakan untuk memadankan model. Parameter `multi_class` telah ditamatkan dalam Scikit-learn 1.5 dan kemudiannya dialih keluar, jadi kita menggunakan `OneVsRestClassifier` untuk memilih strategi satu-lawan-selebihnya secara jelas.

Menurut dokumentasi, dalam kes berbilang kelas, algoritma latihan:

- **Menggunakan skema satu-lawan-selebihnya (OvR) apabila** digunakan `LogisticRegression` dibalut dengan [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Ini melatih satu pengelas binari bagi setiap kelas dan membolehkan kita menggunakan solver `liblinear` , yang hanya menyokong pengelasan binari.
- **Menggunakan fungsi kehilangan entropi silang multinomial** apabila `LogisticRegression` digunakan secara langsung dengan solver yang menyokong pengelasan berbilang kelas, seperti `lbfgs`, `sag`, `saga`, atau `newton-cg`.

> 🎓 'Skema' di sini boleh jadi 'ovr' (satu-lawan-selebihnya) atau 'multinomial'. Oleh sebab regresi logistik sebenarnya direka untuk menyokong pengelasan binari, skema ini membolehkannya mengendalikan tugas pengelasan berbilang kelas dengan lebih baik. [sumber](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'Solver' ditakrifkan sebagai "algoritma yang digunakan dalam masalah pengoptimuman". [sumber](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn menyediakan jadual ini untuk menerangkan cara solver menangani cabaran berbeza yang ditimbulkan oleh pelbagai jenis struktur data:

![solver](../../../../translated_images/ms/solvers.5fc648618529e627.webp)

## Latihan - bahagikan data

Kita boleh menumpukan pada regresi logistik untuk percubaan latihan pertama kerana anda baru sahaja mempelajarinya dalam pelajaran terdahulu.
Bahagikan data anda kepada kumpulan latihan dan ujian dengan memanggil `train_test_split()`, sambil mengekalkan perkadaran kelas menggunakan `stratify`. Kemudian gunakan SMOTE pada data latihan sahaja:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Jangan sekali-kali melakukan pensampelan semula pada set ujian: set itu sepatutnya hanya mengandungi resipi asal dengan taburan kelas semula jadinya. Menggunakan SMOTE sebelum pembahagian akan menyebabkan kebocoran maklumat antara set latihan dan ujian serta boleh meningkatkan skor penilaian secara palsu.

## Latihan - gunakan regresi logistik

Memandangkan anda menggunakan kes berbilang kelas, anda perlu memilih _skema_ yang hendak digunakan dan _solver_ yang hendak ditetapkan. Balut LogisticRegression dalam OneVsRestClassifier dan gunakan solver **liblinear** untuk latihan.

1. Cipta regresi logistik satu-lawan-selebihnya dengan solver ditetapkan kepada `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Cuba solver lain seperti `lbfgs`, yang sering ditetapkan sebagai nilai lalai

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Anda boleh melihat model ini beraksi dengan menguji satu baris data (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Hasilnya dipaparkan:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Cuba nombor baris yang berbeza dan semak hasilnya

1. Untuk menyelidik lebih lanjut, anda boleh menyemak ketepatan ramalan ini:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Hasilnya dipaparkan — masakan Korea ialah tekaan terbaiknya, dengan kebarangkalian yang tinggi:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Dapatkan maklumat yang lebih terperinci dengan memaparkan laporan pengelasan, seperti yang anda lakukan dalam pelajaran regresi:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | kejituan | dapatan | skor-f1 | sokongan |
    | ------------ | --------- | ------ | -------- | ------- |
    | Cina      | 0.72      | 0.71   | 0.72     | 133     |
    | India       | 0.92      | 0.95   | 0.94     | 179     |
    | Jepun     | 0.62      | 0.68   | 0.65     | 96      |
    | Korea       | 0.85      | 0.77   | 0.81     | 240     |
    | Thai         | 0.70      | 0.77   | 0.73     | 87      |
    | ketepatan     |           |        | 0.79     | 735     |
    | purata makro    | 0.76      | 0.78   | 0.77     | 735     |
    | purata berwajaran | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 Cabaran

Dalam pelajaran ini, anda menggunakan data yang telah dibersihkan untuk membina model pembelajaran mesin yang boleh meramalkan masakan kebangsaan berdasarkan senarai ramuan. Luangkan masa untuk membaca pelbagai pilihan yang disediakan oleh Scikit-learn bagi mengelaskan data. Teliti konsep 'solver' untuk memahami perkara yang berlaku di sebalik tabir.

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Ulang Kaji & Belajar Kendiri

Ketahui lebih lanjut tentang matematik di sebalik regresi logistik dalam [pelajaran ini](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Tugasan 

[Kaji solver](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->