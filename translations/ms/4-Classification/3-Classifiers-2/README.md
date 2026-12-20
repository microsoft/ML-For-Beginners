# Pengelas Masakan 2

Dalam pelajaran pengelasan kedua ini, anda akan meneroka lebih banyak cara untuk mengelaskan data berangka. Anda juga akan mempelajari kesan pemilihan satu pengelas berbanding pengelas yang lain.

## [Kuiz prapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Prasyarat

Kami mengandaikan bahawa anda telah menyelesaikan pelajaran sebelumnya dan mempunyai set data yang telah dibersihkan dalam `data` folder bernama _cleaned_cuisines.csv_ di akar folder 4 pelajaran ini.

### Persediaan

Kami telah memuatkan fail _notebook.ipynb_ anda dengan set data yang telah dibersihkan dan membahagikannya kepada bingkai data X dan y, sedia untuk proses pembinaan model.

## Peta pengelasan

Sebelum ini, anda telah mempelajari pelbagai pilihan yang tersedia untuk mengelaskan data menggunakan helaian contekan Microsoft. Scikit-learn menawarkan helaian contekan yang serupa tetapi lebih terperinci, yang dapat membantu mempersempit pilihan penganggar anda (istilah lain bagi pengelas):

![Peta ML daripada Scikit-learn](../../../../translated_images/ms/map.e963a6a51349425a.webp)
> Petua: [lawati peta ini dalam talian](https://scikit-learn.org/stable/tutorial/machine_learning_map/) dan klik sepanjang laluan untuk membaca dokumentasi.

### Rancangannya

Peta ini sangat berguna setelah anda memahami data anda dengan jelas, kerana anda boleh 'menelusuri' laluannya untuk membuat keputusan:

- Kami mempunyai >50 sampel
- Kami mahu meramalkan kategori
- Kami mempunyai data berlabel
- Kami mempunyai kurang daripada 100K sampel
- ✨ Kami boleh memilih Linear SVC
- Jika itu tidak berjaya, memandangkan kami mempunyai data berangka
    - Kami boleh mencuba ✨ Pengelas KNeighbors 
      - Jika itu tidak berjaya, cuba ✨ SVC dan ✨ Pengelas Ensemble

Ini laluan yang sangat berguna untuk diikuti.

## Latihan - bahagikan data

Mengikuti laluan ini, kita patut bermula dengan mengimport beberapa pustaka untuk digunakan.

1. Import pustaka yang diperlukan:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Bahagikan data latihan dan ujian anda:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Kekalkan set ujian tanpa pensampelan semula supaya set itu hanya mengandungi resipi asal dengan taburan kelas semula jadinya. SMOTE mesti dijalankan selepas pembahagian, pada data latihan sahaja, bagi mengelakkan kebocoran maklumat ke dalam penilaian. Hasil di bawah ialah contoh; skor mungkin berbeza mengikut versi pustaka dan rawakan pengelas.

## Pengelas Linear SVC

Pengelompokan Support-Vector (SVC) ialah subjenis dalam keluarga teknik ML Support-Vector machines (ketahui lebih lanjut tentang perkara ini di bawah). Dalam kaedah ini, anda boleh memilih 'kernel' untuk menentukan cara label dikelompokkan. Parameter 'C' merujuk kepada 'regularization', yang mengawal pengaruh parameter. Kernel boleh terdiri daripada [beberapa pilihan](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); di sini kami menetapkannya kepada 'linear' untuk memastikan kami menggunakan Linear SVC. Tetapan lalai Probability ialah 'false'; di sini kami menetapkannya kepada 'true' untuk mendapatkan anggaran kebarangkalian. Kami menetapkan keadaan rawak kepada '0' untuk mengocok data dan mendapatkan kebarangkalian.

### Latihan - gunakan Linear SVC

Mulakan dengan mencipta tatasusunan pengelas. Anda akan menambahkannya secara berperingkat pada tatasusunan ini semasa kita menguji. 

1. Mulakan dengan Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Latih model anda menggunakan Linear SVC dan cetak laporan:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Hasilnya agak baik:

    ```output
    Accuracy (test) for Linear SVC: 74.0%
                  precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

## Pengelas K-Neighbors

K-Neighbors tergolong dalam keluarga kaedah ML "neighbors", yang boleh digunakan untuk pembelajaran terselia dan tidak terselia. Dalam kaedah ini, bilangan titik yang telah ditetapkan diwujudkan dan data dikumpulkan di sekitar titik-titik ini supaya label umum dapat diramalkan untuk data tersebut.

### Latihan - gunakan pengelas K-Neighbors

Pengelas sebelumnya bagus dan berfungsi dengan baik pada data, tetapi mungkin kita boleh memperoleh ketepatan yang lebih baik. Cuba pengelas K-Neighbors.

1. Tambah satu baris pada tatasusunan pengelas anda (tambahkan koma selepas item Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Hasilnya sedikit lebih buruk:

    ```output
    Accuracy (test) for KNN classifier: 66.0%
                  precision    recall  f1-score   support
    
         chinese       0.57      0.69      0.63       133
          indian       0.86      0.82      0.84       179
        japanese       0.41      0.73      0.53        96
          korean       0.86      0.53      0.66       240
            thai       0.56      0.56      0.56        87
    
        accuracy                           0.66       735
       macro avg       0.65      0.67      0.64       735
    weighted avg       0.72      0.66      0.67       735
    ```

    ✅ Ketahui tentang [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Pengelas Support Vector

Pengelas Support-Vector ialah sebahagian daripada keluarga [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) kaedah ML yang digunakan untuk tugas pengelasan dan regresi. SVM "memetakan contoh latihan kepada titik dalam ruang" untuk memaksimumkan jarak antara dua kategori. Data seterusnya dipetakan ke dalam ruang ini supaya kategorinya dapat diramalkan.

### Latihan - gunakan Pengelas Support Vector

Mari cuba tingkatkan sedikit ketepatan dengan Pengelas Support Vector.

1. Tambahkan koma selepas item K-Neighbors, kemudian tambahkan baris ini:

    ```python
    'SVC': SVC(),
    ```

    Hasilnya agak baik!

    ```output
    Accuracy (test) for SVC: 77.4%
                  precision    recall  f1-score   support
    
         chinese       0.68      0.71      0.69       133
          indian       0.91      0.93      0.92       179
        japanese       0.61      0.70      0.65        96
          korean       0.85      0.75      0.80       240
            thai       0.67      0.69      0.68        87
    
        accuracy                           0.77       735
       macro avg       0.74      0.76      0.75       735
    weighted avg       0.78      0.77      0.78       735
    ```

    ✅ Ketahui tentang [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Pengelas Ensemble

Mari ikuti laluan hingga ke penghujung, walaupun ujian sebelumnya agak baik. Mari cuba beberapa 'Pengelas Ensemble', khususnya Random Forest dan AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Hasilnya membolehkan kita membandingkan Random Forest dan AdaBoost pada resipi ujian asal yang sama:

```output
Accuracy (test) for RFST: 77.3%
              precision    recall  f1-score   support

     chinese       0.69      0.65      0.67       133
      indian       0.91      0.93      0.92       179
    japanese       0.61      0.68      0.64        96
      korean       0.81      0.79      0.80       240
        thai       0.70      0.70      0.70        87

    accuracy                           0.77       735
   macro avg       0.74      0.75      0.75       735
weighted avg       0.77      0.77      0.77       735

Accuracy (test) for ADA: 70.7%
              precision    recall  f1-score   support

     chinese       0.61      0.42      0.50       133
      indian       0.92      0.88      0.90       179
    japanese       0.52      0.60      0.56        96
      korean       0.73      0.79      0.76       240
        thai       0.59      0.68      0.63        87

    accuracy                           0.71       735
   macro avg       0.67      0.67      0.67       735
weighted avg       0.71      0.71      0.70       735
```

✅ Ketahui tentang [Pengelas Ensemble](https://scikit-learn.org/stable/modules/ensemble.html)

Kaedah Pembelajaran Mesin ini "menggabungkan ramalan beberapa penganggar asas" untuk meningkatkan kualiti model. Dalam contoh kami, kami menggunakan Random Trees dan AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), iaitu kaedah pemurataan, membina 'hutan' 'pepohon keputusan' yang diselitkan unsur rawak untuk mengelakkan pemadanan berlebihan. Parameter n_estimators ditetapkan kepada bilangan pepohon.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) memadankan pengelas dengan set data, kemudian memadankan salinan pengelas itu dengan set data yang sama. Kaedah ini menumpukan pada pemberat item yang dikelaskan dengan salah dan melaraskan pemadanan untuk pengelas seterusnya supaya kesilapan itu diperbetulkan.

---

## 🚀 Cabaran

Setiap teknik ini mempunyai banyak parameter yang boleh anda laraskan. Kaji parameter lalai bagi setiap teknik dan fikirkan kesan pelarasan parameter tersebut terhadap kualiti model.

## [Kuiz pascapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Ulasan & Pembelajaran Kendiri

Terdapat banyak jargon dalam pelajaran ini, jadi luangkan masa sebentar untuk menyemak [senarai ini](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) istilah berguna!

## Tugasan 

[Percubaan parameter](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->