# Klasifikasi Masakan 2

Dalam pelajaran klasifikasi kedua ini, Anda akan menjelajahi lebih banyak cara untuk mengklasifikasikan data numerik. Anda juga akan mempelajari konsekuensi memilih satu pengklasifikasi dibandingkan pengklasifikasi lainnya.

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Prasyarat

Kami menganggap Anda telah menyelesaikan pelajaran sebelumnya dan memiliki dataset yang telah dibersihkan di `data` folder Anda yang bernama _cleaned_cuisines.csv_ di root folder yang terdiri dari 4 pelajaran ini.

### Persiapan

Kami telah memuat file _notebook.ipynb_ Anda dengan dataset yang telah dibersihkan dan membaginya menjadi dataframe X dan y, siap untuk proses pembuatan model.

## Peta klasifikasi

Sebelumnya, Anda telah mempelajari berbagai opsi yang tersedia untuk mengklasifikasikan data menggunakan lembar contekan Microsoft. Scikit-learn menawarkan lembar contekan serupa, tetapi lebih terperinci, yang dapat membantu mempersempit pilihan estimator Anda (istilah lain untuk pengklasifikasi):

![Peta ML dari Scikit-learn](../../../../translated_images/id/map.e963a6a51349425a.webp)
> Tips: [kunjungi peta ini secara daring](https://scikit-learn.org/stable/tutorial/machine_learning_map/) dan klik sepanjang jalurnya untuk membaca dokumentasi.

### Rencana

Peta ini sangat membantu setelah Anda memahami data dengan baik, karena Anda dapat 'menelusuri' jalurnya hingga mengambil keputusan:

- Kita memiliki >50 sampel
- Kita ingin memprediksi suatu kategori
- Kita memiliki data berlabel
- Kita memiliki kurang dari 100 ribu sampel
- ✨ Kita dapat memilih Linear SVC
- Jika cara itu tidak berhasil, karena kita memiliki data numerik
    - Kita dapat mencoba ✨ KNeighbors Classifier 
      - Jika cara itu tidak berhasil, coba ✨ SVC dan ✨ Ensemble Classifiers

Ini adalah jalur yang sangat membantu untuk diikuti.

## Latihan - membagi data

Mengikuti jalur ini, kita sebaiknya mulai dengan mengimpor beberapa pustaka yang akan digunakan.

1. Impor pustaka yang diperlukan:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Bagi data pelatihan dan pengujian Anda:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Jangan lakukan resampling pada set pengujian agar set tersebut hanya berisi resep asli dengan distribusi kelas alaminya. SMOTE harus dijalankan setelah pemisahan, hanya pada data pelatihan, untuk menghindari kebocoran informasi ke dalam evaluasi. Hasil di bawah ini adalah contoh; skor dapat bervariasi bergantung pada versi pustaka dan keacakan pengklasifikasi.

## Pengklasifikasi Linear SVC

Pengelompokan Support-Vector (SVC) merupakan bagian dari keluarga teknik ML Support-Vector Machines (pelajari lebih lanjut di bawah ini). Dalam metode ini, Anda dapat memilih 'kernel' untuk menentukan cara mengelompokkan label. Parameter 'C' merujuk pada 'regularisasi' yang mengatur pengaruh parameter. Kernel dapat berupa salah satu dari [beberapa pilihan](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); di sini kita menetapkannya sebagai 'linear' untuk memastikan bahwa kita menggunakan Linear SVC. Probabilitas secara default bernilai 'false'; di sini kita menetapkannya sebagai 'true' untuk memperoleh estimasi probabilitas. Kita menetapkan random state ke '0' untuk mengacak data dan mendapatkan probabilitas.

### Latihan - menerapkan Linear SVC

Mulailah dengan membuat larik pengklasifikasi. Anda akan menambahkan pengklasifikasi ke larik ini secara bertahap saat kita mengujinya. 

1. Mulai dengan Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Latih model Anda menggunakan Linear SVC lalu cetak laporannya:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Hasilnya cukup bagus:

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

## Pengklasifikasi K-Neighbors

K-Neighbors merupakan bagian dari keluarga metode ML "neighbors", yang dapat digunakan untuk pembelajaran terawasi maupun tak terawasi. Dalam metode ini, sejumlah titik yang telah ditentukan dibuat, lalu data dikumpulkan di sekitar titik-titik tersebut agar label yang digeneralisasi dapat diprediksi untuk data.

### Latihan - menerapkan pengklasifikasi K-Neighbors

Pengklasifikasi sebelumnya cukup bagus dan bekerja dengan baik pada data, tetapi mungkin kita bisa memperoleh akurasi yang lebih baik. Cobalah pengklasifikasi K-Neighbors.

1. Tambahkan satu baris ke larik pengklasifikasi Anda (tambahkan koma setelah item Linear SVC):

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

    ✅ Pelajari tentang [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Pengklasifikasi Support Vector

Pengklasifikasi Support-Vector merupakan bagian dari keluarga metode ML [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) yang digunakan untuk tugas klasifikasi dan regresi. SVM "memetakan contoh pelatihan ke titik-titik dalam ruang" untuk memaksimalkan jarak antara dua kategori. Data berikutnya dipetakan ke dalam ruang ini agar kategorinya dapat diprediksi.

### Latihan - menerapkan Support Vector Classifier

Mari kita coba memperoleh akurasi yang sedikit lebih baik dengan Support Vector Classifier.

1. Tambahkan koma setelah item K-Neighbors, lalu tambahkan baris ini:

    ```python
    'SVC': SVC(),
    ```

    Hasilnya cukup bagus!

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

    ✅ Pelajari tentang [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble Classifiers

Mari ikuti jalurnya sampai akhir, meskipun pengujian sebelumnya cukup bagus. Mari kita coba beberapa 'Ensemble Classifiers', khususnya Random Forest dan AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Hasilnya memungkinkan kita membandingkan Random Forest dan AdaBoost pada resep pengujian asli yang sama:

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

✅ Pelajari tentang [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

Metode Machine Learning ini "menggabungkan prediksi dari beberapa estimator dasar" untuk meningkatkan kualitas model. Dalam contoh kita, kita menggunakan Random Trees dan AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), metode perataan, membangun 'hutan' yang terdiri dari 'pohon keputusan' dengan unsur keacakan untuk menghindari overfitting. Parameter n_estimators diatur ke jumlah pohon.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) melatih pengklasifikasi pada dataset, lalu melatih salinan pengklasifikasi tersebut pada dataset yang sama. Metode ini berfokus pada bobot item yang salah diklasifikasikan dan menyesuaikan pelatihan untuk pengklasifikasi berikutnya agar kesalahan tersebut diperbaiki.

---

## 🚀Tantangan

Masing-masing teknik ini memiliki banyak parameter yang dapat Anda sesuaikan. Cari tahu nilai default parameter setiap teknik dan pikirkan dampak penyesuaian parameter tersebut terhadap kualitas model.

## [Kuis setelah pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Tinjauan & Belajar Mandiri

Banyak istilah teknis dalam pelajaran ini, jadi luangkan waktu sejenak untuk meninjau [daftar ini](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) istilah-istilah yang berguna!

## Tugas 

[Eksperimen parameter](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->