# Peramalan Deret Waktu dengan Regressor Vektor Pendukung

Pada pelajaran sebelumnya, Anda telah mempelajari cara menggunakan model ARIMA untuk membuat prediksi deret waktu. Sekarang, Anda akan mempelajari model Support Vector Regressor, yaitu model regresi yang digunakan untuk memprediksi data kontinu.

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Pendahuluan

Dalam pelajaran ini, Anda akan mempelajari cara khusus membangun model dengan [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) untuk regresi, atau **SVR: Support Vector Regressor**. 

### SVR dalam konteks deret waktu [^1]

Sebelum memahami pentingnya SVR dalam prediksi deret waktu, berikut beberapa konsep penting yang perlu Anda ketahui:

- **Regresi:** Teknik pembelajaran terawasi untuk memprediksi nilai kontinu dari sekumpulan masukan. Idenya adalah mencocokkan kurva (atau garis) di ruang fitur yang mencakup jumlah titik data terbanyak. [Klik di sini](https://en.wikipedia.org/wiki/Regression_analysis) untuk informasi selengkapnya.
- **Support Vector Machine (SVM):** Jenis model pembelajaran mesin terawasi yang digunakan untuk klasifikasi, regresi, dan deteksi pencilan. Model ini berupa hiperbidang di ruang fitur, yang dalam klasifikasi berfungsi sebagai batas, dan dalam regresi sebagai garis dengan kecocokan terbaik. Dalam SVM, fungsi kernel umumnya digunakan untuk memetakan set data ke ruang dengan jumlah dimensi yang lebih banyak agar data dapat dipisahkan dengan mudah. [Klik di sini](https://en.wikipedia.org/wiki/Support-vector_machine) untuk informasi selengkapnya tentang SVM.
- **Support Vector Regressor (SVR):** Jenis SVM untuk menemukan garis dengan kecocokan terbaik (yang dalam SVM berupa hiperbidang) yang mencakup jumlah titik data terbanyak.

### Mengapa SVR? [^1]

Pada pelajaran sebelumnya, Anda telah mempelajari ARIMA, yaitu metode linear statistik yang sangat berhasil untuk meramalkan data deret waktu. Namun, dalam banyak kasus, data deret waktu memiliki *nonlinearitas*, yang tidak dapat dipetakan oleh model linear. Dalam kasus seperti ini, kemampuan SVM untuk memperhitungkan nonlinearitas data dalam tugas regresi membuat SVR berhasil digunakan untuk peramalan deret waktu.

## Latihan - membangun model SVR

Beberapa langkah pertama untuk menyiapkan data sama dengan pelajaran sebelumnya tentang [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Buka [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) folder dalam pelajaran ini dan temukan [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) file.[^2]

1. Jalankan notebook dan impor pustaka yang diperlukan:  [^2]

   ```python
   import sys
   sys.path.append('../../')
   ```

   ```python
   import os
   import warnings
   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd
   import datetime as dt
   import math
   
   from sklearn.svm import SVR
   from sklearn.preprocessing import MinMaxScaler
   from common.utils import load_data, mape
   ```

2. Muat data dari `/data/energy.csv` file ke dalam dataframe Pandas, lalu periksa datanya:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Plot semua data energi yang tersedia dari Januari 2012 hingga Desember 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![data lengkap](../../../../translated_images/id/full-data.a82ec9957e580e97.webp)

   Sekarang, mari kita buat model SVR.

### Buat set data pelatihan dan pengujian

Pisahkan pembacaan per jam berdasarkan waktu sebelum membuat jendela masukan. Latih model dengan pembacaan yang lebih awal dan uji dengan pembacaan yang lebih akhir. Mengacak pembacaan sebelum pemisahan dapat membuat model belajar dari tanggal yang masih berada di masa depan saat peramalan dilakukan. [^2]

1. Gunakan periode 1 November hingga 29 Desember 2014 untuk pelatihan. Sisihkan 48 jam terakhir, yaitu 30 dan 31 Desember, untuk pengujian: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Visualisasikan perbedaannya: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![data pelatihan dan pengujian](../../../../translated_images/id/train-test.ead0cecbfc341921.webp)



### Siapkan data untuk pelatihan

Sekarang, Anda perlu menyiapkan data untuk pelatihan dengan memfilter dan menskalakan data. Filter set data agar hanya menyertakan periode waktu dan kolom yang diperlukan, lalu lakukan penskalaan agar data dipetakan ke dalam rentang 0,1.

1. Filter set data asli agar hanya menyertakan periode waktu yang disebutkan sebelumnya untuk setiap set, serta hanya kolom yang diperlukan, yaitu 'load', dan tanggal: [^2]

   ```python
   train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
   test = energy.copy()[energy.index >= test_start_dt][['load']]
   
   print('Training data shape: ', train.shape)
   print('Test data shape: ', test.shape)
   ```

   ```output
   Training data shape:  (1416, 1)
   Test data shape:  (48, 1)
   ```
   
2. Skalakan data pelatihan agar berada dalam rentang (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Sekarang, skalakan data pengujian: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Buat data dengan langkah waktu [^1]

Untuk SVR, Anda mengubah data masukan menjadi bentuk `[batch, timesteps]`. Jadi, ubah bentuk data yang ada `train_data` dan `test_data` sehingga terdapat dimensi baru yang merujuk pada langkah waktu. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Untuk contoh ini, kita menggunakan `timesteps = 5`. Jadi, masukan ke model adalah data untuk 4 langkah waktu pertama, dan keluarannya adalah data untuk langkah waktu ke-5.

```python
timesteps=5
```

Mengonversi data pelatihan menjadi tensor 2D menggunakan pemahaman daftar bersarang:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Mengonversi data pengujian menjadi tensor 2D:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Memilih masukan dan keluaran dari data pelatihan dan pengujian:

```python
x_train, y_train = train_data_timesteps[:,:timesteps-1],train_data_timesteps[:,[timesteps-1]]
x_test, y_test = test_data_timesteps[:,:timesteps-1],test_data_timesteps[:,[timesteps-1]]

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)
```

```output
(1412, 4) (1412, 1)
(44, 4) (44, 1)
```

### Terapkan SVR [^1]

Sekarang, saatnya menerapkan SVR. Untuk membaca lebih lanjut tentang penerapan ini, Anda dapat merujuk ke [dokumentasi ini](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Untuk penerapan kita, ikuti langkah-langkah berikut:

  1. Definisikan model dengan memanggil `SVR()` dan memberikan hiperparameter model: kernel, gamma, c, dan epsilon
  2. Siapkan model untuk data pelatihan dengan memanggil `fit()` fungsi
  3. Buat prediksi dengan memanggil `predict()` fungsi

Sekarang kita membuat model SVR. Di sini kita menggunakan [kernel RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), dan menetapkan hiperparameter gamma, C, dan epsilon masing-masing ke 0,5, 10, dan 0,05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Latih model dengan data pelatihan [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Buat prediksi model [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` berisi nilai hasil pencocokan: prediksi untuk jendela yang sama dengan yang digunakan model untuk belajar. `y_test_pred` berisi 44 prakiraan terpisah untuk satu jam ke depan. Masing-masing menggunakan empat nilai sebelumnya **teramati** pemuatan, jadi ini bukan satu prakiraan untuk 44 jam.

### Evaluasi model Anda [^1]

Untuk evaluasi, pertama-tama kita akan mengembalikan skala data ke skala aslinya. Kemudian, untuk memeriksa kinerja, kita akan memplot deret waktu asli dan prediksi, serta mencetak hasil MAPE.

Kembalikan skala keluaran prediksi dan asli:

```python
# Scaling the predictions
y_train_pred = scaler.inverse_transform(y_train_pred)
y_test_pred = scaler.inverse_transform(y_test_pred)

print(len(y_train_pred), len(y_test_pred))
```

```python
# Scaling the original values
y_train = scaler.inverse_transform(y_train)
y_test = scaler.inverse_transform(y_test)

print(len(y_train), len(y_test))
```

#### Periksa kinerja model pada data pelatihan dan pengujian [^1]

Kita mengambil stempel waktu dari set data untuk ditampilkan pada sumbu x plot. Perhatikan bahwa kita menggunakan nilai pertama ```timesteps-1``` sebagai masukan untuk keluaran pertama, sehingga stempel waktu keluaran akan dimulai setelahnya.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Plot prediksi untuk data pelatihan:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![prediksi data pelatihan](../../../../translated_images/id/train-data-predict.3c4ef4e78553104f.webp)

Cetak MAPE untuk data pelatihan

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Plot prediksi untuk data pengujian

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![prediksi data pengujian](../../../../translated_images/id/test-data-predict.8afc47ee7e52874f.webp)

Cetak MAPE untuk data pengujian

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Apakah memprediksi nilai beban terbaru saja akan memberikan hasil yang sama baiknya? Untuk setiap jendela pengujian, gunakan nilai beban keempatnya untuk memprediksi nilai kelima. Bandingkan MAPE baseline ini dengan MAPE SVR pada 44 jam pengujian yang sama, menggunakan satuan beban asli.

### Periksa kinerja model pada seluruh set data [^1]

```python
# Extracting load values as numpy array
data = energy.copy().values

# Scaling
data = scaler.transform(data)

# Transforming to 2D tensor as per model input requirement
data_timesteps=np.array([[j for j in data[i:i+timesteps]] for i in range(0,len(data)-timesteps+1)])[:,:,0]
print("Tensor shape: ", data_timesteps.shape)

# Selecting inputs and outputs from data
X, Y = data_timesteps[:,:timesteps-1],data_timesteps[:,[timesteps-1]]
print("X shape: ", X.shape,"\nY shape: ", Y.shape)
```

```output
Tensor shape:  (26300, 5)
X shape:  (26300, 4) 
Y shape:  (26300, 1)
```

```python
# Make model predictions
Y_pred = model.predict(X).reshape(-1,1)

# Inverse scale and reshape
Y_pred = scaler.inverse_transform(Y_pred)
Y = scaler.inverse_transform(Y)
```

```python
plt.figure(figsize=(30,8))
plt.plot(Y, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(Y_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![prediksi data lengkap](../../../../translated_images/id/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Plot seluruh deret waktu membantu Anda menemukan periode saat model tidak menangkap perubahan beban. MAPE-nya mencakup data pelatihan, jadi gunakan skor pengujian terpisah untuk menilai seberapa baik model meramalkan jam-jam berikutnya.

---

## 🚀Tantangan

- Untuk mencoba pengaturan yang berbeda, sisihkan bagian terakhir dari periode pelatihan untuk validasi. Latih model dengan bagian yang lebih awal dan gunakan jam validasi untuk memilih gamma, C, dan epsilon. Sisihkan periode pengujian untuk pemeriksaan akhir setelah memilih pengaturan. [Pelajari lebih lanjut tentang hiperparameter ini](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Cobalah berbagai fungsi kernel untuk model dan analisis kinerjanya pada set data. Dokumen yang bermanfaat dapat ditemukan [di sini](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Coba gunakan nilai yang berbeda untuk `timesteps` agar model melihat kembali data sejauh tertentu saat membuat prediksi.

## [Kuis setelah pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Tinjauan & Belajar Mandiri

Pelajaran ini memperkenalkan penerapan SVR untuk Peramalan Deret Waktu. Untuk membaca lebih lanjut tentang SVR, Anda dapat merujuk ke [blog ini](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). [Dokumentasi tentang scikit-learn](https://scikit-learn.org/stable/modules/svm.html) memberikan penjelasan yang lebih menyeluruh tentang SVM secara umum, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) serta detail penerapan lainnya, seperti berbagai [fungsi kernel](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) yang dapat digunakan beserta parameternya.

## Tugas

[Model SVR baru](assignment.md)



## Kredit


[^1]: Teks, kode, dan keluaran di bagian ini disumbangkan oleh [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Teks, kode, dan keluaran di bagian ini diambil dari [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->