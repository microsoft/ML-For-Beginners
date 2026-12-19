# Ramalan Siri Masa dengan Support Vector Regressor

Dalam pelajaran sebelumnya, anda telah belajar cara menggunakan model ARIMA untuk membuat ramalan siri masa. Kini, anda akan melihat model Support Vector Regressor, iaitu model regresi yang digunakan untuk meramalkan data berterusan.

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Pengenalan

Dalam pelajaran ini, anda akan mengetahui cara khusus untuk membina model dengan [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) untuk regresi, atau **SVR: Support Vector Regressor**. 

### SVR dalam konteks siri masa [^1]

Sebelum memahami kepentingan SVR dalam ramalan siri masa, berikut ialah beberapa konsep penting yang perlu anda ketahui:

- **Regresi:** Teknik pembelajaran terselia untuk meramalkan nilai berterusan daripada set input yang diberikan. Ideanya adalah untuk memadankan lengkung (atau garis) dalam ruang ciri yang mempunyai bilangan titik data maksimum. [Klik di sini](https://en.wikipedia.org/wiki/Regression_analysis) untuk mendapatkan maklumat lanjut.
- **Mesin Vektor Sokongan (SVM):** Sejenis model pembelajaran mesin terselia yang digunakan untuk pengelasan, regresi dan pengesanan pencilan. Model ini ialah hiper satah dalam ruang ciri yang bertindak sebagai sempadan dalam kes pengelasan dan sebagai garis padanan terbaik dalam kes regresi. Dalam SVM, fungsi Kernel biasanya digunakan untuk mengubah set data kepada ruang dengan bilangan dimensi yang lebih tinggi supaya data dapat dipisahkan dengan mudah. [Klik di sini](https://en.wikipedia.org/wiki/Support-vector_machine) untuk mendapatkan maklumat lanjut tentang SVM.
- **Support Vector Regressor (SVR):** Sejenis SVM untuk mencari garis padanan terbaik (yang dalam kes SVM ialah hiper satah) yang mempunyai bilangan titik data maksimum.

### Mengapa SVR? [^1]

Dalam pelajaran terakhir, anda telah belajar tentang ARIMA, iaitu kaedah linear statistik yang sangat berkesan untuk meramalkan data siri masa. Walau bagaimanapun, dalam banyak kes, data siri masa mempunyai *ketaklinearan*, yang tidak dapat dipetakan oleh model linear. Dalam kes sedemikian, keupayaan SVM untuk mengambil kira ketaklinearan dalam data bagi tugasan regresi menjadikan SVR berkesan dalam ramalan siri masa.

## Latihan - bina model SVR

Beberapa langkah pertama untuk penyediaan data adalah sama seperti dalam pelajaran sebelumnya tentang [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Buka [_/kerja_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) folder dalam pelajaran ini dan cari [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) fail.[^2]

1. Jalankan notebook dan import pustaka yang diperlukan:  [^2]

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

2. Muatkan data daripada `/data/energy.csv` fail ke dalam dataframe Pandas dan lihat datanya:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Plot semua data tenaga yang tersedia dari Januari 2012 hingga Disember 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![data penuh](../../../../translated_images/ms/full-data.a82ec9957e580e97.webp)

   Sekarang, mari bina model SVR kita.

### Cipta set data latihan dan ujian

Pisahkan bacaan setiap jam mengikut masa sebelum mencipta tetingkap input. Latih menggunakan bacaan yang lebih awal dan uji menggunakan bacaan yang lebih kemudian. Jika bacaan diacak sebelum pemisahan, model mungkin belajar daripada tarikh yang masih berada pada masa hadapan ketika ramalan sepatutnya dibuat. [^2]

1. Gunakan tempoh 1 November hingga 29 Disember 2014 untuk latihan. Simpan 48 jam terakhir, iaitu 30 dan 31 Disember, untuk ujian: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Gambarkan perbezaannya: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![data latihan dan ujian](../../../../translated_images/ms/train-test.ead0cecbfc341921.webp)



### Sediakan data untuk latihan

Kini, anda perlu menyediakan data untuk latihan dengan menapis dan menskalakan data. Tapis set data anda supaya hanya merangkumi tempoh masa dan lajur yang diperlukan, kemudian skalakan data untuk memastikan nilainya dipetakan dalam julat 0 hingga 1.

1. Tapis set data asal supaya hanya merangkumi tempoh masa yang dinyatakan di atas bagi setiap set dan lajur 'load' yang diperlukan serta tarikh: [^2]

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
   
2. Skalakan data latihan supaya berada dalam julat (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Sekarang, skalakan data ujian: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Cipta data dengan langkah masa [^1]

Bagi SVR, anda mengubah data input kepada bentuk `[batch, timesteps]`. Jadi, anda membentuk semula data sedia ada `train_data` dan `test_data` supaya terdapat dimensi baharu yang merujuk kepada langkah masa. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Dalam contoh ini, kita mengambil `timesteps = 5`. Jadi, input kepada model ialah data bagi 4 langkah masa pertama, dan outputnya ialah data bagi langkah masa ke-5.

```python
timesteps=5
```

Menukar data latihan kepada tensor 2D menggunakan pemahaman senarai bersarang:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Menukar data ujian kepada tensor 2D:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Memilih input dan output daripada data latihan dan ujian:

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

### Laksanakan SVR [^1]

Kini, tiba masanya untuk melaksanakan SVR. Untuk membaca lebih lanjut tentang pelaksanaan ini, anda boleh merujuk kepada [dokumentasi ini](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Untuk pelaksanaan kita, kita ikuti langkah-langkah berikut:

  1. Takrifkan model dengan memanggil `SVR()` dan menetapkan hiperparameter model: kernel, gamma, c dan epsilon
  2. Sediakan model untuk data latihan dengan memanggil `fit()` fungsi
  3. Buat ramalan dengan memanggil `predict()` fungsi

Sekarang kita mencipta model SVR. Di sini kita menggunakan [kernel RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel), dan menetapkan hiperparameter gamma, C dan epsilon masing-masing kepada 0.5, 10 dan 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Padankan model dengan data latihan [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Buat ramalan model [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` mengandungi nilai terpadan: ramalan bagi tetingkap yang sama yang digunakan oleh model untuk belajar. `y_test_pred` mengandungi 44 ramalan berasingan untuk satu jam ke hadapan. Setiap ramalan menggunakan empat nilai **yang diperhatikan** sebelumnya, jadi ini bukan satu ramalan untuk 44 jam.

### Nilai model anda [^1]

Untuk penilaian, mula-mula kita akan mengembalikan skala data kepada skala asal. Kemudian, untuk menyemak prestasi, kita akan memplot siri masa asal dan yang diramalkan, serta mencetak nilai MAPE.

Skalakan output yang diramalkan dan output asal:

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

#### Semak prestasi model pada data latihan dan ujian [^1]

Kita mengambil cap masa daripada set data untuk dipaparkan pada paksi x plot. Harap maklum bahawa kita menggunakan nilai pertama ```timesteps-1``` sebagai input bagi output pertama, jadi cap masa untuk output bermula selepas itu.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Plot ramalan bagi data latihan:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![ramalan data latihan](../../../../translated_images/ms/train-data-predict.3c4ef4e78553104f.webp)

Cetak MAPE bagi data latihan

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Plot ramalan bagi data ujian

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![ramalan data ujian](../../../../translated_images/ms/test-data-predict.8afc47ee7e52874f.webp)

Cetak MAPE bagi data ujian

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Adakah meramalkan nilai beban terkini sahaja memberikan hasil yang sama baik? Bagi setiap tetingkap ujian, gunakan nilai beban keempat untuk meramalkan nilai kelima. Bandingkan MAPE garis dasar ini dengan MAPE SVR untuk 44 jam ujian yang sama, menggunakan unit beban asal.

### Semak prestasi model pada set data penuh [^1]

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

![ramalan data penuh](../../../../translated_images/ms/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Plot siri penuh membantu anda mengenal pasti tempoh apabila model gagal mengesan perubahan beban. MAPE-nya merangkumi data latihan, jadi gunakan skor ujian berasingan untuk menilai sejauh mana model meramalkan jam-jam seterusnya.

---

## 🚀Cabaran

- Untuk mencuba tetapan yang berbeza, asingkan bahagian terakhir tempoh latihan untuk pengesahan. Latih menggunakan bahagian yang lebih awal dan gunakan jam pengesahan untuk memilih gamma, C dan epsilon. Simpan tempoh ujian untuk semakan akhir selepas memilih tetapan. [Ketahui lebih lanjut tentang hiperparameter ini](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Cuba gunakan fungsi kernel yang berbeza untuk model dan analisis prestasinya pada set data. Dokumen yang berguna boleh didapati [di sini](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Cuba gunakan nilai yang berbeza untuk `timesteps` model melihat semula data sebelum membuat ramalan.

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Ulang Kaji & Pembelajaran Kendiri

Pelajaran ini memperkenalkan penggunaan SVR untuk Ramalan Siri Masa. Untuk membaca lebih lanjut tentang SVR, anda boleh merujuk kepada [blog ini](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). [Dokumentasi tentang scikit-learn](https://scikit-learn.org/stable/modules/svm.html) memberikan penjelasan yang lebih menyeluruh tentang SVM secara umum, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) serta butiran pelaksanaan lain seperti pelbagai [fungsi kernel](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) yang boleh digunakan dan parameternya.

## Tugasan

[Model SVR baharu](assignment.md)



## Penghargaan


[^1]: Teks, kod dan output dalam bahagian ini disumbangkan oleh [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: Teks, kod dan output dalam bahagian ini diambil daripada [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->