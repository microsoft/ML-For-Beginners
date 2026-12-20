# Peramalan deret waktu dengan ARIMA

Pada pelajaran sebelumnya, Anda telah mempelajari sedikit tentang peramalan deret waktu dan memuat kumpulan data yang menunjukkan fluktuasi beban listrik selama periode waktu tertentu.

[![Pengantar ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Klik gambar di atas untuk menonton video: Pengantar singkat tentang model ARIMA. Contohnya menggunakan R, tetapi konsepnya berlaku universal.

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Pengantar

Dalam pelajaran ini, Anda akan mempelajari cara khusus untuk membangun model dengan [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Model ARIMA sangat cocok untuk menyesuaikan data yang menunjukkan [ketidakstasioneran](https://wikipedia.org/wiki/Stationary_process).

## Konsep umum

Agar dapat bekerja dengan ARIMA, ada beberapa konsep yang perlu Anda ketahui:

- 🎓 **Stasioneritas**. Dalam konteks statistik, stasioneritas mengacu pada data yang distribusinya tidak berubah saat digeser dalam waktu. Dengan demikian, data nonstasioner menunjukkan fluktuasi akibat tren yang harus ditransformasikan agar dapat dianalisis. Sebagai contoh, musiman dapat menimbulkan fluktuasi dalam data dan dapat dihilangkan melalui proses 'pembedaan musiman'.

- 🎓 **[Pembedaan](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Dalam konteks statistik, pembedaan data adalah proses mentransformasikan data nonstasioner agar menjadi stasioner dengan menghilangkan trennya yang tidak konstan. "Pembedaan menghilangkan perubahan tingkat pada deret waktu, menghapus tren dan musiman, sehingga menstabilkan rata-rata deret waktu tersebut." [Makalah oleh Shixiong dkk.](https://arxiv.org/abs/1904.07632)

## ARIMA dalam konteks deret waktu

Mari kita uraikan bagian-bagian ARIMA agar lebih memahami cara kerjanya dalam memodelkan deret waktu dan membuat prediksi berdasarkan deret tersebut.

- **AR - untuk AutoRegressive (Autoregresif)**. Sesuai namanya, model autoregresif melihat ke belakang dalam waktu untuk menganalisis nilai-nilai sebelumnya dalam data dan membuat asumsi tentangnya. Nilai-nilai sebelumnya ini disebut 'lag'. Contohnya adalah data yang menunjukkan penjualan pensil bulanan. Total penjualan setiap bulan dianggap sebagai 'variabel yang berkembang' dalam kumpulan data. Model ini dibangun dengan meregresikan "variabel yang berkembang dan menjadi perhatian terhadap nilai lagnya sendiri (yaitu nilai sebelumnya) ". [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I - untuk Integrated (Terintegrasi)**. Berbeda dengan model 'ARMA' yang serupa, huruf 'I' dalam ARIMA mengacu pada aspek *[terintegrasi](https://wikipedia.org/wiki/Order_of_integration)* . Data menjadi 'terintegrasi' ketika langkah-langkah pembedaan diterapkan untuk menghilangkan ketidakstasioneran.

- **MA - untuk Moving Average (Rata-Rata Bergerak)**. Aspek [rata-rata bergerak](https://wikipedia.org/wiki/Moving-average_model) dari model ini mengacu pada variabel keluaran yang ditentukan dengan mengamati nilai lag saat ini dan sebelumnya.

Intinya: ARIMA digunakan untuk membuat model yang sedekat mungkin dengan bentuk khusus data deret waktu.

## Latihan - membangun model ARIMA

Buka folder [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) dalam pelajaran ini dan temukan berkas [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Jalankan notebook untuk memuat `statsmodels` pustaka Python; Anda akan memerlukannya untuk model ARIMA.

1. Muat pustaka yang diperlukan

1. Sekarang, muat beberapa pustaka lain yang berguna untuk memvisualisasikan data:

    ```python
    import os
    import warnings
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import datetime as dt
    import math

    from pandas.plotting import autocorrelation_plot
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.preprocessing import MinMaxScaler
    from common.utils import load_data, mape
    from IPython.display import Image

    %matplotlib inline
    pd.options.display.float_format = '{:,.2f}'.format
    np.set_printoptions(precision=2)
    warnings.filterwarnings("ignore") # specify to ignore warning messages
    ```

1. Muat data dari berkas `/data/energy.csv` ke dalam dataframe Pandas, lalu periksa datanya:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Plot seluruh data energi yang tersedia dari Januari 2012 hingga Desember 2014. Seharusnya tidak ada kejutan karena kita sudah melihat data ini di pelajaran sebelumnya:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Sekarang, mari kita bangun model!

### Buat kumpulan data pelatihan dan pengujian

Pisahkan pembacaan per jam berdasarkan waktu tanpa mengacaknya. Mulailah dengan pembacaan yang lebih awal untuk pelatihan, lalu periksa prakiraan terhadap pembacaan yang lebih baru, yang belum tersedia saat setiap prakiraan dibuat.

1. Gunakan data dari 1 November hingga 29 Desember 2014 untuk pelatihan. Sisihkan 48 jam terakhir, yaitu 30 dan 31 Desember, untuk pengujian:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Visualisasikan perbedaannya:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![data pelatihan dan pengujian](../../../../translated_images/id/train-test.8928d14e5b91fc94.webp)

### Siapkan data untuk pelatihan

Sekarang, siapkan data untuk pelatihan dengan memfilter dan menskalakan data. Filter kumpulan data agar hanya mencakup periode waktu dan kolom yang diperlukan, lalu skalakan data agar nilainya berada dalam rentang 0 hingga 1.

1. Filter kumpulan data asli agar hanya mencakup periode waktu yang disebutkan untuk setiap set, dan hanya kolom 'load' yang diperlukan beserta tanggalnya:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Anda dapat melihat bentuk datanya:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Skalakan data agar berada dalam rentang (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Visualisasikan data asli dan data yang telah diskalakan:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![asli](../../../../translated_images/id/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/id/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Setelah mengalibrasi data yang telah diskalakan, Anda dapat menskalakan data pengujian:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Terapkan ARIMA

Saatnya menerapkan ARIMA! Sekarang Anda akan menggunakan pustaka `statsmodels` yang telah Anda instal sebelumnya.

Sekarang, ikuti beberapa langkah berikut

   1. Tentukan model dengan memanggil `SARIMAX()` dan memberikan parameter model: parameter p, d, dan q, serta parameter P, D, dan Q.
   2. Siapkan model untuk data pelatihan dengan memanggil fungsi fit() .
   3. Buat prediksi dengan memanggil fungsi `forecast()` dan menentukan jumlah langkah (yang `horizon`) akan diprakirakan.

> 🎓 Untuk apa semua parameter ini? Dalam model ARIMA, ada 3 parameter yang digunakan untuk membantu memodelkan aspek utama deret waktu: musiman, tren, dan derau. Parameter tersebut adalah:

`p`: parameter yang terkait dengan aspek autoregresif model, yang mencakup nilai *masa lalu* .
`d`: parameter yang terkait dengan bagian terintegrasi model, yang memengaruhi banyaknya *pembedaan* (🎓 ingat pembedaan 👆?) yang diterapkan pada deret waktu.
`q`: parameter yang terkait dengan bagian rata-rata bergerak pada model.

> Catatan: Jika data Anda memiliki aspek musiman—seperti data ini—kita menggunakan model ARIMA musiman (SARIMA). Dalam hal ini, Anda perlu menggunakan kumpulan parameter lain: `P`, `D`, dan `Q` yang menjelaskan hubungan yang sama seperti `p`, `d`, dan `q`, tetapi berkaitan dengan komponen musiman model.

1. Mulailah dengan menentukan nilai horizon yang Anda inginkan. Mari coba 3 jam:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Memilih nilai terbaik untuk parameter model ARIMA bisa jadi menantang karena prosesnya agak subjektif dan memakan waktu. Anda dapat mempertimbangkan penggunaan fungsi `auto_arima()` dari pustaka [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Untuk saat ini, coba beberapa pilihan manual untuk menemukan model yang baik.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Tabel hasil akan dicetak.

Anda telah membangun model pertama Anda! Sekarang kita perlu menemukan cara untuk mengevaluasinya.

### Evaluasi model Anda

Ringkasan di atas menjelaskan hasil pencocokan terhadap data pelatihan. Untuk mengetahui seberapa baik model memprakirakan jam-jam berikutnya, gunakan **evaluasi berjalan maju**. Loop di bawah ini menyesuaikan model dengan 720 pembacaan per jam terbaru, lalu memprakirakan tiga jam berikutnya sebelum nilai beban untuk jam-jam tersebut diketahui.

Setelah setiap prakiraan, tambahkan hanya nilai beban baru pertama yang teramati dan buang pembacaan yang paling lama. Prakiraan berikutnya dimulai satu jam kemudian, bukan tiga jam kemudian. Dengan begitu, ukuran jendela pelatihan tetap sama, meskipun menyesuaikan ulang model pada setiap langkah membutuhkan waktu.

1. Pertama, buat satu titik data pengujian untuk setiap langkah HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | beban | beban+1 | beban+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Buat prediksi pada data pengujian menggunakan pendekatan jendela bergeser ini dalam sebuah loop dengan jumlah iterasi sebanyak panjang data pengujian:

    ```python
    %%time
    training_window = 720 # dedicate 30 days (720 hours) for training

    train_ts = train['load']
    test_ts = test_shifted

    history = [x for x in train_ts]
    history = history[(-training_window):]

    predictions = list()

    order = (2, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    for t in range(test_ts.shape[0]):
        model = SARIMAX(endog=history, order=order, seasonal_order=seasonal_order)
        model_fit = model.fit()
        yhat = model_fit.forecast(steps = HORIZON)
        predictions.append(yhat)
        obs = list(test_ts.iloc[t])
        # move the training window
        history.append(obs[0])
        history.pop(0)
        print(test_ts.index[t])
        print(t+1, ': predicted =', yhat, 'expected =', obs)
    ```

    Anda dapat menyaksikan proses pelatihannya:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Bandingkan prediksi dengan beban aktual:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Keluaran
    |     |            | stempel waktu | h   | prediksi | aktual   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Periksa akurasi model

Periksa akurasi model Anda dengan menguji galat persentase absolut rata-ratanya (MAPE) untuk semua prediksi.

> **🧮 Tunjukkan rumusnya**
>
> ![MAPE](../../../../translated_images/id/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) digunakan untuk menunjukkan akurasi prediksi sebagai rasio yang didefinisikan oleh rumus di atas. Selisih antara nilai aktual<sub>t</sub> dan nilai prediksi<sub>t</sub> dibagi dengan nilai aktual<sub>t</sub>. "Nilai absolut dalam perhitungan ini dijumlahkan untuk setiap titik waktu yang diprakirakan, lalu dibagi dengan jumlah titik yang dicocokkan, n." [wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Nyatakan persamaannya dalam kode:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Hitung MAPE untuk satu langkah:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE prakiraan satu langkah:  0.5570581332313952 %

1. Cetak MAPE prakiraan multi-langkah:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Semakin rendah MAPE, semakin baik. Sebagai tolok ukur, coba prediksi beban terakhir yang teramati untuk ketiga jam dalam setiap prakiraan. Bandingkan galatnya dengan galat model untuk jam pengujian yang sama, satu horizon prakiraan pada satu waktu.

1. Namun, seperti biasa, pengukuran akurasi semacam ini lebih mudah dipahami secara visual, jadi mari kita plot:

    ```python
    if(HORIZON == 1):
        ## Plotting single step forecast
        eval_df.plot(x='timestamp', y=['actual', 'prediction'], style=['r', 'b'], figsize=(15, 8))

    else:
        ## Plotting multi step forecast
        plot_df = eval_df[(eval_df.h=='t+1')][['timestamp', 'actual']]
        for t in range(1, HORIZON+1):
            plot_df['t+'+str(t)] = eval_df[(eval_df.h=='t+'+str(t))]['prediction'].values

        fig = plt.figure(figsize=(15, 8))
        ax = fig.add_subplot(111)
        ax.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![model deret waktu](../../../../translated_images/id/accuracy.2c47fe1bf15f44b3.webp)

Di bagian mana prakiraan mengikuti beban dengan tepat, dan di bagian mana prakiraan tidak menangkap lonjakan?

---

## 🚀Tantangan

Telusuri berbagai cara untuk menguji akurasi Model Deret Waktu. Dalam pelajaran ini kita membahas MAPE, tetapi adakah metode lain yang dapat digunakan? Cari tahu dan buat catatan tentang metode tersebut. Dokumen yang bermanfaat dapat ditemukan [di sini](https://otexts.com/fpp2/accuracy.html)

## [Kuis setelah pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Tinjauan & Belajar Mandiri

Pelajaran ini hanya membahas dasar-dasar Peramalan Deret Waktu dengan ARIMA. Luangkan waktu untuk memperdalam pengetahuan Anda dengan menggali [repositori ini](https://microsoft.github.io/forecasting/) dan berbagai jenis model di dalamnya untuk mempelajari cara lain membangun model deret waktu.

## Tugas

[Model ARIMA baru](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->