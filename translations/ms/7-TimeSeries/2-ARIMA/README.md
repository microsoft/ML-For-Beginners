# Ramalan siri masa dengan ARIMA

Dalam pelajaran terdahulu, anda telah mempelajari sedikit tentang ramalan siri masa dan memuatkan set data yang menunjukkan turun naik beban elektrik sepanjang suatu tempoh masa.

[![Pengenalan kepada ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Klik imej di atas untuk menonton video: Pengenalan ringkas kepada model ARIMA. Contoh ini menggunakan R, tetapi konsepnya boleh digunakan secara umum.

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Pengenalan

Dalam pelajaran ini, anda akan mengetahui satu cara khusus untuk membina model menggunakan [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Model ARIMA amat sesuai untuk memadankan data yang menunjukkan [ketakpegunan](https://wikipedia.org/wiki/Stationary_process).

## Konsep umum

Untuk menggunakan ARIMA, terdapat beberapa konsep yang perlu anda ketahui:

- 🎓 **Kepegunan**. Dari sudut statistik, kepegunan merujuk kepada data yang taburannya tidak berubah apabila dialihkan mengikut masa. Oleh itu, data tak pegun menunjukkan turun naik disebabkan oleh arah aliran yang perlu ditransformasikan untuk dianalisis. Contohnya, kemusiman boleh menyebabkan turun naik dalam data dan boleh dihapuskan melalui proses 'pembezaan bermusim'.

- 🎓 **[Pembezaan](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Pembezaan data, juga dari sudut statistik, merujuk kepada proses mentransformasikan data tak pegun supaya menjadi pegun dengan menghapuskan arah aliran yang tidak malar. "Pembezaan menghapuskan perubahan pada aras siri masa, sekali gus menyingkirkan arah aliran dan kemusiman serta menstabilkan min siri masa." [Kertas kerja oleh Shixiong et al](https://arxiv.org/abs/1904.07632)

## ARIMA dalam konteks siri masa

Mari kita huraikan bahagian-bahagian ARIMA agar lebih memahami cara ia membantu kita memodelkan siri masa dan membuat ramalan mengenainya.

- **AR — untuk AutoRegressive**. Seperti yang tersirat pada namanya, model autoregresif melihat kembali ke masa lalu untuk menganalisis nilai terdahulu dalam data anda dan membuat andaian tentangnya. Nilai terdahulu ini dipanggil 'lag'. Contohnya, data yang menunjukkan jualan pensel bulanan. Jumlah jualan setiap bulan dianggap sebagai 'pemboleh ubah yang berkembang' dalam set data. Model ini dibina dengan cara "pemboleh ubah berkembang yang menjadi tumpuan diregresikan terhadap nilai lagnya sendiri yang terdahulu (iaitu nilai terdahulu) ." [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — untuk Integrated**. Berbeza dengan model 'ARMA' yang serupa, huruf 'I' dalam ARIMA merujuk kepada aspek *[bersepadu](https://wikipedia.org/wiki/Order_of_integration)* model ini. Data menjadi 'bersepadu' apabila langkah pembezaan digunakan untuk menghapuskan ketakpegunan.

- **MA — untuk Moving Average**. Aspek [purata bergerak](https://wikipedia.org/wiki/Moving-average_model) model ini merujuk kepada pemboleh ubah output yang ditentukan dengan memerhatikan nilai lag semasa dan terdahulu.

Kesimpulannya: ARIMA digunakan untuk memadankan model dengan bentuk khas data siri masa sebaik mungkin.

## Latihan — bina model ARIMA

Buka folder [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) dalam pelajaran ini dan cari fail [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Jalankan notebook untuk memuatkan pustaka `statsmodels` Python; anda memerlukannya untuk model ARIMA.

1. Muatkan pustaka yang diperlukan

1. Sekarang, muatkan beberapa lagi pustaka yang berguna untuk memplot data:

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

1. Muatkan data daripada fail `/data/energy.csv` ke dalam dataframe Pandas dan lihat kandungannya:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Plot semua data tenaga yang tersedia dari Januari 2012 hingga Disember 2014. Tiada perkara yang mengejutkan kerana kita telah melihat data ini dalam pelajaran lepas:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Sekarang, mari bina model!

### Cipta set data latihan dan ujian

Bahagikan bacaan setiap jam mengikut masa, tanpa mengacak susunannya. Mulakan dengan bacaan yang lebih awal untuk latihan, kemudian semak ramalan berbanding bacaan kemudian yang belum tersedia ketika setiap ramalan dibuat.

1. Gunakan tempoh 1 November hingga 29 Disember 2014 untuk latihan. Simpan 48 jam terakhir, iaitu 30 dan 31 Disember, untuk ujian:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Gambarkan perbezaannya:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![data latihan dan ujian](../../../../translated_images/ms/train-test.8928d14e5b91fc94.webp)

### Sediakan data untuk latihan

Sekarang, anda perlu menyediakan data untuk latihan dengan menapis dan menskalakan data anda. Tapis set data supaya hanya merangkumi tempoh masa dan lajur yang diperlukan, dan skalakan data supaya nilainya berada dalam julat 0 hingga 1.

1. Tapis set data asal supaya setiap set hanya merangkumi tempoh masa yang dinyatakan di atas dan hanya lajur 'load' yang diperlukan, serta tarikh:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Anda boleh melihat bentuk data:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Skalakan data supaya berada dalam julat (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Gambarkan data asal berbanding data yang diskalakan:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![asal](../../../../translated_images/ms/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/ms/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Sekarang setelah anda menentukur data yang diskalakan, anda boleh menskalakan data ujian:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Laksanakan ARIMA

Tiba masanya untuk melaksanakan ARIMA! Kini anda akan menggunakan pustaka `statsmodels` yang anda pasang tadi.

Sekarang, anda perlu mengikuti beberapa langkah

   1. Tentukan model dengan memanggil `SARIMAX()` dan memberikan parameter model: parameter p, d dan q, serta parameter P, D dan Q.
   2. Sediakan model untuk data latihan dengan memanggil fungsi fit() .
   3. Buat ramalan dengan memanggil fungsi `forecast()` dan menentukan bilangan langkah (yang `horizon`) hendak diramalkan.

> 🎓 Apakah kegunaan semua parameter ini? Dalam model ARIMA, terdapat 3 parameter yang digunakan untuk membantu memodelkan aspek utama siri masa: kemusiman, arah aliran dan hingar. Parameter tersebut ialah:

`p`: parameter yang berkaitan dengan aspek autoregresif model, yang menggabungkan nilai *terdahulu* .
`d`: parameter yang berkaitan dengan bahagian bersepadu model, yang mempengaruhi jumlah *pembezaan* (🎓 ingat pembezaan 👆?) yang perlu digunakan pada siri masa.
`q`: parameter yang berkaitan dengan bahagian purata bergerak model.

> Nota: Jika data anda mempunyai aspek bermusim — seperti data ini — kita menggunakan model ARIMA bermusim (SARIMA). Dalam kes itu, anda perlu menggunakan satu lagi set parameter: `P`, `D`, dan `Q` yang menerangkan perkaitan yang sama seperti `p`, `d`, dan `q`, tetapi sepadan dengan komponen bermusim model.

1. Mulakan dengan menetapkan nilai horizon pilihan anda. Mari cuba 3 jam:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Memilih nilai terbaik untuk parameter model ARIMA boleh menjadi sukar kerana prosesnya agak subjektif dan memakan masa. Anda boleh mempertimbangkan penggunaan fungsi `auto_arima()` daripada pustaka [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Buat masa ini, cuba beberapa pilihan secara manual untuk mencari model yang baik.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Jadual keputusan akan dipaparkan.

Anda telah membina model pertama anda! Sekarang kita perlu mencari cara untuk menilainya.

### Nilai model anda

Ringkasan di atas menerangkan pemadanan pada data latihan. Untuk melihat sejauh mana model meramalkan jam-jam kemudian, gunakan **penilaian langkah ke hadapan**. Gelung di bawah memadankan model dengan 720 bacaan setiap jam yang terkini dan meramalkan tiga jam seterusnya sebelum melihat nilai bebannya.

Selepas setiap ramalan, tambahkan hanya nilai beban baharu pertama yang diperhatikan dan gugurkan bacaan yang paling lama. Ramalan seterusnya bermula sejam kemudian, bukannya tiga jam kemudian. Ini mengekalkan saiz tetingkap latihan yang sama, walaupun pemadanan semula pada setiap langkah mengambil masa.

1. Mula-mula, cipta satu titik data ujian bagi setiap langkah HORIZON.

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

1. Buat ramalan pada data ujian anda menggunakan pendekatan tetingkap gelongsor ini dalam gelung yang bilangannya bersamaan dengan panjang data ujian:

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

    Anda boleh melihat proses latihan berlangsung:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Bandingkan ramalan dengan beban sebenar:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Output
    |     |            | cap masa | j   | ramalan | sebenar   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Semak ketepatan model

Semak ketepatan model anda dengan menguji ralat peratusan mutlak minnya (MAPE) bagi semua ramalan.

> **🧮 Tunjukkan pengiraannya**
>
> ![MAPE](../../../../translated_images/ms/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) digunakan untuk menunjukkan ketepatan ramalan sebagai nisbah yang ditakrifkan oleh formula di atas. Perbezaan antara nilai sebenar<sub>t</sub> dengan nilai ramalan<sub>t</sub> dibahagikan dengan nilai sebenar<sub>t</sub>. "Nilai mutlak dalam pengiraan ini dijumlahkan bagi setiap titik masa yang diramalkan dan dibahagikan dengan bilangan titik yang dipadankan, n." [wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Nyatakan persamaan dalam kod:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Kira MAPE bagi satu langkah:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE ramalan satu langkah:  0.5570581332313952 %

1. Cetak MAPE ramalan berbilang langkah:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE yang lebih rendah adalah lebih baik. Sebagai garis asas, cuba meramalkan beban terakhir yang diperhatikan bagi ketiga-tiga jam dalam setiap ramalan. Bandingkan ralatnya dengan ralat model bagi jam ujian yang sama, satu horizon ramalan pada satu masa.

1. Namun seperti biasa, ukuran ketepatan seperti ini lebih mudah dilihat secara visual, jadi mari plotkannya:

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

    ![model siri masa](../../../../translated_images/ms/accuracy.2c47fe1bf15f44b3.webp)

Di manakah ramalan menjejaki beban dengan rapat, dan di manakah ia terlepas daripada puncak?

---

## 🚀Cabaran

Teliti cara-cara menguji ketepatan Model Siri Masa. Dalam pelajaran ini kita membincangkan MAPE, tetapi adakah kaedah lain yang boleh digunakan? Kaji kaedah tersebut dan buat anotasi. Anda boleh mendapatkan dokumen yang berguna [di sini](https://otexts.com/fpp2/accuracy.html)

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Ulasan & Pembelajaran Kendiri

Pelajaran ini hanya menyentuh asas Peramalan Siri Masa dengan ARIMA. Luangkan masa untuk mendalami pengetahuan anda dengan meneroka [repositori ini](https://microsoft.github.io/forecasting/) serta pelbagai jenis modelnya untuk mempelajari cara lain membina model Siri Masa.

## Tugasan

[Model ARIMA baharu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->