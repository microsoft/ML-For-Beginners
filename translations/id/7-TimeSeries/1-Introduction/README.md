# Pengantar peramalan deret waktu

![Ringkasan deret waktu dalam sketchnote](../../../../translated_images/id/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote oleh [Tomomi Imura](https://www.twitter.com/girlie_mac)

Dalam pelajaran ini dan pelajaran berikutnya, Anda akan mempelajari sedikit tentang peramalan deret waktu, bagian menarik dan berguna dari keahlian ilmuwan ML yang tidak sepopuler topik lainnya. Peramalan deret waktu ibarat “bola kristal”: berdasarkan kinerja masa lalu suatu variabel seperti harga, Anda dapat memprediksi potensi nilainya di masa depan.

[![Pengantar peramalan deret waktu](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Klik gambar di atas untuk menonton video tentang peramalan deret waktu

## [Kuis prapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Ini adalah bidang yang berguna dan menarik serta memiliki nilai nyata bagi bisnis, mengingat penerapannya secara langsung pada masalah penetapan harga, inventaris, dan rantai pasokan. Meskipun teknik deep learning mulai digunakan untuk memperoleh lebih banyak wawasan dan memprediksi kinerja masa depan dengan lebih baik, peramalan deret waktu tetap merupakan bidang yang banyak memanfaatkan teknik ML klasik.

> Kurikulum deret waktu yang bermanfaat dari Penn State dapat ditemukan [di sini](https://online.stat.psu.edu/stat510/Lesson01)

## Pengantar

Misalkan Anda mengelola serangkaian meteran parkir pintar yang menyediakan data tentang seberapa sering dan berapa lama meteran tersebut digunakan dari waktu ke waktu.

> Bagaimana jika, berdasarkan kinerja meteran di masa lalu, Anda dapat memprediksi nilainya di masa depan berdasarkan hukum penawaran dan permintaan?

Memprediksi dengan akurat kapan harus bertindak demi mencapai tujuan Anda merupakan tantangan yang dapat diatasi dengan peramalan deret waktu. Orang-orang tentu tidak senang jika dikenai biaya lebih tinggi saat jalanan ramai dan mereka sedang mencari tempat parkir, tetapi cara ini pasti dapat menghasilkan pendapatan untuk membersihkan jalanan!

Mari kita jelajahi beberapa jenis algoritme deret waktu dan mulai membuat notebook untuk membersihkan serta menyiapkan data. Data yang akan Anda analisis diambil dari kompetisi peramalan GEFCom2014. Data ini mencakup nilai beban listrik dan suhu per jam selama 3 tahun, antara 2012 dan 2014. Berdasarkan pola historis beban listrik dan suhu, Anda dapat memprediksi nilai beban listrik di masa depan.

Dalam pelajaran ini, Anda akan memplot beban historis alih-alih membuat prakiraan. Untuk prakiraan sederhana satu jam ke depan, Anda dapat menggunakan beban pada jam ini sebagai prediksi untuk jam berikutnya. Ini memberikan **acuan dasar**: prakiraan sederhana untuk dibandingkan dengan suatu model.

## Beberapa definisi

Saat menjumpai istilah “deret waktu”, Anda perlu memahami penggunaannya dalam beberapa konteks yang berbeda.

🎓 **Deret waktu**

Dalam matematika, “deret waktu adalah rangkaian titik data yang diindeks (atau dicantumkan maupun digambarkan) menurut urutan waktu. Umumnya, deret waktu adalah rangkaian yang diambil pada titik-titik waktu berturut-turut dengan jarak yang sama.” Salah satu contoh deret waktu adalah nilai penutupan harian [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Plot deret waktu dan pemodelan statistik sering digunakan dalam pemrosesan sinyal, peramalan cuaca, prediksi gempa bumi, serta bidang lain yang melibatkan peristiwa dan titik data yang dapat diplot dari waktu ke waktu.

🎓 **Analisis deret waktu**

Analisis deret waktu adalah analisis atas data deret waktu yang disebutkan di atas. Data deret waktu dapat memiliki bentuk yang berbeda, termasuk “deret waktu terputus” yang mendeteksi pola dalam evolusi deret waktu sebelum dan sesudah suatu peristiwa yang menginterupsi. Jenis analisis yang diperlukan untuk deret waktu bergantung pada sifat datanya. Data deret waktu sendiri dapat berupa rangkaian angka atau karakter.

Analisis yang dilakukan menggunakan berbagai metode, termasuk ranah frekuensi dan ranah waktu, linear dan nonlinear, serta metode lainnya. [Pelajari selengkapnya](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) tentang berbagai cara untuk menganalisis jenis data ini.

🎓 **Peramalan deret waktu**

Peramalan deret waktu adalah penggunaan model untuk memprediksi nilai masa depan berdasarkan pola yang ditunjukkan oleh data yang dikumpulkan sebelumnya. Meskipun model regresi dapat digunakan untuk menjelajahi data deret waktu dengan indeks waktu sebagai variabel x pada plot, data seperti ini paling baik dianalisis menggunakan jenis model khusus.

Data deret waktu adalah daftar pengamatan yang berurutan, berbeda dengan data yang dapat dianalisis menggunakan regresi linear. Metode yang paling umum adalah ARIMA, singkatan dari “Autoregressive Integrated Moving Average”.

[Model ARIMA](https://online.stat.psu.edu/stat510/Lesson01) “menghubungkan nilai saat ini dalam suatu deret dengan nilai-nilai masa lalu dan galat prediksi masa lalu.” Model ini paling sesuai untuk menganalisis data ranah waktu, yang datanya diurutkan berdasarkan waktu.

> Ada beberapa jenis model ARIMA yang dapat Anda pelajari [di sini](https://people.duke.edu/~rnau/411arim.htm) dan yang akan Anda bahas sekilas dalam pelajaran berikutnya.

Dalam pelajaran berikutnya, Anda akan membuat model ARIMA menggunakan [Deret Waktu Univariat](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), yang berfokus pada satu variabel yang nilainya berubah seiring waktu. Contoh data jenis ini adalah [kumpulan data ini](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) yang mencatat konsentrasi C02 bulanan di Observatorium Mauna Loa:

|  CO2   | YearMonth | Year  | Month |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Identifikasi variabel yang berubah seiring waktu dalam kumpulan data ini

## Karakteristik data deret waktu yang perlu dipertimbangkan

Saat mengamati data deret waktu, Anda mungkin menyadari bahwa data tersebut memiliki [karakteristik tertentu](https://online.stat.psu.edu/stat510/Lesson01) yang perlu diperhitungkan dan dikendalikan agar polanya lebih mudah dipahami. Jika Anda menganggap data deret waktu berpotensi memberikan “sinyal” yang ingin dianalisis, karakteristik ini dapat dianggap sebagai “derau”. Anda sering kali perlu mengurangi “derau” ini dengan mengimbangi beberapa karakteristik tersebut menggunakan teknik statistik.

Berikut beberapa konsep yang perlu Anda ketahui agar dapat bekerja dengan deret waktu:

🎓 **Tren**

Tren didefinisikan sebagai peningkatan dan penurunan yang dapat diukur dari waktu ke waktu. [Baca selengkapnya](https://machinelearningmastery.com/time-series-trends-in-python). Dalam konteks deret waktu, hal ini membahas cara menggunakan dan, jika perlu, menghilangkan tren dari deret waktu Anda.

🎓 **[Musiman](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Musiman didefinisikan sebagai fluktuasi berkala, seperti lonjakan saat hari libur yang dapat memengaruhi penjualan, misalnya. [Lihat](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) bagaimana berbagai jenis plot menampilkan pola musiman dalam data.

🎓 **Pencilan**

Pencilan berada jauh di luar varians data yang umum.

🎓 **Siklus jangka panjang**

Terlepas dari pola musiman, data mungkin menunjukkan siklus jangka panjang, seperti kemerosotan ekonomi yang berlangsung lebih dari setahun.

🎓 **Varians konstan**

Seiring waktu, sebagian data menunjukkan fluktuasi yang konstan, seperti penggunaan energi pada siang dan malam hari.

🎓 **Perubahan mendadak**

Data mungkin menunjukkan perubahan mendadak yang perlu dianalisis lebih lanjut. Misalnya, penutupan bisnis secara tiba-tiba akibat COVID menyebabkan perubahan pada data.

✅ Berikut adalah [contoh plot deret waktu](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) yang menunjukkan jumlah mata uang dalam game yang dibelanjakan setiap hari selama beberapa tahun. Dapatkah Anda mengidentifikasi karakteristik yang tercantum di atas dalam data ini?

![Pengeluaran mata uang dalam game](../../../../translated_images/id/currency.e7429812bfc8c608.webp)

## Latihan - memulai dengan data penggunaan listrik

Mari kita cari pola dalam penggunaan listrik di masa lalu yang mungkin membantu kita memprediksi penggunaan di masa depan.

> Data dalam contoh ini diambil dari kompetisi peramalan GEFCom2014. Data ini mencakup nilai beban listrik dan suhu per jam selama 3 tahun, antara 2012 dan 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli, dan Rob J. Hyndman, “Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond”, International Journal of Forecasting, vol.32, no.3, hlm. 896-913, Juli-September 2016.

1. Di dalam `working` folder pelajaran ini, buka _notebook.ipynb_ file. Mulailah dengan menambahkan pustaka yang akan membantu Anda memuat dan memvisualisasikan data

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Perhatikan, Anda menggunakan berkas dari `common` folder yang disertakan, yang menyiapkan lingkungan Anda dan menangani pengunduhan data.

2. Selanjutnya, periksa data sebagai dataframe dengan memanggil `load_data()` dan `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Anda dapat melihat bahwa ada dua kolom yang mewakili tanggal dan beban:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Sekarang, plot data dengan memanggil `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![plot energi](../../../../translated_images/id/energy-plot.5fdac3f397a910bc.webp)

4. Sekarang, plot minggu pertama bulan Juli 2014 dengan memasukkannya sebagai input ke `energy` dengan pola `[from date]: [to date]` :

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![juli](../../../../translated_images/id/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

Dalam pelajaran berikutnya, Anda akan membuat model ARIMA untuk menghasilkan beberapa prakiraan.

---

## 🚀 Tantangan

Buat daftar semua industri dan bidang kajian yang menurut Anda akan mendapat manfaat dari peramalan deret waktu. Dapatkah Anda memikirkan penerapan teknik ini dalam seni? Ekonometrika? Ekologi? Ritel? Industri? Keuangan? Bidang lainnya?

## [Kuis pascapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Tinjauan & Belajar Mandiri

Meskipun tidak akan dibahas di sini, jaringan saraf terkadang digunakan untuk meningkatkan metode klasik peramalan deret waktu. Baca selengkapnya tentangnya [di artikel ini](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Tugas

[Visualisasikan beberapa deret waktu lainnya](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->