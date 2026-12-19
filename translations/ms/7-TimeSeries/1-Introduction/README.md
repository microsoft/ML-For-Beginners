# Pengenalan kepada ramalan siri masa

![Ringkasan siri masa dalam nota lakaran](../../../../translated_images/ms/ml-timeseries.fb98d25f1013fc0c.webp)

> Nota lakaran oleh [Tomomi Imura](https://www.twitter.com/girlie_mac)

Dalam pelajaran ini dan pelajaran seterusnya, anda akan mempelajari sedikit tentang ramalan siri masa, satu bahagian yang menarik dan bernilai dalam kepakaran seorang saintis ML yang kurang dikenali berbanding topik lain. Ramalan siri masa ibarat 'bola kristal': berdasarkan prestasi lampau sesuatu pemboleh ubah seperti harga, anda boleh meramalkan nilai potensinya pada masa hadapan.

[![Pengenalan kepada ramalan siri masa](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Klik imej di atas untuk menonton video tentang ramalan siri masa

## [Kuiz sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Bidang ini berguna dan menarik serta mempunyai nilai sebenar kepada perniagaan, memandangkan aplikasinya secara langsung dalam masalah penetapan harga, inventori dan rantaian bekalan. Walaupun teknik pembelajaran mendalam mula digunakan untuk mendapatkan lebih banyak cerapan bagi meramalkan prestasi masa hadapan dengan lebih baik, ramalan siri masa kekal sebagai bidang yang banyak dipengaruhi oleh teknik ML klasik.

> Kurikulum siri masa berguna daripada Penn State boleh didapati [di sini](https://online.stat.psu.edu/stat510/Lesson01)

## Pengenalan

Katakan anda menyelenggara rangkaian meter parkir pintar yang memberikan data tentang kekerapan meter digunakan dan tempoh penggunaannya dari semasa ke semasa.

> Bagaimana jika anda boleh meramalkan nilai masa hadapan meter itu berdasarkan prestasi lampaunya dan hukum penawaran dan permintaan?

Meramalkan dengan tepat masa untuk bertindak demi mencapai matlamat anda merupakan cabaran yang boleh ditangani dengan ramalan siri masa. Orang ramai tentu tidak gembira jika dikenakan bayaran lebih tinggi pada waktu sibuk ketika mereka mencari tempat letak kereta, tetapi ini merupakan cara yang pasti untuk menjana pendapatan bagi membersihkan jalan raya!

Mari kita terokai beberapa jenis algoritma siri masa dan mulakan buku nota untuk membersihkan serta menyediakan data. Data yang akan anda analisis diambil daripada pertandingan ramalan GEFCom2014. Data ini terdiri daripada nilai beban elektrik dan suhu setiap jam selama 3 tahun antara 2012 hingga 2014. Berdasarkan corak sejarah beban elektrik dan suhu, anda boleh meramalkan nilai beban elektrik pada masa hadapan.

Dalam pelajaran ini, anda akan memplot beban sejarah dan bukannya membuat ramalan. Untuk ramalan mudah bagi satu jam ke hadapan, anda boleh menggunakan beban pada jam ini sebagai ramalan bagi jam seterusnya. Ini memberikan anda garis **asas**: iaitu ramalan ringkas untuk dibandingkan dengan model.

## Beberapa takrif

Apabila menemui istilah 'siri masa', anda perlu memahami penggunaannya dalam beberapa konteks yang berbeza.

🎓 **Siri masa**

Dalam matematik, "siri masa ialah siri titik data yang diindeks (atau disenaraikan atau digrafkan) mengikut tertib masa. Lazimnya, siri masa ialah jujukan yang diambil pada titik masa berturutan dengan jarak yang sama." Contoh siri masa ialah nilai penutupan harian bagi [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Penggunaan plot siri masa dan pemodelan statistik kerap ditemui dalam pemprosesan isyarat, ramalan cuaca, ramalan gempa bumi dan bidang lain yang peristiwa berlaku serta titik data boleh diplot dari semasa ke semasa.

🎓 **Analisis siri masa**

Analisis siri masa ialah analisis data siri masa yang disebut di atas. Data siri masa boleh mempunyai bentuk yang berbeza, termasuk 'siri masa terputus' yang mengesan corak dalam perkembangan siri masa sebelum dan selepas peristiwa yang mengganggunya. Jenis analisis yang diperlukan untuk siri masa bergantung pada sifat data. Data siri masa itu sendiri boleh berbentuk jujukan nombor atau aksara.

Analisis yang akan dijalankan menggunakan pelbagai kaedah, termasuk kaedah domain frekuensi dan domain masa, linear dan bukan linear, serta banyak lagi. [Ketahui lebih lanjut](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) tentang pelbagai cara untuk menganalisis jenis data ini.

🎓 **Ramalan siri masa**

Ramalan siri masa ialah penggunaan model untuk meramalkan nilai masa hadapan berdasarkan corak yang ditunjukkan oleh data yang dikumpulkan sebelum ini. Walaupun model regresi boleh digunakan untuk meneroka data siri masa dengan indeks masa sebagai pemboleh ubah x pada plot, data sedemikian paling baik dianalisis menggunakan jenis model khusus.

Data siri masa ialah senarai pemerhatian tersusun, tidak seperti data yang boleh dianalisis melalui regresi linear. Yang paling lazim ialah ARIMA, singkatan bagi "Autoregressive Integrated Moving Average".

[Model ARIMA](https://online.stat.psu.edu/stat510/Lesson01) "mengaitkan nilai semasa sesuatu siri dengan nilai lampau dan ralat ramalan lampau." Model ini paling sesuai untuk menganalisis data domain masa, iaitu data yang disusun mengikut masa.

> Terdapat beberapa jenis model ARIMA yang boleh anda ketahui [di sini](https://people.duke.edu/~rnau/411arim.htm) dan yang akan anda pelajari sedikit dalam pelajaran seterusnya.

Dalam pelajaran seterusnya, anda akan membina model ARIMA menggunakan [Siri Masa Univariat](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), yang memfokuskan pada satu pemboleh ubah yang nilainya berubah dari semasa ke semasa. Contoh data jenis ini ialah [set data ini](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) yang merekodkan kepekatan C02 bulanan di Balai Cerap Mauna Loa:

|  CO2   | BulanTahun | Tahun  | Bulan |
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

✅ Kenal pasti pemboleh ubah yang berubah dari semasa ke semasa dalam set data ini

## Ciri data siri masa yang perlu dipertimbangkan

Apabila melihat data siri masa, anda mungkin menyedari bahawa data itu mempunyai [ciri-ciri tertentu](https://online.stat.psu.edu/stat510/Lesson01) yang perlu anda pertimbangkan dan tangani untuk memahami coraknya dengan lebih baik. Jika anda menganggap data siri masa sebagai 'isyarat' yang ingin dianalisis, ciri-ciri ini boleh dianggap sebagai 'hingar'. Anda selalunya perlu mengurangkan 'hingar' ini dengan mengimbangi sebahagian ciri tersebut menggunakan teknik statistik.

Berikut ialah beberapa konsep yang perlu anda ketahui untuk mengendalikan siri masa:

🎓 **Trend**

Trend ditakrifkan sebagai peningkatan dan penurunan yang boleh diukur dari semasa ke semasa. [Baca selanjutnya](https://machinelearningmastery.com/time-series-trends-in-python). Dalam konteks siri masa, perkara ini merujuk kepada cara menggunakan dan, jika perlu, menghapuskan trend daripada siri masa anda.

🎓 **[Kemusiman](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Kemusiman ditakrifkan sebagai turun naik berkala, seperti kesibukan semasa musim cuti yang mungkin mempengaruhi jualan. [Lihat](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) cara pelbagai jenis plot memaparkan kemusiman dalam data.

🎓 **Pencilan**

Pencilan terletak jauh daripada variasi data yang lazim.

🎓 **Kitaran jangka panjang**

Tanpa bergantung pada kemusiman, data mungkin menunjukkan kitaran jangka panjang seperti kemelesetan ekonomi yang berlanjutan lebih daripada setahun.

🎓 **Varians malar**

Dari semasa ke semasa, sesetengah data menunjukkan turun naik yang malar, seperti penggunaan tenaga pada waktu siang dan malam.

🎓 **Perubahan mendadak**

Data mungkin menunjukkan perubahan mendadak yang memerlukan analisis lanjut. Contohnya, penutupan perniagaan secara mendadak akibat COVID menyebabkan perubahan dalam data.

✅ Berikut ialah [plot siri masa contoh](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) yang menunjukkan mata wang dalam permainan yang dibelanjakan setiap hari selama beberapa tahun. Bolehkah anda mengenal pasti mana-mana ciri yang disenaraikan di atas dalam data ini?

![Perbelanjaan mata wang dalam permainan](../../../../translated_images/ms/currency.e7429812bfc8c608.webp)

## Latihan - bermula dengan data penggunaan kuasa

Mari kita cari corak dalam penggunaan kuasa lampau yang mungkin membantu kita meramalkan penggunaan pada masa hadapan.

> Data dalam contoh ini diambil daripada pertandingan ramalan GEFCom2014. Data ini terdiri daripada nilai beban elektrik dan suhu setiap jam selama 3 tahun antara 2012 hingga 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli dan Rob J. Hyndman, "Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond", International Journal of Forecasting, jil.32, no.3, hlm. 896-913, Julai-September, 2016.

1. Dalam `working` folder pelajaran ini, buka _notebook.ipynb_ fail tersebut. Mulakan dengan menambah pustaka yang akan membantu anda memuatkan dan memvisualisasikan data

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Nota, anda menggunakan fail daripada `common` folder yang disertakan, yang menyediakan persekitaran anda dan mengendalikan pemuatan turun data.

2. Seterusnya, periksa data sebagai dataframe dengan memanggil `load_data()` dan `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Anda dapat melihat bahawa terdapat dua lajur yang mewakili tarikh dan beban:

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

    ![plot tenaga](../../../../translated_images/ms/energy-plot.5fdac3f397a910bc.webp)

4. Sekarang, plot minggu pertama bulan Julai 2014 dengan memberikannya sebagai input kepada `energy` dalam `[from date]: [to date]` corak:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![julai](../../../../translated_images/ms/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

Dalam pelajaran seterusnya, anda akan mencipta model ARIMA untuk membuat beberapa ramalan.

---

## 🚀Cabaran

Senaraikan semua industri dan bidang kajian yang anda fikir akan mendapat manfaat daripada ramalan siri masa. Bolehkah anda fikirkan aplikasi teknik ini dalam bidang seni? Ekonometrik? Ekologi? Peruncitan? Industri? Kewangan? Di mana lagi?

## [Kuiz selepas pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Ulang kaji & Pembelajaran Kendiri

Walaupun kita tidak akan membincangkannya di sini, rangkaian neural kadangkala digunakan untuk menambah baik kaedah klasik bagi ramalan siri masa. Baca lebih lanjut tentangnya [dalam artikel ini](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Tugasan

[Visualisasikan beberapa siri masa lagi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->