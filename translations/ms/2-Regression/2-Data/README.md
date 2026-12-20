# Bina model regresi menggunakan Scikit-learn: sediakan dan visualisasikan data

![Infografik visualisasi data](../../../../translated_images/ms/data-visualization.54e56dded7c1a804.webp)

Infografik oleh [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Kuiz prakuliah](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Pelajaran ini tersedia dalam R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Pengenalan

Kini, setelah anda menyediakan alatan yang diperlukan untuk mula membina model pembelajaran mesin dengan Scikit-learn, anda bersedia untuk mula mengajukan soalan kepada data anda. Semasa anda bekerja dengan data dan menggunakan penyelesaian ML, amat penting untuk memahami cara mengajukan soalan yang tepat bagi membuka potensi set data anda dengan sewajarnya.

Dalam pelajaran ini, anda akan belajar:

- Cara menyediakan data anda untuk membina model.
- Cara menggunakan Matplotlib untuk visualisasi data.
- Cara menggunakan Seaborn untuk visualisasi data yang lebih ekspresif.

## Mengajukan soalan yang tepat kepada data anda

Soalan yang perlu anda jawab akan menentukan jenis algoritma ML yang akan anda gunakan. Kualiti jawapan yang anda peroleh pula sangat bergantung pada sifat data anda.

Lihat [data](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) yang disediakan untuk pelajaran ini. Anda boleh membuka fail .csv ini dalam VS Code. Semakan pantas menunjukkan bahawa terdapat ruang kosong serta gabungan data rentetan dan angka. Terdapat juga lajur pelik bernama 'Package', yang datanya terdiri daripada gabungan nilai 'sacks', 'bins' dan nilai lain. Sebenarnya, data ini agak berselerak.

[![ML untuk pemula - Cara Menganalisis dan Membersihkan Set Data](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Klik imej di atas untuk menonton video pendek yang menunjukkan cara menyediakan data untuk pelajaran ini.

Sebenarnya, agak jarang kita mendapat set data yang sedia sepenuhnya untuk digunakan terus bagi mencipta model ML. Dalam pelajaran ini, anda akan belajar cara menyediakan set data mentah menggunakan pustaka Python standard. Anda juga akan mempelajari pelbagai teknik untuk memvisualisasikan data.

## Kajian kes: 'pasaran labu'

Dalam folder ini, anda akan menemukan fail .csv dalam folder akar `data` yang bernama [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) yang mengandungi 1757 baris data tentang pasaran labu, dikelompokkan mengikut bandar. Data mentah ini diekstrak daripada [Laporan Standard Pasaran Terminal Tanaman Khusus](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) yang diedarkan oleh Jabatan Pertanian Amerika Syarikat.

### Menyediakan data

Data ini berada dalam domain awam. Data ini boleh dimuat turun dalam banyak fail berasingan mengikut bandar daripada laman web USDA. Untuk mengelakkan terlalu banyak fail berasingan, kami telah menggabungkan semua data bandar ke dalam satu hamparan; oleh itu, kami telah pun _menyediakan_ sedikit data tersebut. Seterusnya, mari kita lihat data ini dengan lebih dekat.

### Data labu - kesimpulan awal

Apakah yang anda perhatikan tentang data ini? Anda telah melihat bahawa terdapat gabungan rentetan, nombor, ruang kosong dan nilai pelik yang perlu anda fahami.

Apakah soalan yang boleh anda ajukan tentang data ini dengan menggunakan teknik Regresi? Bagaimana pula dengan "Ramalkan harga labu yang dijual pada bulan tertentu"? Apabila melihat semula data, terdapat beberapa perubahan yang perlu anda lakukan untuk menghasilkan struktur data yang diperlukan bagi tugasan ini.
## Latihan - analisis data labu

Mari gunakan [Pandas](https://pandas.pydata.org/), (nama ini bermaksud `Python Data Analysis`) alat yang sangat berguna untuk membentuk data, bagi menganalisis dan menyediakan data labu ini.

### Pertama, semak tarikh yang tiada

Mula-mula, anda perlu mengambil langkah untuk menyemak tarikh yang tiada:

1. Tukarkan tarikh kepada format bulan (ini ialah tarikh AS, jadi formatnya ialah `MM/DD/YYYY`).
2. Ekstrak bulan ke dalam lajur baharu.

Buka fail _notebook.ipynb_ dalam Visual Studio Code dan import hamparan ke dalam dataframe Pandas yang baharu.

1. Gunakan `head()` fungsi untuk melihat lima baris pertama.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Apakah fungsi yang akan anda gunakan untuk melihat lima baris terakhir?

1. Semak sama ada terdapat data yang tiada dalam dataframe semasa:

    ```python
    pumpkins.isnull().sum()
    ```

    Terdapat data yang tiada, tetapi mungkin hal itu tidak penting untuk tugasan ini.

1. Untuk memudahkan penggunaan dataframe anda, pilih hanya lajur yang diperlukan menggunakan `loc` fungsi yang mengekstrak sekumpulan baris daripada dataframe asal (yang dihantar sebagai parameter pertama) dan lajur (yang dihantar sebagai parameter kedua). Ungkapan `:` dalam contoh di bawah bermaksud "semua baris".

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Kedua, tentukan harga purata labu

Fikirkan cara untuk menentukan harga purata labu pada bulan tertentu. Lajur manakah yang akan anda pilih untuk tugasan ini? Petunjuk: anda memerlukan 3 lajur.

Penyelesaian: ambil purata lajur `Low Price` dan `High Price` untuk mengisi lajur Price yang baharu, dan tukarkan lajur Date supaya hanya memaparkan bulan. Mujurlah, berdasarkan semakan di atas, tiada data yang hilang bagi tarikh atau harga.

1. Untuk mengira purata, tambahkan kod berikut:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Anda boleh mencetak sebarang data yang ingin disemak menggunakan `print(month)`.

2. Sekarang, salin data yang telah ditukar ke dalam dataframe Pandas yang baharu:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Jika anda mencetak dataframe, anda akan melihat set data yang bersih dan teratur untuk membina model regresi baharu anda.

### Tetapi tunggu! Ada sesuatu yang pelik di sini

Jika anda melihat lajur `Package` labu dijual dalam pelbagai konfigurasi. Ada yang dijual dalam sukatan '1 1/9 bushel', dan ada yang dalam sukatan '1/2 bushel'; ada yang dijual sebiji, ada yang mengikut paun, dan ada juga yang dijual dalam kotak besar dengan lebar yang berbeza-beza.

> Nampaknya amat sukar untuk menimbang labu secara konsisten

Apabila meneliti data asal, menariknya, apa-apa sahaja yang `Unit of Sale` bersamaan dengan 'EACH' atau 'PER BIN' turut mempunyai jenis `Package` per inci, per tong, atau 'sebiji'. Nampaknya amat sukar untuk menimbang labu secara konsisten, jadi mari tapis data dengan memilih hanya labu yang mempunyai rentetan 'bushel' dalam lajur `Package` .

1. Tambahkan penapis di bahagian atas fail, di bawah import .csv awal:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Jika anda mencetak data sekarang, anda akan melihat bahawa hanya kira-kira 415 baris data yang mengandungi labu yang dijual mengikut bushel dipaparkan.

### Tetapi tunggu! Ada satu lagi perkara yang perlu dilakukan

Adakah anda perasan bahawa jumlah bushel berbeza-beza bagi setiap baris? Anda perlu menormalkan harga supaya harga dipaparkan mengikut bushel, jadi lakukan pengiraan untuk menyeragamkannya.

1. Tambahkan baris ini selepas blok yang mencipta dataframe new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Menurut [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), berat satu bushel bergantung pada jenis hasil tani kerana ukuran ini mengukur isi padu. "Sebagai contoh, satu bushel tomato sepatutnya seberat 56 paun... Daun dan sayur-sayuran hijau mengambil lebih banyak ruang tetapi kurang berat, jadi satu bushel bayam hanya seberat 20 paun." Semuanya agak rumit! Kita tidak perlu menukar bushel kepada paun; sebaliknya, kira harga mengikut bushel. Namun, semua kajian tentang bushel labu ini menunjukkan betapa pentingnya untuk memahami sifat data anda!

Kini, anda boleh menganalisis harga seunit berdasarkan ukuran bushelnya. Jika anda mencetak data sekali lagi, anda akan melihat bahawa data itu telah diseragamkan.

✅ Adakah anda perasan bahawa labu yang dijual dalam sukatan setengah bushel sangat mahal? Bolehkah anda fikirkan sebabnya? Petunjuk: labu kecil jauh lebih mahal daripada labu besar, mungkin kerana jumlahnya jauh lebih banyak bagi setiap bushel, memandangkan labu pai besar yang berongga menggunakan banyak ruang kosong.

## Strategi Visualisasi

Sebahagian daripada peranan saintis data ialah menunjukkan kualiti dan sifat data yang sedang mereka gunakan. Untuk berbuat demikian, mereka sering menghasilkan visualisasi yang menarik, seperti plot, graf dan carta, yang menunjukkan pelbagai aspek data. Dengan cara ini, mereka dapat menunjukkan secara visual hubungan dan jurang yang sukar ditemui dengan cara lain.

[![ML untuk pemula - Cara Memvisualisasikan Data dengan Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Klik imej di atas untuk menonton video pendek yang menunjukkan cara memvisualisasikan data untuk pelajaran ini.

Visualisasi juga boleh membantu menentukan teknik pembelajaran mesin yang paling sesuai untuk data tersebut. Contohnya, plot serakan yang kelihatan mengikuti satu garis menunjukkan bahawa data itu sesuai untuk latihan regresi linear.

Salah satu pustaka visualisasi data yang berfungsi dengan baik dalam buku nota Jupyter ialah [Matplotlib](https://matplotlib.org/) (yang juga anda lihat dalam pelajaran sebelumnya).

> Dapatkan lebih banyak pengalaman dalam visualisasi data melalui [tutorial ini](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Latihan - bereksperimen dengan Matplotlib

Cuba hasilkan beberapa plot asas untuk memaparkan dataframe baharu yang baru anda cipta. Apakah yang akan ditunjukkan oleh plot garis asas?

1. Import Matplotlib di bahagian atas fail, di bawah import Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Jalankan semula keseluruhan buku nota untuk menyegarkannya.
1. Di bahagian bawah buku nota, tambahkan sel untuk memplot data sebagai kotak:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Plot serakan yang menunjukkan hubungan antara harga dengan bulan](../../../../translated_images/ms/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Jadikannya berguna

Untuk memaparkan data yang berguna dalam carta, biasanya anda perlu mengelompokkan data dengan cara tertentu. Mari cuba hasilkan plot yang memaparkan bulan pada paksi y dan menunjukkan taburan data.

1. Tambahkan sel untuk menghasilkan carta bar berkumpulan:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Carta bar yang menunjukkan hubungan antara harga dengan bulan](../../../../translated_images/ms/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Latihan - bereksperimen dengan Seaborn

Matplotlib berkuasa, tetapi untuk menghasilkan carta yang kemas, anda mungkin perlu menulis banyak kod. [Seaborn](https://seaborn.pydata.org/) ialah pustaka yang dibina _berasaskan_ Matplotlib dan direka untuk visualisasi data statistik. Pustaka ini berfungsi secara langsung dengan dataframe Pandas, menggunakan gaya lalai yang menarik dan membolehkan anda menghasilkan plot yang bermaklumat dengan kod yang jauh lebih sedikit. Oleh sebab Seaborn memulangkan objek Matplotlib, anda masih boleh menggunakan semua yang telah anda pelajari tentang Matplotlib untuk memperhalus hasilnya.

> Jika Seaborn belum dipasang, pasangkannya dengan `pip install seaborn`.

1. Import Seaborn di bahagian atas buku nota, di bawah import yang lain. Lazimnya, pustaka ini diimport sebagai `sns`:

    ```python
    import seaborn as sns
    ```

### Plot serakan untuk menunjukkan hubungan

Sebahagian besar penerokaan data sebelum membina model ialah mencari _hubungan_ antara pemboleh ubah. Plot [serakan](https://en.wikipedia.org/wiki/Scatter_plot) ialah salah satu alat terbaik untuk tujuan ini: jika titik-titik kelihatan mengikuti satu garis, kedua-dua pemboleh ubah itu mungkin berkorelasi, yang merupakan petanda baik bahawa model regresi linear mungkin sesuai.

1. Hasilkan semula plot serakan harga mengikut bulan yang dibuat sebelum ini, kali ini menggunakan [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (plot hubungan)Seaborn, yang berfungsi secara langsung dengan lajur dataframe anda:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Plot serakan Seaborn yang menunjukkan hubungan antara harga dengan bulan](../../../../translated_images/ms/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Anda boleh menukarnya kepada plot garis dengan menghantar `kind="line"`. Seaborn turut melukis jalur berlorek yang menunjukkan selang keyakinan di sekitar garis:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Plot garis Seaborn yang menunjukkan hubungan antara harga dengan bulan](../../../../translated_images/ms/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Carta bar untuk menunjukkan taburan

Sebelum ini, anda mengumpulkan data secara manual untuk menghasilkan carta bar dengan Matplotlib. Plot [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategori) Seaborn boleh melakukan pengumpulan dan pengagregatan untuk anda. Secara lalai, `kind="bar"` plot ini menunjukkan min bagi setiap kategori bersama garis hitam yang menandakan selang keyakinan.

1. Hasilkan carta bar bagi harga purata mengikut bulan:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Carta bar Seaborn yang menunjukkan taburan harga mengikut bulan](../../../../translated_images/ms/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Peta haba untuk menunjukkan korelasi

Plot serakan membandingkan dua pemboleh ubah pada satu-satu masa. Apabila anda mempunyai beberapa lajur angka, [peta haba](https://en.wikipedia.org/wiki/Heat_map) membolehkan anda melihat kekuatan hubungan antara _setiap_ pasangan lajur sekali gus. Ini cara yang lazim untuk mengenal pasti ciri yang paling berkorelasi sebelum memilih ciri yang akan dimasukkan ke dalam model (dan jenis carta yang sama kemudiannya digunakan untuk memaparkan matriks kekeliruan dalam pengelasan).

1. Bina matriks korelasi dengan Pandas, kemudian lukiskannya menggunakan [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Pilihan `annot=True` memaparkan nilai korelasi pada setiap sel:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Peta haba Seaborn yang menunjukkan korelasi antara lajur angka](../../../../translated_images/ms/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib atau Seaborn?

Kedua-dua pustaka ini wajar diketahui:

- **Matplotlib** memberikan anda kawalan terperinci terhadap setiap unsur carta dan menjadi asas yang digunakan oleh hampir semua pustaka pemplotan Python yang lain.
- **Seaborn** menyediakan fungsi aras lebih tinggi dan tetapan lalai yang menarik untuk carta statistik, berfungsi secara langsung dengan dataframe, dan selalunya lebih pantas untuk analisis data penerokaan.

Aliran kerja yang lazim ialah menggunakan Seaborn untuk meneroka data dengan pantas, kemudian beralih kepada Matplotlib apabila anda perlu menyesuaikan butirannya.

---

## 🚀Cabaran

Terokai pelbagai jenis visualisasi yang ditawarkan oleh Matplotlib dan Seaborn. Jenis yang manakah paling sesuai untuk masalah regresi?

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Ulang kaji & Pembelajaran kendiri

Lihat pelbagai cara untuk memvisualisasikan data. Senaraikan pelbagai pustaka yang tersedia dan catat pustaka yang paling sesuai untuk jenis tugasan tertentu, contohnya visualisasi 2D berbanding visualisasi 3D. Apakah yang anda temui?

## Tugasan

[Meneroka visualisasi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->