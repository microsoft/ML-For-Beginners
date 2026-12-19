# Membangun model regresi menggunakan Scikit-learn: regresi dengan empat cara

## Catatan untuk Pemula

Regresi linear digunakan saat kita ingin memprediksi sebuah **nilai numerik** (misalnya, harga rumah, suhu, atau penjualan).
Regresi linear bekerja dengan mencari garis lurus yang paling tepat menggambarkan hubungan antara fitur masukan dan keluaran.

Dalam pelajaran ini, kita berfokus memahami konsepnya sebelum menjelajahi teknik regresi yang lebih canggih.
![Infografik regresi linear vs. polinomial](../../../../translated_images/id/linear-polynomial.5523c7cb6576ccab.webp)
> Infografik oleh [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Kuis pra-pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Pelajaran ini tersedia dalam R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Pendahuluan 

Sejauh ini, Anda telah mempelajari pengertian regresi menggunakan data sampel dari kumpulan data harga labu yang akan kita gunakan sepanjang pelajaran ini. Anda juga telah memvisualisasikannya menggunakan Matplotlib.

Sekarang Anda siap mempelajari regresi untuk ML lebih dalam. Visualisasi membantu Anda memahami data, tetapi kekuatan sesungguhnya dari Machine Learning berasal dari _melatih model_. Model dilatih menggunakan data historis untuk secara otomatis menangkap dependensi data, sehingga model dapat memprediksi hasil untuk data baru yang belum pernah dilihatnya.

Dalam pelajaran ini, Anda akan mempelajari lebih lanjut tentang dua jenis regresi: _regresi linear dasar_ dan _regresi polinomial_, beserta beberapa konsep matematika yang mendasari teknik-teknik ini. Model-model tersebut memungkinkan kita memprediksi harga labu berdasarkan berbagai data masukan. 

[![ML untuk pemula - Memahami Regresi Linear](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Klik gambar di atas untuk menonton ikhtisar singkat tentang regresi linear.

> Dalam kurikulum ini, kami mengasumsikan bahwa pengetahuan matematika Anda masih minim dan berupaya membuat materi ini mudah dipahami oleh siswa dari bidang lain. Karena itu, perhatikan catatan, sorotan 🧮, diagram, dan alat bantu belajar lainnya untuk membantu pemahaman.

### Prasyarat

Sekarang Anda seharusnya sudah mengenal struktur data labu yang sedang kita periksa. Data tersebut sudah dimuat dan dibersihkan sebelumnya dalam _notebook.ipynb_ file pelajaran ini. Dalam file tersebut, harga labu ditampilkan per bushel dalam kerangka data baru. Pastikan Anda dapat menjalankan notebook ini di kernel Visual Studio Code.

### Persiapan

Sebagai pengingat, Anda memuat data ini agar dapat mengajukan pertanyaan tentangnya. 

- Kapan waktu terbaik untuk membeli labu? 
- Berapa harga yang bisa saya perkirakan untuk satu kotak labu mini?
- Sebaiknya saya membelinya dalam keranjang setengah bushel atau kotak berkapasitas 1 1/9 bushel?
Mari kita terus menggali data ini.

Pada pelajaran sebelumnya, Anda membuat kerangka data Pandas dan mengisinya dengan sebagian dari kumpulan data asli, serta menstandarkan harga berdasarkan bushel. Namun, dengan cara itu Anda hanya dapat mengumpulkan sekitar 400 titik data, dan hanya untuk bulan-bulan musim gugur. 

Lihat data yang sudah kami muat sebelumnya dalam notebook pendamping pelajaran ini. Data tersebut sudah dimuat dan diagram sebar awal telah dibuat untuk menampilkan data bulan. Mungkin kita bisa mengetahui lebih banyak tentang karakteristik data dengan membersihkannya lebih lanjut.

## Garis regresi linear

Seperti yang Anda pelajari di Pelajaran 1, tujuan latihan regresi linear adalah membuat garis yang dapat:

- **Menunjukkan hubungan antarvariabel**. Menunjukkan hubungan antarvariabel
- **Membuat prediksi**. Membuat prediksi akurat tentang posisi titik data baru terhadap garis tersebut. 
 
Biasanya, **Regresi Kuadrat Terkecil** digunakan untuk menggambar garis seperti ini. Istilah "Kuadrat Terkecil" merujuk pada proses meminimalkan total kesalahan dalam model kita. Untuk setiap titik data, kita mengukur jarak vertikal (yang disebut residu) antara titik aktual dan garis regresi kita.  

Kita menguadratkan jarak-jarak ini karena dua alasan utama:  

1. **Besaran, bukan Arah:** Kita ingin memperlakukan kesalahan -5 sama dengan kesalahan +5. Penguadratan mengubah semua nilai menjadi positif.  

2. **Memberi Penalti pada Pencilan:** Penguadratan memberi bobot lebih besar pada kesalahan yang lebih besar, sehingga garis tetap lebih dekat dengan titik-titik yang jauh.  

Kemudian kita menjumlahkan semua nilai kuadrat ini. Tujuan kita adalah menemukan garis tertentu yang jumlah akhirnya paling kecil (nilai sekecil mungkin)—itulah sebabnya disebut "Kuadrat Terkecil".  

> **🧮 Tunjukkan matematikanya** 
> 
> Garis ini, yang disebut _garis paling sesuai_ dapat dinyatakan dengan [sebuah persamaan](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` adalah 'variabel penjelas'. `Y` adalah 'variabel dependen'. Kemiringan garis adalah `b` dan `a` adalah titik potong y, yang merujuk pada nilai `Y` ketika `X = 0`. 
>
>![hitung kemiringan](../../../../translated_images/id/slope.f3c9d5910ddbfcf9.webp)
>
> Pertama, hitung kemiringannya `b`. Infografik oleh [Jen Looper](https://twitter.com/jenlooper)
>
> Dengan kata lain, jika mengacu pada pertanyaan awal kita tentang data labu: "prediksi harga labu per bushel berdasarkan bulan", `X` akan merujuk pada harga dan `Y` akan merujuk pada bulan penjualan. 
>
>![lengkapi persamaan](../../../../translated_images/id/calculation.a209813050a1ddb1.webp)
>
> Hitung nilai Y. Jika Anda membayar sekitar $4, berarti bulannya April! Infografik oleh [Jen Looper](https://twitter.com/jenlooper)
>
> Perhitungan matematis untuk menentukan garis harus menunjukkan kemiringan garis, yang juga bergantung pada titik potong, atau posisi `Y` saat `X = 0`.
>
> Anda dapat mengamati metode perhitungan nilai-nilai ini di situs [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Kunjungi juga [kalkulator kuadrat terkecil ini](https://www.mathsisfun.com/data/least-squares-calculator.html) untuk melihat bagaimana nilai-nilai tersebut memengaruhi garis.

## Korelasi

Satu istilah lagi yang perlu dipahami adalah **Koefisien Korelasi** antara variabel X dan Y yang diberikan. Dengan diagram sebar, Anda dapat dengan cepat memvisualisasikan koefisien ini. Diagram dengan titik-titik data yang tersebar membentuk garis rapi menunjukkan korelasi tinggi, sedangkan diagram dengan titik-titik data yang tersebar di mana-mana antara X dan Y menunjukkan korelasi rendah.

Model regresi linear yang baik memiliki (nilai yang lebih dekat ke 1 daripada ke 0) Koefisien Korelasi menggunakan metode Regresi Kuadrat Terkecil dengan garis regresi.

✅ Jalankan notebook pendamping pelajaran ini dan lihat diagram sebar Bulan terhadap Harga. Menurut pengamatan Anda pada diagram sebar, apakah data yang mengaitkan Bulan dengan Harga untuk penjualan labu tampak memiliki korelasi tinggi atau rendah? Apakah hasilnya berubah jika Anda menggunakan ukuran yang lebih terperinci daripada `Month`, misalnya *hari dalam setahun* (yakni jumlah hari sejak awal tahun)?

Dalam kode di bawah ini, kita akan mengasumsikan bahwa data sudah dibersihkan dan kita telah memperoleh kerangka data bernama `new_pumpkins`, seperti berikut:

ID | Bulan | HariDalamTahun | Varietas | Kota | Kemasan | Harga Terendah | Harga Tertinggi | Harga
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | JENIS PAI | BALTIMORE | 1 1/karton 9 bushel | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | JENIS PAI | BALTIMORE | 1 1/karton 9 bushel | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | JENIS PAI | BALTIMORE | 1 1/karton 9 bushel | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | JENIS PAI | BALTIMORE | 1 1/karton 9 bushel | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | JENIS PAI | BALTIMORE | 1 1/karton 9 bushel | 15.0 | 15.0 | 13.636364

> Kode untuk membersihkan data tersedia di [`notebook.ipynb`](notebook.ipynb). Kita telah melakukan langkah pembersihan yang sama seperti pada pelajaran sebelumnya, dan menghitung `DayOfYear` kolom menggunakan ekspresi berikut: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Setelah memahami matematika di balik regresi linear, mari kita buat model regresi untuk melihat apakah kita dapat memprediksi kemasan labu mana yang memiliki harga terbaik. Seseorang yang membeli labu untuk kebun labu saat liburan mungkin memerlukan informasi ini agar dapat mengoptimalkan pembelian kemasan labu untuk kebun tersebut.

## Mencari Korelasi

[![ML untuk pemula - Mencari Korelasi: Kunci Regresi Linear](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Klik gambar di atas untuk menonton ikhtisar singkat tentang korelasi.

Dari pelajaran sebelumnya, Anda mungkin sudah melihat bahwa harga rata-rata untuk berbagai bulan tampak seperti ini:

<img alt="Average price by month" src="../../../../translated_images/id/barchart.a833ea9194346d76.webp" width="50%"/>

Ini menunjukkan bahwa mungkin terdapat korelasi, dan kita dapat mencoba melatih model regresi linear untuk memprediksi hubungan antara `Month` dan `Price`, atau antara `DayOfYear` dan `Price`. Berikut diagram sebar yang menunjukkan hubungan yang disebut terakhir:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/id/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Mari kita lihat apakah ada korelasi menggunakan fungsi `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Tampaknya korelasinya cukup kecil, -0.15 berdasarkan `Month` dan -0.17 berdasarkan `DayOfYear`, tetapi mungkin ada hubungan penting lainnya. Tampaknya ada kelompok harga yang berbeda untuk berbagai varietas labu. Untuk mengonfirmasi hipotesis ini, mari kita gambar setiap kategori labu dengan warna berbeda. Dengan meneruskan parameter `ax` ke fungsi `scatter` plot, kita dapat menggambar semua titik pada grafik yang sama:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/id/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Penyelidikan kita menunjukkan bahwa varietas lebih memengaruhi harga keseluruhan daripada tanggal penjualan. Kita dapat melihatnya melalui grafik batang:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/id/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Untuk sementara, mari kita berfokus hanya pada satu varietas labu, yaitu 'jenis pai', dan lihat pengaruh tanggal terhadap harga:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/id/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Jika sekarang kita menghitung korelasi antara `Price` dan `DayOfYear` menggunakan fungsi `corr` , hasilnya akan kurang lebih seperti ini `-0.27` —yang berarti pelatihan model prediktif masuk akal.

> Sebelum melatih model regresi linear, penting untuk memastikan data kita bersih. Regresi linear tidak bekerja dengan baik jika ada nilai yang hilang, jadi sebaiknya kita menghapus semua sel kosong:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Pendekatan lain adalah mengisi nilai-nilai kosong tersebut dengan nilai rata-rata dari kolom terkait.

## Regresi Linear Sederhana

[![ML untuk pemula - Regresi Linear dan Polinomial menggunakan Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Klik gambar di atas untuk menonton ikhtisar singkat tentang regresi linear dan polinomial.

Untuk melatih model Regresi Linear, kita akan menggunakan pustaka **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Kita mulai dengan memisahkan nilai masukan (fitur) dan keluaran yang diharapkan (label) ke dalam larik numpy yang terpisah:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Perhatikan bahwa kita harus melakukan `reshape` pada data masukan agar paket Regresi Linear dapat memahaminya dengan benar. Regresi Linear mengharapkan larik 2D sebagai masukan, dengan setiap baris larik mewakili vektor fitur masukan. Dalam kasus kita, karena hanya ada satu masukan, kita memerlukan larik dengan bentuk N&times;1, dengan N sebagai ukuran kumpulan data.

Selanjutnya, kita perlu membagi data menjadi kumpulan data pelatihan dan pengujian agar dapat memvalidasi model setelah pelatihan:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Terakhir, melatih model Regresi Linear itu sendiri hanya memerlukan dua baris kode. Kita mendefinisikan objek `LinearRegression` tersebut, lalu mencocokkannya dengan data kita menggunakan metode `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Objek `LinearRegression` setelah `fit`berisi semua koefisien regresi, yang dapat diakses menggunakan `.coef_` properti. Dalam kasus kita, hanya ada satu koefisien, yang nilainya seharusnya sekitar `-0.017`. Artinya, harga tampaknya sedikit turun seiring waktu, tetapi tidak terlalu banyak, sekitar 2 sen per hari. Kita juga dapat mengakses titik potong regresi dengan sumbu Y menggunakan `lin_reg.intercept_` — nilainya akan sekitar `21` dalam kasus kita, yang menunjukkan harga pada awal tahun.

Untuk melihat seberapa akurat model kita, kita dapat memprediksi harga pada set data pengujian, lalu mengukur seberapa dekat prediksi kita dengan nilai yang diharapkan. Ini dapat dilakukan menggunakan metrik root mean square error (RMSE) , yaitu akar dari rata-rata semua selisih kuadrat antara nilai yang diharapkan dan nilai yang diprediksi.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Kesalahan kita tampaknya sekitar 2 poin, yaitu ~17%. Tidak terlalu bagus. Indikator lain kualitas model adalah **koefisien determinasi**, yang dapat diperoleh seperti ini:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Jika nilainya 0, artinya model tidak memperhitungkan data masukan, dan berperilaku seperti *prediktor linear terburuk*, yang sekadar berupa nilai rata-rata hasil. Nilai 1 berarti kita dapat memprediksi semua keluaran yang diharapkan dengan sempurna. Dalam kasus kita, koefisiennya sekitar 0,06, yang cukup rendah.

Kita juga dapat memplot data pengujian bersama garis regresi agar lebih mudah melihat cara kerja regresi dalam kasus kita:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/id/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Regresi Polinomial

Jenis Regresi Linear lainnya adalah Regresi Polinomial. Terkadang terdapat hubungan linear antarvariabel—semakin besar volume labu, semakin tinggi harganya—tetapi terkadang hubungan ini tidak dapat digambarkan sebagai bidang atau garis lurus. 

✅ Berikut [beberapa contoh lainnya](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) data yang dapat menggunakan Regresi Polinomial

Perhatikan kembali hubungan antara Tanggal dan Harga. Apakah sebaran titik ini memang harus dianalisis dengan garis lurus? Bukankah harga bisa berfluktuasi? Dalam kasus ini, Anda dapat mencoba regresi polinomial.

✅ Polinomial adalah ekspresi matematika yang dapat terdiri dari satu atau lebih variabel dan koefisien

Regresi polinomial membuat garis melengkung agar lebih sesuai dengan data nonlinear. Dalam kasus kita, jika kita menyertakan variabel kuadrat `DayOfYear` ke dalam data masukan, kita seharusnya dapat menyesuaikan data kita dengan kurva parabola, yang akan memiliki nilai minimum pada titik tertentu sepanjang tahun.

Scikit-learn menyertakan [API pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) yang berguna untuk menggabungkan berbagai langkah pemrosesan data. Sebuah **pipeline** adalah rangkaian **estimator**. Dalam kasus kita, kita akan membuat pipeline yang pertama-tama menambahkan fitur polinomial ke model, lalu melatih regresi:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Menggunakan `PolynomialFeatures(2)` berarti kita akan menyertakan semua polinomial derajat kedua dari data masukan. Dalam kasus kita, ini hanya berarti `DayOfYear`<sup>2</sup>, tetapi jika terdapat dua variabel masukan X dan Y, ini akan menambahkan X<sup>2</sup>, XY, dan Y<sup>2</sup>. Kita juga dapat menggunakan polinomial berderajat lebih tinggi jika menginginkannya.

Pipeline dapat digunakan dengan cara yang sama seperti objek `LinearRegression` asli, yaitu kita dapat `fit` pipeline tersebut, lalu menggunakan `predict` untuk mendapatkan hasil prediksi:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Untuk memplot kurva pendekatan yang mulus, kita menggunakan `np.linspace` untuk membuat rentang nilai masukan yang seragam, alih-alih langsung memplot data pengujian yang tidak berurutan (yang akan menghasilkan garis zig-zag):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Berikut grafik yang menunjukkan data pengujian dan kurva pendekatannya:

<img alt="Polynomial regression" src="../../../../translated_images/id/poly-results.ee587348f0f1f60b.webp" width="50%" />

Dengan menggunakan Regresi Polinomial, kita dapat memperoleh RMSE yang sedikit lebih rendah dan koefisien determinasi yang lebih tinggi, tetapi peningkatannya tidak signifikan. Kita perlu memperhitungkan fitur lainnya!

> Anda dapat melihat bahwa harga labu pai paling rendah terjadi sekitar Halloween. Bagaimana Anda menjelaskannya? 

🎃 Selamat, Anda baru saja membuat model yang dapat membantu memprediksi harga labu pai. Anda mungkin dapat mengulangi prosedur yang sama untuk semua jenis labu, tetapi itu akan merepotkan. Sekarang mari pelajari cara memperhitungkan varietas labu dalam model kita!

## Fitur Kategorikal

Dalam dunia ideal, kita ingin dapat memprediksi harga berbagai varietas labu menggunakan model yang sama. Namun, kolom `Variety` agak berbeda dari kolom seperti `Month`, karena kolom ini berisi nilai nonnumerik. Kolom seperti ini disebut **kategorikal**.

[![ML untuk Pemula - Prediksi dengan Fitur Kategorikal menggunakan Regresi Linear](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Klik gambar di atas untuk melihat ikhtisar singkat tentang penggunaan fitur kategorikal.

Di sini Anda dapat melihat bagaimana harga rata-rata bergantung pada varietas:

<img alt="Average price by variety" src="../../../../translated_images/id/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Untuk memperhitungkan varietas, pertama-tama kita perlu mengubahnya ke bentuk numerik, atau **mengenkode** nya. Ada beberapa cara untuk melakukannya:

* Pengodean **numerik sederhana** akan membuat tabel berisi berbagai varietas, lalu mengganti nama varietas dengan indeks dalam tabel tersebut. Ini bukan ide terbaik untuk regresi linear, karena regresi linear menggunakan nilai numerik indeks yang sebenarnya dan menambahkannya ke hasil dengan mengalikannya dengan suatu koefisien. Dalam kasus kita, hubungan antara nomor indeks dan harga jelas tidak linear, sekalipun kita memastikan bahwa indeks diurutkan dengan cara tertentu.
* **Pengodean one-hot** akan mengganti kolom `Variety` dengan 4 kolom berbeda, satu untuk setiap varietas. Setiap kolom akan berisi `1` jika baris yang bersangkutan merupakan varietas tertentu, dan `0` jika tidak. Artinya, akan ada empat koefisien dalam regresi linear, satu untuk setiap varietas labu, yang menentukan “harga awal” (atau lebih tepatnya, “harga tambahan”) untuk varietas tersebut.

Kode di bawah ini menunjukkan cara melakukan pengodean one-hot pada varietas:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Untuk melatih regresi linear menggunakan varietas yang dikodekan dengan one-hot sebagai masukan, kita hanya perlu menginisialisasi `X` dan `y` data dengan benar:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Kode lainnya sama dengan kode yang kita gunakan di atas untuk melatih Regresi Linear. Jika Anda mencobanya, Anda akan melihat bahwa mean squared error-nya hampir sama, tetapi koefisien determinasinya jauh lebih tinggi (~77%). Untuk memperoleh prediksi yang lebih akurat lagi, kita dapat memperhitungkan lebih banyak fitur kategorikal, serta fitur numerik seperti `Month` atau `DayOfYear`. Untuk mendapatkan satu larik fitur yang besar, kita dapat menggunakan `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Di sini kita juga memperhitungkan `City` dan `Package` jenis, sehingga diperoleh RMSE 2,84 (10.5%)dan koefisien determinasi 0,94!

## Menggabungkan semuanya

Untuk membuat model terbaik, kita dapat menggunakan gabungan data (kategorikal yang dikodekan dengan one-hot + numerik) dari contoh di atas bersama Regresi Polinomial. Berikut kode lengkapnya agar mudah Anda gunakan:

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Ini seharusnya memberi kita koefisien determinasi terbaik, hampir 97%, dan RMSE=2,23 (~kesalahan prediksi 8%).

| Model | RMSE | Koefisien determinasi |
|-------|-----|---------------|
| `DayOfYear` Linear | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinomial | 2.73 (17.0%) | 0.08 |
| `Variety` Linear | 5.24 (19.7%) | 0.77 |
| Linear dengan semua fitur | 2.84 (10.5%) | 0.94 |
| Polinomial dengan semua fitur | 2.23 (8.25%) | 0.97 |

🏆 Kerja bagus! Anda membuat empat model Regresi dalam satu pelajaran dan meningkatkan kualitas model hingga 97%. Pada bagian terakhir tentang Regresi, Anda akan mempelajari Regresi Logistik untuk menentukan kategori. 

---
## 🚀Tantangan

Uji beberapa variabel berbeda di notebook ini untuk melihat hubungan antara korelasi dan akurasi model.

## [Kuis pascapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Tinjauan & Belajar Mandiri

Dalam pelajaran ini kita mempelajari Regresi Linear. Ada jenis Regresi penting lainnya. Bacalah tentang teknik Stepwise, Ridge, Lasso, dan Elasticnet. Kursus yang bagus untuk dipelajari lebih lanjut adalah [Kursus Statistical Learning Stanford](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Tugas 

[Bangun Model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->