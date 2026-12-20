# Bina model regresi menggunakan Scikit-learn: empat cara regresi

## Nota untuk Pemula

Regresi linear digunakan apabila kita ingin meramalkan **nilai berangka** (contohnya, harga rumah, suhu atau jualan).
Ia berfungsi dengan mencari garis lurus yang paling tepat mewakili hubungan antara ciri input dengan output.

Dalam pelajaran ini, kita akan menumpukan pada pemahaman konsep sebelum meneroka teknik regresi yang lebih canggih.
![Infografik regresi linear berbanding polinomial](../../../../translated_images/ms/linear-polynomial.5523c7cb6576ccab.webp)
> Infografik oleh [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Pelajaran ini tersedia dalam R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Pengenalan 

Setakat ini, anda telah meneroka maksud regresi menggunakan data sampel yang dikumpulkan daripada set data harga labu yang akan kita gunakan sepanjang pelajaran ini. Anda juga telah menggambarkannya menggunakan Matplotlib.

Kini anda bersedia untuk mendalami regresi dalam ML. Walaupun visualisasi membolehkan anda memahami data, kuasa sebenar Pembelajaran Mesin datang daripada _melatih model_. Model dilatih menggunakan data sejarah untuk menangkap kebergantungan data secara automatik, dan membolehkan anda meramalkan hasil bagi data baharu yang belum pernah dilihat oleh model.

Dalam pelajaran ini, anda akan mempelajari dengan lebih lanjut tentang dua jenis regresi: _regresi linear asas_ dan _regresi polinomial_, serta beberapa matematik yang menjadi asas teknik ini. Model tersebut akan membolehkan kita meramalkan harga labu berdasarkan data input yang berbeza. 

[![ML untuk pemula - Memahami Regresi Linear](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Klik imej di atas untuk melihat gambaran ringkas tentang regresi linear.

> Sepanjang kurikulum ini, kami mengandaikan pengetahuan matematik yang minimum dan berusaha menjadikannya mudah diakses oleh pelajar daripada bidang lain. Oleh itu, perhatikan nota, kotak info 🧮, rajah dan alat pembelajaran lain yang membantu pemahaman.

### Prasyarat

Setakat ini, anda sepatutnya sudah biasa dengan struktur data labu yang sedang kita kaji. Data itu telah dimuatkan terlebih dahulu dan dibersihkan dalam _notebook.ipynb_ fail pelajaran ini. Dalam fail tersebut, harga labu dipaparkan mengikut gantang dalam bingkai data baharu. Pastikan anda boleh menjalankan buku nota ini dalam kernel di Visual Studio Code.

### Persediaan

Sebagai peringatan, anda memuatkan data ini untuk mengajukan soalan mengenainya. 

- Bilakah waktu terbaik untuk membeli labu? 
- Berapakah harga yang boleh saya jangkakan untuk sekotak labu mini?
- Patutkah saya membelinya dalam bakul setengah gantang atau dalam kotak 1 1/9 gantang?
Mari kita terus mengkaji data ini.

Dalam pelajaran sebelumnya, anda telah mencipta bingkai data Pandas dan mengisinya dengan sebahagian daripada set data asal, dengan menstandardkan harga mengikut gantang. Namun, dengan berbuat demikian, anda hanya dapat mengumpulkan kira-kira 400 titik data dan hanya untuk bulan-bulan musim luruh. 

Lihat data yang telah dimuatkan terlebih dahulu dalam buku nota yang disertakan bersama pelajaran ini. Data telah dimuatkan terlebih dahulu dan plot serakan awal telah dilakarkan untuk menunjukkan data bulan. Mungkin kita boleh memperoleh lebih banyak butiran tentang sifat data ini dengan membersihkannya lagi.

## Garis regresi linear

Seperti yang anda pelajari dalam Pelajaran 1, matlamat latihan regresi linear adalah untuk melakarkan garis bagi:

- **Menunjukkan hubungan antara pemboleh ubah**. Menunjukkan hubungan antara pemboleh ubah
- **Membuat ramalan**. Membuat ramalan yang tepat tentang kedudukan titik data baharu berbanding garis tersebut. 
 
Lazimnya, **Regresi Kuasa Dua Terkecil** digunakan untuk melukis garis jenis ini. Istilah "Kuasa Dua Terkecil" merujuk kepada proses meminimumkan jumlah ralat dalam model kita. Bagi setiap titik data, kita mengukur jarak menegak (yang dipanggil baki) antara titik sebenar dengan garis regresi kita.  

Kita mengkuasa duakan jarak ini atas dua sebab utama:  

1. **Magnitud mengatasi Arah:** Kita mahu menganggap ralat -5 sama seperti ralat +5. Mengkuasa duakan nilai menjadikan semuanya positif.  

2. **Memberi penalti kepada pencilan:** Mengkuasa duakan nilai memberikan pemberat yang lebih besar kepada ralat yang lebih besar, lalu memaksa garis itu lebih hampir kepada titik yang jauh.  

Kemudian kita menjumlahkan semua nilai kuasa dua ini. Matlamat kita adalah mencari garis tertentu yang menghasilkan jumlah akhir paling kecil (nilai sekecil mungkin)—itulah sebabnya namanya "Kuasa Dua Terkecil".  

> **🧮 Tunjukkan matematiknya** 
> 
> Garis ini, yang dipanggil _garis padanan terbaik_ boleh dinyatakan dengan [satu persamaan](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` ialah 'pemboleh ubah penerang'. `Y` ialah 'pemboleh ubah bersandar'. Kecerunan garis itu ialah `b` dan `a` ialah pintasan-y, yang merujuk kepada nilai `Y` apabila `X = 0`. 
>
>![mengira kecerunan](../../../../translated_images/ms/slope.f3c9d5910ddbfcf9.webp)
>
> Mula-mula, kira kecerunan `b`. Infografik oleh [Jen Looper](https://twitter.com/jenlooper)
>
> Dengan kata lain, merujuk kepada soalan asal tentang data labu kita: "ramalkan harga labu bagi setiap gantang mengikut bulan", `X` merujuk kepada harga dan `Y` merujuk kepada bulan jualan. 
>
>![lengkapkan persamaan](../../../../translated_images/ms/calculation.a209813050a1ddb1.webp)
>
> Kira nilai Y. Jika anda membayar kira-kira $4, mestilah bulan April! Infografik oleh [Jen Looper](https://twitter.com/jenlooper)
>
> Matematik yang digunakan untuk mengira garis itu perlu menunjukkan kecerunan garis, yang juga bergantung pada pintasan, atau kedudukan `Y` apabila `X = 0`.
>
> Anda boleh melihat kaedah pengiraan nilai-nilai ini di [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) laman web. Kunjungi juga [kalkulator Kuasa Dua Terkecil ini](https://www.mathsisfun.com/data/least-squares-calculator.html) untuk melihat cara nilai nombor mempengaruhi garis.

## Korelasi

Satu lagi istilah yang perlu difahami ialah **Pekali Korelasi** antara pemboleh ubah X dan Y yang diberikan. Dengan menggunakan plot serakan, anda boleh menggambarkan pekali ini dengan cepat. Plot dengan titik data yang tersebar membentuk garis kemas mempunyai korelasi tinggi, tetapi plot dengan titik data yang tersebar di merata tempat antara X dan Y mempunyai korelasi rendah.

Model regresi linear yang baik ialah model yang mempunyai (hampir kepada 1 berbanding 0) Pekali Korelasi menggunakan kaedah Regresi Kuasa Dua Terkecil dengan garis regresi.

✅ Jalankan buku nota yang disertakan bersama pelajaran ini dan lihat plot serakan Bulan berbanding Harga. Berdasarkan tafsiran visual anda terhadap plot serakan itu, adakah data yang mengaitkan Bulan dengan Harga bagi jualan labu menunjukkan korelasi tinggi atau rendah? Adakah jawapannya berubah jika anda menggunakan ukuran yang lebih terperinci dan bukannya `Month`, contohnya *hari dalam setahun* (iaitu bilangan hari sejak awal tahun)?

Dalam kod di bawah, kita akan mengandaikan bahawa data telah dibersihkan dan kita memperoleh bingkai data yang dipanggil `new_pumpkins`, seperti berikut:

ID | Bulan | HariDalamTahun | Varieti | Bandar | Bungkusan | Harga Rendah | Harga Tinggi | Harga
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | JENIS PAI | BALTIMORE | 1 1/kotak 9 gantang | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | JENIS PAI | BALTIMORE | 1 1/kotak 9 gantang | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | JENIS PAI | BALTIMORE | 1 1/kotak 9 gantang | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | JENIS PAI | BALTIMORE | 1 1/kotak 9 gantang | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | JENIS PAI | BALTIMORE | 1 1/kotak 9 gantang | 15.0 | 15.0 | 13.636364

> Kod untuk membersihkan data tersedia dalam [`notebook.ipynb`](notebook.ipynb). Kami telah melakukan langkah pembersihan yang sama seperti dalam pelajaran sebelumnya dan mengira `DayOfYear` lajur menggunakan ungkapan berikut: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Kini setelah anda memahami matematik di sebalik regresi linear, mari kita cipta model Regresi untuk melihat sama ada kita boleh meramalkan bungkusan labu yang menawarkan harga labu terbaik. Seseorang yang membeli labu untuk petak labu sempena perayaan mungkin ingin mengetahui maklumat ini supaya dapat mengoptimumkan pembelian bungkusan labu untuk petak tersebut.

## Mencari Korelasi

[![ML untuk pemula - Mencari Korelasi: Kunci kepada Regresi Linear](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Klik imej di atas untuk melihat gambaran ringkas tentang korelasi.

Daripada pelajaran sebelumnya, anda mungkin telah melihat purata harga bagi bulan yang berbeza seperti berikut:

<img alt="Average price by month" src="../../../../translated_images/ms/barchart.a833ea9194346d76.webp" width="50%"/>

Ini menunjukkan bahawa mungkin terdapat korelasi, dan kita boleh cuba melatih model regresi linear untuk meramalkan hubungan antara `Month` dan `Price`, atau antara `DayOfYear` dan `Price`. Berikut ialah plot serakan yang menunjukkan hubungan yang kedua:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/ms/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Mari kita lihat sama ada terdapat korelasi menggunakan fungsi `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Nampaknya korelasinya agak kecil, iaitu -0.15 mengikut `Month` dan -0.17 mengikut `DayOfYear`, tetapi mungkin terdapat hubungan penting yang lain. Nampaknya terdapat kelompok harga berbeza yang sepadan dengan varieti labu yang berbeza. Untuk mengesahkan hipotesis ini, mari kita plot setiap kategori labu menggunakan warna yang berbeza. Dengan memberikan parameter `ax` kepada fungsi `scatter` plot, kita boleh memplot semua titik pada graf yang sama:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/ms/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Penyiasatan kita menunjukkan bahawa varieti lebih mempengaruhi harga keseluruhan berbanding tarikh jualan sebenar. Kita dapat melihatnya melalui graf bar:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/ms/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Buat masa ini, mari kita tumpukan hanya pada satu varieti labu, iaitu 'jenis pai', dan lihat kesan tarikh terhadap harga:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/ms/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Jika kita kini mengira korelasi antara `Price` dan `DayOfYear` menggunakan fungsi `corr` , kita akan mendapat nilai seperti `-0.27` —ini bermakna latihan model ramalan memang berbaloi.

> Sebelum melatih model regresi linear, penting untuk memastikan data kita bersih. Regresi linear tidak berfungsi dengan baik apabila terdapat nilai yang hilang, jadi wajar untuk membuang semua sel kosong:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Pendekatan lain ialah mengisi nilai kosong tersebut dengan nilai min daripada lajur yang sepadan.

## Regresi Linear Ringkas

[![ML untuk pemula - Regresi Linear dan Polinomial menggunakan Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Klik imej di atas untuk melihat gambaran ringkas tentang regresi linear dan polinomial.

Untuk melatih model Regresi Linear kita, kita akan menggunakan **Scikit-learn** pustaka.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Kita mulakan dengan mengasingkan nilai input (ciri) dan output yang dijangkakan (label) ke dalam tatasusunan numpy yang berasingan:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Harap maklum bahawa kita perlu melakukan `reshape` pada data input supaya pakej Regresi Linear dapat memahaminya dengan betul. Regresi Linear menjangkakan tatasusunan 2D sebagai input, dengan setiap baris tatasusunan sepadan dengan vektor ciri input. Dalam kes kita, kerana kita hanya mempunyai satu input, kita memerlukan tatasusunan berbentuk N&times;1, dengan N ialah saiz set data.

Kemudian, kita perlu membahagikan data kepada set latihan dan ujian supaya kita dapat mengesahkan model selepas melatihnya:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Akhir sekali, melatih model Regresi Linear sebenar hanya memerlukan dua baris kod. Kita mentakrifkan objek `LinearRegression` dan memadankannya dengan data kita menggunakan kaedah `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Objek `LinearRegression` selepas `fit`-an mengandungi semua pekali regresi, yang boleh diakses menggunakan `.coef_` sifat. Dalam kes kita, hanya ada satu pekali, yang sepatutnya sekitar `-0.017`. Ini bermakna harga nampaknya turun sedikit mengikut masa, tetapi tidak banyak, kira-kira 2 sen sehari. Kita juga boleh mengakses titik persilangan regresi dengan paksi Y menggunakan `lin_reg.intercept_` - nilainya akan sekitar `21` dalam kes kita, yang menunjukkan harga pada awal tahun.

Untuk melihat ketepatan model kita, kita boleh meramalkan harga pada set data ujian, kemudian mengukur sejauh mana ramalan kita menghampiri nilai yang dijangkakan. Ini boleh dilakukan menggunakan ralat punca kuasa dua min (RMSE) , iaitu punca min bagi semua beza kuasa dua antara nilai yang dijangkakan dengan nilai yang diramalkan.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Ralat kita nampaknya sekitar 2 mata, iaitu ~17%. Tidak begitu baik. Satu lagi petunjuk kualiti model ialah **pekali penentuan**, yang boleh diperoleh seperti berikut:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Jika nilainya 0, ini bermakna model tidak mengambil kira data input dan bertindak sebagai *peramal linear paling teruk*, yang sekadar nilai min bagi hasilnya. Nilai 1 bermakna kita boleh meramalkan semua output yang dijangkakan dengan sempurna. Dalam kes kita, pekalinya sekitar 0.06, iaitu agak rendah.

Kita juga boleh memplot data ujian bersama garis regresi untuk melihat dengan lebih jelas cara regresi berfungsi dalam kes kita:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/ms/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Regresi Polinomial

Satu lagi jenis Regresi Linear ialah Regresi Polinomial. Walaupun kadangkala terdapat hubungan linear antara pemboleh ubah — semakin besar isipadu labu, semakin tinggi harganya — kadangkala hubungan ini tidak dapat digambarkan sebagai satah atau garis lurus. 

✅ Berikut ialah [beberapa contoh lagi](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) data yang boleh menggunakan Regresi Polinomial

Lihat sekali lagi hubungan antara Tarikh dengan Harga. Adakah plot serakan ini semestinya patut dianalisis menggunakan garis lurus? Bukankah harga boleh berubah-ubah? Dalam kes ini, anda boleh mencuba regresi polinomial.

✅ Polinomial ialah ungkapan matematik yang mungkin terdiri daripada satu atau lebih pemboleh ubah dan pekali

Regresi polinomial menghasilkan garis melengkung agar lebih sesuai dengan data bukan linear. Dalam kes kita, jika kita memasukkan pemboleh ubah kuasa dua `DayOfYear` ke dalam data input, kita sepatutnya dapat memadankan data kita dengan lengkung parabola yang mempunyai nilai minimum pada suatu titik dalam tahun tersebut.

Scikit-learn menyertakan [API saluran paip](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) yang berguna untuk menggabungkan langkah pemprosesan data yang berbeza. Satu **saluran paip** ialah rangkaian **penganggar**. Dalam kes kita, kita akan mencipta saluran paip yang mula-mula menambahkan ciri polinomial pada model, kemudian melatih regresi:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Menggunakan `PolynomialFeatures(2)` bermakna kita akan memasukkan semua polinomial darjah kedua daripada data input. Dalam kes kita, ini hanya bermakna `DayOfYear`<sup>2</sup>, tetapi dengan dua pemboleh ubah input X dan Y, ini akan menambahkan X<sup>2</sup>, XY dan Y<sup>2</sup>. Kita juga boleh menggunakan polinomial darjah lebih tinggi jika mahu.

Saluran paip boleh digunakan dengan cara yang sama seperti objek `LinearRegression` asal, iaitu kita boleh `fit` melatih saluran paip itu, kemudian menggunakan `predict` untuk mendapatkan hasil ramalan:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Untuk memplot lengkung anggaran yang licin, kita menggunakan `np.linspace` untuk mencipta julat nilai input yang seragam, bukannya memplot terus pada data ujian yang tidak tersusun (yang akan menghasilkan garis berzigzag):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Berikut ialah graf yang menunjukkan data ujian dan lengkung anggaran:

<img alt="Polynomial regression" src="../../../../translated_images/ms/poly-results.ee587348f0f1f60b.webp" width="50%" />

Dengan menggunakan Regresi Polinomial, kita boleh memperoleh RMSE yang sedikit lebih rendah dan pekali penentuan yang lebih tinggi, tetapi perbezaannya tidak ketara. Kita perlu mengambil kira ciri-ciri lain juga!

> Anda dapat melihat bahawa harga minimum labu biasanya diperhatikan sekitar Halloween. Bagaimanakah anda dapat menjelaskannya? 

🎃 Tahniah, anda baru sahaja mencipta model yang boleh membantu meramalkan harga labu pai. Anda mungkin boleh mengulangi prosedur yang sama untuk semua jenis labu, tetapi itu akan memakan masa. Sekarang mari kita pelajari cara mengambil kira varieti labu dalam model kita!

## Ciri Kategori

Dalam dunia yang ideal, kita mahu dapat meramalkan harga bagi pelbagai varieti labu menggunakan model yang sama. Walau bagaimanapun, lajur `Variety` agak berbeza daripada lajur seperti `Month`, kerana lajur ini mengandungi nilai bukan angka. Lajur seperti ini dipanggil **kategori**.

[![Pembelajaran mesin untuk pemula - Ramalan Ciri Kategori dengan Regresi Linear](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Klik imej di atas untuk melihat gambaran ringkas tentang penggunaan ciri kategori.

Di sini anda dapat melihat bagaimana harga purata bergantung pada varieti:

<img alt="Average price by variety" src="../../../../translated_images/ms/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Untuk mengambil kira varieti, kita perlu menukarkannya kepada bentuk angka terlebih dahulu, atau **mengekodkannya** . Terdapat beberapa cara untuk melakukannya:

* Pengekodan **angka mudah** akan membina jadual pelbagai varieti, kemudian menggantikan nama varieti dengan indeks dalam jadual tersebut. Ini bukan pilihan terbaik untuk regresi linear kerana regresi linear mengambil nilai angka sebenar indeks itu dan menambahkannya pada hasil dengan mendarabkannya dengan suatu pekali. Dalam kes kita, hubungan antara nombor indeks dengan harga jelas bukan linear, walaupun kita memastikan indeks disusun mengikut cara tertentu.
* **Pengekodan one-hot** akan menggantikan lajur `Variety` dengan 4 lajur berbeza, satu bagi setiap varieti. Setiap lajur akan mengandungi `1` jika baris berkenaan ialah daripada varieti tertentu, dan `0` jika tidak. Ini bermakna terdapat empat pekali dalam regresi linear, satu bagi setiap varieti labu, yang menentukan “harga permulaan” (atau lebih tepat lagi, “harga tambahan”) bagi varieti tersebut.

Kod di bawah menunjukkan cara kita boleh melakukan pengekodan one-hot bagi varieti:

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

Untuk melatih regresi linear menggunakan varieti yang telah dikodkan secara one-hot sebagai input, kita hanya perlu memulakan `X` dan `y` data dengan betul:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Baki kodnya sama seperti kod yang kita gunakan di atas untuk melatih Regresi Linear. Jika anda mencubanya, anda akan melihat bahawa ralat kuasa dua min lebih kurang sama, tetapi pekali penentuan jauh lebih tinggi (~77%). Untuk mendapatkan ramalan yang lebih tepat lagi, kita boleh mengambil kira lebih banyak ciri kategori, serta ciri angka seperti `Month` atau `DayOfYear`. Untuk mendapatkan satu tatasusunan ciri yang besar, kita boleh menggunakan `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Di sini kita turut mengambil kira `City` dan `Package` jenis, yang memberikan RMSE 2.84 (10.5%)dan pekali penentuan 0.94!

## Menggabungkan semuanya

Untuk menghasilkan model terbaik, kita boleh menggunakan gabungan data (kategori berkod one-hot + angka) daripada contoh di atas bersama Regresi Polinomial. Berikut ialah kod lengkap untuk memudahkan anda:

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

Ini sepatutnya memberikan pekali penentuan terbaik, hampir 97%, dan RMSE=2.23 (~ralat ramalan 8%).

| Model | RMSE | Pekali penentuan |
|-------|-----|---------------|
| `DayOfYear` Linear | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinomial | 2.73 (17.0%) | 0.08 |
| `Variety` Linear | 5.24 (19.7%) | 0.77 |
| Semua ciri, Linear | 2.84 (10.5%) | 0.94 |
| Semua ciri, Polinomial | 2.23 (8.25%) | 0.97 |

🏆 Syabas! Anda telah mencipta empat model Regresi dalam satu pelajaran dan meningkatkan kualiti model kepada 97%. Dalam bahagian terakhir tentang Regresi, anda akan mempelajari Regresi Logistik untuk menentukan kategori. 

---
## 🚀 Cabaran

Uji beberapa pemboleh ubah yang berbeza dalam buku nota ini untuk melihat hubungan antara korelasi dengan ketepatan model.

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Ulasan & Pembelajaran Kendiri

Dalam pelajaran ini kita telah mempelajari Regresi Linear. Terdapat jenis Regresi penting yang lain. Baca tentang teknik Stepwise, Ridge, Lasso dan Elasticnet. Kursus yang baik untuk mempelajari lebih lanjut ialah [kursus Pembelajaran Statistik Stanford](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Tugasan 

[Bina Model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->