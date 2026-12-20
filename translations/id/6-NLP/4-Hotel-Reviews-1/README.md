# Analisis sentimen ulasan hotel - memproses data

Di bagian ini, Anda akan menggunakan teknik dari pelajaran sebelumnya untuk melakukan analisis data eksploratif pada kumpulan data berukuran besar. Setelah memahami kegunaan berbagai kolom, Anda akan mempelajari: 

- cara menghapus kolom yang tidak diperlukan
- cara menghitung beberapa data baru berdasarkan kolom yang sudah ada
- cara menyimpan kumpulan data yang dihasilkan untuk digunakan dalam tantangan akhir

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Pendahuluan

Sejauh ini, Anda telah mempelajari bahwa data teks sangat berbeda dari data numerik. Teks yang ditulis atau diucapkan oleh manusia dapat dianalisis untuk menemukan pola dan frekuensi, sentimen, serta makna. Pelajaran ini akan membawa Anda ke kumpulan data nyata dengan tantangan nyata: **[Data 515 Ribu Ulasan Hotel di Eropa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** dan menggunakan lisensi [CC0: Domain Publik](https://creativecommons.org/publicdomain/zero/1.0/). Data ini dikumpulkan dari sumber publik di Booking.com. Pembuat kumpulan data ini adalah Jiashen Liu.

### Persiapan

Yang Anda perlukan:

* Kemampuan menjalankan notebook .ipynb menggunakan Python 3
* pandas
* NLTK, [yang perlu Anda instal secara lokal](https://www.nltk.org/install.html)
* Kumpulan data yang tersedia di Kaggle [Data 515 Ribu Ulasan Hotel di Eropa](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Ukurannya sekitar 230 MB setelah diekstrak. Unduh ke folder akar `/data` yang terkait dengan pelajaran NLP ini.

## Analisis data eksploratif

Tantangan ini berasumsi bahwa Anda sedang membangun bot rekomendasi hotel menggunakan analisis sentimen dan skor ulasan tamu. Kumpulan data yang akan Anda gunakan mencakup ulasan untuk 1493 hotel berbeda di 6 kota. 

Dengan menggunakan Python, kumpulan data ulasan hotel, dan analisis sentimen NLTK, Anda dapat mencari tahu:

* Kata dan frasa apa yang paling sering digunakan dalam ulasan?
* Apakah *tag* resmi yang menjelaskan hotel berkorelasi dengan skor ulasan (misalnya, apakah ulasan untuk hotel tertentu yang lebih negatif berasal dari tamu  *Keluarga dengan anak kecil* dibandingkan dengan *Pelancong solo*, yang mungkin menunjukkan bahwa hotel tersebut lebih cocok untuk *Pelancong solo*?)
* Apakah skor sentimen NLTK "sesuai" dengan skor numerik dari pengulas hotel?

#### Kumpulan data

Mari kita jelajahi kumpulan data yang telah Anda unduh dan simpan secara lokal. Buka file tersebut di editor seperti VS Code atau bahkan Excel.

Header dalam kumpulan data tersebut adalah:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Berikut kolom-kolom tersebut dikelompokkan agar lebih mudah diperiksa: 
##### Kolom hotel

* `Hotel_Name`, `Hotel_Address`, `lat` (garis lintang), `lng` (garis bujur)
  * Dengan menggunakan *lat* dan *lng* Anda dapat membuat peta dengan Python yang menampilkan lokasi hotel (mungkin dengan kode warna untuk ulasan negatif dan positif)
  * Hotel_Address tampaknya tidak terlalu berguna bagi kita, dan mungkin akan diganti dengan negara agar lebih mudah diurutkan dan dicari

**Kolom metaulasan hotel**

* `Average_Score`
  * Menurut pembuat kumpulan data, kolom ini berisi *Skor Rata-Rata hotel, dihitung berdasarkan komentar terbaru dalam satu tahun terakhir*. Cara menghitung skor ini tampaknya tidak lazim, tetapi inilah data yang dikumpulkan, jadi untuk saat ini kita dapat menerimanya apa adanya. 
  
  ✅ Berdasarkan kolom lain dalam data ini, apakah Anda dapat memikirkan cara lain untuk menghitung skor rata-rata?

* `Total_Number_of_Reviews`
  * Jumlah total ulasan yang diterima hotel ini—tidak jelas (tanpa menulis kode) apakah ini merujuk pada ulasan dalam kumpulan data.
* `Additional_Number_of_Scoring`
  * Artinya, skor ulasan diberikan, tetapi pengulas tidak menulis ulasan positif maupun negatif

**Kolom ulasan**

- `Reviewer_Score`
  - Ini adalah nilai numerik dengan paling banyak satu angka desimal, antara nilai minimum dan maksimum 2.5 dan 10
  - Tidak dijelaskan mengapa 2.5 merupakan skor terendah yang mungkin
- `Negative_Review`
  - Jika pengulas tidak menulis apa pun, kolom ini akan berisi "**Tidak Ada yang Negatif**"
  - Perhatikan bahwa pengulas mungkin menulis ulasan positif di kolom ulasan negatif (misalnya, "tidak ada hal buruk tentang hotel ini")
- `Review_Total_Negative_Word_Counts`
  - Jumlah kata negatif yang lebih tinggi menunjukkan skor yang lebih rendah (tanpa memeriksa sentimennya)
- `Positive_Review`
  - Jika pengulas tidak menulis apa pun, kolom ini akan berisi "**Tidak Ada yang Positif**"
  - Perhatikan bahwa pengulas mungkin menulis ulasan negatif di kolom ulasan positif (misalnya, "tidak ada hal baik sama sekali tentang hotel ini")
- `Review_Total_Positive_Word_Counts`
  - Jumlah kata positif yang lebih tinggi menunjukkan skor yang lebih tinggi (tanpa memeriksa sentimennya)
- `Review_Date` dan `days_since_review`
  - Ukuran kebaruan atau kedaluwarsaan ulasan mungkin dapat diterapkan (ulasan lama mungkin tidak seakurat ulasan baru karena manajemen hotel telah berubah, renovasi telah dilakukan, atau kolam renang telah ditambahkan, dan sebagainya.)
- `Tags`
  - Ini adalah deskripsi singkat yang dapat dipilih pengulas untuk menjelaskan jenis tamu mereka (misalnya, pelancong solo atau keluarga), jenis kamar yang ditempati, lama menginap, dan cara ulasan dikirimkan. 
  - Sayangnya, penggunaan tag ini bermasalah. Lihat bagian di bawah yang membahas kegunaannya

**Kolom pengulas**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Ini mungkin menjadi faktor dalam model rekomendasi. Misalnya, jika Anda dapat mengetahui bahwa pengulas yang lebih produktif dan telah menulis ratusan ulasan cenderung memberikan ulasan negatif daripada positif. Namun, identitas pengulas setiap ulasan tidak ditandai dengan kode unik sehingga tidak dapat ditautkan ke kumpulan ulasan tertentu. Ada 30 pengulas yang menulis 100 ulasan atau lebih, tetapi sulit melihat bagaimana hal ini dapat membantu model rekomendasi.
- `Reviewer_Nationality`
  - Sebagian orang mungkin menganggap bahwa kewarganegaraan tertentu cenderung memberikan ulasan positif atau negatif karena kecenderungan nasional. Berhati-hatilah agar pandangan anekdotal seperti ini tidak terbawa ke dalam model Anda. Ini adalah stereotip nasional (dan terkadang rasial) , padahal setiap pengulas adalah individu yang menulis ulasan berdasarkan pengalaman mereka. Pengalaman itu mungkin dipengaruhi oleh banyak hal, seperti pengalaman menginap sebelumnya, jarak perjalanan, dan watak pribadi mereka. Sulit untuk membenarkan anggapan bahwa kewarganegaraan mereka menjadi alasan pemberian skor ulasan.

##### Contoh

| Skor Rata-Rata | Jumlah Total Ulasan | Skor Pengulas | Ulasan <br />Negatif                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Ulasan Positif                 | Tag                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Saat ini tempat ini bukan hotel, melainkan lokasi konstruksi. Sejak pagi buta hingga sepanjang hari, saya diteror oleh kebisingan pembangunan yang tidak dapat diterima saat sedang beristirahat setelah perjalanan panjang dan bekerja di kamar. Orang-orang bekerja sepanjang hari, misalnya menggunakan bor beton di kamar sebelah. Saya meminta pindah kamar, tetapi tidak ada kamar yang tenang. Lebih buruk lagi, saya ditagih berlebihan. Saya check-out pada malam hari karena harus berangkat dengan penerbangan sangat pagi, dan menerima tagihan yang sesuai. Sehari kemudian, hotel melakukan tagihan lain tanpa persetujuan saya, melebihi harga yang dipesan. Tempat ini mengerikan. Jangan menyiksa diri dengan memesan kamar di sini | Tidak ada. Tempat mengerikan. Jauhi tempat ini | Perjalanan bisnis                                Pasangan Kamar Double Standar  Menginap 2 malam |

Seperti yang Anda lihat, tamu ini tidak menikmati masa inapnya di hotel tersebut. Hotel ini memiliki skor rata-rata yang baik, yaitu 7.8, dan 1945 ulasan, tetapi pengulas ini memberinya skor 2.5 dan menulis 115 kata tentang betapa buruknya masa inap mereka. Jika mereka tidak menulis apa pun di kolom Positive_Review ulasan positif, Anda mungkin menyimpulkan bahwa tidak ada hal positif, tetapi ternyata mereka menulis 7 kata peringatan. Jika kita hanya menghitung kata, bukan makna atau sentimennya, kita mungkin memperoleh gambaran yang menyimpang tentang maksud pengulas. Anehnya, skor 2.5 mereka membingungkan karena jika pengalaman menginap di hotel itu begitu buruk, mengapa tetap memberinya poin? Jika menyelidiki kumpulan data ini dengan saksama, Anda akan melihat bahwa skor terendah yang mungkin adalah 2.5, bukan 0. Skor tertinggi yang mungkin adalah 10.

##### Tag

Seperti yang disebutkan di atas, sekilas gagasan untuk menggunakan `Tags` guna mengategorikan data tampak masuk akal. Sayangnya, tag ini tidak distandardisasi. Artinya, pada hotel tertentu, pilihannya mungkin berupa *Kamar Single*, *Kamar Twin*, dan *Kamar Double*, tetapi di hotel berikutnya, pilihannya adalah *Kamar Single Deluxe*, *Kamar Queen Klasik*, dan *Kamar King Eksekutif*. Mungkin saja ini adalah hal yang sama, tetapi variasinya sangat banyak sehingga pilihannya menjadi:

1. Mencoba mengubah semua istilah menjadi satu standar, yang sangat sulit karena tidak jelas bagaimana konversi harus dilakukan untuk setiap kasus (misalnya, *Kamar single klasik* dipetakan ke *Kamar Single* tetapi *Kamar Queen Superior dengan Taman Halaman atau Pemandangan Kota* jauh lebih sulit dipetakan)

1. Kita dapat menggunakan pendekatan NLP dan mengukur frekuensi istilah tertentu seperti *Solo*, *Pelancong Bisnis*, atau *Keluarga dengan anak kecil* yang terkait dengan setiap hotel, lalu menjadikannya faktor dalam rekomendasi  

Tag biasanya (tetapi tidak selalu) berupa satu kolom yang berisi daftar 5 hingga 6 nilai dipisahkan koma dan sesuai dengan *Jenis perjalanan*, *Jenis tamu*, *Jenis kamar*, *Jumlah malam*, dan *Jenis perangkat yang digunakan untuk mengirim ulasan*. Namun, karena sebagian pengulas tidak mengisi setiap kolom (mereka mungkin membiarkan salah satunya kosong), nilai-nilainya tidak selalu dalam urutan yang sama.

Sebagai contoh, lihat *Jenis rombongan*. Ada 1025 kemungkinan unik dalam kolom `Tags` , dan sayangnya hanya beberapa di antaranya yang merujuk pada rombongan (sebagian lainnya merujuk pada jenis kamar, dan sebagainya). Jika Anda hanya menyaring tag yang menyebut keluarga, hasilnya memuat banyak hasil berjenis *Kamar keluarga* . Jika Anda menyertakan istilah *dengan*, yaitu menghitung nilai *Keluarga dengan* , hasilnya lebih baik. Lebih dari 80.000 dari 515.000 hasil memuat frasa "Keluarga dengan anak kecil" atau "Keluarga dengan anak yang lebih besar".

Artinya, kolom tag tidak sepenuhnya tidak berguna bagi kita, tetapi perlu upaya agar kolom ini bermanfaat.

##### Skor rata-rata hotel

Ada sejumlah kejanggalan atau ketidaksesuaian dalam kumpulan data ini yang tidak dapat saya pahami. Namun, hal-hal tersebut ditampilkan di sini agar Anda mengetahuinya saat membuat model. Jika Anda berhasil mengetahuinya, beri tahu kami di bagian diskusi!

Kumpulan data ini memiliki kolom berikut yang berkaitan dengan skor rata-rata dan jumlah ulasan: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Hotel dengan ulasan terbanyak dalam kumpulan data ini adalah *Britannia International Hotel Canary Wharf* dengan 4789 ulasan dari total 515.000. Namun, jika kita melihat nilai `Total_Number_of_Reviews` untuk hotel ini, nilainya 9086. Anda mungkin menyimpulkan bahwa ada banyak skor tanpa ulasan, jadi mungkin kita perlu menambahkan nilai kolom `Additional_Number_of_Scoring` . Nilai itu adalah 2682, dan jika ditambahkan ke 4789 hasilnya 7,471, yang masih kurang 1615 dari jumlah `Total_Number_of_Reviews`. 

Jika Anda melihat kolom `Average_Score` , Anda mungkin menyimpulkan bahwa ini adalah rata-rata ulasan dalam kumpulan data, tetapi deskripsi dari Kaggle menyebutkan "*Skor Rata-Rata hotel, dihitung berdasarkan komentar terbaru dalam satu tahun terakhir*". Itu tampaknya tidak terlalu berguna, tetapi kita dapat menghitung rata-rata sendiri berdasarkan skor ulasan dalam kumpulan data. Dengan menggunakan hotel yang sama sebagai contoh, skor rata-rata hotel tercatat 7.1, sedangkan skor hasil perhitungan (rata-rata skor pengulas *dalam* kumpulan data) adalah 6.8. Nilai ini mendekati, tetapi tidak sama, dan kita hanya dapat menduga bahwa skor yang diberikan dalam `Additional_Number_of_Scoring` ulasan menaikkan rata-rata menjadi 7.1. Sayangnya, tanpa cara untuk menguji atau membuktikan dugaan tersebut, sulit untuk menggunakan atau memercayai `Average_Score`, `Additional_Number_of_Scoring` dan `Total_Number_of_Reviews` jika nilainya didasarkan pada, atau merujuk ke, data yang tidak kita miliki.

Untuk memperumit keadaan, hotel dengan jumlah ulasan terbanyak kedua memiliki skor rata-rata hasil perhitungan 8.12, sedangkan skor dalam kumpulan data `Average_Score` adalah 8.1. Apakah skor yang benar ini hanya kebetulan, atau hotel pertama yang memiliki ketidaksesuaian? 

Dengan kemungkinan bahwa hotel-hotel ini merupakan pencilan, dan mungkin sebagian besar nilainya cocok (tetapi ada beberapa yang tidak cocok karena suatu alasan) selanjutnya kita akan menulis program singkat untuk menjelajahi nilai dalam kumpulan data dan menentukan penggunaan yang tepat (atau tidak digunakannya) nilai-nilai tersebut.

> 🚨 Catatan peringatan
>
> Saat bekerja dengan himpunan data ini, Anda akan menulis kode yang menghitung sesuatu dari teks tanpa perlu membaca atau menganalisis teks itu sendiri. Inilah inti NLP: menafsirkan makna atau sentimen tanpa perlu meminta manusia melakukannya. Namun, ada kemungkinan Anda akan membaca beberapa ulasan negatif. Saya menyarankan agar Anda tidak melakukannya, karena Anda tidak perlu membacanya. Beberapa ulasan konyol atau merupakan ulasan negatif tentang hotel yang tidak relevan, seperti “Cuacanya kurang bagus”, sesuatu yang berada di luar kendali hotel, atau bahkan siapa pun. Namun, beberapa ulasan juga memiliki sisi gelap. Terkadang ulasan negatif mengandung rasisme, seksisme, atau diskriminasi usia. Hal ini disayangkan, tetapi memang sudah bisa diperkirakan pada himpunan data yang diambil dari situs web publik. Beberapa pengulas menulis ulasan yang mungkin Anda anggap tidak pantas, membuat tidak nyaman, atau menyedihkan. Sebaiknya biarkan kode mengukur sentimennya daripada membacanya sendiri lalu merasa terganggu. Meski demikian, hanya sebagian kecil yang menulis hal-hal seperti itu, tetapi mereka tetap ada. 

## Latihan - Eksplorasi data
### Muat data

Cukup mengamati data secara visual; sekarang Anda akan menulis beberapa kode dan mendapatkan beberapa jawaban! Bagian ini menggunakan pustaka pandas. Tugas pertama Anda adalah memastikan bahwa Anda dapat memuat dan membaca data CSV. Pustaka pandas memiliki pemuat CSV yang cepat, dan hasilnya ditempatkan dalam dataframe, seperti pada pelajaran sebelumnya. CSV yang kita muat memiliki lebih dari setengah juta baris, tetapi hanya 17 kolom. Pandas memberi Anda banyak cara ampuh untuk berinteraksi dengan dataframe, termasuk kemampuan untuk melakukan operasi pada setiap baris. 

Mulai bagian ini hingga akhir pelajaran, akan ada cuplikan kode, beberapa penjelasan tentang kode, dan pembahasan tentang makna hasilnya. Gunakan _notebook.ipynb_ yang disertakan untuk kode Anda.

Mari kita mulai dengan memuat file data yang akan Anda gunakan:

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

Setelah data dimuat, kita dapat melakukan beberapa operasi terhadapnya. Simpan kode ini di bagian atas program Anda untuk bagian berikutnya.

## Jelajahi data

Dalam kasus ini, data sudah *bersih*, artinya data siap digunakan dan tidak memiliki karakter dalam bahasa lain yang dapat mengganggu algoritme yang mengharapkan karakter bahasa Inggris saja. 

✅ Anda mungkin harus bekerja dengan data yang memerlukan pemrosesan awal untuk memformatnya sebelum menerapkan teknik NLP, tetapi kali ini tidak. Jika harus, bagaimana Anda akan menangani karakter non-Inggris?

Luangkan waktu sejenak untuk memastikan bahwa setelah data dimuat, Anda dapat menjelajahinya dengan kode. Anda mungkin ingin berfokus pada `Negative_Review` dan `Positive_Review` kolom. Kolom-kolom tersebut berisi teks alami untuk diproses oleh algoritme NLP Anda. Namun, tunggu dulu! Sebelum mulai mempelajari NLP dan sentimen, ikuti kode di bawah ini untuk memastikan apakah nilai dalam himpunan data cocok dengan nilai yang Anda hitung menggunakan pandas.

## Operasi dataframe

Tugas pertama dalam pelajaran ini adalah memeriksa apakah pernyataan berikut benar dengan menulis kode yang memeriksa dataframe (tanpa mengubahnya).

> Seperti banyak tugas pemrograman lainnya, ada beberapa cara untuk menyelesaikannya, tetapi saran yang baik adalah memilih cara yang paling sederhana dan mudah, terutama jika kode tersebut akan lebih mudah dipahami saat Anda membacanya lagi nanti. Untuk dataframe, tersedia API yang komprehensif dan sering kali memiliki cara untuk melakukan hal yang Anda inginkan secara efisien.

Anggap pertanyaan berikut sebagai tugas pengodean dan cobalah menjawabnya tanpa melihat solusinya. 

1. Cetak *shape* dari dataframe yang baru saja Anda muat (shape adalah jumlah baris dan kolom)
2. Hitung frekuensi kewarganegaraan pengulas:
   1. Berapa banyak nilai berbeda yang ada untuk kolom `Reviewer_Nationality` dan apa saja nilainya?
   2. Kewarganegaraan pengulas apa yang paling umum dalam himpunan data (cetak negara dan jumlah ulasan)?
   3. Apa 10 kewarganegaraan berikutnya yang paling sering ditemukan, dan berapa frekuensinya?
3. Hotel apa yang paling sering diulas untuk masing-masing dari 10 kewarganegaraan pengulas teratas?
4. Berapa jumlah ulasan untuk setiap hotel (frekuensi hotel) dalam himpunan data?
5. Meskipun ada kolom `Average_Score` untuk setiap hotel dalam himpunan data, Anda juga dapat menghitung skor rata-rata (dengan menghitung rata-rata semua skor pengulas dalam himpunan data untuk setiap hotel). Tambahkan kolom baru ke dataframe Anda dengan tajuk kolom `Calc_Average_Score` yang berisi rata-rata hasil perhitungan tersebut. 
6. Apakah ada hotel yang memiliki nilai (yang dibulatkan ke 1 angka desimal) `Average_Score` dan `Calc_Average_Score`?
   1. Coba tulis fungsi Python yang menerima Series (baris) sebagai argumen dan membandingkan nilainya, lalu mencetak pesan ketika nilainya tidak sama. Kemudian gunakan metode `.apply()` untuk memproses setiap baris dengan fungsi tersebut.
7. Hitung dan cetak berapa banyak baris yang memiliki nilai kolom `Negative_Review` "No Negative" 
8. Hitung dan cetak berapa banyak baris yang memiliki nilai kolom `Positive_Review` "No Positive"
9. Hitung dan cetak berapa banyak baris yang memiliki nilai kolom `Positive_Review` "No Positive" **dan** `Negative_Review` "No Negative"
### Jawaban kode

1. Cetak *shape* dari dataframe yang baru saja Anda muat (shape adalah jumlah baris dan kolom)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Hitung frekuensi kewarganegaraan pengulas:

   1. Berapa banyak nilai berbeda yang ada untuk kolom `Reviewer_Nationality` dan apa saja nilainya?
   2. Kewarganegaraan pengulas apa yang paling umum dalam himpunan data (cetak negara dan jumlah ulasan)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. Apa 10 kewarganegaraan berikutnya yang paling sering ditemukan, dan berapa frekuensinya?

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. Hotel apa yang paling sering diulas untuk masing-masing dari 10 kewarganegaraan pengulas teratas?

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. Berapa jumlah ulasan untuk setiap hotel (frekuensi hotel) dalam himpunan data?

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |           135           |         10          |
   |            Hotel Gallitzinberg             |           173           |          8          |
   
   Anda mungkin memperhatikan bahwa *yang dihitung dalam himpunan data* hasilnya tidak cocok dengan nilai di `Total_Number_of_Reviews`. Tidak jelas apakah nilai dalam himpunan data ini menunjukkan jumlah total ulasan yang dimiliki hotel tetapi tidak semuanya diambil, atau apakah ada perhitungan lain. `Total_Number_of_Reviews` tidak digunakan dalam model karena ketidakjelasan ini.

5. Meskipun ada kolom `Average_Score` untuk setiap hotel dalam himpunan data, Anda juga dapat menghitung skor rata-rata (dengan menghitung rata-rata semua skor pengulas dalam himpunan data untuk setiap hotel). Tambahkan kolom baru ke dataframe Anda dengan tajuk kolom `Calc_Average_Score` yang berisi rata-rata hasil perhitungan tersebut. Cetak kolom `Hotel_Name`, `Average_Score`, dan `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   Anda mungkin juga bertanya-tanya tentang nilai `Average_Score` dan mengapa nilainya terkadang berbeda dari skor rata-rata hasil perhitungan. Karena kita tidak tahu mengapa beberapa nilai cocok, sementara yang lain berbeda, dalam kasus ini paling aman untuk menggunakan skor ulasan yang kita miliki dan menghitung sendiri rata-ratanya. Meski begitu, perbedaannya biasanya sangat kecil. Berikut hotel dengan penyimpangan terbesar antara rata-rata dalam himpunan data dan rata-rata hasil perhitungan:

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   Hanya satu hotel yang memiliki perbedaan skor lebih dari 1, jadi kemungkinan kita dapat mengabaikan perbedaan tersebut dan menggunakan skor rata-rata hasil perhitungan.

6. Hitung dan cetak berapa banyak baris yang memiliki nilai kolom `Negative_Review` "No Negative" 

7. Hitung dan cetak berapa banyak baris yang memiliki nilai kolom `Positive_Review` "No Positive"

8. Hitung dan cetak berapa banyak baris yang memiliki nilai kolom `Positive_Review` "No Positive" **dan** `Negative_Review` "No Negative"

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## Cara lain

Cara lain untuk menghitung item tanpa Lambda adalah menggunakan sum untuk menghitung baris:

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   Anda mungkin telah memperhatikan bahwa ada 127 baris yang memiliki nilai "No Negative" dan "No Positive" pada kolom `Negative_Review` dan `Positive_Review` masing-masing. Artinya, pengulas memberikan skor numerik kepada hotel, tetapi tidak menulis ulasan positif maupun negatif. Untungnya, jumlah baris ini sedikit (127 dari 515738, atau 0,02%), sehingga hal ini mungkin tidak akan memengaruhi model atau hasil kita ke arah tertentu. Namun, Anda mungkin tidak menyangka bahwa himpunan data ulasan memiliki baris tanpa ulasan, jadi sebaiknya jelajahi data untuk menemukan baris seperti ini.

Setelah menjelajahi himpunan data, pada pelajaran berikutnya Anda akan memfilter data dan menambahkan analisis sentimen.

---
## 🚀Tantangan

Pelajaran ini menunjukkan, seperti yang telah kita lihat pada pelajaran sebelumnya, betapa pentingnya memahami data dan keunikannya sebelum melakukan operasi terhadap data tersebut. Data berbasis teks, khususnya, perlu dicermati dengan saksama. Telusuri berbagai himpunan data yang banyak memuat teks dan lihat apakah Anda dapat menemukan hal-hal yang bisa menimbulkan bias atau menggeser sentimen dalam model. 

## [Kuis pascapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Tinjauan & Belajar Mandiri

Ikuti [Jalur Pembelajaran NLP ini](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) untuk menemukan alat yang dapat dicoba saat membangun model yang banyak memproses ucapan dan teks.

## Tugas 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->