# Analisis sentimen dengan ulasan hotel - memproses data

Dalam bahagian ini, anda akan menggunakan teknik daripada pelajaran terdahulu untuk melakukan analisis data penerokaan terhadap set data yang besar. Setelah anda memahami kegunaan pelbagai lajur dengan baik, anda akan belajar: 

- cara membuang lajur yang tidak diperlukan
- cara mengira data baharu berdasarkan lajur sedia ada
- cara menyimpan set data yang terhasil untuk digunakan dalam cabaran akhir

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Pengenalan

Setakat ini, anda telah mempelajari bahawa data teks agak berbeza daripada jenis data berangka. Jika teks itu ditulis atau dituturkan oleh manusia, teks tersebut boleh dianalisis untuk mencari corak dan kekerapan, sentimen dan makna. Pelajaran ini membawa anda kepada set data sebenar dengan cabaran sebenar: **[Data 515K Ulasan Hotel di Eropah](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** dan disertakan dengan lesen [CC0: Domain Awam](https://creativecommons.org/publicdomain/zero/1.0/). Data ini dikikis daripada sumber awam di Booking.com. Pencipta set data ini ialah Jiashen Liu.

### Persediaan

Anda memerlukan:

* Keupayaan untuk menjalankan buku nota .ipynb menggunakan Python 3
* pandas
* NLTK, [yang perlu anda pasang secara setempat](https://www.nltk.org/install.html)
* Set data yang tersedia di Kaggle [Data 515K Ulasan Hotel di Eropah](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Saiznya kira-kira 230 MB selepas dinyahmampat. Muat turunnya ke folder `/data` akar yang dikaitkan dengan pelajaran NLP ini.

## Analisis data penerokaan

Cabaran ini mengandaikan bahawa anda sedang membina bot pengesyoran hotel menggunakan analisis sentimen dan skor ulasan tetamu. Set data yang akan anda gunakan merangkumi ulasan bagi 1493 hotel berbeza di 6 bandar. 

Dengan menggunakan Python, set data ulasan hotel dan analisis sentimen NLTK, anda boleh mengetahui:

* Apakah perkataan dan frasa yang paling kerap digunakan dalam ulasan?
* Adakah *tag* rasmi yang menerangkan hotel berkait dengan skor ulasan (contohnya, adakah lebih banyak ulasan negatif untuk hotel tertentu ditulis oleh  *Keluarga dengan anak kecil* berbanding *Pengembara solo*, yang mungkin menunjukkan bahawa hotel itu lebih sesuai untuk *Pengembara solo*?)
* Adakah skor sentimen NLTK “sependapat” dengan skor berangka yang diberikan oleh pengulas hotel?

#### Set data

Mari kita terokai set data yang telah anda muat turun dan simpan secara setempat. Buka fail itu dalam editor seperti VS Code atau Excel.

Pengepala dalam set data adalah seperti berikut:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Berikut ialah lajur-lajur tersebut yang dikumpulkan supaya lebih mudah diperiksa: 
##### Lajur hotel

* `Hotel_Name`, `Hotel_Address`, `lat` (latitud), `lng` (longitud)
  * Dengan menggunakan *lat* dan *lng* anda boleh memplot peta dengan Python yang menunjukkan lokasi hotel (mungkin dengan pengekodan warna untuk ulasan negatif dan positif)
  * Hotel_Address tidak begitu berguna kepada kita, dan kita mungkin akan menggantikannya dengan nama negara supaya lebih mudah diisih dan dicari

**Lajur meta-ulasan hotel**

* `Average_Score`
  * Menurut pencipta set data, lajur ini ialah *Skor Purata hotel, dikira berdasarkan ulasan terkini dalam tempoh setahun yang lalu*. Cara pengiraan skor ini nampaknya luar biasa, tetapi data ini telah dikikis, jadi buat masa ini kita boleh menerimanya seadanya. 
  
  ✅ Berdasarkan lajur lain dalam data ini, bolehkah anda fikirkan cara lain untuk mengira skor purata?

* `Total_Number_of_Reviews`
  * Jumlah ulasan yang diterima oleh hotel ini - tidak jelas (tanpa menulis kod) sama ada ini merujuk kepada ulasan dalam set data.
* `Additional_Number_of_Scoring`
  * Ini bermakna skor ulasan telah diberikan tetapi pengulas tidak menulis ulasan positif atau negatif

**Lajur ulasan**

- `Reviewer_Score`
  - Ini ialah nilai berangka dengan paling banyak 1 tempat perpuluhan, antara nilai minimum dan maksimum 2.5 dan 10
  - Tiada penjelasan tentang sebab 2.5 ialah skor terendah yang mungkin
- `Negative_Review`
  - Jika pengulas tidak menulis apa-apa, medan ini akan mengandungi "**Tiada Negatif**"
  - Perhatikan bahawa pengulas mungkin menulis ulasan positif dalam lajur ulasan Negatif (contohnya, “tiada apa-apa yang buruk tentang hotel ini”)
- `Review_Total_Negative_Word_Counts`
  - Jumlah perkataan negatif yang lebih tinggi menunjukkan skor yang lebih rendah (tanpa menyemak sentimennya)
- `Positive_Review`
  - Jika pengulas tidak menulis apa-apa, medan ini akan mengandungi "**Tiada Positif**"
  - Perhatikan bahawa pengulas mungkin menulis ulasan negatif dalam lajur ulasan Positif (contohnya, “tiada apa-apa yang bagus tentang hotel ini langsung”)
- `Review_Total_Positive_Word_Counts`
  - Jumlah perkataan positif yang lebih tinggi menunjukkan skor yang lebih tinggi (tanpa menyemak sentimennya)
- `Review_Date` dan `days_since_review`
  - Ukuran kebaharuan atau keusangan mungkin dikenakan pada ulasan (ulasan yang lebih lama mungkin tidak setepat ulasan baharu kerana pengurusan hotel telah berubah, pengubahsuaian telah dilakukan, kolam renang telah ditambah dan sebagainya.)
- `Tags`
  - Ini ialah penerangan ringkas yang boleh dipilih oleh pengulas untuk menerangkan jenis tetamu mereka (contohnya, solo atau keluarga), jenis bilik yang mereka tempati, tempoh penginapan dan cara ulasan dihantar. 
  - Malangnya, penggunaan tag ini bermasalah. Lihat bahagian di bawah yang membincangkan kegunaannya

**Lajur pengulas**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Ini mungkin menjadi faktor dalam model pengesyoran, contohnya, jika anda dapat menentukan bahawa pengulas yang lebih aktif dengan ratusan ulasan lebih cenderung memberikan ulasan negatif berbanding positif. Walau bagaimanapun, pengulas bagi mana-mana ulasan tertentu tidak dikenal pasti dengan kod unik, maka ulasan itu tidak boleh dipautkan kepada kumpulan ulasan. Terdapat 30 pengulas yang mempunyai 100 ulasan atau lebih, tetapi sukar untuk melihat bagaimana hal ini dapat membantu model pengesyoran.
- `Reviewer_Nationality`
  - Sesetengah orang mungkin berpendapat bahawa kewarganegaraan tertentu lebih cenderung memberikan ulasan positif atau negatif disebabkan kecenderungan kebangsaan. Berhati-hatilah agar pandangan anekdot sebegini tidak dimasukkan ke dalam model anda. Ini ialah stereotaip kebangsaan (dan kadangkala kaum) , sedangkan setiap pengulas ialah individu yang menulis ulasan berdasarkan pengalaman mereka. Pengalaman itu mungkin ditapis melalui pelbagai sudut pandangan seperti penginapan hotel mereka sebelum ini, jarak perjalanan dan perangai peribadi mereka. Sukar untuk mewajarkan andaian bahawa kewarganegaraan mereka menjadi sebab bagi skor ulasan.

##### Contoh

| Skor Purata | Jumlah Ulasan | Skor Pengulas | Ulasan <br />Negatif                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Ulasan Positif                 | Tag                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Pada masa ini tempat ini bukan hotel tetapi tapak pembinaan. Saya diganggu dari awal pagi hingga sepanjang hari oleh bunyi pembinaan yang tidak boleh diterima ketika berehat selepas perjalanan jauh dan bekerja di dalam bilik. Orang bekerja sepanjang hari, contohnya menggunakan tukul besi di bilik bersebelahan. Saya meminta pertukaran bilik tetapi tiada bilik yang senyap. Lebih teruk lagi, saya dikenakan bayaran berlebihan. Saya mendaftar keluar pada waktu petang kerana perlu menaiki penerbangan yang sangat awal dan menerima bil yang sewajarnya. Sehari kemudian, hotel itu mengenakan caj tambahan tanpa persetujuan saya, melebihi harga yang ditempah. Tempat ini teruk. Jangan seksa diri anda dengan menempah di sini | Tiada apa-apa. Tempat yang teruk. Jauhi tempat ini | Perjalanan perniagaan                                Pasangan Bilik Double Standard  Menginap 2 malam |

Seperti yang anda lihat, tetamu ini tidak menikmati penginapan mereka di hotel ini. Hotel ini mempunyai skor purata yang baik, iaitu 7.8, dan 1945 ulasan, tetapi pengulas ini memberikan skor 2.5 dan menulis 115 perkataan tentang betapa buruknya penginapan mereka. Jika mereka tidak menulis apa-apa langsung dalam lajur Positive_Review Positive_Review, anda mungkin menganggap tiada apa-apa yang positif, tetapi mereka sebenarnya menulis 7 perkataan sebagai amaran. Jika kita hanya mengira perkataan dan bukannya makna atau sentimen perkataan tersebut, kita mungkin mendapat gambaran yang berat sebelah tentang maksud pengulas. Anehnya, skor 2.5 itu mengelirukan kerana jika penginapan di hotel itu begitu teruk, mengapa memberikan sebarang mata? Jika diteliti dengan cermat, anda akan melihat bahawa skor terendah yang mungkin ialah 2.5, bukannya 0. Skor tertinggi yang mungkin ialah 10.

##### Tag

Seperti yang dinyatakan di atas, pada pandangan pertama, idea untuk menggunakan `Tags` bagi mengkategorikan data memang munasabah. Malangnya, tag ini tidak diseragamkan. Ini bermakna pilihan bagi sesebuah hotel mungkin berupa *Bilik bujang*, *Bilik berkembar*, dan *Bilik double*, tetapi bagi hotel seterusnya, pilihannya ialah *Bilik bujang Deluxe*, *Bilik Queen Klasik*, dan *Bilik King Eksekutif*. Ini mungkin perkara yang sama, tetapi terdapat begitu banyak variasi sehingga pilihannya menjadi:

1. Cuba tukar semua istilah kepada satu piawaian, yang amat sukar kerana laluan penukaran dalam setiap kes tidak jelas (contohnya, *Bilik bujang klasik* dipetakan kepada *Bilik bujang* tetapi *Bilik Queen Superior dengan Taman Halaman atau Pemandangan Bandar* jauh lebih sukar untuk dipetakan)

1. Kita boleh menggunakan pendekatan NLP dan mengukur kekerapan istilah tertentu seperti *Solo*, *Pengembara Perniagaan*, atau *Keluarga dengan anak kecil* apabila istilah tersebut digunakan untuk setiap hotel, lalu mengambil kira perkara itu dalam pengesyoran  

Tag biasanya (tetapi bukan sentiasa) satu medan yang mengandungi senarai 5 hingga 6 nilai dipisahkan koma yang sepadan dengan *Jenis perjalanan*, *Jenis tetamu*, *Jenis bilik*, *Bilangan malam*, dan *Jenis peranti yang digunakan untuk menghantar ulasan*. Walau bagaimanapun, kerana sesetengah pengulas tidak mengisi setiap medan (mereka mungkin membiarkan satu medan kosong), nilai-nilai tersebut tidak sentiasa berada dalam susunan yang sama.

Sebagai contoh, ambil *Jenis kumpulan*. Terdapat 1025 kemungkinan unik dalam medan ini dalam lajur `Tags` , dan malangnya hanya sebahagiannya merujuk kepada kumpulan (sebahagiannya ialah jenis bilik dan sebagainya). Jika anda menapis hanya yang menyebut keluarga, hasilnya mengandungi banyak hasil jenis *Bilik keluarga* . Jika anda memasukkan istilah *dengan*, iaitu mengira nilai *Keluarga dengan* , hasilnya lebih baik, dengan lebih 80,000 daripada 515,000 hasil mengandungi frasa “Keluarga dengan anak kecil” atau “Keluarga dengan anak yang lebih besar”.

Ini bermakna lajur tag tidak langsung tidak berguna kepada kita, tetapi masih perlu usaha untuk menjadikannya berguna.

##### Skor purata hotel

Terdapat beberapa perkara ganjil atau percanggahan dalam set data yang saya tidak dapat fahami. Namun, semuanya ditunjukkan di sini supaya anda mengetahuinya semasa membina model. Jika anda dapat menyelesaikannya, sila maklumkan kepada kami di bahagian perbincangan!

Set data ini mempunyai lajur berikut yang berkaitan dengan skor purata dan bilangan ulasan: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Hotel tunggal yang mempunyai ulasan terbanyak dalam set data ini ialah *Britannia International Hotel Canary Wharf* dengan 4789 ulasan daripada 515,000. Namun, jika kita melihat nilai `Total_Number_of_Reviews` bagi hotel ini, nilainya ialah 9086. Anda mungkin menganggap terdapat banyak skor tanpa ulasan, jadi mungkin kita patut menambah nilai lajur `Additional_Number_of_Scoring` . Nilai itu ialah 2682, dan apabila ditambah kepada 4789, jumlahnya 7,471, iaitu masih kurang 1615 daripada jumlah `Total_Number_of_Reviews`. 

Jika anda meneliti lajur `Average_Score` , anda mungkin menganggapnya sebagai purata ulasan dalam set data, tetapi keterangan daripada Kaggle ialah "*Skor Purata hotel, dikira berdasarkan ulasan terkini dalam tempoh setahun yang lalu*". Cara itu nampaknya tidak begitu berguna, tetapi kita boleh mengira purata sendiri berdasarkan skor ulasan dalam set data. Dengan menggunakan hotel yang sama sebagai contoh, skor purata hotel dinyatakan sebagai 7.1, tetapi skor yang dikira (purata skor pengulas *dalam* set data) ialah 6.8. Nilai ini hampir sama, tetapi bukan nilai yang sama, dan kita hanya boleh meneka bahawa skor yang diberikan dalam `Additional_Number_of_Scoring` ulasan telah menaikkan purata kepada 7.1. Malangnya, tanpa cara untuk menguji atau membuktikan dakwaan itu, sukar untuk menggunakan atau mempercayai `Average_Score`, `Additional_Number_of_Scoring` lajur `Total_Number_of_Reviews` apabila nilai tersebut berdasarkan data yang tidak kita miliki atau merujuk kepadanya.

Untuk merumitkan lagi keadaan, hotel yang mempunyai bilangan ulasan kedua tertinggi mempunyai skor purata yang dikira sebanyak 8.12, manakala set data `Average_Score` menunjukkan 8.1. Adakah skor yang betul ini hanya kebetulan, atau adakah hotel pertama mempunyai percanggahan? 

Jika hotel-hotel ini mungkin pencilan, dan mungkin kebanyakan nilainya sepadan (tetapi sebahagiannya tidak atas sebab tertentu) kita akan menulis program ringkas seterusnya untuk meneroka nilai-nilai dalam set data dan menentukan penggunaan yang betul (atau sama ada nilai-nilai itu tidak patut digunakan) .

> 🚨 Nota peringatan
>
> Apabila bekerja dengan set data ini, anda akan menulis kod yang mengira sesuatu daripada teks tanpa perlu membaca atau menganalisis teks itu sendiri. Inilah intipati NLP: mentafsir makna atau sentimen tanpa memerlukan manusia melakukannya. Walau bagaimanapun, anda mungkin terbaca beberapa ulasan negatif. Saya menggesa anda supaya tidak membacanya kerana anda tidak perlu berbuat demikian. Sesetengahnya mengarut atau merupakan ulasan negatif tentang hotel yang tidak berkaitan, seperti “Cuaca tidak begitu baik”—sesuatu di luar kawalan hotel, malah sesiapa pun. Namun, sesetengah ulasan juga mempunyai sisi gelap. Kadangkala ulasan negatif bersifat perkauman, seksis atau berprasangka terhadap golongan berusia. Hal ini memang malang, tetapi boleh dijangka daripada set data yang dikikis daripada laman web awam. Sesetengah pengulas menulis ulasan yang mungkin anda anggap tidak menyenangkan, membuat anda tidak selesa atau menyedihkan. Lebih baik biarkan kod mengukur sentimen daripada membacanya sendiri dan berasa terganggu. Walaupun hanya sebilangan kecil yang menulis perkara sedemikian, ia tetap wujud. 

## Latihan - Penerokaan data
### Muatkan data

Cukuplah meneliti data secara visual; sekarang anda akan menulis kod dan mendapatkan beberapa jawapan! Bahagian ini menggunakan pustaka pandas. Tugas pertama anda ialah memastikan anda boleh memuatkan dan membaca data CSV. Pustaka pandas mempunyai pemuat CSV yang pantas dan hasilnya diletakkan dalam dataframe, seperti dalam pelajaran terdahulu. CSV yang kita muatkan mempunyai lebih setengah juta baris, tetapi hanya 17 lajur. Pandas menyediakan banyak cara hebat untuk berinteraksi dengan dataframe, termasuk keupayaan untuk menjalankan operasi pada setiap baris. 

Mulai bahagian ini dalam pelajaran, akan terdapat cebisan kod berserta beberapa penerangan tentang kod itu dan perbincangan tentang maksud hasilnya. Gunakan _notebook.ipynb_ yang disertakan untuk kod anda.

Mari mulakan dengan memuatkan fail data yang akan anda gunakan:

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

Kini setelah data dimuatkan, kita boleh menjalankan beberapa operasi padanya. Kekalkan kod ini di bahagian atas program anda untuk bahagian seterusnya.

## Terokai data

Dalam kes ini, data telah pun *dibersihkan*, ini bermakna data sedia digunakan dan tidak mengandungi aksara dalam bahasa lain yang mungkin mengelirukan algoritma yang menjangkakan aksara bahasa Inggeris sahaja. 

✅ Anda mungkin perlu bekerja dengan data yang memerlukan pemprosesan awal untuk memformatkannya sebelum teknik NLP digunakan, tetapi bukan kali ini. Jika perlu, bagaimanakah anda akan mengendalikan aksara bukan bahasa Inggeris?

Luangkan sedikit masa untuk memastikan bahawa setelah data dimuatkan, anda boleh menerokainya menggunakan kod. Memang mudah untuk mahu menumpukan perhatian pada lajur `Negative_Review` dan `Positive_Review` . Lajur ini dipenuhi teks semula jadi untuk diproses oleh algoritma NLP anda. Tetapi tunggu! Sebelum anda mula menggunakan NLP dan menganalisis sentimen, ikut kod di bawah untuk memastikan sama ada nilai dalam set data sepadan dengan nilai yang anda kira menggunakan pandas.

## Operasi dataframe

Tugas pertama dalam pelajaran ini ialah menyemak sama ada pernyataan berikut betul dengan menulis kod yang memeriksa dataframe (tanpa mengubahnya).

> Seperti kebanyakan tugas pengaturcaraan, terdapat beberapa cara untuk menyelesaikannya, tetapi nasihat yang baik ialah lakukannya dengan cara yang paling ringkas dan mudah, terutamanya jika cara itu lebih mudah difahami apabila anda kembali kepada kod ini pada masa hadapan. Bagi dataframe, terdapat API menyeluruh yang lazimnya menyediakan cara untuk melakukan perkara yang anda mahu dengan cekap.

Anggap soalan berikut sebagai tugas pengekodan dan cuba jawab tanpa melihat penyelesaiannya. 

1. Paparkan *shape* dataframe yang baru anda muatkan (shape ialah bilangan baris dan lajur)
2. Kira kekerapan kewarganegaraan pengulas:
   1. Berapakah bilangan nilai berbeza bagi lajur `Reviewer_Nationality` dan apakah nilai tersebut?
   2. Apakah kewarganegaraan pengulas yang paling lazim dalam set data (paparkan negara dan bilangan ulasan)?
   3. Apakah 10 kewarganegaraan seterusnya yang paling kerap ditemui, dan berapakah kekerapan setiap satunya?
3. Apakah hotel yang paling kerap diulas bagi setiap 10 kewarganegaraan pengulas yang paling lazim?
4. Berapakah bilangan ulasan bagi setiap hotel (kekerapan hotel) dalam set data?
5. Walaupun terdapat lajur `Average_Score` untuk setiap hotel dalam set data, anda juga boleh mengira skor purata (dengan mendapatkan purata semua skor pengulas dalam set data bagi setiap hotel). Tambahkan lajur baharu pada dataframe anda dengan pengepala lajur `Calc_Average_Score` yang mengandungi purata yang dikira itu. 
6. Adakah mana-mana hotel mempunyai nilai (yang dibundarkan kepada 1 tempat perpuluhan) `Average_Score` yang sama? `Calc_Average_Score`?
   1. Cuba tulis fungsi Python yang menerima Series (baris) sebagai argumen dan membandingkan nilainya, lalu mencetak mesej apabila nilainya tidak sama. Kemudian gunakan kaedah `.apply()` untuk memproses setiap baris dengan fungsi itu.
7. Kira dan paparkan bilangan baris yang mempunyai nilai lajur `Negative_Review` "No Negative" 
8. Kira dan paparkan bilangan baris yang mempunyai nilai lajur `Positive_Review` "No Positive"
9. Kira dan paparkan bilangan baris yang mempunyai nilai lajur `Positive_Review` "No Positive" **dan** `Negative_Review` "No Negative"
### Jawapan kod

1. Paparkan *shape* dataframe yang baru anda muatkan (shape ialah bilangan baris dan lajur)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Kira kekerapan kewarganegaraan pengulas:

   1. Berapakah bilangan nilai berbeza bagi lajur `Reviewer_Nationality` dan apakah nilai tersebut?
   2. Apakah kewarganegaraan pengulas yang paling lazim dalam set data (paparkan negara dan bilangan ulasan)?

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

   3. Apakah 10 kewarganegaraan seterusnya yang paling kerap ditemui, dan berapakah kekerapan setiap satunya?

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

3. Apakah hotel yang paling kerap diulas bagi setiap 10 kewarganegaraan pengulas yang paling lazim?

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

4. Berapakah bilangan ulasan bagi setiap hotel (kekerapan hotel) dalam set data?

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
   
   Anda mungkin menyedari bahawa *bilangan yang dikira dalam set data* tidak sepadan dengan nilai dalam `Total_Number_of_Reviews`. Tidak jelas sama ada nilai dalam set data ini mewakili jumlah keseluruhan ulasan hotel tersebut tetapi tidak semuanya dikikis, atau dikira dengan cara lain. `Total_Number_of_Reviews` tidak digunakan dalam model kerana ketidakjelasan ini.

5. Walaupun terdapat lajur `Average_Score` untuk setiap hotel dalam set data, anda juga boleh mengira skor purata (dengan mendapatkan purata semua skor pengulas dalam set data bagi setiap hotel). Tambahkan lajur baharu pada dataframe anda dengan pengepala lajur `Calc_Average_Score` yang mengandungi purata yang dikira itu. Paparkan lajur `Hotel_Name`, `Average_Score`, dan `Calc_Average_Score`.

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

   Anda juga mungkin tertanya-tanya tentang nilai `Average_Score` dan sebab nilainya kadangkala berbeza daripada skor purata yang dikira. Oleh sebab kita tidak dapat mengetahui mengapa sesetengah nilai sepadan tetapi yang lain berbeza, dalam kes ini langkah paling selamat ialah menggunakan skor ulasan yang kita ada untuk mengira sendiri purata tersebut. Walaupun begitu, perbezaannya biasanya sangat kecil. Berikut ialah hotel yang mempunyai sisihan paling besar antara purata set data dengan purata yang dikira:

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

   Memandangkan hanya 1 hotel mempunyai perbezaan skor melebihi 1, kita mungkin boleh mengabaikan perbezaan itu dan menggunakan skor purata yang dikira.

6. Kira dan paparkan bilangan baris yang mempunyai nilai lajur `Negative_Review` "No Negative" 

7. Kira dan paparkan bilangan baris yang mempunyai nilai lajur `Positive_Review` "No Positive"

8. Kira dan paparkan bilangan baris yang mempunyai nilai lajur `Positive_Review` "No Positive" **dan** `Negative_Review` "No Negative"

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

Cara lain untuk mengira item tanpa Lambda ialah menggunakan sum untuk mengira baris:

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

   Anda mungkin menyedari bahawa terdapat 127 baris yang mempunyai nilai "No Negative" dan "No Positive" bagi lajur `Negative_Review` dan `Positive_Review` masing-masing. Ini bermakna pengulas memberikan skor berangka kepada hotel, tetapi tidak menulis ulasan positif mahupun negatif. Mujurlah, bilangan baris ini kecil (127 daripada 515738, atau 0.02%), jadi barangkali hal ini tidak akan memesongkan model atau hasil kita ke arah tertentu. Namun, anda mungkin tidak menyangka set data ulasan mengandungi baris tanpa ulasan, jadi data ini wajar diterokai untuk menemukan baris seperti ini.

Kini setelah anda meneroka set data, dalam pelajaran seterusnya anda akan menapis data dan menambah analisis sentimen.

---
## 🚀 Cabaran

Pelajaran ini menunjukkan, seperti yang kita lihat dalam pelajaran terdahulu, betapa pentingnya memahami data dan kelemahannya sebelum menjalankan operasi padanya. Data berasaskan teks khususnya perlu diteliti dengan cermat. Selidiki pelbagai set data yang banyak mengandungi teks dan lihat sama ada anda dapat menemukan perkara yang mungkin menimbulkan bias atau memesongkan sentimen dalam model. 

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Ulasan & Pembelajaran Kendiri

Ikuti [Laluan Pembelajaran tentang NLP ini](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) untuk mengetahui alat yang boleh dicuba semasa membina model yang banyak menggunakan pertuturan dan teks.

## Tugasan 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->