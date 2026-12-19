# Analisis sentimen ulasan hotel

Setelah menjelajahi dataset secara mendetail, kini saatnya memfilter kolom, lalu menggunakan teknik NLP pada dataset untuk mendapatkan wawasan baru tentang hotel.

## [Kuis sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Operasi Pemfilteran & Analisis Sentimen

Seperti yang mungkin sudah Anda perhatikan, dataset ini memiliki beberapa masalah. Sebagian kolom berisi informasi yang tidak berguna, sementara kolom lainnya tampaknya tidak benar. Jika nilainya benar, tidak jelas bagaimana nilai tersebut dihitung, dan jawabannya tidak dapat diverifikasi secara independen dengan perhitungan Anda sendiri.

## Latihan: sedikit pemrosesan data tambahan

Bersihkan data sedikit lagi. Tambahkan kolom yang akan berguna nanti, ubah nilai di kolom lain, dan hapus beberapa kolom sepenuhnya.

1. Pemrosesan kolom awal

   1. Hapus `lat` dan `lng`

   2. Ganti `Hotel_Address` nilai dengan nilai berikut (jika alamat mencantumkan nama kota dan negara yang sama, ubah menjadi hanya kota dan negara).

      Berikut adalah satu-satunya kota dan negara dalam dataset:

      Amsterdam, Belanda

      Barcelona, Spanyol

      London, Britania Raya

      Milan, Italia

      Paris, Prancis

      Wina, Austria 

      ```python
      def replace_address(row):
          if "Netherlands" in row["Hotel_Address"]:
              return "Amsterdam, Netherlands"
          elif "Barcelona" in row["Hotel_Address"]:
              return "Barcelona, Spain"
          elif "United Kingdom" in row["Hotel_Address"]:
              return "London, United Kingdom"
          elif "Milan" in row["Hotel_Address"]:        
              return "Milan, Italy"
          elif "France" in row["Hotel_Address"]:
              return "Paris, France"
          elif "Vienna" in row["Hotel_Address"]:
              return "Vienna, Austria" 
      
      # Replace all the addresses with a shortened, more useful form
      df["Hotel_Address"] = df.apply(replace_address, axis = 1)
      # The sum of the value_counts() should add up to the total number of reviews
      print(df["Hotel_Address"].value_counts())
      ```

      Kini Anda dapat membuat kueri untuk data tingkat negara:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Belanda |    105     |
      | Barcelona, Spanyol       |    211     |
      | London, Britania Raya |    400     |
      | Milan, Italia           |    162     |
      | Paris, Prancis          |    458     |
      | Wina, Austria        |    158     |

2. Proses kolom metaulasan hotel

  1. Hapus `Additional_Number_of_Scoring`

  1. Ganti `Total_Number_of_Reviews` dengan jumlah total ulasan hotel tersebut yang benar-benar ada dalam dataset 

  1. Ganti `Average_Score` dengan skor yang kita hitung sendiri

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Proses kolom ulasan

   1. Hapus `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` dan `days_since_review`

   2. Pertahankan `Reviewer_Score`, `Negative_Review`, dan `Positive_Review` sebagaimana adanya,
     
   3. Pertahankan `Tags` untuk saat ini

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Proses kolom pengulas

  1. Hapus `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Pertahankan `Reviewer_Nationality`

### Kolom tag

Kolom `Tag` bermasalah karena merupakan daftar (dalam bentuk teks) yang disimpan di kolom tersebut. Sayangnya, urutan dan jumlah subbagian di kolom ini tidak selalu sama. Sulit bagi manusia untuk mengidentifikasi frasa yang tepat untuk diperhatikan, karena ada 515.000 baris dan 1.427 hotel, dan setiap hotel memiliki sedikit perbedaan dalam pilihan yang dapat dipilih pengulas. Di sinilah NLP unggul. Anda dapat memindai teks, menemukan frasa yang paling umum, dan menghitungnya.

Sayangnya, kita tidak tertarik pada kata tunggal, melainkan frasa yang terdiri dari beberapa kata (misalnya, *Perjalanan bisnis*). Menjalankan algoritma distribusi frekuensi frasa yang terdiri dari beberapa kata pada data sebanyak itu (6.762.646 kata) bisa memakan waktu yang sangat lama, tetapi tanpa melihat datanya, tampaknya biaya waktu tersebut memang diperlukan. Di sinilah analisis data eksploratif berguna, karena Anda sudah melihat contoh tag seperti `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , Anda bisa mulai mempertimbangkan apakah pemrosesan yang perlu dilakukan dapat dikurangi secara drastis. Untungnya, bisa—tetapi pertama-tama Anda perlu mengikuti beberapa langkah untuk menentukan tag yang relevan.

### Memfilter tag

Ingat bahwa tujuan dataset ini adalah menambahkan sentimen dan kolom yang akan membantu Anda memilih hotel terbaik (untuk diri sendiri atau mungkin untuk klien yang meminta Anda membuat bot rekomendasi hotel). Anda perlu bertanya pada diri sendiri apakah tag berguna atau tidak dalam dataset akhir. Berikut salah satu interpretasinya (jika Anda membutuhkan dataset untuk keperluan lain, tag yang berbeda mungkin tetap/atau dikeluarkan dari pilihan):

1. Jenis perjalanan relevan, jadi sebaiknya dipertahankan
2. Jenis kelompok tamu penting, jadi sebaiknya dipertahankan
3. Jenis kamar, suite, atau studio tempat tamu menginap tidak relevan (pada dasarnya semua hotel memiliki kamar yang sama)
4. Perangkat yang digunakan untuk mengirim ulasan tidak relevan
5. Jumlah malam pengulas menginap *bisa* relevan jika Anda mengaitkan masa inap yang lebih lama dengan tingkat kesukaan mereka terhadap hotel, tetapi kaitannya agak dipaksakan dan mungkin tidak relevan

Singkatnya, **pertahankan 2 jenis tag dan hapus yang lainnya**.

Pertama, Anda tidak ingin menghitung tag sebelum formatnya diperbaiki, jadi tanda kurung siku dan tanda kutip perlu dihapus. Ada beberapa cara untuk melakukannya, tetapi Anda sebaiknya memilih cara tercepat karena pemrosesan data dalam jumlah besar bisa memakan waktu lama. Untungnya, pandas menyediakan cara mudah untuk melakukan setiap langkah ini.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Setiap tag akan menjadi seperti: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Selanjutnya, kita menemukan masalah. Beberapa ulasan, atau baris, memiliki 5 kolom, beberapa 3, dan beberapa 6. Ini akibat cara dataset dibuat dan sulit diperbaiki. Anda ingin menghitung frekuensi setiap frasa, tetapi urutannya berbeda-beda pada setiap ulasan, sehingga hasil hitungan bisa meleset dan sebuah hotel mungkin tidak mendapatkan tag yang semestinya.

Sebaliknya, Anda akan memanfaatkan urutan yang berbeda itu, karena setiap tag terdiri dari beberapa kata dan dipisahkan oleh koma! Cara paling sederhana adalah membuat 6 kolom sementara yang masing-masing berisi tag pada kolom yang sesuai dengan urutan tag tersebut. Anda kemudian dapat menggabungkan 6 kolom itu menjadi satu kolom besar dan menjalankan metode `value_counts()` pada kolom hasilnya. Jika dicetak, Anda akan melihat ada 2.428 tag unik. Berikut contoh kecilnya:

| Tag                            | Jumlah  |
| ------------------------------ | ------ |
| Perjalanan rekreasi                   | 417778 |
| Dikirim dari perangkat seluler | 307640 |
| Pasangan                         | 252294 |
| Menginap 1 malam                 | 193645 |
| Menginap 2 malam                | 133937 |
| Pelancong tunggal                  | 108545 |
| Menginap 3 malam                | 95821  |
| Perjalanan bisnis                  | 82939  |
| Rombongan                          | 65392  |
| Keluarga dengan anak kecil     | 61015  |
| Menginap 4 malam                | 47817  |
| Kamar Double                    | 35207  |
| Kamar Double Standar           | 32248  |
| Kamar Double Superior           | 31393  |
| Keluarga dengan anak yang lebih besar     | 26349  |
| Kamar Double Deluxe             | 24823  |
| Kamar Double atau Twin            | 22393  |
| Menginap 5 malam                | 20845  |
| Kamar Double atau Twin Standar   | 17483  |
| Kamar Double Klasik            | 16989  |
| Kamar Double atau Twin Superior   | 13570  |
| 2 kamar                        | 12393  |

Beberapa tag umum seperti `Submitted from a mobile device` tidak berguna bagi kita, jadi mungkin sebaiknya tag tersebut dihapus sebelum menghitung kemunculan frasa. Namun, proses ini sangat cepat sehingga Anda dapat membiarkannya dan mengabaikannya.

### Menghapus tag lama menginap

Menghapus tag ini adalah langkah 1; tindakan ini sedikit mengurangi jumlah total tag yang perlu dipertimbangkan. Perhatikan bahwa tag tidak dihapus dari dataset, melainkan hanya dikeluarkan dari pertimbangan sebagai nilai yang dihitung/dan dipertahankan dalam dataset ulasan.

| Lama menginap   | Jumlah  |
| ---------------- | ------ |
| Menginap 1 malam   | 193645 |
| Menginap 2 malam | 133937 |
| Menginap 3 malam  | 95821  |
| Menginap 4 malam | 47817  |
| Menginap 5 malam  | 20845  |
| Menginap 6 malam | 9776   |
| Menginap 7 malam  | 7399   |
| Menginap 8 malam | 2502   |
| Menginap 9 malam  | 1293   |
| ...              | ...    |

Ada sangat banyak jenis kamar, suite, studio, apartemen, dan sebagainya. Semuanya kurang lebih memiliki arti yang sama dan tidak relevan bagi Anda, jadi keluarkan dari pertimbangan.

| Jenis kamar                  | Jumlah |
| ----------------------------- | ----- |
| Kamar Double                   | 35207 |
| Kamar Double Standar         | 32248 |
| Kamar Double Superior          | 31393 |
| Kamar Double Deluxe           | 24823 |
| Kamar Double atau Twin           | 22393 |
| Kamar Double atau Twin Standar | 17483 |
| Kamar Double Klasik           | 16989 |
| Kamar Double atau Twin Superior | 13570 |

Terakhir, dan ini menyenangkan, (karena pemrosesannya tidak banyak), Anda akan mendapatkan *tag* berguna berikut:

| Tag                                           | Jumlah  |
| --------------------------------------------- | ------ |
| Perjalanan rekreasi                                  | 417778 |
| Pasangan                                        | 252294 |
| Pelancong tunggal                                | 108545 |
| Perjalanan bisnis                                 | 82939  |
| Rombongan (digabung dengan Pelancong bersama teman) | 67535  |
| Keluarga dengan anak kecil                    | 61015  |
| Keluarga dengan anak yang lebih besar                   | 26349  |
| Bersama hewan peliharaan                                   | 1405   |

Anda bisa berpendapat bahwa `Travellers with friends` sama dengan `Group` kurang lebih, dan wajar saja jika keduanya digabungkan seperti di atas. Kode untuk mengidentifikasi tag yang tepat ada di [notebook Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Langkah terakhir adalah membuat kolom baru untuk setiap tag ini. Kemudian, untuk setiap baris ulasan, jika kolom `Tag` cocok dengan salah satu kolom baru, tambahkan 1; jika tidak, tambahkan 0. Hasil akhirnya akan menunjukkan jumlah pengulas yang memilih hotel ini (secara keseluruhan) misalnya, untuk perjalanan bisnis dibandingkan rekreasi, atau untuk membawa hewan peliharaan; ini merupakan informasi berguna saat merekomendasikan hotel.

```python
# Process the Tags into new columns
# The file Hotel_Reviews_Tags.py, identifies the most important tags
# Leisure trip, Couple, Solo traveler, Business trip, Group combined with Travelers with friends, 
# Family with young children, Family with older children, With a pet
df["Leisure_trip"] = df.Tags.apply(lambda tag: 1 if "Leisure trip" in tag else 0)
df["Couple"] = df.Tags.apply(lambda tag: 1 if "Couple" in tag else 0)
df["Solo_traveler"] = df.Tags.apply(lambda tag: 1 if "Solo traveler" in tag else 0)
df["Business_trip"] = df.Tags.apply(lambda tag: 1 if "Business trip" in tag else 0)
df["Group"] = df.Tags.apply(lambda tag: 1 if "Group" in tag or "Travelers with friends" in tag else 0)
df["Family_with_young_children"] = df.Tags.apply(lambda tag: 1 if "Family with young children" in tag else 0)
df["Family_with_older_children"] = df.Tags.apply(lambda tag: 1 if "Family with older children" in tag else 0)
df["With_a_pet"] = df.Tags.apply(lambda tag: 1 if "With a pet" in tag else 0)

```

### Simpan file Anda

Terakhir, simpan dataset dalam kondisinya saat ini dengan nama baru.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operasi Analisis Sentimen

Di bagian terakhir ini, Anda akan menerapkan analisis sentimen pada kolom ulasan dan menyimpan hasilnya dalam sebuah dataset.

## Latihan: memuat dan menyimpan data yang telah difilter

Perhatikan bahwa sekarang Anda memuat dataset yang telah difilter dan disimpan di bagian sebelumnya, **bukan** dataset asli.

```python
import time
import pandas as pd
import nltk as nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')

# Load the filtered hotel reviews from CSV
df = pd.read_csv('../../data/Hotel_Reviews_Filtered.csv')

# You code will be added here


# Finally remember to save the hotel reviews with new NLP data added
print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r'../data/Hotel_Reviews_NLP.csv', index = False)
```

### Menghapus kata henti

Jika Anda menjalankan Analisis Sentimen pada kolom ulasan Negatif dan Positif, prosesnya bisa memakan waktu lama. Pengujian pada laptop uji yang bertenaga dengan CPU cepat membutuhkan waktu 12–14 menit, bergantung pada pustaka sentimen yang digunakan. Itu (tergolong) lama, jadi ada baiknya menyelidiki apakah prosesnya dapat dipercepat. 

Menghapus kata henti, atau kata-kata umum dalam bahasa Inggris yang tidak mengubah sentimen kalimat, adalah langkah pertama. Dengan menghapusnya, analisis sentimen seharusnya berjalan lebih cepat tanpa mengurangi akurasinya (karena kata henti tidak memengaruhi sentimen, tetapi memperlambat analisis). 

Ulasan negatif terpanjang terdiri dari 395 kata, tetapi setelah kata henti dihapus, panjangnya menjadi 195 kata.

Menghapus kata henti juga merupakan operasi yang cepat; menghapus kata henti dari 2 kolom ulasan dengan lebih dari 515.000 baris memerlukan waktu 3,3 detik pada perangkat uji. Waktu yang dibutuhkan mungkin sedikit lebih lama atau lebih singkat bagi Anda, bergantung pada kecepatan CPU perangkat, RAM, apakah perangkat memiliki SSD, dan faktor lainnya. Karena operasi ini relatif singkat, jika langkah ini mempercepat analisis sentimen, maka layak dilakukan.

```python
from nltk.corpus import stopwords

# Load the hotel reviews from CSV
df = pd.read_csv("../../data/Hotel_Reviews_Filtered.csv")

# Remove stop words - can be slow for a lot of text!
# Ryan Han (ryanxjhan on Kaggle) has a great post measuring performance of different stop words removal approaches
# https://www.kaggle.com/ryanxjhan/fast-stop-words-removal # using the approach that Ryan recommends
start = time.time()
cache = set(stopwords.words("english"))
def remove_stopwords(review):
    text = " ".join([word for word in review.split() if word not in cache])
    return text

# Remove the stop words from both columns
df.Negative_Review = df.Negative_Review.apply(remove_stopwords)   
df.Positive_Review = df.Positive_Review.apply(remove_stopwords)
```

### Melakukan analisis sentimen

Sekarang Anda sebaiknya menghitung analisis sentimen untuk kolom ulasan negatif dan positif, lalu menyimpan hasilnya di 2 kolom baru. Pengujian sentimen dilakukan dengan membandingkannya dengan skor pengulas untuk ulasan yang sama. Misalnya, jika analisis sentimen menilai bahwa ulasan negatif memiliki sentimen 1 (sentimen yang sangat positif) dan ulasan positif memiliki sentimen 1, tetapi pengulas memberikan skor terendah yang mungkin untuk hotel tersebut, berarti teks ulasan tidak sesuai dengan skornya atau penganalisis sentimen tidak dapat mengenali sentimen dengan benar. Anda sebaiknya mengantisipasi bahwa beberapa skor sentimen akan sepenuhnya keliru, dan sering kali ada penjelasannya; misalnya, ulasannya mungkin sangat sarkastis, "Tentu saja saya SUKA tidur di kamar tanpa pemanas", dan penganalisis sentimen menganggapnya sebagai sentimen positif, meskipun manusia yang membacanya akan memahami bahwa itu sarkasme. 

NLTK menyediakan berbagai penganalisis sentimen untuk dipelajari; Anda dapat menggantinya dan melihat apakah hasil analisis sentimennya lebih atau kurang akurat. Analisis sentimen VADER digunakan di sini.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: Model Berbasis Aturan yang Ringkas untuk Analisis Sentimen Teks Media Sosial. Konferensi Internasional Kedelapan tentang Weblog dan Media Sosial (ICWSM-14). Ann Arbor, MI, Juni 2014.

```python
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Create the vader sentiment analyser (there are others in NLTK you can try too)
vader_sentiment = SentimentIntensityAnalyzer()
# Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, June 2014.

# There are 3 possibilities of input for a review:
# It could be "No Negative", in which case, return 0
# It could be "No Positive", in which case, return 0
# It could be a review, in which case calculate the sentiment
def calc_sentiment(review):    
    if review == "No Negative" or review == "No Positive":
        return 0
    return vader_sentiment.polarity_scores(review)["compound"]    
```

Nanti, saat program Anda siap menghitung sentimen, Anda dapat menerapkannya pada setiap ulasan sebagai berikut:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Proses ini memerlukan sekitar 120 detik di komputer saya, tetapi waktunya akan berbeda di setiap komputer. Jika Anda ingin mencetak hasilnya dan melihat apakah sentimennya sesuai dengan ulasan:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Hal terakhir yang perlu dilakukan pada berkas sebelum menggunakannya dalam tantangan adalah menyimpannya! Anda juga sebaiknya mempertimbangkan untuk mengurutkan ulang semua kolom baru agar mudah digunakan (bagi manusia, ini hanya perubahan kosmetik).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Anda harus menjalankan seluruh kode untuk [notebook analisis](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (setelah Anda menjalankan [notebook pemfilteran Anda](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) untuk menghasilkan berkas Hotel_Reviews_Filtered.csv).

Sebagai tinjauan, langkah-langkahnya adalah:

1. Berkas set data asli **Hotel_Reviews.csv** dibahas pada pelajaran sebelumnya menggunakan [notebook penjelajah](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv difilter oleh [notebook pemfilteran](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) sehingga menghasilkan **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv diproses oleh [notebook analisis sentimen](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) sehingga menghasilkan **Hotel_Reviews_NLP.csv**
4. Gunakan Hotel_Reviews_NLP.csv dalam Tantangan NLP di bawah ini

### Kesimpulan

Saat memulai, Anda memiliki set data dengan kolom dan data, tetapi tidak semuanya dapat diverifikasi atau digunakan. Anda telah menjelajahi data, menyaring hal-hal yang tidak diperlukan, mengubah tag menjadi sesuatu yang berguna, menghitung rata-rata sendiri, menambahkan beberapa kolom sentimen, dan semoga mempelajari beberapa hal menarik tentang pemrosesan teks alami.

## [Kuis setelah kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Tantangan

Setelah set data Anda dianalisis untuk sentimennya, lihat apakah Anda dapat menggunakan strategi yang telah dipelajari dalam kurikulum ini (mungkin pengelompokan?) untuk menemukan pola terkait sentimen. 

## Tinjauan & Belajar Mandiri

Ikuti [modul Learn ini](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) untuk mempelajari lebih lanjut dan menggunakan berbagai alat untuk menjelajahi sentimen dalam teks.
## Tugas 

[Cobalah set data yang berbeda](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->