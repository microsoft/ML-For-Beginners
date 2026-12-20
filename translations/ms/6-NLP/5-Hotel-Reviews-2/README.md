# Analisis sentimen dengan ulasan hotel

Kini setelah anda meneroka set data dengan terperinci, tiba masanya untuk menapis lajur dan kemudian menggunakan teknik NLP pada set data bagi memperoleh cerapan baharu tentang hotel.

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Operasi Penapisan & Analisis Sentimen

Seperti yang mungkin anda perhatikan, set data ini mempunyai beberapa masalah. Sesetengah lajur dipenuhi maklumat yang tidak berguna, manakala yang lain nampaknya tidak betul. Jika maklumat itu betul, cara pengiraannya tidak jelas dan jawapannya tidak dapat disahkan secara bebas melalui pengiraan anda sendiri.

## Latihan: sedikit lagi pemprosesan data

Bersihkan data sedikit lagi. Tambah lajur yang akan berguna kemudian, ubah nilai dalam lajur lain dan gugurkan beberapa lajur sepenuhnya.

1. Pemprosesan lajur awal

   1. Gugurkan `lat` dan `lng`

   2. Gantikan `Hotel_Address` nilai dengan nilai berikut (jika alamat mengandungi nama bandar dan negara yang sama, tukarkannya kepada bandar dan negara sahaja).

      Inilah satu-satunya bandar dan negara dalam set data:

      Amsterdam, Belanda

      Barcelona, Sepanyol

      London, United Kingdom

      Milan, Itali

      Paris, Perancis

      Vienna, Austria 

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

      Kini anda boleh membuat pertanyaan untuk data peringkat negara:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Belanda |    105     |
      | Barcelona, Sepanyol       |    211     |
      | London, United Kingdom |    400     |
      | Milan, Itali           |    162     |
      | Paris, Perancis          |    458     |
      | Vienna, Austria        |    158     |

2. Proses lajur Meta-ulasan Hotel

  1. Gugurkan `Additional_Number_of_Scoring`

  1. Gantikan `Total_Number_of_Reviews` dengan jumlah ulasan untuk hotel itu yang benar-benar terdapat dalam set data 

  1. Gantikan `Average_Score` dengan skor yang dikira sendiri

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Proses lajur ulasan

   1. Gugurkan `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` dan `days_since_review`

   2. Kekalkan `Reviewer_Score`, `Negative_Review`, dan `Positive_Review` seadanya,
     
   3. Kekalkan `Tags` buat masa ini

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Proses lajur pengulas

  1. Gugurkan `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Kekalkan `Reviewer_Nationality`

### Lajur Tag

Lajur `Tag` bermasalah kerana kandungannya ialah senarai (dalam bentuk teks) yang disimpan dalam lajur tersebut. Malangnya, susunan dan bilangan subseksyen dalam lajur ini tidak sentiasa sama. Sukar bagi manusia untuk mengenal pasti frasa yang ingin diteliti, kerana terdapat 515,000 baris dan 1427 hotel, dan setiap hotel mempunyai pilihan yang sedikit berbeza untuk dipilih oleh pengulas. Di sinilah NLP menyerlah. Anda boleh mengimbas teks untuk mencari frasa yang paling lazim dan mengiranya.

Malangnya, kita tidak berminat dengan perkataan tunggal, tetapi dengan frasa yang terdiri daripada berbilang perkataan (contohnya *Perjalanan perniagaan*). Menjalankan algoritma taburan kekerapan berbilang perkataan pada data sebanyak itu (6,762,646 perkataan) boleh mengambil masa yang sangat lama, tetapi tanpa melihat data, nampaknya masa itu memang diperlukan. Di sinilah analisis data penerokaan berguna, kerana anda telah melihat sampel tag seperti `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , anda boleh mula bertanya sama ada pemprosesan yang perlu dilakukan boleh dikurangkan dengan banyak. Mujurlah, boleh — tetapi terlebih dahulu anda perlu mengikuti beberapa langkah untuk menentukan tag yang ingin dikaji.

### Menapis tag

Ingat bahawa matlamat set data ini adalah untuk menambah sentimen dan lajur yang akan membantu anda memilih hotel terbaik (untuk diri sendiri atau mungkin untuk pelanggan yang meminta anda membuat bot pengesyoran hotel). Anda perlu bertanya kepada diri sendiri sama ada tag tersebut berguna atau tidak dalam set data akhir. Berikut ialah satu tafsiran (jika anda memerlukan set data ini atas sebab lain, tag yang berbeza mungkin dikekalkan/daripada pilihan):

1. Jenis perjalanan adalah relevan dan patut dikekalkan
2. Jenis kumpulan tetamu adalah penting dan patut dikekalkan
3. Jenis bilik, suite atau studio yang diinapi tetamu tidak relevan (semua hotel pada asasnya mempunyai bilik yang sama)
4. Peranti yang digunakan untuk menghantar ulasan tidak relevan
5. Bilangan malam pengulas menginap *mungkin* relevan jika anda mengaitkan penginapan yang lebih lama dengan tahap kesukaan mereka terhadap hotel, tetapi anggapan itu agak jauh dan mungkin tidak relevan

Ringkasnya, **kekalkan 2 jenis tag dan buang yang lain**.

Mula-mula, anda tidak mahu mengira tag sehingga formatnya lebih sesuai, jadi kurungan siku dan tanda petik perlu dibuang. Anda boleh melakukannya dengan beberapa cara, tetapi pilih cara yang paling pantas kerana pemprosesan banyak data boleh mengambil masa yang lama. Mujurlah, pandas menyediakan cara mudah untuk melakukan setiap langkah ini.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Setiap tag akan menjadi seperti ini: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Seterusnya, kita menemui satu masalah. Sesetengah ulasan atau baris mempunyai 5 lajur, sesetengahnya 3 dan sesetengahnya 6. Ini berpunca daripada cara set data dicipta dan sukar untuk diperbetulkan. Anda ingin mendapatkan kiraan kekerapan setiap frasa, tetapi susunannya berbeza dalam setiap ulasan, jadi kiraan mungkin tidak tepat dan sesebuah hotel mungkin tidak diberikan tag yang sepatutnya.

Sebaliknya, anda akan menggunakan susunan yang berbeza itu untuk kelebihan kita, kerana setiap tag terdiri daripada beberapa perkataan dan dipisahkan dengan koma! Cara paling mudah untuk melakukannya adalah dengan mencipta 6 lajur sementara dan memasukkan setiap tag ke dalam lajur yang sepadan dengan susunannya dalam tag. Kemudian, anda boleh menggabungkan 6 lajur itu menjadi satu lajur besar dan menjalankan kaedah `value_counts()` pada lajur yang terhasil. Apabila hasilnya dicetak, anda akan melihat bahawa terdapat 2428 tag unik. Berikut ialah sampel kecil:

| Tag                            | Kiraan  |
| ------------------------------ | ------ |
| Perjalanan santai                   | 417778 |
| Dihantar daripada peranti mudah alih | 307640 |
| Pasangan                         | 252294 |
| Menginap 1 malam                 | 193645 |
| Menginap 2 malam                | 133937 |
| Pengembara solo                  | 108545 |
| Menginap 3 malam                | 95821  |
| Perjalanan perniagaan                  | 82939  |
| Kumpulan                          | 65392  |
| Keluarga dengan anak kecil     | 61015  |
| Menginap 4 malam                | 47817  |
| Bilik Double                    | 35207  |
| Bilik Double Standard           | 32248  |
| Bilik Double Superior           | 31393  |
| Keluarga dengan anak yang lebih besar     | 26349  |
| Bilik Double Deluxe             | 24823  |
| Bilik Double atau Twin            | 22393  |
| Menginap 5 malam                | 20845  |
| Bilik Double atau Twin Standard   | 17483  |
| Bilik Double Klasik            | 16989  |
| Bilik Double atau Twin Superior   | 13570  |
| 2 bilik                        | 12393  |

Sesetengah tag lazim seperti `Submitted from a mobile device` tidak berguna kepada kita, jadi mungkin lebih baik untuk membuangnya sebelum mengira kekerapan frasa. Namun, operasi ini sangat pantas, jadi anda boleh membiarkannya dan mengabaikannya.

### Membuang tag tempoh penginapan

Membuang tag ini ialah langkah 1 dan sedikit sebanyak mengurangkan jumlah tag yang perlu dipertimbangkan. Ambil perhatian bahawa anda tidak membuangnya daripada set data, sebaliknya hanya memilih untuk tidak mempertimbangkannya sebagai nilai yang perlu dikira/dalam set data ulasan.

| Tempoh penginapan   | Kiraan  |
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

Terdapat pelbagai jenis bilik, suite, studio, apartmen dan sebagainya. Semuanya membawa maksud yang lebih kurang sama dan tidak relevan kepada anda, jadi jangan pertimbangkannya.

| Jenis bilik                  | Kiraan |
| ----------------------------- | ----- |
| Bilik Double                   | 35207 |
| Bilik Double Standard         | 32248 |
| Bilik Double Superior          | 31393 |
| Bilik Double Deluxe           | 24823 |
| Bilik Double atau Twin           | 22393 |
| Bilik Double atau Twin Standard | 17483 |
| Bilik Double Klasik           | 16989 |
| Bilik Double atau Twin Superior | 13570 |

Akhir sekali, dan ini menggembirakan (kerana pemprosesannya tidak mengambil masa yang lama), anda akan mendapat senarai berikut *tag yang berguna* :

| Tag                                           | Kiraan  |
| --------------------------------------------- | ------ |
| Perjalanan santai                                  | 417778 |
| Pasangan                                        | 252294 |
| Pengembara solo                                | 108545 |
| Perjalanan perniagaan                                 | 82939  |
| Kumpulan (digabungkan dengan Pengembara bersama rakan) | 67535  |
| Keluarga dengan anak kecil                    | 61015  |
| Keluarga dengan anak yang lebih besar                   | 26349  |
| Bersama haiwan peliharaan                                   | 1405   |

Anda boleh berhujah bahawa `Travellers with friends` sama dengan `Group` lebih kurang, dan wajar untuk menggabungkan kedua-duanya seperti di atas. Kod untuk mengenal pasti tag yang betul terdapat dalam [buku nota Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Langkah terakhir ialah mencipta lajur baharu untuk setiap tag ini. Kemudian, bagi setiap baris ulasan, jika lajur `Tag` sepadan dengan salah satu lajur baharu, tambahkan 1; jika tidak, tambahkan 0. Hasil akhirnya ialah kiraan bilangan pengulas yang memilih hotel ini (secara keseluruhan) untuk, misalnya, perjalanan perniagaan berbanding santai, atau untuk membawa haiwan peliharaan. Maklumat ini berguna apabila mengesyorkan hotel.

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

### Simpan fail anda

Akhir sekali, simpan set data seperti keadaannya sekarang dengan nama baharu.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operasi Analisis Sentimen

Dalam bahagian terakhir ini, anda akan menggunakan analisis sentimen pada lajur ulasan dan menyimpan hasilnya dalam set data.

## Latihan: muatkan dan simpan data yang ditapis

Harap maklum bahawa kini anda sedang memuatkan set data yang ditapis dan disimpan dalam bahagian sebelumnya, **bukan** set data asal.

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

### Membuang kata henti

Jika anda menjalankan Analisis Sentimen pada lajur ulasan Negatif dan Positif, proses itu mungkin mengambil masa yang lama. Ujian menggunakan komputer riba ujian yang berkuasa dengan CPU pantas mengambil masa 12–14 minit, bergantung pada pustaka sentimen yang digunakan. Itu (agak) lama, jadi berbaloi untuk menyiasat sama ada proses itu boleh dipercepatkan. 

Membuang kata henti, atau perkataan bahasa Inggeris lazim yang tidak mengubah sentimen ayat, ialah langkah pertama. Dengan membuangnya, analisis sentimen sepatutnya berjalan lebih pantas tanpa mengurangkan ketepatan (kerana kata henti tidak mempengaruhi sentimen, tetapi melambatkan analisis). 

Ulasan negatif yang paling panjang mengandungi 395 perkataan, tetapi selepas kata henti dibuang, jumlahnya menjadi 195 perkataan.

Membuang kata henti juga merupakan operasi yang pantas. Membuang kata henti daripada 2 lajur ulasan merentas 515,000 baris mengambil masa 3.3 saat pada peranti ujian. Masa yang diambil mungkin sedikit lebih atau kurang bergantung pada kelajuan CPU peranti anda, RAM, sama ada anda mempunyai SSD atau tidak, serta beberapa faktor lain. Oleh sebab operasinya agak singkat, jika langkah ini dapat mengurangkan masa analisis sentimen, maka usaha melakukannya berbaloi.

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

### Menjalankan analisis sentimen

Kini anda patut mengira analisis sentimen bagi kedua-dua lajur ulasan negatif dan positif, kemudian menyimpan hasilnya dalam 2 lajur baharu. Ujian sentimen adalah dengan membandingkannya dengan skor pengulas bagi ulasan yang sama. Contohnya, jika analisis sentimen menganggap ulasan negatif itu mempunyai sentimen 1 (sentimen yang amat positif) dan ulasan positif mempunyai sentimen 1, tetapi pengulas memberikan skor paling rendah kepada hotel itu, maka sama ada teks ulasan tidak sepadan dengan skornya atau penganalisis sentimen tidak dapat mengenal pasti sentimen dengan betul. Anda harus menjangkakan sesetengah skor sentimen tersasar sepenuhnya, dan selalunya hal itu boleh dijelaskan. Contohnya, ulasan itu mungkin sangat sarkastik: "Sudah tentu saya SUKA tidur di bilik tanpa pemanas" dan penganalisis sentimen menganggapnya sebagai sentimen positif, walaupun pembaca manusia tahu bahawa itu sindiran. 

NLTK menyediakan pelbagai penganalisis sentimen untuk dipelajari. Anda boleh menggantikannya dan melihat sama ada ketepatan sentimennya lebih baik atau kurang baik. Analisis sentimen VADER digunakan di sini.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: Model Berasaskan Peraturan yang Ringkas untuk Analisis Sentimen Teks Media Sosial. Persidangan Antarabangsa Kelapan tentang Blog Web dan Media Sosial (ICWSM-14). Ann Arbor, MI, Jun 2014.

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

Kemudian dalam program anda, apabila anda bersedia untuk mengira sentimen, anda boleh menggunakannya pada setiap ulasan seperti berikut:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Ini mengambil masa kira-kira 120 saat pada komputer saya, tetapi tempohnya berbeza-beza mengikut komputer. Jika anda mahu mencetak hasilnya dan melihat sama ada sentimen sepadan dengan ulasan:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Perkara terakhir yang perlu dilakukan pada fail sebelum menggunakannya dalam cabaran ialah menyimpannya! Anda juga patut mempertimbangkan untuk menyusun semula semua lajur baharu supaya lebih mudah digunakan (oleh manusia; ini hanyalah perubahan kosmetik).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Anda patut menjalankan keseluruhan kod untuk [notebook analisis](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (selepas anda menjalankan [notebook penapisan](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) untuk menjana fail Hotel_Reviews_Filtered.csv).

Sebagai imbasan semula, langkah-langkahnya ialah:

1. Fail set data asal **Hotel_Reviews.csv** diterokai dalam pelajaran sebelumnya menggunakan [notebook peneroka](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv ditapis menggunakan [notebook penapisan](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) yang menghasilkan **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv diproses menggunakan [notebook analisis sentimen](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) yang menghasilkan **Hotel_Reviews_NLP.csv**
4. Gunakan Hotel_Reviews_NLP.csv dalam Cabaran NLP di bawah

### Kesimpulan

Semasa anda bermula, anda mempunyai set data yang mengandungi lajur dan data, tetapi bukan semuanya dapat disahkan atau digunakan. Anda telah meneroka data, menapis perkara yang tidak diperlukan, menukarkan tag kepada sesuatu yang berguna, mengira purata anda sendiri, menambahkan beberapa lajur sentimen dan, mudah-mudahan, mempelajari beberapa perkara menarik tentang pemprosesan teks semula jadi.

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Cabaran

Kini setelah set data anda dianalisis untuk sentimen, lihat sama ada anda boleh menggunakan strategi yang telah dipelajari dalam kurikulum ini (mungkin pengelompokan?) untuk mengenal pasti pola berkaitan sentimen. 

## Ulasan & Pembelajaran Kendiri

Ikuti [modul Learn ini](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) untuk mengetahui lebih lanjut dan menggunakan alat yang berbeza bagi meneroka sentimen dalam teks.
## Tugasan 

[Cuba set data yang berbeza](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->