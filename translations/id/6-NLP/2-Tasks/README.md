# Tugas dan teknik umum pemrosesan bahasa alami

Untuk sebagian besar *pemrosesan bahasa alami* tugas, teks yang akan diproses harus dipecah, diperiksa, dan hasilnya disimpan atau dirujuk silang dengan aturan dan kumpulan data. Tugas-tugas ini memungkinkan programmer memperoleh _makna_ atau _maksud_ atau hanya _frekuensi_ istilah dan kata dalam sebuah teks.

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Mari kita pelajari teknik umum yang digunakan dalam pemrosesan teks. Jika dipadukan dengan pembelajaran mesin, teknik-teknik ini membantu Anda menganalisis teks dalam jumlah besar secara efisien. Namun, sebelum menerapkan ML pada tugas-tugas ini, mari kita pahami masalah yang dihadapi oleh spesialis NLP.

## Tugas umum dalam NLP

Ada berbagai cara untuk menganalisis teks yang sedang Anda kerjakan. Ada tugas-tugas yang dapat Anda lakukan, dan melalui tugas-tugas tersebut Anda dapat memahami teks serta menarik kesimpulan. Biasanya, Anda melakukan tugas-tugas ini secara berurutan.

### Tokenisasi

Mungkin hal pertama yang perlu dilakukan oleh sebagian besar algoritma NLP adalah memecah teks menjadi token, atau kata. Meski terdengar sederhana, memperhitungkan tanda baca serta pemisah kata dan kalimat dalam berbagai bahasa dapat membuatnya rumit. Anda mungkin perlu menggunakan beragam metode untuk menentukan batas pemisahnya.

![tokenisasi](../../../../translated_images/id/tokenization.1641a160c66cd2d9.webp)
> Tokenisasi kalimat dari **Pride and Prejudice**. Infografik oleh [Jen Looper](https://twitter.com/jenlooper)

### Embedding

[Embedding kata](https://wikipedia.org/wiki/Word_embedding) adalah cara untuk mengubah data teks menjadi bentuk numerik. Embedding dibuat sedemikian rupa sehingga kata-kata yang maknanya serupa atau yang digunakan bersama akan mengelompok.

![embedding kata](../../../../translated_images/id/embedding.2cf8953c4b3101d1.webp)
> "Saya sangat menghargai kegugupan Anda, itu sudah menjadi teman lama saya." - Embedding kata untuk sebuah kalimat dalam **Pride and Prejudice**. Infografik oleh [Jen Looper](https://twitter.com/jenlooper)

✅ Coba [alat menarik ini](https://projector.tensorflow.org/) untuk bereksperimen dengan embedding kata. Mengeklik salah satu kata akan menampilkan kelompok kata yang serupa: 'toy' berkelompok dengan 'disney', 'lego', 'playstation', dan 'console'.

### Parsing & Penandaan Kelas Kata

Setiap kata yang telah ditokenisasi dapat diberi label kelas kata—kata benda, kata kerja, atau kata sifat. Kalimat `the quick red fox jumped over the lazy brown dog` mungkin diberi label POS sebagai fox = kata benda, jumped = kata kerja.

![parsing](../../../../translated_images/id/parse.d0c5bbe1106eae8f.webp)

> Parsing kalimat dari **Pride and Prejudice**. Infografik oleh [Jen Looper](https://twitter.com/jenlooper)

Parsing adalah proses mengenali kata-kata yang saling berhubungan dalam sebuah kalimat—misalnya `the quick red fox jumped` merupakan urutan kata sifat-kata benda-kata kerja yang terpisah dari `lazy brown dog` urutan.  

### Frekuensi Kata dan Frasa

Salah satu prosedur yang berguna saat menganalisis teks dalam jumlah besar adalah membuat kamus berisi setiap kata atau frasa yang diminati beserta seberapa sering kemunculannya. Frasa `the quick red fox jumped over the lazy brown dog` memiliki frekuensi kata 2 untuk kata tersebut.

Mari kita lihat contoh teks untuk menghitung frekuensi kata. Puisi The Winners karya Rudyard Kipling memuat bait berikut:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Karena frekuensi frasa dapat dihitung tanpa membedakan huruf besar dan kecil atau dengan membedakannya sesuai kebutuhan, frasa `a friend` memiliki frekuensi 2 dan `the` memiliki frekuensi 6, sedangkan `travels` bernilai 2.

### N-gram

Teks dapat dipecah menjadi rangkaian kata dengan panjang tertentu: satu kata (unigram), dua kata (bigram), tiga kata (trigram) atau sejumlah kata berapa pun (n-gram).

Misalnya `the quick red fox jumped over the lazy brown dog` dengan skor n-gram 2 menghasilkan n-gram berikut:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Mungkin lebih mudah membayangkannya sebagai kotak geser di sepanjang kalimat. Berikut contohnya untuk n-gram yang terdiri dari 3 kata; n-gram dicetak tebal pada setiap kalimat:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![Jendela geser n-gram](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Nilai n-gram 3: Infografik oleh [Jen Looper](https://twitter.com/jenlooper)

### Ekstraksi Frasa Nomina

Dalam sebagian besar kalimat, terdapat kata benda yang menjadi subjek atau objek kalimat. Dalam bahasa Inggris, kata benda sering kali dapat dikenali dari kata 'a', 'an', atau 'the' yang mendahuluinya. Mengidentifikasi subjek atau objek kalimat dengan 'mengekstrak frasa nomina' adalah tugas umum dalam NLP saat mencoba memahami makna kalimat.

✅ Dalam kalimat "Saya tidak dapat memastikan waktunya, tempatnya, tatapannya, ataupun kata-kata yang meletakkan dasar itu. Sudah lama sekali. Saya sudah berada di tengah-tengahnya sebelum menyadari bahwa saya telah memulainya.", dapatkah Anda mengidentifikasi frasa nominanya?

Dalam kalimat `the quick red fox jumped over the lazy brown dog` terdapat 2 frasa nomina: **quick red fox** dan **lazy brown dog**.

### Analisis sentimen

Sentimen sebuah kalimat atau teks dapat dianalisis, yaitu seberapa *positif* atau *negatif* sifatnya. Sentimen diukur berdasarkan *polaritas* dan *objektivitas/subjektivitas*. Polaritas diukur dari -1.0 hingga 1.0 (negatif hingga positif) dan 0.0 hingga 1.0 (paling objektif hingga paling subjektif).

✅ Nanti Anda akan mempelajari bahwa ada berbagai cara untuk menentukan sentimen menggunakan pembelajaran mesin. Salah satu caranya adalah menggunakan daftar kata dan frasa yang dikategorikan positif atau negatif oleh pakar manusia, lalu menerapkan model tersebut pada teks untuk menghitung skor polaritas. Dapatkah Anda melihat bagaimana cara ini dapat berhasil dalam situasi tertentu, tetapi kurang berhasil dalam situasi lainnya?

Perangkat NLP mempelajari pola dari teks yang digunakan untuk membuatnya, sehingga kinerjanya dapat berbeda-beda pada berbagai bahasa, dialek, dan konteks budaya. Skor sentimen bisa saja tidak menangkap sarkasme, idiom, negasi, atau percakapan di sekitarnya. Anggap skor tersebut sebagai petunjuk untuk ditelusuri, bukan sebagai penilaian terhadap seseorang.

### Infleksi

Infleksi memungkinkan Anda mengambil sebuah kata dan mendapatkan bentuk tunggal atau jamaknya.

### Lematisasi

Sebuah *lemma* adalah kata dasar atau lema utama untuk sekumpulan kata, misalnya *flew*, *flies*, *flying* memiliki lemma berupa kata kerja *fly*.

Ada juga basis data berguna yang tersedia bagi peneliti NLP, terutama:

### WordNet

[WordNet](https://wordnet.princeton.edu/) adalah basis data kata, sinonim, antonim, dan banyak detail lainnya untuk setiap kata dalam berbagai bahasa. Basis data ini sangat berguna saat mencoba membuat terjemahan, pemeriksa ejaan, atau alat bahasa jenis apa pun.

## Pustaka NLP

Untungnya, Anda tidak perlu membuat sendiri semua teknik ini karena tersedia pustaka Python yang sangat baik dan memudahkan pengembang yang tidak berspesialisasi dalam pemrosesan bahasa alami atau pembelajaran mesin untuk menggunakannya. Pelajaran berikutnya mencakup lebih banyak contoh, tetapi di sini Anda akan mempelajari beberapa contoh berguna untuk membantu mengerjakan tugas selanjutnya.

### Latihan - menggunakan `TextBlob` pustaka

Mari kita gunakan pustaka bernama TextBlob karena pustaka ini memiliki API yang berguna untuk menangani tugas-tugas seperti ini. TextBlob "bertumpu pada bahu raksasa [NLTK](https://nltk.org) dan [pattern](https://github.com/clips/pattern), serta cocok digunakan dengan keduanya." API-nya menyertakan cukup banyak ML.

> Catatan: Panduan [Panduan Memulai Cepat](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) yang berguna tersedia untuk TextBlob dan direkomendasikan bagi pengembang Python berpengalaman 

Saat mencoba mengidentifikasi *frasa nomina*, TextBlob menawarkan beberapa pilihan ekstraktor untuk menemukan frasa nomina. 

1. Lihat `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > Apa yang terjadi di sini? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) adalah "Ekstraktor frasa nomina yang menggunakan parsing chunk yang dilatih dengan korpus pelatihan ConLL-2000." ConLL-2000 merujuk pada Konferensi Pembelajaran Bahasa Alami Komputasional tahun 2000. Setiap tahun, konferensi tersebut mengadakan lokakarya untuk menangani masalah NLP yang pelik, dan pada tahun 2000 masalahnya adalah pengelompokan nomina. Sebuah model dilatih menggunakan Wall Street Journal, dengan "bagian 15-18 sebagai data pelatihan (211727 token) dan bagian 20 sebagai data pengujian (47377 token)". Anda dapat membaca [makalah shared-task](https://aclanthology.org/W00-0726/) dan [hasilnya](https://ifarm.nl/erikt/research/np-chunking.html).

### Tantangan - tingkatkan bot Anda dengan NLP

Pada pelajaran sebelumnya, Anda membuat bot tanya jawab yang sangat sederhana. Sekarang, Anda akan membuat Marvin sedikit lebih simpatik dengan menganalisis sentimen masukan Anda dan menampilkan respons yang sesuai. Anda juga perlu mengidentifikasi sebuah `noun_phrase` dan menanyakannya.

Langkah-langkah untuk membuat bot percakapan yang lebih baik:

1. Cetak petunjuk yang menjelaskan cara pengguna berinteraksi dengan bot
2. Mulai perulangan 
   1. Terima masukan pengguna
   2. Jika pengguna meminta untuk keluar, akhiri program
   3. Proses masukan pengguna dan tentukan respons sentimen yang sesuai
   4. Jika sebuah frasa nomina terdeteksi dalam sentimen, ubah ke bentuk jamak dan minta masukan lebih lanjut tentang topik tersebut
   5. Cetak respons
3. kembali ke langkah 2

Berikut cuplikan kode untuk menentukan sentimen menggunakan TextBlob. Perhatikan bahwa hanya ada empat *tingkat* respons sentimen (Anda dapat menambahkan lebih banyak jika mau):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Berikut contoh keluaran untuk panduan Anda (masukan pengguna terdapat pada baris yang diawali dengan >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

Salah satu solusi yang mungkin untuk tugas ini adalah [di sini](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Pemeriksaan Pemahaman

1. Menurut Anda, apakah respons simpatik itu akan 'mengelabui' seseorang hingga mengira bot benar-benar memahami mereka?
2. Apakah mengidentifikasi frasa nomina membuat bot lebih 'meyakinkan'?
3. Mengapa mengekstrak 'frasa nomina' dari sebuah kalimat berguna?

---

Implementasikan bot pada pemeriksaan pemahaman sebelumnya dan ujilah pada seorang teman. Bisakah bot mengelabui mereka? Bisakah Anda membuat bot lebih 'meyakinkan'?

## 🚀Tantangan

Pilih satu tugas pada pemeriksaan pemahaman sebelumnya dan coba implementasikan. Uji bot pada seorang teman. Bisakah bot mengelabui mereka? Bisakah Anda membuat bot lebih 'meyakinkan'?

## [Kuis setelah pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Tinjauan & Belajar Mandiri

Dalam beberapa pelajaran berikutnya, Anda akan mempelajari lebih lanjut tentang analisis sentimen. Telusuri teknik menarik ini dalam artikel seperti yang ada di [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Tugas 

[Buat bot yang bisa membalas](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->