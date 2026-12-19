# Tugas dan teknik pemprosesan bahasa semula jadi

Bagi kebanyakan *pemprosesan bahasa semula jadi* tugas, teks yang akan diproses perlu dipecahkan, diperiksa, dan hasilnya disimpan atau dirujuk silang dengan peraturan dan set data. Tugas-tugas ini membolehkan pengatur cara memperoleh _makna_ atau _niat_ atau hanya _kekerapan_ istilah dan perkataan dalam sesuatu teks.

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Mari kita terokai teknik lazim yang digunakan dalam pemprosesan teks. Apabila digabungkan dengan pembelajaran mesin, teknik ini membantu anda menganalisis sejumlah besar teks dengan cekap. Namun, sebelum menggunakan ML untuk tugas ini, mari kita fahami masalah yang dihadapi oleh pakar NLP.

## Tugas lazim dalam NLP

Terdapat pelbagai cara untuk menganalisis teks yang sedang anda usahakan. Ada tugas yang boleh anda lakukan, dan melalui tugas ini anda dapat memahami teks serta membuat kesimpulan. Biasanya, anda melaksanakan tugas-tugas ini mengikut urutan.

### Tokenisasi

Perkara pertama yang perlu dilakukan oleh kebanyakan algoritma NLP mungkin ialah memecahkan teks kepada token atau perkataan. Walaupun perkara ini kelihatan mudah, mengambil kira tanda baca serta pemisah perkataan dan ayat dalam pelbagai bahasa boleh menyukarkannya. Anda mungkin perlu menggunakan pelbagai kaedah untuk menentukan sempadan.

![tokenisasi](../../../../translated_images/ms/tokenization.1641a160c66cd2d9.webp)
> Tokenisasi ayat daripada **Pride and Prejudice**. Infografik oleh [Jen Looper](https://twitter.com/jenlooper)

### Pembenaman

[Pembenaman perkataan](https://wikipedia.org/wiki/Word_embedding) ialah cara menukarkan data teks anda kepada bentuk berangka. Pembenaman dilakukan supaya perkataan yang mempunyai makna serupa atau digunakan bersama akan berkumpul.

![pembenaman perkataan](../../../../translated_images/ms/embedding.2cf8953c4b3101d1.webp)
> “Saya amat menghormati kegugupan anda; ia sahabat lama saya.” - Pembenaman perkataan bagi ayat daripada **Pride and Prejudice**. Infografik oleh [Jen Looper](https://twitter.com/jenlooper)

✅ Cuba [alat menarik ini](https://projector.tensorflow.org/) untuk bereksperimen dengan pembenaman perkataan. Mengklik satu perkataan akan memaparkan kelompok perkataan yang serupa: 'mainan' berkelompok dengan 'Disney', 'Lego', 'PlayStation' dan 'konsol'.

### Penghuraian & Penandaan Kelas Kata

Setiap perkataan yang telah ditokenkan boleh ditandai sebagai kelas kata—kata nama, kata kerja atau kata adjektif. Ayat `the quick red fox jumped over the lazy brown dog` mungkin ditandai mengikut kelas kata seperti fox = kata nama, jumped = kata kerja.

![penghuraian](../../../../translated_images/ms/parse.d0c5bbe1106eae8f.webp)

> Menghuraikan ayat daripada **Pride and Prejudice**. Infografik oleh [Jen Looper](https://twitter.com/jenlooper)

Penghuraian ialah mengenal pasti perkataan yang saling berkaitan dalam ayat—contohnya `the quick red fox jumped` ialah jujukan kata adjektif-kata nama-kata kerja yang berbeza daripada jujukan `lazy brown dog` .  

### Kekerapan Perkataan dan Frasa

Satu proses yang berguna ketika menganalisis korpus teks yang besar ialah membina kamus bagi setiap perkataan atau frasa yang diminati serta kekerapan kemunculannya. Frasa `the quick red fox jumped over the lazy brown dog` mempunyai kekerapan perkataan sebanyak 2 untuk perkataan “the”.

Mari kita lihat contoh teks yang mengira kekerapan perkataan. Puisi The Winners karya Rudyard Kipling mengandungi rangkap berikut:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Oleh sebab kekerapan frasa boleh dikira tanpa mengira huruf besar atau kecil, atau dengan mengambil kira huruf besar dan kecil, frasa `a friend` mempunyai kekerapan 2 dan `the` mempunyai kekerapan 6, manakala `travels` ialah 2.

### N-gram

Teks boleh dipecahkan kepada jujukan perkataan dengan panjang tertentu: satu perkataan (unigram), dua perkataan (bigram), tiga perkataan (trigram) atau sebarang bilangan perkataan (n-gram).

Contohnya `the quick red fox jumped over the lazy brown dog` dengan skor n-gram 2 menghasilkan n-gram berikut:

1. si 
2. si musang 
3. musang merah
4. merah melompat 
5. melompat melepasi 
6. melepasi si 
7. si malas 
8. malas coklat 
9. coklat itu

Mungkin lebih mudah untuk membayangkannya sebagai kotak gelongsor di atas ayat. Berikut ialah contoh n-gram 3 perkataan; n-gram ditebalkan dalam setiap ayat:

1.   <u>**si musang merah**</u> melompat melepasi si malas coklat itu
2.   si **<u>musang merah melompat</u>** melepasi si malas coklat itu
3.   si musang **<u>merah melompat melepasi</u>** si malas coklat itu
4.   si musang merah **<u>melompat melepasi si</u>** malas coklat itu
5.   si musang merah melompat **<u>melepasi si malas</u>** coklat itu
6.   si musang merah melompat melepasi **<u>si malas coklat</u>** itu
7.   si musang merah melompat melepasi si <u>**malas coklat itu**</u> —
8.   si musang merah melompat melepasi si malas **<u>coklat itu</u>**

![Tetingkap gelongsor n-gram](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Nilai n-gram 3: Infografik oleh [Jen Looper](https://twitter.com/jenlooper)

### Pengekstrakan Frasa Nama

Dalam kebanyakan ayat, terdapat kata nama yang menjadi subjek atau objek ayat tersebut. Dalam bahasa Inggeris, kata nama itu sering dikenal pasti melalui perkataan 'a', 'an' atau 'the' yang mendahuluinya. Mengenal pasti subjek atau objek ayat dengan 'mengekstrak frasa nama' ialah tugas lazim dalam NLP apabila cuba memahami makna ayat.

✅ Dalam ayat “Saya tidak dapat menentukan waktunya, tempatnya, rupanya atau kata-katanya yang menjadi asas kepada perkara itu. Sudah terlalu lama berlalu. Saya sudah berada di tengah-tengahnya sebelum menyedari bahawa saya telah pun memulakannya.”, dapatkah anda mengenal pasti frasa namanya?

Dalam ayat `the quick red fox jumped over the lazy brown dog` terdapat 2 frasa nama: **musang merah yang pantas** dan **anjing coklat yang malas**.

### Analisis sentimen

Ayat atau teks boleh dianalisis untuk menentukan sentimen, atau sejauh mana ia *positif* atau *negatif* . Sentimen diukur berdasarkan *polariti* dan *objektiviti/subjektiviti*. Polariti diukur daripada -1.0 hingga 1.0 (daripada negatif hingga positif) dan 0.0 hingga 1.0 (daripada paling objektif hingga paling subjektif).

✅ Kemudian, anda akan belajar bahawa terdapat pelbagai cara untuk menentukan sentimen menggunakan pembelajaran mesin. Salah satu caranya ialah menyediakan senarai perkataan dan frasa yang dikategorikan oleh pakar manusia sebagai positif atau negatif, kemudian menggunakan model itu pada teks untuk mengira skor polariti. Dapatkah anda lihat bagaimana cara ini boleh berfungsi dalam sesetengah keadaan tetapi kurang berkesan dalam keadaan lain?

Alat NLP mempelajari corak daripada teks yang digunakan untuk membinanya, maka alat tersebut mungkin berfungsi secara berbeza mengikut bahasa, dialek dan konteks budaya. Skor sentimen mungkin terlepas sarkasme, simpulan bahasa, penafian atau konteks perbualan. Anggap skor itu sebagai petunjuk untuk diterokai, bukan sebagai penilaian terhadap seseorang.

### Infleksi

Infleksi membolehkan anda mengambil sesuatu perkataan dan mendapatkan bentuk tunggal atau jamaknya.

### Lematisasi

Sesuatu *lema* ialah kata dasar atau kata entri bagi sekumpulan perkataan, contohnya *terbang*, *terbang*, *sedang terbang* mempunyai lema kata kerja *terbang*.

Terdapat juga pangkalan data berguna untuk penyelidik NLP, khususnya:

### WordNet

[WordNet](https://wordnet.princeton.edu/) ialah pangkalan data perkataan, sinonim, antonim dan banyak lagi butiran bagi setiap perkataan dalam pelbagai bahasa. Pangkalan data ini amat berguna apabila cuba membina terjemahan, penyemak ejaan atau sebarang jenis alat bahasa.

## Pustaka NLP

Nasib baik, anda tidak perlu membina sendiri semua teknik ini kerana terdapat pustaka Python yang sangat baik dan memudahkan pembangun yang tidak mengkhusus dalam pemprosesan bahasa semula jadi atau pembelajaran mesin untuk menggunakannya. Pelajaran seterusnya merangkumi lebih banyak contoh, tetapi di sini anda akan mempelajari beberapa contoh berguna untuk membantu anda dengan tugasan seterusnya.

### Latihan - menggunakan `TextBlob` pustaka

Mari kita gunakan pustaka bernama TextBlob kerana pustaka ini mengandungi API berguna untuk melaksanakan tugas-tugas sebegini. TextBlob “berdiri di atas bahu gergasi [NLTK](https://nltk.org) dan [pattern](https://github.com/clips/pattern), serta serasi dengan kedua-duanya.” API ini turut merangkumi sejumlah besar ML.

> Nota: Panduan [Mula Pantas](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) yang berguna tersedia untuk TextBlob dan disyorkan kepada pembangun Python yang berpengalaman 

Apabila cuba mengenal pasti *frasa nama*, TextBlob menyediakan beberapa pilihan pengekstrak untuk mencari frasa nama. 

1. Lihatlah `ConllExtractor`.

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

    > Apa yang sedang berlaku di sini? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) ialah “Pengekstrak frasa nama yang menggunakan penghuraian cebisan yang dilatih dengan korpus latihan ConLL-2000.” ConLL-2000 merujuk kepada Persidangan Pembelajaran Bahasa Semula Jadi Pengiraan tahun 2000. Setiap tahun, persidangan itu menganjurkan bengkel untuk menangani masalah NLP yang sukar; pada tahun 2000, masalahnya ialah pengelompokan kata nama. Model dilatih menggunakan Wall Street Journal, dengan “bahagian 15–18 sebagai data latihan (211727 token) dan bahagian 20 sebagai data ujian (47377 token)”. Anda boleh membaca [kertas kerja tugasan bersama](https://aclanthology.org/W00-0726/) dan [hasilnya](https://ifarm.nl/erikt/research/np-chunking.html).

### Cabaran - menambah baik bot anda dengan NLP

Dalam pelajaran sebelumnya, anda membina bot soal jawab yang sangat ringkas. Kini, anda akan menjadikan Marvin lebih bersimpati dengan menganalisis sentimen input anda dan memaparkan respons yang sepadan dengan sentimen itu. Anda juga perlu mengenal pasti satu `noun_phrase` dan bertanya tentangnya.

Langkah-langkah untuk membina bot perbualan yang lebih baik:

1. Paparkan arahan yang menerangkan cara pengguna berinteraksi dengan bot
2. Mulakan gelung 
   1. Terima input pengguna
   2. Jika pengguna meminta untuk keluar, keluar
   3. Proses input pengguna dan tentukan respons sentimen yang sesuai
   4. Jika frasa nama dikesan dalam sentimen, jadikannya bentuk jamak dan minta input lanjut tentang topik itu
   5. Paparkan respons
3. kembali ke langkah 2

Berikut ialah cebisan kod untuk menentukan sentimen menggunakan TextBlob. Perhatikan bahawa hanya terdapat empat *tahap* respons sentimen (anda boleh menambah lagi jika mahu):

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

Berikut ialah contoh output untuk panduan anda (input pengguna terdapat pada baris yang bermula dengan >):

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

Satu penyelesaian yang mungkin untuk tugasan ini ialah [di sini](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Semakan Pengetahuan

1. Adakah anda rasa respons yang bersimpati itu akan “memperdaya” seseorang sehingga menyangka bot tersebut benar-benar memahaminya?
2. Adakah mengenal pasti frasa nama menjadikan bot lebih “meyakinkan”?
3. Mengapakah mengekstrak “frasa nama” daripada ayat berguna?

---

Laksanakan bot dalam semakan pengetahuan sebelumnya dan uji pada seorang rakan. Bolehkah bot itu memperdaya mereka? Bolehkah anda menjadikan bot anda lebih “meyakinkan”?

## 🚀Cabaran

Pilih satu tugasan dalam semakan pengetahuan sebelumnya dan cuba laksanakannya. Uji bot itu pada seorang rakan. Bolehkah bot itu memperdaya mereka? Bolehkah anda menjadikan bot anda lebih “meyakinkan”?

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Ulasan & Pembelajaran Kendiri

Dalam beberapa pelajaran seterusnya, anda akan belajar lebih lanjut tentang analisis sentimen. Kaji teknik menarik ini melalui artikel seperti yang berikut di [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Tugasan 

[Jadikan bot membalas](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->