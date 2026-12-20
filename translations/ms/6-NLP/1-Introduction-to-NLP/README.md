# Pengenalan kepada pemprosesan bahasa semula jadi

Pelajaran ini merangkumi sejarah ringkas dan konsep penting *pemprosesan bahasa semula jadi*, subbidang *linguistik pengkomputeran*.

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Pengenalan

NLP, seperti yang lazim dikenali, ialah antara bidang paling terkenal yang menggunakan pembelajaran mesin dan telah diterapkan dalam perisian produksi.

✅ Bolehkah anda fikirkan perisian yang anda gunakan setiap hari yang mungkin mempunyai NLP terbina di dalamnya? Bagaimana pula dengan program pemprosesan perkataan atau aplikasi mudah alih yang kerap anda gunakan?

Anda akan mempelajari:

- **Idea tentang bahasa**. Cara bahasa berkembang dan bidang kajian utama yang wujud.
- **Takrifan dan konsep**. Anda juga akan mempelajari takrifan dan konsep tentang cara komputer memproses teks, termasuk penghurai, tatabahasa serta pengecaman kata nama dan kata kerja. Terdapat beberapa tugasan pengekodan dalam pelajaran ini, dan beberapa konsep penting diperkenalkan yang akan anda pelajari cara mengekodkannya dalam pelajaran seterusnya.

## Linguistik pengkomputeran

Linguistik pengkomputeran ialah bidang penyelidikan dan pembangunan yang telah dikaji selama berdekad-dekad, tentang cara komputer boleh bekerja dengan bahasa, malah memahami, menterjemah dan berkomunikasi menggunakan bahasa. Pemprosesan bahasa semula jadi (NLP) ialah bidang berkaitan yang menumpukan pada cara komputer boleh memproses bahasa “semula jadi”, atau bahasa manusia.

### Contoh - imlak telefon

Jika anda pernah mengimlak pada telefon dan bukannya menaip, atau bertanya soalan kepada pembantu maya, pertuturan anda telah ditukarkan kepada bentuk teks lalu diproses atau *diuraikan* daripada bahasa yang anda tuturkan. Kata kunci yang dikesan kemudiannya diproses kepada format yang boleh difahami dan ditindaklanjuti oleh telefon atau pembantu itu.

![pemahaman](../../../../translated_images/ms/comprehension.619708fc5959b0f6.webp)
> Pemahaman linguistik sebenar memang sukar! Imej oleh [Jen Looper](https://twitter.com/jenlooper)

### Bagaimanakah teknologi ini dapat diwujudkan?

Hal ini dapat dilakukan kerana seseorang telah menulis program komputer untuk melaksanakannya. Beberapa dekad lalu, sesetengah penulis fiksyen sains meramalkan bahawa orang ramai kebanyakannya akan bercakap dengan komputer mereka, dan komputer akan sentiasa memahami dengan tepat maksud mereka. Malangnya, masalah ini ternyata lebih sukar daripada yang dibayangkan ramai. Walaupun kini masalah ini jauh lebih difahami, masih terdapat cabaran besar untuk mencapai pemprosesan bahasa semula jadi yang “sempurna” dalam memahami maksud sesuatu ayat. Masalah ini amat sukar khususnya apabila perlu memahami humor atau mengesan emosi seperti sindiran dalam ayat.

Pada tahap ini, anda mungkin teringat akan kelas di sekolah apabila guru mengajar bahagian-bahagian tatabahasa dalam ayat. Di sesetengah negara, pelajar diajar tatabahasa dan linguistik sebagai mata pelajaran khusus, tetapi di banyak negara, topik ini disertakan sebagai sebahagian daripada pembelajaran bahasa: sama ada bahasa pertama anda di sekolah rendah (belajar membaca dan menulis) dan mungkin bahasa kedua di peringkat menengah, atau sekolah tinggi. Jangan bimbang jika anda bukan pakar dalam membezakan kata nama daripada kata kerja, atau kata keterangan daripada kata sifat!

Jika anda sukar memahami perbezaan antara *masa kini ringkas* dengan *masa kini berterusan*, anda tidak keseorangan. Perkara ini mencabar bagi ramai orang, termasuk penutur asli sesuatu bahasa. Berita baiknya, komputer sangat mahir menggunakan peraturan formal, dan anda akan belajar menulis kod yang boleh *menghurai* ayat seperti manusia. Cabaran lebih besar yang akan anda kaji kemudian ialah memahami *maksud*, dan *sentimen*, sesuatu ayat.

## Prasyarat

Prasyarat utama untuk pelajaran ini ialah kebolehan membaca dan memahami bahasa yang digunakan dalam pelajaran ini. Tiada masalah matematik atau persamaan yang perlu diselesaikan. Walaupun penulis asal menulis pelajaran ini dalam bahasa Inggeris, pelajaran ini juga telah diterjemahkan ke bahasa lain, jadi anda mungkin sedang membaca terjemahan. Terdapat contoh yang menggunakan beberapa bahasa berbeza (untuk membandingkan peraturan tatabahasa yang berbeza bagi bahasa-bahasa tersebut). Contoh ini *tidak* diterjemahkan, tetapi teks penerangannya diterjemahkan, jadi maksudnya sepatutnya jelas.

Untuk tugasan pengekodan, anda akan menggunakan Python dan contoh-contohnya menggunakan Python 3.8.

Dalam bahagian ini, anda memerlukan dan akan menggunakan:

- **Kefahaman Python 3**.  Kefahaman bahasa pengaturcaraan Python 3; pelajaran ini menggunakan input, gelung, pembacaan fail dan tatasusunan.
- **Visual Studio Code + sambungan**. Kami akan menggunakan Visual Studio Code dan sambungan Python-nya. Anda juga boleh menggunakan IDE Python pilihan anda.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) ialah pustaka pemprosesan teks ringkas untuk Python. Ikut arahan di laman TextBlob untuk memasangnya pada sistem anda (pasang juga korpus seperti yang ditunjukkan di bawah):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Petua: Anda boleh menjalankan Python secara terus dalam persekitaran VS Code. Rujuk [dokumentasi](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) untuk maklumat lanjut.

## Berkomunikasi dengan mesin

Sejarah usaha untuk membuat komputer memahami bahasa manusia bermula sejak beberapa dekad lalu, dan salah seorang saintis terawal yang mengkaji pemprosesan bahasa semula jadi ialah *Alan Turing*.

### “Ujian Turing”

Semasa Turing mengkaji *kecerdasan buatan* pada tahun 1950-an, beliau mempertimbangkan sama ada ujian perbualan boleh diberikan kepada manusia dan komputer (melalui surat-menyurat bertulis) yang menyebabkan manusia dalam perbualan itu tidak pasti sama ada mereka sedang berbual dengan manusia lain atau komputer.

Jika, selepas tempoh perbualan tertentu, manusia itu tidak dapat menentukan sama ada jawapan tersebut datang daripada komputer, bolehkah komputer itu dikatakan sedang *berfikir*?

### Inspirasi - “permainan penyamaran”

Idea ini tercetus daripada permainan parti yang dipanggil *The Imitation Game* yang menempatkan seorang penyoal bersendirian di dalam bilik dan menugaskannya untuk menentukan yang mana satu daripada dua orang (di bilik lain) masing-masing lelaki dan perempuan. Penyoal boleh menghantar nota dan perlu cuba memikirkan soalan yang jawapan bertulisnya dapat mendedahkan jantina orang yang tidak dikenalinya itu. Sudah tentu, pemain di bilik lain cuba memperdaya penyoal dengan menjawab soalan sedemikian rupa sehingga mengelirukan atau membingungkannya, sambil memberikan gambaran bahawa mereka menjawab dengan jujur.

### Membangunkan Eliza

Pada tahun 1960-an, seorang saintis MIT bernama *Joseph Weizenbaum* membangunkan [*Eliza*](https://wikipedia.org/wiki/ELIZA), iaitu “ahli terapi” komputer yang akan bertanya soalan kepada manusia dan memberikan gambaran seolah-olah memahami jawapan mereka. Walau bagaimanapun, walaupun Eliza boleh menghurai ayat serta mengenal pasti binaan tatabahasa dan kata kunci tertentu untuk memberikan jawapan yang munasabah, ia tidak boleh dikatakan *memahami* ayat itu. Jika Eliza diberikan ayat mengikut format "**Saya** <u>sedih</u>” ia mungkin menyusun semula dan menggantikan perkataan dalam ayat untuk membentuk jawapan “Sudah berapa lama **anda berasa** <u>sedih</u>". 

Hal ini memberikan gambaran bahawa Eliza memahami kenyataan itu dan bertanya soalan susulan, sedangkan sebenarnya ia mengubah kala dan menambahkan beberapa perkataan. Jika Eliza tidak dapat mengenal pasti kata kunci yang mempunyai jawapan, ia sebaliknya akan memberikan jawapan rawak yang mungkin sesuai untuk pelbagai kenyataan. Eliza mudah diperdaya; contohnya, jika pengguna menulis "**Anda ialah** sebuah <u>basikal</u>” ia mungkin menjawab “Sudah berapa lama **saya menjadi** sebuah <u>basikal</u>?”, dan bukannya memberikan jawapan yang lebih bernas.

[![Berbual dengan Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Klik imej di atas untuk menonton video tentang program ELIZA yang asal

> Nota: Anda boleh membaca huraian asal tentang [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) yang diterbitkan pada tahun 1966 jika anda mempunyai akaun ACM. Sebagai pilihan, baca tentang Eliza di [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Latihan - mengekod bot perbualan asas

Bot perbualan seperti Eliza ialah program yang mendapatkan input pengguna dan kelihatan seolah-olah memahami serta memberikan respons dengan bijak. Tidak seperti Eliza, bot kita tidak akan mempunyai beberapa peraturan yang membuatnya kelihatan seolah-olah mampu berbual dengan bijak. Sebaliknya, bot kita hanya mempunyai satu kebolehan, iaitu meneruskan perbualan dengan respons rawak yang mungkin sesuai dalam hampir semua perbualan ringkas.

### Rancangan

Langkah-langkah untuk membina bot perbualan:

1. Paparkan arahan yang menerangkan cara pengguna berinteraksi dengan bot
2. Mulakan gelung
   1. Terima input pengguna
   2. Jika pengguna meminta untuk keluar, tamatkan program
   3. Proses input pengguna dan tentukan respons (dalam kes ini, respons ialah pilihan rawak daripada senarai respons umum yang mungkin)
   4. Paparkan respons
3. Kembali ke langkah 2

### Membina bot

Mari kita bina bot ini sekarang. Kita akan bermula dengan mentakrifkan beberapa frasa.

1. Cipta bot ini sendiri dalam Python dengan respons rawak berikut:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Berikut ialah contoh output sebagai panduan (input pengguna berada pada baris yang bermula dengan `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    Satu penyelesaian yang mungkin untuk tugasan ini ialah [di sini](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Cabaran

Pilih salah satu unsur “berhenti dan pertimbangkan” di atas, kemudian cuba melaksanakannya dalam kod atau tulis penyelesaian di atas kertas menggunakan pseudokod.

Dalam pelajaran seterusnya, anda akan mempelajari beberapa pendekatan lain untuk menghurai bahasa semula jadi dan menggunakan pembelajaran mesin.

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Ulang Kaji & Pembelajaran Kendiri

Lihat rujukan di bawah untuk bahan bacaan lanjut.

### Rujukan

1. Schubert, Lenhart, “Linguistik Pengkomputeran”, *The Stanford Encyclopedia of Philosophy* (Edisi Musim Bunga 2020), Edward N. Zalta (penyunting), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University, “Perihal WordNet.” [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Tugasan 

[Cari bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->