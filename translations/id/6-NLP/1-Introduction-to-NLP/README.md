# Pengantar pemrosesan bahasa alami

Pelajaran ini membahas sejarah singkat dan konsep penting tentang *pemrosesan bahasa alami*, subbidang dari *linguistik komputasional*.

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Pengantar

NLP, sebutan yang umum digunakan, merupakan salah satu bidang paling dikenal yang menerapkan pembelajaran mesin dan menggunakannya dalam perangkat lunak produksi.

✅ Dapatkah Anda memikirkan perangkat lunak yang Anda gunakan setiap hari dan mungkin menyertakan NLP? Bagaimana dengan program pengolah kata atau aplikasi seluler yang rutin Anda gunakan?

Anda akan mempelajari:

- **Gagasan tentang bahasa**. Bagaimana bahasa berkembang dan apa saja bidang studi utamanya.
- **Definisi dan konsep**. Anda juga akan mempelajari definisi dan konsep tentang cara komputer memproses teks, termasuk penguraian, tata bahasa, serta pengidentifikasian kata benda dan kata kerja. Ada beberapa tugas pemrograman dalam pelajaran ini, dan sejumlah konsep penting diperkenalkan untuk dipelajari pemrogramannya dalam pelajaran-pelajaran selanjutnya.

## Linguistik komputasional

Linguistik komputasional adalah bidang penelitian dan pengembangan yang telah berlangsung selama beberapa dekade. Bidang ini mempelajari cara komputer dapat bekerja dengan bahasa, bahkan memahami, menerjemahkan, dan berkomunikasi menggunakan bahasa. Pemrosesan bahasa alami (NLP) adalah bidang terkait yang berfokus pada cara komputer memproses bahasa "alami", atau bahasa manusia.

### Contoh - dikte di ponsel

Jika Anda pernah mendiktekan sesuatu ke ponsel alih-alih mengetik, atau mengajukan pertanyaan kepada asisten virtual, ucapan Anda diubah menjadi bentuk teks lalu diproses atau *diuraikan* berdasarkan bahasa yang Anda ucapkan. Kata kunci yang terdeteksi kemudian diproses ke dalam format yang dapat dipahami dan ditindaklanjuti oleh ponsel atau asisten.

![pemahaman](../../../../translated_images/id/comprehension.619708fc5959b0f6.webp)
> Pemahaman linguistik yang sesungguhnya sulit dicapai! Gambar oleh [Jen Looper](https://twitter.com/jenlooper)

### Bagaimana teknologi ini dapat diwujudkan?

Hal ini dimungkinkan karena seseorang menulis program komputer untuk melakukannya. Beberapa dekade lalu, sejumlah penulis fiksi ilmiah memperkirakan bahwa orang-orang akan lebih sering berbicara dengan komputer mereka, dan komputer akan selalu memahami dengan tepat maksud mereka. Sayangnya, ternyata masalah ini lebih sulit daripada yang dibayangkan banyak orang. Meski kini jauh lebih dipahami, masih ada tantangan besar untuk mencapai pemrosesan bahasa alami yang "sempurna" dalam memahami makna kalimat. Masalah ini sangat sulit terutama dalam memahami humor atau mendeteksi emosi seperti sarkasme dalam sebuah kalimat.

Pada titik ini, Anda mungkin teringat pelajaran sekolah ketika guru membahas bagian-bagian tata bahasa dalam kalimat. Di beberapa negara, siswa diajarkan tata bahasa dan linguistik sebagai mata pelajaran khusus, tetapi di banyak negara, topik-topik ini disertakan sebagai bagian dari pembelajaran bahasa: baik bahasa pertama Anda di sekolah dasar (belajar membaca dan menulis) dan mungkin bahasa kedua di jenjang menengah atau sekolah menengah. Jangan khawatir jika Anda bukan ahli dalam membedakan kata benda dari kata kerja atau kata keterangan dari kata sifat!

Jika Anda kesulitan membedakan antara *bentuk kini sederhana* dan *bentuk kini progresif*, Anda tidak sendirian. Ini merupakan hal yang sulit bagi banyak orang, bahkan penutur asli suatu bahasa. Kabar baiknya, komputer sangat mahir menerapkan aturan formal, dan Anda akan belajar menulis kode yang dapat *menguraikan* kalimat seperti manusia. Tantangan yang lebih besar, yang akan Anda pelajari nanti, adalah memahami *makna*, dan *sentimen*, sebuah kalimat.

## Prasyarat

Prasyarat utama untuk pelajaran ini adalah kemampuan membaca dan memahami bahasa yang digunakan dalam pelajaran ini. Tidak ada soal matematika atau persamaan yang perlu diselesaikan. Meskipun penulis asli menulis pelajaran ini dalam bahasa Inggris, pelajaran ini juga diterjemahkan ke bahasa lain, jadi Anda mungkin sedang membaca terjemahan. Ada contoh yang menggunakan sejumlah bahasa berbeda (untuk membandingkan aturan tata bahasa yang berbeda dari berbagai bahasa). Aturan-aturan ini *tidak* diterjemahkan, tetapi teks penjelasannya diterjemahkan, sehingga maknanya seharusnya tetap jelas.

Untuk tugas pemrograman, Anda akan menggunakan Python dan contoh-contohnya menggunakan Python 3.8.

Di bagian ini, Anda akan memerlukan dan menggunakan:

- **Pemahaman Python 3**.  Pemahaman pemrograman dengan Python 3; pelajaran ini menggunakan masukan, perulangan, pembacaan file, dan larik.
- **Visual Studio Code + ekstensi**. Kita akan menggunakan Visual Studio Code dan ekstensi Python-nya. Anda juga dapat menggunakan IDE Python pilihan Anda.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) adalah pustaka pemrosesan teks sederhana untuk Python. Ikuti petunjuk di situs TextBlob untuk memasangnya di sistem Anda (pasang juga korpusnya, seperti yang ditunjukkan di bawah ini):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tips: Anda dapat menjalankan Python langsung di lingkungan VS Code. Lihat [dokumentasi](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) untuk informasi lebih lanjut.

## Berbicara dengan mesin

Sejarah upaya untuk membuat komputer memahami bahasa manusia telah berlangsung selama beberapa dekade, dan salah satu ilmuwan paling awal yang mempertimbangkan pemrosesan bahasa alami adalah *Alan Turing*.

### 'Tes Turing'

Saat Turing meneliti *kecerdasan buatan* pada tahun 1950-an, ia mempertimbangkan apakah suatu tes percakapan dapat dilakukan antara manusia dan komputer (melalui korespondensi tertulis) dengan manusia dalam percakapan tersebut tidak yakin apakah ia sedang berbicara dengan manusia lain atau komputer.

Jika, setelah percakapan berlangsung selama jangka waktu tertentu, manusia tersebut tidak dapat mengetahui apakah jawaban-jawaban itu berasal dari komputer, dapatkah komputer dianggap sedang *berpikir*?

### Inspirasi - 'permainan imitasi'

Gagasan ini berasal dari permainan pesta yang disebut *The Imitation Game* yang menempatkan seorang penanya sendirian di sebuah ruangan dan memberinya tugas untuk menentukan mana dari dua orang (di ruangan lain) yang masing-masing laki-laki dan perempuan. Penanya dapat mengirimkan catatan dan harus mencoba memikirkan pertanyaan yang jawabannya secara tertulis mengungkap jenis kelamin orang misterius tersebut. Tentu saja, para pemain di ruangan lain berusaha mengelabui penanya dengan menjawab pertanyaan sedemikian rupa agar menyesatkan atau membingungkannya, sembari tetap tampak menjawab dengan jujur.

### Mengembangkan Eliza

Pada tahun 1960-an, seorang ilmuwan MIT bernama *Joseph Weizenbaum* mengembangkan [*Eliza*](https://wikipedia.org/wiki/ELIZA), seorang "terapis" komputer yang akan mengajukan pertanyaan kepada manusia dan memberi kesan seolah-olah memahami jawabannya. Namun, meskipun Eliza dapat menguraikan kalimat dan mengenali konstruksi tata bahasa serta kata kunci tertentu untuk memberikan jawaban yang masuk akal, Eliza tidak dapat dikatakan *memahami* kalimat tersebut. Jika Eliza diberi kalimat dengan format "**Saya merasa** <u>sedih</u>" kalimat itu mungkin akan disusun ulang dan kata-katanya diganti untuk membentuk jawaban "Sudah berapa lama **Anda merasa** <u>sedih</u>". 

Hal ini memberi kesan bahwa Eliza memahami pernyataan tersebut dan mengajukan pertanyaan lanjutan, padahal sebenarnya Eliza mengubah bentuk waktu dan menambahkan beberapa kata. Jika Eliza tidak dapat mengenali kata kunci yang memiliki jawaban, Eliza akan memberikan jawaban acak yang mungkin cocok untuk banyak pernyataan berbeda. Eliza dapat dengan mudah dikelabui. Misalnya, jika pengguna menulis "**Anda adalah** sebuah <u>sepeda</u>" Eliza mungkin menjawab "Sudah berapa lama **saya menjadi** sebuah <u>sepeda</u>?", alih-alih memberikan jawaban yang lebih masuk akal.

[![Mengobrol dengan Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Klik gambar di atas untuk menonton video tentang program ELIZA yang asli

> Catatan: Anda dapat membaca deskripsi asli tentang [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) yang diterbitkan pada tahun 1966 jika memiliki akun ACM. Sebagai alternatif, baca tentang Eliza di [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Latihan - membuat bot percakapan sederhana

Bot percakapan, seperti Eliza, adalah program yang meminta masukan dari pengguna dan tampak memahami serta menanggapinya dengan cerdas. Tidak seperti Eliza, bot kita tidak akan memiliki beberapa aturan yang membuatnya tampak mampu melakukan percakapan cerdas. Sebaliknya, bot kita hanya memiliki satu kemampuan: melanjutkan percakapan dengan jawaban acak yang mungkin cocok untuk hampir semua percakapan sederhana.

### Rencana

Langkah-langkah untuk membuat bot percakapan:

1. Cetak petunjuk yang menjelaskan cara pengguna berinteraksi dengan bot
2. Mulai perulangan
   1. Terima masukan dari pengguna
   2. Jika pengguna meminta untuk keluar, akhiri perulangan
   3. Proses masukan pengguna dan tentukan jawaban (dalam hal ini, jawaban dipilih secara acak dari daftar kemungkinan jawaban umum)
   4. Cetak jawaban
3. kembali ke langkah 2

### Membuat bot

Sekarang, mari kita buat botnya. Kita akan mulai dengan menentukan beberapa frasa.

1. Buat bot ini sendiri dengan Python menggunakan jawaban acak berikut:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Berikut contoh keluaran sebagai panduan (masukan pengguna terdapat pada baris yang diawali dengan `>`):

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

    Salah satu kemungkinan solusi untuk tugas ini adalah [di sini](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Tantangan

Pilih salah satu bagian "berhenti sejenak dan renungkan" di atas, lalu coba terapkan dalam kode atau tuliskan solusinya di atas kertas menggunakan pseudokode.

Dalam pelajaran berikutnya, Anda akan mempelajari sejumlah pendekatan lain untuk menguraikan bahasa alami dan menggunakan pembelajaran mesin.

## [Kuis setelah pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Tinjauan & Belajar Mandiri

Cermati referensi di bawah ini untuk bacaan lebih lanjut.

### Referensi

1. Schubert, Lenhart, "Linguistik Komputasional", *Ensiklopedia Filsafat Stanford* (Edisi Musim Semi 2020), Edward N. Zalta (ed.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Universitas Princeton, "Tentang WordNet." [WordNet](https://wordnet.princeton.edu/). Universitas Princeton. 2010. 

## Tugas 

[Cari bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->