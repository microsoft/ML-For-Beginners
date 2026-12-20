# Penerjemahan dan analisis sentimen dengan ML

Dalam pelajaran sebelumnya, Anda telah mempelajari cara membuat bot dasar menggunakan `TextBlob`, sebuah pustaka yang menyematkan ML di balik layar untuk melakukan tugas NLP dasar seperti ekstraksi frasa nomina. Tantangan penting lainnya dalam linguistik komputasional adalah _penerjemahan_ kalimat dari satu bahasa lisan atau tulisan ke bahasa lainnya.

## [Kuis pra-pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Penerjemahan adalah masalah yang sangat sulit, ditambah lagi ada ribuan bahasa dan masing-masing dapat memiliki aturan tata bahasa yang sangat berbeda. Salah satu pendekatannya adalah mengubah aturan tata bahasa formal suatu bahasa, seperti bahasa Inggris, menjadi struktur yang tidak bergantung pada bahasa, lalu menerjemahkannya dengan mengubahnya kembali ke bahasa lain. Pendekatan ini berarti Anda akan melakukan langkah-langkah berikut:

1. **Identifikasi**. Identifikasi atau beri label pada kata-kata dalam bahasa masukan sebagai nomina, verba, dan sebagainya.
2. **Buat terjemahan**. Hasilkan terjemahan langsung untuk setiap kata dalam format bahasa sasaran.

### Contoh kalimat, dari bahasa Inggris ke bahasa Irlandia

Dalam bahasa 'Inggris', kalimat _Saya merasa bahagia_ terdiri atas tiga kata dengan urutan:

- **subjek** (saya)
- **verba** (merasa)
- **adjektiva** (bahagia)

Namun, dalam bahasa 'Irlandia', kalimat yang sama memiliki struktur tata bahasa yang sangat berbeda—emosi seperti "*bahagia*" atau "*sedih*" diungkapkan sebagai sesuatu yang berada *pada* diri Anda.

Ungkapan bahasa Inggris `I feel happy` dalam bahasa Irlandia menjadi `Tá athas orm`. Sebuah *harfiah* terjemahan akan menjadi `Happy is upon me`.

Penutur bahasa Irlandia yang menerjemahkan ke bahasa Inggris akan mengatakan `I feel happy`, bukan `Happy is upon me`, karena mereka memahami makna kalimatnya, meskipun kata-kata dan struktur kalimatnya berbeda.

Urutan formal kalimat dalam bahasa Irlandia adalah:

- **verba** (Tá atau adalah)
- **adjektiva** (áthas, atau bahagia)
- **subjek** (orm, atau pada diri saya)

## Penerjemahan

Program penerjemah sederhana mungkin hanya menerjemahkan kata-kata dan mengabaikan struktur kalimat.

✅ Jika saat dewasa Anda pernah belajar bahasa kedua (atau bahasa ketiga maupun lebih) Anda mungkin memulai dengan berpikir dalam bahasa ibu, menerjemahkan konsep kata demi kata di dalam pikiran ke bahasa kedua, lalu mengucapkan terjemahannya. Hal ini serupa dengan yang dilakukan program penerjemah komputer sederhana. Penting untuk melewati tahap ini agar fasih!

Penerjemahan sederhana menghasilkan terjemahan yang buruk (dan terkadang menggelikan) : `I feel happy` diterjemahkan secara harfiah menjadi `Mise bhraitheann athas` dalam bahasa Irlandia. Artinya (secara harfiah) `me feel happy` dan bukan kalimat bahasa Irlandia yang benar. Meskipun bahasa Inggris dan Irlandia dituturkan di dua pulau yang berdekatan, keduanya sangat berbeda dan memiliki struktur tata bahasa yang berbeda.

> Anda dapat menonton beberapa video tentang tradisi linguistik Irlandia, seperti [video ini](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Pendekatan pembelajaran mesin

Sejauh ini, Anda telah mempelajari pendekatan pemrosesan bahasa alami yang menggunakan aturan formal. Pendekatan lainnya adalah mengabaikan makna kata-kata dan _alih-alih menggunakan pembelajaran mesin untuk mendeteksi pola_. Pendekatan ini dapat digunakan dalam penerjemahan jika Anda memiliki banyak teks (sebuah *korpus*) atau teks (*korpus-korpus*) dalam bahasa sumber dan bahasa sasaran.

Misalnya, pertimbangkan kasus novel berjudul *Pride and Prejudice*, sebuah novel terkenal berbahasa Inggris yang ditulis oleh Jane Austen pada tahun 1813. Jika Anda membandingkan buku dalam bahasa Inggris dengan terjemahan manusianya dalam bahasa *Prancis*, Anda dapat mendeteksi frasa dalam satu bahasa yang _diterjemahkan secara idiomatis_ ke bahasa lainnya. Anda akan melakukannya sebentar lagi.

Misalnya, ketika frasa bahasa Inggris seperti `I have no money` diterjemahkan secara harfiah ke bahasa Prancis, hasilnya mungkin menjadi `Je n'ai pas de monnaie`. "Monnaie" adalah 'false cognate' yang membingungkan dalam bahasa Prancis, karena 'money' dan 'monnaie' tidak bersinonim. Terjemahan yang lebih baik yang mungkin dibuat manusia adalah `Je n'ai pas d'argent`, karena makna bahwa Anda tidak punya uang tersampaikan dengan lebih baik (daripada 'uang receh', yang merupakan arti 'monnaie').

![monnaie](../../../../translated_images/id/monnaie.606c5fa8369d5c3b.webp)

> Gambar oleh [Jen Looper](https://twitter.com/jenlooper)

Jika model ML memiliki cukup banyak terjemahan buatan manusia sebagai dasar untuk membangun model, model tersebut dapat meningkatkan akurasi terjemahan dengan mengenali pola umum dalam teks yang sebelumnya telah diterjemahkan oleh penutur ahli kedua bahasa.

### Latihan opsional - penerjemahan mesin

`TextBlob.translate()` telah dihapus di TextBlob 0.18.0. Latihan analisis sentimen lokal di bawah ini menggunakan `TextBlob` dan tidak memerlukan layanan penerjemahan. Jika ingin menjelajahi penerjemahan mesin, Anda dapat menggunakan `GoogleTranslator` dari pustaka `deep-translator` .

Penerjemahan langsung bersifat opsional. Jika Anda memiliki akses internet dan Google Translate tersedia, instal pustaka-pustaka tersebut di lingkungan Python aktif Anda:

```bash
python -m pip install deep-translator textblob
```

Cobalah baris pertama yang terkenal dari **Pride and Prejudice**. Menjalankan contoh ini akan mengirim kalimat ke layanan penerjemahan eksternal Google, jadi gunakan hanya teks Jane Austen yang telah diterbitkan ini, jangan pernah gunakan teks pribadi, rahasia, atau sensitif:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate dapat menghasilkan terjemahan seperti: "C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!". Ini adalah contoh ilustratif, bukan keluaran dari proses yang Anda jalankan saat ini; keluaran persisnya dapat berubah seiring pembaruan layanan.

Bandingkan dengan terjemahan buku berbahasa Prancis tahun 1932 oleh V. Leconte dan Ch. Pressoir:

"C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles."

Versi tahun 1932 memuat perincian yang tidak ada dalam kalimat aslinya. Gunakan contoh-contoh ini untuk mempertimbangkan bagaimana pilihan penerjemahan dapat memengaruhi makna dan konteks; terjemahan mesin maupun manusia tidak selalu lebih baik.

> Apa yang terjadi di sini? Di balik layar, `GoogleTranslator` menggunakan Google Translate, AI canggih yang mampu mengurai jutaan frasa untuk memprediksi rangkaian kata terbaik bagi tugas yang sedang dikerjakan. Contoh ini memerlukan koneksi internet, tetapi tidak memerlukan kunci API. Teks akan dikirim ke layanan eksternal, jadi jangan gunakan teks sensitif atau pribadi. Ketersediaan layanan dan batas laju dapat memengaruhi latihan ini.

Jika Anda tidak dapat mengakses Google Translate, atau layanan itu tidak tersedia atau terkena batas laju, lewati contoh langsung ini dan gunakan dua contoh di atas. Anda tidak perlu memahami bahasa Prancis atau memasang pustaka: kalimat bahasa Inggris tersebut menyatakan bahwa seorang pria kaya yang belum menikah diharapkan menginginkan seorang istri. Bagian tahun 1932 melanjutkan dengan menggambarkan para tetangga yang menganggapnya sebagai calon suami bagi putri-putri mereka. Konteks ini membantu Anda membahas makna, tetapi panjang teks saja tidak menunjukkan akurasi atau nada. Kemudian pertimbangkan:

- Gagasan apa dari kalimat bahasa Inggris yang muncul dalam masing-masing contoh? Gagasan tambahan apa yang muncul dalam bagian tahun 1932?
- Bagaimana konteks tambahan itu memengaruhi makna dan akurasi?
- Apa yang dapat Anda amati tentang panjang dan susunan frasa? Penilaian mana tentang makna persis atau nada yang memerlukan pemahaman bahasa Prancis?
- Apakah penambahan perincian otomatis membuat terjemahan menjadi lebih baik? Mengapa ya atau mengapa tidak?

✅ Jika penerjemahan langsung tersedia, cobalah beberapa kalimat lagi. Bandingkan hasilnya dengan contoh yang diberikan, dan diskusikan kapan pilihan penerjemahan yang berbeda mungkin berguna.

## Analisis sentimen

Bidang lain yang dapat ditangani dengan sangat baik oleh pembelajaran mesin adalah analisis sentimen. Pendekatan sentimen tanpa ML adalah mengidentifikasi kata dan frasa yang 'positif' dan 'negatif'. Kemudian, untuk teks baru, hitung nilai total kata-kata positif, negatif, dan netral untuk mengidentifikasi sentimen keseluruhan. 

Pendekatan ini mudah dikelabui, seperti yang mungkin Anda lihat dalam tugas Marvin—kalimat `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` ini menyampaikan sentimen sarkastis dan negatif, tetapi algoritme sederhana mendeteksi 'hebat', 'luar biasa', dan 'senang' sebagai hal positif serta 'sia-sia', 'hilang', dan 'gelap' sebagai hal negatif. Sentimen keseluruhan dipengaruhi oleh kata-kata yang saling bertentangan ini.

✅ Berhentilah sejenak dan pikirkan bagaimana kita sebagai manusia menyampaikan sarkasme. Intonasi memainkan peran besar. Cobalah mengucapkan frasa "Wah, film itu keren sekali" dengan cara yang berbeda untuk mengetahui bagaimana suara Anda menyampaikan makna.

### Pendekatan ML

Pendekatan ML adalah mengumpulkan secara manual kumpulan teks positif dan negatif—cuitan, ulasan film, atau apa pun yang diberi skor oleh manusia *serta* pendapat tertulis. Kemudian, teknik NLP dapat diterapkan pada pendapat dan skor tersebut agar pola-pola muncul (misalnya, ulasan film positif cenderung lebih sering memuat frasa 'layak mendapat Oscar' daripada ulasan film negatif, atau ulasan restoran positif lebih sering menyebut 'adiboga' daripada 'menjijikkan').

> ⚖️ **Contoh**: Jika Anda bekerja di kantor seorang politikus dan ada undang-undang baru yang sedang dibahas, konstituen mungkin mengirim surel ke kantor tersebut untuk mendukung atau menentang undang-undang itu. Katakanlah Anda ditugaskan membaca surel-surel tersebut dan memilahnya menjadi dua tumpukan, *mendukung* dan *menentang*. Jika ada banyak surel, Anda mungkin kewalahan saat mencoba membaca semuanya. Bukankah akan menyenangkan jika bot dapat membaca semuanya untuk Anda, memahaminya, lalu memberi tahu tumpukan mana yang sesuai untuk setiap surel? 
> 
> Salah satu cara untuk melakukannya adalah dengan menggunakan Pembelajaran Mesin. Anda akan melatih model dengan sebagian *surel yang menentang* dan sebagian *surel yang mendukung* . Model akan cenderung mengaitkan frasa dan kata dengan sisi yang menentang atau mendukung, *tetapi model tidak akan memahami isi apa pun*, hanya mengenali bahwa kata dan pola tertentu lebih mungkin muncul dalam surel yang *menentang* atau *mendukung* . Anda dapat mengujinya dengan beberapa surel yang tidak digunakan untuk melatih model dan melihat apakah kesimpulannya sama dengan kesimpulan Anda. Setelah puas dengan akurasi model, Anda dapat memproses surel-surel selanjutnya tanpa perlu membaca satu per satu.

✅ Apakah proses ini terdengar seperti proses yang pernah Anda gunakan dalam pelajaran sebelumnya?

## Latihan - kalimat sentimen

Sentimen diukur dengan *polaritas* dari -1 hingga 1; -1 berarti sentimen paling negatif dan 1 berarti sentimen paling positif. Sentimen juga diukur dengan skor 0–1 untuk objektivitas (0) dan subjektivitas (1).

Lihat kembali novel Jane Austen *Pride and Prejudice*. Teksnya tersedia di sini di [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Contoh di bawah menunjukkan program singkat yang menganalisis sentimen kalimat pertama dan terakhir dari buku tersebut, lalu menampilkan polaritas sentimen dan skor/objektivitasnya.

Latihan ini dijalankan secara lokal dengan TextBlob, yang disertakan dalam [persyaratan kursus](../../../../requirements.txt). Jika Anda hanya mengerjakan latihan ini, instal dengan `python -m pip install textblob` di lingkungan aktif Anda. Anda tidak memerlukan unduhan buku atau `deep-translator` untuk menilai kedua kalimat ini.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Baca nilai `polarity` dan `subjectivity` yang ditampilkan di samping setiap kalimat. Kalimat mana yang dinilai lebih positif oleh TextBlob? Bandingkan pilihannya dengan pembacaan Anda terhadap kata-kata *keberuntungan* dan *rasa terima kasih yang sebesar-besarnya*.

## Tantangan - periksa polaritas sentimen

Tugas Anda adalah menentukan, menggunakan polaritas sentimen, apakah *Pride and Prejudice* memiliki lebih banyak kalimat yang sepenuhnya positif daripada kalimat yang sepenuhnya negatif. Untuk tugas ini, Anda boleh menganggap skor polaritas 1 atau -1 masing-masing sebagai benar-benar positif atau negatif.

**Langkah-langkah:**

1. Pilih **Teks Biasa UTF-8** di [halaman buku Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Simpan sebagai `pride.txt` di samping notebook yang akan Anda jalankan. Hapus metadata di awal dan akhir, sisakan hanya teks buku. Untuk latihan yang menggunakan seluruh buku ini, TextBlob juga memerlukan tokenizer kalimat bahasa Inggris dari NLTK: jalankan `python -m nltk.downloader punkt_tab` sekali di lingkungan aktif Anda.
2. Buka file di Python dan ekstrak isinya sebagai string
3. Buat TextBlob menggunakan string buku tersebut
4. Analisis setiap kalimat dalam buku di dalam loop
   1. Jika polaritasnya 1 atau -1, simpan kalimat tersebut dalam larik atau daftar pesan positif atau negatif
5. Pada akhirnya, cetak semua kalimat positif dan negatif (secara terpisah) beserta jumlah masing-masing.

Berikut contoh [solusi](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Pemeriksaan Pemahaman

1. Sentimen didasarkan pada kata-kata yang digunakan dalam kalimat, tetapi apakah kode tersebut *memahami* kata-katanya?
2. Menurut Anda, apakah polaritas sentimennya akurat, atau dengan kata lain, apakah Anda *setuju* dengan skor-skor tersebut?
   1. Secara khusus, apakah Anda setuju atau tidak setuju dengan polaritas yang benar-benar **positif** dari kalimat-kalimat berikut?
      * “Ayah yang hebat sekali yang kalian miliki, Nak!,” katanya setelah pintu tertutup.
      * “Saya kira pemeriksaan Anda terhadap Mr. Darcy sudah selesai,” kata Miss Bingley; “dan, boleh saya tahu, bagaimana hasilnya?” “Saya benar-benar yakin bahwa Mr. Darcy tidak memiliki kekurangan.
      * Betapa luar biasanya hal-hal semacam ini terjadi!
      * Saya sangat tidak menyukai hal semacam itu.
      * Charlotte adalah pengelola yang hebat, saya yakin.
      * “Ini sungguh menyenangkan!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. 3 kalimat berikut diberi skor sentimen positif mutlak, tetapi setelah dibaca dengan saksama, kalimat-kalimat tersebut tidaklah positif. Mengapa analisis sentimen menganggapnya sebagai kalimat positif?
      * Aku akan sangat bahagia saat ia selesai tinggal di Netherfield!” “Aku berharap bisa mengatakan sesuatu untuk menghiburmu,” jawab Elizabeth; “tetapi itu sepenuhnya di luar kemampuanku.
      * Seandainya saja aku bisa melihatmu bahagia!
      * Kesusahan kita sangat besar, Lizzy sayang.
   3. Apakah kamu setuju atau tidak setuju bahwa **negatif** polaritas kalimat-kalimat berikut bersifat mutlak?
      - Semua orang muak dengan kesombongannya.
      - “Aku ingin tahu bagaimana sikapnya di antara orang asing.” “Kalau begitu, kau akan mendengarnya—tetapi bersiaplah untuk sesuatu yang sangat mengerikan.”
      - Jeda itu terasa mengerikan bagi Elizabeth.
      - Itu akan mengerikan!

✅ Semua penggemar Jane Austen pasti paham bahwa ia kerap menggunakan buku-bukunya untuk mengkritik sisi-sisi masyarakat era Regency Inggris yang lebih konyol. Elizabeth Bennett, tokoh utama dalam *Pride and Prejudice*, adalah pengamat sosial yang tajam (seperti sang penulis) dan bahasanya sering kali sarat nuansa. Bahkan Mr. Darcy (tokoh pujaan dalam cerita) mencatat penggunaan bahasa Elizabeth yang jenaka dan menggoda: "Aku sudah cukup lama mengenalmu hingga tahu bahwa kau sangat menikmati sesekali mengungkapkan pendapat yang sebenarnya bukan pendapatmu sendiri."

---

## 🚀Tantangan

Bisakah kamu membuat Marvin lebih baik lagi dengan mengekstrak fitur lain dari masukan pengguna?

## [Kuis setelah kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Tinjauan & Belajar Mandiri

Ada banyak cara untuk memperkirakan sentimen dari teks. Pikirkan aplikasi bisnis yang mungkin menggunakan teknik ini dan bagaimana hasilnya bisa meleset. Lihat kembali *Pride and Prejudice* contoh-contoh di atas: konteks atau nuansa apa yang luput dari skor berbasis kata?

## Tugas 

[Lisensi puitis](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->