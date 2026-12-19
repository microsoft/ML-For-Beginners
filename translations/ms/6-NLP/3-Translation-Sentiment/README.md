# Terjemahan dan analisis sentimen dengan ML

Dalam pelajaran terdahulu, anda telah belajar cara membina bot asas menggunakan `TextBlob`, sebuah pustaka yang menggunakan ML di sebalik tabir untuk melaksanakan tugas NLP asas seperti pengekstrakan frasa nama. Satu lagi cabaran penting dalam linguistik komputasi ialah _terjemahan yang tepat_ ayat daripada satu bahasa lisan atau tulisan kepada bahasa yang lain.

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Terjemahan ialah masalah yang sangat sukar, ditambah pula dengan hakikat bahawa terdapat beribu-ribu bahasa dan setiap satunya mungkin mempunyai peraturan tatabahasa yang sangat berbeza. Satu pendekatan adalah dengan menukar peraturan tatabahasa formal untuk satu bahasa, seperti bahasa Inggeris, kepada struktur yang tidak bergantung pada mana-mana bahasa, kemudian menterjemahkannya dengan menukarkannya semula kepada bahasa lain. Pendekatan ini bermakna anda akan mengambil langkah-langkah berikut:

1. **Pengenalpastian**. Kenal pasti atau tandakan perkataan dalam bahasa input sebagai kata nama, kata kerja dan sebagainya.
2. **Hasilkan terjemahan**. Hasilkan terjemahan langsung bagi setiap perkataan dalam format bahasa sasaran.

### Contoh ayat, daripada bahasa Inggeris kepada bahasa Ireland

Dalam bahasa Inggeris, ayat _Saya berasa gembira_ terdiri daripada tiga perkataan mengikut susunan:

- **subjek** (saya)
- **kata kerja** (berasa)
- **kata adjektif** (gembira)

Walau bagaimanapun, dalam bahasa Ireland, ayat yang sama mempunyai struktur tatabahasa yang sangat berbeza — emosi seperti "*gembira*" atau "*sedih*" dinyatakan sebagai berada *pada* diri anda.

Frasa bahasa Inggeris `I feel happy` dalam bahasa Ireland ialah `Tá athas orm`. Terjemahan *harfiah* ialah `Happy is upon me`.

Penutur bahasa Ireland yang menterjemah ke bahasa Inggeris akan berkata `I feel happy`, bukannya `Happy is upon me`, kerana mereka memahami maksud ayat tersebut, walaupun perkataan dan struktur ayatnya berbeza.

Susunan formal ayat dalam bahasa Ireland ialah:

- **kata kerja** (Tá atau is)
- **kata adjektif** (athas, atau gembira)
- **subjek** (orm, atau pada saya)

## Terjemahan

Program terjemahan naif mungkin hanya menterjemahkan perkataan, tanpa menghiraukan struktur ayat.

✅ Jika anda mempelajari bahasa kedua (atau bahasa ketiga dan seterusnya) semasa dewasa, anda mungkin bermula dengan berfikir dalam bahasa ibunda, menterjemahkan sesuatu konsep perkataan demi perkataan dalam fikiran ke bahasa kedua, kemudian menyebut terjemahan anda. Program komputer terjemahan naif melakukan sesuatu yang serupa. Penting untuk melepasi fasa ini supaya anda dapat menguasai bahasa dengan lancar.!

Terjemahan naif menghasilkan terjemahan yang buruk (dan kadangkala melucukan) : `I feel happy` diterjemahkan secara harfiah menjadi `Mise bhraitheann athas` dalam bahasa Ireland. Ini bermaksud (secara harfiah) `me feel happy` dan bukan ayat bahasa Ireland yang betul. Walaupun bahasa Inggeris dan bahasa Ireland dituturkan di dua pulau yang berjiran rapat, kedua-duanya ialah bahasa yang sangat berbeza dengan struktur tatabahasa yang berlainan.

> Anda boleh menonton beberapa video tentang tradisi linguistik Ireland seperti [video ini](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Pendekatan pembelajaran mesin

Setakat ini, anda telah mempelajari pendekatan pemprosesan bahasa semula jadi yang menggunakan peraturan formal. Pendekatan lain ialah mengabaikan makna perkataan dan _sebaliknya menggunakan pembelajaran mesin untuk mengesan corak_. Kaedah ini boleh berkesan untuk terjemahan jika anda mempunyai banyak teks (sebuah *korpus*) atau teks (*korpus-korpus*) dalam kedua-dua bahasa sumber dan bahasa sasaran.

Sebagai contoh, pertimbangkan *Pride and Prejudice*, sebuah novel Inggeris terkenal yang ditulis oleh Jane Austen pada tahun 1813. Jika anda merujuk buku itu dalam bahasa Inggeris dan terjemahan manusia buku tersebut dalam bahasa *Perancis*, anda boleh mengesan frasa dalam satu bahasa yang _diterjemahkan secara idiomatik_ ke bahasa yang satu lagi. Anda akan melakukannya sebentar lagi.

Sebagai contoh, apabila frasa bahasa Inggeris seperti `I have no money` diterjemahkan secara harfiah ke bahasa Perancis, hasilnya mungkin `Je n'ai pas de monnaie`. “Monnaie” ialah kata palsu rakan yang mengelirukan dalam bahasa Perancis, kerana “money” dan “monnaie” tidak sinonim. Terjemahan yang lebih baik, yang mungkin dibuat oleh manusia, ialah `Je n'ai pas d'argent`, kerana terjemahan itu lebih tepat menyampaikan maksud bahawa anda tidak mempunyai wang (dan bukannya “wang kecil” yang merupakan maksud “monnaie”).

![monnaie](../../../../translated_images/ms/monnaie.606c5fa8369d5c3b.webp)

> Imej oleh [Jen Looper](https://twitter.com/jenlooper)

Jika model ML mempunyai cukup banyak terjemahan manusia untuk dijadikan asas, model itu boleh meningkatkan ketepatan terjemahan dengan mengenal pasti corak lazim dalam teks yang pernah diterjemahkan oleh penutur pakar kedua-dua bahasa.

### Latihan pilihan - terjemahan mesin

`TextBlob.translate()` telah dialih keluar dalam TextBlob 0.18.0. Latihan sentimen setempat di bawah menggunakan `TextBlob` dan tidak memerlukan perkhidmatan terjemahan. Jika anda ingin meneroka terjemahan mesin, anda boleh memilih untuk menggunakan `GoogleTranslator` daripada pustaka `deep-translator` .

Terjemahan langsung adalah pilihan. Jika anda mempunyai akses internet dan Google Translate tersedia, pasang pustaka dalam persekitaran Python aktif anda:

```bash
python -m pip install deep-translator textblob
```

Cuba baris pertama yang terkenal daripada **Pride and Prejudice**. Menjalankan contoh ini akan menghantar ayat tersebut kepada perkhidmatan terjemahan luaran Google, jadi gunakan hanya teks Jane Austen yang telah diterbitkan ini, dan jangan sekali-kali menggunakan teks peribadi, sulit atau sensitif:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate boleh menghasilkan terjemahan seperti: “C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!”. Ini ialah contoh untuk tujuan ilustrasi, bukannya output daripada larian semasa anda; output tepat mungkin berubah apabila perkhidmatan dikemas kini.

Bandingkannya dengan terjemahan bahasa Perancis buku itu pada tahun 1932 oleh V. Leconte dan Ch. Pressoir:

“C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.”

Versi tahun 1932 mengandungi butiran yang tiada dalam ayat asal. Gunakan contoh-contoh ini untuk mempertimbangkan bagaimana pilihan terjemahan boleh mempengaruhi makna dan konteks; terjemahan mesin mahupun manusia tidak semestinya sentiasa lebih baik.

> Apakah yang berlaku di sini? Di sebalik tabir, `GoogleTranslator` menggunakan Google Translate, AI canggih yang mampu menghuraikan berjuta-juta frasa untuk meramalkan rangkaian perkataan yang terbaik bagi tugasan tersebut. Contoh ini memerlukan sambungan internet tetapi tidak memerlukan kunci API. Teks akan dihantar kepada perkhidmatan luaran, jadi jangan gunakan teks sensitif atau peribadi. Ketersediaan perkhidmatan dan had kadar penggunaan boleh menjejaskan latihan ini.

Jika anda tidak dapat mengakses Google Translate, atau perkhidmatan itu tidak tersedia atau had kadar penggunaan telah dicapai, langkau contoh langsung ini dan gunakan dua contoh di atas. Anda tidak perlu tahu bahasa Perancis atau memasang pustaka: ayat bahasa Inggeris itu menyatakan bahawa seorang lelaki kaya yang belum berkahwin dijangka menginginkan seorang isteri. Petikan tahun 1932 seterusnya menggambarkan jiran-jiran yang menganggapnya sebagai bakal suami untuk anak perempuan mereka. Konteks ini membantu anda membincangkan makna, tetapi panjang teks sahaja tidak menunjukkan ketepatan atau nada. Kemudian, fikirkan soalan berikut:

- Idea manakah daripada ayat bahasa Inggeris yang terdapat dalam setiap contoh? Idea tambahan apakah yang terdapat dalam petikan tahun 1932?
- Bagaimanakah konteks tambahan itu mempengaruhi makna dan ketepatan?
- Apakah yang dapat anda perhatikan tentang panjang dan frasa? Pertimbangan manakah tentang makna atau nada yang tepat memerlukan pengetahuan bahasa Perancis?
- Adakah penambahan butiran secara automatik menjadikan terjemahan lebih baik? Mengapa atau mengapa tidak?

✅ Jika terjemahan langsung tersedia, cuba terjemahkan beberapa ayat lagi. Bandingkan hasilnya dengan contoh yang diberikan dan bincangkan keadaan apabila pilihan terjemahan yang berbeza mungkin berguna.

## Analisis sentimen

Satu lagi bidang yang boleh berfungsi dengan sangat baik menggunakan pembelajaran mesin ialah analisis sentimen. Pendekatan sentimen tanpa ML adalah dengan mengenal pasti perkataan dan frasa yang “positif” dan “negatif”. Kemudian, apabila diberikan teks baharu, kira jumlah nilai perkataan positif, negatif dan neutral untuk mengenal pasti sentimen keseluruhan. 

Pendekatan ini mudah diperdaya, seperti yang mungkin anda lihat dalam tugasan Marvin — ayat `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` ini menyampaikan sentimen sarkastik dan negatif, tetapi algoritma ringkas mengesan “great”, “wonderful” dan “glad” sebagai positif serta “waste”, “lost” dan “dark” sebagai negatif. Sentimen keseluruhan dipengaruhi oleh perkataan-perkataan yang saling bercanggah ini.

✅ Berhenti sebentar dan fikirkan cara kita menyampaikan sindiran sebagai penutur. Intonasi memainkan peranan yang besar. Cuba sebut frasa “Wah, filem itu memang hebat” dengan cara yang berbeza untuk mengetahui bagaimana suara anda menyampaikan maksud.

### Pendekatan ML

Pendekatan ML adalah dengan mengumpulkan sendiri teks negatif dan positif — ciapan, ulasan filem atau apa-apa sahaja yang telah diberikan skor oleh manusia *serta* pendapat bertulis. Kemudian teknik NLP boleh digunakan pada pendapat dan skor tersebut supaya corak dapat dikenal pasti (contohnya, ulasan filem positif cenderung mengandungi frasa “layak menerima Oscar” lebih kerap berbanding ulasan filem negatif, atau ulasan restoran positif lebih kerap menyebut “gourmet” berbanding “menjijikkan”).

> ⚖️ **Contoh**: Jika anda bekerja di pejabat ahli politik dan terdapat undang-undang baharu yang sedang dibahaskan, para pengundi mungkin menghantar e-mel kepada pejabat itu untuk menyokong atau membantah undang-undang tersebut. Katakan anda ditugaskan membaca e-mel dan mengasingkannya kepada 2 kumpulan, *menyokong* dan *membantah*. Jika terdapat banyak e-mel, anda mungkin berasa terbeban untuk membaca semuanya. Alangkah baiknya jika bot boleh membaca semuanya untuk anda, memahaminya dan memberitahu anda kumpulan yang sepatutnya bagi setiap e-mel. 
> 
> Satu cara untuk melakukannya adalah dengan menggunakan Pembelajaran Mesin. Anda akan melatih model dengan sebahagian daripada e-mel yang *membantah* dan sebahagian daripada e-mel yang *menyokong* . Model itu cenderung mengaitkan frasa dan perkataan dengan pihak yang membantah dan pihak yang menyokong, *tetapi model itu tidak memahami kandungannya*, sebaliknya hanya mengetahui bahawa perkataan dan corak tertentu lebih berkemungkinan muncul dalam e-mel yang *membantah* atau yang *menyokong* . Anda boleh mengujinya dengan beberapa e-mel yang tidak digunakan untuk melatih model, kemudian lihat sama ada model itu membuat kesimpulan yang sama seperti anda. Selepas anda berpuas hati dengan ketepatan model, anda boleh memproses e-mel seterusnya tanpa perlu membaca satu demi satu.

✅ Adakah proses ini kedengaran serupa dengan proses yang pernah anda gunakan dalam pelajaran terdahulu?

## Latihan - ayat sentimen

Sentimen diukur dengan nilai *polariti* dari -1 hingga 1; -1 bermaksud sentimen paling negatif dan 1 bermaksud sentimen paling positif. Sentimen juga diukur dengan skor objektiviti antara 0 hingga 1 (0) dan subjektiviti. (1).

Lihat semula novel Jane Austen *Pride and Prejudice*. Teksnya tersedia di sini di [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Contoh di bawah menunjukkan program ringkas yang menganalisis sentimen ayat pertama dan terakhir daripada buku itu serta memaparkan skor polariti sentimen dan subjektivitinya/serta skor objektiviti.

Latihan ini dijalankan secara setempat menggunakan TextBlob, yang disertakan dalam [keperluan kursus](../../../../requirements.txt). Jika anda hanya melakukan latihan ini, pasangkannya dengan `python -m pip install textblob` dalam persekitaran aktif anda. Anda tidak memerlukan muat turun buku atau `deep-translator` untuk memberikan skor kepada kedua-dua ayat ini.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Baca nilai `polarity` dan `subjectivity` yang dicetak di sebelah setiap ayat. Ayat manakah yang diberikan skor lebih positif oleh TextBlob? Bandingkan pilihannya dengan tafsiran anda terhadap perkataan *nasib baik* dan *rasa terima kasih yang paling mendalam*.

## Cabaran - semak polariti sentimen

Tugas anda adalah untuk menentukan, menggunakan polariti sentimen, sama ada *Pride and Prejudice* mempunyai lebih banyak ayat yang benar-benar positif berbanding ayat yang benar-benar negatif. Untuk tugas ini, anda boleh menganggap skor polariti 1 atau -1 masing-masing sebagai benar-benar positif atau negatif.

**Langkah-langkah:**

1. Pilih **Teks Biasa UTF-8** di [halaman buku Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Simpannya sebagai `pride.txt` di sebelah buku nota yang akan anda jalankan. Buang metadata pada bahagian awal dan akhir supaya hanya teks buku yang tinggal. Untuk latihan keseluruhan buku ini, TextBlob juga memerlukan tokenisasi ayat bahasa Inggeris NLTK: jalankan `python -m nltk.downloader punkt_tab` sekali dalam persekitaran aktif anda.
2. Buka fail dalam Python dan ekstrak kandungannya sebagai rentetan
3. Cipta TextBlob menggunakan rentetan buku tersebut
4. Analisis setiap ayat dalam buku menggunakan gelung
   1. Jika polaritinya 1 atau -1, simpan ayat itu dalam tatasusunan atau senarai mesej positif atau negatif
5. Pada akhirnya, cetak semua ayat positif dan negatif (secara berasingan) serta bilangan setiap satunya.

Berikut ialah contoh [penyelesaian](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Semakan Pengetahuan

1. Sentimen ditentukan berdasarkan perkataan yang digunakan dalam ayat, tetapi adakah kod itu *memahami* perkataan tersebut?
2. Adakah anda fikir polariti sentimen itu tepat, atau dengan kata lain, adakah anda *bersetuju* dengan skor tersebut?
   1. Khususnya, adakah anda bersetuju atau tidak bersetuju dengan polariti yang benar-benar **positif** bagi ayat-ayat berikut?
      * “Alangkah baiknya seorang bapa yang anda miliki, anak-anak perempuan!,” katanya selepas pintu ditutup.
      * “Saya andaikan anda sudah selesai menilai Encik Darcy,” kata Cik Bingley; “dan, boleh saya tahu, apakah hasilnya?” “Saya benar-benar yakin bahawa Encik Darcy tidak mempunyai sebarang kekurangan.
      * Alangkah menakjubkannya perkara-perkara seperti ini berlaku!
      * Saya amat tidak menyukai perkara seperti itu.
      * Charlotte memang seorang pengurus yang cemerlang, saya berani mengatakan demikian.
      * “Ini memang sungguh menggembirakan”!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Tiga ayat seterusnya diberi skor sentimen positif mutlak, tetapi apabila dibaca dengan teliti, ayat-ayat ini sebenarnya bukan ayat positif. Mengapakah analisis sentimen menganggap ayat-ayat ini positif?
      * Saya akan sangat gembira apabila dia selesai menetap di Netherfield!” “Saya harap saya dapat mengatakan sesuatu untuk menghiburkan hati anda,” jawab Elizabeth; “tetapi hal itu langsung di luar kemampuan saya.
      * Kalaulah saya dapat melihat anda sebahagia itu!
      * Kesusahan yang kami alami, Lizzy tersayang, amat besar.
   3. Adakah anda bersetuju atau tidak bersetuju dengan polariti mutlak yang **negatif** dalam ayat-ayat berikut?
      - Semua orang berasa jijik dengan keangkuhannya.
      - “Saya ingin tahu bagaimana kelakuannya dalam kalangan orang yang tidak dikenalinya.” “Kalau begitu, nanti kamu akan tahu—tetapi bersedialah untuk sesuatu yang sangat mengerikan.”
      - Penangguhan itu amat mengerikan bagi perasaan Elizabeth.
      - Hal itu pasti mengerikan!

✅ Mana-mana peminat Jane Austen pasti tahu bahawa beliau sering menggunakan buku-bukunya untuk mengkritik aspek masyarakat Zaman Regensi Inggeris yang lebih tidak masuk akal. Elizabeth Bennett, watak utama dalam *Pride and Prejudice*, ialah pemerhati sosial yang tajam (seperti pengarangnya) dan bahasanya sering sarat dengan nuansa. Malah, Encik Darcy (watak yang dicintai dalam cerita itu) menyedari penggunaan bahasa Elizabeth yang berseloroh dan mengusik: "Saya sudah cukup lama berkenalan dengan anda untuk tahu bahawa anda sangat gemar sesekali mengemukakan pendapat yang sebenarnya bukan pendapat anda sendiri."

---

## 🚀Cabaran

Bolehkah anda menjadikan Marvin lebih baik lagi dengan mengekstrak ciri-ciri lain daripada input pengguna?

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Ulang Kaji & Pembelajaran Kendiri

Terdapat banyak cara untuk menganggarkan sentimen daripada teks. Fikirkan aplikasi perniagaan yang mungkin menggunakan teknik ini dan bagaimana hasilnya boleh tersasar. Teliti semula contoh-contoh daripada *Pride and Prejudice* di atas: konteks atau nuansa apakah yang terlepas daripada skor berasaskan perkataan?

## Tugasan 

[Kebebasan puitis](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->