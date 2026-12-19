# Pengantar pembelajaran mesin

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![ML untuk pemula - Pengantar Pembelajaran Mesin untuk Pemula](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Klik gambar di atas untuk menonton video singkat yang membahas pelajaran ini.

Selamat datang di kursus pembelajaran mesin klasik untuk pemula ini! Baik Anda benar-benar baru mengenal topik ini maupun praktisi ML berpengalaman yang ingin menyegarkan pengetahuan di bidang tertentu, kami senang Anda bergabung dengan kami! Kami ingin menciptakan tempat awal yang ramah untuk pembelajaran ML Anda dan akan senang mengevaluasi, menanggapi, serta mengintegrasikan [umpan balik Anda](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Pengantar ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Klik gambar di atas untuk menonton video: John Guttag dari MIT memperkenalkan pembelajaran mesin

---
## Memulai pembelajaran mesin

Sebelum memulai kurikulum ini, Anda perlu menyiapkan komputer agar dapat menjalankan notebook secara lokal.

- **Siapkan komputer Anda dengan video-video ini**. Gunakan tautan berikut untuk mempelajari [cara memasang Python](https://youtu.be/CXZYvNRIAKM) di sistem Anda dan [menyiapkan editor teks](https://youtu.be/EU8eayHWoZg) untuk pengembangan.
- **Pelajari Python**. Anda juga disarankan untuk memiliki pemahaman dasar tentang [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), bahasa pemrograman yang berguna bagi ilmuwan data dan digunakan dalam kursus ini.
- **Pelajari Node.js dan JavaScript**. Kami juga beberapa kali menggunakan JavaScript dalam kursus ini saat membuat aplikasi web, jadi Anda perlu memasang [node](https://nodejs.org) dan [npm](https://www.npmjs.com/) , serta menyediakan [Visual Studio Code](https://code.visualstudio.com/) untuk pengembangan Python dan JavaScript.
- **Buat akun GitHub**. Karena Anda menemukan kami di sini melalui [GitHub](https://github.com), mungkin Anda sudah memiliki akun. Jika belum, buat akun lalu fork kurikulum ini untuk digunakan sendiri. (Anda juga boleh memberi kami bintang 😊)
- **Jelajahi Scikit-learn**. Kenali [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), kumpulan pustaka ML yang kami rujuk dalam pelajaran-pelajaran ini.

---
## Apa itu pembelajaran mesin?

Istilah 'pembelajaran mesin' adalah salah satu istilah yang paling populer dan sering digunakan saat ini. Jika Anda cukup mengenal teknologi, apa pun bidang pekerjaan Anda, kemungkinan besar Anda pernah mendengar istilah ini setidaknya sekali. Namun, cara kerja pembelajaran mesin masih menjadi misteri bagi kebanyakan orang. Bagi pemula, topik ini terkadang terasa membingungkan. Karena itu, penting untuk memahami apa sebenarnya pembelajaran mesin dan mempelajarinya selangkah demi selangkah melalui contoh-contoh praktis.

---
## Kurva kehebohan

![kurva kehebohan ML](../../../../translated_images/id/hype.07183d711a17aafe.webp)

> Google Trends menampilkan 'kurva kehebohan' terkini untuk istilah 'pembelajaran mesin'

---
## Alam semesta yang penuh misteri

Kita hidup di alam semesta yang dipenuhi misteri menarik. Ilmuwan hebat seperti Stephen Hawking, Albert Einstein, dan banyak lainnya telah mengabdikan hidup mereka untuk mencari informasi bermakna yang mengungkap misteri dunia di sekitar kita. Inilah kodrat manusia untuk belajar: anak manusia mempelajari hal-hal baru dan mengungkap struktur dunianya dari tahun ke tahun seiring tumbuh hingga dewasa.

---
## Otak anak

Otak dan indra anak menangkap fakta tentang lingkungan sekitarnya dan secara bertahap mempelajari pola-pola kehidupan tersembunyi yang membantu anak menyusun aturan logis untuk mengenali pola yang telah dipelajari. Proses belajar otak manusia menjadikan manusia makhluk hidup paling canggih di dunia ini. Dengan terus belajar melalui penemuan pola-pola tersembunyi, lalu berinovasi berdasarkan pola tersebut, kita dapat terus meningkatkan diri sepanjang hidup. Kapasitas belajar dan kemampuan berkembang ini berkaitan dengan konsep yang disebut [plastisitas otak](https://www.simplypsychology.org/brain-plasticity.html). Secara sekilas, kita dapat melihat beberapa kemiripan yang menginspirasi antara proses belajar otak manusia dan konsep pembelajaran mesin.

---
## Otak manusia

Otak [manusia](https://www.livescience.com/29365-human-brain.html) menangkap berbagai hal dari dunia nyata, memproses informasi yang ditangkap, membuat keputusan rasional, dan melakukan tindakan tertentu sesuai keadaan. Inilah yang kita sebut berperilaku cerdas. Ketika kita memprogram tiruan dari proses perilaku cerdas ke dalam mesin, hal itu disebut kecerdasan buatan (AI).

---
## Beberapa istilah

Meskipun istilah-istilah ini dapat membingungkan, pembelajaran mesin (ML) adalah bagian penting dari kecerdasan buatan. **ML berfokus pada penggunaan algoritme khusus untuk mengungkap informasi bermakna dan menemukan pola tersembunyi dari data yang diamati guna mendukung proses pengambilan keputusan yang rasional**.

---
## AI, ML, Pembelajaran Mendalam

![AI, ML, pembelajaran mendalam, ilmu data](../../../../translated_images/id/ai-ml-ds.537ea441b124ebf6.webp)

> Diagram yang menunjukkan hubungan antara AI, ML, pembelajaran mendalam, dan ilmu data. Infografik oleh [Jen Looper](https://twitter.com/jenlooper) yang terinspirasi oleh [grafik ini](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Konsep yang akan dibahas

Dalam kurikulum ini, kita hanya akan membahas konsep inti pembelajaran mesin yang perlu diketahui pemula. Kita membahas apa yang kami sebut 'pembelajaran mesin klasik', terutama dengan menggunakan Scikit-learn, pustaka unggulan yang digunakan banyak pelajar untuk mempelajari dasar-dasarnya. Untuk memahami konsep kecerdasan buatan atau pembelajaran mendalam yang lebih luas, pengetahuan dasar yang kuat tentang pembelajaran mesin sangat penting, dan itulah yang ingin kami sajikan di sini.

---
## Dalam kursus ini Anda akan mempelajari:

- konsep inti pembelajaran mesin
- sejarah ML
- ML dan keadilan
- teknik ML regresi
- teknik ML klasifikasi
- teknik ML klasterisasi
- teknik ML pemrosesan bahasa alami
- teknik ML peramalan deret waktu
- pembelajaran penguatan
- penerapan ML di dunia nyata

---
## Hal yang tidak akan dibahas

- pembelajaran mendalam
- jaringan saraf
- AI

Agar pengalaman belajar lebih baik, kita akan menghindari kerumitan jaringan saraf, 'pembelajaran mendalam'—pembuatan model berlapis-lapis menggunakan jaringan saraf—dan AI, yang akan kita bahas dalam kurikulum berbeda. Kami juga akan menyediakan kurikulum ilmu data mendatang yang berfokus pada aspek bidang yang lebih luas ini.

---
## Mengapa mempelajari pembelajaran mesin?

Dari perspektif sistem, pembelajaran mesin didefinisikan sebagai pembuatan sistem otomatis yang dapat mempelajari pola tersembunyi dari data untuk membantu membuat keputusan cerdas.

Motivasi ini secara longgar terinspirasi oleh cara otak manusia mempelajari hal-hal tertentu berdasarkan data yang ditangkapnya dari dunia luar.

✅ Luangkan waktu sejenak untuk memikirkan alasan sebuah bisnis ingin mencoba menggunakan strategi pembelajaran mesin alih-alih membuat mesin berbasis aturan yang dikodekan secara langsung.

---
## Mengapa kualitas data penting

Data berkualitas tinggi meningkatkan kinerja model. Data yang buruk atau penuh derau dapat menghasilkan prediksi yang tidak akurat, bahkan saat menggunakan algoritme pembelajaran mesin yang canggih.

---
## Penerapan pembelajaran mesin

Penerapan pembelajaran mesin kini hampir ada di mana-mana, dan sama lazimnya dengan data yang beredar di masyarakat kita, yang dihasilkan oleh ponsel pintar, perangkat terhubung, dan sistem lainnya. Mengingat potensi luar biasa dari algoritme pembelajaran mesin mutakhir, para peneliti telah menjajaki kemampuannya untuk memecahkan masalah nyata multidimensi dan lintas disiplin dengan hasil yang sangat positif.

---
## Contoh penerapan ML

**Pembelajaran mesin dapat digunakan dengan berbagai cara**:

- Untuk memprediksi kemungkinan penyakit berdasarkan riwayat atau laporan medis pasien.
- Untuk memanfaatkan data cuaca guna memprediksi peristiwa cuaca.
- Untuk memahami sentimen suatu teks.
- Untuk mendeteksi berita palsu demi menghentikan penyebaran propaganda.

Bidang keuangan, ekonomi, ilmu kebumian, eksplorasi ruang angkasa, rekayasa biomedis, ilmu kognitif, bahkan bidang humaniora telah mengadaptasi pembelajaran mesin untuk memecahkan masalah di bidang mereka yang rumit dan sarat pemrosesan data.

---
## Kesimpulan

Pembelajaran mesin mengotomatiskan proses penemuan pola dengan menemukan wawasan bermakna dari data dunia nyata atau data yang dihasilkan. Teknologi ini terbukti sangat bermanfaat dalam berbagai penerapan, antara lain di bidang bisnis, kesehatan, dan keuangan.

Dalam waktu dekat, memahami dasar-dasar pembelajaran mesin akan menjadi keharusan bagi orang-orang dari bidang apa pun karena penggunaannya yang semakin luas.

---
# 🚀 Tantangan

Buat sketsa, di atas kertas atau menggunakan aplikasi daring seperti [Excalidraw](https://excalidraw.com/), yang menggambarkan pemahaman Anda tentang perbedaan antara AI, ML, pembelajaran mendalam, dan ilmu data. Tambahkan beberapa gagasan tentang masalah yang cocok dipecahkan oleh masing-masing teknik tersebut.

# [Kuis setelah pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Tinjau & Belajar Mandiri

Untuk mempelajari lebih lanjut tentang cara menggunakan algoritme ML di cloud, ikuti [Jalur Pembelajaran](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Ikuti [Jalur Pembelajaran](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) tentang dasar-dasar ML.

---
# Tugas

[Mulai dan jalankan](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->