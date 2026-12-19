# Teknik Pembelajaran Mesin

Proses membangun, menggunakan, dan memelihara model pembelajaran mesin serta data yang digunakannya sangat berbeda dari banyak alur kerja pengembangan lainnya. Dalam pelajaran ini, kita akan mengungkap proses tersebut dan menguraikan teknik-teknik utama yang perlu Anda ketahui. Anda akan:

- Memahami proses yang mendasari pembelajaran mesin secara garis besar.
- Mempelajari konsep dasar seperti 'model', 'prediksi', dan 'data pelatihan'.

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![ML untuk pemula - Teknik Pembelajaran Mesin](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Klik gambar di atas untuk menonton video singkat yang membahas pelajaran ini.

## Pendahuluan

Secara garis besar, proses merancang (ML) pembelajaran mesin terdiri atas sejumlah langkah:

1. **Tentukan pertanyaan**. Kebanyakan proses ML dimulai dengan mengajukan pertanyaan yang tidak dapat dijawab oleh program kondisional sederhana atau mesin berbasis aturan. Pertanyaan-pertanyaan ini sering kali berkaitan dengan prediksi berdasarkan sekumpulan data.
2. **Kumpulkan dan siapkan data**. Untuk dapat menjawab pertanyaan Anda, diperlukan data. Kualitas dan, terkadang, kuantitas data akan menentukan seberapa baik Anda dapat menjawab pertanyaan awal. Memvisualisasikan data merupakan aspek penting dalam tahap ini. Tahap ini juga mencakup pembagian data menjadi kelompok pelatihan dan pengujian untuk membangun model.
3. **Pilih metode pelatihan**. Bergantung pada pertanyaan dan sifat data Anda, Anda perlu memilih cara melatih model agar dapat merepresentasikan data Anda dengan sebaik-baiknya dan menghasilkan prediksi yang akurat. Bagian proses ML ini memerlukan keahlian khusus dan sering kali banyak eksperimen.
4. **Latih model**. Dengan menggunakan data pelatihan, Anda akan memakai berbagai algoritme untuk melatih model agar mengenali pola dalam data. Model dapat memanfaatkan bobot internal yang dapat disesuaikan untuk lebih mengutamakan bagian data tertentu dibandingkan bagian lainnya, sehingga menghasilkan model yang lebih baik.
5. **Evaluasi model**. Anda menggunakan data yang belum pernah dilihat sebelumnya (data pengujian Anda) dari kumpulan yang Anda kumpulkan untuk melihat kinerja model.
6. **Penyetelan parameter**. Berdasarkan kinerja model, Anda dapat mengulangi proses dengan menggunakan parameter atau variabel berbeda yang mengendalikan perilaku algoritme yang digunakan untuk melatih model.
7. **Buat prediksi**. Gunakan masukan baru untuk menguji akurasi model Anda.

## Pertanyaan yang akan diajukan

Komputer sangat mahir menemukan pola tersembunyi dalam data. Kemampuan ini sangat berguna bagi para peneliti yang memiliki pertanyaan tentang bidang tertentu yang tidak mudah dijawab dengan membuat mesin aturan berbasis kondisi. Misalnya, untuk tugas aktuaria, seorang ilmuwan data mungkin dapat menyusun aturan secara manual terkait tingkat kematian perokok dibandingkan nonperokok.

Namun, ketika banyak variabel lain dimasukkan ke dalam perhitungan, model ML mungkin lebih efisien untuk memprediksi tingkat kematian di masa depan berdasarkan riwayat kesehatan sebelumnya. Contoh yang lebih ceria adalah membuat prediksi cuaca untuk bulan April di lokasi tertentu berdasarkan data yang mencakup garis lintang, garis bujur, perubahan iklim, kedekatan dengan laut, pola aliran jet, dan lainnya.

✅ [slide presentasi](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) tentang model cuaca ini memberikan perspektif historis penggunaan ML dalam analisis cuaca.  

## Tugas sebelum membangun model

Sebelum mulai membangun model, ada beberapa tugas yang perlu diselesaikan. Untuk menguji pertanyaan dan menyusun hipotesis berdasarkan prediksi model, Anda perlu mengidentifikasi dan mengonfigurasi beberapa elemen.

### Data

Agar dapat menjawab pertanyaan dengan tingkat kepastian tertentu, Anda memerlukan data dalam jumlah cukup dan dengan jenis yang tepat. Pada tahap ini, ada dua hal yang perlu dilakukan:

- **Kumpulkan data**. Dengan mengingat pelajaran sebelumnya tentang keadilan dalam analisis data, kumpulkan data Anda dengan cermat. Perhatikan sumber data, kemungkinan bias yang melekat padanya, dan dokumentasikan asal-usulnya.
- **Siapkan data**. Ada beberapa langkah dalam proses penyiapan data. Anda mungkin perlu menggabungkan dan menormalisasi data jika berasal dari berbagai sumber. Anda dapat meningkatkan kualitas dan kuantitas data melalui berbagai metode, seperti mengubah string menjadi angka (seperti yang kita lakukan dalam [Pengelompokan](../../5-Clustering/1-Visualize/README.md)). Anda mungkin juga membuat data baru berdasarkan data asli (seperti yang kita lakukan dalam [Klasifikasi](../../4-Classification/1-Introduction/README.md)). Anda dapat membersihkan dan mengedit data (seperti yang akan kita lakukan sebelum pelajaran [Aplikasi Web](../../3-Web-App/README.md) ini). Terakhir, Anda mungkin juga perlu mengacak dan mengocok data, bergantung pada teknik pelatihan yang digunakan.

✅ Setelah mengumpulkan dan memproses data, luangkan waktu sejenak untuk melihat apakah bentuknya memungkinkan Anda menjawab pertanyaan yang dimaksud. Bisa jadi data tersebut tidak akan berfungsi dengan baik untuk tugas yang diberikan, seperti yang kita temukan dalam pelajaran [Pengelompokan](../../5-Clustering/1-Visualize/README.md) kita!

### Fitur dan Target

Sebuah [fitur](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) adalah properti data yang dapat diukur. Dalam banyak set data, fitur dinyatakan sebagai judul kolom seperti 'tanggal', 'ukuran', atau 'warna'. Variabel fitur Anda, yang biasanya direpresentasikan sebagai `X` dalam kode, merupakan variabel masukan yang akan digunakan untuk melatih model.

Target adalah hal yang ingin Anda prediksi. Target, yang biasanya direpresentasikan sebagai `y` dalam kode, merupakan jawaban atas pertanyaan yang ingin Anda ajukan kepada data: pada bulan Desember, labu berwarna **apa** yang paling murah? Di San Francisco, lingkungan mana yang memiliki harga properti terbaik **berapa**? Terkadang target juga disebut sebagai atribut label.

### Memilih variabel fitur

🎓 **Pemilihan Fitur dan Ekstraksi Fitur** Bagaimana cara mengetahui variabel mana yang harus dipilih saat membangun model? Anda mungkin akan menjalani proses pemilihan fitur atau ekstraksi fitur untuk memilih variabel yang tepat agar model berkinerja paling baik. Namun, keduanya bukan hal yang sama: "Ekstraksi fitur membuat fitur baru dari fungsi fitur asli, sedangkan pemilihan fitur menghasilkan subset fitur." ([sumber](https://wikipedia.org/wiki/Feature_selection))

### Visualisasikan data Anda

Salah satu aspek penting dalam perangkat kerja ilmuwan data adalah kemampuan untuk memvisualisasikan data menggunakan beberapa pustaka unggulan seperti Seaborn atau MatPlotLib. Menyajikan data secara visual dapat membantu Anda menemukan korelasi tersembunyi yang dapat dimanfaatkan. Visualisasi Anda juga dapat membantu menemukan bias atau data yang tidak seimbang (seperti yang kita temukan dalam [Klasifikasi](../../4-Classification/2-Classifiers-1/README.md)).

### Bagi set data Anda

Sebelum pelatihan, Anda perlu membagi set data menjadi dua bagian atau lebih dengan ukuran yang berbeda, tetapi tetap merepresentasikan data dengan baik.

- **Pelatihan**. Bagian set data ini dicocokkan dengan model untuk melatihnya. Kumpulan ini mencakup sebagian besar set data asli.
- **Pengujian**. Set data pengujian adalah kelompok data independen, yang sering kali diambil dari data asli, dan digunakan untuk mengonfirmasi kinerja model yang telah dibangun.
- **Validasi**. Set validasi adalah kelompok contoh independen yang lebih kecil, yang digunakan untuk menyetel hiperparameter atau arsitektur model guna meningkatkan kinerjanya. Bergantung pada ukuran data dan pertanyaan yang diajukan, Anda mungkin tidak perlu membuat kumpulan ketiga ini (seperti yang kami catat dalam [Peramalan Rangkaian Waktu](../../7-TimeSeries/1-Introduction/README.md)).

## Membangun model

Dengan menggunakan data pelatihan, tujuan Anda adalah membangun model, atau representasi statistik dari data Anda, menggunakan berbagai algoritme untuk **melatih** model tersebut. Pelatihan model memaparkannya pada data dan memungkinkannya membuat asumsi tentang pola yang diamati, ditemukan, divalidasi, lalu diterima atau ditolak.

### Tentukan metode pelatihan

Bergantung pada pertanyaan dan sifat data Anda, Anda akan memilih metode untuk melatih model. Dengan menelusuri [dokumentasi Scikit-learn](https://scikit-learn.org/stable/user_guide.html) - yang kita gunakan dalam kursus ini - Anda dapat menjelajahi banyak cara untuk melatih model. Bergantung pada pengalaman, Anda mungkin harus mencoba beberapa metode berbeda untuk membangun model terbaik. Anda mungkin akan melalui proses ketika ilmuwan data mengevaluasi kinerja model dengan memberinya data yang belum pernah dilihat, memeriksa akurasi, bias, dan masalah lain yang menurunkan kualitas, lalu memilih metode pelatihan yang paling sesuai untuk tugas yang dihadapi.

### Latih model

Dengan bekal data pelatihan, Anda siap untuk 'mencocokkan' data tersebut guna membuat model. Anda akan melihat bahwa di banyak pustaka ML terdapat kode 'model.fit' - pada tahap inilah Anda memasukkan variabel fitur sebagai larik nilai (biasanya 'X') dan variabel target (biasanya 'y').

### Evaluasi model

Setelah proses pelatihan selesai (pelatihan model besar dapat memerlukan banyak iterasi atau 'epoch'), Anda dapat mengevaluasi kualitas model dengan menggunakan data pengujian untuk mengukur kinerjanya. Data ini merupakan subset dari data asli yang belum pernah dianalisis oleh model. Anda dapat menampilkan tabel metrik mengenai kualitas model.

🎓 **Pencocokan model**

Dalam konteks pembelajaran mesin, pencocokan model mengacu pada akurasi fungsi dasar model saat mencoba menganalisis data yang belum dikenalnya.

🎓 **Underfitting** dan **overfitting** adalah masalah umum yang menurunkan kualitas model, karena model tidak cukup cocok atau terlalu cocok dengan data. Hal ini menyebabkan prediksi model terlalu selaras atau kurang selaras dengan data pelatihannya. Model yang mengalami overfitting memprediksi data pelatihan dengan sangat baik karena telah mempelajari detail dan derau data secara berlebihan. Model yang mengalami underfitting tidak akurat karena tidak dapat menganalisis data pelatihan maupun data yang belum pernah 'dilihatnya' secara akurat.

![model yang mengalami overfitting](../../../../translated_images/id/overfitting.1c132d92bfd93cb6.webp)
> Infografik oleh [Jen Looper](https://twitter.com/jenlooper)

## Penyetelan parameter

Setelah pelatihan awal selesai, amati kualitas model dan pertimbangkan untuk meningkatkannya dengan menyesuaikan 'hiperparameter'-nya. Baca selengkapnya tentang proses ini [di dokumentasi](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Prediksi

Inilah saatnya Anda dapat menggunakan data yang benar-benar baru untuk menguji akurasi model. Dalam situasi ML 'terapan', ketika Anda membangun aset web untuk menggunakan model dalam produksi, proses ini mungkin melibatkan pengumpulan masukan pengguna (misalnya, menekan tombol) untuk menetapkan variabel dan mengirimkannya ke model untuk inferensi atau evaluasi.

Dalam pelajaran-pelajaran ini, Anda akan mempelajari cara menggunakan langkah-langkah tersebut untuk menyiapkan, membangun, menguji, mengevaluasi, dan membuat prediksi - semua tindakan seorang ilmuwan data dan lebih banyak lagi - seiring perjalanan Anda menjadi insinyur ML 'full stack'.

---

## 🚀Tantangan

Gambarlah diagram alur yang mencerminkan langkah-langkah praktisi ML. Menurut Anda, di bagian mana dari proses ini posisi Anda sekarang? Di bagian mana Anda memperkirakan akan mengalami kesulitan? Bagian mana yang tampak mudah bagi Anda?

## [Kuis setelah pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Tinjauan & Belajar Mandiri

Cari di internet wawancara dengan ilmuwan data yang membahas pekerjaan mereka sehari-hari. Berikut [satu](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Tugas

[Wawancarai seorang ilmuwan data](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->