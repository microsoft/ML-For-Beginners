# Catatan tambahan: Debugging Model dalam Pembelajaran Mesin menggunakan komponen dasbor Responsible AI
 

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/)
 
## Pendahuluan

Pembelajaran mesin berdampak pada kehidupan kita sehari-hari. AI mulai digunakan dalam beberapa sistem terpenting yang memengaruhi kita sebagai individu maupun masyarakat, mulai dari layanan kesehatan, keuangan, pendidikan, hingga ketenagakerjaan. Misalnya, sistem dan model terlibat dalam tugas pengambilan keputusan sehari-hari, seperti diagnosis kesehatan atau pendeteksian penipuan. Akibatnya, kemajuan AI beserta percepatan penerapannya diiringi oleh ekspektasi masyarakat yang terus berkembang dan regulasi yang semakin ketat. Kita terus melihat berbagai bidang tempat sistem AI masih belum memenuhi ekspektasi; sistem tersebut menghadirkan tantangan baru; dan pemerintah mulai mengatur solusi AI. Oleh karena itu, model-model ini perlu dianalisis agar dapat menghasilkan keluaran yang adil, andal, inklusif, transparan, dan akuntabel bagi semua orang.

Dalam kurikulum ini, kita akan membahas alat praktis yang dapat digunakan untuk menilai apakah suatu model memiliki masalah terkait Responsible AI. Teknik debugging pembelajaran mesin tradisional cenderung didasarkan pada perhitungan kuantitatif, seperti akurasi agregat atau rata-rata kerugian kesalahan. Bayangkan apa yang dapat terjadi ketika data yang digunakan untuk membangun model ini tidak mencakup demografi tertentu, seperti ras, gender, pandangan politik, agama, atau secara tidak proporsional merepresentasikan demografi tersebut. Bagaimana jika keluaran model ditafsirkan sehingga menguntungkan demografi tertentu? Hal ini dapat menyebabkan representasi berlebih atau kurang dari kelompok fitur sensitif tersebut, sehingga menimbulkan masalah keadilan, inklusivitas, atau keandalan pada model. Faktor lainnya adalah model pembelajaran mesin dianggap sebagai kotak hitam, sehingga sulit memahami dan menjelaskan hal yang mendasari prediksi model. Semua ini merupakan tantangan yang dihadapi ilmuwan data dan pengembang AI ketika mereka tidak memiliki alat yang memadai untuk men-debug dan menilai keadilan atau keterpercayaan model.

Dalam pelajaran ini, Anda akan mempelajari cara men-debug model menggunakan:

-	**Analisis Kesalahan**: mengidentifikasi bagian dalam distribusi data Anda yang memiliki tingkat kesalahan model tinggi.
-	**Ikhtisar Model**: melakukan analisis perbandingan di berbagai kelompok data untuk menemukan kesenjangan pada metrik kinerja model Anda.
-	**Analisis Data**: menyelidiki bagian data yang mungkin direpresentasikan secara berlebih atau kurang, sehingga model Anda cenderung mengutamakan satu demografi data dibandingkan demografi lainnya.
-	**Kepentingan Fitur**: memahami fitur mana yang mendorong prediksi model Anda, baik secara global maupun lokal.

## Prasyarat

Sebagai prasyarat, silakan ikuti ulasan tentang [Alat Responsible AI untuk pengembang](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF tentang Alat Responsible AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Analisis Kesalahan

Metrik kinerja model tradisional yang digunakan untuk mengukur akurasi sebagian besar merupakan perhitungan berdasarkan prediksi yang benar dibandingkan yang salah. Misalnya, model dengan akurasi 89% dan kerugian kesalahan 0,001 dapat dianggap memiliki kinerja yang baik. Kesalahan sering kali tidak tersebar merata dalam kumpulan data yang mendasarinya. Anda mungkin memperoleh skor akurasi model 89%, tetapi kemudian menemukan berbagai bagian data yang membuat model gagal 42% dari waktu. Pola kegagalan pada kelompok data tertentu dapat menimbulkan masalah keadilan atau keandalan. Penting untuk memahami bagian tempat model berkinerja baik maupun buruk. Bagian data yang memiliki banyak ketidakakuratan pada model Anda mungkin ternyata merupakan demografi data yang penting.  

![Analisis dan debug kesalahan model](../../../../translated_images/id/ea-error-distribution.117452e1177c1dd8.webp)

Komponen Analisis Kesalahan pada dasbor RAI menggambarkan persebaran kegagalan model di berbagai kelompok data melalui visualisasi pohon. Ini berguna untuk mengidentifikasi fitur atau bagian dalam kumpulan data Anda yang memiliki tingkat kesalahan tinggi. Dengan melihat sumber sebagian besar ketidakakuratan model, Anda dapat mulai menyelidiki akar penyebabnya. Anda juga dapat membuat kelompok data untuk dianalisis. Kelompok data ini membantu proses debugging untuk menentukan alasan kinerja model baik pada satu kelompok, tetapi keliru pada kelompok lainnya.   

![Analisis Kesalahan](../../../../translated_images/id/ea-error-cohort.6886209ea5d438c4.webp)

Indikator visual pada peta pohon membantu menemukan area bermasalah dengan lebih cepat. Misalnya, semakin gelap warna merah pada simpul pohon, semakin tinggi tingkat kesalahannya.  

Peta panas adalah fitur visualisasi lainnya yang dapat digunakan untuk menyelidiki tingkat kesalahan berdasarkan satu atau dua fitur, guna menemukan penyebab kesalahan model di seluruh kumpulan data atau kelompok data.

![Peta Panas Analisis Kesalahan](../../../../translated_images/id/ea-heatmap.8d27185e28cee383.webp)

Gunakan analisis kesalahan jika Anda perlu:

* Memahami secara mendalam persebaran kegagalan model dalam kumpulan data dan pada berbagai dimensi masukan serta fitur.
* Menguraikan metrik kinerja agregat untuk secara otomatis menemukan kelompok data yang mengalami kesalahan, sehingga dapat menentukan langkah mitigasi yang tepat sasaran.

## Ikhtisar Model

Mengevaluasi kinerja model pembelajaran mesin memerlukan pemahaman menyeluruh tentang perilakunya. Hal ini dapat dilakukan dengan meninjau lebih dari satu metrik, seperti tingkat kesalahan, akurasi, recall, presisi, atau MAE (Rata-rata Kesalahan Absolut) untuk menemukan kesenjangan di antara metrik kinerja. Salah satu metrik kinerja mungkin tampak sangat baik, tetapi ketidakakuratan dapat terlihat pada metrik lainnya. Selain itu, membandingkan metrik untuk menemukan kesenjangan di seluruh kumpulan data atau kelompok data membantu menunjukkan bagian tempat model berkinerja baik maupun buruk. Hal ini terutama penting untuk melihat kinerja model pada fitur sensitif dibandingkan fitur nonsensitif (misalnya, ras, gender, atau usia pasien) guna mengungkap potensi ketidakadilan pada model. Misalnya, jika diketahui bahwa model lebih sering membuat kesalahan pada kelompok yang memiliki fitur sensitif, hal ini dapat mengungkap potensi ketidakadilan pada model.

Komponen Ikhtisar Model pada dasbor RAI tidak hanya membantu menganalisis metrik kinerja representasi data dalam suatu kelompok, tetapi juga memungkinkan pengguna membandingkan perilaku model di berbagai kelompok.

![Kelompok kumpulan data - ikhtisar model di dasbor RAI](../../../../translated_images/id/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Fitur analisis berbasis fitur pada komponen ini memungkinkan pengguna mempersempit subkelompok data dalam fitur tertentu untuk mengidentifikasi anomali secara terperinci. Misalnya, dasbor memiliki kecerdasan bawaan untuk secara otomatis membuat kelompok data berdasarkan fitur yang dipilih pengguna (misalnya, *"time_in_hospital < 3"* atau *"time_in_hospital >= 7"*). Dengan demikian, pengguna dapat memisahkan fitur tertentu dari kelompok data yang lebih besar untuk mengetahui apakah fitur tersebut merupakan faktor utama di balik keluaran model yang keliru.

![Kelompok fitur - ikhtisar model di dasbor RAI](../../../../translated_images/id/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Komponen Ikhtisar Model mendukung dua jenis metrik kesenjangan:

**Kesenjangan dalam kinerja model**: Kumpulan metrik ini menghitung kesenjangan (perbedaan) nilai metrik kinerja yang dipilih di antara subkelompok data. Berikut beberapa contohnya:

* Kesenjangan tingkat akurasi
* Kesenjangan tingkat kesalahan
* Kesenjangan presisi
* Kesenjangan recall
* Kesenjangan rata-rata kesalahan absolut (MAE)

**Kesenjangan tingkat seleksi**: Metrik ini menunjukkan perbedaan tingkat seleksi (prediksi yang menguntungkan) di antara subkelompok. Contohnya adalah kesenjangan tingkat persetujuan pinjaman. Tingkat seleksi berarti proporsi titik data di setiap kelas yang diklasifikasikan sebagai 1 (dalam klasifikasi biner) atau distribusi nilai prediksi (dalam regresi).

## Analisis Data

> "Jika Anda menyiksa data cukup lama, data itu akan mengakui apa saja" - Ronald Coase

Pernyataan ini terdengar ekstrem, tetapi benar bahwa data dapat dimanipulasi untuk mendukung kesimpulan apa pun. Manipulasi semacam itu terkadang terjadi tanpa disengaja. Sebagai manusia, kita semua memiliki bias, dan sering kali sulit untuk menyadari kapan kita memasukkan bias ke dalam data. Menjamin keadilan dalam AI dan pembelajaran mesin tetap menjadi tantangan yang kompleks. 

Data merupakan titik buta yang besar bagi metrik kinerja model tradisional. Skor akurasi Anda mungkin tinggi, tetapi hal ini tidak selalu mencerminkan bias data yang mendasari dan mungkin terdapat dalam kumpulan data Anda. Misalnya, jika 27% karyawan perempuan menempati posisi eksekutif di suatu perusahaan dan 73% karyawan laki-laki berada pada tingkat yang sama, model AI untuk iklan pekerjaan yang dilatih menggunakan data ini mungkin akan menargetkan sebagian besar audiens laki-laki untuk posisi tingkat senior. Ketidakseimbangan data ini membuat prediksi model condong mengutamakan satu gender. Hal ini menunjukkan adanya masalah keadilan berupa bias gender dalam model AI.  

Komponen Analisis Data pada dasbor RAI membantu mengidentifikasi bagian dalam kumpulan data yang memiliki representasi berlebih atau kurang. Komponen ini membantu pengguna mendiagnosis akar penyebab kesalahan dan masalah keadilan yang timbul akibat ketidakseimbangan data atau kurangnya representasi kelompok data tertentu. Dengan demikian, pengguna dapat memvisualisasikan kumpulan data berdasarkan hasil prediksi dan aktual, kelompok kesalahan, serta fitur tertentu. Terkadang, penemuan kelompok data yang kurang terwakili juga dapat mengungkap bahwa model tidak belajar dengan baik, sehingga tingkat ketidakakuratannya tinggi. Bias data pada model bukan hanya masalah keadilan, tetapi juga menunjukkan bahwa model tersebut tidak inklusif atau tidak andal.

![Komponen Analisis Data pada Dasbor RAI](../../../../translated_images/id/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Gunakan analisis data jika Anda perlu:

* Menjelajahi statistik kumpulan data dengan memilih berbagai filter untuk membagi data ke dalam dimensi yang berbeda (yang juga dikenal sebagai kelompok data).
* Memahami distribusi kumpulan data di berbagai kelompok data dan grup fitur.
* Menentukan apakah temuan Anda terkait keadilan, analisis kesalahan, dan kausalitas (yang diperoleh dari komponen dasbor lainnya) merupakan akibat dari distribusi kumpulan data Anda.
* Memutuskan bagian mana yang memerlukan pengumpulan data tambahan untuk mengurangi kesalahan yang berasal dari masalah representasi, noise label, noise fitur, bias label, dan faktor serupa.

## Interpretabilitas Model

Model pembelajaran mesin cenderung menjadi kotak hitam. Memahami fitur data utama yang mendorong prediksi model bisa jadi sulit. Penting untuk menjelaskan secara transparan alasan model membuat prediksi tertentu. Misalnya, jika sistem AI memprediksi bahwa pasien diabetes berisiko dirawat kembali di rumah sakit dalam waktu kurang dari 30 hari, sistem tersebut seharusnya dapat memberikan data pendukung yang menjadi dasar prediksinya. Indikator data pendukung memberikan transparansi untuk membantu klinisi atau rumah sakit mengambil keputusan yang tepat berdasarkan informasi. Selain itu, kemampuan menjelaskan alasan model membuat prediksi untuk pasien tertentu mendukung akuntabilitas terhadap regulasi kesehatan. Saat menggunakan model pembelajaran mesin dengan cara yang memengaruhi kehidupan orang, sangat penting untuk memahami dan menjelaskan hal yang memengaruhi perilaku model. Kemampuan menjelaskan dan menginterpretasikan model membantu menjawab pertanyaan dalam berbagai skenario, seperti:

* Debugging model: Mengapa model saya membuat kesalahan ini? Bagaimana cara meningkatkan model saya?
* Kolaborasi manusia-AI: Bagaimana saya dapat memahami dan memercayai keputusan model?
* Kepatuhan terhadap regulasi: Apakah model saya memenuhi persyaratan hukum?

Komponen Kepentingan Fitur pada dasbor RAI membantu Anda men-debug dan memahami secara menyeluruh cara model membuat prediksi. Komponen ini juga merupakan alat yang berguna bagi profesional pembelajaran mesin dan pengambil keputusan untuk menjelaskan serta menunjukkan bukti fitur yang memengaruhi perilaku model demi kepatuhan terhadap regulasi. Selanjutnya, pengguna dapat menjelajahi penjelasan global dan lokal untuk memvalidasi fitur yang mendorong prediksi model. Penjelasan global mencantumkan fitur teratas yang memengaruhi prediksi model secara keseluruhan. Penjelasan lokal menunjukkan fitur yang mendasari prediksi model untuk kasus tertentu. Kemampuan mengevaluasi penjelasan lokal juga berguna untuk men-debug atau mengaudit kasus tertentu agar lebih memahami dan menginterpretasikan alasan model membuat prediksi yang akurat atau tidak akurat. 

![Komponen Kepentingan Fitur pada dasbor RAI](../../../../translated_images/id/9-feature-importance.cd3193b4bba3fd4b.webp)

* Penjelasan global: Misalnya, fitur apa yang memengaruhi perilaku keseluruhan model penerimaan kembali pasien diabetes di rumah sakit?
* Penjelasan lokal: Misalnya, mengapa pasien diabetes berusia di atas 60 tahun dengan riwayat rawat inap diprediksi akan atau tidak akan dirawat kembali di rumah sakit dalam waktu 30 hari?

Dalam proses debugging untuk memeriksa kinerja model di berbagai kelompok data, Kepentingan Fitur menunjukkan tingkat dampak suatu fitur di setiap kelompok. Komponen ini membantu mengungkap anomali saat membandingkan tingkat pengaruh fitur dalam mendorong prediksi model yang keliru. Komponen Kepentingan Fitur dapat menunjukkan nilai fitur yang memengaruhi hasil model secara positif atau negatif. Misalnya, jika model membuat prediksi yang tidak akurat, komponen ini memungkinkan Anda menelusuri lebih lanjut dan mengetahui fitur atau nilai fitur yang mendorong prediksi tersebut. Tingkat perincian ini tidak hanya membantu debugging, tetapi juga memberikan transparansi dan akuntabilitas dalam proses audit. Terakhir, komponen ini dapat membantu Anda mengidentifikasi masalah keadilan. Sebagai gambaran, jika fitur sensitif seperti etnis atau gender sangat memengaruhi prediksi model, hal ini dapat menandakan adanya bias ras atau gender dalam model.

![Kepentingan fitur](../../../../translated_images/id/9-features-influence.3ead3d3f68a84029.webp)

Gunakan interpretabilitas jika Anda perlu:

* Menentukan seberapa dapat dipercaya prediksi sistem AI dengan memahami fitur yang paling penting bagi prediksi tersebut.
* Melakukan debugging model dengan terlebih dahulu memahaminya dan mengidentifikasi apakah model menggunakan fitur yang valid atau sekadar korelasi semu.
* Mengungkap potensi sumber ketidakadilan dengan memahami apakah model mendasarkan prediksi pada fitur sensitif atau fitur yang berkorelasi kuat dengannya.
* Membangun kepercayaan pengguna terhadap keputusan model dengan membuat penjelasan lokal yang menggambarkan hasilnya.
* Menyelesaikan audit regulasi terhadap sistem AI untuk memvalidasi model dan memantau dampak keputusan model terhadap manusia.

## Kesimpulan

Semua komponen dasbor RAI merupakan alat praktis yang membantu Anda membangun model pembelajaran mesin yang tidak terlalu membahayakan dan lebih dapat dipercaya oleh masyarakat. Komponen ini meningkatkan pencegahan ancaman terhadap hak asasi manusia; diskriminasi atau pengucilan kelompok tertentu dari kesempatan hidup; serta risiko cedera fisik atau psikologis. Komponen ini juga membantu membangun kepercayaan terhadap keputusan model dengan membuat penjelasan lokal yang menggambarkan hasilnya. Beberapa potensi bahaya dapat dikategorikan sebagai berikut:

- **Alokasi**, misalnya, jika satu gender atau etnis lebih diutamakan daripada yang lain.
- **Kualitas layanan**. Jika Anda melatih data untuk satu skenario tertentu, padahal kenyataannya jauh lebih kompleks, layanan yang dihasilkan akan berkinerja buruk.
- **Stereotip**. Mengaitkan kelompok tertentu dengan atribut yang telah ditetapkan sebelumnya.
- **Pencemaran nama baik**. Mengkritik dan memberi label kepada sesuatu atau seseorang secara tidak adil.
- **Representasi berlebih atau kurang**. Gagasannya adalah bahwa suatu kelompok tertentu tidak terlihat dalam profesi tertentu, dan layanan atau fungsi apa pun yang terus mendorong hal tersebut turut berkontribusi pada dampak buruk.

### Dasbor RAI Azure
 
[Dasbor RAI Azure](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) dibangun di atas alat sumber terbuka yang dikembangkan oleh institusi akademik terkemuka, dan organisasi seperti Microsoft berperan penting bagi ilmuwan data dan pengembang AI untuk lebih memahami perilaku model serta menemukan dan mengurangi masalah yang tidak diinginkan dari model AI.

- Pelajari cara menggunakan berbagai komponennya dengan membaca [dokumentasi.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Lihat beberapa [notebook contoh](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) untuk men-debug skenario AI yang lebih bertanggung jawab di Azure Machine Learning. 
  
---
## 🚀 Tantangan 
 
Untuk mencegah bias statistik atau data muncul sejak awal, kita sebaiknya: 

- memastikan orang-orang yang mengerjakan sistem memiliki latar belakang dan sudut pandang yang beragam 
- berinvestasi pada kumpulan data yang mencerminkan keberagaman masyarakat kita 
- mengembangkan metode yang lebih baik untuk mendeteksi dan memperbaiki bias saat bias tersebut muncul 

Pikirkan skenario kehidupan nyata ketika ketidakadilan terlihat jelas dalam pembuatan dan penggunaan model. Apa lagi yang perlu kita pertimbangkan? 

## [Kuis setelah kuliah](https://ff-quizzes.netlify.app/en/ml/)
## Tinjauan & Belajar Mandiri 
 
Dalam pelajaran ini, Anda telah mempelajari beberapa alat praktis untuk menerapkan AI yang bertanggung jawab dalam pembelajaran mesin.  

Tonton lokakarya ini untuk mempelajari topik-topik tersebut lebih dalam: 

- Dasbor AI yang Bertanggung Jawab: Satu tempat untuk mengoperasionalkan RAI dalam praktik, oleh Besmira Nushi dan Mehrnoosh Sameki

[![Dasbor AI yang Bertanggung Jawab: Satu tempat untuk mengoperasionalkan RAI dalam praktik](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Klik gambar di atas untuk menonton video: Dasbor AI yang Bertanggung Jawab: Satu tempat untuk mengoperasionalkan RAI dalam praktik, oleh Besmira Nushi dan Mehrnoosh Sameki
 
Lihat materi berikut untuk mempelajari lebih lanjut tentang AI yang bertanggung jawab dan cara membangun model yang lebih tepercaya: 

- Alat dasbor RAI Microsoft untuk men-debug model ML: [Sumber daya alat AI yang Bertanggung Jawab](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Jelajahi toolkit AI yang Bertanggung Jawab: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Pusat sumber daya RAI Microsoft: [Sumber Daya AI yang Bertanggung Jawab – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grup riset FATE Microsoft: [FATE: Keadilan, Akuntabilitas, Transparansi, dan Etika dalam AI - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Tugas

[Jelajahi dasbor RAI](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->