# Postskrip: Pembelajaran mesin di dunia nyata


![Ringkasan pembelajaran mesin di dunia nyata dalam bentuk sketchnote](../../../../translated_images/id/ml-realworld.26ee274671615577.webp)
> Sketchnote oleh [Tomomi Imura](https://www.twitter.com/girlie_mac)

Dalam kurikulum ini, Anda telah mempelajari banyak cara untuk menyiapkan data untuk pelatihan dan membuat model pembelajaran mesin. Anda telah membangun serangkaian model regresi klasik, pengelompokan, klasifikasi, pemrosesan bahasa alami, dan deret waktu. Selamat! Sekarang, Anda mungkin bertanya-tanya untuk apa semua ini... apa saja penerapan nyata model-model ini?

Meskipun AI, yang biasanya memanfaatkan pembelajaran mendalam, telah menarik banyak minat di industri, model pembelajaran mesin klasik masih memiliki banyak penerapan yang bermanfaat. Anda bahkan mungkin menggunakan beberapa penerapan ini sekarang! Dalam pelajaran ini, Anda akan menjelajahi bagaimana delapan industri dan bidang keahlian yang berbeda menggunakan jenis model ini untuk membuat aplikasi mereka lebih andal, tepercaya, cerdas, dan bermanfaat bagi pengguna.

## [Kuis prapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Keuangan

Sektor keuangan menawarkan banyak peluang untuk pembelajaran mesin. Banyak masalah di bidang ini cocok dimodelkan dan diselesaikan dengan menggunakan ML.

### Deteksi penipuan kartu kredit

Kita telah mempelajari [pengelompokan k-means](../../5-Clustering/2-K-Means/README.md) di bagian awal kursus ini, tetapi bagaimana cara menggunakannya untuk memecahkan masalah penipuan kartu kredit?

Pengelompokan k-means berguna dalam teknik deteksi penipuan kartu kredit yang disebut **deteksi pencilan**. Pencilan, atau penyimpangan dalam pengamatan terhadap sekumpulan data, dapat memberi tahu kita apakah kartu kredit sedang digunakan secara normal atau ada sesuatu yang tidak biasa terjadi. Seperti yang ditunjukkan dalam makalah yang ditautkan di bawah, Anda dapat mengurutkan data kartu kredit menggunakan algoritme pengelompokan k-means dan menetapkan setiap transaksi ke sebuah klaster berdasarkan tingkat pencilan yang tampak. Kemudian, Anda dapat mengevaluasi klaster paling berisiko untuk membedakan transaksi penipuan dari transaksi yang sah.
[Referensi](https://ijariie.com/manuscript/4783)

### Pengelolaan kekayaan

Dalam pengelolaan kekayaan, seseorang atau perusahaan mengelola investasi atas nama klien mereka. Tugas mereka adalah mempertahankan dan mengembangkan kekayaan dalam jangka panjang, sehingga penting untuk memilih investasi yang berkinerja baik.

Salah satu cara untuk mengevaluasi kinerja investasi tertentu adalah melalui regresi statistik. [Regresi linear](../../2-Regression/1-Tools/README.md) merupakan alat yang berguna untuk memahami kinerja suatu dana dibandingkan dengan tolok ukur tertentu. Kita juga dapat menyimpulkan apakah hasil regresi signifikan secara statistik, atau seberapa besar pengaruhnya terhadap investasi klien. Anda bahkan dapat memperluas analisis menggunakan regresi berganda, yang memungkinkan faktor risiko tambahan diperhitungkan. Untuk contoh cara kerjanya pada dana tertentu, lihat makalah di bawah ini tentang evaluasi kinerja dana menggunakan regresi.
[Referensi](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Pendidikan

Sektor pendidikan juga merupakan bidang yang sangat menarik untuk penerapan ML. Ada berbagai masalah menarik yang perlu ditangani, seperti mendeteksi kecurangan dalam ujian atau esai, atau mengelola bias, baik yang disengaja maupun tidak, dalam proses penilaian.

### Memprediksi perilaku siswa

[Coursera](https://www.coursera.org/), penyedia kursus daring terbuka, memiliki blog teknologi yang bagus tempat mereka membahas banyak keputusan rekayasa. Dalam studi kasus ini, mereka memetakan garis regresi untuk mencoba mengeksplorasi korelasi antara skor NPS yang rendah (Skor Promotor Bersih) dan tingkat siswa bertahan atau berhenti mengikuti kursus.
[Referensi](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Mengurangi bias

[Grammarly](https://grammarly.com), asisten penulisan yang memeriksa kesalahan ejaan dan tata bahasa, menggunakan [sistem pemrosesan bahasa alami](../../6-NLP/README.md) yang canggih di berbagai produknya. Mereka menerbitkan studi kasus menarik di blog teknologi mereka tentang cara menangani bias gender dalam pembelajaran mesin, yang telah Anda pelajari dalam [pelajaran pengantar tentang keadilan](../../1-Introduction/3-fairness/README.md).
[Referensi](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Ritel

Sektor ritel tentu dapat memperoleh manfaat dari penggunaan ML, mulai dari menciptakan perjalanan pelanggan yang lebih baik hingga mengelola persediaan secara optimal.

### Personalisasi perjalanan pelanggan

Di Wayfair, perusahaan yang menjual perlengkapan rumah seperti furnitur, membantu pelanggan menemukan produk yang sesuai dengan selera dan kebutuhan mereka merupakan hal yang sangat penting. Dalam artikel ini, para insinyur perusahaan menjelaskan cara mereka menggunakan ML dan NLP untuk "menampilkan hasil yang tepat bagi pelanggan". Yang menarik, Query Intent Engine mereka dibuat dengan menggunakan ekstraksi entitas, pelatihan pengklasifikasi, ekstraksi aset dan opini, serta pelabelan sentimen pada ulasan pelanggan. Ini adalah contoh klasik cara kerja NLP dalam ritel daring.
[Referensi](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Pengelolaan persediaan

Perusahaan inovatif dan gesit seperti [StitchFix](https://stitchfix.com), layanan kotak yang mengirimkan pakaian kepada konsumen, sangat mengandalkan ML untuk rekomendasi dan pengelolaan persediaan. Bahkan, tim penata gaya mereka bekerja sama dengan tim merchandising: "salah satu ilmuwan data kami mengutak-atik algoritme genetika dan menerapkannya pada pakaian untuk memprediksi jenis pakaian yang belum ada saat ini tetapi akan laris. Kami menyampaikan hasilnya kepada tim merchandising dan kini mereka dapat menggunakannya sebagai alat bantu."
[Referensi](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Layanan Kesehatan

Sektor layanan kesehatan dapat memanfaatkan ML untuk mengoptimalkan tugas penelitian serta masalah logistik, seperti pasien yang kembali dirawat atau upaya menghentikan penyebaran penyakit.

### Mengelola uji klinis

Toksisitas dalam uji klinis merupakan perhatian utama bagi produsen obat. Seberapa besar toksisitas yang masih dapat ditoleransi? Dalam penelitian ini, analisis terhadap berbagai metode uji klinis menghasilkan pendekatan baru untuk memprediksi kemungkinan hasil uji klinis. Secara khusus, mereka dapat menggunakan random forest untuk menghasilkan sebuah [pengklasifikasi](../../4-Classification/README.md) yang mampu membedakan kelompok obat.
[Referensi](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Pengelolaan pasien yang kembali dirawat di rumah sakit

Perawatan di rumah sakit mahal, terutama ketika pasien harus kembali dirawat. Makalah ini membahas sebuah perusahaan yang menggunakan ML untuk memprediksi kemungkinan pasien kembali dirawat dengan menggunakan algoritme [pengelompokan](../../5-Clustering/README.md) . Klaster ini membantu analis "menemukan kelompok pasien yang kembali dirawat yang mungkin memiliki penyebab umum".
[Referensi](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Pengelolaan penyakit

Selama pandemi COVID-19, para peneliti membandingkan model SIR, regresi linear, fungsi logistik, dan ARIMA untuk meramalkan jumlah kasus.
[Referensi](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ekologi dan Teknologi Hijau

Alam dan ekologi terdiri atas banyak sistem sensitif yang menyoroti keterkaitan antara hewan dan alam. Penting untuk dapat mengukur sistem-sistem ini secara akurat dan bertindak dengan tepat jika terjadi sesuatu, seperti kebakaran hutan atau penurunan populasi hewan.

### Pengelolaan hutan

Anda telah mempelajari [Pembelajaran Penguatan](../../8-Reinforcement/README.md) dalam pelajaran sebelumnya. Metode ini sangat berguna untuk memprediksi pola di alam. Secara khusus, metode ini dapat digunakan untuk memantau masalah ekologi seperti kebakaran hutan dan penyebaran spesies invasif. Di Kanada, sekelompok peneliti menggunakan Pembelajaran Penguatan untuk membangun model dinamika kebakaran hutan dari citra satelit. Dengan menggunakan "proses penyebaran spasial (SSP)", mereka menggambarkan kebakaran hutan sebagai "agen di setiap sel dalam lanskap". "Serangkaian tindakan yang dapat dilakukan api dari suatu lokasi pada waktu tertentu mencakup menyebar ke utara, selatan, timur, atau barat, atau tidak menyebar sama sekali."

Pendekatan ini membalik susunan RL yang biasanya digunakan karena dinamika Proses Keputusan Markov yang terkait (MDP) merupakan fungsi yang diketahui untuk penyebaran kebakaran hutan secara langsung." Baca selengkapnya tentang algoritme klasik yang digunakan kelompok ini melalui tautan di bawah.
[Referensi](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Pengindraan gerak hewan

Meskipun pembelajaran mendalam telah merevolusi pelacakan gerakan hewan secara visual (Anda dapat membuat sendiri [pelacak beruang kutub](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) di sini), ML klasik masih memiliki peran dalam tugas ini.

Sensor untuk melacak pergerakan hewan ternak dan IoT memanfaatkan pemrosesan visual jenis ini, tetapi teknik ML yang lebih dasar berguna untuk melakukan prapemrosesan data. Sebagai contoh, dalam makalah ini, postur domba dipantau dan dianalisis menggunakan berbagai algoritme pengklasifikasi. Anda mungkin mengenali kurva ROC di halaman 335.
[Referensi](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Pengelolaan Energi
  
Dalam pelajaran kita tentang [peramalan deret waktu](../../7-TimeSeries/README.md), kita menggunakan konsep meteran parkir pintar untuk menghasilkan pendapatan bagi suatu kota berdasarkan pemahaman tentang penawaran dan permintaan. Artikel ini membahas secara terperinci bagaimana pengelompokan, regresi, dan peramalan deret waktu digabungkan untuk membantu memprediksi penggunaan energi di masa mendatang di Irlandia berdasarkan data meteran pintar.
[Referensi](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Asuransi

Sektor asuransi adalah sektor lain yang menggunakan ML untuk membangun dan mengoptimalkan model keuangan dan aktuaria yang layak. 

### Pengelolaan volatilitas

MetLife, penyedia asuransi jiwa, menjelaskan secara terbuka cara mereka menganalisis dan mengurangi volatilitas dalam model keuangan mereka. Dalam artikel ini, Anda akan melihat visualisasi klasifikasi biner dan ordinal. Anda juga akan menemukan visualisasi peramalan.
[Referensi](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (salinan arsip)

## 🎨 Seni, Budaya, dan Sastra

Dalam bidang seni, misalnya jurnalisme, ada banyak masalah menarik. Mendeteksi berita palsu merupakan masalah besar karena terbukti dapat memengaruhi opini masyarakat dan bahkan meruntuhkan demokrasi. Museum juga dapat memperoleh manfaat dari ML, mulai dari menemukan keterkaitan antarartefak hingga merencanakan sumber daya.

### Deteksi berita palsu

Mendeteksi berita palsu telah menjadi permainan kucing-kucingan di media masa kini. Dalam artikel ini, para peneliti menyarankan agar sistem yang menggabungkan beberapa teknik ML yang telah kita pelajari diuji dan model terbaik diterapkan: "Sistem ini didasarkan pada pemrosesan bahasa alami untuk mengekstrak fitur dari data, lalu fitur-fitur ini digunakan untuk melatih pengklasifikasi pembelajaran mesin seperti Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD), dan Logistic Regression(LR)."
[Referensi](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Artikel ini menunjukkan bagaimana penggabungan berbagai ranah ML dapat menghasilkan temuan menarik yang membantu menghentikan penyebaran berita palsu dan mencegah dampak nyata; dalam kasus ini, pemicunya adalah penyebaran rumor tentang pengobatan COVID yang memicu kekerasan massa.

### ML di museum

Museum berada di ambang revolusi AI, ketika pengatalogan dan digitalisasi koleksi serta pencarian hubungan antarartefak menjadi semakin mudah seiring kemajuan teknologi. Proyek seperti [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) membantu mengungkap misteri koleksi yang sulit diakses, seperti Arsip Vatikan. Namun, aspek bisnis museum juga mendapat manfaat dari model ML.

Sebagai contoh, Art Institute of Chicago membangun model untuk memprediksi minat pengunjung dan waktu kunjungan mereka ke pameran. Tujuannya adalah menciptakan pengalaman pengunjung yang dipersonalisasi dan dioptimalkan setiap kali mereka mengunjungi museum. "Pada tahun fiskal 2017, model tersebut memprediksi jumlah pengunjung dan penerimaan dengan akurasi hingga 1 persen, kata Andrew Simnick, wakil presiden senior di Art Institute."
[Referensi](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Pemasaran

### Segmentasi pelanggan

Strategi pemasaran yang paling efektif menargetkan pelanggan dengan cara berbeda berdasarkan berbagai pengelompokan. Analisis klaster dapat membantu mengidentifikasi kelompok pelanggan untuk pemasaran yang lebih terarah. Pelajari lebih lanjut dalam [ikhtisar analisis klaster dalam pemasaran](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Tantangan

Identifikasi sektor lain yang memperoleh manfaat dari beberapa teknik yang Anda pelajari dalam kurikulum ini, lalu cari tahu bagaimana sektor tersebut menggunakan ML.

## [Kuis pascapelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Tinjauan & Belajar Mandiri

Tim ilmu data Wayfair memiliki beberapa video menarik tentang cara mereka menggunakan ML di perusahaan. Video-video tersebut layak untuk [ditonton](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Tugas

[Perburuan ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->