# Nota penutup: Pembelajaran mesin dalam dunia sebenar


![Ringkasan pembelajaran mesin dalam dunia sebenar dalam bentuk nota visual](../../../../translated_images/ms/ml-realworld.26ee274671615577.webp)
> Nota visual oleh [Tomomi Imura](https://www.twitter.com/girlie_mac)

Dalam kurikulum ini, anda telah mempelajari pelbagai cara untuk menyediakan data bagi latihan dan membina model pembelajaran mesin. Anda telah membina beberapa model regresi klasik, pengelompokan, pengelasan, pemprosesan bahasa semula jadi dan siri masa. Tahniah! Sekarang, anda mungkin tertanya-tanya untuk apa semua ini... apakah aplikasi sebenar model-model ini?

Walaupun AI telah menarik banyak minat dalam industri, dan biasanya memanfaatkan pembelajaran mendalam, model pembelajaran mesin klasik masih mempunyai aplikasi yang bernilai. Anda mungkin menggunakan beberapa aplikasi ini hari ini! Dalam pelajaran ini, anda akan meneroka cara lapan industri dan bidang khusus yang berbeza menggunakan jenis model ini untuk menjadikan aplikasi mereka lebih berprestasi, boleh dipercayai, pintar dan bernilai kepada pengguna.

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Kewangan

Sektor kewangan menawarkan banyak peluang untuk pembelajaran mesin. Banyak masalah dalam bidang ini sesuai dimodelkan dan diselesaikan menggunakan ML.

### Pengesanan penipuan kad kredit

Kita telah mempelajari tentang [pengelompokan k-means](../../5-Clustering/2-K-Means/README.md) sebelum ini dalam kursus ini, tetapi bagaimana ia boleh digunakan untuk menyelesaikan masalah berkaitan penipuan kad kredit?

Pengelompokan k-means berguna dalam teknik pengesanan penipuan kad kredit yang dipanggil **pengesanan pencilan**. Pencilan, atau penyimpangan dalam pemerhatian terhadap set data, boleh menunjukkan sama ada kad kredit digunakan secara normal atau jika sesuatu yang luar biasa sedang berlaku. Seperti yang ditunjukkan dalam makalah yang dipautkan di bawah, anda boleh mengisih data kad kredit menggunakan algoritma pengelompokan k-means dan menetapkan setiap transaksi kepada kelompok berdasarkan tahap pencilan transaksi itu. Kemudian, anda boleh menilai kelompok yang paling berisiko untuk mengenal pasti transaksi penipuan berbanding transaksi yang sah.
[Rujukan](https://ijariie.com/manuscript/4783)

### Pengurusan kekayaan

Dalam pengurusan kekayaan, individu atau firma mengurus pelaburan bagi pihak pelanggan mereka. Tugas mereka adalah untuk mengekalkan dan mengembangkan kekayaan dalam jangka panjang, jadi penting untuk memilih pelaburan yang memberikan prestasi baik.

Salah satu cara untuk menilai prestasi sesuatu pelaburan ialah melalui regresi statistik. [Regresi linear](../../2-Regression/1-Tools/README.md) ialah alat yang berguna untuk memahami prestasi dana berbanding suatu penanda aras. Kita juga boleh menentukan sama ada hasil regresi itu signifikan secara statistik atau sejauh mana hasil itu akan mempengaruhi pelaburan pelanggan. Anda juga boleh mengembangkan analisis dengan menggunakan regresi berbilang, yang mengambil kira faktor risiko tambahan. Untuk melihat contoh cara pendekatan ini berfungsi bagi dana tertentu, rujuk makalah di bawah tentang penilaian prestasi dana menggunakan regresi.
[Rujukan](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Pendidikan

Sektor pendidikan juga merupakan bidang yang sangat menarik untuk penerapan ML. Terdapat masalah menarik yang boleh ditangani, seperti mengesan penipuan dalam ujian atau esei, atau mengurus bias, sama ada disengajakan atau tidak, dalam proses pemarkahan.

### Meramalkan tingkah laku pelajar

[Coursera](https://www.coursera.org/), penyedia kursus terbuka dalam talian, mempunyai blog teknologi yang hebat yang membincangkan pelbagai keputusan kejuruteraan. Dalam kajian kes ini, mereka memplot garis regresi untuk menyiasat sebarang korelasi antara NPS yang rendah (Skor Promoter Bersih) dengan pengekalan atau keciciran kursus.
[Rujukan](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Mengurangkan bias

[Grammarly](https://grammarly.com), pembantu penulisan yang menyemak kesalahan ejaan dan tatabahasa, menggunakan sistem [pemprosesan bahasa semula jadi](../../6-NLP/README.md) yang canggih dalam produknya. Mereka menerbitkan kajian kes menarik di blog teknologi mereka tentang cara mereka menangani bias jantina dalam pembelajaran mesin, yang telah anda pelajari dalam pelajaran kami tentang [keadilan pengenalan](../../1-Introduction/3-fairness/README.md).
[Rujukan](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Peruncitan

Sektor peruncitan sememangnya boleh mendapat manfaat daripada penggunaan ML, daripada mencipta perjalanan pelanggan yang lebih baik hinggalah menyimpan inventori secara optimum.

### Memperibadikan perjalanan pelanggan

Di Wayfair, sebuah syarikat yang menjual barangan rumah seperti perabot, membantu pelanggan mencari produk yang sesuai dengan cita rasa dan keperluan mereka amat penting. Dalam artikel ini, jurutera syarikat tersebut menerangkan cara mereka menggunakan ML dan NLP untuk “memaparkan hasil yang tepat kepada pelanggan”. Yang ketara, Query Intent Engine mereka dibina untuk menggunakan pengekstrakan entiti, latihan pengelas, pengekstrakan aset dan pendapat, serta penandaan sentimen pada ulasan pelanggan. Ini ialah contoh klasik cara NLP berfungsi dalam peruncitan dalam talian.
[Rujukan](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Pengurusan inventori

Syarikat inovatif dan tangkas seperti [StitchFix](https://stitchfix.com), perkhidmatan kotak yang menghantar pakaian kepada pengguna, sangat bergantung pada ML untuk cadangan dan pengurusan inventori. Pasukan penggayaan mereka bekerjasama dengan pasukan dagangan: “salah seorang saintis data kami mencuba algoritma genetik dan menggunakannya pada pakaian untuk meramalkan jenis pakaian yang belum wujud hari ini tetapi berpotensi berjaya. Kami membawanya kepada pasukan dagangan dan kini mereka boleh menggunakannya sebagai alat.”
[Rujukan](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Penjagaan kesihatan

Sektor penjagaan kesihatan boleh memanfaatkan ML untuk mengoptimumkan tugas penyelidikan serta masalah logistik, seperti kemasukan semula pesakit atau mencegah penyebaran penyakit.

### Mengurus ujian klinikal

Ketoksikan dalam ujian klinikal merupakan kebimbangan utama bagi pengeluar ubat. Berapakah tahap ketoksikan yang boleh diterima? Dalam kajian ini, analisis pelbagai kaedah ujian klinikal membawa kepada pembangunan pendekatan baharu untuk meramalkan kebarangkalian hasil ujian klinikal. Secara khusus, mereka dapat menggunakan random forest untuk menghasilkan [pengelas](../../4-Classification/README.md) yang dapat membezakan kumpulan ubat.
[Rujukan](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Pengurusan kemasukan semula ke hospital

Penjagaan hospital menelan belanja yang tinggi, terutamanya apabila pesakit perlu dimasukkan semula. Makalah ini membincangkan sebuah syarikat yang menggunakan ML untuk meramalkan kemungkinan kemasukan semula menggunakan algoritma [pengelompokan](../../5-Clustering/README.md) . Kelompok ini membantu penganalisis “menemui kumpulan kemasukan semula yang mungkin mempunyai punca yang sama”.
[Rujukan](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Pengurusan penyakit

Semasa pandemik COVID-19, para penyelidik membandingkan model SIR, regresi linear, fungsi logistik dan ARIMA untuk meramalkan kes.
[Rujukan](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ekologi dan teknologi hijau

Alam semula jadi dan ekologi terdiri daripada banyak sistem sensitif yang menumpukan pada hubungan antara haiwan dengan alam. Penting untuk mengukur sistem ini dengan tepat dan mengambil tindakan sewajarnya jika sesuatu berlaku, seperti kebakaran hutan atau penurunan populasi haiwan.

### Pengurusan hutan

Anda telah mempelajari tentang [Pembelajaran Pengukuhan](../../8-Reinforcement/README.md) dalam pelajaran terdahulu. Kaedah ini amat berguna untuk meramalkan corak alam semula jadi. Khususnya, kaedah ini boleh digunakan untuk menjejaki masalah ekologi seperti kebakaran hutan dan penyebaran spesies invasif. Di Kanada, sekumpulan penyelidik menggunakan Pembelajaran Pengukuhan untuk membina model dinamik kebakaran hutan daripada imej satelit. Dengan menggunakan “proses penyebaran ruang” yang inovatif (SSP)”, mereka membayangkan kebakaran hutan sebagai “agen di mana-mana sel dalam landskap”. “Set tindakan yang boleh diambil oleh api dari sesuatu lokasi pada bila-bila masa termasuk merebak ke utara, selatan, timur atau barat, atau tidak merebak.

Pendekatan ini membalikkan persediaan RL yang lazim kerana dinamik Proses Keputusan Markov yang berkaitan (MDP) ialah fungsi yang diketahui bagi penyebaran kebakaran hutan serta-merta.” Baca lebih lanjut tentang algoritma klasik yang digunakan oleh kumpulan ini melalui pautan di bawah.
[Rujukan](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Pengesanan gerakan haiwan

Walaupun pembelajaran mendalam telah mencetuskan revolusi dalam penjejakan pergerakan haiwan secara visual (anda boleh membina sendiri [penjejak beruang kutub](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) di sini), ML klasik masih berguna untuk tugas ini.

Penderia untuk menjejaki pergerakan haiwan ternakan dan IoT menggunakan pemprosesan visual jenis ini, tetapi teknik ML yang lebih asas juga berguna untuk prapemprosesan data. Contohnya, dalam makalah ini, postur biri-biri dipantau dan dianalisis menggunakan pelbagai algoritma pengelas. Anda mungkin mengenali lengkung ROC pada halaman 335.
[Rujukan](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Pengurusan tenaga
  
Dalam pelajaran kami tentang [ramalan siri masa](../../7-TimeSeries/README.md), kita menggunakan konsep meter parkir pintar untuk menjana pendapatan bagi sebuah bandar dengan memahami penawaran dan permintaan. Artikel ini membincangkan secara terperinci bagaimana pengelompokan, regresi dan ramalan siri masa digabungkan untuk membantu meramalkan penggunaan tenaga pada masa hadapan di Ireland berdasarkan pemeteran pintar.
[Rujukan](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Insurans

Sektor insurans ialah satu lagi sektor yang menggunakan ML untuk membina dan mengoptimumkan model kewangan dan aktuari yang berdaya maju. 

### Pengurusan kemeruapan

MetLife, penyedia insurans hayat, menjelaskan cara mereka menganalisis dan mengurangkan kemeruapan dalam model kewangan mereka. Dalam artikel ini, anda akan melihat visualisasi pengelasan binari dan ordinal. Anda juga akan menemui visualisasi ramalan.
[Rujukan](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (salinan arkib)

## 🎨 Seni, budaya dan kesusasteraan

Dalam bidang seni, contohnya kewartawanan, terdapat banyak masalah menarik. Pengesanan berita palsu merupakan masalah besar kerana terbukti mempengaruhi pendapat orang ramai malah menggulingkan demokrasi. Muzium juga boleh mendapat manfaat daripada penggunaan ML untuk pelbagai perkara, daripada mencari hubungan antara artifak hinggalah perancangan sumber.

### Pengesanan berita palsu

Mengesan berita palsu telah menjadi permainan kucing dan tikus dalam media masa kini. Dalam artikel ini, para penyelidik mencadangkan agar sistem yang menggabungkan beberapa teknik ML yang telah kita pelajari diuji dan model terbaik digunakan: “Sistem ini berasaskan pemprosesan bahasa semula jadi untuk mengekstrak ciri daripada data, kemudian ciri-ciri ini digunakan untuk melatih pengelas pembelajaran mesin seperti Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)dan Logistic Regression(LR)."
[Rujukan](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Artikel ini menunjukkan bagaimana penggabungan pelbagai bidang ML boleh menghasilkan dapatan menarik yang membantu menghentikan penyebaran berita palsu dan mengelakkan kemudaratan sebenar; dalam kes ini, pencetusnya ialah penyebaran khabar angin tentang rawatan COVID yang mencetuskan keganasan kumpulan.

### ML muzium

Muzium berada di ambang revolusi AI yang menjadikan pengkatalogan dan pendigitalan koleksi serta pencarian hubungan antara artifak semakin mudah seiring kemajuan teknologi. Projek seperti [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) membantu membuka rahsia koleksi yang sukar diakses seperti Arkib Vatican. Namun, aspek perniagaan muzium juga mendapat manfaat daripada model ML.

Contohnya, Art Institute of Chicago membina model untuk meramalkan perkara yang diminati pengunjung dan masa mereka akan menghadiri pameran. Matlamatnya adalah untuk mencipta pengalaman pengunjung yang diperibadikan dan dioptimumkan setiap kali mereka melawat muzium. “Dalam tahun fiskal 2017, model ini meramalkan jumlah kehadiran dan kemasukan dengan ketepatan dalam lingkungan 1 peratus,” kata Andrew Simnick, naib presiden kanan di Art Institute.
[Rujukan](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Pemasaran

### Segmentasi pelanggan

Strategi pemasaran yang paling berkesan menyasarkan pelanggan dengan cara yang berbeza berdasarkan pelbagai pengelompokan. Analisis kelompok boleh membantu mengenal pasti kumpulan pelanggan untuk pemasaran yang lebih bersasar. Ketahui lebih lanjut dalam [gambaran keseluruhan analisis kelompok dalam pemasaran](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Cabaran

Kenal pasti sektor lain yang mendapat manfaat daripada beberapa teknik yang anda pelajari dalam kurikulum ini, dan ketahui cara sektor itu menggunakan ML.

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Ulasan & kajian kendiri

Pasukan sains data Wayfair mempunyai beberapa video menarik tentang cara mereka menggunakan ML di syarikat mereka. Anda patut [menontonnya](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Tugasan

[Pemburuan ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->