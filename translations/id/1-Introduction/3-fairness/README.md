# Membangun solusi Machine Learning dengan AI yang bertanggung jawab
 
![Ringkasan AI yang bertanggung jawab dalam Machine Learning dalam bentuk sketchnote](../../../../translated_images/id/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote oleh [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Kuis sebelum pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Pendahuluan

Dalam kurikulum ini, Anda akan mulai mengetahui bagaimana machine learning dapat dan sedang memengaruhi kehidupan kita sehari-hari. Bahkan saat ini, sistem dan model terlibat dalam pengambilan keputusan sehari-hari, seperti diagnosis layanan kesehatan, persetujuan pinjaman, atau pendeteksian penipuan. Karena itu, penting agar model-model ini bekerja dengan baik untuk menghasilkan keluaran yang dapat dipercaya. Seperti halnya aplikasi perangkat lunak, sistem AI bisa saja tidak memenuhi harapan atau menghasilkan keluaran yang tidak diinginkan. Itulah sebabnya kita perlu memahami dan menjelaskan perilaku model AI. 

Bayangkan apa yang dapat terjadi ketika data yang Anda gunakan untuk membangun model-model ini tidak mencakup kelompok demografis tertentu, seperti ras, gender, pandangan politik, agama, atau terlalu banyak mewakili kelompok demografis tertentu. Bagaimana jika keluaran model ditafsirkan sehingga menguntungkan kelompok demografis tertentu? Apa konsekuensinya bagi aplikasi tersebut? Selain itu, apa yang terjadi ketika model memberikan hasil yang merugikan dan membahayakan orang? Siapa yang bertanggung jawab atas perilaku sistem AI? Inilah beberapa pertanyaan yang akan kita bahas dalam kurikulum ini. 

Dalam pelajaran ini, Anda akan: 

- Meningkatkan kesadaran akan pentingnya keadilan dalam machine learning dan dampak buruk terkait keadilan.
- Mengenal praktik menelaah pencilan dan skenario yang tidak biasa untuk memastikan keandalan dan keselamatan
- Memahami perlunya memberdayakan semua orang dengan merancang sistem yang inklusif
- Mendalami betapa pentingnya melindungi privasi dan keamanan data serta orang
- Memahami pentingnya pendekatan kotak transparan untuk menjelaskan perilaku model AI
- Memahami bahwa akuntabilitas sangat penting untuk membangun kepercayaan terhadap sistem AI

## Prasyarat

Sebagai prasyarat, silakan ikuti Jalur Pembelajaran "Prinsip AI yang Bertanggung Jawab" dan tonton video di bawah ini tentang topik tersebut:

Pelajari lebih lanjut tentang AI yang Bertanggung Jawab dengan mengikuti [Jalur Pembelajaran](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Pendekatan Microsoft terhadap AI yang Bertanggung Jawab](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Klik gambar di atas untuk menonton video: Pendekatan Microsoft terhadap AI yang Bertanggung Jawab

## Keadilan

Sistem AI harus memperlakukan semua orang secara adil dan menghindari perlakuan berbeda terhadap kelompok orang yang serupa. Misalnya, ketika sistem AI memberikan panduan tentang perawatan medis, pengajuan pinjaman, atau pekerjaan, sistem tersebut harus memberikan rekomendasi yang sama kepada semua orang dengan gejala, keadaan keuangan, atau kualifikasi profesional yang serupa. Kita semua sebagai manusia memiliki bias bawaan yang memengaruhi keputusan dan tindakan kita. Bias ini dapat terlihat dalam data yang kita gunakan untuk melatih sistem AI. Manipulasi semacam itu terkadang dapat terjadi tanpa disengaja. Sering kali sulit untuk menyadari bahwa kita sedang memasukkan bias ke dalam data. 

**“Ketidakadilan”** mencakup dampak negatif, atau "kerugian", bagi sekelompok orang, misalnya kelompok yang didefinisikan berdasarkan ras, gender, usia, atau status disabilitas. Dampak buruk utama terkait keadilan dapat diklasifikasikan sebagai berikut: 

- **Alokasi**, misalnya, jika satu gender atau etnis lebih diutamakan daripada yang lain.
- **Kualitas layanan**. Jika Anda melatih model dengan data untuk satu skenario tertentu, padahal kenyataannya jauh lebih kompleks, layanan yang dihasilkan akan berkinerja buruk. Misalnya, dispenser sabun cair yang tampaknya tidak dapat mendeteksi orang berkulit gelap. [Referensi](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Pencemaran nama baik**. Mengkritik dan memberi label secara tidak adil terhadap sesuatu atau seseorang. Misalnya, teknologi pemberian label gambar terkenal karena keliru memberi label gambar orang berkulit gelap sebagai gorila.
- **Representasi berlebih atau kurang**. Intinya, kelompok tertentu tidak terlihat dalam profesi tertentu, dan layanan atau fungsi apa pun yang terus mendorong hal tersebut turut menimbulkan kerugian.
- **Stereotip**. Mengaitkan suatu kelompok dengan atribut yang telah ditentukan sebelumnya. Misalnya, sistem penerjemahan bahasa antara bahasa Inggris dan Turki mungkin tidak akurat karena kata-kata yang memiliki asosiasi stereotip terhadap gender.

![terjemahan ke bahasa Turki](../../../../translated_images/id/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> terjemahan ke bahasa Turki

![terjemahan kembali ke bahasa Inggris](../../../../translated_images/id/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> terjemahan kembali ke bahasa Inggris

Saat merancang dan menguji sistem AI, kita perlu memastikan bahwa AI bersikap adil dan tidak diprogram untuk membuat keputusan yang bias atau diskriminatif, yang juga dilarang dilakukan oleh manusia. Menjamin keadilan dalam AI dan machine learning tetap merupakan tantangan sosioteknis yang kompleks. 

### Keandalan dan keselamatan

Untuk membangun kepercayaan, sistem AI harus andal, aman, dan konsisten dalam kondisi normal maupun tak terduga. Penting untuk mengetahui bagaimana sistem AI berperilaku dalam beragam situasi, terutama situasi yang menyimpang. Saat membangun solusi AI, perhatian yang besar perlu diberikan pada cara menangani berbagai keadaan yang mungkin dihadapi oleh solusi AI tersebut. Misalnya, mobil swakemudi harus menjadikan keselamatan orang sebagai prioritas utama. Oleh karena itu, AI yang menggerakkan mobil tersebut perlu mempertimbangkan semua kemungkinan skenario yang dapat dihadapi mobil, seperti malam hari, badai petir atau badai salju, anak-anak yang berlari menyeberang jalan, hewan peliharaan, pekerjaan konstruksi jalan, dan sebagainya. Kemampuan sistem AI untuk menangani berbagai kondisi secara andal dan aman mencerminkan seberapa jauh ilmuwan data atau pengembang AI mengantisipasi berbagai situasi selama perancangan atau pengujian sistem.  

> [🎥 Klik di sini untuk menonton video: Keandalan dan keselamatan dalam AI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inklusivitas

Sistem AI harus dirancang untuk melibatkan dan memberdayakan semua orang. Saat merancang dan menerapkan sistem AI, ilmuwan data dan pengembang AI mengidentifikasi serta mengatasi potensi hambatan dalam sistem yang dapat secara tidak sengaja mengecualikan orang. Misalnya, ada 1 miliar orang penyandang disabilitas di seluruh dunia. Dengan kemajuan AI, mereka dapat mengakses berbagai informasi dan peluang dengan lebih mudah dalam kehidupan sehari-hari. Dengan mengatasi hambatan tersebut, kita membuka peluang untuk berinovasi dan mengembangkan produk AI dengan pengalaman yang lebih baik dan bermanfaat bagi semua orang. 

> [🎥 Klik di sini untuk menonton video: Inklusivitas dalam AI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Keamanan dan privasi 

Sistem AI harus aman dan menghormati privasi orang. Kepercayaan orang terhadap sistem akan berkurang jika sistem tersebut membahayakan privasi, informasi, atau kehidupan mereka. Saat melatih model machine learning, kita mengandalkan data untuk menghasilkan hasil terbaik. Dalam prosesnya, asal-usul dan integritas data harus dipertimbangkan. Misalnya, apakah data dikirimkan oleh pengguna atau tersedia untuk umum? Selanjutnya, saat bekerja dengan data, sangat penting untuk mengembangkan sistem AI yang dapat melindungi informasi rahasia dan menahan serangan. Seiring AI semakin banyak digunakan, perlindungan privasi dan pengamanan informasi pribadi maupun bisnis yang penting menjadi semakin penting dan kompleks. Masalah privasi dan keamanan data memerlukan perhatian khusus dalam AI karena akses ke data sangat penting agar sistem AI dapat membuat prediksi dan keputusan yang akurat serta berdasarkan informasi tentang orang. 

> [🎥 Klik di sini untuk menonton video: Keamanan dalam AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Sebagai sebuah industri, kita telah mencapai kemajuan signifikan dalam privasi dan keamanan, yang sebagian besar didorong oleh peraturan seperti GDPR (Peraturan Perlindungan Data Umum). 
- Namun, dengan sistem AI, kita harus menyadari adanya ketegangan antara kebutuhan akan lebih banyak data pribadi agar sistem menjadi lebih personal dan efektif dengan privasi. 
- Sama seperti saat komputer yang terhubung melalui internet mulai hadir, kita juga melihat lonjakan besar dalam jumlah masalah keamanan yang berkaitan dengan AI. 
- Pada saat yang sama, kita melihat AI digunakan untuk meningkatkan keamanan. Misalnya, saat ini sebagian besar pemindai antivirus modern menggunakan heuristik AI. 
- Kita perlu memastikan bahwa proses Ilmu Data kita berpadu secara harmonis dengan praktik privasi dan keamanan terbaru. 


### Transparansi
Sistem AI harus mudah dipahami. Bagian penting dari transparansi adalah menjelaskan perilaku sistem AI dan komponennya. Meningkatkan pemahaman tentang sistem AI mengharuskan para pemangku kepentingan memahami bagaimana dan mengapa sistem tersebut berfungsi, sehingga mereka dapat mengidentifikasi potensi masalah kinerja, masalah keselamatan dan privasi, bias, praktik yang mengecualikan, atau hasil yang tidak diinginkan. Kami juga percaya bahwa pengguna sistem AI harus bersikap jujur dan terbuka mengenai kapan, mengapa, dan bagaimana mereka memilih untuk menerapkannya, serta mengenai keterbatasan sistem yang mereka gunakan. Misalnya, jika sebuah bank menggunakan sistem AI untuk membantu mengambil keputusan pemberian pinjaman kepada konsumen, penting untuk memeriksa hasilnya dan memahami data apa yang memengaruhi rekomendasi sistem. Pemerintah mulai mengatur AI di berbagai industri, sehingga ilmuwan data dan organisasi harus menjelaskan apakah suatu sistem AI memenuhi persyaratan peraturan, terutama ketika terjadi hasil yang tidak diinginkan. 

> [🎥 Klik di sini untuk menonton video: Transparansi dalam AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Karena sistem AI sangat kompleks, sulit untuk memahami cara kerjanya dan menafsirkan hasilnya. 
- Kurangnya pemahaman ini memengaruhi cara sistem tersebut dikelola, dioperasikan, dan didokumentasikan. 
- Yang lebih penting, kurangnya pemahaman ini memengaruhi keputusan yang dibuat berdasarkan hasil dari sistem tersebut. 

### Akuntabilitas 
 
Orang-orang yang merancang dan menerapkan sistem AI harus bertanggung jawab atas cara sistem mereka beroperasi. Akuntabilitas sangat penting terutama untuk teknologi yang penggunaannya sensitif, seperti pengenalan wajah. Baru-baru ini, permintaan akan teknologi pengenalan wajah meningkat, terutama dari lembaga penegak hukum yang melihat potensi teknologi ini untuk hal-hal seperti menemukan anak yang hilang. Namun, pemerintah berpotensi menggunakan teknologi ini untuk membahayakan kebebasan mendasar warga negaranya, misalnya dengan memungkinkan pengawasan terus-menerus terhadap individu tertentu. Oleh karena itu, ilmuwan data dan organisasi perlu bertanggung jawab atas dampak sistem AI mereka terhadap individu atau masyarakat.

[![Peneliti AI Terkemuka Memperingatkan tentang Pengawasan Massal melalui Pengenalan Wajah](../../../../translated_images/id/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Klik gambar di atas untuk menonton video: Peringatan tentang Pengawasan Massal melalui Pengenalan Wajah 

Pada akhirnya, salah satu pertanyaan terbesar bagi generasi kita—generasi pertama yang membawa AI ke tengah masyarakat—adalah bagaimana memastikan komputer tetap bertanggung jawab kepada manusia dan bagaimana memastikan orang-orang yang merancang komputer tetap bertanggung jawab kepada semua orang.

## Penilaian dampak 

Sebelum melatih model machine learning, penting untuk melakukan penilaian dampak agar memahami tujuan sistem AI; tujuan penggunaannya; tempat penerapannya; dan siapa yang akan berinteraksi dengan sistem tersebut. Hal-hal ini membantu peninjau(atau) penguji sistem mengetahui faktor-faktor yang perlu dipertimbangkan saat mengidentifikasi potensi risiko dan konsekuensi yang diperkirakan.

Berikut adalah area yang perlu diperhatikan saat melakukan penilaian dampak:

* **Dampak buruk terhadap individu**.  Mewaspadai batasan atau persyaratan, penggunaan yang tidak didukung, maupun keterbatasan yang diketahui dan menghambat kinerja sistem sangat penting untuk memastikan bahwa sistem tidak digunakan dengan cara yang dapat membahayakan individu.
* **Persyaratan data**.  Memahami bagaimana dan di mana sistem akan menggunakan data memungkinkan peninjau untuk menelaah persyaratan data yang perlu Anda perhatikan (misalnya, peraturan data GDPR atau HIPAA). Selain itu, periksa apakah sumber atau jumlah data memadai untuk pelatihan.
* **Ringkasan dampak**.  Kumpulkan daftar potensi kerugian yang dapat timbul dari penggunaan sistem. Sepanjang siklus hidup ML, tinjau apakah masalah yang teridentifikasi telah dikurangi atau ditangani.
* **Tujuan yang berlaku** untuk masing-masing dari enam prinsip inti. Nilai apakah tujuan dari setiap prinsip telah tercapai dan apakah masih ada kesenjangan.


## Debugging dengan AI yang bertanggung jawab  

Seperti halnya debugging aplikasi perangkat lunak, debugging sistem AI merupakan proses penting untuk mengidentifikasi dan menyelesaikan masalah dalam sistem. Ada banyak faktor yang dapat menyebabkan model tidak berkinerja sesuai harapan atau tidak beroperasi secara bertanggung jawab. Sebagian besar metrik kinerja model tradisional merupakan agregat kuantitatif dari kinerja model, yang tidak cukup untuk menganalisis bagaimana model melanggar prinsip AI yang bertanggung jawab. Selain itu, model machine learning adalah kotak hitam yang membuat kita sulit memahami faktor yang mendorong hasilnya atau memberikan penjelasan saat model melakukan kesalahan. Nanti dalam kursus ini, kita akan mempelajari cara menggunakan dasbor Responsible AI untuk membantu men-debug sistem AI. Dasbor ini menyediakan alat menyeluruh bagi ilmuwan data dan pengembang AI untuk melakukan:

* **Analisis kesalahan**.  Mengidentifikasi distribusi kesalahan model yang dapat memengaruhi keadilan atau keandalan sistem.
* **Ikhtisar model**. Menemukan bagian-bagian yang menunjukkan kesenjangan kinerja model di antara kelompok data.
* **Analisis data**.  Memahami distribusi data dan mengidentifikasi potensi bias dalam data yang dapat menyebabkan masalah keadilan, inklusivitas, dan keandalan.
* **Interpretabilitas model**. Memahami hal-hal yang memengaruhi atau mendorong prediksi model. Ini membantu menjelaskan perilaku model, yang penting bagi transparansi dan akuntabilitas.


## 🚀 Tantangan 
 
Untuk mencegah timbulnya kerugian sejak awal, kita harus: 

- memastikan keberagaman latar belakang dan sudut pandang di antara orang-orang yang mengerjakan sistem 
- berinvestasi dalam himpunan data yang mencerminkan keberagaman masyarakat kita 
- mengembangkan metode yang lebih baik di sepanjang siklus hidup machine learning untuk mendeteksi dan memperbaiki AI yang tidak bertanggung jawab saat hal itu terjadi 

Pikirkan skenario kehidupan nyata ketika ketidakandalan model terlihat dalam proses pembangunan dan penggunaan model. Apa lagi yang perlu kita pertimbangkan? 

## [Kuis setelah pelajaran](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Tinjauan dan Belajar Mandiri 
 
Dalam pelajaran ini, Anda telah mempelajari beberapa dasar konsep keadilan dan ketidakadilan dalam machine learning.  
 
Tonton lokakarya ini untuk mendalami topik-topik tersebut: 

- Mengupayakan AI yang bertanggung jawab: Menerapkan prinsip ke dalam praktik oleh Besmira Nushi, Mehrnoosh Sameki, dan Amit Sharma

[![Responsible AI Toolbox: Kerangka kerja sumber terbuka untuk membangun AI yang bertanggung jawab](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Klik gambar di atas untuk menonton video: RAI Toolbox: Kerangka kerja sumber terbuka untuk membangun AI yang bertanggung jawab oleh Besmira Nushi, Mehrnoosh Sameki, dan Amit Sharma

Baca juga: 

- Pusat sumber daya RAI Microsoft: [Sumber Daya AI yang Bertanggung Jawab – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Grup riset FATE Microsoft: [FATE: Keadilan, Akuntabilitas, Transparansi, dan Etika dalam AI - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Repositori GitHub Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Baca tentang alat Azure Machine Learning untuk memastikan keadilan:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Tugas

[Jelajahi RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->