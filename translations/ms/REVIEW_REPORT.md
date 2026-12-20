# Semakan kesihatan repositori

Tarikh semakan: **9 Disember 2026**. Garis dasar asal: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Pembaikan kemudian dan pengesahan calon menggunakan cabang yang dikenal pasti secara individu seperti yang diterangkan di bawah; ini **bukan** pensijilan pascapembaikan tunggal yang bersih bagi setiap tutorial.

Semakan ini mengikuti `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, dan `TROUBLESHOOTING.md`. Daftar keluar jarang tidak menyertakan `translations/` dan `translated_images/`. Pembaikan hanya menyasarkan sumber bahasa Inggeris; terjemahan kurikulum yang dijana perlu disegerakkan semula melalui Co-op Translator. Pengarang sedia ada, penghargaan, pelesenan dan ruang letak latihan pelajar dikekalkan.

## 1. Ringkasan eksekutif

**Kesihatan keseluruhan: 5/10, sementara.** Ini ialah pertimbangan penyelenggara, bukan skor kualiti statistik. Pelaksanaan, ketepatan teknikal, pautan, pengesahan keselamatan dan automasi penyelenggaraan masing-masing menerima 1/2: penambahbaikan ketara telah disahkan, tetapi tiada satu pun bidang itu mendapat pengesahan penuh. Skor ini tidak boleh ditafsirkan sebagai kelulusan keluaran.

Lejar pelaksanaan awal mengandungi **51 buku nota: 20 lulus, 22 gagal dan 9 disekat kerana R tidak tersedia**. Daripada 42 buku nota Python, 20 berjaya diselesaikan pada mulanya; latihan kosong termasuk dalam kiraan mentah tersebut. Pelaksanaan semula bersasar kemudiannya mengesahkan penyelesaian yang dibaiki, struktur permulaan yang dipulihkan, ramalan Flask sebenar, inferens ONNX, aplikasi kuiz dan navigasi Docsify. Permulaan kosong yang lulus hanyalah semakan asap/pelaksanaan penghurai, bukan penyempurnaan pelajarannya.

Sembilan PR pembaikan khusus telah dibuka. GitHub kemudiannya melaporkan kesemua sembilan telah digabungkan; penggabungan itu berlaku di luar arahan penggabungan sesi ini. Semua 25 PR terbuka sedia ada telah menerima semakan dengan pengawal HEAD; dua semakan masa jalan dikemas kini selepas pelaksanaan panjangnya selesai. Tujuh isu asal masih terbuka dengan keputusan dan draf komen di bawah.

### 10 risiko dan keputusan tertinggi yang masih belum diselesaikan

1. **Kebocoran penilaian:** data pengelasan diambil sampelnya semula sebelum pemisahan latihan/ujian dalam sumber asal. #1069 ialah pembetulan substantif; pengesahan gabungan Python dengan #1070 lulus, tetapi masih memerlukan semakan penyelenggara.
2. **Kelayakan merentas bahasa tidak lengkap:** sembilan buku nota R dan sembilan sumber Rmd tidak dilaksanakan atau/dipaparkan. Keserasian pakej R dan HTML yang dijana R tidak dapat diperakui melalui pelaksanaan Python.
3. **API pembelajaran pengukuhan lama:** #Penyelesaian Gymnasium 1087 berjaya dilaksanakan, tetapi migrasi masih merupakan PR fungsi sedia ada yang memerlukan semakan. Satu pelaksanaan stokastik memperoleh purata ganjaran 190.17; ini tidak membuktikan bahawa CartPole-v1 telah diselesaikan.
4. **Tunggakan keselamatan belum diselesaikan:** garis dasar mengandungi 26 amaran Dependabot dan 60 amaran pengimbasan kod. Audit bersih setempat bagi persekitaran terpilih tidak menutup amaran tersebut atau membuktikan keselamatan seluruh repositori.
5. **HTML R yang dijana:** 57 amaran pengimbasan kod berkaitan HTML R yang dijana/kandungan vendor. Jana semula dengan rantai alat R yang disokong dan imbas semula; jangan sunting sendiri pustaka/terminifikasi yang digabungkan.
6. **Prasyarat data luaran:** Penyelesaian ulasan hotel memerlukan set data Kaggle dan fail terbitan yang diperoleh secara berasingan. Tiada prasyarat pengesahan, pelesenan atau muat turun set data yang dipintas.
7. **Semantik ARIMA:** setiap jam/keserasian tensor telah dibaiki, tetapi ufuk README/pembetulan paksi dalam #1072 kekal sebagai keputusan semakan berasingan. Jangan gabungkan jadual sasaran tambahan dalam #1065.
8. **Baki hutang pautan:** 29 sasaran luaran unik pada mulanya memulangkan 404/410, dan 32 tidak dapat disahkan. Sebelas titik akhir kuiz R yang telah ditamatkan digantikan, tetapi sapuan pautan lengkap tidak dijalankan semula pada satu semakan gabungan akhir.
9. **Gerbang automatik tidak lengkap:** aliran kerja binaan semasa tidak mengesahkan setiap penyelesaian Python/R, prasyarat set data dan pautan pada setiap PR. Penggabungan automatik repositori dinyahdayakan; ia tidak dipintas.
10. **Provenans keluaran masih menggunakan artifak templat:** sambungan output SLSA telah dibaiki, tetapi aliran kerja masih mencipta artifak pemegang tempat. Penyelenggara perlu memilih subjek keluaran sebenar atau menamatkan templat yang tidak digunakan.

### Persekitaran dan liputan

| Bidang | Hasil ukuran |
|---|---|
| Python | Persekitaran Python 3.11.14 terpencil; pelaksanaan sumber dalam salinan sementara |
| Tindanan teras yang diuji | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Persekitaran masa jalan lain yang diuji | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / bekas | `Rscript` tidak tersedia; enjin Linux Docker tidak tersedia. Tiada dakwaan tentang binaan R 4.x atau devcontainer |
| Integriti kuiz | 52 ID kuiz bahasa Inggeris, 156 soalan, tepat satu kunci jawapan bagi setiap soalan |
| Inventori pautan | 1,409 kejadian pautan yang diekstrak; 570 URL luaran unik: 509 berjaya, 29 HTTP 404/410, 32 disekat/tidak disahkan; empat sasaran dalaman yang benar-benar tiada |
| Docsify | Versi 4.13.1 dipaparkan; bar sisi akar mempunyai 19 pautan; navigasi pelajaran regression-tools dipaparkan dengan 15 pautan bar sisi dan ID kuiz 9/10 |
| Semakan kandungan | Semakan teknikal bersasar terhadap kegagalan, API, susunan penilaian, semantik ramalan dan kuiz; bukan pengesahan bebas menyeluruh bagi setiap pernyataan prosa, carta atau atribusi pengarang |

Kebergantungan/inventori import merangkumi pembantu Python dan sel buku nota, manifes keperluan Python, kedua-dua manifes npm/fail kunci dan pengisytiharan pustaka R. Kiraan dan API yang ditamatkan di bawah lebih boleh dipercayai daripada menganggap setiap kebergantungan yang diisytiharkan dipinkan atau diuji secara berasingan.

## 2. Hasil mengikut pelajaran

Jadual ini membezakan penyelesaian yang telah dilaksanakan daripada permulaan yang mengandungi latihan. **R disekat** bermakna buku nota R dan Rmd yang sepadan tidak layak disahkan. **T/K** bermakna tiada buku nota yang sepadan dalam pelajaran itu, bukannya prosa pelajarannya telah disahkan secara bebas.

Lajur pautan rosak mengira sasaran luaran unik yang memulangkan 404/410 dalam petikan asal bagi pepohon pelajaran tersebut. Sifar tidak mengecualikan permintaan yang disekat, kandungan soft-404, pautan umum ke laman utama kuiz atau sasaran dalaman yang tiada. Kesemua 26 pasangan README kuiz pelajaran bahasa Inggeris yang dinilai telah dibaiki dan disemak berdasarkan tajuk langsung dalam #1097.

| Pelajaran | Pelaksanaan (Python/R) | Isu ketepatan / Had | API lapuk | Pautan rosak, garis dasar | Tindakan |
|---|---|---|---|---:|---|
| 1. Pengenalan kepada ML | T/K / T/K | Tiga konsep kuiz memerlukan ungkapan yang lebih khusus; tiada dakwaan bahawa semua ML mensimulasikan otak | Tiada yang dikenal pasti dalam semakan prosa bersasar | 0 | #1104 mengubah empat rentetan kuiz bahasa Inggeris |
| 2. Sejarah ML | T/K / T/K | Tiada kecacatan teknikal bersasar dikenal pasti; dakwaan sejarah tidak disemak semula sumbernya secara menyeluruh | T/K | 0 | Pautan kuiz dibaiki; kekalkan tindakan susulan semakan kandungan |
| 3. Kesaksamaan | T/K / T/K | Penggantian sumber AI bertanggungjawab diselesaikan secara bebas | Destinasi sumber yang ditamatkan | 0 | #1046 disemak; penggabungan automatik ditolak oleh dasar repositori |
| 4. Teknik ML | T/K / T/K | Tiada kecacatan bersasar dikenal pasti; bukan pensijilan ketepatan menyeluruh | T/K | 0 | Pautan kuiz dibaiki |
| 5. Alat regresi | Penyelesaian lulus; semakan asap permulaan yang dipulihkan juga lulus / R disekat | Permulaan kosong mesti kekal sebagai latihan, bukan salinan penyelesaian | Tiada yang menyekat penyelesaian Python | 1 | #1096 digabungkan; pengesahan R masih diperlukan |
| 6. Data regresi | Permulaan Python/penyelesaian lulus / R disekat | Tiada kecacatan pelaksanaan baharu dikenal pasti | Tiada API Python yang menyekat ditemui | 0 | Kekalkan perbezaan antara output penyelesaian dengan latihan pemula |
| 7. Regresi / polinomial | Python lulus / R disekat | Penggantian yang dicadangkan dalam #1057 menghala ke bahagian transformasi log | Pautan sumber, bukan API model | 3 | Cadangan sauh polinomial sebaris telah dikemukakan; #1048 merangkumi beberapa pautan R/imej |
| 8. Regresi logistik | Python lulus / R disekat | Tiada kecacatan pelaksanaan baharu dikenal pasti | Sasaran dokumentasi pandas yang telah dibuang memerlukan pengganti yang dipadankan dengan betul | 1 | Kekalkan semantik model; lengkapkan pengesahan R/pautan |
| 9. Aplikasi web UFO | Penyelesaian lulus; semakan asap permulaan lulus / T/K | Ramalan sebenar/ujian susunan ciri lulus selepas pembaikan/pengesahan; tiada dakwaan ketepatan | Amaran kekal dalam buku nota latihan yang tidak diubah | 0 | #1096 dan #1100 digabungkan |
| 10. Pengenalan pengelasan | Penyelesaian lulus; juga dijalankan semula dengan pembaikan calon / R disekat | SMOTE mesti dilakukan selepas pemisahan data asal; CSV seimbang lama mesti dijana semula | Pembetulan susunan penilaian, bukan sekadar sintaks | 2 | #1069 disemak; empat pelaksanaan gabungan penyelesaian Python lulus |
| 11. Pengelas pertama | Garis dasar gagal; penyelesaian calon lulus / R disekat | Kekalkan niat OvR yang jelas sambil membuang argumen yang ditamatkan | Dibuang `multi_class` | 3 | #1070 + #Pelaksanaan gabungan 1069 lulus; bukan CI bebas pada kepala PR |
| 12. Lebih banyak pengelas | Penyelesaian lulus; pelaksanaan semula calon lulus / R disekat | Mewarisi data pengelasan/isu susunan penilaian | Tiada API berasingan yang menyekat dikenal pasti | 2 | #1069; R dan pautan sumber masih perlu disahkan |
| 13. Pengelasan gunaan | Penyelesaian lulus; inferens ONNX natif dan pelayar lulus / T/K | Kebimbangan kebocoran data yang sama; semakan asap inferens bukan pengesahan ketepatan | Masa jalan CDN pelayar sedia ada turut memuatkan model | 0 | #1069 disemak; vektor kicap menghasilkan output `japanese` dalam kedua-dua masa jalan |
| 14. Visualisasikan pengelompokan | Garis dasar gagal; penyelesaian penuh yang dibaiki lulus / R disekat | Hadkan korelasi kepada ciri berangka | `corr` jenis bercampur; seaborn `FacetGrid(size=...)` | 3 | #1098 digabungkan; invarian/plot berangka lulus |
| 15. K-means | Garis dasar gagal; penyelesaian penuh yang dibaiki lulus / R disekat | Buku nota penguji tersalah mengelaskan sasaran berterusan; sengaja tidak direka semula | Seaborn berposisi `lineplot`; sel prosa ditandakan sebagai Python | 2 | #1098 digabungkan; semakan siku/kelompok lulus; penguji memerlukan keputusan pemodelan |
| 16. Pengenalan NLP | T/K / T/K | Sumber NLTK mesti dipasang selain pakej Python | Korpus/prasyarat sumber | 0 | Jangan anggap pemasangan pakej sebagai pemasangan korpus |
| 17. Tugasan NLP | T/K / T/K | Tiada dakwaan pelaksanaan bersasar bagi contoh yang hanya mengandungi prosa | Korpus luaran yang ditamatkan/sasaran sumber | 1 | Kurasi penggantian sumber |
| 18. Terjemahan / sentimen | Garis dasar kekurangan teks setempat; kesemua enam sel penyelesaian kemudiannya lulus dengan prasyarat / T/K | Buku domain awam + `punkt_tab` diperlukan; perkhidmatan terjemahan pengganti memulangkan had kadar | Dibuang `TextBlob.translate()` dalam prosa | 0 | #1071/#1062 disemak; kelulusan kebergantungan belum diselesaikan secara peribadi |
| 19. Ulasan hotel 1 | Semakan asap permulaan lulus; penyelesaian disekat oleh prasyarat / T/K | Set data Kaggle diperlukan; penyelesaian penuh belum disahkan | Tiada kesimpulan API selain halangan data | 0 | #1096 digabungkan; dapatkan set data yang dibenarkan dan jalankan semula |
| 20. Ulasan hotel 2 | Semakan asap permulaan lulus; tiga penyelesaian disekat oleh prasyarat / T/K | Sumber/data hotel yang ditapis diperlukan; ketepatan output belum disahkan | Tiada kesimpulan API selain halangan data | 0 | #1096 digabungkan; laksanakan semua peringkat selepas penyediaan data yang dibenarkan |
| 21. Pengenalan siri masa | Garis dasar gagal; penyelesaian penuh yang dibaiki lulus dalam 46.25s / T/K | Pengekalan input tepat 26,304 baris disahkan | Kekerapan setiap jam huruf besar | 0 | #1101 digabungkan; semua salinan pembantu diliputi |
| 22. ARIMA | Garis dasar gagal; penyelesaian keserasian penuh lulus dalam 581.67s / T/K | Ufuk/prosa/isu paksi masih berasingan; MAPE yang dilaporkan khusus kepada pelaksanaan | `H` kekerapan, dibuang `as_matrix` | 0 | #1101 digabungkan; #1072 disemak, #1065 meminta perubahan |
| 23. SVR | Garis dasar gagal; penyelesaian lulus dalam 45.81s / T/K | Buku nota yang berfungsi sengaja berhenti pada `x_train, y_train = None`; bukan kecacatan penyelesaian lengkap | Dibuang `as_matrix`, lalai setiap jam | 0 | #1101 digabungkan; amaran nama ciri masih ada |
| 24. Q-learning | Garis dasar gagal; kedua-dua penyelesaian calon lulus / T/K | Utama 78.5s, tugasan 156.9s; masa dan output stokastik bukan jaminan deterministik | Dibuang `np.float`; inden README | 0 | #1088 disemak dengan bukti pelaksanaan penuh akhir |
| 25. Gym | Garis dasar gagal; penyelesaian calon penuh lulus dalam 1,207.9s / T/K | 100,000 episod latihan; ganjaran penilaian purata 190.17/100 episod, bukan dakwaan bahawa tugasan telah diselesaikan | Gym kepada Gymnasium; reset/step/API render | 1 | #1087 disemak; satukan #1082; UI desktop belum disemak |
| 26. Aplikasi dunia sebenar | T/K / T/K | Tiada kecacatan teknikal bersasar dikenal pasti | Penggunaan yang ditamatkan/sumber segmentasi | 2 | Pautan kuiz dibaiki; kurasi sumber masih perlu dilakukan |
| Koda penyahpepijatan tambahan | T/K / T/K | Tiada pasangan kuiz bahasa Inggeris yang ditakrifkan; jangan reka atau guna semula ID penilaian yang tidak berkaitan | T/K | 0 | Pemilik kurikulum mesti memutuskan sama ada ini pelajaran yang dinilai atau koda tanpa penilaian |
| Tambahan: asas PyTorch | Notebook penuh lulus dalam 18.6s / N/A | Pelaksanaan bukan pensijilan penuh terhadap kandungan/pedagogi | Tiada API penghalang dalam PyTorch yang diuji | Lihat inventori akar | Kekalkan berasingan daripada 26 penilaian ML klasik |

Semua 27 fail README/pascaskrip pelajaran mempunyai penanda tugasan/cabaran/semakan atau semakan pengetahuan. Semakan struktur ini tidak membuktikan kualiti atau kelengkapan setiap latihan. Navigasi akar menyenaraikan 25 pelajaran bernombor dan dua pascaskrip, manakala repositori menerangkan 26 pelajaran yang dinilai; jelaskan persembahan itu tanpa mengubah kredit pengarang atau mereka-reka penilaian.

### Semakan aplikasi

Pembaikan Flask mempunyai sepuluh ujian terfokus yang menggunakan model yang dilatih daripada notebook penyelesaian sebenar dalam pepohon data sementara. Ujian ini meliputi ciri/yang disusun semula/berangka perpuluhan, kardinaliti tepat, input yang tiada/tambahan/pendua/bukan angka/bukan terhingga/atau di luar julat, sempadan inklusif, lokasi model daripada direktori kerja asing, panduan model tiada dan permulaan terus bukan nyahpepijat. Fail pickle lama yang dijejak tidak digantikan atau dipersembahkan sebagai model mudah alih.

Model ONNX klasifikasi yang telah digunakan berjaya dimuatkan dalam ONNX Runtime 1.32.0 dan memulangkan `thai` untuk input ujian asap vektor sifar float32 berbentuk `(1, 380)`. Aplikasi pelayar sebenar juga memuatkan masa jalan CDN-nya/model: memilih kicap menghasilkan `japanese`, sepadan dengan inferens natif apabila ciri 327 ditetapkan. Pilihan kosong menghasilkan mesej pengesahan yang dijangka, tanpa ralat inferens yang direkodkan. Ini ialah semakan asap pemuatan/input/output dan UI, bukannya pengesahan ketepatan atau semua gabungan input.

## 3. Triage isu

Kesemua tujuh isu terbuka telah diambil menggunakan `gh issue list --state open --limit 500` serta medan berstruktur. Ketujuh-tujuhnya sah berdasarkan garis dasar asal yang berkaitan; tiada yang ditutup secara senyap sebagai lapuk atau dilabel telah dibaiki hanya kerana PR calon wujud.

Komen berikut ialah draf, bukan komen isu yang telah disiarkan. Label ialah cadangan, bukannya dakwaan bahawa label telah digunakan. Maklumat kerentanan tidak sepatutnya dimasukkan dalam komen isu awam ini.

| # | Tajuk | Kategori | Penghasilan semula / status | Tindakan disyorkan |
|---|---|---|---|---|
| #1084 | Pautan set data tugasan tidak berfungsi (Lesen puitis / Emily Dickinson) | Pautan rosak / prasyarat data | Sah; titik akhir gantian PoetryDB memulangkan 446 rekod puisi dan ujian asap sentimen setempat lulus | Pautan #1085; semakan penyelenggara, kemudian tutup apabila digabungkan/disahkan |
| #1081 | 8-Penguatan/2-Gym Lapuk | Pepijat / kebergantungan | Kegagalan API legasi yang sah; #calon 1087 dilaksanakan sepenuhnya | Satukan #1087/#1082; jangan gabungkan migrasi secara automatik |
| #1063 | 7-Siri Masa/2-Pepijat ARIMA | Kandungan / ketepatan ramalan | Isu ufuk/plot yang berasingan daripada keserasian pandas yang telah dibaiki | Semak #1072; utamakan berbanding #1065; kekalkan terbuka sehingga pembaikan semantik disahkan |
| #1061 | fungsi translate tidak ditemui pada textblob | Pepijat / API yang dibuang | Sah dengan TextBlob semasa; penggantian yang dicadangkan terkena had kadar | Satukan #1071/#1062; keputusan kebergantungan kekal peribadi |
| #1059 | multi_class yang digunakan dalam tutorial telah ditamatkan dalam sklearn 1.5 | Pepijat / API yang dibuang | Penyelesaian semasa gagal; calon explicit-OvR lulus | Semak #1070 dengan #1069; utamakan berbanding #1060 |
| #1056 | Pautan contoh regresi polinomial sudah lapuk | Pautan rosak | Sah; halaman baharu yang dicadangkan menyelesaikan isu tetapi subseksyennya salah | Gunakan cadangan sebaris pada #1057; tugasan dokumentasi kecil yang sesuai, sudah mempunyai PR aktif |
| #1055 | SMOTE sebelum train_test_split mencemarkan penilaian | Kandungan / ketepatan penilaian | Sah; sampel sintetik tidak sepatutnya memasuki taburan ujian | Semak #1069, jana semula data dan semak metrik; bukan perubahan pemodelan isu mudah untuk pemula |

**Draf untuk #1084:** "Terima kasih kerana melaporkan perkara ini. Pautan korpus tugasan perlu diganti. Saya menyemak titik akhir PoetryDB yang dicadangkan dalam #1085: JSON itu mendedahkan tajuk dan baris puisi, dan fail yang disimpan/contoh sentimen TextBlob berjalan. Sila semak penggantian terfokus itu; isu ini perlu kekal terbuka sehingga kemas kini tugasan digabungkan dan disahkan."

**Draf untuk #1081:** "Disahkan berdasarkan kebergantungan semasa. Penyelesaian penuh #1087 kini berjalan dengan Gymnasium, termasuk 100,000 episod latihannya dan output GIF dalam persekitaran tanpa kepala. Ini mengesahkan pelaksanaan, bukan skor tugas yang berjaya diselesaikan atau pemaparan desktop. Sila satukan perubahan bertindih #1082 dan tutup isu ini hanya selepas migrasi disemak dan digabungkan."

**Draf untuk #1063:** "Disahkan. Pembaikan keserasian dalam #1101 tidak dengan sendirinya menyelesaikan semantik sasaran ramalan dan plot dalam README. #1072 menangani kebimbangan tersebut; #1065 sebaliknya menambah sasaran tambahan untuk ufuk tiga langkah. Sila sahkan ufuk 1 dan 3 serta pastikan README dan penyelesaian selaras sebelum menutup isu ini."

**Draf untuk #1061:** "Disahkan: TextBlob semasa tidak lagi mendedahkan translate(). #1071 menawarkan kebergantungan terjemahan yang berasingan, manakala #1062 menyebabkan panggilan lama tidak boleh dilaksanakan. Permintaan penggantian langsung dikenakan had kadar semasa semakan, jadi ia tidak dilaporkan sebagai telah disahkan sepenuhnya. Sila tentukan pendekatan perkhidmatan pilihan yang disokong sebelum menutup isu ini."

**Draf untuk #1059:** "Disahkan dalam persekitaran scikit-learn semasa. Dengan #1070 dan pembetulan susunan penilaian berasingan dalam #1069 digunakan bersama, keempat-empat penyelesaian klasifikasi Python dilaksanakan. Ini ialah bukti daripada tampalan gabungan, bukan CI bebas pada kepala PR. Sila semak perubahan OneVsRestClassifier yang jelas dan bukannya mengekalkan panggilan utama yang sudah lapuk."

**Draf untuk #1056:** "Disahkan. Halaman gantian yang dicadangkan dalam #1057 wujud, tetapi petikannya memilih transformasi log dan bukannya contoh polinomial. Cadangan sebaris kini menunjuk ke bahagian polynomial-regression-examples yang aktif. Sila gunakan pembetulan terfokus itu dan biarkan terjemahan yang dijana disegerakkan semula daripada bahasa Inggeris."

**Draf untuk #1055:** "Pemisahan selepas pensampelan semula menjejaskan taburan penilaian. #1069 memindahkan pensampelan semula ke data latihan; keempat-empat notebook penyelesaian Python dilaksanakan dengannya dan #1070. Sila jana semula CSV bersih asal yang tidak seimbang dan bukannya menggunakan semula artifak seimbang terdahulu, serta semak metrik pegangan sebelum menutup isu ini."

## 4. Semakan permintaan tarik

Inventori asal menggunakan `gh pr list --state open --limit 200`. Kesemua 25 PR sedia ada disemak dari segi skop, semakan kepala, pemeriksaan, CLA, konflik, keadaan gabungan, terjemahan yang dijana dan tempoh. Semakan hanya disiarkan selepas mengesahkan bahawa PR masih terbuka pada kepala yang diperiksa; sauh polinomial yang salah menerima cadangan GitHub sebaris yang sebenar./Lajur CI di bawah mengandungi pemeriksaan yang dilaporkan GitHub dalam petikan keadaan tersebut. Pemeriksaan CLA atau CodeQL yang lulus bukanlah pelaksanaan notebook. Metadata gabungan asal melaporkan boleh digabungkan tetapi disekat kerana semakan diperlukan; respons senarai kemudian kadangkala memulangkan

; ini bukan bukti bahawa konflik atau gerbang semakan telah hilang./Usia dan ketidakaktifan ialah perbezaan hari kalendar UTC hingga 9 Disember 2026, menggunakan masa penciptaan `UNKNOWN`dan kemas kini yang direkodkan sebelum semakan ini disiarkan. Ini bukan ukuran jam berlalu atau alasan untuk menutup pembaikan yang masih sah secara automatik.

Usia dan ketidakaktifan ialah perbezaan hari kalendar UTC hingga 9 Disember 2026, menggunakan masa penciptaan/dan kemas kini yang direkodkan sebelum semakan ini disiarkan. Ini bukan ukuran jam berlalu atau alasan untuk menutup pembaikan yang masih sah secara automatik.

<!-- PR_TABLE -->

| # | Tajuk | Usia / hari tidak aktif | Petikan CI | Risiko | Keputusan / semakan sebenar |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Baiki np.float yang dibuang dan ralat inden dalam 1-QLearning | 8 / 8 | lesen/cla: SUCCESS | Perubahan pelajaran berfungsi | Calon penuh lulus; semakan manusia; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Pindahkan pelajaran 2-Gym daripada Gym legasi kepada Gymnasium | 8 / 8 | lesen/cla: SUCCESS | Migrasi berfungsi; pembelajaran tidak deterministik | Calon penuh lulus; satukan #1082; semakan manusia; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Baiki pemuatan data setiap jam dalam pandas 3 | 8 / 8 | lesen/cla: SUCCESS | Liputan keserasian separa | Syorkan penutupan; digantikan oleh #1101; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Pulihkan korpus puisi yang boleh dimuat turun untuk tugasan sentimen NLP | 13 / 13 | lesen/cla: SUCCESS | Perubahan dokumentasi sumber data yang kecil | Titik akhir/sentimen setempat disemak; keputusan penyelenggara; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Kemas kini kod README pengelompokan | 19 / 19 | lesen/cla: SUCCESS | Skop aliran kerja bercampur; notebook tidak sah | Perubahan diminta; pisahkan/buang perubahan yang telah digantikan; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Pindahkan contoh Gym kepada Gymnasium | 31 / 18 | lesen/cla: QUEUED | Migrasi berfungsi yang bertindih | Satukan dengan #1087; kepala berbeza tidak dilaksanakan; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | kerja pembaikan(i18n): segerakkan terjemahan dengan perubahan sumber terkini | 33 / 32 | Analisis (tindakan): BERJAYA; Analisis (javascript-typescript): BERJAYA; Analisis (python): BERJAYA; lesen/cla: QUEUED; CodeQL: BERJAYA | Terjemahan yang dijana; di luar skop suntingan | Semakan penyelenggara terjemahan; jangan gabung secara automatik; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Betulkan sasaran ramalan ARIMA dan paksi plot | 33 / 0 | Analisis (tindakan): BERJAYA; Analisis (javascript-typescript): BERJAYA; Analisis (python): BERJAYA; CodeQL: BERJAYA; lesen/cla: SUCCESS | Ketepatan ramalan | Ufuk dicadangkan/pengesahan plot; semakan manusia; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Gantikan API terjemahan TextBlob yang dibuang | 33 / 0 | Analisis (tindakan): BERJAYA; Analisis (javascript-typescript): BERJAYA; Analisis (python): BERJAYA; CodeQL: BERJAYA; lesen/cla: SUCCESS | Perkhidmatan baharu/kebergantungan; had kadar masa jalan | Perubahan dicadangkan; keputusan kebergantungan peribadi masih belum selesai; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Gantikan parameter LogisticRegression yang ditamatkan multi_class parameter | 33 / 0 | Analisis (tindakan): BERJAYA; Analisis (javascript-typescript): BERJAYA; Analisis (python): BERJAYA; CodeQL: BERJAYA; lesen/cla: SUCCESS | API dibuang; kekalkan semantik OvR | Pelaksanaan Python gabungan lulus; semakan manusia; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Gunakan SMOTE hanya selepas memisahkan data latihan dan ujian | 33 / 0 | Analisis (tindakan): BERJAYA; Analisis (javascript-typescript): BERJAYA; Analisis (python): BERJAYA; CodeQL: BERJAYA; lesen/cla: SUCCESS | Kebocoran penilaian / metrik | Pelaksanaan Python gabungan lulus; semakan/R oleh manusia; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Baiki jadual output dan plot pelajaran ARIMA | 33 / 33 | lesen/cla: SUCCESS | Sasaran keempat tidak betul | Perubahan diminta; utamakan #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Baiki contoh translate TextBlob dalam 3-Translation-Sentiment | 35 / 33 | lesen/cla: SUCCESS | Latihan masih tidak boleh dilaksanakan | Satukan pendekatan yang disokong dengan #1071; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Baiki: multi_class pepijat parameter yang ditamatkan | 38 / 32 | lesen/cla: SUCCESS | Panggilan utama lapuk masih dikekalkan | Perubahan diminta; utamakan #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Baiki pautan contoh regresi polinomial yang rosak (#1056) | 41 / 33 | lesen/cla: SUCCESS | Destinasi subseksyen salah | Perubahan diminta; penggantian sebaris disiarkan; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | lesen/cla: QUEUED | Projek akar tidak berkaitan dan tidak disepadukan | Syorkan tutup atau kemukakan cadangan dengan skop berasingan; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Baiki notebook kosong dengan memulihkan struktur JSON yang sah (#1010) | 62 / 33 | lesen/cla: QUEUED | Penyelesaian yang berfungsi menggantikan latihan pelajar | Syorkan tutup; digantikan oleh #1096; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Baiki laluan imej dan pautan yang rosak dalam notebook penyelesaian R | 63 / 33 | lesen/cla: SUCCESS | Pautan dokumentasi dalam sumber R | Cadangan rebase; pemaparan R tidak tersedia; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Halakan pautan STAT 501 Polynomial Regression Examples ke halaman semasa | 72 / 33 | lesen/cla: SUCCESS | Terjemahan yang dijana; subseksyen salah | Perubahan diminta; satukan pembaikan bahasa Inggeris; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Gantikan pautan Microsoft Responsible AI yang telah ditamatkan | 72 / 26 | lesen/cla: SUCCESS | Perubahan pautan sumber yang remeh | Gabung automatik dengan pengawal ditolak; keputusan penyelenggara; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | baiki pandas yang telah ditamatkan as_matrix penggunaan | 88 / 33 | lesen/cla: SUCCESS | Separa/perubahan fungsi pembantu pendua | Syorkan tutup; digantikan oleh #1101; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Tambahkan panduan ringkas GitHub Codespaces dan pelan hala tuju trek kurikulum pada README | 88 / 33 | lesen/CLA&#58; BERJAYA | Persediaan besar/penambahan pelan hala tuju | Cadangan pemecahan/penjelasan keperluan; semakan pemilik; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | pembetulan(dokumen)&#58; kemas kini pemformatan teks dalam buku nota alat regresi 2 | 90 / 33 | lesen/CLA&#58; DALAM BARISAN | Contoh berfungsi menggantikan bahan permulaan | Disyorkan ditutup; telah digantikan oleh #1096; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Gantikan as_matrix() dengan to_numpy() untuk tatasusunan | 121 / 33 | lesen/CLA&#58; BERJAYA | Perubahan pembantu pusat pendua | Disyorkan ditutup; telah digantikan oleh #1101; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Gantikan as_matrix() dengan to_numpy() untuk keserasian | 121 / 33 | lesen/CLA&#58; BERJAYA | Satu pembantu setempat sahaja | Disyorkan ditutup; telah digantikan oleh #1101; [KOMEN](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Tindakan penggabungan

Satu&#45;satunya percubaan penggabungan dilindungi `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, selepas skop terhadnya dan destinasi penggantian diperiksa&#46; GitHub menolaknya kerana gabung automatik tidak didayakan untuk repositori ini&#46; Tiada penggabungan serta&#45;merta, API penggabungan alternatif, force push atau pintasan perlindungan dilakukan selepas itu&#46;

Tiada migrasi versi utama, perubahan aliran kerja, PR terjemahan yang dijana atau perubahan pemodelan substantif digabungkan secara automatik dalam sesi ini&#46; GitHub kemudiannya melaporkan penggabungan PR pembaikan yang baru dibuka; status semasanya disenaraikan di bawah tanpa mengaitkan tindakan penggabungan luaran tersebut dengan semakan ini&#46;

## 5&#46; Penemuan dan batasan keselamatan

Rekod pengimbas sensitif dan penyelidikan kebolehgunaan disimpan dalam artifak sesi persendirian&#46; Tiada butiran kerentanan dilaporkan dalam isu awam&#46; Draf triage persendirian yang berorientasikan MSRC ini **bukan** nasihat keselamatan yang telah dihantar dan tidak mendakwa bahawa penemuan pengimbas telah disahkan sebagai kerentanan yang boleh dieksploitasi&#46;

Data asas menunjukkan **26 amaran Dependabot terbuka** (3 kritikal, 8 tinggi, 13 sederhana, 2 rendah), **60 amaran pengimbasan kod terbuka** (43 tinggi, 17 sederhana), dan tiada rekod amaran pengimbasan rahsia dikembalikan dalam respons API yang dirakam&#46; Kiraan pengimbas yang berbeza mungkin bertindih dan tidak boleh dijumlahkan sebagai kiraan kerentanan berbeza yang boleh dieksploitasi&#46; Respons pengimbasan rahsia yang kosong tidak membuktikan bahawa tiada rahsia dalam sejarah&#46;

| Keterukan | Kawasan | Penemuan / status bukti | Pembaikan atau tindakan seterusnya | PR |
|---|---|---|---|---|
| KRITIKAL / TINGGI / SEDERHANA / RENDAH, ditetapkan pengimbas | Amaran kebergantungan | 26 amaran asas; impak dan penutupan merentas repositori belum dipastikan | Imbas semula graf yang digabungkan; lakukan triage persendirian terhadap amaran khusus manifes yang masih ada | #1102 menggantikan graf kuiz, bukan setiap kebergantungan repositori |
| TINGGI / SEDERHANA, ditetapkan pengimbas | Pengimbasan kod | 60 amaran asas; 57 berkaitan HTML R yang dijana/kandungan vendor | Jana semula dengan rantaian alat R yang disokong dan imbas semula; nilai rekod pihak pertama yang selebihnya secara persendirian | Tiada penolakan menyeluruh atau tampalan manual pustaka termampat |
| Penemuan audit kebergantungan, bukan dakwaan eksploitasi | Graf npm kuiz | Audit asal&#58; 41 penemuan; graf terkunci baharu&#58; sifar dilaporkan | Pemasangan bersih, binaan, lint, ujian terfokus dan semakan penuh pelayar berjaya | #1102 |
| PENGUKUHAN tahap RENDAH | Skop token aliran kerja sedia ada | Kunci/Binaan SLSA tiada skop minimum yang dinyatakan secara jelas | Tugas kunci isu dihadkan kepada penulisan isu; lalai binaan dijadikan baca sahaja; skop provenance sedia ada dikekalkan | #1103 |
| KETEPATAN tahap RENDAH / integriti | Output aliran kerja provenance | Langkah hash mengeluarkan kunci yang berbeza daripada pengguna output tugas | Sambungkan `digests` kunci yang dikeluarkan dan sahkan hash fail sebenar | #1103; subjek keluaran sebenar masih memerlukan keputusan |
| Pengukuhan, tiada eksploit jauh yang dipastikan | Tutorial Flask setempat | Input/persediaan/tingkah laku nyahpepijat tidak kukuh; hanya pemuatan model setempat yang dipercayai diperhatikan | Dinamakan dan terhingga/ciri yang julatnya disahkan, ralat yang jelas, laluan model deterministik dan permulaan tanpa nyahpepijat | #1100 |
| Kebolehgunaan belum disahkan | Kebergantungan pilihan untuk pengesahan sahaja | Julat terbuka dalam nasihat sejarah menghasilkan tanda tambahan; sifat berniat jahat versi kemudian tidak dipastikan | Penambahan dibuang tanpa menyekat nasihat; audit persekitaran yang dipulihkan melaporkan sifar; susulan persendirian dikekalkan | Semakan ini tidak menambah kebergantungan baharu daripada eksperimen tersebut |
| Belum disahkan | Alat PDF akar | Audit npm akar gagal dengan &#34;must provide string spec&#34; melalui percubaan pendaftaran yang dikonfigurasi dan langsung | Baiki/hasilkan semula audit/graf alat secara berasingan; ini bukan hasil bersih | Susulan penyelenggara |

Kesemua lima aliran kerja semasa yang diperiksa sudah menggunakan rujukan tindakan SHA komit&#46; Tiada `pull_request_target` penggunaan atau interpolasi terus ungkapan peristiwa tidak dipercayai ke dalam arahan shell dipastikan melalui semakan sumber yang terhad&#46; Ini bukan jaminan menyeluruh bagi perubahan aliran kerja pada masa hadapan atau bahagian dalaman tindakan pihak ketiga&#46;

Laporan persekitaran terasing akhir menunjukkan `pip-audit` sifar kerentanan yang diketahui **selepas kebergantungan pilihan untuk pengesahan sahaja dibuang**. Ini tidak membuktikan bahawa pelaksanaan terdahulu selamat, tidak memastikan provenance artifak, tidak mengaudit semua kemungkinan pemasangan pelajar dan tidak menggantikan triage amaran GitHub&#46; Cipta semula persekitaran pengesahan sementara sebelum melakukan kerja lanjut dengan kebergantungan yang tidak dipercayai&#46;

### Format ringkasan semakan keselamatan

Pemerhatian pengukuhan yang disahkan di bawah berisiko rendah; ia bukan kerentanan baharu yang terbukti boleh dieksploitasi&#46; Rekod pengimbas sahaja kekal berasingan daripada pemerhatian pada peringkat sumber ini&#46;

| # | Keterukan | Fail | Baris | Kerentanan | Tahap keyakinan |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ RENDAH | `.github/workflows/lock.yml` | 10&#45;11, skop yang dibetulkan | Skop token minimum tidak dinyatakan dengan jelas; telah dibetulkan | 10/10 untuk pemerhatian konfigurasi |

Penyelenggara memilih &#34;Fix all issues&#34; semasa semakan&#46; Pembaikan berskop yang dinyatakan di atas telah dilaksanakan; kebolehgunaan pengimbas yang belum diselesaikan, penjanaan semula R dan kelayakan persekitaran kekal dinyatakan secara jelas sebagai perkara terbuka, bukannya digambarkan sebagai kerentanan yang telah dibaiki&#46;

## 6&#46; PR pembaikan dibuka

Setiap pembaikan menggunakan cawangan berasingan/tema dan mengekalkan templat PR terjemahan penuh repositori dengan konteks N/A&#46; Sumber kuiz bahasa Inggeris di bawah/bukan terjemahan akar yang dijana&#46; Fail sumber kuiz bukan bahasa Inggeris tidak disunting&#46; `quiz-app/src/assets/translations/en.json` Status di bawah ialah gambaran semasa, bukan janji tentang status pada masa hadapan&#46; Bukti penuh dan batasan yang masih ada dinyatakan dalam kandungan setiap PR; laporan perlu dikemas kini dan tidak menganggap secara senyap setiap perubahan repositori kemudian sebagai sebahagian daripada semakan ini&#46;

PR

<!-- FIX_PR_TABLE -->

| Tema | Status semasa | Pengesahan | Pulihkan empat buku nota permulaan kosong yang sah |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | DIGABUNGKAN | Empat semakan asap nbformat | dan/nbconvert/Pautkan 26 pasangan kuiz README bahasa Inggeris |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | DIGABUNGKAN | 52 tajuk langsung | ID; senarai benarkan kandungan sahaja yang tepat/Keserasian pandas dan seaborn pengelompokan |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | DIGABUNGKAN/Dua penyelesaian penuh berserta plot | invarian kelompok | Baiki pautan kuiz lama dalam sumber R bahasa Inggeris/DIGABUNGKAN |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | 14 fail | 22 penggantian; 11 tajuk titik akhir langsung | Input ramalan Flask dan persediaan setempat / DIGABUNGKAN |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | 10 ujian regresi model sebenar | Keserasian pemuat | siri masa |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | DIGABUNGKAN/Lima pembantu, tiga ujian terfokus, tiga penyelesaian penuh | Penyelarasan binaan masa jalan Vue kuiz | DIGABUNGKAN |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Pemasangan bersih, audit, ujian/lint/binaan dan semakan DOM penuh | Skop aliran kerja dan output provenance | DIGABUNGKAN/Saluran hash Bash sebenar dan invarian YAML/Ketepatan kuiz pengenalan bahasa Inggeris |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | DIGABUNGKAN | Empat rentetan sahaja; integriti kuiz | lint/binaan |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Semakan hasil utama&#58; | Empat buku nota permulaan bersaiz sifar menjadi buku nota format 4 yang sah dan kosong&#46; Keempat&#45;empatnya lulus semakan asap nbformat dan nbconvert; tiada penyelesaian lengkap atau set data luaran disalin ke dalam latihan&#46; | Kesemua 52 titik akhir kuiz README bahasa Inggeris yang dinilai memulangkan HTTP 200/serta H1 kuiz yang dijangka/dan bukannya sekadar paparan gantian SPA&#46; Susulan sumber R membaiki 22 penggantian merentas 14 fail dan menyemak kesemua 11 tajuk titik akhir yang berbeza; ia tidak mendakwa pelaksanaan R&#46; |

Kedua&#45;dua penyelesaian pengelompokan berjaya dilaksanakan selepas pembaikan korelasi berangka, seaborn moden dan jenis sel&#46; Sepuluh nilai siku yang tidak meningkat dan tugasan tiga kelompok yang lengkap telah disemak&#46;

- Kesemua lima pembantu pemuat siri masa mengekalkan nilai setiap jam dan invarian tensor yang tepat, termasuk berbilang ufuk&#46; Tiga penyelesaian lengkap berjaya; had penapis amaran nama ciri sedia ada dan kovarians direkodkan dalam
- Semakan DOM pengeluaran kuiz akhir melengkapkan kesemua 52 kuiz bahasa Inggeris, 156 klik jawapan betul, 52 semakan maklum balas jawapan salah, satu kuiz bagi setiap tujuh lokal, tetapan semula laluan, permulaan lokal Perancis secara langsung, sandaran lokal menggunakan kunci diwarisi dan pemaparan laluan tidak diketahui&#46; Penggunaan pada subdirektori juga memaparkan kandungan Perancis dengan penghala yang betul **serta asas aset&#46;**, Pembetulan ketepatan kuiz empat rentetan yang dibuat kemudian lulus ujian integriti, lint dan binaan&#46; Semakan pelayar bagi 52 kuiz yang dibuat sebelumnya tidak boleh digambarkan secara salah seolah&#45;olah ia dijalankan selepas suntingan teks berikutnya&#46;
- 7&#46; Keputusan dan tindakan susulan penyelenggara manusia
- Semakan ini tidak menutup isu secara senyap, memadam cawangan penyumbang lain, mengubah kepengarangan atau pelesenan, atau menyunting terjemahan yang dijana secara manual&#46; Perkara yang masih belum selesai ialah batasan pengesahan dan tanggungjawab sebenar, bukannya dakwaan bahawa prasyarat yang tiada semestinya kecacatan kod&#46;/Kelayakan seterusnya hendaklah menggunakan satu semakan gabungan selepas pembaikan yang disemak digabungkan&#46; Jangan kira jumlah baharu yang semuanya hijau dengan menjumlahkan pelaksanaan daripada cawangan, persekitaran, set data dan dasar pelaksanaan yang berlainan&#46;/Keputusan/kerja #1101.
- Hasil yang diperlukan/Pemodelan pengelasan
- Semak

## 1070 bersama&#45;sama, jana semula CSV sumber yang tidak seimbang, jalankan semula Python dan R, serta nilai metrik data tertahan

Semantik ARIMA/Semak/1072 selepas

1101; uji ufuk 1

| dan 3 serta plot; tutup alternatif sasaran tambahan yang salah hanya selepas persetujuan / Migrasi pengukuhan pembelajaran | Satukan |
|---|---|
| 1082, periksa pemaparan desktop, dokumentasikan prestasi pembelajaran yang tidak deterministik; pertimbangkan | 1088 secara berasingan #1069/#Latihan terjemahan |
| Pilih perkhidmatan pilihan yang disokong | kebergantungan selepas semakan kebergantungan persendirian dan pengendalian had kadar; satukan #Rantaian alat R #Sediakan R 4&#46;x, pakej CRAN dan kernel Jupyter R; jalankan sembilan buku nota R dan paparkan kesemua sembilan sumber Rmd/HTML R yang dijana |
| Jana semula dan imbas semula; simpan bukti kebolehgunaan pengimbas secara persendirian | Set data hotel #1087/#Dapatkan data mengikut syaratnya, jana fail prasyarat yang telah ditapis, kemudian jalankan semua peringkat ulasan hotel #Pautan sumber dalaman yang hilang |
| Semak | 1048, gunakan/pembetulan sebaris 1057, dan kurasi sumber luaran selebihnya yang disenaraikan dalam lampiran #1071/#1062 |
| Struktur penilaian | Tentukan sama ada penyahpepijatan dinilai; selaraskan 25 pelajaran bernombor &#43; catatan tambahan dengan paparan 26 penilaian; selaraskan sumber kuiz setempat dengan sengaja |
| Keluaran | Alat PDF |
| Gantikan subjek ruang letak SLSA dengan artifak sebenar atau buang templat yang tidak digunakan; hasilkan semula audit binaan PDF akar | sebelum mendakwa ia disokong |
| Dasar penggabungan/Kekalkan larangan semasa atau dayakan gabung automatik secara jelas melalui dasar biasa repositori; jangan sekali&#45;kali memintasnya | Kelengkapan kandungan #Lengkapkan semakan bebas terhadap carta, prosa, pengarang dan ketersediaan Python&#45;R; imbasan penanda struktur dan pelaksanaan tidak mengesahkan setiap penerangan #CI yang dicadangkan, belum dilaksanakan atau digabungkan |
| Cadangkan PR berasingan | aliran kerja kelayakan mingguan pada |
| dan jadual mingguan, dengan kebenaran lalai baca sahaja, tindakan yang dipinkan pada SHA, keserentakan yang dihadkan/had masa dan bukti kegagalan yang dimuat naik&#46; Aliran ini patut menjalankan pemasangan bersih kuiz | ujian/lint |
| binaan dan semakan aset yang dijana, semakan pautan, penyelesaian Python lengkap melalui nbconvert, serta buku nota R | dan Rmd dalam tugas R 4&#46;x yang dikonfigurasi&#46; |
| Kelaskan ruang letak bahan permulaan secara berasingan daripada penyelesaian lengkap&#46; Nyatakan keperluan set data luaran dengan jelas dan gunakan lekapan cache yang dibenarkan atau tugas khusus yang membolehkan data; jangan sekali&#45;kali menghasilkan keputusan hijau dengan melangkau sel kod yang gagal, menyekat amaran secara global atau menggunakan set data lain secara senyap&#46; Jangan dedahkan kelayakan atau set data terkawal kepada pelaksanaan PR cabang luar&#46; Aliran kerja menyeluruh ini hanya cadangan; | 1103 menyunting dua aliran kerja sedia ada, bukan pintu kawalan baharu yang dicadangkan ini&#46;/Lampiran bukti dan kebergantungan/Bukti yang boleh dibaca mesin disimpan dalam artifak sesi persendirian&#58; inventori asas, semua 51 keputusan buku nota/masa |

### log, hasil pautan yang diekstrak, hasil pelayar akhir, pelaksanaan PR calon, semakan hash aliran kerja, versi kebergantungan

hasil lapuk dan ID semakan yang dihantar&#46; JSON amaran keselamatan mentah, nota nasihat persendirian dan data korpus yang dimuat turun/tidak `pull_request` disertakan bersama laporan ini&#46;/Bahagian yang dijana di bawah hanya memaparkan bukti pelaksanaan, kebergantungan dan pautan yang tidak sensitif&#46; Semakan yang disekat atau gagal dikekalkan dengan sengaja, bukannya digantikan dengan ringkasan yang kelihatan berjaya&#46;/A&#46; Inventori kebergantungan dan keputusan versi/Import Python di bawah dipadankan dengan pengedaran yang berkaitan&#46; Pustaka standard dan modul setempat repositori diasingkan; inventori import leksikal tidak dapat mengesan setiap kebergantungan yang mungkin dimuat secara dinamik&#46; Versi yang dipasang menerangkan persekitaran semakan terasing, bukannya fail kunci universal yang dikomitkan&#46;/Inventori kebergantungan yang boleh dibaca mesin/merangkumi import

setiap sumber dan pemetaan pakej R, setiap entri dalam kedua&#45;dua fail kunci npm #tanpa kelayakan pendaftaran

## URL

, manifes langsung, keperluan dan persekitaran pengesahan terasing&#46; Nilai SHA&#45;256 fail kunci mengikat inventori itu kepada fail yang diperiksa&#46;/Import akar/Pengedaran/versi dipasang **Fail sumber** Tambahkan panduan ringkas GitHub Codespaces dan pelan hala tuju trek kurikulum pada README

lesen/CLA&#58; BERJAYA/Persediaan besar

<!-- GENERATED_EVIDENCE -->

### penambahan pelan hala tuju

Cadangan pemecahan

penjelasan keperluan; semakan pemilik; [KOMEN](../../REVIEW_DEPENDENCIES.json) pembetulan/dokumen (&#58; kemas kini pemformatan teks dalam buku nota alat regresi 2/lesen)CLA&#58; DALAM BARISAN

| Contoh berfungsi menggantikan bahan permulaan | Disyorkan ditutup; telah digantikan oleh / KOMEN | Tambah panduan ringkas GitHub Codespaces dan pelan hala tuju trek kurikulum pada README |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | pustaka standard Python | 1 |
| `collections` | pustaka standard Python | 5 |
| `common` | modul setempat repositori | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | pustaka standard Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | pustaka standard Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | pustaka standard Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | pustaka standard Python | 2 |
| `random` | pustaka standard Python | 8 |
| `rlboard` | modul setempat repositori | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | pustaka standard Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | pustaka standard Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | pustaka standard Python | 4 |
| `zipfile` | pustaka standard Python | 4 |

Satu-satunya fail keperluan Python yang dijejaki dalam skop ialah `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, semuanya tanpa pin versi. Pelajaran lain bergantung pada arahan/import dan bukannya fail kunci bersama yang lengkap.

**Inventori pakej langsung R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`Versi/dan status lapuk tidak disahkan tanpa R; pakej transitif yang dipasang oleh pakej meta ini tidak dipin secara berasingan di sini.

| manifes npm | Kebergantungan langsung | Julat yang diisytiharkan |
|---|---|---|
| `package.json` (kebergantungan pembangunan) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (kebergantungan) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (kebergantungan) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (kebergantungan) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (kebergantungan pembangunan) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (kebergantungan pembangunan) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (kebergantungan pembangunan) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (kebergantungan pembangunan) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (kebergantungan pembangunan) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (kebergantungan pembangunan) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (kebergantungan pembangunan) | `vue-eslint-parser` | `^10.0.0` |

Fail kunci akar dan kuiz kedua-duanya telah disenaraikan. Manifes PDF akar mengisytiharkan docsify-to-pdf 0.0.5; registri juga melaporkan 0.0.5 sebagai versi terkini, yang tidak membuktikan bahawa graf transitifnya atau pelaksanaan PDF adalah selamat. Kegagalan auditnya masih belum diselesaikan.

| Kebergantungan kuiz yang dilaporkan oleh npm outdated | Semasa | Dikehendaki | Versi terkini dalam registri |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/compiler 3.6 RC dan Vue I18n 12 alpha tidak diterima pakai. Router 5 dan ESLint 10 ialah calon versi utama tambahan; kedua-duanya tidak dinaik taraf secara senyap atau dinyatakan sebagai telah diuji melalui pengesahan Router 4 / pengesahan ESLint 9. Semua julat yang diisytiharkan sedia ada dipenuhi. Satu-satunya pakej Python yang dipasang dan dilaporkan lapuk ialah mpmath 1.3.0 berbanding 1.4.1; SymPy yang dipasang memerlukan `mpmath>=1.1.0,<1.4`, jadi menaik taraf secara membuta tuli akan melanggar kekangan itu.

**Antara muka usang/yang telah dibuang dan diterbitkan semula:** sklearn `multi_class`setiap jam pandas `H` dan `as_matrix`NumPy `np.float`jenis campuran `corr`seaborn `FacetGrid(size=...)` dan berasaskan kedudukan `lineplot`TextBlob `translate`reset Gym legasi/kontrak langkah/dan pemaparan. Tiada `mean_squared_error(squared=...)` panggilan sedemikian ditemui dalam sumber siri masa bahasa Inggeris yang diperiksa, jadi tiada penggantian spekulatif dibuat.

**Kebergantungan/CDN pelayar:** Docsify 4.13.1 diperhatikan semasa dijalankan. HTML masakan merujuk ONNX Runtime Web 1.9.0. Aplikasi pelayar sebenar memuatkan masa jalan itu/dan model, menolak pilihan kosong, serta memulangkan japanese untuk kicap, sepadan dengan inferens ONNX natif. Semakan asap ini tidak membuktikan semua kombinasi, ketepatan, integriti CDN atau sokongan untuk versi pelayar akan datang.

### B. Lejar pelaksanaan buku nota asal

Ini ialah hasil garis dasar asal, bukan jumlah terkini selepas pembaikan bebas. Tempoh ialah ukuran proses bagi setiap buku nota, bukan jumlah masa sebenar yang dijumlahkan.

| Buku nota | Hasil garis dasar | Saat |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | gagal | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | disekat-R-tidak-tersedia | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | lulus | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | lulus | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | disekat-R-tidak-tersedia | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | lulus | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | lulus | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | disekat-R-tidak-tersedia | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | lulus | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | lulus | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | disekat-R-tidak-tersedia | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | lulus | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | gagal | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | lulus | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | lulus | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | disekat-R-tidak-tersedia | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | lulus | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | lulus | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | disekat-R-tidak-tersedia | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | gagal | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | lulus | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | disekat-R-tidak-tersedia | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | lulus | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | lulus | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | lulus | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | lulus | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | disekat-R-tidak-tersedia | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | gagal | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | lulus | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | disekat-R-tidak-tersedia | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | gagal | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | gagal | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | gagal | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | gagal | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | gagal | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | gagal | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | gagal | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | gagal | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | gagal | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | gagal | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | lulus | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | gagal | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | lulus | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | gagal | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | gagal | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | gagal | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | gagal | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | gagal | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | gagal | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | gagal | 41.7 |
| `PyTorch_Fundamentals.ipynb` | lulus | 18.6 |

Sembilan sumber Rmd turut disenaraikan tetapi tidak dipaparkan. Ralat mentah, amaran dan salinan yang dilaksanakan kekal sulit. Sesetengah buku nota asal menyekat amaran secara dalaman, jadi tangkapan amaran tidak menyeluruh. Windows/pemberitahuan gelung peristiwa Jupyter dan amaran model yang tidak membawa maut tidak dilabel semula sebagai pembetulan penyusutan yang berjaya.

### C. Sasaran luaran yang memulangkan 404/410 pada garis dasar

Status HTTP ialah gambaran pada satu-satu masa, bukan bukti bahawa pautan itu telah ditamatkan secara kekal. URL dipaparkan sebagai kod supaya lampiran bukti ini tidak menyajikan destinasi yang diketahui tidak berfungsi sebagai pautan pembelajaran yang disyorkan. Sebelas sasaran kuiz R yang telah ditamatkan diganti dalam #1099; baki sasaran garis dasar masih memerlukan pemilihan kandungan/dan pengesahan semula.

| Status | Sasaran asal |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Empat rujukan dalaman yang hilang ialah dua laluan imej buku nota R untuk regresi (`../images/slope.png`, `../images/calculation.png`) dan `https://` pada URL janitor dalam buku nota R dan Rmd. #1048 merangkumi perkara ini dan laluan pelajaran terdahulu yang berkaitan; ia tidak dianggap telah digabungkan.

### D. Keluarga perintah yang boleh dihasilkan semula dan batasannya

Skrip sesi yang dikekalkan merekodkan argumen tepat dan penyediaan salinan sementara. Berikut ialah keluarga perintah, bukannya dakwaan bahawa setiap seruan pilihan berjaya.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Perintah kuiz di atas berjaya pada graf baharu; ujian aset pengeluaran berjaya dua kali. Build yang didokumenkan `/ml-test/` dengan laluan asas dan laluan pelayar juga berjaya. Harness proksi PR-1089 lama yang dibekukan bukan ujian umum Vite dan tidak didakwa berjaya untuk aplikasi baharu.

Pengelasan calon/pelaksanaan pengukuhan menggunakan salinan sementara. Perintah pemasangan dikecualikan untuk mengelakkan pengubahsuaian persekitaran pengesahan yang dikongsi; sel pemasangan dan/import bercampur mengekalkan import masing-masing. Gelung latihan tidak dipendekkan. Kegagalan Gym akibat import yang dilangkau pada mulanya dan tamat masa Q-learning dengan bajet singkat ialah isu bajet harness/yang telah dibetulkan; hasil larian penuh yang terakhir direkodkan secara berasingan, bukan dipadamkan.

Penyelesaian sentimen kemudiannya berjaya untuk kesemua enam sel selepas menyediakan buku Project Gutenberg domain awam tempatan 1342 dan memasang sumber `punkt_tab` NLTK. Lekapan tempatan itu tidak dikomitkan dan berbeza daripada permintaan perkhidmatan terjemahan luaran yang berjaya, yang dihadkan kadarnya.

Audit npm akar gagal; pemaparan R/kernel, binaan kontena, penyelesaian penuh ulasan hotel dan satu larian semula semua kandungan yang disatukan selepas pembetulan masih belum selesai. Jurang tersebut menghalang dakwaan menyeluruh bahawa semuanya berjaya atau semua isu keselamatan telah dibetulkan.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->