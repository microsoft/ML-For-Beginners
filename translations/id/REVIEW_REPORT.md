# Tinjauan kesehatan repositori

Tanggal tinjauan: **9 Desember 2026**. Baseline asli: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Perbaikan selanjutnya dan validasi kandidat menggunakan branch yang diidentifikasi secara terpisah dan dijelaskan di bawah; ini **bukan** sertifikasi pascaperbaikan tunggal yang bersih untuk setiap tutorial.

Tinjauan mengikuti `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, dan `TROUBLESHOOTING.md`. Sparse checkout mengecualikan hasil yang dibuat `translations/` dan `translated_images/`. Perbaikan hanya menargetkan sumber berbahasa Inggris; terjemahan kurikulum yang dibuat harus disinkronkan ulang melalui Co-op Translator. Penulis, ucapan terima kasih, lisensi, dan placeholder latihan peserta yang sudah ada tetap dipertahankan.

## 1. Ringkasan eksekutif

**Kesehatan keseluruhan: 5/10, sementara.** Ini adalah penilaian maintainer, bukan skor kualitas statistik. Eksekusi, akurasi teknis, tautan, validasi keamanan, dan otomatisasi pemeliharaan masing-masing mendapat nilai 1/2: peningkatan penting telah diverifikasi, tetapi tidak satu pun area tersebut dinyatakan sepenuhnya tuntas. Skor ini tidak boleh ditafsirkan sebagai persetujuan rilis.

Catatan eksekusi awal berisi **51 notebook: 20 berhasil, 22 gagal, dan 9 terhambat karena R tidak tersedia**. Dari 42 notebook Python, 20 awalnya selesai; latihan kosong termasuk dalam hitungan mentah tersebut. Eksekusi ulang terarah kemudian memverifikasi solusi yang diperbaiki, struktur starter yang dipulihkan, prediksi Flask sungguhan, inferensi ONNX, aplikasi kuis, dan navigasi Docsify. Starter kosong yang berhasil hanya merupakan pemeriksaan asap/eksekusi parser, bukan penyelesaian pelajarannya.

Sembilan PR perbaikan terfokus telah dibuka. GitHub kemudian melaporkan bahwa kesembilan PR telah digabung; penggabungan tersebut terjadi di luar perintah penggabungan sesi ini. Semua 25 PR terbuka yang sudah ada ditinjau dengan perlindungan head; dua tinjauan runtime diperbarui setelah eksekusi panjangnya selesai. Tujuh issue awal tetap terbuka dengan disposisi dan komentar yang dirancang di bawah.

### 10 risiko dan keputusan utama yang masih tersisa

1. **Kebocoran evaluasi:** data klasifikasi di-resampling sebelum pemisahan data latih/dan uji pada sumber asli. #1069 adalah koreksi substantif; validasi Python gabungannya dengan #1070 berhasil, tetapi masih memerlukan tinjauan maintainer.
2. **Kualifikasi lintas bahasa belum lengkap:** sembilan notebook R dan sembilan sumber Rmd belum dieksekusi/atau dirender. Kompatibilitas paket R dan HTML yang dihasilkan R tidak dapat disertifikasi berdasarkan eksekusi Python.
3. **API reinforcement lama:** #solusi Gymnasium di 1087 berhasil dijalankan, tetapi migrasi masih merupakan PR fungsional yang sudah ada dan memerlukan tinjauan. Satu eksekusi stokastik menghasilkan rata-rata reward 190.17; hasil itu tidak membuktikan bahwa CartPole-v1 telah diselesaikan.
4. **Tunggakan keamanan yang belum terselesaikan:** baseline berisi 26 peringatan Dependabot dan 60 peringatan code-scanning. Audit lokal yang bersih pada lingkungan tertentu tidak menutup peringatan tersebut atau membuktikan keamanan seluruh repositori.
5. **HTML R yang dihasilkan:** 57 peringatan code-scanning berkaitan dengan konten vendor/HTML R yang dihasilkan. Buat ulang dengan toolchain R yang didukung dan pindai ulang; jangan mengedit langsung/pustaka minifikasi yang disertakan.
6. **Prasyarat data eksternal:** solusi ulasan hotel memerlukan dataset Kaggle dan berkas turunannya yang diperoleh secara terpisah. Tidak ada prasyarat autentikasi, lisensi, atau pengunduhan dataset yang dilewati.
7. **Semantik ARIMA:** kompatibilitas tensor per jam/sudah diperbaiki, tetapi koreksi sumbu/horizon pada README di #1072 masih merupakan keputusan tinjauan terpisah. Jangan gabungkan tabel target tambahan di #1065.
8. **Tunggakan tautan yang tersisa:** 29 target eksternal unik awalnya mengembalikan 404/atau 410, dan 32 tidak dapat diverifikasi. Sebelas endpoint kuis R yang sudah dihentikan telah diganti, tetapi pemeriksaan tautan lengkap belum dijalankan ulang pada satu revisi gabungan final.
9. **Gerbang otomatis belum lengkap:** alur kerja build saat ini tidak mengualifikasi setiap solusi Python/dan R, prasyarat dataset, serta tautan pada setiap PR. Penggabungan otomatis repositori dinonaktifkan; fitur itu tidak dilewati.
10. **Provenans rilis masih menggunakan artefak templat:** koneksi keluaran SLSA sudah diperbaiki, tetapi alur kerja masih membuat artefak placeholder. Maintainer harus memilih subjek rilis yang sebenarnya atau menghentikan penggunaan templat yang tidak terpakai.

### Lingkungan dan cakupan

| Area | Hasil terukur |
|---|---|
| Python | Lingkungan Python 3.11.14 terisolasi; eksekusi sumber dalam salinan sementara |
| Stack inti yang diuji | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Runtime lain yang diuji | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / kontainer | `Rscript` tidak tersedia; mesin Linux Docker tidak tersedia. Tidak ada klaim build R 4.x atau devcontainer |
| Integritas kuis | 52 ID kuis berbahasa Inggris, 156 pertanyaan, tepat satu kunci jawaban per pertanyaan |
| Inventaris tautan | 1.409 kemunculan tautan yang diekstrak; 570 URL eksternal unik: 509 berhasil, 29 HTTP 404/410, 32 diblokir/tidak terverifikasi; empat target internal benar-benar tidak ditemukan |
| Docsify | Versi 4.13.1 dirender; sidebar root memiliki 19 tautan; navigasi pelajaran regression-tools dirender dengan 15 tautan sidebar dan ID kuis 9/10 |
| Tinjauan konten | Tinjauan teknis terarah atas kegagalan, API, urutan evaluasi, semantik prakiraan, dan kuis; bukan verifikasi independen menyeluruh atas setiap pernyataan prosa, bagan, atau atribusi penulis |

Dependensi/inventaris import mencakup helper Python dan sel notebook, manifest persyaratan Python, kedua manifest npm/file lock, dan deklarasi pustaka R. Jumlah dan API usang di bawah lebih dapat diandalkan daripada menganggap setiap dependensi yang dideklarasikan telah dikunci versinya atau diuji secara terpisah.

## 2. Hasil per pelajaran

Tabel ini membedakan solusi yang telah dieksekusi dari starter yang berisi latihan. **R terhambat** berarti notebook R maupun Rmd yang terkait belum dikualifikasi. **T/A** berarti tidak ada notebook terkait dalam pelajaran tersebut, bukan berarti prosanya telah disertifikasi secara independen.

Kolom tautan rusak menghitung target eksternal unik yang mengembalikan 404/atau 410 pada snapshot awal di pohon pelajaran tersebut. Angka nol tidak mengecualikan permintaan yang diblokir, konten soft-404, tautan umum ke halaman utama kuis, atau target internal yang hilang. Semua 26 pasangan README kuis pelajaran berbahasa Inggris yang dinilai telah diperbaiki dan diperiksa terhadap judul aktif di #1097.

| Pelajaran | Eksekusi (Python/R) | Masalah akurasi / batas | API usang | Tautan rusak, baseline | Tindakan |
|---|---|---|---|---:|---|
| 1. Pengantar ML | T/A / T/A | Tiga konsep kuis memerlukan rumusan yang lebih spesifik; tidak ada pernyataan bahwa semua ML menyimulasikan otak | Tidak ada yang ditemukan dalam tinjauan prosa terarah | 0 | #1104 mengubah empat teks kuis berbahasa Inggris |
| 2. Sejarah ML | T/A / T/A | Tidak ditemukan cacat teknis terarah; klaim sejarah tidak ditelusuri ulang secara menyeluruh | T/A | 0 | Tautan kuis diperbaiki; tindak lanjut tinjauan konten tetap diperlukan |
| 3. Keadilan | T/A / T/A | Penggantian sumber daya AI yang bertanggung jawab telah diselesaikan secara independen | Tujuan sumber daya yang dihentikan | 0 | #1046 telah ditinjau; penggabungan otomatis ditolak oleh kebijakan repositori |
| 4. Teknik ML | T/A / T/A | Tidak ditemukan cacat terarah; bukan sertifikasi akurasi penuh | T/A | 0 | Tautan kuis diperbaiki |
| 5. Alat regresi | Solusi berhasil; uji asap starter yang dipulihkan juga berhasil / R terhambat | Starter kosong harus tetap berupa latihan, bukan salinan solusi | Tidak ada yang menghambat solusi Python | 1 | #1096 digabung; validasi R masih diperlukan |
| 6. Data regresi | Starter Python/solusi berhasil / R terhambat | Tidak ditemukan cacat eksekusi baru | Tidak ditemukan API Python yang menghambat | 0 | Pertahankan perbedaan antara keluaran solusi dan latihan pemula |
| 7. Regresi / polinomial | Python berhasil / R terhambat | Usulan penggantian di #1057 mengarah ke bagian transformasi log | Tautan sumber daya, bukan API model | 3 | Saran anchor polinomial sebaris diposting; #1048 mencakup beberapa tautan R/gambar |
| 8. Regresi logistik | Python berhasil / R terhambat | Tidak ditemukan cacat eksekusi baru | Target dokumentasi pandas yang sudah dihapus memerlukan pengganti yang sesuai | 1 | Pertahankan semantik model; tuntaskan kualifikasi/tautan R |
| 9. Aplikasi web UFO | Solusi berhasil; uji asap starter berhasil / T/A | Prediksi nyata/uji urutan fitur berhasil setelah perbaikan/validasi; tidak ada klaim akurasi | Peringatan tetap ada pada notebook pelatihan yang tidak diubah | 0 | #1096 dan #1100 digabung |
| 10. Pengantar klasifikasi | Solusi berhasil; juga dijalankan ulang dengan perbaikan kandidat / R terhambat | SMOTE harus dilakukan setelah pemisahan data asli; CSV seimbang lama harus dibuat ulang | Koreksi urutan evaluasi, bukan sekadar sintaks | 2 | #1069 ditinjau; empat eksekusi solusi gabungan berhasil |
| 11. Pengklasifikasi pertama | Baseline gagal; solusi kandidat berhasil / R terhambat | Pertahankan maksud OvR yang eksplisit sambil menghapus argumen usang | Dihapus `multi_class` | 3 | #1070 + #Eksekusi gabungan 1069 berhasil; bukan CI independen pada head PR |
| 12. Pengklasifikasi lainnya | Solusi berhasil; eksekusi ulang kandidat berhasil / R terhambat | Mewarisi masalah/urutan evaluasi data klasifikasi | Tidak ditemukan API penghambat terpisah | 2 | #1069; R dan tautan sumber masih perlu dikualifikasi |
| 13. Klasifikasi terapan | Solusi berhasil; inferensi ONNX native dan browser berhasil / T/A | Kekhawatiran kebocoran data yang sama; uji asap inferensi bukan validasi akurasi | Runtime CDN browser yang sudah ada juga memuat model | 0 | #1069 ditinjau; vektor kecap menghasilkan keluaran `japanese` di kedua runtime |
| 14. Visualisasi pengelompokan | Baseline gagal; solusi penuh yang diperbaiki berhasil / R terhambat | Batasi korelasi hanya pada fitur numerik | `corr` tipe campuran; seaborn `FacetGrid(size=...)` | 3 | #1098 digabung; invarians/plot numerik berhasil diperiksa |
| 15. K-means | Baseline gagal; solusi penuh yang diperbaiki berhasil / R terhambat | Notebook penguji keliru mengklasifikasikan target kontinu; sengaja tidak didesain ulang | Seaborn posisi `lineplot`; sel prosa ditandai sebagai Python | 2 | #1098 digabung; pemeriksaan elbow/cluster berhasil; notebook penguji memerlukan keputusan pemodelan |
| 16. Pengantar NLP | T/A / T/A | Sumber daya NLTK harus diinstal selain paket Python | Korpus/prasyarat sumber daya | 0 | Jangan menganggap instalasi paket sama dengan instalasi korpus |
| 17. Tugas NLP | T/A / T/A | Tidak ada klaim eksekusi terarah untuk contoh yang hanya berupa prosa | Korpus eksternal yang dihentikan/target sumber daya | 1 | Kurasi pengganti sumber daya |
| 18. Penerjemahan / sentimen | Baseline tidak memiliki teks lokal; keenam sel solusi kemudian berhasil dengan prasyarat yang terpenuhi / T/A | Buku domain publik + `punkt_tab` wajib; layanan terjemahan pengganti membatasi laju permintaan | Dihapus `TextBlob.translate()` dalam prosa | 0 | #1071/#1062 ditinjau; persetujuan dependensi belum terselesaikan secara privat |
| 19. Ulasan hotel 1 | Uji asap starter berhasil; solusi terhambat oleh prasyarat / T/A | Dataset Kaggle diperlukan; solusi lengkap belum dikualifikasi | Tidak ada kesimpulan tentang API selain hambatan data | 0 | #1096 digabung; dapatkan dataset yang diizinkan dan jalankan ulang |
| 20. Ulasan hotel 2 | Uji asap starter berhasil; tiga solusi terhambat oleh prasyarat / T/A | Sumber/memerlukan data hotel yang telah difilter; akurasi keluaran belum diverifikasi | Tidak ada kesimpulan tentang API selain hambatan data | 0 | #1096 digabung; jalankan semua tahap setelah menyiapkan data yang diizinkan |
| 21. Pengantar deret waktu | Baseline gagal; solusi lengkap yang diperbaiki berhasil dalam 46,25 dtk / T/A | Preservasi persis atas masukan 26.304 baris telah diverifikasi | Frekuensi per jam huruf besar | 0 | #1101 digabung; semua salinan helper tercakup |
| 22. ARIMA | Baseline gagal; solusi kompatibilitas lengkap berhasil dalam 581,67 dtk / T/A | Horizon/prosa/masalah sumbu masih terpisah; MAPE yang dilaporkan khusus untuk eksekusi tersebut | `H` frekuensi, dihapus `as_matrix` | 0 | #1101 digabung; #1072 ditinjau, #1065 meminta perubahan |
| 23. SVR | Baseline gagal; solusi berhasil dalam 45,81 dtk / T/A | Notebook yang berfungsi memang sengaja berhenti di `x_train, y_train = None`; bukan cacat solusi lengkap | Dihapus `as_matrix`, default per jam | 0 | #1101 digabung; peringatan nama fitur masih ada |
| 24. Q-learning | Baseline gagal; kedua solusi kandidat berhasil / T/A | Utama 78,5 dtk, tugas 156,9 dtk; waktu dan keluaran stokastik bukan jaminan deterministik | Dihapus `np.float`; indentasi README | 0 | #1088 ditinjau dengan bukti eksekusi penuh final |
| 25. Gym | Baseline gagal; solusi kandidat lengkap berhasil dalam 1.207,9 dtk / T/A | 100.000 episode pelatihan; reward evaluasi rata-rata 190.17/100 episode, bukan klaim bahwa tugas berhasil diselesaikan | Gym ke Gymnasium; API reset/step/render | 1 | #1087 ditinjau; gabungkan #1082; UI desktop belum diperiksa |
| 26. Aplikasi dunia nyata | T/A / T/A | Tidak ditemukan cacat teknis terarah | Penerapan yang dihentikan/sumber daya segmentasi | 2 | Tautan kuis diperbaiki; kurasi sumber daya masih diperlukan |
| Catatan penutup debugging tambahan | T/A / T/A | Tidak ada pasangan kuis berbahasa Inggris yang ditetapkan; jangan mengarang atau menggunakan ulang ID penilaian yang tidak terkait | T/A | 0 | Pemilik kurikulum harus memutuskan apakah ini pelajaran yang dinilai atau catatan penutup tanpa penilaian |
| Suplemen: Dasar-dasar PyTorch | Notebook lengkap berhasil dijalankan dalam 18,6 dtk / N/A | Eksekusi bukan sertifikasi penuh atas materi/pedagogis | Tidak ada API penghambat dalam PyTorch yang diuji | Lihat inventaris root | Pisahkan dari 26 penilaian ML klasik |

Semua 27 file README/postscript pelajaran memiliki penanda tugas/tantangan/atau pemeriksaan pengetahuan. Pemeriksaan struktural ini tidak membuktikan kualitas atau kelengkapan setiap latihan. Navigasi root mencantumkan 25 pelajaran bernomor dan dua postscript, sedangkan repositori menjelaskan 26 pelajaran yang dinilai; perjelas penyajiannya tanpa mengubah kredit penulis atau mengarang penilaian.

### Pemeriksaan aplikasi

Perbaikan Flask memiliki sepuluh pengujian terarah yang menggunakan model yang dilatih dari notebook solusi sebenarnya di pohon data sementara. Pengujian ini mencakup fitur/yang diurutkan ulang/desimal, kardinalitas tepat, nilai yang hilang/tambahan/duplikat/nonnumerik/non-finit/input di luar rentang, batas inklusif, lokasi model dari direktori kerja asing, panduan model yang hilang, dan startup langsung non-debug. File pickle lama yang dilacak tidak diganti atau disajikan sebagai model portabel.

Model ONNX klasifikasi yang diterapkan berhasil dimuat dengan ONNX Runtime 1.32.0 dan menghasilkan `thai` untuk input uji asap vektor nol float32 dengan bentuk `(1, 380)`. Aplikasi browser sesungguhnya juga berhasil memuat runtime CDN-nya/model: pemilihan kecap menghasilkan `japanese`, sesuai dengan inferensi native ketika fitur 327 diaktifkan. Pemilihan kosong menghasilkan pesan validasi yang diharapkan, tanpa kesalahan inferensi yang tertangkap. Ini adalah pemeriksaan asap pemuatan/input/output dan UI, bukan validasi akurasi atau semua kombinasi input.

## 3. Triase masalah

Ketujuh masalah terbuka diambil dengan `gh issue list --state open --limit 500` beserta kolom terstruktur. Ketujuhnya valid pada baseline asli yang relevan; tidak ada yang diam-diam ditutup sebagai usang atau diberi label sudah diperbaiki hanya karena ada PR kandidat.

Komentar berikut adalah draf, bukan komentar masalah yang sudah diposting. Label merupakan rekomendasi, bukan klaim bahwa label telah diterapkan. Jangan cantumkan informasi kerentanan dalam komentar masalah publik ini.

| # | Judul | Kategori | Reproduksi / status | Tindakan yang disarankan |
|---|---|---|---|---|
| #1084 | Tautan dataset tugas mati (Poetic license / Emily Dickinson) | Tautan rusak / prasyarat data | Valid; endpoint pengganti PoetryDB mengembalikan 446 rekaman puisi dan uji asap sentimen lokal berhasil | Tautan #1085; tinjauan maintainer, lalu tutup setelah digabungkan/dikonfirmasi |
| #1081 | 8-Penguatan/2-Gym Kedaluwarsa | Bug / dependensi | Kegagalan API lama yang valid; #kandidat 1087 berjalan sepenuhnya | Konsolidasikan #1087/#1082; jangan gabungkan migrasi secara otomatis |
| #1063 | 7-RangkaianWaktu/2-Bug ARIMA | Konten / ketepatan peramalan | Horizon valid/masalah plot, terpisah dari kompatibilitas pandas yang diperbaiki | Tinjau #1072; utamakan daripada #1065; tetap buka sampai perbaikan semantik diverifikasi |
| #1061 | fungsi translate tidak ditemukan pada textblob | Bug / API yang dihapus | Valid dengan TextBlob saat ini; pengganti yang diusulkan terkena pembatasan laju | Konsolidasikan #1071/#1062; keputusan dependensi tetap bersifat privat |
| #1059 | multi_class yang digunakan dalam tutorial sudah usang di sklearn 1.5 | Bug / API yang dihapus | Solusi saat ini gagal; kandidat eksplisit OvR berhasil | Tinjau #1070 dengan #1069; utamakan daripada #1060 |
| #1056 | Tautan contoh regresi polinomial sudah kedaluwarsa | Tautan rusak | Valid; halaman baru yang diusulkan tersedia, tetapi subbagiannya keliru | Terapkan saran sebaris pada #1057; tugas dokumentasi kecil yang sesuai, sudah memiliki PR aktif |
| #1055 | SMOTE sebelum train_test_split mencemari evaluasi | Konten / ketepatan evaluasi | Valid; sampel sintetis tidak boleh masuk ke distribusi pengujian | Tinjau #1069, buat ulang data dan tinjau metrik; bukan perubahan pemodelan yang cocok untuk good-first-issue |

**Draf untuk #1084:** "Terima kasih telah melaporkan ini. Tautan korpus tugas perlu diganti. Saya memeriksa endpoint PoetryDB yang diusulkan dalam #1085: JSON-nya menyediakan judul dan baris puisi, dan contoh sentimen TextBlob pada file tersimpan/berjalan. Mohon tinjau penggantian terarah tersebut; masalah ini sebaiknya tetap terbuka sampai pembaruan tugas digabungkan dan dikonfirmasi."

**Draf untuk #1081:** "Sudah dikonfirmasi dengan dependensi saat ini. Solusi lengkap #1087 kini berjalan dengan Gymnasium, termasuk 100.000 episode pelatihannya dan keluaran GIF di lingkungan headless. Ini memvalidasi eksekusi, bukan skor tugas yang berhasil diselesaikan atau tampilan desktop. Mohon konsolidasikan perubahan yang tumpang tindih dengan #1082 dan tutup masalah ini hanya setelah migrasi ditinjau dan digabungkan."

**Draf untuk #1063:** "Sudah dikonfirmasi. Perbaikan kompatibilitas dalam #1101 saja tidak menyelesaikan semantik target peramalan dan plot di README. #1072 menangani kekhawatiran tersebut; #1065 justru menambahkan target ekstra untuk horizon tiga langkah. Mohon verifikasi horizon 1 dan 3 serta pastikan README dan solusi konsisten sebelum menutup masalah ini."

**Draf untuk #1061:** "Sudah dikonfirmasi: TextBlob saat ini tidak lagi menyediakan translate(). #1071 menawarkan dependensi penerjemahan terpisah, sedangkan #1062 membuat pemanggilan lama tidak dapat dijalankan. Permintaan pengganti langsung terkena pembatasan laju selama peninjauan, jadi belum dapat dilaporkan sepenuhnya memenuhi syarat. Mohon tentukan pendekatan layanan opsional yang didukung sebelum menutup masalah ini."

**Draf untuk #1059:** "Sudah dikonfirmasi di lingkungan scikit-learn saat ini. Dengan #1070 dan koreksi urutan evaluasi yang terpisah di #1069 diterapkan bersama, keempat solusi klasifikasi Python dapat dijalankan. Ini merupakan bukti dari patch gabungan, bukan CI kepala PR secara independen. Mohon tinjau perubahan eksplisit OneVsRestClassifier alih-alih mempertahankan pemanggilan utama yang sudah usang."

**Draf untuk #1056:** "Sudah dikonfirmasi. Halaman pengganti yang diusulkan dalam #1057 tersedia, tetapi bagian yang ditautkan mengarah ke transformasi log, bukan contoh polinomial. Saran sebaris kini mengarah ke bagian polynomial-regression-examples yang aktif. Mohon terapkan koreksi terarah ini dan sinkronkan ulang terjemahan yang dihasilkan dari bahasa Inggris."

**Draf untuk #1055:** "Sudah dikonfirmasi. Pemisahan setelah resampling merusak distribusi evaluasi. #1069 memindahkan resampling ke data pelatihan; keempat notebook solusi Python dapat dijalankan bersamanya dan #1070. Mohon buat ulang CSV bersih asli yang tidak seimbang, bukan menggunakan ulang artefak yang sebelumnya sudah diseimbangkan, lalu tinjau metrik yang ditahan untuk pengujian sebelum menutup masalah ini."

## 4. Tinjauan pull request

Inventaris asli menggunakan `gh pr list --state open --limit 200`. Semua 25 PR yang ada ditinjau dari segi cakupan, revisi head, pemeriksaan, CLA, konflik, status penggabungan, terjemahan yang dihasilkan, dan usia. Tinjauan hanya diposting setelah memastikan PR masih terbuka pada head yang diperiksa; anchor polinomial yang keliru mendapat saran GitHub sebaris yang benar-benar diposting./Kolom CI di bawah berisi pemeriksaan yang dilaporkan GitHub dalam snapshot yang diambil. Pemeriksaan CLA atau CodeQL yang lulus bukanlah eksekusi notebook. Metadata penggabungan asli melaporkan bahwa PR dapat digabungkan, tetapi terhalang oleh persyaratan tinjauan; respons daftar berikutnya terkadang mengembalikan

Kolom CI di bawah berisi pemeriksaan yang dilaporkan GitHub dalam snapshot yang diambil. Pemeriksaan CLA atau CodeQL yang lulus bukanlah eksekusi notebook. Metadata penggabungan asli melaporkan bahwa PR dapat digabungkan, tetapi terhalang oleh persyaratan tinjauan; respons daftar berikutnya terkadang mengembalikan/, yang bukan bukti bahwa konflik atau persyaratan tinjauan telah hilang. `UNKNOWN`Usia dan masa tidak aktif adalah selisih hari kalender UTC hingga 9 Desember 2026, menggunakan waktu pembuatan

dan pembaruan yang diambil sebelum tinjauan ini diposting. Angka tersebut bukan pengukuran jam yang berlalu atau alasan untuk menutup perbaikan valid secara otomatis./Usia dan masa tidak aktif adalah selisih hari kalender UTC hingga 9 Desember 2026, menggunakan waktu pembuatan

<!-- PR_TABLE -->

| # | Judul | Usia / hari tidak aktif | Snapshot CI | Risiko | Keputusan / tinjauan aktual |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Perbaiki np.float yang dihapus dan kesalahan indentasi di 1-QLearning | 8 / 8 | lisensi/cla: SUCCESS | Perubahan fungsional pelajaran | Kandidat lengkap berhasil; tinjauan manusia; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrasikan pelajaran 2-Gym dari Gym lama ke Gymnasium | 8 / 8 | lisensi/cla: SUCCESS | Migrasi fungsional; pembelajaran nondeterministik | Kandidat lengkap berhasil; konsolidasikan #1082; tinjauan manusia; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Perbaiki pemuatan data per jam di pandas 3 | 8 / 8 | lisensi/cla: SUCCESS | Cakupan kompatibilitas parsial | Sarankan penutupan; digantikan oleh #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Pulihkan korpus puisi yang dapat diunduh untuk tugas sentimen NLP | 13 / 13 | lisensi/cla: SUCCESS | Perubahan dokumentasi sumber data kecil | Endpoint/sentimen lokal diperiksa; keputusan maintainer; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Pembaruan kode README Clustering | 19 / 19 | lisensi/cla: SUCCESS | Cakupan alur kerja bercampur; notebook tidak valid | Perubahan diminta; pisahkan/hapus perubahan yang sudah tergantikan; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrasikan contoh Gym ke Gymnasium | 31 / 18 | lisensi/cla: QUEUED | Migrasi fungsional yang tumpang tindih | Konsolidasikan dengan #1087; head berbeda belum dieksekusi; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | chore(i18n): sinkronkan terjemahan dengan perubahan sumber terbaru | 33 / 32 | Analisis (actions): SUCCESS; Analisis (javascript-typescript): SUCCESS; Analisis (python): SUCCESS; lisensi/cla: QUEUED; CodeQL: SUCCESS | Terjemahan yang dihasilkan; di luar cakupan penyuntingan | Tinjauan maintainer terjemahan; jangan gabungkan otomatis; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Koreksi target peramalan ARIMA dan sumbu plot | 33 / 0 | Analisis (actions): SUCCESS; Analisis (javascript-typescript): SUCCESS; Analisis (python): SUCCESS; CodeQL: SUCCESS; lisensi/cla: SUCCESS | Ketepatan peramalan | Validasi horizon yang disarankan/dan plot; tinjauan manusia; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Ganti API penerjemahan TextBlob yang dihapus | 33 / 0 | Analisis (actions): SUCCESS; Analisis (javascript-typescript): SUCCESS; Analisis (python): SUCCESS; CodeQL: SUCCESS; lisensi/cla: SUCCESS | Layanan baru/dependensi; pembatasan laju saat runtime | Perubahan yang disarankan; keputusan dependensi privat masih menunggu; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Ganti parameter LogisticRegression yang sudah usang multi_class parameter | 33 / 0 | Analisis (actions): SUCCESS; Analisis (javascript-typescript): SUCCESS; Analisis (python): SUCCESS; CodeQL: SUCCESS; lisensi/cla: SUCCESS | API dihapus; pertahankan semantik OvR | Eksekusi gabungan Python berhasil; tinjauan manusia; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Terapkan SMOTE hanya setelah membagi data pelatihan dan pengujian | 33 / 0 | Analisis (actions): SUCCESS; Analisis (javascript-typescript): SUCCESS; Analisis (python): SUCCESS; CodeQL: SUCCESS; lisensi/cla: SUCCESS | Kebocoran evaluasi / metrik | Eksekusi gabungan Python berhasil; tinjauan/R oleh manusia; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Perbaiki tabel keluaran dan plot pelajaran ARIMA | 33 / 33 | lisensi/cla: SUCCESS | Target keempat keliru | Perubahan diminta; utamakan #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Perbaiki contoh translate TextBlob di 3-Translation-Sentiment | 35 / 33 | lisensi/cla: SUCCESS | Latihan tetap tidak dapat dijalankan | Konsolidasikan pendekatan yang didukung dengan #1071; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Perbaikan: multi_class bug parameter yang sudah usang | 38 / 32 | lisensi/cla: SUCCESS | Pemanggilan utama usang tetap dipertahankan | Perubahan diminta; utamakan #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Perbaiki tautan contoh regresi polinomial yang rusak (#1056) | 41 / 33 | lisensi/cla: SUCCESS | Tujuan subbagian keliru | Perubahan diminta; pengganti sebaris sudah diposting; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | lisensi/cla: QUEUED | Proyek root yang tidak terkait dan belum terintegrasi | Sarankan penutupan atau usulan terpisah dengan cakupan jelas; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Perbaiki notebook kosong dengan memulihkan struktur JSON yang valid (#1010) | 62 / 33 | lisensi/cla: QUEUED | Solusi yang sudah dikerjakan menggantikan latihan untuk pelajar | Sarankan penutupan; digantikan oleh #1096; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Perbaiki jalur gambar dan tautan yang rusak di notebook solusi R | 63 / 33 | lisensi/cla: SUCCESS | Tautan dokumentasi dalam sumber R | Sarankan rebase; render R tidak tersedia; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Arahkan tautan STAT 501 Polynomial Regression Examples ke halaman saat ini | 72 / 33 | lisensi/cla: SUCCESS | Terjemahan yang dihasilkan; subbagian keliru | Perubahan diminta; konsolidasikan perbaikan bahasa Inggris; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Ganti tautan Microsoft Responsible AI yang sudah tidak berlaku | 72 / 26 | lisensi/cla: SUCCESS | Perubahan tautan sumber daya sederhana | Penggabungan otomatis yang dilindungi ditolak; keputusan maintainer; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | perbaiki penggunaan pandas yang sudah usang as_matrix penggunaan | 88 / 33 | lisensi/cla: SUCCESS | Parsial/perubahan helper duplikat | Sarankan penutupan; digantikan oleh #1101; [COMMENT](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Tambahkan panduan mulai cepat GitHub Codespaces dan peta jalan jalur kurikulum ke README | 88 / 33 | lisensi/cla: BERHASIL | Penyiapan substansial/penambahan peta jalan | Usulkan pemisahan/klarifikasi persyaratan; tinjauan pemilik; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | perbaiki(dokumen): perbarui pemformatan teks di notebook 2-Regression tools | 90 / 33 | lisensi/cla: DALAM ANTREAN | Contoh kerja menggantikan pemula | Disarankan ditutup; telah digantikan oleh #1096; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Ganti as_matrix() dengan to_numpy() untuk array | 121 / 33 | lisensi/cla: BERHASIL | Perubahan helper pusat duplikat | Disarankan ditutup; telah digantikan oleh #1101; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Ganti as_matrix() dengan to_numpy() untuk kompatibilitas | 121 / 33 | lisensi/cla: BERHASIL | Hanya satu helper lokal | Disarankan ditutup; telah digantikan oleh #1101; [KOMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Tindakan penggabungan

Satu-satunya upaya penggabungan dibatasi `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, setelah memeriksa cakupan terbatas dan tujuan penggantinya. GitHub menolaknya karena penggabungan otomatis tidak diaktifkan untuk repositori ini. Tidak ada penggabungan langsung, API penggabungan alternatif, force push, atau upaya melewati proteksi setelahnya.

Tidak ada migrasi versi mayor, perubahan alur kerja, PR terjemahan yang dibuat otomatis, atau perubahan pemodelan substansial yang digabungkan secara otomatis oleh sesi ini. GitHub kemudian melaporkan penggabungan PR perbaikan yang baru dibuka; status terkini tercantum di bawah tanpa mengatribusikan tindakan penggabungan eksternal tersebut kepada tinjauan ini.

## 5. Temuan keamanan dan batasan

Catatan pemindai yang sensitif dan riset penerapan disimpan dalam artefak sesi privat. Tidak ada rincian kerentanan yang dilaporkan dalam isu publik. Draf triase privat yang berorientasi pada MSRC ini **bukan** advisori yang telah diajukan dan tidak menyatakan bahwa temuan pemindai telah divalidasi sebagai kerentanan yang dapat dieksploitasi.

Data dasar menunjukkan **26 peringatan Dependabot terbuka** (3 kritis, 8 tinggi, 13 sedang, 2 rendah), **60 peringatan pemindaian kode terbuka** (43 tinggi, 17 sedang), dan tidak ada catatan peringatan pemindaian rahasia yang dikembalikan dalam respons API yang direkam. Jumlah dari pemindai yang berbeda saling tumpang tindih dan tidak boleh dijumlahkan sebagai jumlah kerentanan unik yang dapat dieksploitasi. Respons pemindaian rahasia yang kosong bukan bukti bahwa tidak ada rahasia dalam riwayat.

| Tingkat keparahan | Area | Temuan / status bukti | Perbaikan atau tindakan berikutnya | PR |
|---|---|---|---|---|
| KRITIS / TINGGI / SEDANG / RENDAH, ditetapkan pemindai | Peringatan dependensi | 26 peringatan dasar; dampak pada seluruh repositori dan penyelesaiannya belum dipastikan | Pindai ulang graf yang telah digabungkan; lakukan triase privat atas peringatan khusus manifes yang tersisa | #1102 mengganti graf kuis, bukan semua dependensi repositori |
| TINGGI / SEDANG, ditetapkan pemindai | Pemindaian kode | 60 peringatan dasar; 57 terkait konten HTML R yang dibuat/vendor | Buat ulang dengan toolchain R yang didukung dan pindai ulang; nilai secara privat catatan pihak pertama yang tersisa | Tidak ada pengabaian menyeluruh atau tambalan manual untuk pustaka minifikasi |
| Temuan audit dependensi, bukan klaim eksploitasi | Graf npm kuis | Audit awal: 41 temuan; graf terkunci baru: tidak ada temuan yang dilaporkan | Instalasi bersih, build, lint, pengujian terarah, dan pemeriksaan menyeluruh browser berhasil | #1102 |
| PENGUATAN RENDAH | Cakupan token alur kerja yang ada | Kunci/Build SLSA tidak memiliki cakupan minimum yang dinyatakan secara eksplisit | Job penguncian isu dibatasi pada penulisan isu; izin bawaan build dibuat hanya-baca; cakupan provenance yang ada dipertahankan | #1103 |
| KETEPATAN RENDAH / integritas | Keluaran alur kerja provenance | Langkah hash menghasilkan kunci yang berbeda dari yang digunakan konsumen keluaran job | Hubungkan `digests` kunci yang dihasilkan dan verifikasi hash file sebenarnya | #1103; subjek rilis sebenarnya masih memerlukan keputusan |
| Penguatan, tidak ada eksploitasi jarak jauh yang terbukti | Tutorial Flask lokal | Input/penyiapan/perilaku debug rentan; hanya pemuatan model lokal tepercaya yang teramati | Fitur dengan/rentang bernama dan pemeriksaan batas, kesalahan eksplisit, jalur model deterministik, serta startup non-debug | #1100 |
| Penerapan belum terkonfirmasi | Dependensi opsional khusus validasi | Rentang terbuka dari advisori lama menghasilkan tanda tambahan; sifat berbahaya versi yang lebih baru tidak terbukti | Tambahan dihapus tanpa menekan advisori; audit lingkungan yang dipulihkan menunjukkan nol; tindak lanjut privat dipertahankan | Tidak ada dependensi baru dari eksperimen itu yang ditambahkan oleh tinjauan ini |
| Belum diverifikasi | Tooling PDF root | Audit npm root gagal dengan "must provide string spec" baik melalui percobaan registry yang dikonfigurasi maupun secara langsung | Perbaiki/reproduksi audit/graf tooling secara terpisah; bukan hasil bersih | Tindak lanjut pemelihara |

Kelima alur kerja saat ini yang diperiksa sudah menggunakan referensi tindakan ber-SHA commit. Tidak ada `pull_request_target` penggunaan interpolasi langsung ekspresi peristiwa tak tepercaya ke dalam perintah shell yang terbukti dalam tinjauan sumber terbatas ini. Ini bukan jaminan menyeluruh atas perubahan alur kerja mendatang atau internal tindakan pihak ketiga.

Laporan lingkungan terisolasi terakhir `pip-audit` menunjukkan nol kerentanan yang diketahui **setelah penghapusan dependensi opsional khusus validasi**. Laporan ini tidak membuktikan bahwa eksekusi sebelumnya aman, memastikan provenance artefak, mengaudit semua kemungkinan instalasi peserta didik, atau menggantikan triase peringatan GitHub. Buat ulang lingkungan validasi sekali pakai sebelum pekerjaan lebih lanjut dengan dependensi tak tepercaya.

### Format ringkasan tinjauan keamanan

Pengamatan penguatan yang dikonfirmasi di bawah ini ber tingkat keparahan rendah; ini bukan kerentanan baru yang terbukti dapat dieksploitasi. Catatan yang hanya berasal dari pemindai tetap dipisahkan dari pengamatan tingkat sumber ini.

| # | Tingkat keparahan | File | Baris | Kerentanan | Keyakinan |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ RENDAH | `.github/workflows/lock.yml` | 10-11, cakupan diperbaiki | Cakupan token minimum tidak dinyatakan secara eksplisit; sudah diperbaiki | 10/10 untuk pengamatan konfigurasi |

Pemelihara memilih "Perbaiki semua masalah" selama tinjauan. Perbaikan dengan cakupan terbatas di atas telah diterapkan; penerapan pemindai yang belum terselesaikan, pembuatan ulang R, dan kualifikasi lingkungan tetap dinyatakan terbuka, bukan digambarkan sebagai kerentanan yang telah diperbaiki.

## 6. PR perbaikan yang dibuka

Setiap perbaikan menggunakan cabang terpisah/tema dan mempertahankan templat PR terjemahan lengkap repositori dengan konteks/Sumber kuis bahasa Inggris di bawah `quiz-app/src/assets/translations/en.json` bukan terjemahan root yang dibuat otomatis. Berkas sumber kuis non-Inggris tidak diedit.

Status di bawah adalah cuplikan langsung, bukan janji tentang status mendatang. Bukti lengkap dan batasan yang tersisa ada di badan setiap PR; laporan perlu diperbarui, bukan diam-diam menganggap setiap perubahan repositori berikutnya sebagai bagian dari tinjauan ini.

<!-- FIX_PR_TABLE -->

| PR | Tema | Status terkini | Validasi |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Pulihkan empat notebook pemula kosong yang valid | DIGABUNGKAN | Empat pemeriksaan cepat nbformat/tautan/nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Tautkan 26 pasangan kuis README bahasa Inggris | DIGABUNGKAN | 52 judul langsung/ID; daftar izin khusus konten yang tepat |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Kompatibilitas pandas/seaborn untuk clustering | DIGABUNGKAN | Dua solusi lengkap ditambah plot/invarian cluster |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Perbaiki tautan kuis lama di sumber R bahasa Inggris | DIGABUNGKAN | 14 file / 22 penggantian; 11 judul endpoint langsung |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Input prediksi Flask dan penyiapan lokal | DIGABUNGKAN | 10 pengujian regresi model aktual |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Kompatibilitas helper/time-series loader | DIGABUNGKAN | Lima helper, tiga pengujian terarah, tiga solusi lengkap |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Penyelarasan build/runtime/Vue kuis | DIGABUNGKAN | Instalasi bersih, audit, pengujian/lint/build dan pemeriksaan DOM menyeluruh |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Cakupan alur kerja dan keluaran provenance | DIGABUNGKAN | Pipeline hash Bash aktual dan invarian/pin YAML |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Ketepatan kuis bahasa Inggris pengantar | DIGABUNGKAN | Hanya empat string; integritas kuis/lint/build |

Pemeriksaan hasil utama:

- Empat berkas pemula berukuran nol byte menjadi notebook format-4 kosong yang valid. Keempatnya lulus pemeriksaan cepat nbformat dan nbconvert; tidak ada solusi lengkap atau dataset eksternal yang disalin ke latihan.
- Semua 52 endpoint kuis README bahasa Inggris yang dinilai mengembalikan HTTP 200 **dan H1 kuis yang diharapkan**, bukan sekadar fallback SPA. Tindak lanjut sumber R memperbaiki 22 penggantian di 14 file dan memeriksa semua 11 judul endpoint unik; tindak lanjut itu tidak mengklaim telah menjalankan R.
- Kedua solusi clustering berhasil dieksekusi setelah perbaikan korelasi numerik, seaborn modern, dan tipe sel. Sepuluh nilai elbow yang tidak meningkat dan penetapan lengkap tiga cluster telah diperiksa.
- Kelima helper pemuat time-series/mempertahankan nilai per jam dan invarian tensor secara tepat, termasuk beberapa horizon. Ketiga solusi lengkap berhasil; batas filter peringatan yang ada untuk nama fitur/dan kovarians/dicatat di #1101.
- Pemeriksaan DOM produksi kuis terakhir menyelesaikan semua 52 kuis bahasa Inggris, 156 klik jawaban benar, 52 pemeriksaan umpan balik jawaban salah, satu kuis di masing-masing dari tujuh lokal, reset rute, inisialisasi langsung lokal Prancis, fallback kunci lokal warisan, dan perenderan rute tidak dikenal. Deployment subdirektori juga merender konten Prancis dengan router/dan basis aset yang benar.
- Koreksi ketepatan kuis yang terdiri dari empat string dan dilakukan kemudian lulus pengujian integritas, lint, dan build. Pemeriksaan browser 52 kuis sebelumnya tidak boleh digambarkan seolah-olah dijalankan setelah perubahan redaksi berikutnya.

## 7. Keputusan dan tindak lanjut pemelihara manusia

Tinjauan ini tidak diam-diam menutup isu, menghapus cabang kontributor lain, mengubah atribusi kepengarangan/atau lisensi, maupun mengedit terjemahan yang dibuat otomatis secara manual. Hal-hal yang tersisa merupakan batasan validasi dan/kepemilikan yang nyata, bukan klaim bahwa prasyarat yang belum tersedia pasti merupakan cacat kode.

Kualifikasi berikutnya harus menggunakan satu revisi gabungan setelah perbaikan yang ditinjau diterapkan. Jangan menghitung total baru yang seluruhnya hijau dengan menjumlahkan hasil dari cabang, lingkungan, dataset, dan kebijakan eksekusi yang berbeda.

| Keputusan / pekerjaan | Hasil yang diwajibkan |
|---|---|
| Pemodelan klasifikasi | Tinjau #1069/#1070 secara bersamaan, buat ulang CSV sumber yang tidak seimbang, jalankan ulang Python dan R, lalu nilai metrik data uji terpisah |
| Semantik ARIMA | Tinjau #1072 setelah #1101; uji horizon 1/dan 3 serta plot; tutup alternatif target tambahan yang keliru hanya setelah ada kesepakatan |
| Migrasi reinforcement | Konsolidasikan #1087/#1082, periksa perenderan desktop, dokumentasikan performa pembelajaran yang nondeterministik; pertimbangkan #1088 secara terpisah |
| Latihan terjemahan | Pilih layanan opsional yang didukung/dependensi setelah tinjauan dependensi privat dan penanganan batas laju; konsolidasikan #1071/#1062 |
| Toolchain R | Sediakan R 4.x, paket CRAN, dan kernel Jupyter R; jalankan sembilan notebook R dan render semua sembilan sumber Rmd |
| HTML R yang dibuat | Buat ulang dan pindai ulang; simpan bukti penerapan pemindai secara privat |
| Dataset hotel | Dapatkan data sesuai ketentuannya, buat berkas hasil pemfilteran prasyarat, lalu jalankan semua tahap ulasan hotel |
| Tautan sumber daya/internal yang hilang | Tinjau #1048, terapkan #koreksi sebaris 1057, dan kurasi sumber daya eksternal yang tersisa dan tercantum di lampiran |
| Struktur penilaian | Putuskan apakah debugging dinilai; selaraskan 25 pelajaran bernomor + postscript dengan penyajian 26 penilaian; sinkronkan sumber kuis terlokalisasi secara sengaja |
| Rilis/Tooling PDF | Ganti subjek placeholder SLSA dengan artefak nyata atau hapus templat yang tidak digunakan; reproduksi/audit build PDF root sebelum menyatakan dukungannya |
| Kebijakan penggabungan | Pertahankan larangan saat ini, atau aktifkan penggabungan otomatis secara eksplisit melalui kebijakan normal repositori; jangan pernah melewatinya |
| Kelengkapan konten | Selesaikan tinjauan mandiri/grafik/prosa/ketersediaan Python-R; pemindaian penanda struktural dan eksekusi tidak mengesahkan setiap penjelasan |

### CI yang disarankan, belum diterapkan atau digabungkan

Usulkan PR terpisah/alur kerja kualifikasi mingguan di `pull_request` dan jadwal mingguan, dengan izin bawaan hanya-baca, tindakan yang dipin berdasarkan SHA, konkurensi terbatas/batas waktu dan bukti kegagalan yang diunggah. Alur ini sebaiknya menjalankan instalasi bersih kuis/pengujian/lint/build dan pemeriksaan aset yang dibuat, pemeriksaan tautan, solusi Python lengkap melalui nbconvert, serta notebook R/dan Rmd dalam job R 4.x yang dikonfigurasi.

Klasifikasikan placeholder notebook pemula secara terpisah dari solusi lengkap. Nyatakan secara eksplisit persyaratan dataset eksternal dan gunakan fixture cache yang diizinkan atau job khusus yang mendukung data; jangan pernah menghasilkan hasil hijau palsu dengan melewati sel kode yang gagal, menekan semua peringatan secara global, atau diam-diam menggunakan dataset lain. Jauhkan kredensial dan dataset berpagar dari eksekusi PR fork. Alur kerja payung ini hanya berupa usulan; #1103 mengedit dua alur kerja yang ada, bukan gerbang baru yang diusulkan ini.

## Lampiran bukti dan dependensi

Bukti yang dapat dibaca mesin disimpan dalam artefak sesi privat: inventaris dasar, semua 51 hasil notebook/waktu/log, hasil tautan yang diekstrak, hasil browser akhir, eksekusi PR kandidat, pemeriksaan hash alur kerja, versi dependensi/hasil usang dan ID tinjauan yang diposting. JSON peringatan keamanan mentah, catatan advisori privat, dan data korpus yang diunduh **tidak** disertakan dalam laporan ini.

Bagian yang dibuat di bawah hanya menampilkan bukti eksekusi/dependensi/dan tautan yang tidak sensitif. Pemeriksaan yang terhalang atau gagal sengaja tetap dicantumkan, bukan diganti dengan ringkasan yang seolah-olah berhasil.

<!-- GENERATED_EVIDENCE -->

### A. Inventaris dependensi dan keputusan versi

Impor Python di bawah dipetakan ke distribusi jika relevan. Pustaka standar dan modul lokal repositori dipisahkan; inventaris impor leksikal tidak dapat menemukan semua kemungkinan dependensi yang dimuat secara dinamis. Versi terinstal menjelaskan lingkungan tinjauan terisolasi, bukan berkas lock universal yang dikomit.

Inventaris [dependensi](../../REVIEW_DEPENDENCIES.json) yang dapat dibaca mesin/mencakup pemetaan impor per sumber (ke paket R, setiap entri dalam kedua berkas lock npm/tanpa kredensial registry)URL

| Impor root | Distribusi / versi terinstal | Berkas sumber |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | pustaka standar Python | 1 |
| `collections` | pustaka standar Python | 5 |
| `common` | modul lokal repositori | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | pustaka standar Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | pustaka standar Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | pustaka standar Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | pustaka standar Python | 2 |
| `random` | pustaka standar Python | 8 |
| `rlboard` | modul lokal repositori | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | pustaka standar Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | pustaka standar Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | pustaka standar Python | 4 |
| `zipfile` | pustaka standar Python | 4 |

Satu-satunya file persyaratan Python terlacak yang ditemukan dalam cakupan adalah `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, semuanya tanpa pin versi. Pelajaran lain mengandalkan instruksi/impor, bukan file lock bersama yang lengkap.

**Inventaris paket langsung R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Versi/dan status kedaluwarsa tidak diverifikasi tanpa R; paket transitif yang dipasang oleh meta-paket ini tidak dipatok secara terpisah di sini.

| manifest npm | Dependensi langsung | Rentang yang dideklarasikan |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

File lock root dan kuis sama-sama diinventarisasi. Manifest PDF root mendeklarasikan docsify-to-pdf 0.0.5; registri juga melaporkan 0.0.5 sebagai versi terbaru, yang tidak membuktikan bahwa grafik dependensi transitifnya atau eksekusi PDF-nya aman. Kegagalan auditnya belum terselesaikan.

| Dependensi kuis yang dilaporkan oleh npm outdated | Saat ini | Diinginkan | Terbaru di registri |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/compiler 3.6 RC dan Vue I18n 12 alpha tidak diadopsi. Router 5 dan ESLint 10 adalah kandidat peningkatan versi mayor tambahan, bukan ditingkatkan secara diam-diam atau dinyatakan telah diuji melalui validasi Router 4 / ESLint 9. Semua rentang yang dideklarasikan terpenuhi. Satu-satunya paket Python terpasang yang dilaporkan kedaluwarsa adalah mpmath 1.3.0 dibandingkan 1.4.1; SymPy yang terpasang mensyaratkan `mpmath>=1.1.0,<1.4`, sehingga peningkatan versi secara membabi buta akan melanggar batasan tersebut.

**Antarmuka yang dihentikan/dan dihapus yang direproduksi:** sklearn `multi_class`per jam pandas `H` dan `as_matrix`NumPy `np.float`bertipe campuran `corr`seaborn `FacetGrid(size=...)` dan posisi `lineplot`TextBlob `translate`serta kontrak reset Gym lama/step/render. Tidak ada `mean_squared_error(squared=...)` panggilan yang ditemukan dalam sumber deret waktu berbahasa Inggris yang diperiksa, sehingga tidak dilakukan penggantian spekulatif.

**Dependensi/CDN browser:** Docsify 4.13.1 teramati saat runtime. HTML cuisine merujuk ke ONNX Runtime Web 1.9.0. Aplikasi browser yang sebenarnya memuat runtime tersebut/dan model, menolak pilihan kosong, serta mengembalikan japanese untuk soy sauce, sesuai dengan inferensi ONNX native. Pemeriksaan smoke ini tidak membuktikan semua kombinasi, akurasi, integritas CDN, atau dukungan untuk versi browser mendatang.

### B. Catatan eksekusi notebook asli

Ini adalah hasil baseline asli, bukan total yang diperbarui setelah perbaikan independen. Durasi diukur per proses notebook, bukan waktu keseluruhan yang dijumlahkan.

| Notebook | Hasil baseline | Detik |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | gagal | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | terblokir-R-tidak-tersedia | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | lulus | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | lulus | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | terblokir-R-tidak-tersedia | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | lulus | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | lulus | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | terblokir-R-tidak-tersedia | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | lulus | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | lulus | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | terblokir-R-tidak-tersedia | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | lulus | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | gagal | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | lulus | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | lulus | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | terblokir-R-tidak-tersedia | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | lulus | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | lulus | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | terblokir-R-tidak-tersedia | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | gagal | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | lulus | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | terblokir-R-tidak-tersedia | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | lulus | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | lulus | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | lulus | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | lulus | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | terblokir-R-tidak-tersedia | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | gagal | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | lulus | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | terblokir-R-tidak-tersedia | - |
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

Sembilan sumber Rmd juga diinventarisasi, tetapi tidak dirender. Kesalahan mentah, peringatan, dan salinan yang dieksekusi tetap bersifat privat. Beberapa notebook asli menekan peringatan secara internal, sehingga penangkapan peringatan tidak menyeluruh. Pemberitahuan loop peristiwa Jupyter di/Windows dan peringatan model nonfatal tidak dikategorikan ulang sebagai remediasi penghentian penggunaan yang berhasil.

### C. Target eksternal yang mengembalikan 404/410 pada baseline

Status HTTP adalah cuplikan sesaat, bukan bukti penghentian permanen. URL ditampilkan sebagai kode agar lampiran bukti ini tidak menyajikan tujuan yang diketahui bermasalah sebagai tautan pembelajaran yang direkomendasikan. Sebelas target kuis R yang sudah dihentikan diganti pada #1099; target baseline lainnya masih memerlukan kurasi/dan validasi ulang.

| Status | Target asli |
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

Empat referensi internal yang hilang adalah dua path gambar notebook R regresi (`../images/slope.png`, `../images/calculation.png`) serta yang hilang `https://` pada URL janitor di notebook R dan Rmd. ##1048 mencakup ini dan path terkait dari pelajaran sebelumnya; masalah ini belum dianggap sudah digabungkan.

### D. Kelompok perintah yang dapat direproduksi dan batasannya

Skrip sesi yang dipertahankan mencatat argumen persis dan persiapan salinan sementara. Berikut ini adalah kelompok perintah, bukan klaim bahwa setiap pemanggilan opsional berhasil.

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

Perintah kuis di atas lulus pada graf baru; pengujian aset produksi lulus dua kali. Build yang didokumentasikan dengan `/ml-test/` build jalur dasar dan rute browser juga lulus. Harness proksi lama PR-1089 yang dibekukan bukan pengujian umum untuk Vite dan tidak dinyatakan lulus pada aplikasi baru.

Klasifikasi kandidat/Eksekusi pembelajaran penguatan menggunakan salinan sementara. Perintah instalasi dikecualikan agar tidak mengubah lingkungan validasi bersama; sel instalasi/impor campuran/tetap mempertahankan impor masing-masing. Loop pelatihan tidak dipersingkat. Kegagalan Gym awal akibat impor yang dilewati dan batas waktu Q-learning dengan anggaran singkat merupakan masalah anggaran harness yang telah diperbaiki; hasil akhir eksekusi penuh dicatat secara terpisah, bukan dihapus./karena masalah anggaran; hasil akhir eksekusi penuh dicatat secara terpisah, bukan dihapus.

Solusi sentimen kemudian lulus pada keenam sel setelah menyiapkan buku Project Gutenberg domain publik 1342 secara lokal dan memasang sumber daya NLTK `punkt_tab` tersebut. Fixture lokal itu tidak di-commit dan berbeda dari permintaan layanan penerjemahan eksternal yang berhasil, yang terkena pembatasan laju.

Audit npm di root gagal; render R/eksekusi kernel, build kontainer, solusi ulasan hotel lengkap, dan satu kali eksekusi ulang terpadu untuk seluruh konten setelah perbaikan masih belum selesai. Kekurangan tersebut membuat kita tidak dapat menyatakan bahwa semuanya sepenuhnya berhasil atau semua masalah keamanan telah diperbaiki.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->