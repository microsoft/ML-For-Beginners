# AGENTS.md

Petunjuk bagi agen pemrograman yang bekerja di **Machine Learning for Beginners**. Untuk pengantar bagi manusia, baca [README.md](README.md)Aturan bagi kontributor ada di [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) dan [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Jangan mengubah terjemahan

`translations/`, `translated_images/` dan folder bersarang apa pun yang bernama `translations` atau `translated_images` dibuat secara otomatis oleh Co-op Translator.

- Jangan pernah mengedit, menjalankan lint, mengeksekusi, memvalidasi, memeriksa tautan, mengganti nama, memindahkan, atau menghapus file di jalur ini.
- Jangan menerjemahkan konten secara manual. Edit hanya sumber berbahasa Inggris; alur penerjemahan akan mengambilnya.
- Jangan sertakan jalur ini dalam skrip, pencarian, filter jalur alur kerja, atau laporan apa pun yang Anda tambahkan.
- Pull request yang mengedit file terjemahan secara manual harus diminta untuk menghapus perubahan tersebut.
- Aturan ini juga berlaku untuk folder bersarang yang digunakan oleh aplikasi, termasuk `quiz-app/src/assets/translations/`. Jangan memeriksa atau menjalankan perintah yang membaca file di folder-folder ini; anggap folder tersebut tidak tersedia dan laporkan jika hal ini menghalangi pemeriksaan yang diminta.

## Ikhtisar proyek

Kursus pembelajaran mesin klasik gratis selama 12 minggu dengan 26 pelajaran untuk pemula. Setiap pelajaran menggunakan data nyata dari berbagai budaya di seluruh dunia, jadi pertahankan tema "berkeliling dunia", urutan pelajaran, dan nada yang ramah.

| Folder | Topik |
| --- | --- |
| `1-Introduction/` | Dasar-dasar ML, sejarah, keadilan, teknik |
| `2-Regression/` | Regresi dengan Python dan R |
| `3-Web-App/` | Aplikasi Flask yang menyajikan model yang diserialisasi dengan pickle |
| `4-Classification/` | Pengklasifikasi, serta aplikasi ONNX di `4-Applied/` |
| `5-Clustering/` | Pengelompokan |
| `6-NLP/` | Pemrosesan bahasa alami |
| `7-TimeSeries/` | Peramalan dengan ARIMA dan SVR |
| `8-Reinforcement/` | Q-learning dan Gymnasium |
| `9-Real-World/` | Aplikasi dan AI yang bertanggung jawab |
| `quiz-app/` | Aplikasi kuis Vue 3 dan Vite (52 kuis) |
| `index.html` | Situs Docsify (tanpa langkah build) |

Folder pelajaran biasanya berisi `README.md`, `notebook.ipynb`, `solution/` (notebook Python dan `solution/R/*.rmd`), `assignment.md` dan `images/`. Jadikan scikit-learn sebagai pustaka inti. Pembelajaran mendalam termasuk dalam AI-for-Beginners, bukan di sini.

## Perintah penyiapan

Ambil hanya sumber berbahasa Inggris (sparse checkout, jalankan sekali setelah mengkloning):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Lingkungan Python (Python 3.11 atau yang lebih baru):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Lingkungan R (buka file `.rmd` di RStudio atau VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Aplikasi kuis (Node.js 22.12 atau yang lebih baru). Karena terjemahan dikecualikan, jangan mulai aplikasi atau menjalankan pengujian kuis/build: pengujian tersebut memuat folder bersarang `quiz-app/src/assets/translations/` . CI memasang dependensi dan menjalankan lint hanya pada file sumber yang bukan terjemahan.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Situs Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Ekspor PDF (Node.js 22 atau yang lebih baru, serta Google Chrome atau Microsoft Edge). `export-pdf.mjs` mengubah pelajaran yang tercantum di `docs/_sidebar.md` menjadi `pdf/readme.pdf`. Proses ini tidak pernah membaca, menautkan, atau meminta folder terjemahan, dan browser hanya boleh memuat gambar bahasa Inggris lokal. HTML pelajaran diurai dan dibersihkan dari skrip serta konten aktif lainnya, lalu halaman dirender dengan JavaScript dinonaktifkan. Atur `PDF_BROWSER_PATH` untuk menggunakan browser berbasis Chromium lainnya. `pdf/readme.pdf` adalah salinan yang dipublikasikan, jadi jangan commit PDF yang dibuat ulang dengan perubahan lain yang tidak terkait.

```bash
npm ci
npm run convert
```

Codespaces dan kontainer pengembangan: buka repositori di Codespace. `.devcontainer/` menyediakan Python dan Node. Jalankan perintah Python di atas setelah dimulai.

## Perintah build dan pengujian

Jalankan perintah yang sesuai dengan perubahan Anda sebelum selesai. CI menggunakan perintah yang sama.

```bash
# Run every English notebook and check stored outputs
python .github/scripts/run_notebooks.py --timeout 300
# Fast check of stored outputs only (no execution)
python .github/scripts/run_notebooks.py --check-only

# Flask app: trains the model, then tests the home page and a prediction
python -m unittest discover -s 3-Web-App/1-Web-App/solution/web-app -p test_app.py -v

# ONNX app: model loads and makes one prediction
python -m pip install -r requirements-onnx.txt
python .github/scripts/smoke_onnx.py

# Quiz-app source lint only; do not run tests/build because they load excluded locale data
cd quiz-app && npm ci && npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'

# PDF export: sidebar order, link and image rewriting, and translation exclusions (run from the root)
npm ci && node --test .github/tests/pdf-export.test.mjs
```

- **Pelajaran R:** pasang paket dari `r-packages.txt` dengan `pak`, lalu render satu pelajaran menggunakan `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Tautan:** `lychee` memeriksa Markdown berbahasa Inggris. Alur kerja di `.github/workflows/validate-content.yml` menampilkan argumen dan pengecualian secara persis. Perbaiki atau ganti tautan yang mati. Tambahkan URL persis ke `.lycheeignore` hanya setelah memastikan halamannya aktif tetapi memblokir pemeriksa otomatis. Tambatkan setiap pengecualian agar halaman lain pada host yang sama tetap diperiksa.
- **Pengecualian notebook:** `.github/scripts/run_notebooks.py` mencantumkan contoh yang tidak dapat dijalankan tanpa pengawasan karena merupakan titik awal atau memerlukan set data atau paket eksternal. Kegagalan pada setiap blok notebook yang dieksekusi akan menggagalkan validasi; hapus pengecualian jika prasyaratnya sudah terpenuhi. Tabelnya `LONG_RUNNING` memberikan solusi Gymnasium, yang memerlukan sekitar 5 hingga 7 menit untuk pelatihan, batas waktu per sel yang lebih lama.

## Gaya kode dan konvensi konten

- Tulis kode Python sesuai PEP 8, gunakan nama yang jelas dan komentar singkat untuk langkah yang rumit.
- Gunakan API terkini: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` alih-alih `append`, penugasan alih-alih `inplace=True`, `gymnasium` alih-alih `gym`, dan jangan gunakan alias NumPy yang sudah dihapus seperti `np.float` atau `np.int`.
- Notebook: hapus atau jalankan ulang output agar tidak ada yang berisi traceback atau peringatan penghentian. Tetapkan `random_state` untuk semua hal yang bersifat acak agar hasilnya dapat diulang. Jangan pernah menyimpan rahasia, token, atau jalur pribadi.
- Penulisan: ramah bagi pemula, hangat, dan menyemangati. Jelaskan setiap istilah saat pertama kali muncul, dan kembangkan kode dari yang sederhana ke yang kompleks.
- Pertahankan struktur pelajaran: README, notebook, solusi, tugas, dan kuis. Pertahankan nomor pelajaran, ID kuis, nama set data, dan tautan. Jika harus mengganti nama sesuatu, perbarui semua referensi berbahasa Inggris.
- Aksesibilitas: teks alt yang bermakna, teks tautan yang deskriptif (jangan pernah "di sini"), dan tingkat judul yang berurutan.
- Pastikan cuplikan kode README sama persis dengan kode notebook atau solusi yang dijelaskannya.

## Dependensi dan keamanan

- Paket Python berada di `requirements.txt` (peserta didik), `requirements-dev.txt` (pengelola), dan `requirements-onnx.txt` (dependensi opsional ONNX Runtime untuk uji asap). Pelajaran Flask juga memiliki `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Paket Node berada di `package.json` (root, untuk ekspor PDF: `marked`, `parse5`, yang mengurai HTML pelajaran agar konten aktif dapat dihapus, dan `playwright-core`, yang mengendalikan browser terpasang dan tidak mengunduh apa pun) dan `quiz-app/package.json`, masing-masing dengan sebuah `package-lock.json`. File lock harus menggunakan URL registri publik.
- Cari versi terkini di PyPI, npm, dan catatan rilis proyek saat itu. Jangan mengandalkan versi yang diingat, dan catat sumbernya saat Anda mengubah batas versi minimum atau versi yang dipatok.
- Perbarui satu kelompok dependensi setiap kali, jalankan perintah yang sesuai di atas, dan pastikan `npm audit` tidak memiliki temuan berkeparahan tinggi maupun kritis.
- Jangan pernah melakukan commit rahasia, kunci API, token, atau URL pribadi.
- Alur kerja menggunakan `permissions: contents: read` kecuali jika suatu tugas memerlukan lebih banyak, dan patok action ke SHA commit lengkap dengan versinya di dalam komentar.
- Dependabot membuka pembaruan mingguan yang dikelompokkan untuk pip, npm, devcontainers, Docker, dan GitHub Actions (`.github/dependabot.yml`). Gabungkan pull request Dependabot hanya jika pemeriksaan lolos dan perubahannya adalah pembaruan minor atau patch. Tandai pembaruan mayor untuk pengelola.
- Pickle tidak aman untuk file yang tidak tepercaya. Muat hanya model yang Anda latih sendiri, dan gunakan aplikasi web sebagai demo pembelajaran lokal.

## Petunjuk pull request

- Buat cabang dari `main` dengan nama singkat seperti `fix/regression-lesson-3-typo`. Jangan pernah melakukan force-push ke `main` atau melewati perlindungan cabang.
- Format judul: `[Section] Brief description`, misalnya `[Regression] Fix typo in lesson 5`.
- Jaga agar setiap pull request tetap kecil dan berfokus pada satu hal.
- Dalam deskripsi, jelaskan apa yang berubah dan alasannya. Tautkan isu menggunakan `Fixes #123`. Beri kredit kepada kontributor yang karyanya Anda gunakan.
- Sebelum membukanya: jalankan perintah yang relevan di atas, periksa apakah tautan dan gambar berfungsi, dan pastikan tidak ada jalur terjemahan yang berubah.
- Tandatangani Contributor License Agreement Microsoft dan patuhi [Kode Etik](CODE_OF_CONDUCT.md).
- Perubahan pada `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` dan `CONTRIBUTING.md` harus ditinjau oleh pengelola manusia.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->