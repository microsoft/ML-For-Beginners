# AGENTS.md

Arahan untuk ejen pengekodan yang bekerja dalam **Machine Learning for Beginners**. Untuk pengenalan kepada manusia, baca [README.md](README.md). Peraturan untuk manusia terdapat dalam [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) dan [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Fail terjemahan tidak boleh disentuh

`translations/`, `translated_images/` dan mana-mana folder bersarang bernama `translations` atau `translated_images` dijana secara automatik oleh Co-op Translator.

- Jangan sekali-kali mengedit, melint, melaksanakan, mengesahkan, menyemak pautan, menamakan semula, memindahkan atau memadam fail dalam laluan ini.
- Jangan terjemahkan kandungan secara manual. Edit sumber bahasa Inggeris sahaja; saluran paip terjemahan akan memprosesnya.
- Jangan sertakan laluan ini dalam mana-mana skrip, carian, penapis laluan aliran kerja atau laporan yang anda tambah.
- Minta agar fail terjemahan yang diedit secara manual digugurkan daripada permintaan tarik.
- Peraturan ini juga terpakai pada folder bersarang yang digunakan oleh aplikasi, termasuk `quiz-app/src/assets/translations/`. Jangan periksa atau jalankan arahan yang membaca fail dalam folder ini; anggap folder tersebut tidak tersedia dan laporkan jika hal ini menghalang pemeriksaan yang diminta.

## Gambaran keseluruhan projek

Kursus pembelajaran mesin klasik percuma selama 12 minggu dan 26 pelajaran untuk pemula. Setiap pelajaran menggunakan data sebenar daripada budaya di seluruh dunia, jadi kekalkan tema "mengembara ke seluruh dunia", susunan pelajaran dan nada yang mesra.

| Folder | Topik |
| --- | --- |
| `1-Introduction/` | Asas ML, sejarah, keadilan, teknik |
| `2-Regression/` | Regresi dengan Python dan R |
| `3-Web-App/` | Aplikasi Flask yang menyediakan model bersiri pickled |
| `4-Classification/` | Pengelas, serta aplikasi ONNX dalam `4-Applied/` |
| `5-Clustering/` | Pengelompokan |
| `6-NLP/` | Pemprosesan bahasa semula jadi |
| `7-TimeSeries/` | Peramalan dengan ARIMA dan SVR |
| `8-Reinforcement/` | Q-learning dan Gymnasium |
| `9-Real-World/` | Aplikasi dan AI yang bertanggungjawab |
| `quiz-app/` | Aplikasi kuiz Vue 3 dan Vite (52 kuiz) |
| `index.html` | Laman Docsify (tiada langkah binaan) |

Folder pelajaran biasanya mengandungi `README.md`, `notebook.ipynb`, `solution/` (buku nota Python dan `solution/R/*.rmd`), `assignment.md` dan `images/`. Kekalkan scikit-learn sebagai pustaka teras. Pembelajaran mendalam tergolong dalam AI-for-Beginners, bukan di sini.

## Arahan persediaan

Semak keluar sumber bahasa Inggeris sahaja (semakan keluar jarang, jalankan sekali selepas mengklon):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Persekitaran Python (Python 3.11 atau lebih baharu):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Persekitaran R (buka fail `.rmd` dalam RStudio atau VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Aplikasi kuiz (Node.js 22.12 atau lebih baharu). Di bawah pengecualian terjemahan, jangan mulakan aplikasi atau jalankan ujian kuiz/binaan: arahan ini memuatkan folder bersarang `quiz-app/src/assets/translations/` . CI memasang kebergantungan dan melint hanya fail sumber bukan terjemahan.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Laman Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Eksport PDF (Node.js 22 atau lebih baharu, serta Google Chrome atau Microsoft Edge). `export-pdf.mjs` menukarkan pelajaran yang disenaraikan dalam `docs/_sidebar.md` menjadi `pdf/readme.pdf`. Ia tidak pernah membaca, memautkan atau meminta folder terjemahan, dan pelayar hanya boleh memuatkan imej bahasa Inggeris setempat. HTML pelajaran dihuraikan dan dibersihkan daripada skrip serta kandungan aktif lain, dan halaman dipaparkan dengan JavaScript dilumpuhkan. Tetapkan `PDF_BROWSER_PATH` untuk menggunakan pelayar berasaskan Chromium yang lain. `pdf/readme.pdf` ialah salinan yang diterbitkan, jadi jangan komit PDF yang dijana semula bersama perubahan lain yang tidak berkaitan.

```bash
npm ci
npm run convert
```

Codespaces dan bekas dev: buka repositori dalam Codespace. `.devcontainer/` menyediakan Python dan Node. Jalankan arahan Python di atas setelah ia bermula.

## Arahan binaan dan ujian

Jalankan arahan yang sesuai dengan perubahan anda sebelum selesai. CI menggunakan arahan yang sama.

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

- **Pelajaran R:** pasang pakej daripada `r-packages.txt` dengan `pak`, kemudian jana satu menggunakan `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Pautan:** `lychee` menyemak Markdown bahasa Inggeris. Aliran kerja dalam `.github/workflows/validate-content.yml` menunjukkan argumen dan pengecualian yang tepat. Baiki atau gantikan pautan yang mati. Tambahkan URL yang tepat pada `.lycheeignore` hanya selepas mengesahkan bahawa halaman itu masih aktif tetapi menyekat penyemak automatik. Tetapkan sauh pada setiap pengecualian supaya halaman lain pada hos yang sama masih disemak.
- **Pengecualian buku nota:** `.github/scripts/run_notebooks.py` menyenaraikan contoh yang tidak boleh dijalankan tanpa pengawasan kerana merupakan titik permulaan atau memerlukan set data atau pakej luaran. Kegagalan dalam setiap blok buku nota yang dilaksanakan akan menyebabkan pengesahan gagal; buang pengecualian apabila prasyaratnya telah dipenuhi. Jadual `LONG_RUNNING` memberikan penyelesaian Gymnasium, yang mengambil masa kira-kira 5 hingga 7 minit untuk dilatih, masa tamat yang lebih panjang bagi setiap sel.

## Gaya kod dan konvensyen kandungan

- Tulis kod Python mengikut PEP 8 dengan nama yang jelas dan komen ringkas untuk langkah yang rumit.
- Gunakan API semasa: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` dan bukannya `append`, tugasan dan bukannya `inplace=True`, `gymnasium` dan bukannya `gym`, dan jangan gunakan alias NumPy yang telah dibuang seperti `np.float` atau `np.int`.
- Buku nota: kosongkan atau jalankan semula output supaya tiada satu pun mengandungi surihan tindanan atau amaran penyusutan. Tetapkan `random_state` untuk apa-apa yang bersifat rawak supaya hasilnya boleh diulang. Jangan sekali-kali menyimpan rahsia, token atau laluan peribadi.
- Penulisan: mesra pemula, ramah dan menggalakkan. Takrifkan setiap istilah apabila mula-mula digunakan, dan kembangkan kod daripada yang mudah kepada yang kompleks.
- Kekalkan struktur pelajaran: README, buku nota, penyelesaian, tugasan dan kuiz. Kekalkan nombor pelajaran, ID kuiz, nama set data dan pautan. Jika sesuatu perlu dinamakan semula, kemas kini setiap rujukan bahasa Inggeris.
- Kebolehcapaian: teks alt yang bermakna, teks pautan yang deskriptif (jangan sekali-kali gunakan "di sini"), dan aras tajuk mengikut turutan.
- Pastikan cebisan kod README sama tepat dengan kod buku nota atau penyelesaian yang diterangkannya.

## Kebergantungan dan keselamatan

- Pakej Python berada dalam `requirements.txt` (pelajar), `requirements-dev.txt` (penyelenggara), dan `requirements-onnx.txt` (kebergantungan ujian ringkas ONNX Runtime pilihan). Pelajaran Flask juga mempunyai `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Pakej Node berada dalam `package.json` (akar, untuk eksport PDF: `marked`, `parse5`, yang menghuraikan HTML pelajaran supaya kandungan aktif boleh dibuang, dan `playwright-core`, yang mengawal pelayar yang dipasang dan tidak memuat turun apa-apa) dan `quiz-app/package.json`, setiap satunya dengan `package-lock.json`. Fail kunci mesti menggunakan URL registri awam.
- Semak versi semasa di PyPI, npm dan nota keluaran projek pada masa pelaksanaan. Jangan bergantung pada versi yang diingati, dan catatkan sumber apabila anda mengubah had minimum atau versi yang ditetapkan.
- Naik taraf satu tema pada satu masa, jalankan arahan yang sepadan di atas, dan pastikan `npm audit` bebas daripada penemuan tahap tinggi dan kritikal.
- Jangan sekali-kali komit rahsia, kunci API, token atau URL peribadi.
- Aliran kerja menggunakan `permissions: contents: read` melainkan sesuatu tugas memerlukan lebih, dan tetapkan tindakan kepada SHA komit penuh berserta versi dalam komen.
- Dependabot membuka kemas kini mingguan berkumpulan untuk pip, npm, devcontainers, Docker dan GitHub Actions (`.github/dependabot.yml`). Gabungkan permintaan tarik Dependabot hanya apabila pemeriksaan lulus dan perubahannya ialah kemas kini minor atau tampalan. Tandakan kemas kini major untuk perhatian penyelenggara.
- Pickle tidak selamat untuk fail yang tidak dipercayai. Muatkan hanya model yang anda latih sendiri, dan kekalkan aplikasi web sebagai demo pembelajaran setempat.

## Arahan permintaan tarik

- Buat cabang daripada `main` dengan nama ringkas seperti `fix/regression-lesson-3-typo`. Jangan sekali-kali paksa tolak ke `main` atau memintas perlindungan cabang.
- Format tajuk: `[Section] Brief description`, contohnya `[Regression] Fix typo in lesson 5`.
- Pastikan setiap permintaan tarik kecil dan tertumpu pada satu tema.
- Dalam perihalan, nyatakan perkara yang berubah dan sebabnya. Pautkan isu menggunakan `Fixes #123`. Berikan penghargaan kepada penyumbang yang hasil kerjanya anda gunakan.
- Sebelum membukanya: jalankan arahan yang berkaitan di atas, periksa sama ada pautan dan imej berfungsi, dan pastikan tiada laluan terjemahan yang berubah.
- Tandatangani Perjanjian Lesen Penyumbang Microsoft dan patuhi [Kod Tatakelakuan](CODE_OF_CONDUCT.md).
- Perubahan pada `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` dan `CONTRIBUTING.md` memerlukan semakan daripada penyelenggara manusia.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->