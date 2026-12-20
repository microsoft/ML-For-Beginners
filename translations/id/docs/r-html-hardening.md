# Pengerasan HTML pelajaran R yang dihasilkan

Yang disertakan di repositori `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
dan `lesson_12.html` menyematkan Bootstrap 3.3.5 dan jQuery UI 1.11.4 (pelajaran 1–2) atau
1.13.2 (pelajaran 4, 11–12). Ini adalah patch vendor lokal yang terarah, bukan
peningkatan pustaka upstream. Pemberitahuan lisensi yang ada tetap dipertahankan.

Setelah merender salah satu `.Rmd` berkas yang berdekatan dengan `rmarkdown::render`, jalankan
perintah-perintah ini dari akar repositori (Node.js 18 atau lebih baru):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Perintah ini memproses lima jalur eksplisit yang tercantum dalam skrip. Perintah ini mempertahankan
akhir baris, konten pelajaran, gaya, navigasi, dan payload unduhan sumber yang disematkan.
Penerapan berulang tidak membuat perubahan apa pun. Perintah ini memvalidasi setiap masukan sebelum
menulis, menolak kode Bootstrap yang tidak terduga atau pola patch UI yang/duplikatnya hilang,
dan berakhir dengan kegagalan alih-alih diam-diam melewati bundel vendor yang berubah.
Saat alat rendering mengubah bundel ini, tinjau kode barunya sebelum memperbarui
hash atau pola patch yang diharapkan. Sidik jari SHA-256 Bootstrap diperiksa
setelah CRLF dinormalisasi menjadi LF, sehingga akhir baris saat rendering maupun checkout dapat digunakan.

## Kebijakan patch lokal

- Tab UI meng-escape garis miring terbalik **sebelum** tanda baca. Pengelompokan radio UI lama
  membandingkan nama DOM secara harfiah alih-alih menginterpolasikannya ke dalam selector,
  dengan tetap mempertahankan cakupan form dan tanpa form yang sudah ada.
- Target alert, carousel, collapse, dropdown, modal, dan tab Bootstrap menggunakan
  pencarian khusus selector, bukan konstruksi string jQuery yang dapat memuat HTML.
  Tab tetap menerima target DOM/jQuery yang sudah ada.
- Viewport tooltip/popover dan target affix memperlakukan string sebagai selector, sambil
  tetap mempertahankan target DOM, jQuery, dan window default. Callback viewport tetap dijalankan
  sekali dengan konteks dan argumen asli; hasil berupa string juga menggunakan pencarian
  khusus selector.
- Penentuan posisi UI lama memperlakukan target berupa string `of` sebagai selector, sesuai dengan versi UI yang
  lebih baru dan disertakan dalam bundel. Kedua versi UI juga menggunakan pencarian khusus selector untuk
  string `within` container, dengan tetap mendukung container berupa elemen, window, dan document.
  Penentuan posisi lama menggunakan offset nol untuk container window/dan document,
  sehingga menghindari pemanggilan jQuery khusus elemen `offset()` pada objek tersebut.
- Judul tooltip dan judul popover/serta kontennya bersifat **teks saja**, termasuk nilai
  dari atribut DOM atau callback, bahkan saat `html: true` atau `data-html="true"`
  disediakan. Markup ditampilkan secara harfiah. Konstruksi template default tooltip Bootstrap/dan popover
  tetap dipertahankan; template kustom tetap dianggap sebagai kode tepercaya.

Ini adalah perubahan defense-in-depth untuk tujuh temuan terkait escaping yang tidak lengkap dan tiga puluh
temuan berkeparahan tinggi terkait penanganan DOM Bootstrap, ditambah dua belas temuan berkeparahan sedang terkait
viewport, affix, dan penentuan posisi lama. Penanganan container yang sangat terkait `within`
juga diperkeras. Tidak ada jalur masukan yang dikendalikan penyerang yang telah
dikonfirmasi pada halaman statis ini. Penanganan UI modern yang sudah dilindungi `of` serta
navigasi lokasi yang hanya menggunakan fragmen tidak berubah; delapan peringatannya tampaknya
merupakan positif palsu, bukan alasan untuk menghapus kode pelindung. Lolos dari pemeriksaan ini
tidak membuktikan bahwa peringatan CodeQL telah diselesaikan; jalankan ulang CodeQL untuk mengonfirmasinya
secara terpisah. Tidak ada peringatan yang diabaikan oleh perintah ini.

## Validasi

Pengujian Node tanpa dependensi memeriksa sintaks JavaScript sebaris yang sebenarnya dan membandingkan
konten non-vendor dengan Git `HEAD`, serta memeriksa penerapan berulang dan penolakan terhadap
masukan tak terduga. Jika Chrome atau Edge terpasang, pengujian juga menjalankan skrip vendor **tertanam
yang sebenarnya** di Chromium headless: string berbahaya, nama radio
selector/harfiah, navigasi target biasa, daftar isi mengambang, kebijakan teks
tooltip/popover, callback viewport, opsi affix, target
penentuan posisi/container, dan/payload nama file unduhan sumber.

Pengujian menemukan instalasi Chrome standar di Windows/dan Edge, atau menggunakan jalur executable
di `R_HTML_BROWSER`. Pengujian browser secara eksplisit dilewati jika tidak ada yang ditemukan;
melewati pengujian bukan berarti validasi browser telah dilakukan. Harness browser dan profil terisolasi
dibuat di dalam `.github\tests` dan dihapus sesudahnya. Runner mengharuskan laporan browser selesai dalam 40 detik dan hanya menghentikan proses yang menggunakan
profil terisolasinya, sehingga proses latar belakang browser
yang menangani kerusakan/tidak dapat membuat pengujian menunggu tanpa batas waktu. R, rendering R Markdown, dan CodeQL tidak
dijalankan oleh rangkaian pengujian ini.
dipanggil oleh rangkaian ini.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->