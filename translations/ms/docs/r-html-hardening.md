# Memperkemas HTML pelajaran R yang dijana

Fail yang disertakan dalam repositori `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
serta `lesson_12.html` membenamkan Bootstrap 3.3.5 dan jQuery UI 1.11.4 (pelajaran 1–2) atau
1.13.2 (pelajaran 4, 11–12). Ini ialah tampalan vendor setempat yang disasarkan, bukannya peningkatan pustaka huluan.
Notis lesen sedia ada dikekalkan.

Selepas memaparkan mana-mana `.Rmd` fail bersebelahan mereka dengan `rmarkdown::render`, jalankan
arahan ini dari akar repositori (Node.js 18 atau lebih baharu):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

Perintah ini memproses lima laluan eksplisit yang disenaraikan dalam skrip. Ia mengekalkan
pemutus baris, kandungan pelajaran, gaya, navigasi dan muatan sumber muat turun yang dibenamkan.
Penggunaan berulang tidak membuat sebarang perubahan. Ia mengesahkan setiap input sebelum
menulis, menolak kod Bootstrap yang tidak dijangka atau corak tampalan UI pendua yang/tiada,
dan gagal dengan kod keluar bukan sifar dan bukannya melangkau secara senyap berkas vendor yang berubah.
Apabila alat pemaparan mengubah berkas ini, semak kod baharunya sebelum mengemas kini
cap jari atau corak tampalan yang dijangka. Cap jari SHA-256 Bootstrap disemak
selepas CRLF dinormalkan kepada LF, supaya pemutus baris pemaparan dan checkout kedua-duanya diterima.

## Dasar tampalan setempat

- Tab UI melepaskan garis miring songsang **sebelum** tanda baca. Pengumpulan radio UI legasi
  membandingkan nama DOM secara literal dan bukannya menyisipkannya ke dalam pemilih,
  sambil mengekalkan skop borang dan tanpa borang sedia ada.
- Sasaran alert, carousel, collapse, dropdown, modal dan tab Bootstrap menggunakan
  carian yang hanya menggunakan pemilih dan bukannya pembinaan rentetan jQuery yang boleh memuatkan HTML.
  Tab masih menerima sasaran DOM/jQuery sedia ada.
- Petua alat/dan viewport popover serta sasaran affix menganggap rentetan sebagai pemilih sambil
  mengekalkan sasaran DOM, jQuery dan window lalai. Panggilan balik viewport masih dijalankan
  sekali dengan konteks dan argumen asal; hasil rentetan juga menggunakan carian yang hanya
  menggunakan pemilih.
- Peletakan UI legasi menganggap sasaran rentetan `of` sebagai pemilih, sepadan dengan versi UI terbaharu yang dibundel. Kedua-dua versi UI juga menggunakan carian yang hanya menggunakan pemilih untuk
  rentetan
  bekas sambil mengekalkan bekas elemen, window dan document. `within` Peletakan legasi menggunakan ofset sifar untuk bekas window dan
  document/bagi mengelakkan panggilan jQuery yang hanya sesuai untuk elemen
  pada objek tersebut. `offset()` sasaran.
- Tajuk petua alat dan tajuk popover/kandungannya ialah **teks sahaja**, termasuk nilai
  daripada atribut DOM atau panggilan balik, walaupun `html: true` atau `data-html="true"`
  dibekalkan. Markup dipaparkan secara literal. Pembinaan templat lalai Bootstrap untuk petua alat/dan popover
  dikekalkan; templat tersuai kekal sebagai kod yang dipercayai.

Ini ialah perubahan pertahanan berlapis untuk tujuh penemuan pepijat pelolosan tidak lengkap dan tiga puluh
penemuan keterukan tinggi berkaitan pengendalian DOM Bootstrap, serta dua belas penemuan keterukan sederhana berkaitan
viewport, affix dan peletakan legasi. Pengendalian bekas yang berkait rapat `within`
turut diperkukuh. Tiada laluan input yang dikawal penyerang telah
disahkan dalam halaman statik ini. Pengendalian UI moden yang sudah dilindungi `of` serta
navigasi lokasi yang hanya menggunakan fragmen tidak berubah; lapan amaran mereka nampaknya
positif palsu, bukannya alasan untuk membuang kod perlindungan. Lulus pemeriksaan ini
tidak membuktikan bahawa amaran CodeQL telah diselesaikan; jalankan semula CodeQL untuk mengesahkannya
secara berasingan. Tiada amaran yang diketepikan oleh perintah ini.

## Pengesahan

Ujian Node tanpa kebergantungan menyemak sintaks JavaScript sebaris sebenar, membandingkan kandungan bukan vendor dengan Git
dan menyemak penggunaan berulang serta penolakan input `HEAD`yang tidak dijangka.
Dengan Chrome atau Edge dipasang, ujian turut menjalankan **skrip vendor terbenam yang
sebenar** dalam Chromium tanpa kepala: rentetan berbahaya, nama radio
pemilih/literal, navigasi sasaran biasa, jadual kandungan terapung,
dasar teks petua alat dan/popover, panggilan balik viewport, pilihan affix, sasaran peletakan,
bekas/serta muatan nama fail sumber muat turun/.

Ujian mengesan pemasangan Chrome standard untuk Windows,/Edge, atau menggunakan laluan boleh laku yang
ditetapkan dalam `R_HTML_BROWSER`. Ujian pelayar dilangkau secara jelas jika tiada pemasangan ditemui;
langkauan bukan pengesahan pelayar. Harness pelayar dan profil terpencil
dicipta di bawah `.github\tests` dan dibuang selepas itu. Pelaksana ujian memerlukan laporan pelayar yang
lengkap dalam masa 40 saat dan hanya menamatkan proses yang menggunakan
profil terpencilnya, supaya proses pengendali ranap pelayar latar belakang/tidak dapat menyebabkan
ujian menunggu selama-lamanya. R, pemaparan R Markdown dan CodeQL tidak
dijalankan oleh suite ini.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->