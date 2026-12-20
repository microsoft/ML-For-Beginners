# Membangun aplikasi web untuk menggunakan model ML Anda

Di bagian kurikulum ini, Anda akan diperkenalkan pada topik ML terapan: cara menyimpan model Scikit-learn Anda sebagai file yang dapat digunakan untuk membuat prediksi dalam aplikasi web. Setelah model disimpan, Anda akan belajar menggunakannya di aplikasi web yang dibuat dengan Flask. Pertama, Anda akan membuat model menggunakan data tentang penampakan UFO! Kemudian, Anda akan membuat aplikasi web yang memungkinkan Anda memasukkan jumlah detik, nilai lintang, dan nilai bujur untuk memprediksi negara mana yang melaporkan penampakan UFO.

![Tempat Parkir UFO](../../../translated_images/id/ufo.9e787f5161da9d4d.webp)

Foto oleh <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> di <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Pelajaran

1. [Membangun Aplikasi Web](1-Web-App/README.md)

## Kredit

“Build a Web App” ditulis dengan ♥️ oleh [Jen Looper](https://twitter.com/jenlooper).

♥️ Kuis ditulis oleh Rohan Raj.

Kumpulan data ini berisi laporan penampakan UFO yang disampaikan ke National UFO Reporting Center (NUFORC). Awalnya diterbitkan di [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (salinan arsip), dan repositori ini menyertakannya sebagai [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Arsitektur aplikasi web ini sebagian terinspirasi oleh karya [Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->