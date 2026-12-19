# Pengantar pembelajaran penguatan

Pembelajaran penguatan, atau RL, dianggap sebagai salah satu paradigma dasar pembelajaran mesin, bersama pembelajaran terawasi dan pembelajaran tanpa pengawasan. RL berkaitan dengan pengambilan keputusan: mengambil keputusan yang tepat atau setidaknya belajar dari keputusan tersebut.

Bayangkan Anda memiliki lingkungan simulasi seperti pasar saham. Apa yang terjadi jika Anda menerapkan peraturan tertentu? Apakah dampaknya positif atau negatif? Jika terjadi sesuatu yang negatif, Anda perlu mengambil _penguatan negatif_, belajar darinya dan mengubah arah. Jika hasilnya positif, Anda perlu mengembangkan _penguatan positif_.

![peter and the wolf](../../../translated_images/id/peter.779730f9ba3a8a8d.webp)

> Peter dan teman-temannya harus melarikan diri dari serigala yang lapar! Gambar oleh [Jen Looper](https://twitter.com/jenlooper)

## Topik regional: Peter dan Serigala (Rusia)

[Peter dan Serigala](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) adalah dongeng musikal yang ditulis oleh komponis Rusia [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Kisah ini menceritakan Peter, seorang pionir muda yang dengan berani keluar dari rumahnya menuju lapangan terbuka di hutan untuk mengejar serigala. Di bagian ini, kita akan melatih algoritma pembelajaran mesin yang akan membantu Peter:

- **Menjelajahi** daerah sekitarnya dan membuat peta navigasi yang optimal
- **Belajar** menggunakan papan luncur dan menjaga keseimbangan di atasnya agar dapat bergerak lebih cepat.

[![Peter dan Serigala](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Klik gambar di atas untuk mendengarkan Peter dan Serigala karya Prokofiev

## Pembelajaran penguatan

Pada bagian sebelumnya, Anda telah melihat dua contoh masalah pembelajaran mesin:

- **Terawasi**, yaitu ketika kita memiliki kumpulan data yang memberikan contoh solusi untuk masalah yang ingin kita selesaikan. [Klasifikasi](../4-Classification/README.md) dan [regresi](../2-Regression/README.md) adalah tugas pembelajaran terawasi.
- **Tanpa pengawasan**, yaitu ketika kita tidak memiliki data pelatihan berlabel. Contoh utama pembelajaran tanpa pengawasan adalah [Pengelompokan](../5-Clustering/README.md).

Di bagian ini, kita akan memperkenalkan jenis masalah pembelajaran baru yang tidak memerlukan data pelatihan berlabel. Ada beberapa jenis masalah seperti ini:

- **[Pembelajaran semi-terawasi](https://wikipedia.org/wiki/Semi-supervised_learning)**, yaitu ketika kita memiliki banyak data tanpa label yang dapat digunakan untuk melakukan prapelatihan model.
- **[Pembelajaran penguatan](https://wikipedia.org/wiki/Reinforcement_learning)**, yaitu ketika agen belajar cara berperilaku dengan melakukan eksperimen dalam suatu lingkungan simulasi.

### Contoh - permainan komputer

Misalkan Anda ingin mengajari komputer memainkan permainan, seperti catur atau [Super Mario](https://wikipedia.org/wiki/Super_Mario). Agar komputer dapat memainkan suatu permainan, kita perlu membuatnya memprediksi langkah yang harus diambil pada setiap keadaan permainan. Sekilas, ini mungkin tampak seperti masalah klasifikasi, tetapi sebenarnya tidak, karena kita tidak memiliki kumpulan data berisi keadaan dan tindakan yang sesuai. Kita mungkin memiliki beberapa data, seperti rekaman pertandingan catur yang sudah ada atau rekaman pemain yang memainkan Super Mario, tetapi kemungkinan besar data tersebut tidak mencakup cukup banyak keadaan yang mungkin terjadi.

Alih-alih mencari data permainan yang sudah ada, **Pembelajaran Penguatan** (RL) didasarkan pada gagasan untuk *membuat komputer bermain* berkali-kali dan mengamati hasilnya. Jadi, untuk menerapkan Pembelajaran Penguatan, kita memerlukan dua hal:

- **Lingkungan** dan **simulator** yang memungkinkan kita memainkan permainan berkali-kali. Simulator ini akan menetapkan semua aturan permainan serta keadaan dan tindakan yang mungkin dilakukan.

- **Fungsi imbalan**, yang akan memberi tahu kita seberapa baik kinerja kita pada setiap langkah atau permainan.

Perbedaan utama antara jenis pembelajaran mesin lainnya dan RL adalah bahwa dalam RL, biasanya kita tidak tahu apakah kita menang atau kalah sampai permainan berakhir. Jadi, kita tidak dapat mengatakan apakah suatu langkah tertentu saja baik atau tidak; kita hanya menerima imbalan di akhir permainan. Tujuan kita adalah merancang algoritma yang memungkinkan kita melatih model dalam kondisi yang tidak pasti. Kita akan mempelajari salah satu algoritma RL yang disebut **Q-learning**.

## Pelajaran

1. [Pengantar pembelajaran penguatan dan Q-Learning](1-QLearning/README.md)
2. [Menggunakan lingkungan simulasi Gymnasium](2-Gym/README.md)

## Kredit

"Pengantar Pembelajaran Penguatan" ditulis dengan ♥️ oleh [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->