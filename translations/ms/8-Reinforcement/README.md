# Pengenalan kepada pembelajaran pengukuhan

Pembelajaran pengukuhan, RL, dianggap sebagai salah satu paradigma asas pembelajaran mesin, selain pembelajaran terselia dan pembelajaran tanpa seliaan. RL berkaitan dengan keputusan: membuat keputusan yang tepat atau sekurang-kurangnya belajar daripadanya.

Bayangkan anda mempunyai persekitaran simulasi seperti pasaran saham. Apakah yang berlaku jika anda mengenakan peraturan tertentu? Adakah kesannya positif atau negatif? Jika sesuatu yang negatif berlaku, anda perlu menganggapnya sebagai _pengukuhan negatif_, dan belajar daripadanya, lalu mengubah haluan. Jika hasilnya positif, anda perlu membina berdasarkan _pengukuhan positif_.

![Peter dan Serigala](../../../translated_images/ms/peter.779730f9ba3a8a8d.webp)

> Peter dan rakan-rakannya perlu melarikan diri daripada serigala yang kelaparan! Imej oleh [Jen Looper](https://twitter.com/jenlooper)

## Topik serantau: Peter dan Serigala (Rusia)

[Peter dan Serigala](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) ialah cerita dongeng muzikal yang ditulis oleh komposer Rusia [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Kisah ini mengisahkan Peter, seorang perintis muda yang berani keluar dari rumahnya menuju ke kawasan lapang di hutan untuk memburu serigala itu. Dalam bahagian ini, kita akan melatih algoritma pembelajaran mesin yang akan membantu Peter:

- **Meneroka** kawasan sekitar dan membina peta navigasi yang optimum
- **Belajar** menggunakan papan selaju dan mengimbanginya supaya dapat bergerak dengan lebih pantas.

[![Peter dan Serigala](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Klik imej di atas untuk mendengar Peter dan Serigala karya Prokofiev

## Pembelajaran pengukuhan

Dalam bahagian sebelumnya, anda telah melihat dua contoh masalah pembelajaran mesin:

- **Terselia**, iaitu kita mempunyai set data yang mencadangkan penyelesaian contoh kepada masalah yang ingin kita selesaikan. [Pengelasan](../4-Classification/README.md) dan [regresi](../2-Regression/README.md) ialah tugas pembelajaran terselia.
- **Tanpa seliaan**, iaitu kita tidak mempunyai data latihan berlabel. Contoh utama pembelajaran tanpa seliaan ialah [Pengelompokan](../5-Clustering/README.md).

Dalam bahagian ini, kita akan memperkenalkan jenis masalah pembelajaran baharu yang tidak memerlukan data latihan berlabel. Terdapat beberapa jenis masalah sedemikian:

- **[Pembelajaran separa terselia](https://wikipedia.org/wiki/Semi-supervised_learning)**, iaitu kita mempunyai banyak data tidak berlabel yang boleh digunakan untuk melatih awal model.
- **[Pembelajaran pengukuhan](https://wikipedia.org/wiki/Reinforcement_learning)**, iaitu ejen belajar cara berkelakuan dengan menjalankan eksperimen dalam persekitaran simulasi.

### Contoh - permainan komputer

Katakan anda mahu mengajar komputer bermain permainan seperti catur atau [Super Mario](https://wikipedia.org/wiki/Super_Mario). Untuk komputer bermain permainan, kita perlu komputer meramalkan langkah yang perlu dibuat dalam setiap keadaan permainan. Walaupun hal ini mungkin kelihatan seperti masalah pengelasan, sebenarnya tidak begitu, kerana kita tidak mempunyai set data yang mengandungi keadaan dan tindakan yang sepadan. Walaupun kita mungkin mempunyai data seperti perlawanan catur sedia ada atau rakaman pemain bermain Super Mario, kemungkinan besar data itu tidak merangkumi bilangan keadaan yang mungkin dengan secukupnya.

Daripada mencari data permainan sedia ada, **Pembelajaran Pengukuhan** (RL) berasaskan idea untuk *membiarkan komputer bermain* berulang kali dan memerhatikan hasilnya. Oleh itu, untuk menggunakan Pembelajaran Pengukuhan, kita memerlukan dua perkara:

- **Persekitaran** dan **simulator** yang membolehkan kita bermain permainan berulang kali. Simulator ini akan mentakrifkan semua peraturan permainan serta keadaan dan tindakan yang mungkin.

- **Fungsi ganjaran**, yang akan memberitahu kita sejauh mana prestasi kita pada setiap langkah atau permainan.

Perbezaan utama antara jenis pembelajaran mesin yang lain dengan RL ialah dalam RL, kita biasanya tidak tahu sama ada kita menang atau kalah sehingga permainan tamat. Oleh itu, kita tidak dapat menentukan sama ada sesuatu langkah itu baik atau tidak dengan sendirinya — kita hanya menerima ganjaran pada akhir permainan. Matlamat kita pula adalah untuk mereka bentuk algoritma yang membolehkan kita melatih model dalam keadaan yang tidak menentu. Kita akan mempelajari satu algoritma RL yang dipanggil **Q-learning**.

## Pelajaran

1. [Pengenalan kepada pembelajaran pengukuhan dan Q-Learning](1-QLearning/README.md)
2. [Menggunakan persekitaran simulasi Gymnasium](2-Gym/README.md)

## Penghargaan

"Pengenalan kepada Pembelajaran Pengukuhan" ditulis dengan ♥️ oleh [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->