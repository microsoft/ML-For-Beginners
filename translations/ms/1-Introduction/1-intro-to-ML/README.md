# Pengenalan kepada pembelajaran mesin

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![ML untuk pemula - Pengenalan kepada Pembelajaran Mesin untuk Pemula](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Klik imej di atas untuk menonton video ringkas yang menerangkan pelajaran ini.

Selamat datang ke kursus pembelajaran mesin klasik untuk pemula ini! Sama ada anda benar-benar baharu dalam topik ini atau pengamal ML berpengalaman yang ingin mengulang kaji sesuatu bidang, kami gembira anda menyertai kami! Kami ingin menyediakan titik permulaan yang mesra untuk pengajian ML anda dan sedia menilai, membalas serta memasukkan [maklum balas anda](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Pengenalan kepada ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Klik imej di atas untuk menonton video: John Guttag dari MIT memperkenalkan pembelajaran mesin

---
## Bermula dengan pembelajaran mesin

Sebelum memulakan kurikulum ini, anda perlu menyediakan komputer anda supaya boleh menjalankan buku nota secara setempat.

- **Konfigurasikan komputer anda dengan video ini**. Gunakan pautan berikut untuk mempelajari [cara memasang Python](https://youtu.be/CXZYvNRIAKM) pada sistem anda dan [menyediakan penyunting teks](https://youtu.be/EU8eayHWoZg) untuk pembangunan.
- **Pelajari Python**. Anda juga disyorkan supaya mempunyai pemahaman asas tentang [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), iaitu bahasa pengaturcaraan yang berguna untuk saintis data dan digunakan dalam kursus ini.
- **Pelajari Node.js dan JavaScript**. Kami juga menggunakan JavaScript beberapa kali dalam kursus ini semasa membina aplikasi web, jadi anda perlu memasang [node](https://nodejs.org) dan [npm](https://www.npmjs.com/) , serta menyediakan [Visual Studio Code](https://code.visualstudio.com/) untuk pembangunan menggunakan Python dan JavaScript.
- **Buat akaun GitHub**. Memandangkan anda menemui kami di [GitHub](https://github.com), anda mungkin sudah mempunyai akaun, tetapi jika belum, buat akaun dan kemudian fork kurikulum ini untuk kegunaan anda sendiri. (Anda juga boleh memberikan kami bintang 😊)
- **Terokai Scikit-learn**. Biasakan diri dengan [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), satu set pustaka ML yang dirujuk dalam pelajaran ini.

---
## Apakah pembelajaran mesin?

Istilah 'pembelajaran mesin' ialah antara istilah paling popular dan kerap digunakan pada masa kini. Besar kemungkinan anda pernah mendengar istilah ini sekurang-kurangnya sekali jika anda mempunyai sedikit pengetahuan tentang teknologi, tanpa mengira bidang pekerjaan anda. Namun begitu, mekanisme pembelajaran mesin masih menjadi misteri bagi kebanyakan orang. Bagi pemula dalam pembelajaran mesin, subjek ini kadangkala terasa membebankan. Oleh itu, penting untuk memahami maksud sebenar pembelajaran mesin dan mempelajarinya secara berperingkat melalui contoh praktikal.

---
## Lengkung gembar-gembur

![lengkung gembar-gembur ML](../../../../translated_images/ms/hype.07183d711a17aafe.webp)

> Google Trends menunjukkan 'lengkung gembar-gembur' terkini bagi istilah 'pembelajaran mesin'

---
## Alam semesta yang misteri

Kita hidup dalam alam semesta yang penuh dengan misteri yang menakjubkan. Saintis hebat seperti Stephen Hawking, Albert Einstein dan ramai lagi telah mengabdikan hidup mereka untuk mencari maklumat bermakna yang membongkar misteri dunia di sekeliling kita. Inilah fitrah manusia untuk belajar: seorang kanak-kanak mempelajari perkara baharu dan membongkar struktur dunianya tahun demi tahun sehingga dewasa.

---
## Otak kanak-kanak

Otak dan deria kanak-kanak menerima fakta tentang persekitarannya lalu beransur-ansur mempelajari corak tersembunyi kehidupan. Corak ini membantu kanak-kanak membentuk peraturan logik untuk mengenal pasti corak yang telah dipelajari. Proses pembelajaran otak manusia menjadikan manusia makhluk hidup paling canggih di dunia ini. Pembelajaran berterusan dengan menemui corak tersembunyi, kemudian mencipta inovasi berdasarkan corak tersebut, membolehkan kita terus memperbaiki diri sepanjang hayat. Keupayaan belajar dan berkembang ini berkaitan dengan konsep yang dikenali sebagai [keplastikan otak](https://www.simplypsychology.org/brain-plasticity.html). Secara sepintas lalu, kita boleh melihat beberapa persamaan yang memberi inspirasi antara proses pembelajaran otak manusia dengan konsep pembelajaran mesin.

---
## Otak manusia

Otak [manusia](https://www.livescience.com/29365-human-brain.html) menerima rangsangan daripada dunia sebenar, memproses maklumat yang diterima, membuat keputusan rasional dan melakukan tindakan tertentu berdasarkan keadaan. Inilah yang kita panggil tingkah laku pintar. Apabila kita memprogramkan tiruan proses tingkah laku pintar ke dalam mesin, ia dipanggil kecerdasan buatan (AI).

---
## Beberapa istilah

Walaupun istilah-istilah ini boleh mengelirukan, pembelajaran mesin (ML) ialah subset penting dalam kecerdasan buatan. **ML melibatkan penggunaan algoritma khusus untuk mendedahkan maklumat bermakna dan mencari corak tersembunyi daripada data yang diterima bagi menyokong proses membuat keputusan secara rasional**.

---
## AI, ML, Pembelajaran Mendalam

![AI, ML, pembelajaran mendalam, sains data](../../../../translated_images/ms/ai-ml-ds.537ea441b124ebf6.webp)

> Rajah yang menunjukkan hubungan antara AI, ML, pembelajaran mendalam dan sains data. Infografik oleh [Jen Looper](https://twitter.com/jenlooper) yang mendapat ilham daripada [grafik ini](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Konsep yang akan dibincangkan

Dalam kurikulum ini, kita hanya akan membincangkan konsep teras pembelajaran mesin yang perlu diketahui oleh pemula. Kita akan mempelajari perkara yang kita panggil 'pembelajaran mesin klasik', terutamanya menggunakan Scikit-learn, sebuah pustaka hebat yang digunakan oleh ramai pelajar untuk mempelajari asas-asasnya. Untuk memahami konsep kecerdasan buatan atau pembelajaran mendalam yang lebih luas, pengetahuan asas pembelajaran mesin yang kukuh amat penting. Oleh itu, kami ingin menawarkannya di sini.

---
## Dalam kursus ini, anda akan mempelajari:

- konsep teras pembelajaran mesin
- sejarah ML
- ML dan keadilan
- teknik ML regresi
- teknik ML pengelasan
- teknik ML pengelompokan
- teknik ML pemprosesan bahasa semula jadi
- teknik ML peramalan siri masa
- pembelajaran pengukuhan
- aplikasi ML dalam dunia sebenar

---
## Perkara yang tidak akan dibincangkan

- pembelajaran mendalam
- rangkaian neural
- AI

Untuk memberikan pengalaman pembelajaran yang lebih baik, kita akan mengelakkan kerumitan rangkaian neural, 'pembelajaran mendalam' — pembinaan model berlapis-lapis menggunakan rangkaian neural — dan AI, yang akan dibincangkan dalam kurikulum lain. Kami juga akan menawarkan kurikulum sains data pada masa akan datang untuk memberikan tumpuan kepada aspek bidang yang lebih luas ini.

---
## Mengapa mempelajari pembelajaran mesin?

Dari perspektif sistem, pembelajaran mesin ditakrifkan sebagai penciptaan sistem automatik yang boleh mempelajari corak tersembunyi daripada data untuk membantu membuat keputusan pintar.

Motivasi ini secara longgar diinspirasikan oleh cara otak manusia mempelajari perkara tertentu berdasarkan data yang diterimanya daripada dunia luar.

✅ Fikirkan sejenak mengapa sesebuah perniagaan mahu mencuba strategi pembelajaran mesin berbanding membina enjin berasaskan peraturan yang dikodkan secara tetap.

---
## Mengapa kualiti data penting

Data berkualiti tinggi meningkatkan prestasi model. Data yang kurang baik atau bising boleh menghasilkan ramalan yang tidak tepat, walaupun algoritma pembelajaran mesin canggih digunakan.

---
## Aplikasi pembelajaran mesin

Aplikasi pembelajaran mesin kini terdapat hampir di mana-mana, sama meluasnya seperti data yang mengalir dalam masyarakat kita, yang dijana oleh telefon pintar, peranti bersambung dan sistem lain. Memandangkan potensi besar algoritma pembelajaran mesin terkini, para penyelidik telah meneroka keupayaannya untuk menyelesaikan masalah kehidupan sebenar yang bersifat multidimensi dan merentas pelbagai disiplin, dengan hasil yang sangat positif.

---
## Contoh aplikasi ML

**Anda boleh menggunakan pembelajaran mesin dalam pelbagai cara**:

- Meramalkan kebarangkalian penyakit berdasarkan sejarah perubatan atau laporan pesakit.
- Memanfaatkan data cuaca untuk meramalkan kejadian cuaca.
- Memahami sentimen sesuatu teks.
- Mengesan berita palsu untuk menghentikan penyebaran propaganda.

Bidang kewangan, ekonomi, sains bumi, penerokaan angkasa lepas, kejuruteraan bioperubatan, sains kognitif malah bidang kemanusiaan telah menggunakan pembelajaran mesin untuk menyelesaikan masalah sukar dalam bidang masing-masing yang memerlukan pemprosesan data yang intensif.

---
## Kesimpulan

Pembelajaran mesin mengautomatikkan proses penemuan corak dengan mencari cerapan bermakna daripada data dunia sebenar atau data yang dijana. Pembelajaran mesin terbukti sangat bernilai dalam aplikasi perniagaan, kesihatan dan kewangan, antara bidang lain.

Dalam masa terdekat, memahami asas pembelajaran mesin akan menjadi keperluan bagi mereka dalam apa jua bidang, memandangkan penggunaannya yang meluas.

---
# 🚀 Cabaran

Lakarkan, di atas kertas atau menggunakan aplikasi dalam talian seperti [Excalidraw](https://excalidraw.com/), pemahaman anda tentang perbezaan antara AI, ML, pembelajaran mendalam dan sains data. Tambahkan beberapa idea tentang masalah yang sesuai diselesaikan dengan setiap teknik ini.

# [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Ulang Kaji & Pembelajaran Kendiri

Untuk mengetahui lebih lanjut tentang cara menggunakan algoritma ML di awan, ikuti [Laluan Pembelajaran](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Ikuti [Laluan Pembelajaran](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) tentang asas-asas ML.

---
# Tugasan

[Mulakan dan bersedia untuk menggunakannya](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->