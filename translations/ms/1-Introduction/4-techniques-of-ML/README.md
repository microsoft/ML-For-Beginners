# Teknik Pembelajaran Mesin

Proses membina, menggunakan dan menyelenggara model pembelajaran mesin serta data yang digunakan berbeza sama sekali daripada banyak aliran kerja pembangunan yang lain. Dalam pelajaran ini, kita akan menjelaskan proses ini dan menggariskan teknik utama yang perlu anda ketahui. Anda akan:

- Memahami proses yang mendasari pembelajaran mesin secara umum.
- Meneroka konsep asas seperti 'model', 'ramalan' dan 'data latihan'.

## [Kuiz sebelum kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Pembelajaran mesin untuk pemula - Teknik Pembelajaran Mesin](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Klik imej di atas untuk menonton video ringkas yang menerangkan pelajaran ini.

## Pengenalan

Secara umum, seni menghasilkan (pembelajaran mesin) merangkumi beberapa langkah:

1. **Tentukan soalan**. Kebanyakan proses pembelajaran mesin bermula dengan soalan yang tidak dapat dijawab menggunakan program bersyarat atau enjin berasaskan peraturan yang mudah. Soalan ini sering berkisar tentang ramalan berdasarkan sekumpulan data.
2. **Kumpulkan dan sediakan data**. Untuk menjawab soalan anda, anda memerlukan data. Kualiti dan, kadangkala, kuantiti data anda akan menentukan sejauh mana anda dapat menjawab soalan asal anda. Memvisualisasikan data ialah aspek penting dalam fasa ini. Fasa ini juga merangkumi pembahagian data kepada kumpulan latihan dan pengujian untuk membina model.
3. **Pilih kaedah latihan**. Bergantung pada soalan anda dan sifat data anda, anda perlu memilih cara untuk melatih model supaya dapat menggambarkan data anda dengan sebaik-baiknya dan membuat ramalan yang tepat mengenainya. Inilah bahagian proses pembelajaran mesin yang memerlukan kepakaran khusus dan selalunya banyak percubaan.
4. **Latih model**. Dengan menggunakan data latihan, anda akan menggunakan pelbagai algoritma untuk melatih model supaya mengenali corak dalam data. Model itu mungkin menggunakan pemberat dalaman yang boleh dilaraskan untuk mengutamakan bahagian tertentu dalam data berbanding bahagian lain demi membina model yang lebih baik.
5. **Nilai model**. Anda menggunakan data yang belum pernah dilihat (data pengujian anda) daripada set yang anda kumpulkan untuk melihat prestasi model tersebut.
6. **Laraskan parameter**. Berdasarkan prestasi model anda, anda boleh mengulangi proses ini dengan menggunakan parameter atau pemboleh ubah yang berbeza untuk mengawal tingkah laku algoritma yang digunakan bagi melatih model.
7. **Buat ramalan**. Gunakan input baharu untuk menguji ketepatan model anda.

## Soalan yang hendak ditanya

Komputer amat mahir menemukan corak tersembunyi dalam data. Keupayaan ini sangat berguna kepada penyelidik yang mempunyai soalan tentang sesuatu bidang yang sukar dijawab dengan membina enjin peraturan berasaskan syarat. Contohnya, dalam tugasan aktuari, seorang saintis data mungkin dapat membina peraturan secara manual tentang kadar kematian perokok berbanding bukan perokok.

Namun, apabila banyak pemboleh ubah lain dimasukkan dalam persamaan, model pembelajaran mesin mungkin lebih cekap untuk meramalkan kadar kematian pada masa hadapan berdasarkan sejarah kesihatan lampau. Contoh yang lebih ceria ialah meramalkan cuaca bagi bulan April di lokasi tertentu berdasarkan data seperti latitud, longitud, perubahan iklim, jarak dari laut, corak arus jet dan banyak lagi.

✅ Ini [dek slaid](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) tentang model cuaca memberikan perspektif sejarah tentang penggunaan pembelajaran mesin dalam analisis cuaca.  

## Tugasan persediaan

Sebelum mula membina model, terdapat beberapa tugasan yang perlu anda selesaikan. Untuk menguji soalan anda dan membentuk hipotesis berdasarkan ramalan model, anda perlu mengenal pasti dan mengkonfigurasi beberapa elemen.

### Data

Untuk menjawab soalan anda dengan tahap kepastian tertentu, anda memerlukan data yang mencukupi dan daripada jenis yang betul. Terdapat dua perkara yang perlu anda lakukan pada peringkat ini:

- **Kumpulkan data**. Dengan mengingati pelajaran terdahulu tentang keadilan dalam analisis data, kumpulkan data anda dengan teliti. Berwaspadalah terhadap sumber data ini, sebarang kecenderungan sedia ada yang mungkin terkandung di dalamnya, dan dokumentasikan asal usulnya.
- **Sediakan data**. Terdapat beberapa langkah dalam proses penyediaan data. Anda mungkin perlu menggabungkan data dan menormalkannya jika data itu datang daripada pelbagai sumber. Anda boleh meningkatkan kualiti dan kuantiti data melalui pelbagai kaedah, seperti menukar rentetan kepada nombor (seperti yang kami lakukan dalam [Pengelompokan](../../5-Clustering/1-Visualize/README.md)). Anda juga mungkin menjana data baharu berdasarkan data asal (seperti yang kami lakukan dalam [Pengelasan](../../4-Classification/1-Introduction/README.md)). Anda boleh membersihkan dan mengedit data (seperti yang akan kami lakukan sebelum [Aplikasi Web](../../3-Web-App/README.md) pelajaran). Akhir sekali, anda mungkin juga perlu merawak dan mengocok data, bergantung pada teknik latihan anda.

✅ Selepas mengumpulkan dan memproses data, luangkan sedikit masa untuk melihat sama ada bentuknya membolehkan anda menjawab soalan yang ingin dikaji. Mungkin data itu tidak sesuai untuk tugasan yang diberikan, seperti yang kami temui dalam pelajaran [Pengelompokan](../../5-Clustering/1-Visualize/README.md) kami!

### Ciri dan Sasaran

Satu [ciri](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) ialah sifat data anda yang boleh diukur. Dalam banyak set data, ciri dinyatakan sebagai tajuk lajur seperti 'tarikh', 'saiz' atau 'warna'. Pemboleh ubah ciri anda, yang biasanya diwakili sebagai `X` dalam kod, ialah pemboleh ubah input yang akan digunakan untuk melatih model.

Sasaran ialah perkara yang cuba anda ramalkan. Sasaran, yang biasanya diwakili sebagai `y` dalam kod, ialah jawapan kepada soalan yang cuba anda ajukan tentang data anda: pada bulan Disember, labu yang berwarna apakah yang paling murah? Di San Francisco, kawasan kejiranan manakah yang mempunyai harga hartanah terbaik? **warna** labu apakah yang paling murah? Di San Francisco, kawasan kejiranan manakah yang mempunyai harga hartanah terbaik **harga**? Kadangkala sasaran juga disebut sebagai atribut label.

### Memilih pemboleh ubah ciri anda

🎓 **Pemilihan Ciri dan Pengekstrakan Ciri** Bagaimanakah anda tahu pemboleh ubah yang patut dipilih semasa membina model? Anda mungkin akan melalui proses pemilihan ciri atau pengekstrakan ciri untuk memilih pemboleh ubah yang sesuai bagi menghasilkan model dengan prestasi terbaik. Namun, kedua-duanya bukan perkara yang sama: "Pengekstrakan ciri menghasilkan ciri baharu daripada fungsi ciri asal, manakala pemilihan ciri mengembalikan subset ciri." ([sumber](https://wikipedia.org/wiki/Feature_selection))

### Visualisasikan data anda

Aspek penting dalam peralatan saintis data ialah keupayaan untuk memvisualisasikan data menggunakan beberapa pustaka hebat seperti Seaborn atau MatPlotLib. Memaparkan data secara visual mungkin membantu anda menemui korelasi tersembunyi yang boleh dimanfaatkan. Visualisasi anda juga mungkin membantu anda mengesan kecenderungan atau data yang tidak seimbang (seperti yang kami temui dalam [Pengelasan](../../4-Classification/2-Classifiers-1/README.md)).

### Bahagikan set data anda

Sebelum latihan, anda perlu membahagikan set data kepada dua bahagian atau lebih yang saiznya tidak sama tetapi masih mewakili data dengan baik.

- **Latihan**. Bahagian set data ini dipadankan dengan model anda untuk melatihnya. Set ini merangkumi sebahagian besar set data asal.
- **Pengujian**. Set data pengujian ialah kumpulan data bebas, yang selalunya dikumpulkan daripada data asal dan digunakan untuk mengesahkan prestasi model yang dibina.
- **Pengesahan**. Set pengesahan ialah kumpulan contoh bebas yang lebih kecil dan digunakan untuk melaraskan hiperparameter atau seni bina model bagi meningkatkan prestasinya. Bergantung pada saiz data dan soalan yang anda ajukan, anda mungkin tidak perlu membina set ketiga ini (seperti yang kami nyatakan dalam [Ramalan Siri Masa](../../7-TimeSeries/1-Introduction/README.md)).

## Membina model

Dengan menggunakan data latihan, matlamat anda ialah membina model, atau perwakilan statistik data anda, menggunakan pelbagai algoritma untuk **melatih** model itu. Melatih model mendedahkannya kepada data dan membolehkannya membuat andaian tentang corak yang ditemuinya, mengesahkannya, lalu menerima atau menolaknya.

### Tentukan kaedah latihan

Bergantung pada soalan anda dan sifat data anda, anda akan memilih kaedah untuk melatih model. Dengan meneliti [dokumentasi Scikit-learn](https://scikit-learn.org/stable/user_guide.html) - yang kami gunakan dalam kursus ini - anda boleh meneroka pelbagai cara untuk melatih model. Bergantung pada pengalaman anda, anda mungkin perlu mencuba beberapa kaedah berbeza untuk membina model terbaik. Anda berkemungkinan akan melalui proses yang melibatkan saintis data menilai prestasi model dengan memberikannya data yang belum pernah dilihat, memeriksa ketepatan, kecenderungan dan isu lain yang merendahkan kualiti, lalu memilih kaedah latihan yang paling sesuai untuk tugasan tersebut.

### Latih model

Dengan data latihan yang tersedia, anda boleh 'memadankannya' untuk menghasilkan model. Anda akan mendapati bahawa dalam banyak pustaka pembelajaran mesin, anda akan menemui kod 'model.fit' - pada ketika inilah anda memasukkan pemboleh ubah ciri sebagai tatasusunan nilai (biasanya 'X') dan pemboleh ubah sasaran (biasanya 'y').

### Nilai model

Setelah proses latihan selesai (proses ini mungkin memerlukan banyak lelaran atau 'epoch' untuk melatih model yang besar), anda akan dapat menilai kualiti model dengan menggunakan data pengujian untuk mengukur prestasinya. Data ini ialah subset daripada data asal yang belum pernah dianalisis oleh model. Anda boleh memaparkan jadual metrik tentang kualiti model anda.

🎓 **Pemadanan model**

Dalam konteks pembelajaran mesin, pemadanan model merujuk kepada ketepatan fungsi asas model ketika cuba menganalisis data yang tidak dikenalinya.

🎓 **Kurang suai** dan **terlebih suai** ialah masalah lazim yang merendahkan kualiti model, apabila model sama ada tidak cukup suai atau terlalu suai dengan data. Hal ini menyebabkan ramalan model sama ada terlalu rapat atau terlalu jauh daripada data latihannya. Model yang terlebih suai meramalkan data latihan dengan terlalu baik kerana model itu telah mempelajari butiran dan hingar data secara berlebihan. Model yang kurang suai tidak tepat kerana model itu tidak dapat menganalisis data latihan mahupun data yang belum pernah 'dilihat' dengan tepat.

![model terlebih suai](../../../../translated_images/ms/overfitting.1c132d92bfd93cb6.webp)
> Infografik oleh [Jen Looper](https://twitter.com/jenlooper)

## Pelarasan parameter

Setelah latihan awal selesai, perhatikan kualiti model dan pertimbangkan untuk menambah baiknya dengan mengubah 'hiperparameternya'. Baca lebih lanjut tentang proses ini [dalam dokumentasi](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Ramalan

Inilah saatnya anda boleh menggunakan data yang benar-benar baharu untuk menguji ketepatan model. Dalam persekitaran pembelajaran mesin 'gunaan', yang membolehkan anda membina aset web untuk menggunakan model dalam pengeluaran, proses ini mungkin melibatkan pengumpulan input pengguna (contohnya, menekan butang) untuk menetapkan pemboleh ubah dan menghantarnya kepada model untuk inferens atau penilaian.

Dalam pelajaran ini, anda akan mengetahui cara menggunakan langkah-langkah ini untuk menyediakan, membina, menguji, menilai dan membuat ramalan - semua amalan seorang saintis data dan banyak lagi, sepanjang perjalanan anda menjadi jurutera pembelajaran mesin 'tindanan penuh'.

---

## 🚀Cabaran

Lukiskan carta alir yang menggambarkan langkah-langkah yang dilakukan oleh pengamal pembelajaran mesin. Pada peringkat manakah anda berada sekarang dalam proses ini? Di manakah anda menjangka akan menghadapi kesukaran? Apakah yang kelihatan mudah bagi anda?

## [Kuiz selepas kuliah](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Ulasan & Pembelajaran Kendiri

Cari dalam talian temu bual dengan saintis data yang membincangkan kerja harian mereka. Berikut ialah [satu](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Tugasan

[Temu bual seorang saintis data](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->