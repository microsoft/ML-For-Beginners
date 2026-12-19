# Model pengelompokan untuk pembelajaran mesin

Pengelompokan adalah tugas dalam pembelajaran mesin yang bertujuan menemukan objek-objek yang mirip satu sama lain, lalu mengelompokkannya ke dalam kelompok yang disebut klaster. Yang membedakan pengelompokan dari pendekatan lain dalam pembelajaran mesin adalah prosesnya berlangsung secara otomatis. Bahkan, bisa dibilang pengelompokan merupakan kebalikan dari pembelajaran terawasi.

## Topik regional: model pengelompokan untuk selera musik audiens Nigeria 🎧

Audiens Nigeria yang beragam memiliki selera musik yang beragam. Dengan menggunakan data yang dikumpulkan dari Spotify (terinspirasi oleh [artikel ini](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), mari kita lihat beberapa musik yang populer di Nigeria. Dataset ini mencakup data tentang skor 'danceability', 'acousticness', 'loudness', 'speechiness', popularitas, dan energi dari berbagai lagu. Akan menarik untuk menemukan pola dalam data ini!

![Sebuah pemutar piringan hitam](../../../translated_images/id/turntable.f2b86b13c53302dc.webp)

> Foto oleh <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> di <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
Dalam rangkaian pelajaran ini, Anda akan menemukan cara-cara baru untuk menganalisis data menggunakan teknik pengelompokan. Pengelompokan sangat berguna ketika dataset Anda tidak memiliki label. Jika dataset Anda memiliki label, teknik klasifikasi seperti yang Anda pelajari dalam pelajaran sebelumnya mungkin lebih berguna. Namun, jika Anda ingin mengelompokkan data yang tidak berlabel, pengelompokan adalah cara yang bagus untuk menemukan pola.

> Ada alat low-code yang berguna untuk membantu Anda mempelajari cara menggunakan model pengelompokan. Cobalah [Azure ML untuk tugas ini](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Pelajaran

1. [Pengantar pengelompokan](1-Visualize/README.md)
2. [Pengelompokan K-Means](2-K-Means/README.md)

## Kredit

Pelajaran ini ditulis dengan 🎶 oleh [Jen Looper](https://www.twitter.com/jenlooper) dengan ulasan yang bermanfaat dari [Rishit Dagli](https://twitter.com/rishit_dagli) dan [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

Dataset [Lagu Nigeria](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) diperoleh dari Kaggle, berdasarkan data yang dikumpulkan dari Spotify.

Contoh K-Means bermanfaat yang membantu pembuatan pelajaran ini mencakup [eksplorasi iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), [notebook pengantar](https://www.kaggle.com/prashant111/k-means-clustering-with-python), serta contoh hipotetis LSM oleh pengguna Kaggle ankandash yang sudah tidak tersedia.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->