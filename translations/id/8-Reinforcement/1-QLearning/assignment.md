# Dunia yang Lebih Realistis

Dalam situasi kita, Peter dapat bergerak hampir tanpa merasa lelah atau lapar. Di dunia yang lebih realistis, kita harus duduk dan beristirahat dari waktu ke waktu, serta memberinya makan. Mari kita buat dunia kita lebih realistis dengan menerapkan aturan berikut:

1. Dengan berpindah dari satu tempat ke tempat lain, Peter kehilangan **energi** dan memperoleh sedikit **kelelahan**.
2. Peter dapat memperoleh lebih banyak energi dengan memakan apel.
3. Peter dapat menghilangkan kelelahan dengan beristirahat di bawah pohon atau di atas rumput (yaitu berjalan ke petak papan yang memiliki pohon atau rumput — petak hijau)
4. Peter perlu menemukan dan membunuh serigala
5. Untuk membunuh serigala, Peter harus memiliki tingkat energi dan kelelahan tertentu; jika tidak, ia akan kalah dalam pertarungan.
## Petunjuk

Gunakan [notebook.ipynb](notebook.ipynb) notebook asli sebagai titik awal solusi Anda.

Ubah fungsi reward di atas sesuai dengan aturan permainan, jalankan algoritma pembelajaran penguatan untuk mempelajari strategi terbaik dalam memenangkan permainan, lalu bandingkan hasil random walk dengan algoritma Anda berdasarkan jumlah permainan yang dimenangkan dan dikalahkan.

> **Catatan**: Di dunia baru Anda, state lebih kompleks dan, selain posisi manusia, juga mencakup tingkat kelelahan dan energi. Anda dapat merepresentasikan state sebagai tuple (Board,energy,fatigue), atau mendefinisikan class untuk state tersebut (Anda mungkin juga ingin menurunkannya dari `Board`), atau bahkan memodifikasi `Board` class asli di dalam [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Dalam solusi Anda, harap pertahankan kode yang bertanggung jawab atas strategi random walk, lalu bandingkan hasil algoritma Anda dengan random walk di bagian akhir.

> **Catatan**: Anda mungkin perlu menyesuaikan hyperparameter agar algoritma dapat bekerja, terutama jumlah epoch. Karena keberhasilan permainan (melawan serigala) merupakan kejadian langka, Anda dapat memperkirakan waktu pelatihan yang jauh lebih lama.
## Rubrik

| Kriteria | Sangat Baik                                                                                                                                                                                             | Memadai                                                                                                                                                                                | Perlu Peningkatan                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Notebook disajikan dengan definisi aturan dunia baru, algoritma Q-Learning, dan beberapa penjelasan tekstual. Q-Learning mampu meningkatkan hasil secara signifikan dibandingkan dengan random walk. | Notebook disajikan, Q-Learning diterapkan dan meningkatkan hasil dibandingkan dengan random walk, tetapi tidak secara signifikan; atau dokumentasi notebook kurang baik dan struktur kodenya tidak tertata dengan baik | Ada upaya untuk mendefinisikan ulang aturan dunia, tetapi algoritma Q-Learning tidak berfungsi, atau fungsi reward tidak didefinisikan sepenuhnya |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->