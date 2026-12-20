# Melatih Mountain Car

[Gymnasium](https://gymnasium.farama.org/) dirancang sedemikian rupa sehingga semua lingkungan menyediakan API yang sama—yaitu, metode yang sama `reset`, `step` dan `render`, serta abstraksi yang sama untuk **ruang aksi** dan **ruang observasi**. Secara khusus, `reset()` mengembalikan `(observation, info)`, `step(action)` mengembalikan `(observation, reward, terminated, truncated, info)`, dan rendering dikonfigurasi melalui `render_mode` saat memanggil `gym.make(...)`. Dengan demikian, algoritma pembelajaran penguatan yang sama seharusnya dapat diadaptasi ke berbagai lingkungan dengan perubahan kode minimal.

## Lingkungan Mountain Car

[Lingkungan Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) berisi sebuah mobil yang terjebak di lembah:

<img src="../../../../translated_images/id/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Tujuannya adalah keluar dari lembah dan meraih bendera, dengan melakukan salah satu tindakan berikut pada setiap langkah:

| Nilai | Arti |
|---|---|
| 0 | Berakselerasi ke kiri |
| 1 | Tidak berakselerasi |
| 2 | Berakselerasi ke kanan |

Namun, trik utama dari masalah ini adalah mesin mobil tidak cukup kuat untuk mendaki gunung dalam sekali jalan. Oleh karena itu, satu-satunya cara untuk berhasil adalah berkendara bolak-balik untuk membangun momentum.

Ruang observasi hanya terdiri dari dua nilai:

| Nomor | Observasi  | Min | Maks |
|-----|--------------|-----|-----|
|  0  | Posisi Mobil | -1.2| 0.6 |
|  1  | Kecepatan Mobil | -0.07 | 0.07 |

Sistem reward untuk Mountain Car cukup rumit:

 * Agen menerima reward sebesar `-1` pada setiap langkah waktu hingga episode berakhir, sehingga mendorongnya meraih bendera dalam langkah sesedikit mungkin (ambang reward yang ditetapkan adalah `-110`).

Episode berakhir saat mobil mencapai bendera pada posisi `>= 0.5` (`terminated=True`), atau saat batas waktu 200 langkah tercapai (`truncated=True`).
## Petunjuk

Adaptasikan algoritma pembelajaran penguatan kita untuk menyelesaikan masalah Mountain Car. Mulailah dengan kode yang sudah ada dari [notebook.ipynb](notebook.ipynb) , ganti lingkungannya, ubah fungsi diskretisasi state, dan coba latih algoritma yang sudah ada dengan perubahan kode seminimal mungkin. Optimalkan hasilnya dengan menyesuaikan hiperparameter.

> **Catatan**: Penyesuaian hiperparameter mungkin diperlukan agar algoritma mencapai konvergensi. 
## Rubrik

| Kriteria | Unggul | Memadai | Perlu Peningkatan |
| -------- | --------- | -------- | ----------------- |
|          | Algoritma Q-Learning berhasil diadaptasi dari contoh CartPole dengan perubahan kode minimal, dan mampu menyelesaikan masalah meraih bendera dalam kurang dari 200 langkah. | Algoritma Q-Learning baru diadopsi dari Internet dan didokumentasikan dengan baik; atau algoritma yang sudah ada diadaptasi, tetapi tidak mencapai hasil yang diinginkan | Siswa tidak berhasil mengadopsi algoritma apa pun, tetapi telah mengambil langkah-langkah penting menuju solusi (mengimplementasikan diskretisasi state, struktur data Q-Table, dan sebagainya.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->