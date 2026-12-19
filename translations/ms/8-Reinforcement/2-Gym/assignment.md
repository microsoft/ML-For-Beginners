# Latih Mountain Car

[Gymnasium](https://gymnasium.farama.org/) telah direka bentuk supaya semua persekitaran menyediakan API yang sama, iaitu kaedah yang sama `reset`, `step` dan `render`, serta abstraksi yang sama bagi **ruang tindakan** dan **ruang pemerhatian**. Khususnya, `reset()` mengembalikan `(observation, info)`, `step(action)` mengembalikan `(observation, reward, terminated, truncated, info)`, dan pemaparan dikonfigurasikan melalui `render_mode` apabila memanggil `gym.make(...)`. Oleh itu, algoritma pembelajaran pengukuhan yang sama sepatutnya boleh disesuaikan dengan persekitaran yang berbeza dengan perubahan kod yang minimum.

## Persekitaran Mountain Car

[persekitaran Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) mengandungi sebuah kereta yang terperangkap di dalam lembah:

<img src="../../../../translated_images/ms/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Matlamatnya adalah untuk keluar dari lembah dan mendapatkan bendera, dengan melakukan salah satu tindakan berikut pada setiap langkah:

| Nilai | Maksud |
|---|---|
| 0 | Memecut ke kiri |
| 1 | Tidak memecut |
| 2 | Memecut ke kanan |

Namun, helah utama masalah ini ialah enjin kereta tidak cukup kuat untuk mendaki gunung dalam satu laluan. Oleh itu, satu-satunya cara untuk berjaya adalah dengan bergerak ke depan dan ke belakang bagi membina momentum.

Ruang pemerhatian hanya terdiri daripada dua nilai:

| Nombor | Pemerhatian  | Min | Maks |
|-----|--------------|-----|-----|
|  0  | Kedudukan Kereta | -1.2| 0.6 |
|  1  | Halaju Kereta | -0.07 | 0.07 |

Sistem ganjaran untuk mountain car agak rumit:

 * Ejen menerima ganjaran sebanyak `-1` pada setiap langkah masa sehingga episod tamat, yang menggalakkannya mencapai bendera dalam bilangan langkah yang sesedikit mungkin (ambang ganjaran yang didaftarkan ialah `-110`).

Episod tamat apabila kereta mencapai bendera pada kedudukan `>= 0.5` (`terminated=True`), atau apabila had masa 200 langkah dicapai (`truncated=True`).
## Arahan

Sesuaikan algoritma pembelajaran pengukuhan kita untuk menyelesaikan masalah mountain car. Mulakan dengan kod sedia ada dalam [notebook.ipynb](notebook.ipynb) , gantikan persekitaran, ubah fungsi pendiskretan keadaan dan cuba latih algoritma sedia ada dengan pengubahsuaian kod yang minimum. Optimumkan hasilnya dengan melaraskan hiperparameter.

> **Nota**: Pelarasan hiperparameter mungkin diperlukan untuk membolehkan algoritma menumpu. 
## Rubrik

| Kriteria | Cemerlang | Memadai | Perlu Penambahbaikan |
| -------- | --------- | -------- | ----------------- |
|          | Algoritma Q-Learning berjaya disesuaikan daripada contoh CartPole dengan pengubahsuaian kod yang minimum, dan mampu menyelesaikan masalah mendapatkan bendera dalam masa kurang daripada 200 langkah. | Algoritma Q-Learning baharu telah diadaptasi daripada Internet tetapi didokumentasikan dengan baik; atau algoritma sedia ada telah diadaptasi tetapi tidak mencapai hasil yang dikehendaki | Pelajar tidak berjaya mengadaptasi mana-mana algoritma, tetapi telah mengambil langkah yang besar ke arah penyelesaian (melaksanakan pendiskretan keadaan, struktur data Q-Table dan sebagainya.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->