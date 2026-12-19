# Dunia yang Lebih Realistik

Dalam situasi kita, Peter boleh bergerak ke sana sini hampir tanpa berasa letih atau lapar. Dalam dunia yang lebih realistik, kita perlu duduk dan berehat dari semasa ke semasa, serta makan. Mari jadikan dunia kita lebih realistik dengan melaksanakan peraturan berikut:

1. Dengan bergerak dari satu tempat ke tempat lain, Peter kehilangan **tenaga** dan mengalami sedikit **keletihan**.
2. Peter boleh menambah tenaga dengan memakan epal.
3. Peter boleh menghilangkan keletihan dengan berehat di bawah pokok atau di atas rumput (iaitu bergerak ke petak papan yang mempunyai pokok atau rumput — kawasan hijau)
4. Peter perlu mencari dan membunuh serigala
5. Untuk membunuh serigala, Peter perlu mempunyai tahap tenaga dan keletihan tertentu; jika tidak, dia akan kalah dalam pertempuran.
## Arahan

Gunakan [notebook.ipynb](notebook.ipynb) notebook asal sebagai titik permulaan untuk penyelesaian anda.

Ubah suai fungsi ganjaran di atas mengikut peraturan permainan, jalankan algoritma pembelajaran pengukuhan untuk mempelajari strategi terbaik bagi memenangi permainan, dan bandingkan hasil gerakan rawak dengan algoritma anda dari segi bilangan permainan yang dimenangi dan kalah.

> **Nota**: Dalam dunia baharu anda, keadaan lebih kompleks dan, selain kedudukan manusia, turut merangkumi tahap keletihan dan tenaga. Anda boleh mewakili keadaan sebagai tuple (Board,energy,fatigue), atau mentakrifkan kelas untuk keadaan tersebut (anda juga boleh mewarisinya daripada `Board`), atau mengubah suai kelas asal `Board` di dalam [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Dalam penyelesaian anda, sila kekalkan kod yang bertanggungjawab terhadap strategi gerakan rawak dan bandingkan hasil algoritma anda dengan gerakan rawak pada akhirnya.

> **Nota**: Anda mungkin perlu melaraskan hiperparameter supaya ia berfungsi, terutamanya bilangan epoch. Oleh sebab kejayaan permainan (melawan serigala) merupakan peristiwa yang jarang berlaku, anda boleh menjangkakan masa latihan yang jauh lebih lama.
## Rubrik

| Kriteria | Cemerlang                                                                                                                                                                                             | Memadai                                                                                                                                                                                | Perlu Penambahbaikan                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Notebook dikemukakan dengan takrif peraturan dunia baharu, algoritma Q-Learning dan beberapa penerangan bertulis. Q-Learning dapat meningkatkan hasil dengan ketara berbanding gerakan rawak. | Notebook dikemukakan, Q-Learning dilaksanakan dan meningkatkan hasil berbanding gerakan rawak, tetapi peningkatannya tidak ketara; atau notebook kurang didokumentasikan dan kod tidak disusun dengan baik | Terdapat usaha untuk mentakrifkan semula peraturan dunia, tetapi algoritma Q-Learning tidak berfungsi atau fungsi ganjaran tidak ditakrifkan sepenuhnya |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->