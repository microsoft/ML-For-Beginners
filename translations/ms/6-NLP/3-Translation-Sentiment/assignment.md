# Lesen puitis

## Arahan

Gunakan [puisi Emily Dickinson daripada PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) untuk meneroka sejauh mana skor sentimen menangkap nada sesebuah puisi. Respons mengandungi tajuk dan baris setiap puisi. Simpan JSON yang dipautkan sebagai `dickinson.json` di sebelah buku nota anda dan muatkannya dengan pustaka standard Python:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Selepas muat turun sekali ini, anda boleh melengkapkan langkah bernombor di bawah tanpa talian. TextBlob, yang dipasang bersama [keperluan kursus](../../../../requirements.txt), memberikan skor puisi secara setempat tanpa muat turun data tambahan.

1. Pilih tiga puisi. Sebelum memberikan skor, baca setiap puisi dan catat sama ada nadanya positif, negatif, bercampur-campur atau neutral pada pandangan anda. Petik satu baris yang menyokong tafsiran anda.
2. Gabungkan baris setiap puisi menjadi satu rentetan dan gunakan `TextBlob(text).sentiment` untuk mendapatkan polariti dan subjektivitinya. Catat kedua-dua skor bersama tajuk dan tafsiran anda.
3. Bandingkan tafsiran anda dengan skor tersebut. Perkataan manakah yang mungkin menjelaskan sesuatu skor? Di manakah makna puisi bergantung pada konteks yang tidak dapat ditangkap oleh skor itu?

Jika anda mempunyai akses kepada analisis sentimen Azure, anda juga boleh menghantar puisi yang sama dan membandingkan label ramalannya dengan tafsiran anda dan skor polariti TextBlob. Langkah pilihan ini menghantar puisi kepada perkhidmatan luaran, jadi hantar puisi terbitan ini sahaja, jangan sekali-kali teks peribadi, sulit atau sensitif.

## Rubrik

| Kriteria | Cemerlang                                                                  | Memadai                                                | Perlu Penambahbaikan        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Sebuah buku nota dikemukakan dengan analisis yang mantap terhadap output sampel seorang pengarang | Buku nota tidak lengkap atau tidak melakukan analisis | Tiada buku nota dikemukakan |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->