# Lisensi puitis

## Petunjuk

Gunakan [puisi Emily Dickinson dari PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) untuk menjajaki seberapa baik skor sentimen menangkap nuansa sebuah puisi. Responsnya berisi judul dan baris setiap puisi. Simpan JSON yang ditautkan sebagai `dickinson.json` di samping notebook Anda dan muat dengan pustaka standar Python:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Setelah pengunduhan satu kali ini, Anda dapat menyelesaikan langkah-langkah bernomor di bawah secara luring. TextBlob, yang diinstal bersama [persyaratan kursus](../../../../requirements.txt), memberi skor pada puisi secara lokal tanpa mengunduh data tambahan.

1. Pilih tiga puisi. Sebelum memberi skor, baca masing-masing puisi dan catat apakah Anda menganggap nuansanya positif, negatif, campuran, atau netral. Kutip satu baris yang mendukung penafsiran Anda.
2. Gabungkan baris-baris setiap puisi menjadi satu string dan gunakan `TextBlob(text).sentiment` untuk mendapatkan polaritas dan subjektivitasnya. Catat kedua skor tersebut bersama judul dan penafsiran Anda.
3. Bandingkan penafsiran Anda dengan skor tersebut. Kata-kata apa yang mungkin menjelaskan suatu skor? Di bagian mana makna puisi bergantung pada konteks yang tidak ditangkap oleh skor?

Jika Anda memiliki akses ke analisis sentimen Azure, Anda juga dapat mengirimkan puisi yang sama dan membandingkan label prediksinya dengan penafsiran Anda dan polaritas TextBlob. Langkah opsional ini mengirimkan puisi ke layanan eksternal, jadi kirimkan hanya puisi yang telah diterbitkan ini, jangan pernah teks pribadi, privat, atau sensitif.

## Rubrik

| Kriteria | Unggul                                                                  | Memadai                                                | Perlu Perbaikan        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Notebook disajikan dengan analisis yang solid terhadap contoh keluaran seorang penulis | Notebook tidak lengkap atau tidak melakukan analisis | Tidak ada notebook yang disajikan |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->