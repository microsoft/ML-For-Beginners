# Kuis

Kuis-kuis ini adalah kuis sebelum dan sesudah kuliah untuk kurikulum ML di https://aka.ms/ml-beginners

## Penyiapan proyek

```
npm ci
```

Gunakan Node.js 22.12 atau yang lebih baru. Aplikasi ini menggunakan Vue 3, Vue Router 4, Vue I18n 11,
dan Vite. Hasil build produksinya tetap berada di `dist`.

### Mengompilasi dan memuat ulang secara langsung untuk pengembangan

```
npm run serve
```

### Mengompilasi dan memperkecil ukuran untuk produksi

```
npm run build
```

### Memeriksa lint berkas

```
npm run lint
```

Gunakan `npm run lint -- --fix` untuk menerapkan perbaikan otomatis.

### Memeriksa data kuis dan fallback lokal

```
npm test
```

Alur kerja GitHub Actions menggunakan Node 26.

### Sesuaikan konfigurasi

Lihat [referensi konfigurasi Vite](https://vite.dev/config/). Untuk penerapan
di bawah subdirektori, lakukan build dengan `npm run build -- --base=/your-path/` dan konfigurasi
host Anda untuk menyajikan `index.html` untuk rute sisi klien seperti `/quiz/1`.

Kredit: Terima kasih kepada versi asli aplikasi kuis ini: https://github.com/arpan45/simple-quiz-vue

## Menerapkan ke Azure

Berikut panduan langkah demi langkah untuk membantu Anda memulai:

1. Fork repositori GitHub
Pastikan kode aplikasi web statis Anda berada di repositori GitHub. Fork repositori ini.

2. Buat Azure Static Web App
- Buat [akun Azure](https://azure.microsoft.com/)
- Buka [portal Azure](https://portal.azure.com) 
- Klik “Create a resource” dan cari “Static Web App”.
- Klik “Create”.

3. Konfigurasikan Static Web App
- Dasar: Langganan: Pilih langganan Azure Anda.
- Grup Sumber Daya: Buat grup sumber daya baru atau gunakan yang sudah ada.
- Nama: Berikan nama untuk aplikasi web statis Anda.
- Wilayah: Pilih wilayah yang paling dekat dengan pengguna Anda.

- #### Detail Penerapan:
- Sumber: Pilih “GitHub”.
- Akun GitHub: Beri otorisasi kepada Azure untuk mengakses akun GitHub Anda.
- Organisasi: Pilih organisasi GitHub Anda.
- Repositori: Pilih repositori yang berisi aplikasi web statis Anda.
- Cabang: Pilih cabang yang ingin Anda gunakan untuk penerapan.

- #### Detail Build:
- Preset Build: Pilih kerangka kerja yang digunakan untuk membuat aplikasi Anda (misalnya, React, Angular, Vue, dll.).
- Lokasi Aplikasi: Tentukan folder yang berisi kode aplikasi Anda (misalnya, / jika berada di root).
- Lokasi API: Jika Anda memiliki API, tentukan lokasinya (opsional).
- Lokasi Output: Tentukan folder tempat output build dihasilkan (misalnya, build atau dist).

4. Tinjau dan Buat
Tinjau pengaturan Anda lalu klik “Create”. Azure akan menyiapkan sumber daya yang diperlukan dan membuat alur kerja GitHub Actions di repositori Anda.

5. Alur Kerja GitHub Actions
Azure akan otomatis membuat berkas alur kerja GitHub Actions di repositori Anda (.github/workflows/azure-static-web-apps-<name>.yml). Alur kerja ini akan menangani proses build dan penerapan.

6. Pantau Penerapan
Buka tab “Actions” di repositori GitHub Anda.
Anda akan melihat alur kerja yang sedang berjalan. Alur kerja ini akan melakukan build dan menerapkan aplikasi web statis Anda ke Azure.
Setelah alur kerja selesai, aplikasi Anda akan aktif di URL Azure yang diberikan.

### Contoh Berkas Alur Kerja

Berikut contoh tampilan berkas alur kerja GitHub Actions:
name: Azure Static Web Apps CI/CD
```
on:
  push:
    branches:
      - main
  pull_request:
    types: [opened, synchronize, reopened, closed]
    branches:
      - main

jobs:
  build_and_deploy_job:
    runs-on: ubuntu-latest
    name: Build and Deploy Job
    steps:
      - uses: actions/checkout@v2
      - name: Build And Deploy
        id: builddeploy
        uses: Azure/static-web-apps-deploy@v1
        with:
          azure_static_web_apps_api_token: ${{ secrets.AZURE_STATIC_WEB_APPS_API_TOKEN }}
          repo_token: ${{ secrets.GITHUB_TOKEN }}
          action: "upload"
          app_location: "/quiz-app" # App source code path
          api_location: ""API source code path optional
          output_location: "dist" #Built app content directory - optional
```

### Sumber Daya Tambahan
- [Dokumentasi Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Dokumentasi GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan layanan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Meskipun kami berupaya untuk mencapai akurasi, harap diketahui bahwa terjemahan otomatis mungkin mengandung kesalahan atau ketidakakuratan. Dokumen asli dalam bahasa aslinya harus dianggap sebagai sumber yang sah. Untuk informasi penting, disarankan menggunakan terjemahan profesional oleh manusia. Kami tidak bertanggung jawab atas kesalahpahaman atau penafsiran yang keliru yang timbul dari penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->