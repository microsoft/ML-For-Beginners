# Kuiz

Kuiz ini ialah kuiz sebelum dan selepas kuliah untuk kurikulum ML di https://aka.ms/ml-beginners

## Persediaan projek

```
npm ci
```

Gunakan Node.js 22.12 atau yang lebih baharu. Aplikasi ini menggunakan Vue 3, Vue Router 4, Vue I18n 11,
dan Vite. Output pengeluarannya kekal dalam `dist`.

### Kompil dan muat semula secara langsung untuk pembangunan

```
npm run serve
```

### Kompil dan minifikasikan untuk pengeluaran

```
npm run build
```

### Lint fail

```
npm run lint
```

Gunakan `npm run lint -- --fix` untuk menggunakan pembaikan automatik.

### Semak data kuiz dan sandaran lokal

```
npm test
```

Aliran kerja GitHub Actions menggunakan Node 26.

### Sesuaikan konfigurasi

Lihat [rujukan konfigurasi Vite](https://vite.dev/config/). Untuk penggunaan
di bawah subdirektori, bina dengan `npm run build -- --base=/your-path/` dan konfigurasikan
hos anda untuk menyediakan `index.html` bagi laluan sisi klien seperti `/quiz/1`.

Penghargaan: Terima kasih kepada versi asal aplikasi kuiz ini: https://github.com/arpan45/simple-quiz-vue

## Pengedaran ke Azure

Berikut ialah panduan langkah demi langkah untuk membantu anda bermula:

1. Fork repositori GitHub
Pastikan kod aplikasi web statik anda berada dalam repositori GitHub anda. Fork repositori ini.

2. Cipta Azure Static Web App
- Cipta [akaun Azure](https://azure.microsoft.com/)
- Pergi ke [portal Azure](https://portal.azure.com) 
- Klik “Create a resource” dan cari “Static Web App”.
- Klik “Create”.

3. Konfigurasikan Static Web App
- Asas: Langganan: Pilih langganan Azure anda.
- Kumpulan Sumber: Cipta kumpulan sumber baharu atau gunakan yang sedia ada.
- Nama: Berikan nama untuk aplikasi web statik anda.
- Rantau: Pilih rantau yang paling hampir dengan pengguna anda.

- #### Butiran Pengedaran:
- Sumber: Pilih “GitHub”.
- Akaun GitHub: Berikan kebenaran kepada Azure untuk mengakses akaun GitHub anda.
- Organisasi: Pilih organisasi GitHub anda.
- Repositori: Pilih repositori yang mengandungi aplikasi web statik anda.
- Cawangan: Pilih cawangan yang ingin anda gunakan untuk pengedaran.

- #### Butiran Binaan:
- Pratetap Binaan: Pilih rangka kerja yang digunakan untuk membina aplikasi anda (contohnya, React, Angular, Vue dan sebagainya.).
- Lokasi Aplikasi: Tentukan folder yang mengandungi kod aplikasi anda (contohnya, / jika ia berada di direktori akar).
- Lokasi API: Jika anda mempunyai API, tentukan lokasinya (pilihan).
- Lokasi Output: Tentukan folder tempat output binaan dijana (contohnya, build atau dist).

4. Semak dan Cipta
Semak tetapan anda dan klik “Create”. Azure akan menyediakan sumber yang diperlukan dan mencipta aliran kerja GitHub Actions dalam repositori anda.

5. Aliran Kerja GitHub Actions
Azure akan mencipta fail aliran kerja GitHub Actions secara automatik dalam repositori anda (.github/workflows/azure-static-web-apps-<name>.yml). Aliran kerja ini akan mengendalikan proses binaan dan pengedaran.

6. Pantau Pengedaran
Pergi ke tab “Actions” dalam repositori GitHub anda.
Anda sepatutnya melihat aliran kerja sedang berjalan. Aliran kerja ini akan membina dan mengedarkan aplikasi web statik anda ke Azure.
Setelah aliran kerja selesai, aplikasi anda akan tersedia pada URL Azure yang diberikan.

### Contoh Fail Aliran Kerja

Berikut ialah contoh rupa fail aliran kerja GitHub Actions:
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

### Sumber Tambahan
- [Dokumentasi Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Dokumentasi GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Penafian**:
Dokumen ini telah diterjemahkan menggunakan perkhidmatan terjemahan AI [Co-op Translator](https://github.com/Azure/co-op-translator). Walaupun kami berusaha untuk ketepatan, sila ambil maklum bahawa terjemahan automatik mungkin mengandungi kesilapan atau ketidaktepatan. Dokumen asal dalam bahasa asalnya harus dianggap sebagai sumber yang sahih. Untuk maklumat penting, terjemahan oleh manusia profesional adalah disyorkan. Kami tidak bertanggungjawab terhadap sebarang salah faham atau salah tafsir yang timbul daripada penggunaan terjemahan ini.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->