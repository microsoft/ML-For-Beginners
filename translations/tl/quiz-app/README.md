# Mga Pagsusulit

Ang mga pagsusulit na ito ay ang mga pagsusulit bago at pagkatapos ng lektura para sa kurikulum ng ML sa https://aka.ms/ml-beginners

## Pagse-set up ng proyekto

```
npm ci
```

Gumamit ng Node.js 22.12 o mas bago. Ginagamit ng app ang Vue 3, Vue Router 4, Vue I18n 11,
at Vite. Nananatili sa `dist`.

### Nagko-compile at nagre-reload nang mabilis para sa development

```
npm run serve
```

### Nagko-compile at nagpapaliit ng output para sa production

```
npm run build
```

### Sinusuri ang mga file gamit ang lint

```
npm run lint
```

Gamitin ang `npm run lint -- --fix` upang awtomatikong maglapat ng mga pag-aayos.

### Sinusuri ang data ng pagsusulit at fallback ng locale

```
npm test
```

Ginagamit ng workflow ng GitHub Actions ang Node 26.

### I-customize ang configuration

Tingnan ang [Sanggunian sa configuration ng Vite](https://vite.dev/config/). Para sa pag-deploy
sa isang subdirectory, buuin gamit ang `npm run build -- --base=/your-path/` at i-configure
ang iyong host para ihatid ang `index.html` para sa mga ruta sa panig ng kliyente gaya ng `/quiz/1`.

Mga Pasasalamat: Salamat sa orihinal na bersyon ng quiz app na ito: https://github.com/arpan45/simple-quiz-vue

## Pag-deploy sa Azure

Narito ang sunud-sunod na gabay para makapagsimula ka:

1. I-fork ang isang GitHub repository
Tiyaking nasa iyong GitHub repository ang code ng static web app mo. I-fork ang repository na ito.

2. Gumawa ng Azure Static Web App
- Gumawa ng [Azure account](https://azure.microsoft.com/)
- Pumunta sa [Azure portal](https://portal.azure.com) 
- I-click ang “Create a resource” at hanapin ang “Static Web App”.
- I-click ang “Create”.

3. I-configure ang Static Web App
- Mga Pangunahing Kaalaman: Subscription: Piliin ang iyong subscription sa Azure.
- Resource Group: Gumawa ng bagong resource group o gumamit ng dati nang isa.
- Pangalan: Magbigay ng pangalan para sa iyong static web app.
- Rehiyon: Piliin ang rehiyong pinakamalapit sa iyong mga user.

- #### Mga Detalye ng Deployment:
- Pinagmulan: Piliin ang “GitHub”.
- GitHub Account: Pahintulutan ang Azure na i-access ang iyong GitHub account.
- Organization: Piliin ang iyong organisasyon sa GitHub.
- Repository: Piliin ang repository na naglalaman ng iyong static web app.
- Branch: Piliin ang branch kung saan mo gustong mag-deploy.

- #### Mga Detalye ng Build:
- Mga Build Preset: Piliin ang framework na ginamit sa paggawa ng iyong app (hal., React, Angular, Vue, atbp.).
- Lokasyon ng App: Tukuyin ang folder na naglalaman ng code ng iyong app (hal., / kung nasa root ito).
- Lokasyon ng API: Kung mayroon kang API, tukuyin ang lokasyon nito (opsyonal).
- Lokasyon ng Output: Tukuyin ang folder kung saan ginagawa ang output ng build (hal., build o dist).

4. Suriin at Gumawa
Suriin ang iyong mga setting at i-click ang “Create”. Ise-set up ng Azure ang mga kinakailangang resource at gagawa ng workflow ng GitHub Actions sa iyong repository.

5. Workflow ng GitHub Actions
Awtomatikong gagawa ang Azure ng file ng workflow ng GitHub Actions sa iyong repository (.github/workflows/azure-static-web-apps-<name>.yml). Hahawakan ng workflow na ito ang proseso ng build at deployment.

6. Subaybayan ang Deployment
Pumunta sa tab na “Actions” sa iyong GitHub repository.
Dapat may makita kang tumatakbong workflow. Bubuuin at ide-deploy ng workflow na ito ang iyong static web app sa Azure.
Kapag nakumpleto na ang workflow, magiging live ang iyong app sa ibinigay na Azure URL.

### Halimbawang Workflow File

Narito ang halimbawa ng maaaring hitsura ng file ng workflow ng GitHub Actions:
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

### Karagdagang Mga Mapagkukunan
- [Dokumentasyon ng Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Dokumentasyon ng GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->