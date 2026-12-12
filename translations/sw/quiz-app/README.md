# Maswali ya kujipima

Maswali haya ya kujipima ni ya kabla na baada ya mihadhara katika mtaala wa ML wa https://aka.ms/ml-beginners

## Usanidi wa mradi

```
npm ci
```

Tumia Node.js 22.12 au toleo jipya zaidi. Programu hii inatumia Vue 3, Vue Router 4, Vue I18n 11,
na Vite. Matokeo yake ya uzalishaji hubaki kwenye `dist`.

### Hukompili na kupakia upya kiotomatiki kwa ajili ya usanidi

```
npm run serve
```

### Hukompili na kupunguza ukubwa kwa ajili ya uzalishaji

```
npm run build
```

### Hukagua faili

```
npm run lint
```

Tumia `npm run lint -- --fix` ili kutumia marekebisho ya kiotomatiki.

### Hukagua data ya maswali na mbadala wa lugha

```
npm test
```

### Geuza kukufaa usanidi

Tazama [marejeleo ya usanidi wa Vite](https://vite.dev/config/). Kwa ajili ya uchapishaji
katika saraka ndogo, jenga kwa kutumia `npm run build -- --base=/your-path/` na usanidi
mwenyeji wako ahudumie `index.html` kwa njia za upande wa mteja kama vile `/quiz/1`.

Shukrani: Asante kwa toleo la awali la programu hii ya maswali: https://github.com/arpan45/simple-quiz-vue

## Kuchapisha kwenye Azure

Huu hapa mwongozo wa hatua kwa hatua wa kukusaidia kuanza:

1. Fanya fork ya hazina ya GitHub
Hakikisha msimbo wa programu yako tuli ya wavuti uko kwenye hazina yako ya GitHub. Fanya fork ya hazina hii.

2. Unda Azure Static Web App
- Unda na [akaunti ya Azure](http://azure.microsoft.com)
- Nenda kwenye [Azure portal](https://portal.azure.com) 
- Bofya “Create a resource” na utafute “Static Web App”.
- Bofya “Create”.

3. Sanidi Static Web App
- Misingi: Usajili: Chagua usajili wako wa Azure.
- Kikundi cha rasilimali: Unda kikundi kipya cha rasilimali au tumia kilichopo.
- Jina: Weka jina la programu yako tuli ya wavuti.
- Eneo: Chagua eneo lililo karibu zaidi na watumiaji wako.

- #### Maelezo ya uchapishaji:
- Chanzo: Chagua “GitHub”.
- Akaunti ya GitHub: Iidhinishe Azure kufikia akaunti yako ya GitHub.
- Shirika: Chagua shirika lako la GitHub.
- Hazina: Chagua hazina iliyo na programu yako tuli ya wavuti.
- Tawi: Chagua tawi unalotaka kuchapisha kutoka kwake.

- #### Maelezo ya ujenzi:
- Mipangilio ya awali ya ujenzi: Chagua mfumo ambao programu yako imejengwa kwa kutumia (k.m., React, Angular, Vue, n.k.).
- Mahali pa programu: Bainisha folda iliyo na msimbo wa programu yako (k.m., / ikiwa iko kwenye mzizi).
- Mahali pa API: Ikiwa una API, bainisha mahali ilipo (si lazima).
- Mahali pa matokeo: Bainisha folda ambamo matokeo ya ujenzi huzalishwa (k.m., build au dist).

4. Kagua na Unda
Kagua mipangilio yako na ubofye “Create”. Azure itasanidi rasilimali zinazohitajika na kuunda mtiririko wa kazi wa GitHub Actions kwenye hazina yako.

5. Mtiririko wa Kazi wa GitHub Actions
Azure itaunda kiotomatiki faili ya mtiririko wa kazi wa GitHub Actions kwenye hazina yako (.github/workflows/azure-static-web-apps-<name>.yml). Mtiririko huu wa kazi utashughulikia mchakato wa ujenzi na uchapishaji.

6. Fuatilia Uchapishaji
Nenda kwenye kichupo cha “Actions” katika hazina yako ya GitHub.
Unapaswa kuona mtiririko wa kazi ukiendelea. Mtiririko huu utajenga na kuchapisha programu yako tuli ya wavuti kwenye Azure.
Mtiririko wa kazi utakapokamilika, programu yako itapatikana kwenye URL ya Azure uliyopewa.

### Mfano wa Faili ya Mtiririko wa Kazi

Huu hapa mfano wa jinsi faili ya mtiririko wa kazi wa GitHub Actions inavyoweza kuonekana:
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

### Nyenzo Zaidi
- [Nyaraka za Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Nyaraka za GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->