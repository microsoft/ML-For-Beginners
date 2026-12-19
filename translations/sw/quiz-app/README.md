# Maswali ya chemsha bongo

Maswali haya ya chemsha bongo ni ya kabla na baada ya mihadhara kwa mtaala wa ML katika https://aka.ms/ml-beginners

## Usanidi wa mradi

```
npm ci
```

Tumia Node.js 22.12 au toleo jipya zaidi. Programu hii hutumia Vue 3, Vue Router 4, Vue I18n 11,
na Vite. Matokeo yake ya uzalishaji hubaki katika `dist`.

### Kompili na upakiaji upya wa moja kwa moja kwa ajili ya uendelezaji

```
npm run serve
```

### Kompili na punguza ukubwa kwa ajili ya uzalishaji

```
npm run build
```

### Kagua faili kwa kutumia linter

```
npm run lint
```

Tumia `npm run lint -- --fix` kutekeleza marekebisho ya kiotomatiki.

### Hukagua data ya maswali ya chemsha bongo na mbadala wa lugha

```
npm test
```

Mtiririko wa kazi wa GitHub Actions hutumia Node 26.

### Geuza usanidi upendavyo

Tazama [marejeleo ya usanidi wa Vite](https://vite.dev/config/). Kwa ajili ya uwekaji
ndani ya saraka ndogo, tengeneza muundo kwa kutumia `npm run build -- --base=/your-path/` na usanidi
mwenyeji wako atoe `index.html` kwa njia za upande wa mteja kama vile `/quiz/1`.

Shukrani: Asante kwa toleo asilia la programu hii ya maswali ya chemsha bongo: https://github.com/arpan45/simple-quiz-vue

## Kuweka kwenye Azure

Huu hapa mwongozo wa hatua kwa hatua wa kukusaidia kuanza:

1. Tengeneza nakala ya hazina ya GitHub
Hakikisha msimbo wa programu yako tuli ya wavuti uko kwenye hazina yako ya GitHub. Tengeneza nakala ya hazina hii.

2. Unda Azure Static Web App
- Unda [akaunti ya Azure](https://azure.microsoft.com/)
- Nenda kwenye [Azure portal](https://portal.azure.com) 
- Bofya “Create a resource” na utafute “Static Web App”.
- Bofya “Create”.

3. Sanidi Static Web App
- Misingi: Usajili: Chagua usajili wako wa Azure.
- Kikundi cha rasilimali: Unda kikundi kipya cha rasilimali au tumia kilichopo.
- Jina: Weka jina la programu yako tuli ya wavuti.
- Eneo: Chagua eneo lililo karibu zaidi na watumiaji wako.

- #### Maelezo ya uwekaji:
- Chanzo: Chagua “GitHub”.
- Akaunti ya GitHub: Ipe Azure ruhusa ya kufikia akaunti yako ya GitHub.
- Shirika: Chagua shirika lako la GitHub.
- Hazina: Chagua hazina iliyo na programu yako tuli ya wavuti.
- Tawi: Chagua tawi unalotaka kutumia kuweka programu.

- #### Maelezo ya ujenzi:
- Mipangilio ya awali ya ujenzi: Chagua mfumo ambao programu yako imetengenezwa nao (kwa mfano, React, Angular, Vue, n.k.).
- Mahali pa programu: Bainisha folda iliyo na msimbo wa programu yako (kwa mfano, / ikiwa iko kwenye saraka kuu).
- Mahali pa API: Ikiwa una API, bainisha mahali ilipo (si lazima).
- Mahali pa matokeo: Bainisha folda ambamo matokeo ya ujenzi huzalishwa (kwa mfano, build au dist).

4. Kagua na Unda
Kagua mipangilio yako na ubofye “Create”. Azure itasanidi rasilimali zinazohitajika na kuunda mtiririko wa kazi wa GitHub Actions katika hazina yako.

5. Mtiririko wa Kazi wa GitHub Actions
Azure itaunda kiotomatiki faili ya mtiririko wa kazi wa GitHub Actions katika hazina yako (.github/workflows/azure-static-web-apps-<name>.yml). Mtiririko huu wa kazi utashughulikia mchakato wa ujenzi na uwekaji.

6. Fuatilia Uwekaji
Nenda kwenye kichupo cha “Actions” katika hazina yako ya GitHub.
Unapaswa kuona mtiririko wa kazi ukiendelea. Mtiririko huu wa kazi utajenga na kuweka programu yako tuli ya wavuti kwenye Azure.
Mtiririko wa kazi utakapokamilika, programu yako itakuwa hewani kwenye URL ya Azure uliyopewa.

### Mfano wa Faili ya Mtiririko wa Kazi

Huu hapa mfano wa jinsi faili ya mtiririko wa kazi wa GitHub Actions inavyoweza kuonekana:
jina: Azure Static Web Apps CI/CD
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

### Nyenzo za Ziada
- [Nyaraka za Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Nyaraka za GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->