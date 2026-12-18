# క్విజ్‌లు

ఈ క్విజ్‌లు ML పాఠ్యప్రణాళికలో ఉపన్యాసానికి ముందు, తర్వాత నిర్వహించేవి https://aka.ms/ml-beginners

## ప్రాజెక్ట్ సెటప్

```
npm ci
```

Node.js 22.12 లేదా అంతకంటే కొత్త వెర్షన్‌ను ఉపయోగించండి. ఈ యాప్ Vue 3, Vue Router 4, Vue I18n 11లను ఉపయోగిస్తుంది,
మరియు Viteను ఉపయోగిస్తుంది. దీని ప్రొడక్షన్ అవుట్‌పుట్ ఇక్కడే ఉంటుంది `dist`.

### డెవలప్‌మెంట్ కోసం కంపైల్ చేసి, హాట్ రీలోడ్ చేస్తుంది

```
npm run serve
```

### ప్రొడక్షన్ కోసం కంపైల్ చేసి, మినిఫై చేస్తుంది

```
npm run build
```

### ఫైళ్లలోని లింట్ లోపాలను తనిఖీ చేస్తుంది

```
npm run lint
```

ఉపయోగించండి `npm run lint -- --fix` స్వయంచాలక పరిష్కారాలను వర్తింపజేయడానికి.

### క్విజ్ డేటా మరియు లోకేల్ ఫాల్‌బ్యాక్‌ను తనిఖీ చేస్తుంది

```
npm test
```

GitHub Actions వర్క్‌ఫ్లో Node 26ను ఉపయోగిస్తుంది.

### కాన్ఫిగరేషన్‌ను అనుకూలీకరించండి

చూడండి: [Vite కాన్ఫిగరేషన్ సూచన](https://vite.dev/config/). డిప్లాయ్‌మెంట్‌ను
సబ్‌డైరెక్టరీలో చేయడానికి, దీనితో బిల్డ్ చేయండి `npm run build -- --base=/your-path/` మరియు కాన్ఫిగర్ చేయండి
మీ హోస్ట్‌ను అందించేలా `index.html` క్లయింట్ వైపు రూట్‌ల కోసం, ఉదాహరణకు `/quiz/1`.

క్రెడిట్‌లు: ఈ క్విజ్ యాప్ యొక్క అసలు వెర్షన్‌కు ధన్యవాదాలు: https://github.com/arpan45/simple-quiz-vue

## Azureకు డిప్లాయ్ చేయడం

ప్రారంభించడానికి మీకు సహాయపడే దశలవారీ మార్గదర్శకం ఇక్కడ ఉంది:

1. GitHub రిపాజిటరీని ఫోర్క్ చేయండి
మీ స్టాటిక్ వెబ్ యాప్ కోడ్ మీ GitHub రిపాజిటరీలో ఉందని నిర్ధారించుకోండి. ఈ రిపాజిటరీని ఫోర్క్ చేయండి.

2. Azure Static Web Appను సృష్టించండి
- ఒక [Azure ఖాతాను](https://azure.microsoft.com/)
- వెళ్లండి [Azure పోర్టల్‌కు](https://portal.azure.com) 
- “Create a resource”పై క్లిక్ చేసి, “Static Web App” కోసం వెతకండి.
- “Create”పై క్లిక్ చేయండి.

3. Static Web Appను కాన్ఫిగర్ చేయండి
- ప్రాథమిక వివరాలు: సబ్‌స్క్రిప్షన్: మీ Azure సబ్‌స్క్రిప్షన్‌ను ఎంచుకోండి.
- రిసోర్స్ గ్రూప్: కొత్త రిసోర్స్ గ్రూప్‌ను సృష్టించండి లేదా ఇప్పటికే ఉన్నదాన్ని ఉపయోగించండి.
- పేరు: మీ స్టాటిక్ వెబ్ యాప్‌కు ఒక పేరును ఇవ్వండి.
- ప్రాంతం: మీ వినియోగదారులకు అత్యంత దగ్గరగా ఉన్న ప్రాంతాన్ని ఎంచుకోండి.

- #### డిప్లాయ్‌మెంట్ వివరాలు:
- మూలం: “GitHub”ను ఎంచుకోండి.
- GitHub ఖాతా: మీ GitHub ఖాతాను యాక్సెస్ చేయడానికి Azureకు అనుమతి ఇవ్వండి.
- సంస్థ: మీ GitHub సంస్థను ఎంచుకోండి.
- రిపాజిటరీ: మీ స్టాటిక్ వెబ్ యాప్ ఉన్న రిపాజిటరీని ఎంచుకోండి.
- బ్రాంచ్: మీరు డిప్లాయ్ చేయాలనుకుంటున్న బ్రాంచ్‌ను ఎంచుకోండి.

- #### బిల్డ్ వివరాలు:
- బిల్డ్ ప్రీసెట్‌లు: మీ యాప్ నిర్మించిన ఫ్రేమ్‌వర్క్‌ను ఎంచుకోండి (ఉదా., React, Angular, Vue మొదలైనవి.).
- యాప్ స్థానం: మీ యాప్ కోడ్ ఉన్న ఫోల్డర్‌ను సూచించండి (ఉదా., / అది రూట్‌లో ఉంటే).
- API స్థానం: మీకు API ఉంటే, దాని స్థానాన్ని సూచించండి (ఐచ్ఛికం).
- అవుట్‌పుట్ స్థానం: బిల్డ్ అవుట్‌పుట్ రూపొందించే ఫోల్డర్‌ను సూచించండి (ఉదా., build లేదా dist).

4. సమీక్షించి సృష్టించండి
మీ సెట్టింగ్‌లను సమీక్షించి, “Create”పై క్లిక్ చేయండి. Azure అవసరమైన వనరులను సెటప్ చేసి, మీ రిపాజిటరీలో GitHub Actions వర్క్‌ఫ్లోను సృష్టిస్తుంది.

5. GitHub Actions వర్క్‌ఫ్లో
Azure మీ రిపాజిటరీలో GitHub Actions వర్క్‌ఫ్లో ఫైల్‌ను స్వయంచాలకంగా సృష్టిస్తుంది (.github/workflows/azure-static-web-apps-<name>.yml). ఈ వర్క్‌ఫ్లో బిల్డ్ మరియు డిప్లాయ్‌మెంట్ ప్రక్రియను నిర్వహిస్తుంది.

6. డిప్లాయ్‌మెంట్‌ను పర్యవేక్షించండి
మీ GitHub రిపాజిటరీలోని “Actions” ట్యాబ్‌కు వెళ్లండి.
ఒక వర్క్‌ఫ్లో నడుస్తూ కనిపించాలి. ఈ వర్క్‌ఫ్లో మీ స్టాటిక్ వెబ్ యాప్‌ను బిల్డ్ చేసి Azureకు డిప్లాయ్ చేస్తుంది.
వర్క్‌ఫ్లో పూర్తయిన తర్వాత, మీ యాప్ అందించిన Azure URLలో ప్రత్యక్షమవుతుంది.

### ఉదాహరణ వర్క్‌ఫ్లో ఫైల్

GitHub Actions వర్క్‌ఫ్లో ఫైల్ ఎలా ఉండవచ్చో ఒక ఉదాహరణ ఇక్కడ ఉంది:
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

### అదనపు వనరులు
- [Azure Static Web Apps డాక్యుమెంటేషన్](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions డాక్యుమెంటేషన్](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->