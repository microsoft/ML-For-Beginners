# Viktoriinid

Need viktoriinid on ML-i õppekava loengueelne ja -järgne viktoriin aadressil https://aka.ms/ml-beginners

## Projekti seadistamine

```
npm ci
```

Kasutage Node.js-i versiooni 22.12 või uuemat. Rakendus kasutab Vue 3, Vue Router 4 ja Vue I18n 11,
ning Vite'i. Tootmisväljund jääb kausta `dist`.

### Kompileerib ja laadib arenduseks kuumalt uuesti

```
npm run serve
```

### Kompileerib ja minimeerib tootmiseks

```
npm run build
```

### Kontrollib faile linteriga

```
npm run lint
```

Kasutage käsku `npm run lint -- --fix` automaatsete paranduste rakendamiseks.

### Kontrollib viktoriini andmeid ja lokaatide varuvarianti

```
npm test
```

GitHub Actionsi töövoog kasutab Node 26.

### Konfiguratsiooni kohandamine

Vaadake [Vite'i konfiguratsiooni viide](https://vite.dev/config/). Alamkataloogi juurutamiseks
kompileerige käsuga `npm run build -- --base=/your-path/` ja seadistage
oma host serveerima `index.html` kliendipoolsete marsruutide jaoks, näiteks `/quiz/1`.

Tänuavaldused: aitäh selle viktoriinirakenduse algse versiooni autoritele: https://github.com/arpan45/simple-quiz-vue

## Azure'i juurutamine

Siin on samm-sammuline juhend, mis aitab teil alustada:

1. Harutage GitHubi hoidla
Veenduge, et teie staatilise veebirakenduse kood asub GitHubi hoidlas. Harutage see hoidla.

2. Looge Azure'i staatiline veebirakendus
- Looge [Azure'i konto](https://azure.microsoft.com/)
- Avage [Azure'i portaal](https://portal.azure.com) 
- Klõpsake „Loo ressurss” ja otsige „Static Web App”.
- Klõpsake „Loo”.

3. Seadistage staatiline veebirakendus
- Põhiteave: tellimus: valige oma Azure'i tellimus.
- Ressursirühm: looge uus ressursirühm või kasutage olemasolevat.
- Nimi: sisestage staatilise veebirakenduse nimi.
- Piirkond: valige kasutajatele lähim piirkond.

- #### Juurutuse üksikasjad:
- Allikas: valige „GitHub”.
- GitHubi konto: andke Azure'ile luba oma GitHubi kontole juurde pääseda.
- Organisatsioon: valige oma GitHubi organisatsioon.
- Hoidla: valige staatilist veebirakendust sisaldav hoidla.
- Harukontor: valige harukontor, millest soovite juurutada.

- #### Järgu üksikasjad:
- Järgu eelseadistused: valige raamistik, millega teie rakendus on loodud (nt React, Angular, Vue jne.).
- Rakenduse asukoht: määrake kaust, mis sisaldab teie rakenduse koodi (nt / kui see asub juurkaustas).
- API asukoht: kui teil on API, määrake selle asukoht (valikuline).
- Väljundi asukoht: määrake kaust, kuhu järgu väljund luuakse (nt build või dist).

4. Vaadake üle ja looge
Vaadake seaded üle ja klõpsake „Loo”. Azure seadistab vajalikud ressursid ja loob teie hoidlasse GitHub Actionsi töövoo.

5. GitHub Actionsi töövoog
Azure loob teie hoidlasse automaatselt GitHub Actionsi töövoofaili (.github/workflows/azure-static-web-apps-<name>.yml). See töövoog haldab järgu loomist ja juurutamist.

6. Jälgige juurutamist
Avage oma GitHubi hoidlas vahekaart „Actions”.
Peaksite nägema töötavat töövoogu. See töövoog koostab ja juurutab teie staatilise veebirakenduse Azure'i.
Kui töövoog on lõpule jõudnud, on teie rakendus antud Azure'i URL-il kättesaadav.

### Töövoofaili näide

Siin on näide sellest, milline võiks GitHub Actionsi töövoofail välja näha:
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

### Lisaressursid
- [Azure Static Web Appsi dokumentatsioon](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actionsi dokumentatsioon](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->