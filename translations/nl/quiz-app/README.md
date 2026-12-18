# Quizzen

Deze quizzen zijn de quizzen vóór en na de colleges voor het ML-curriculum op https://aka.ms/ml-beginners

## Project instellen

```
npm ci
```

Gebruik Node.js 22.12 of nieuwer. De app gebruikt Vue 3, Vue Router 4, Vue I18n 11,
en Vite. De productie-uitvoer blijft in `dist`.

### Compileren en hot reloading voor ontwikkeling

```
npm run serve
```

### Compileren en minificeren voor productie

```
npm run build
```

### Bestanden linten

```
npm run lint
```

Gebruik `npm run lint -- --fix` om automatische correcties toe te passen.

### Controleert quizgegevens en de terugvalinstelling voor locales

```
npm test
```

De GitHub Actions-workflow gebruikt Node 26.

### Configuratie aanpassen

Zie de [referentie voor de Vite-configuratie](https://vite.dev/config/). Voor een implementatie
in een subdirectory, bouw je met `npm run build -- --base=/your-path/` en configureer je
je host om `index.html` te serveren voor client-side-routes zoals `/quiz/1`.

Dankbetuigingen: met dank aan de oorspronkelijke versie van deze quiz-app: https://github.com/arpan45/simple-quiz-vue

## Implementeren op Azure

Hier volgt een stapsgewijze handleiding om je op weg te helpen:

1. Fork een GitHub-repository
Zorg ervoor dat de code van je statische webapp in je GitHub-repository staat. Fork deze repository.

2. Een Azure Static Web App maken
- Maak een [Azure-account](https://azure.microsoft.com/)
- Ga naar de [Azure-portal](https://portal.azure.com) 
- Klik op ‘Een resource maken’ en zoek naar ‘Static Web App’.
- Klik op ‘Maken’.

3. De Static Web App configureren
- Basisbeginselen: Abonnement: Selecteer je Azure-abonnement.
- Resourcegroep: Maak een nieuwe resourcegroep of gebruik een bestaande.
- Naam: Geef je statische webapp een naam.
- Regio: Kies de regio die het dichtst bij je gebruikers ligt.

- #### Implementatiedetails:
- Bron: Selecteer ‘GitHub’.
- GitHub-account: Geef Azure toestemming voor toegang tot je GitHub-account.
- Organisatie: Selecteer je GitHub-organisatie.
- Repository: Kies de repository met je statische webapp.
- Branch: Selecteer de branch van waaruit je wilt implementeren.

- #### Buildgegevens:
- Buildvoorinstellingen: Kies het framework waarmee je app is gebouwd (bijv. React, Angular, Vue, enz.).
- App-locatie: Geef de map op met de code van je app (bijv. / als deze zich in de hoofdmap bevindt).
- API-locatie: Geef de locatie op als je een API hebt (optioneel).
- Uitvoermap: Geef de map op waarin de builduitvoer wordt gegenereerd (bijv. build of dist).

4. Controleren en maken
Controleer je instellingen en klik op ‘Maken’. Azure stelt de benodigde resources in en maakt een GitHub Actions-workflow aan in je repository.

5. GitHub Actions-workflow
Azure maakt automatisch een GitHub Actions-workflowbestand aan in je repository (.github/workflows/azure-static-web-apps-<name>.yml). Deze workflow verzorgt het build- en implementatieproces.

6. De implementatie volgen
Ga naar het tabblad ‘Actions’ in je GitHub-repository.
Je zou een workflow moeten zien die wordt uitgevoerd. Deze workflow bouwt en implementeert je statische webapp op Azure.
Zodra de workflow is voltooid, is je app beschikbaar via de opgegeven Azure-URL.

### Voorbeeld van een workflowbestand

Zo zou het GitHub Actions-workflowbestand er bijvoorbeeld uit kunnen zien:
naam: Azure Static Web Apps CI/CD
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

### Aanvullende bronnen
- [Documentatie voor Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Documentatie voor GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->