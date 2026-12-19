# Quizzer

Disse quizzer er quizzerne før og efter forelæsningen for ML-pensummet på https://aka.ms/ml-beginners

## Projektopsætning

```
npm ci
```

Brug Node.js 22.12 eller nyere. Appen bruger Vue 3, Vue Router 4, Vue I18n 11,
og Vite. Produktionsbuildet placeres fortsat i `dist`.

### Kompilerer og genindlæser automatisk under udvikling

```
npm run serve
```

### Kompilerer og minificerer til produktion

```
npm run build
```

### Kontrollerer filer med lint

```
npm run lint
```

Brug `npm run lint -- --fix` til at anvende automatiske rettelser.

### Kontrollerer quizdata og fallback for lokalitet

```
npm test
```

GitHub Actions-workflowet bruger Node 26.

### Tilpas konfigurationen

Se [referencen til Vite-konfiguration](https://vite.dev/config/). Ved udrulning
i en undermappe skal du bygge med `npm run build -- --base=/your-path/` og konfigurere
din vært til at levere `index.html` til klientbaserede ruter som `/quiz/1`.

Tak til den oprindelige version af denne quizapp: https://github.com/arpan45/simple-quiz-vue

## Udrulning til Azure

Her er en trinvis vejledning, der hjælper dig i gang:

1. Opret en fork af et GitHub-repository
Sørg for, at koden til din statiske webapp ligger i dit GitHub-repository. Opret en fork af dette repository.

2. Opret en Azure Static Web App
- Opret en [Azure-konto](https://azure.microsoft.com/)
- Gå til [Azure-portalen](https://portal.azure.com) 
- Klik på “Opret en ressource”, og søg efter “Static Web App”.
- Klik på “Opret”.

3. Konfigurer Static Web App
- Grundlæggende: Abonnement: Vælg dit Azure-abonnement.
- Ressourcegruppe: Opret en ny ressourcegruppe, eller brug en eksisterende.
- Navn: Angiv et navn til din statiske webapp.
- Område: Vælg det område, der ligger nærmest dine brugere.

- #### Udrulningsoplysninger:
- Kilde: Vælg “GitHub”.
- GitHub-konto: Giv Azure adgang til din GitHub-konto.
- Organisation: Vælg din GitHub-organisation.
- Repository: Vælg det repository, der indeholder din statiske webapp.
- Gren: Vælg den gren, du vil udrulle fra.

- #### Buildoplysninger:
- Buildforudindstillinger: Vælg det framework, din app er bygget med (f.eks. React, Angular, Vue osv.).
- Appplacering: Angiv mappen, der indeholder din appkode (f.eks. / hvis den ligger i roden).
- API-placering: Angiv placeringen, hvis du har en API (valgfrit).
- Outputplacering: Angiv mappen, hvor buildoutputtet genereres (f.eks. build eller dist).

4. Gennemse og opret
Gennemse indstillingerne, og klik på “Opret”. Azure konfigurerer de nødvendige ressourcer og opretter et GitHub Actions-workflow i dit repository.

5. GitHub Actions-workflow
Azure opretter automatisk en GitHub Actions-workflowfil i dit repository (.github/workflows/azure-static-web-apps-<name>.yml). Dette workflow håndterer build- og udrulningsprocessen.

6. Overvåg udrulningen
Gå til fanen “Actions” i dit GitHub-repository.
Du bør kunne se et workflow, der kører. Dette workflow bygger og udruller din statiske webapp til Azure.
Når workflowet er fuldført, vil din app være tilgængelig på den angivne Azure-URL.

### Eksempelfil til workflow

Her er et eksempel på, hvordan GitHub Actions-workflowfilen kan se ud:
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

### Yderligere ressourcer
- [Dokumentation til Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Dokumentation til GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->