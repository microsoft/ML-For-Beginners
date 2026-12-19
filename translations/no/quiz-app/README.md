# Quizzer

Disse quizene er quizene før og etter forelesning for ML-pensumet ved https://aka.ms/ml-beginners

## Prosjektoppsett

```
npm ci
```

Bruk Node.js 22.12 eller nyere. Appen bruker Vue 3, Vue Router 4, Vue I18n 11,
og Vite. Produksjonsutdataene ligger fortsatt i `dist`.

### Kompilerer og hurtiglaster for utvikling

```
npm run serve
```

### Kompilerer og minifiserer for produksjon

```
npm run build
```

### Linting av filer

```
npm run lint
```

Bruk `npm run lint -- --fix` for å bruke automatiske rettelser.

### Kontrollerer quizdata og reserveinnstillinger for språk

```
npm test
```

GitHub Actions-arbeidsflyten bruker Node 26.

### Tilpass konfigurasjonen

Se [referansen for Vite-konfigurasjon](https://vite.dev/config/). For en distribusjon
i en undermappe, bygg med `npm run build -- --base=/your-path/` og konfigurer
verten din til å levere `index.html` for ruter på klientsiden, for eksempel `/quiz/1`.

Krediteringer: Takk til den opprinnelige versjonen av denne quizappen: https://github.com/arpan45/simple-quiz-vue

## Distribuere til Azure

Her er en trinnvis veiledning som hjelper deg i gang:

1. Lag en fork av et GitHub-repositorium
Sørg for at koden for den statiske nettappen ligger i GitHub-repositoriet ditt. Lag en fork av dette repositoriet.

2. Opprett en Azure Static Web App
- Opprett en [Azure-konto](https://azure.microsoft.com/)
- Gå til [Azure-portalen](https://portal.azure.com) 
- Klikk på «Opprett en ressurs», og søk etter «Static Web App».
- Klikk på «Opprett».

3. Konfigurer Static Web App
- Grunnleggende: Abonnement: Velg Azure-abonnementet ditt.
- Ressursgruppe: Opprett en ny ressursgruppe eller bruk en eksisterende.
- Navn: Angi et navn for den statiske nettappen.
- Region: Velg regionen som ligger nærmest brukerne dine.

- #### Distribusjonsdetaljer:
- Kilde: Velg «GitHub».
- GitHub-konto: Gi Azure tilgang til GitHub-kontoen din.
- Organisasjon: Velg GitHub-organisasjonen din.
- Repositorium: Velg repositoriet som inneholder den statiske nettappen din.
- Gren: Velg grenen du vil distribuere fra.

- #### Byggdetaljer:
- Forhåndsinnstillinger for bygg: Velg rammeverket appen din er bygget med (f.eks. React, Angular, Vue osv.).
- Appplassering: Angi mappen som inneholder appkoden din (f.eks. / hvis den ligger i rotmappen).
- API-plassering: Hvis du har et API, angir du plasseringen (valgfritt).
- Utdataenes plassering: Angi mappen der byggeutdataene genereres (f.eks. build eller dist).

4. Se gjennom og opprett
Se gjennom innstillingene, og klikk på «Opprett». Azure konfigurerer de nødvendige ressursene og oppretter en GitHub Actions-arbeidsflyt i repositoriet ditt.

5. GitHub Actions-arbeidsflyt
Azure oppretter automatisk en GitHub Actions-arbeidsflytfil i repositoriet ditt (.github/workflows/azure-static-web-apps-<name>.yml). Denne arbeidsflyten håndterer bygge- og distribusjonsprosessen.

6. Overvåk distribusjonen
Gå til fanen «Actions» i GitHub-repositoriet ditt.
Du skal se en arbeidsflyt som kjører. Denne arbeidsflyten bygger og distribuerer den statiske nettappen din til Azure.
Når arbeidsflyten er fullført, er appen din tilgjengelig på den oppgitte Azure-URL-en.

### Eksempelfil for arbeidsflyt

Her er et eksempel på hvordan GitHub Actions-arbeidsflytfilen kan se ut:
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

### Flere ressurser
- [Dokumentasjon for Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Dokumentasjon for GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->