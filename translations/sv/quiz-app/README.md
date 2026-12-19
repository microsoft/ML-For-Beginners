# Frågesporter

Dessa frågesporter är frågesporterna före och efter föreläsningarna för ML-läroplanen på https://aka.ms/ml-beginners

## Projektkonfiguration

```
npm ci
```

Använd Node.js 22.12 eller senare. Appen använder Vue 3, Vue Router 4, Vue I18n 11,
och Vite. Produktionsbygget finns kvar i `dist`.

### Kompilerar och laddar om automatiskt under utveckling

```
npm run serve
```

### Kompilerar och minifierar för produktion

```
npm run build
```

### Lintar filer

```
npm run lint
```

Använd `npm run lint -- --fix` för att tillämpa automatiska korrigeringar.

### Kontrollerar frågedata och reservspråk

```
npm test
```

GitHub Actions-arbetsflödet använder Node 26.

### Anpassa konfigurationen

Se [referensen för Vite-konfiguration](https://vite.dev/config/). För driftsättning
i en underkatalog bygger du med `npm run build -- --base=/your-path/` och konfigurerar
din värd att hantera `index.html` för rutter på klientsidan, till exempel `/quiz/1`.

Tack: Tack till den ursprungliga versionen av den här frågesportsappen: https://github.com/arpan45/simple-quiz-vue

## Driftsättning på Azure

Här är en stegvis guide som hjälper dig att komma igång:

1. Skapa en förgrening av ett GitHub-kodförråd
Se till att koden för din statiska webbapp finns i ditt GitHub-kodförråd. Skapa en förgrening av det här kodförrådet.

2. Skapa en Azure Static Web App
- Skapa ett [Azure-konto](https://azure.microsoft.com/)
- Gå till [Azure-portalen](https://portal.azure.com) 
- Klicka på ”Skapa en resurs” och sök efter ”Static Web App”.
- Klicka på ”Skapa”.

3. Konfigurera den statiska webbappen
- Grundläggande: Prenumeration: Välj din Azure-prenumeration.
- Resursgrupp: Skapa en ny resursgrupp eller använd en befintlig.
- Namn: Ange ett namn för din statiska webbapp.
- Region: Välj den region som ligger närmast dina användare.

- #### Distributionsinformation:
- Källa: Välj ”GitHub”.
- GitHub-konto: Ge Azure behörighet att komma åt ditt GitHub-konto.
- Organisation: Välj din GitHub-organisation.
- Kodförråd: Välj kodförrådet som innehåller din statiska webbapp.
- Gren: Välj grenen som du vill distribuera från.

- #### Bygginformation:
- Förinställningar för bygget: Välj ramverket som appen är byggd med (t.ex. React, Angular, Vue osv.).
- Appens plats: Ange mappen som innehåller appens kod (t.ex. / om den ligger i rotmappen).
- API-plats: Om du har ett API anger du dess plats (valfritt).
- Utdataplats: Ange mappen där byggutdata skapas (t.ex. build eller dist).

4. Granska och skapa
Granska inställningarna och klicka på ”Skapa”. Azure konfigurerar de resurser som behövs och skapar ett GitHub Actions-arbetsflöde i ditt kodförråd.

5. GitHub Actions-arbetsflöde
Azure skapar automatiskt en GitHub Actions-arbetsflödesfil i ditt kodförråd (.github/workflows/azure-static-web-apps-<name>.yml). Arbetsflödet hanterar bygg- och distributionsprocessen.

6. Övervaka distributionen
Gå till fliken ”Actions” i ditt GitHub-kodförråd.
Du bör se ett arbetsflöde som körs. Det här arbetsflödet bygger och distribuerar din statiska webbapp till Azure.
När arbetsflödet har slutförts är appen tillgänglig på den angivna Azure-webbadressen.

### Exempel på arbetsflödesfil

Här är ett exempel på hur GitHub Actions-arbetsflödesfilen kan se ut:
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

### Ytterligare resurser
- [Dokumentation för Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Dokumentation för GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->