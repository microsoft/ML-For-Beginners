# Viktorinos

Šios viktorinos yra ML mokymo programos paskaitų viktorinos, skirtos prieš paskaitas ir po jų, https://aka.ms/ml-beginners

## Projekto sąranka

```
npm ci
```

Naudokite Node.js 22.12 arba naujesnę versiją. Programoje naudojami Vue 3, Vue Router 4, Vue I18n 11,
ir Vite. Produkcinė išvestis saugoma `dist`.

### Kompiliuoja ir iš naujo įkelia pakeitimus kuriant

```
npm run serve
```

### Kompiliuoja ir sumažina failų dydį produkcinei versijai

```
npm run build
```

### Tikrina failus naudodama „lint“

```
npm run lint
```

Naudokite `npm run lint -- --fix` automatiniams pataisymams pritaikyti.

### Tikrina viktorinų duomenis ir lokalės atsarginį variantą

```
npm test
```

GitHub Actions darbo eiga naudoja Node 26.

### Konfigūracijos tinkinimas

Žr. [Vite konfigūracijos nuorodą](https://vite.dev/config/). Jei diegiate
į poaplankį, kurkite naudodami `npm run build -- --base=/your-path/` ir sukonfigūruokite
savo serverį, kad pateiktų `index.html` kliento pusės maršrutams, pvz., `/quiz/1`.

Padėkos: dėkojame už pradinę šios viktorinų programos versiją: https://github.com/arpan45/simple-quiz-vue

## Diegimas į Azure

Štai nuoseklus vadovas, padėsiantis pradėti:

1. Atšakokite GitHub saugyklą
Įsitikinkite, kad jūsų statinės žiniatinklio programos kodas yra GitHub saugykloje. Atšakokite šią saugyklą.

2. Sukurkite Azure Static Web App
- Sukurkite [Azure paskyrą](https://azure.microsoft.com/)
- Eikite į [Azure portalą](https://portal.azure.com) 
- Spustelėkite „Create a resource“ ir ieškokite „Static Web App“.
- Spustelėkite „Create“.

3. Sukonfigūruokite Static Web App
- Pagrindai: Prenumerata: pasirinkite Azure prenumeratą.
- Išteklių grupė: sukurkite naują išteklių grupę arba naudokite esamą.
- Pavadinimas: suteikite statinei žiniatinklio programai pavadinimą.
- Regionas: pasirinkite naudotojams artimiausią regioną.

- #### Diegimo informacija:
- Šaltinis: pasirinkite „GitHub“.
- GitHub paskyra: suteikite Azure prieigą prie savo GitHub paskyros.
- Organizacija: pasirinkite savo GitHub organizaciją.
- Saugykla: pasirinkite saugyklą, kurioje yra jūsų statinė žiniatinklio programa.
- Šaka: pasirinkite šaką, iš kurios norite diegti.

- #### Kūrimo informacija:
- Kūrimo išankstinės nuostatos: pasirinkite sistemą, su kuria sukurta jūsų programa (pvz., React, Angular, Vue ir kt.).
- Programos vieta: nurodykite aplanką, kuriame yra programos kodas (pvz., / jei jis yra šakniniame aplanke).
- API vieta: jei turite API, nurodykite jos vietą (neprivaloma).
- Išvesties vieta: nurodykite aplanką, kuriame generuojama kūrimo išvestis (pvz., build arba dist).

4. Peržiūrėkite ir sukurkite
Peržiūrėkite nustatymus ir spustelėkite „Create“. Azure paruoš reikiamus išteklius ir jūsų saugykloje sukurs GitHub Actions darbo eigos failą.

5. GitHub Actions darbo eiga
Azure automatiškai sukurs GitHub Actions darbo eigos failą jūsų saugykloje (.github/workflows/azure-static-web-apps-<name>.yml). Ši darbo eiga atliks kūrimo ir diegimo procesą.

6. Stebėkite diegimą
Eikite į savo GitHub saugyklos skirtuką „Actions“.
Turėtumėte matyti vykdomą darbo eigą. Ji sukurs ir įdiegs jūsų statinę žiniatinklio programą į Azure.
Kai darbo eiga bus baigta, jūsų programa bus pasiekiama nurodytu Azure URL adresu.

### Darbo eigos failo pavyzdys

Štai pavyzdys, kaip galėtų atrodyti GitHub Actions darbo eigos failas:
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

### Papildomi ištekliai
- [Azure Static Web Apps dokumentacija](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions dokumentacija](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->