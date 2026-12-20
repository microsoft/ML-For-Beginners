# Kvizovi

Ovi kvizovi su kvizovi prije i poslije predavanja za ML kurikulum na https://aka.ms/ml-beginners

## Postavljanje projekta

```
npm ci
```

Upotrijebite Node.js 22.12 ili noviju verziju. Aplikacija upotrebljava Vue 3, Vue Router 4, Vue I18n 11,
i Vite. Produkcijska verzija aplikacije i dalje se nalazi u `dist`.

### Kompajlira i ponovno učitava promjene tijekom razvoja

```
npm run serve
```

### Kompajlira i minificira za produkciju

```
npm run build
```

### Provjerava datoteke pomoću linta

```
npm run lint
```

Upotrijebite `npm run lint -- --fix` za primjenu automatskih ispravaka.

### Provjerava podatke kvizova i rezervni jezik

```
npm test
```

Tijek rada GitHub Actions upotrebljava Node 26.

### Prilagodba konfiguracije

Pogledajte [referencu za konfiguraciju Vitea](https://vite.dev/config/). Za implementaciju
u poddirektoriju, izgradite aplikaciju pomoću `npm run build -- --base=/your-path/` i konfigurirajte
svoj poslužitelj da poslužuje `index.html` za klijentske rute kao što je `/quiz/1`.

Zahvale: Hvala autorima izvorne verzije ove aplikacije za kvizove: https://github.com/arpan45/simple-quiz-vue

## Implementacija na Azureu

Evo vodiča korak po korak koji će vam pomoći da započnete:

1. Izradite fork GitHub repozitorija
Provjerite je li kod statičke web-aplikacije u vašem GitHub repozitoriju. Izradite fork ovog repozitorija.

2. Izradite Azure Static Web App
- Izradite [Azure račun](https://azure.microsoft.com/)
- Otvorite [portal Azure](https://portal.azure.com) 
- Kliknite „Create a resource” i potražite „Static Web App”.
- Kliknite „Create”.

3. Konfigurirajte Static Web App
- Osnovno: Pretplata: odaberite svoju pretplatu na Azure.
- Grupa resursa: izradite novu grupu resursa ili upotrijebite postojeću.
- Naziv: unesite naziv svoje statičke web-aplikacije.
- Regija: odaberite regiju najbližu svojim korisnicima.

- #### Pojedinosti implementacije:
- Izvor: odaberite „GitHub”.
- GitHub račun: ovlastite Azure za pristup svojem GitHub računu.
- Organizacija: odaberite svoju GitHub organizaciju.
- Repozitorij: odaberite repozitorij koji sadrži vašu statičku web-aplikaciju.
- Grana: odaberite granu iz koje želite izvršiti implementaciju.

- #### Pojedinosti o izgradnji:
- Unaprijed postavljene konfiguracije izgradnje: odaberite okvir koji upotrebljava vaša aplikacija (npr. React, Angular, Vue itd.).
- Lokacija aplikacije: navedite mapu koja sadrži kod aplikacije (npr., / ako se nalazi u korijenskoj mapi).
- Lokacija API-ja: ako imate API, navedite njegovu lokaciju (neobavezno).
- Lokacija izlazne datoteke: navedite mapu u koju se generira izlaz izgradnje (npr. build ili dist).

4. Pregled i izrada
Pregledajte postavke i kliknite „Create”. Azure će postaviti potrebne resurse i izraditi tijek rada GitHub Actions u vašem repozitoriju.

5. Tijek rada GitHub Actions
Azure će automatski izraditi datoteku tijeka rada GitHub Actions u vašem repozitoriju (.github/workflows/azure-static-web-apps-<name>.yml). Taj će tijek rada upravljati postupkom izgradnje i implementacije.

6. Praćenje implementacije
Otvorite karticu „Actions” u svojem GitHub repozitoriju.
Trebali biste vidjeti tijek rada koji se izvršava. Taj će tijek rada izgraditi i implementirati vašu statičku web-aplikaciju na Azure.
Kada se tijek rada dovrši, vaša će aplikacija biti dostupna na navedenom Azure URL-u.

### Primjer datoteke tijeka rada

Evo primjera kako bi mogla izgledati datoteka tijeka rada GitHub Actions:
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

### Dodatni resursi
- [Dokumentacija za Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Dokumentacija za GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->