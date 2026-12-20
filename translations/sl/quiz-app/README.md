# Kvizi

Ti kvizi so kvizi pred predavanjem in po njem za učni načrt ML na https://aka.ms/ml-beginners

## Nastavitev projekta

```
npm ci
```

Uporabite Node.js 22.12 ali novejšo različico. Aplikacija uporablja Vue 3, Vue Router 4, Vue I18n 11,
in Vite. Izhodna produkcijska različica ostane v `dist`.

### Prevajanje in samodejno osveževanje med razvojem

```
npm run serve
```

### Prevajanje in minimiziranje za produkcijo

```
npm run build
```

### Preverjanje datotek z lintom

```
npm run lint
```

Uporabite `npm run lint -- --fix` za samodejno uporabo popravkov.

### Preverjanje podatkov kvizov in nadomestnega jezika

```
npm test
```

Delovni tok GitHub Actions uporablja Node 26.

### Prilagoditev konfiguracije

Oglejte si [referenco za konfiguracijo Vite](https://vite.dev/config/). Za namestitev
v podimenik izvedite gradnjo z `npm run build -- --base=/your-path/` in konfigurirajte
svojega gostitelja tako, da bo streževal `index.html` za odjemalske poti, kot je `/quiz/1`.

Zasluge: Hvala za izvirno različico te aplikacije za kvize: https://github.com/arpan45/simple-quiz-vue

## Objava v Azure

Tukaj je vodnik po korakih, ki vam bo pomagal začeti:

1. Razcepite GitHubov repozitorij
Poskrbite, da je koda vaše statične spletne aplikacije v vašem GitHubovem repozitoriju. Razcepite ta repozitorij.

2. Ustvarite statično spletno aplikacijo Azure
- Ustvarite [račun Azure](https://azure.microsoft.com/)
- Obiščite [portal Azure](https://portal.azure.com) 
- Kliknite »Ustvari vir« in poiščite »Static Web App«.
- Kliknite »Ustvari«.

3. Konfigurirajte statično spletno aplikacijo
- Osnovno: Naročnina: Izberite svojo naročnino Azure.
- Skupina virov: Ustvarite novo skupino virov ali uporabite obstoječo.
- Ime: Vnesite ime svoje statične spletne aplikacije.
- Regija: Izberite regijo, ki je najbližje vašim uporabnikom.

- #### Podrobnosti o uvedbi:
- Vir: Izberite »GitHub«.
- Račun GitHub: Pooblastite Azure za dostop do svojega računa GitHub.
- Organizacija: Izberite svojo organizacijo GitHub.
- Repozitorij: Izberite repozitorij, ki vsebuje vašo statično spletno aplikacijo.
- Veja: Izberite vejo, iz katere želite izvesti uvedbo.

- #### Podrobnosti o gradnji:
- Prednastavitve gradnje: Izberite ogrodje, s katerim je izdelana vaša aplikacija (npr. React, Angular, Vue itd.).
- Mesto aplikacije: Določite mapo, ki vsebuje kodo vaše aplikacije (npr. / če je v korenski mapi).
- Mesto API-ja: Če imate API, določite njegovo lokacijo (neobvezno).
- Mesto izhoda: Določite mapo, v katero se ustvari izhod gradnje (npr. build ali dist).

4. Pregled in ustvarjanje
Preglejte nastavitve in kliknite »Ustvari«. Azure bo nastavil potrebne vire in v vašem repozitoriju ustvaril potek dela GitHub Actions.

5. Potek dela GitHub Actions
Azure bo v vašem repozitoriju samodejno ustvaril datoteko poteka dela GitHub Actions (.github/workflows/azure-static-web-apps-<name>.yml). Ta potek dela bo poskrbel za postopek gradnje in uvedbe.

6. Spremljanje uvedbe
V svojem GitHubovem repozitoriju odprite zavihek »Actions«.
Videti bi morali delujoč potek dela. Ta bo zgradil in uvedel vašo statično spletno aplikacijo v Azure.
Ko se potek dela zaključi, bo vaša aplikacija na voljo na navedenem naslovu URL Azure.

### Primer datoteke poteka dela

Tukaj je primer, kako bi lahko bila videti datoteka poteka dela GitHub Actions:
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

### Dodatni viri
- [Dokumentacija za Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Dokumentacija za GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->