# Tietovisat

Nämä tietovisat ovat ML-opetussuunnitelman luentoa edeltäviä ja niiden jälkeisiä tietovisoja osoitteessa https://aka.ms/ml-beginners

## Projektin määritys

```
npm ci
```

Käytä Node.js:n versiota 22.12 tai uudempaa. Sovellus käyttää Vue 3:a, Vue Router 4:ää, Vue I18n 11:tä,
ja Viteä. Tuotantokoonti sijoitetaan edelleen hakemistoon `dist`.

### Kääntää ja lataa muutokset automaattisesti kehitystä varten

```
npm run serve
```

### Kääntää ja pienentää tuotantokäyttöä varten

```
npm run build
```

### Tarkistaa tiedostot lint-työkalulla

```
npm run lint
```

Käytä komentoa `npm run lint -- --fix` automaattisten korjausten tekemiseen.

### Tarkistaa tietovisatiedot ja kielialueiden varakäytännön

```
npm test
```

GitHub Actions -työnkulku käyttää Node 26:ta.

### Mukauta asetuksia

Katso [Viten asetusten määritysopas](https://vite.dev/config/). Jos otat sovelluksen käyttöön
alihakemistossa, koosta se komennolla `npm run build -- --base=/your-path/` ja määritä
palvelimesi tarjoamaan `index.html` asiakaspuolen reiteille, kuten `/quiz/1`.

Kiitokset: Kiitos tämän tietovisasovelluksen alkuperäisestä versiosta: https://github.com/arpan45/simple-quiz-vue

## Käyttöönotto Azuressa

Tässä on vaiheittainen opas, jonka avulla pääset alkuun:

1. Tee GitHub-tietovarastosta fork
Varmista, että staattisen verkkosovelluksesi koodi on GitHub-tietovarastossasi. Tee tästä tietovarastosta fork.

2. Luo Azure Static Web App
- Luo [Azure-tili](https://azure.microsoft.com/)
- Siirry [Azure-portaaliin](https://portal.azure.com) 
- Valitse ”Luo resurssi” ja etsi ”Static Web App”.
- Valitse ”Luo”.

3. Määritä Static Web App
- Perustiedot: Tilaus: Valitse Azure-tilauksesi.
- Resurssiryhmä: Luo uusi resurssiryhmä tai käytä olemassa olevaa.
- Nimi: Anna staattiselle verkkosovelluksellesi nimi.
- Alue: Valitse käyttäjiäsi lähinnä oleva alue.

- #### Käyttöönoton tiedot:
- Lähde: Valitse ”GitHub”.
- GitHub-tili: Anna Azurelle oikeus käyttää GitHub-tiliäsi.
- Organisaatio: Valitse GitHub-organisaatiosi.
- Tietovarasto: Valitse tietovarasto, jossa staattinen verkkosovelluksesi on.
- Haara: Valitse haara, josta haluat ottaa sovelluksen käyttöön.

- #### Koontitiedot:
- Koontimääritykset: Valitse sovelluksesi käyttämä kehys (esim. React, Angular, Vue jne.).
- Sovelluksen sijainti: Määritä sovelluskoodisi sisältävä kansio (esim. / jos se on juurihakemistossa).
- API:n sijainti: Jos sinulla on API, määritä sen sijainti (valinnainen).
- Tulostussijainti: Määritä kansio, johon koonnin tuloste luodaan (esim. build tai dist).

4. Tarkista ja luo
Tarkista asetuksesi ja valitse ”Luo”. Azure määrittää tarvittavat resurssit ja luo GitHub Actions -työnkulun tietovarastoosi.

5. GitHub Actions -työnkulku
Azure luo automaattisesti GitHub Actions -työnkulkutiedoston tietovarastoosi (.github/workflows/azure-static-web-apps-<name>.yml). Tämä työnkulku hoitaa koonti- ja käyttöönottoprosessin.

6. Seuraa käyttöönottoa
Siirry GitHub-tietovarastosi ”Actions”-välilehdelle.
Sinun pitäisi nähdä käynnissä oleva työnkulku. Tämä työnkulku kokoaa staattisen verkkosovelluksesi ja ottaa sen käyttöön Azuressa.
Kun työnkulku on valmis, sovelluksesi on käytettävissä annetussa Azure-URL-osoitteessa.

### Esimerkki työnkulkutiedostosta

Tässä on esimerkki siitä, miltä GitHub Actions -työnkulkutiedosto voisi näyttää:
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

### Lisäresurssit
- [Azure Static Web Apps -dokumentaatio](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions -dokumentaatio](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->