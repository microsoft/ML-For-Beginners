# Kvízy

Tieto kvízy sú kvízy pred prednáškou a po nej pre učebné osnovy ML na https://aka.ms/ml-beginners

## Nastavenie projektu

```
npm ci
```

Použite Node.js 22.12 alebo novší. Aplikácia používa Vue 3, Vue Router 4, Vue I18n 11,
a Vite. Jej produkčný výstup sa nachádza v `dist`.

### Kompilácia a automatické opätovné načítanie pri vývoji

```
npm run serve
```

### Kompilácia a minifikácia pre produkciu

```
npm run build
```

### Kontrola súborov pomocou lintera

```
npm run lint
```

Použite `npm run lint -- --fix` na automatické použitie opráv.

### Kontrola údajov kvízov a náhradného jazyka

```
npm test
```

### Prispôsobenie konfigurácie

Pozrite si [referenčnú príručku ku konfigurácii Vite](https://vite.dev/config/). Pri nasadení
do podadresára vytvorte zostavenie pomocou `npm run build -- --base=/your-path/` a nakonfigurujte
svoj hosting tak, aby obsluhoval `index.html` pre trasy na strane klienta, ako napríklad `/quiz/1`.

Poďakovanie: Ďakujeme pôvodnej verzii tejto kvízovej aplikácie: https://github.com/arpan45/simple-quiz-vue

## Nasadenie do Azure

Tu je podrobný návod, ktorý vám pomôže začať:

1. Vytvorte fork repozitára na GitHube
Uistite sa, že kód svojej statickej webovej aplikácie máte v repozitári GitHub. Vytvorte fork tohto repozitára.

2. Vytvorenie statickej webovej aplikácie Azure
- Vytvorte si [konto Azure](http://azure.microsoft.com)
- Prejdite na [portál Azure](https://portal.azure.com) 
- Kliknite na položku „Vytvoriť prostriedok“ a vyhľadajte „Static Web App“.
- Kliknite na „Vytvoriť“.

3. Konfigurácia statickej webovej aplikácie
- Základy: Predplatné: Vyberte svoje predplatné Azure.
- Skupina prostriedkov: Vytvorte novú skupinu prostriedkov alebo použite existujúcu.
- Názov: Zadajte názov svojej statickej webovej aplikácie.
- Oblasť: Vyberte oblasť, ktorá je najbližšie k vašim používateľom.

- #### Podrobnosti o nasadení:
- Zdroj: Vyberte „GitHub“.
- Konto GitHub: Povoľte Azure prístup k svojmu kontu GitHub.
- Organizácia: Vyberte svoju organizáciu GitHub.
- Úložisko: Vyberte úložisko obsahujúce vašu statickú webovú aplikáciu.
- Vetva: Vyberte vetvu, z ktorej chcete nasadzovať.

- #### Podrobnosti o zostavení:
- Predvoľby zostavenia: Vyberte framework, pomocou ktorého je vaša aplikácia vytvorená (napr. React, Angular, Vue atď.).
- Umiestnenie aplikácie: Zadajte priečinok obsahujúci kód aplikácie (napr. / ak sa nachádza v koreňovom priečinku).
- Umiestnenie rozhrania API: Ak máte rozhranie API, zadajte jeho umiestnenie (voliteľné).
- Umiestnenie výstupu: Zadajte priečinok, v ktorom sa vytvára výstup zostavenia (napr. build alebo dist).

4. Skontrolujte a vytvorte
Skontrolujte nastavenia a kliknite na „Vytvoriť“. Azure nastaví potrebné prostriedky a vo vašom úložisku vytvorí pracovný postup GitHub Actions.

5. Pracovný postup GitHub Actions
Azure automaticky vytvorí súbor pracovného postupu GitHub Actions vo vašom úložisku (.github/workflows/azure-static-web-apps-<name>.yml). Tento pracovný postup zabezpečí zostavenie a nasadenie.

6. Monitorovanie nasadenia
Prejdite na kartu „Actions“ vo svojom úložisku GitHub.
Mal by sa spustiť pracovný postup. Zostaví a nasadí vašu statickú webovú aplikáciu do Azure.
Po dokončení pracovného postupu bude vaša aplikácia dostupná na poskytnutej URL adrese Azure.

### Ukážkový súbor pracovného postupu

Tu je príklad, ako môže vyzerať súbor pracovného postupu GitHub Actions:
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

### Ďalšie zdroje
- [Dokumentácia k Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Dokumentácia ku GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->