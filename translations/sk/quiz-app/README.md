# Kvízy

Tieto kvízy sú kvízmi pred prednáškou a po nej pre učebné osnovy ML na https://aka.ms/ml-beginners

## Nastavenie projektu

```
npm ci
```

Použite Node.js 22.12 alebo novší. Aplikácia používa Vue 3, Vue Router 4, Vue I18n 11,
a Vite. Jej produkčný výstup zostáva v `dist`.

### Kompiluje a pri vývoji automaticky načítava zmeny

```
npm run serve
```

### Kompiluje a minifikuje pre produkciu

```
npm run build
```

### Kontroluje súbory pomocou lintera

```
npm run lint
```

Použite `npm run lint -- --fix` na použitie automatických opráv.

### Kontroluje údaje kvízu a záložné nastavenie jazyka

```
npm test
```

Workflow GitHub Actions používa Node 26.

### Prispôsobenie konfigurácie

Pozrite si [referenciu ku konfigurácii Vite](https://vite.dev/config/). V prípade nasadenia
do podadresára vytvorte zostavenie pomocou `npm run build -- --base=/your-path/` a nakonfigurujte
svoj hostiteľský server tak, aby obsluhoval `index.html` pre klientske trasy, napríklad `/quiz/1`.

Poďakovanie: Vďaka pôvodnej verzii tejto kvízovej aplikácie: https://github.com/arpan45/simple-quiz-vue

## Nasadenie do Azure

Tu je podrobný návod, ktorý vám pomôže začať:

1. Vytvorte fork repozitára GitHub
Uistite sa, že kód vašej statickej webovej aplikácie je v repozitári GitHub. Vytvorte fork tohto repozitára.

2. Vytvorenie statickej webovej aplikácie Azure
- Vytvorte [konto Azure](https://azure.microsoft.com/)
- Prejdite na [portál Azure](https://portal.azure.com) 
- Kliknite na „Vytvoriť prostriedok“ a vyhľadajte „Static Web App“.
- Kliknite na „Vytvoriť“.

3. Konfigurácia statickej webovej aplikácie
- Základy: Predplatné: Vyberte svoje predplatné Azure.
- Skupina prostriedkov: Vytvorte novú skupinu prostriedkov alebo použite existujúcu.
- Názov: Zadajte názov svojej statickej webovej aplikácie.
- Oblasť: Vyberte oblasť, ktorá je najbližšie k vašim používateľom.

- #### Podrobnosti nasadenia:
- Zdroj: Vyberte „GitHub“.
- Konto GitHub: Povoľte Azure prístup k svojmu kontu GitHub.
- Organizácia: Vyberte svoju organizáciu GitHub.
- Repozitár: Vyberte repozitár obsahujúci vašu statickú webovú aplikáciu.
- Vetva: Vyberte vetvu, z ktorej chcete nasadzovať.

- #### Podrobnosti zostavenia:
- Predvoľby zostavenia: Vyberte framework, v ktorom je vaša aplikácia vytvorená (napr. React, Angular, Vue atď.).
- Umiestnenie aplikácie: Zadajte priečinok obsahujúci kód aplikácie (napr. / ak sa nachádza v koreňovom priečinku).
- Umiestnenie rozhrania API: Ak máte rozhranie API, zadajte jeho umiestnenie (voliteľné).
- Umiestnenie výstupu: Zadajte priečinok, do ktorého sa generuje výstup zostavenia (napr. build alebo dist).

4. Kontrola a vytvorenie
Skontrolujte nastavenia a kliknite na „Vytvoriť“. Azure nastaví potrebné prostriedky a vytvorí vo vašom repozitári workflow GitHub Actions.

5. Workflow GitHub Actions
Azure automaticky vytvorí vo vašom repozitári súbor workflow GitHub Actions (.github/workflows/azure-static-web-apps-<name>.yml). Tento workflow zabezpečí proces zostavenia a nasadenia.

6. Monitorovanie nasadenia
Prejdite na kartu „Actions“ vo svojom repozitári GitHub.
Mali by ste vidieť spustený workflow. Tento workflow zostaví a nasadí vašu statickú webovú aplikáciu do Azure.
Po dokončení workflow bude vaša aplikácia dostupná na zadanej URL Azure.

### Ukážkový súbor workflow

Tu je príklad toho, ako by mohol vyzerať súbor workflow GitHub Actions:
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
- [Dokumentácia k GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->