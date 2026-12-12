# Kvízy

Tyto kvízy jsou kvízy před přednáškou a po ní pro osnovy ML na https://aka.ms/ml-beginners

## Nastavení projektu

```
npm ci
```

Použijte Node.js 22.12 nebo novější. Aplikace používá Vue 3, Vue Router 4, Vue I18n 11,
a Vite. Její produkční výstup zůstává v `dist`.

### Kompilace a automatické načítání změn pro vývoj

```
npm run serve
```

### Kompilace a minifikace pro produkci

```
npm run build
```

### Kontrola souborů

```
npm run lint
```

Použijte `npm run lint -- --fix` k automatickému použití oprav.

### Kontrola dat kvízů a náhradních jazykových verzí

```
npm test
```

### Přizpůsobení konfigurace

Viz [referenční příručka konfigurace Vite](https://vite.dev/config/). Při nasazení
do podadresáře sestavte pomocí `npm run build -- --base=/your-path/` a nakonfigurujte
svůj hosting tak, aby obsluhoval `index.html` pro klientské trasy, jako je `/quiz/1`.

Poděkování: Děkujeme původní verzi této kvízové aplikace: https://github.com/arpan45/simple-quiz-vue

## Nasazení do Azure

Zde je podrobný návod, který vám pomůže začít:

1. Vytvořte fork repozitáře GitHubu
Zajistěte, aby byl kód vaší statické webové aplikace ve vašem repozitáři GitHubu. Vytvořte fork tohoto repozitáře.

2. Vytvořte Azure Static Web App
- Vytvořte si [účet Azure](http://azure.microsoft.com)
- Přejděte na [portál Azure](https://portal.azure.com) 
- Klikněte na „Vytvořit prostředek“ a vyhledejte „Static Web App“.
- Klikněte na „Vytvořit“.

3. Nakonfigurujte Static Web App
- Základy: Předplatné: Vyberte své předplatné Azure.
- Skupina prostředků: Vytvořte novou skupinu prostředků nebo použijte existující.
- Název: Zadejte název své statické webové aplikace.
- Oblast: Vyberte oblast nejbližší svým uživatelům.

- #### Podrobnosti nasazení:
- Zdroj: Vyberte „GitHub“.
- Účet GitHub: Povolte Azure přístup ke svému účtu GitHub.
- Organizace: Vyberte svou organizaci GitHub.
- Repozitář: Vyberte repozitář obsahující vaši statickou webovou aplikaci.
- Větev: Vyberte větev, ze které chcete nasazovat.

- #### Podrobnosti sestavení:
- Předvolby sestavení: Vyberte framework, ve kterém je vaše aplikace vytvořena (např. React, Angular, Vue atd.).
- Umístění aplikace: Zadejte složku obsahující kód aplikace (např. / pokud se nachází v kořenové složce).
- Umístění rozhraní API: Pokud máte rozhraní API, zadejte jeho umístění (nepovinné).
- Umístění výstupu: Zadejte složku, do které se generuje výstup sestavení (např. build nebo dist).

4. Zkontrolujte a vytvořte
Zkontrolujte nastavení a klikněte na „Vytvořit“. Azure nastaví potřebné prostředky a vytvoří ve vašem repozitáři workflow GitHub Actions.

5. Workflow GitHub Actions
Azure ve vašem repozitáři automaticky vytvoří soubor workflow GitHub Actions (.github/workflows/azure-static-web-apps-<name>.yml). Toto workflow bude zajišťovat proces sestavení a nasazení.

6. Sledujte nasazení
Přejděte na kartu „Actions“ ve svém repozitáři GitHubu.
Měli byste vidět spuštěné workflow. Toto workflow sestaví a nasadí vaši statickou webovou aplikaci do Azure.
Po dokončení workflow bude vaše aplikace dostupná na zadané adrese URL Azure.

### Ukázkový soubor workflow

Takto může vypadat soubor workflow GitHub Actions:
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

### Další zdroje
- [Dokumentace Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Dokumentace GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->