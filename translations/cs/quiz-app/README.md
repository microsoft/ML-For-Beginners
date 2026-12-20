# Kvízy

Tyto kvízy jsou kvízy před přednáškou a po přednášce pro osnovy ML na https://aka.ms/ml-beginners

## Nastavení projektu

```
npm ci
```

Použijte Node.js 22.12 nebo novější. Aplikace používá Vue 3, Vue Router 4, Vue I18n 11,
a Vite. Výstup produkčního sestavení zůstává v `dist`.

### Sestavení a automatické načítání při vývoji

```
npm run serve
```

### Sestaví a minifikuje pro produkci

```
npm run build
```

### Kontroluje soubory pomocí linteru

```
npm run lint
```

Použijte `npm run lint -- --fix` pro automatické opravy.

### Ověří data kvízů a náhradní jazykové nastavení

```
npm test
```

Workflow GitHub Actions používá Node 26.

### Přizpůsobení konfigurace

Viz [referenční příručka konfigurace Vite](https://vite.dev/config/). Při nasazení
do podadresáře sestavte pomocí `npm run build -- --base=/your-path/` a nakonfigurujte
svého hostitele tak, aby obsluhoval `index.html` pro klientské trasy, jako je `/quiz/1`.

Poděkování: Děkujeme autorům původní verze této aplikace kvízů: https://github.com/arpan45/simple-quiz-vue

## Nasazení do Azure

Zde je podrobný postup, který vám pomůže začít:

1. Vytvořte fork repozitáře GitHub
Zajistěte, aby se kód vaší statické webové aplikace nacházel v repozitáři GitHub. Vytvořte fork tohoto repozitáře.

2. Vytvoření statické webové aplikace Azure
- Vytvořte [účet Azure](https://azure.microsoft.com/)
- Přejděte na [portál Azure](https://portal.azure.com) 
- Klikněte na „Vytvořit prostředek“ a vyhledejte „Static Web App“.
- Klikněte na „Vytvořit“.

3. Konfigurace statické webové aplikace
- Základy: Předplatné: Vyberte své předplatné Azure.
- Skupina prostředků: Vytvořte novou skupinu prostředků nebo použijte existující.
- Název: Zadejte název své statické webové aplikace.
- Oblast: Vyberte oblast nejblíže svým uživatelům.

- #### Podrobnosti nasazení:
- Zdroj: Vyberte „GitHub“.
- Účet GitHub: Povolte Azure přístup ke svému účtu GitHub.
- Organizace: Vyberte svou organizaci GitHub.
- Repozitář: Vyberte repozitář obsahující vaši statickou webovou aplikaci.
- Větev: Vyberte větev, ze které chcete nasazovat.

- #### Podrobnosti sestavení:
- Předvolby sestavení: Vyberte framework, ve kterém je vaše aplikace vytvořena (např. React, Angular, Vue atd.).
- Umístění aplikace: Zadejte složku obsahující kód aplikace (např. / pokud se nachází v kořenové složce).
- Umístění API: Pokud máte API, zadejte jeho umístění (nepovinné).
- Umístění výstupu: Zadejte složku, do které se generuje výstup sestavení (např. build nebo dist).

4. Zkontrolujte a vytvořte
Zkontrolujte nastavení a klikněte na „Vytvořit“. Azure nastaví potřebné prostředky a vytvoří v repozitáři workflow GitHub Actions.

5. Workflow GitHub Actions
Azure automaticky vytvoří soubor workflow GitHub Actions v repozitáři (.github/workflows/azure-static-web-apps-<name>.yml). Toto workflow se postará o proces sestavení a nasazení.

6. Sledování nasazení
Přejděte na kartu „Actions“ v repozitáři GitHub.
Měli byste vidět spuštěné workflow. Toto workflow sestaví a nasadí vaši statickou webovou aplikaci do Azure.
Po dokončení workflow bude vaše aplikace dostupná na zadané adrese URL Azure.

### Ukázkový soubor workflow

Zde je příklad toho, jak by mohl vypadat soubor workflow GitHub Actions:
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