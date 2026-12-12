# Kvízek

Ezek az ML-tanterv előadásai előtti és utáni kvízek a következő címen érhetők el: https://aka.ms/ml-beginners

## Projektbeállítás

```
npm ci
```

Használd a Node.js 22.12-es vagy újabb verzióját. Az alkalmazás a Vue 3, a Vue Router 4 és a Vue I18n 11 verzióját használja,
valamint a Vite-ot. Az éles build kimenete továbbra is itt található: `dist`.

### Fordítás és automatikus újratöltés fejlesztéshez

```
npm run serve
```

### Fordítás és tömörítés éles használatra

```
npm run build
```

### Fájlok lintelése

```
npm run lint
```

Futtasd a `npm run lint -- --fix` parancsot az automatikus javítások alkalmazásához.

### A kvízadatok és a területi beállítások visszaesési értékének ellenőrzése

```
npm test
```

### Konfiguráció testreszabása

Lásd a [Vite konfigurációs útmutatóját](https://vite.dev/config/). Alkatalógusba történő telepítéshez a buildet
az alábbi beállítással készítsd el: `npm run build -- --base=/your-path/` és állítsd be
a tárhelyszolgáltatót, hogy kiszolgálja a(z) `index.html` értéket az olyan kliensoldali útvonalakhoz, mint például a(z) `/quiz/1`.

Köszönetnyilvánítás: köszönet a kvízalkalmazás eredeti változatáért: https://github.com/arpan45/simple-quiz-vue

## Telepítés az Azure-ba

Íme egy lépésenkénti útmutató a kezdéshez:

1. Forkold le a GitHub-adattárat
Gondoskodj róla, hogy a statikus webalkalmazás kódja a GitHub-adattáradban legyen. Forkold le ezt az adattárat.

2. Azure Static Web App létrehozása
- Hozz létre egy [Azure-fiókot](http://azure.microsoft.com)
- Nyisd meg az [Azure-portált](https://portal.azure.com) 
- Kattints az „Erőforrás létrehozása” lehetőségre, és keress rá a „Static Web App” kifejezésre.
- Kattints a „Létrehozás” gombra.

3. A Static Web App konfigurálása
- Alapadatok: Előfizetés: Válaszd ki az Azure-előfizetésedet.
- Erőforráscsoport: Hozz létre egy új erőforráscsoportot, vagy használj egy meglévőt.
- Név: Adj nevet a statikus webalkalmazásodnak.
- Régió: Válaszd ki a felhasználóidhoz legközelebb eső régiót.

- #### Telepítés részletei:
- Forrás: Válaszd a „GitHub” lehetőséget.
- GitHub-fiók: Engedélyezd az Azure számára a GitHub-fiókod elérését.
- Szervezet: Válaszd ki a GitHub-szervezetedet.
- Adattár: Válaszd ki a statikus webalkalmazást tartalmazó adattárat.
- Ág: Válaszd ki azt az ágat, amelyből telepíteni szeretnél.

- #### Build részletei:
- Build-előbeállítások: Válaszd ki, milyen keretrendszerrel készült az alkalmazásod (például React, Angular, Vue stb.).
- Alkalmazás helye: Add meg az alkalmazás kódját tartalmazó mappát (például / ha a gyökérkönyvtárban található).
- API helye: Ha van API-d, add meg annak helyét (nem kötelező).
- Kimenet helye: Add meg azt a mappát, amelybe a build kimenete kerül (például build vagy dist).

4. Ellenőrzés és létrehozás
Ellenőrizd a beállításokat, majd kattints a „Létrehozás” gombra. Az Azure beállítja a szükséges erőforrásokat, és létrehoz egy GitHub Actions-munkafolyamatot az adattáradban.

5. GitHub Actions-munkafolyamat
Az Azure automatikusan létrehoz egy GitHub Actions-munkafolyamatfájlt az adattáradban (.github/workflows/azure-static-web-apps-<name>.yml). Ez a munkafolyamat kezeli a buildelési és telepítési folyamatot.

6. A telepítés figyelése
Nyisd meg a GitHub-adattárad „Actions” lapját.
Látnod kell egy futó munkafolyamatot. Ez a munkafolyamat buildeli és telepíti a statikus webalkalmazásodat az Azure-ba.
Amint a munkafolyamat befejeződik, az alkalmazásod elérhető lesz a megadott Azure-URL-en.

### Példa-munkafolyamatfájl

Íme egy példa arra, hogyan nézhet ki a GitHub Actions-munkafolyamatfájl:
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

### További források
- [Azure Static Web Apps dokumentáció](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions dokumentáció](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->