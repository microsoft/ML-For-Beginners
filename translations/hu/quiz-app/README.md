# Kvízek

Ezek a kvízek az ML-tanterv előadásai előtti és utáni kvízei, amelyek a következő címen érhetők el: https://aka.ms/ml-beginners

## Projekt beállítása

```
npm ci
```

Használj Node.js 22.12-es vagy újabb verziót. Az alkalmazás a Vue 3, a Vue Router 4 és a Vue I18n 11 verzióját használja,
valamint a Vite-ot. Az éles build kimenete továbbra is a következő helyen található: `dist`.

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

Használd a `npm run lint -- --fix` az automatikus javítások alkalmazásához.

### A kvízadatok és a területi beállítások tartalék értékének ellenőrzése

```
npm test
```

A GitHub Actions-munkafolyamat a Node 26-ot használja.

### Konfiguráció testreszabása

Lásd a [Vite konfigurációs referenciáját](https://vite.dev/config/). Ha alkönyvtárba telepíted,
az alkönyvtárhoz készíts buildet a `npm run build -- --base=/your-path/` segítségével, és állítsd be
a tárhelyszolgáltatónál, hogy kiszolgálja a `index.html` útvonalat az olyan kliensoldali útvonalakhoz, mint például a `/quiz/1`.

Köszönetnyilvánítás: köszönjük a kvízalkalmazás eredeti verzióját: https://github.com/arpan45/simple-quiz-vue

## Telepítés Azure-ra

Íme egy lépésenkénti útmutató a kezdéshez:

1. Forkold le a GitHub-tárházat
Győződj meg róla, hogy a statikus webalkalmazás kódja a GitHub-tárházadban van. Forkold le ezt a tárházat.

2. Azure Static Web App létrehozása
- Hozz létre egy [Azure-fiókot](https://azure.microsoft.com/)
- Lépj az [Azure Portalra](https://portal.azure.com) 
- Kattints az „Erőforrás létrehozása” lehetőségre, és keress rá a „Static Web App” kifejezésre.
- Kattints a „Létrehozás” gombra.

3. A Static Web App konfigurálása
- Alapadatok: Előfizetés: Válaszd ki az Azure-előfizetésedet.
- Erőforráscsoport: Hozz létre egy új erőforráscsoportot, vagy használj egy meglévőt.
- Név: Adj nevet a statikus webalkalmazásodnak.
- Régió: Válaszd a felhasználóidhoz legközelebb eső régiót.

- #### Telepítés részletei:
- Forrás: Válaszd a „GitHub” lehetőséget.
- GitHub-fiók: Engedélyezd az Azure számára a GitHub-fiókodhoz való hozzáférést.
- Szervezet: Válaszd ki a GitHub-szervezetedet.
- Tárház: Válaszd ki a statikus webalkalmazást tartalmazó tárházat.
- Ág: Válaszd ki a telepítéshez használni kívánt ágat.

- #### Build részletei:
- Build-előbeállítások: Válaszd ki az alkalmazás készítéséhez használt keretrendszert (például React, Angular, Vue stb.).
- Alkalmazás helye: Add meg az alkalmazás kódját tartalmazó mappát (például / ha a gyökérkönyvtárban található).
- API helye: Ha van API-d, add meg annak helyét (nem kötelező).
- Kimenet helye: Add meg azt a mappát, ahová a build kimenete kerül (például build vagy dist).

4. Ellenőrzés és létrehozás
Ellenőrizd a beállításaidat, majd kattints a „Létrehozás” gombra. Az Azure létrehozza a szükséges erőforrásokat, és egy GitHub Actions-munkafolyamatot készít a tárházadban.

5. GitHub Actions-munkafolyamat
Az Azure automatikusan létrehoz egy GitHub Actions-munkafolyamatfájlt a tárházadban (.github/workflows/azure-static-web-apps-<name>.yml). Ez a munkafolyamat kezeli a buildelést és a telepítést.

6. A telepítés nyomon követése
Lépj a GitHub-tárházad „Actions” lapjára.
Látnod kell egy futó munkafolyamatot. Ez a munkafolyamat buildeli és telepíti a statikus webalkalmazásodat az Azure-ba.
Amikor a munkafolyamat befejeződik, az alkalmazásod elérhető lesz a megadott Azure-URL-címen.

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
- [Azure Static Web Apps-dokumentáció](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [GitHub Actions-dokumentáció](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->