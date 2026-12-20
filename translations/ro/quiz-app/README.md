# Chestionare

Aceste chestionare sunt cele de dinaintea și de după prelegere pentru curriculumul ML de la https://aka.ms/ml-beginners

## Configurarea proiectului

```
npm ci
```

Folosiți Node.js 22.12 sau o versiune mai nouă. Aplicația folosește Vue 3, Vue Router 4, Vue I18n 11,
și Vite. Fișierele de producție rămân în `dist`.

### Compilează și reîncarcă automat pentru dezvoltare

```
npm run serve
```

### Compilează și minifică pentru producție

```
npm run build
```

### Verifică fișierele cu linterul

```
npm run lint
```

Folosiți `npm run lint -- --fix` pentru a aplica remedieri automate.

### Verifică datele chestionarului și fallback-ul pentru localizare

```
npm test
```

Fluxul GitHub Actions folosește Node 26.

### Personalizarea configurației

Consultați [referința de configurare Vite](https://vite.dev/config/). Pentru o implementare
într-un subdirector, compilați cu `npm run build -- --base=/your-path/` și configurați
gazda să deservească `index.html` pentru rute pe partea clientului, precum `/quiz/1`.

Credite: mulțumim pentru versiunea originală a acestei aplicații de chestionare: https://github.com/arpan45/simple-quiz-vue

## Implementarea pe Azure

Iată un ghid pas cu pas care vă va ajuta să începeți:

1. Creați un fork al unui depozit GitHub
Asigurați-vă că codul aplicației web statice se află în depozitul GitHub. Creați un fork al acestui depozit.

2. Creați o aplicație web statică Azure
- Creați un [cont Azure](https://azure.microsoft.com/)
- Accesați [portalul Azure](https://portal.azure.com) 
- Faceți clic pe „Create a resource” și căutați „Static Web App”.
- Faceți clic pe „Create”.

3. Configurați aplicația web statică
- Elemente de bază: Abonament: Selectați abonamentul Azure.
- Grup de resurse: Creați un grup de resurse nou sau folosiți unul existent.
- Nume: Alegeți un nume pentru aplicația web statică.
- Regiune: Alegeți regiunea cea mai apropiată de utilizatorii dvs.

- #### Detalii despre implementare:
- Sursă: Selectați „GitHub”.
- Cont GitHub: Autorizați Azure să acceseze contul dvs. GitHub.
- Organizație: Selectați organizația GitHub.
- Depozit: Alegeți depozitul care conține aplicația web statică.
- Ramură: Selectați ramura din care doriți să faceți implementarea.

- #### Detalii despre compilare:
- Presetări de compilare: Alegeți frameworkul cu care este construită aplicația (de exemplu, React, Angular, Vue etc.).
- Locația aplicației: Specificați folderul care conține codul aplicației (de exemplu, / dacă se află în directorul rădăcină).
- Locația API-ului: Dacă aveți un API, specificați locația acestuia (opțional).
- Locația rezultatelor: Specificați folderul în care sunt generate rezultatele compilării (de exemplu, build sau dist).

4. Revizuiți și creați
Revizuiți setările și faceți clic pe „Create”. Azure va configura resursele necesare și va crea un flux de lucru GitHub Actions în depozitul dvs.

5. Flux de lucru GitHub Actions
Azure va crea automat un fișier de flux de lucru GitHub Actions în depozitul dvs. (.github/workflows/azure-static-web-apps-<name>.yml). Acest flux de lucru va gestiona procesul de compilare și implementare.

6. Monitorizați implementarea
Accesați fila „Actions” din depozitul GitHub.
Ar trebui să vedeți un flux de lucru în execuție. Acesta va compila și va implementa aplicația web statică pe Azure.
După finalizarea fluxului de lucru, aplicația dvs. va fi disponibilă la adresa URL Azure furnizată.

### Exemplu de fișier de flux de lucru

Iată un exemplu de cum ar putea arăta fișierul de flux de lucru GitHub Actions:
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

### Resurse suplimentare
- [Documentația Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Documentația GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->