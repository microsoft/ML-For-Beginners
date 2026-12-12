# Quiz

Questi quiz sono quelli pre e post-lezione del programma di studi ML presso https://aka.ms/ml-beginners

## Configurazione del progetto

```
npm ci
```

Usa Node.js 22.12 o versioni successive. L'app usa Vue 3, Vue Router 4, Vue I18n 11,
e Vite. L'output di produzione rimane in `dist`.

### Compila e ricarica automaticamente durante lo sviluppo

```
npm run serve
```

### Compila e minimizza per la produzione

```
npm run build
```

### Controlla i file con il linter

```
npm run lint
```

Usa `npm run lint -- --fix` per applicare correzioni automatiche.

### Controlla i dati dei quiz e il fallback della lingua

```
npm test
```

### Personalizza la configurazione

Consulta la [documentazione di riferimento sulla configurazione di Vite](https://vite.dev/config/). Per una distribuzione
in una sottodirectory, compila con `npm run build -- --base=/your-path/` e configura
il tuo host affinché gestisca `index.html` per le route lato client, come `/quiz/1`.

Riconoscimenti: grazie alla versione originale di questa app per quiz: https://github.com/arpan45/simple-quiz-vue

## Distribuzione in Azure

Ecco una guida dettagliata per iniziare:

1. Crea un fork di un repository GitHub
Assicurati che il codice della tua app web statica si trovi nel tuo repository GitHub. Crea un fork di questo repository.

2. Crea un'app Web statica di Azure
- Crea un [account Azure](http://azure.microsoft.com)
- Vai al [portale Azure](https://portal.azure.com) 
- Fai clic su «Crea una risorsa» e cerca «Static Web App».
- Fai clic su «Crea».

3. Configura l'app Web statica
- Informazioni di base: Sottoscrizione: seleziona la tua sottoscrizione Azure.
- Gruppo di risorse: crea un nuovo gruppo di risorse o usane uno esistente.
- Nome: assegna un nome alla tua app web statica.
- Area geografica: scegli l'area più vicina ai tuoi utenti.

- #### Dettagli della distribuzione:
- Origine: seleziona «GitHub».
- Account GitHub: autorizza Azure ad accedere al tuo account GitHub.
- Organizzazione: seleziona la tua organizzazione GitHub.
- Repository: scegli il repository che contiene la tua app web statica.
- Branch: seleziona il branch da cui vuoi eseguire la distribuzione.

- #### Dettagli della compilazione:
- Preimpostazioni di compilazione: scegli il framework con cui è realizzata la tua app (ad es. React, Angular, Vue e così via.).
- Percorso dell'app: specifica la cartella che contiene il codice dell'app (ad es. / se si trova nella directory principale).
- Percorso dell'API: se hai un'API, specificane il percorso (facoltativo).
- Percorso di output: specifica la cartella in cui viene generato l'output della compilazione (ad es. build o dist).

4. Verifica e crea
Verifica le impostazioni e fai clic su «Crea». Azure configurerà le risorse necessarie e creerà un workflow GitHub Actions nel tuo repository.

5. Workflow di GitHub Actions
Azure creerà automaticamente un file di workflow GitHub Actions nel tuo repository (.github/workflows/azure-static-web-apps-<name>.yml). Questo workflow gestirà il processo di compilazione e distribuzione.

6. Monitora la distribuzione
Vai alla scheda «Actions» nel tuo repository GitHub.
Dovresti vedere un workflow in esecuzione. Questo workflow compilerà e distribuirà la tua app web statica su Azure.
Al termine del workflow, la tua app sarà online all'URL Azure fornito.

### File di workflow di esempio

Ecco un esempio di come potrebbe apparire il file di workflow GitHub Actions:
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

### Risorse aggiuntive
- [Documentazione di Azure Static Web Apps](https://learn.microsoft.com/azure/static-web-apps/getting-started)
- [Documentazione di GitHub Actions](https://docs.github.com/actions/use-cases-and-examples/deploying/deploying-to-azure-static-web-app)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->