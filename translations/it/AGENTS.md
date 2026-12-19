# AGENTS.md

Istruzioni per gli agenti di codifica che lavorano in **Machine Learning for Beginners**. Per l'introduzione per gli esseri umani, leggi [README.md](README.md). Le regole per le persone si trovano in [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) e [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Le traduzioni sono off limits

`translations/`, `translated_images/` e qualsiasi cartella annidata chiamata `translations` o `translated_images` vengono generate automaticamente da Co-op Translator.

- Non modificare, eseguire il linting, eseguire, convalidare, controllare i link, rinominare, spostare o eliminare file in questi percorsi.
- Non tradurre mai i contenuti manualmente. Modifica solo la sorgente inglese; la pipeline di traduzione la elaborerà.
- Escludi questi percorsi da ogni script, ricerca, filtro dei percorsi dei workflow e report che aggiungi.
- A una pull request che modifica manualmente file tradotti dovrebbe essere chiesto di rimuoverli.
- Questa regola si applica anche alle cartelle annidate utilizzate dalle applicazioni, incluse `quiz-app/src/assets/translations/`. Non esaminare né eseguire comandi che leggono file in queste cartelle; considerale non disponibili e segnala se ciò impedisce un controllo richiesto.

## Panoramica del progetto

Un corso gratuito di machine learning classico per principianti, della durata di 12 settimane e composto da 26 lezioni. Ogni lezione utilizza dati reali provenienti da culture di tutto il mondo: mantieni quindi il tema del «viaggio intorno al mondo», l'ordine delle lezioni e il tono amichevole.

| Cartella | Argomento |
| --- | --- |
| `1-Introduction/` | Fondamenti di ML, storia, equità, tecniche |
| `2-Regression/` | Regressione con Python e R |
| `3-Web-App/` | App Flask che serve un modello serializzato con pickle |
| `4-Classification/` | Classificatori, oltre all'app ONNX in `4-Applied/` |
| `5-Clustering/` | Clustering |
| `6-NLP/` | Elaborazione del linguaggio naturale |
| `7-TimeSeries/` | Previsioni con ARIMA e SVR |
| `8-Reinforcement/` | Q-learning e Gymnasium |
| `9-Real-World/` | Applicazioni e IA responsabile |
| `quiz-app/` | App quiz con Vue 3 e Vite (52 quiz) |
| `index.html` | Sito Docsify (nessuna fase di build) |

Una cartella di lezione normalmente contiene `README.md`, `notebook.ipynb`, `solution/` (notebook Python e `solution/R/*.rmd`), `assignment.md` e `images/`. Mantieni scikit-learn come libreria principale. Il deep learning appartiene a AI-for-Beginners, non qui.

## Comandi di configurazione

Estrai solo la sorgente inglese (checkout sparse, da eseguire una volta dopo la clonazione):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Ambiente Python (Python 3.11 o versione successiva):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Ambiente R (apri i file `.rmd` in RStudio o VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

App quiz (Node.js 22.12 o versione successiva). In base all'esclusione delle traduzioni, non avviare l'app né eseguire i test dei quiz/o la build: caricano la cartella annidata `quiz-app/src/assets/translations/` . CI installa le dipendenze ed esegue il linting solo sui file sorgente non tradotti.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Sito Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Esportazione PDF (Node.js 22 o versione successiva, più Google Chrome o Microsoft Edge). `export-pdf.mjs` trasforma in `docs/_sidebar.md` le lezioni elencate in `pdf/readme.pdf`. Non legge, collega né richiede mai cartelle di traduzione e il browser può caricare solo immagini inglesi locali. L'HTML delle lezioni viene analizzato e ripulito da script e altri contenuti attivi, e la pagina viene visualizzata con JavaScript disabilitato. Imposta `PDF_BROWSER_PATH` per utilizzare un altro browser basato su Chromium. `pdf/readme.pdf` è la copia pubblicata, quindi non salvare una versione PDF rigenerata con modifiche non correlate.

```bash
npm ci
npm run convert
```

Codespaces e container di sviluppo: apri il repository in un Codespace. `.devcontainer/` fornisce Python e Node. Una volta avviato, esegui i comandi Python riportati sopra.

## Comandi di build e test

Prima di terminare, esegui i controlli pertinenti alle tue modifiche. CI utilizza gli stessi comandi.

```bash
# Run every English notebook and check stored outputs
python .github/scripts/run_notebooks.py --timeout 300
# Fast check of stored outputs only (no execution)
python .github/scripts/run_notebooks.py --check-only

# Flask app: trains the model, then tests the home page and a prediction
python -m unittest discover -s 3-Web-App/1-Web-App/solution/web-app -p test_app.py -v

# ONNX app: model loads and makes one prediction
python -m pip install -r requirements-onnx.txt
python .github/scripts/smoke_onnx.py

# Quiz-app source lint only; do not run tests/build because they load excluded locale data
cd quiz-app && npm ci && npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'

# PDF export: sidebar order, link and image rewriting, and translation exclusions (run from the root)
npm ci && node --test .github/tests/pdf-export.test.mjs
```

- **Lezioni R:** installa i pacchetti da `r-packages.txt` con `pak`, quindi esegui il rendering di uno con `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Link:** `lychee` controlla il Markdown inglese. Il workflow in `.github/workflows/validate-content.yml` mostra gli argomenti e le esclusioni esatti. Correggi o sostituisci i link non funzionanti. Aggiungi un URL esatto a `.lycheeignore` solo dopo aver confermato che la pagina è attiva ma blocca i controlli automatici. Aggiungi un'eccezione specifica per ogni ancora, così le altre pagine sullo stesso host continuano a essere controllate.
- **Esclusioni dei notebook:** `.github/scripts/run_notebooks.py` elenca gli esempi che non possono essere eseguiti senza supervisione perché sono introduttivi oppure richiedono set di dati o pacchetti esterni. Gli errori in qualsiasi blocco di notebook eseguito invalidano la convalida; rimuovi un'esclusione quando il relativo prerequisito è soddisfatto. La sua `LONG_RUNNING` tabella indica la soluzione Gymnasium, che richiede circa 5-7 minuti di addestramento, un timeout per cella più lungo.

## Stile del codice e convenzioni sui contenuti

- Scrivi codice Python conforme a PEP 8, usando nomi chiari e brevi commenti per i passaggi complessi.
- Usa le API attuali: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` anziché `append`, assegnazione anziché `inplace=True`, `gymnasium` anziché `gym`, e non usare alias NumPy rimossi come `np.float` o `np.int`.
- Notebook: cancella o riesegui gli output in modo che non contengano traceback né avvisi di deprecazione. Imposta `random_state` per qualsiasi elemento casuale, così i risultati sono riproducibili. Non salvare mai segreti, token o percorsi personali.
- Scrittura: adatta ai principianti, accogliente e incoraggiante. Definisci ogni termine quando compare per la prima volta e sviluppa il codice passando dal semplice al complesso.
- Mantieni la struttura delle lezioni: README, notebook, soluzione, esercizio e quiz. Mantieni invariati i numeri delle lezioni, gli ID dei quiz, i nomi dei set di dati e i link. Se devi rinominare qualcosa, aggiorna tutti i riferimenti in inglese.
- Accessibilità: testo alternativo significativo, testo descrittivo per i link (mai «qui»), e livelli dei titoli in ordine.
- Mantieni identici gli snippet di codice nei README e il codice del notebook o della soluzione che descrivono.

## Dipendenze e sicurezza

- I pacchetti Python si trovano in `requirements.txt` (studenti), `requirements-dev.txt` (manutentori), e `requirements-onnx.txt` (la dipendenza facoltativa per il test rapido di ONNX Runtime). Anche la lezione Flask include `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- I pacchetti Node si trovano in `package.json` (nella radice, per l'esportazione PDF: `marked`, `parse5`, che analizza l'HTML delle lezioni per rimuovere i contenuti attivi, e `playwright-core`, che controlla un browser installato e non scarica nulla) e `quiz-app/package.json`, ciascuno con un `package-lock.json`. I file di lock devono utilizzare URL di registry pubblici.
- Al momento dell'esecuzione, cerca le versioni correnti su PyPI, npm e nelle note di rilascio del progetto. Non fare affidamento sulle versioni ricordate e indica la fonte quando modifichi una versione minima o fissata.
- Aggiorna un tema alla volta, esegui i comandi pertinenti riportati sopra e mantieni `npm audit` senza vulnerabilità di gravità alta o critica.
- Non salvare mai segreti, chiavi API, token o URL privati.
- I workflow utilizzano `permissions: contents: read` a meno che un job non richieda di più, e fissano le action a un SHA di commit completo, indicando la versione in un commento.
- Dependabot apre aggiornamenti settimanali raggruppati per pip, npm, devcontainers, Docker e GitHub Actions (`.github/dependabot.yml`). Unisci una pull request di Dependabot solo quando i controlli hanno esito positivo e la modifica è un aggiornamento minor o patch. Segnala gli aggiornamenti major a un manutentore.
- Pickle non è sicuro per file non attendibili. Carica solo modelli che hai addestrato tu e mantieni le app web come demo didattiche locali.

## Istruzioni per le pull request

- Crea un branch da `main` con un nome breve come `fix/regression-lesson-3-typo`. Non eseguire mai un force-push su `main` né aggirare la protezione dei branch.
- Formato del titolo: `[Section] Brief description`, ad esempio `[Regression] Fix typo in lesson 5`.
- Mantieni ogni pull request breve e incentrata su un solo tema.
- Nella descrizione, indica cosa è cambiato e perché. Collega le issue con `Fixes #123`. Riconosci il contributo di chi ha realizzato il lavoro su cui ti basi.
- Prima di aprire la pull request: esegui i comandi pertinenti riportati sopra, controlla che link e immagini funzionino e verifica che non siano stati modificati percorsi di traduzione.
- Firma il Microsoft Contributor License Agreement e rispetta il [Codice di condotta](CODE_OF_CONDUCT.md).
- Le modifiche a `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` e `CONTRIBUTING.md` richiedono la revisione di un manutentore umano.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->