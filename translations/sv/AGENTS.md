# AGENTS.md

Instruktioner för kodningsagenter som arbetar med **Machine Learning for Beginners**. För den mänskliga introduktionen, läs [README.md](README.md). Regler för människor finns i [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) och [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Översättningar får inte ändras

`translations/`, `translated_images/` och alla nästlade mappar som heter `translations` eller `translated_images` genereras automatiskt av Co-op Translator.

- Redigera, lint-kontrollera, kör, validera, länkkontrollera, byt namn på, flytta eller ta bort aldrig filer i dessa sökvägar.
- Översätt inte innehåll manuellt. Redigera endast den engelska källan; översättningsflödet hämtar upp ändringen.
- Ta inte med dessa sökvägar i något skript, någon sökning, något arbetsflödes sökvägsfilter eller någon rapport som du lägger till.
- Be den som skickat in en pull request att ta bort manuellt redigerade översatta filer.
- Den här regeln gäller även nästlade mappar som används av program, inklusive `quiz-app/src/assets/translations/`. Granska inte filer i dessa mappar och kör inga kommandon som läser dem; behandla dem som otillgängliga och rapportera om det hindrar en begärd kontroll.

## Projektöversikt

En kostnadsfri kurs i klassisk maskininlärning för nybörjare, upplagd över 12 veckor och 26 lektioner. Varje lektion använder verkliga data från kulturer runt om i världen, så behåll temat ”resa runt i världen”, lektionsordningen och den vänliga tonen.

| Mapp | Ämne |
| --- | --- |
| `1-Introduction/` | Grunderna i ML, historia, rättvisa, tekniker |
| `2-Regression/` | Regression med Python och R |
| `3-Web-App/` | Flask-app som använder en picklad modell |
| `4-Classification/` | Klassificerare samt ONNX-appen i `4-Applied/` |
| `5-Clustering/` | Klustring |
| `6-NLP/` | Naturlig språkbehandling |
| `7-TimeSeries/` | Prognostisering med ARIMA och SVR |
| `8-Reinforcement/` | Q-learning och Gymnasium |
| `9-Real-World/` | Tillämpningar och ansvarsfull AI |
| `quiz-app/` | Quizapp med Vue 3 och Vite (52 frågesporter) |
| `index.html` | Docsify-webbplats (inget byggsteg) |

En lektionsmapp innehåller vanligtvis `README.md`, `notebook.ipynb`, `solution/` (Python-anteckningsbok och `solution/R/*.rmd`), `assignment.md` och `images/`. Behåll scikit-learn som kärnbibliotek. Djupinlärning hör hemma i AI-for-Beginners, inte här.

## Konfigurationskommandon

Hämta endast den engelska källan (sparse checkout, körs en gång efter kloning):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python-miljö (Python 3.11 eller senare):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R-miljö (öppna `.rmd` filerna i RStudio eller VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Quizapp (Node.js 22.12 eller senare). Starta inte appen och kör inte quiztester/bygge enligt undantaget för översättningar: de läser in den nästlade `quiz-app/src/assets/translations/` mappen. CI installerar beroenden och lint-kontrollerar endast källfiler som inte är översättningar.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify-webbplats:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF-export (Node.js 22 eller senare samt Google Chrome eller Microsoft Edge). `export-pdf.mjs` omvandlar lektionerna som listas i `docs/_sidebar.md` till `pdf/readme.pdf`. Den läser, länkar eller begär aldrig översättningsmappar, och webbläsaren får endast läsa in lokala engelska bilder. Lektionernas HTML parsas och rensas från skript och annat aktivt innehåll, och sidan visas med JavaScript inaktiverat. Ange `PDF_BROWSER_PATH` om du vill använda en annan Chromium-baserad webbläsare. `pdf/readme.pdf` är den publicerade kopian, så checka inte in en återskapad PDF med orelaterade ändringar.

```bash
npm ci
npm run convert
```

Codespaces och utvecklingscontainrar: öppna kodförrådet i en Codespace. `.devcontainer/` tillhandahåller Python och Node. Kör Python-kommandona ovan när den har startat.

## Bygg- och testkommandon

Kör de kommandon som passar dina ändringar innan du är klar. CI använder samma kommandon.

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

- **R-lektioner:** installera paket från `r-packages.txt` med `pak`, och återge sedan en med `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Länkar:** `lychee` kontrollerar engelsk Markdown. Arbetsflödet i `.github/workflows/validate-content.yml` visar de exakta argumenten och undantagen. Åtgärda eller ersätt inaktuella länkar. Lägg till en exakt URL i `.lycheeignore` först efter att du har bekräftat att sidan är tillgänglig men blockerar automatiska kontroller. Lägg till ett ankare för varje undantag så att andra sidor på samma värd fortfarande kontrolleras.
- **Undantag för anteckningsböcker:** `.github/scripts/run_notebooks.py` listar exempel som inte kan köras utan tillsyn eftersom de är utgångspunkter eller kräver externa datauppsättningar eller paket. Fel i alla körda block i anteckningsböckerna gör att valideringen misslyckas; ta bort ett undantag när dess förutsättning är uppfylld. Tabellen visar Gymnasium-lösningen, som tränas i cirka 5 till 7 minuter, en längre timeout per cell. `LONG_RUNNING` tabell

## Kodstil och innehållsriktlinjer

- Skriv Python enligt PEP 8, med tydliga namn och korta kommentarer för komplicerade steg.
- Använd aktuella API:er: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` i stället för `append`tilldelning i stället för `inplace=True`, `gymnasium` i stället för `gym`, och inga borttagna NumPy-alias som `np.float` eller `np.int`.
- Anteckningsböcker: rensa eller kör om utdata så att de inte innehåller spårningar eller varningar om föråldrade funktioner. Ange `random_state` för allt som är slumpmässigt så att resultaten kan upprepas. Lagra aldrig hemligheter, token eller privata sökvägar.
- Skriv nybörjarvänligt, välkomnande och uppmuntrande. Förklara varje term första gången den förekommer och bygg vidare från enkel till mer komplex kod.
- Behåll lektionsstrukturen: README, anteckningsbok, lösning, uppgift och frågesporter. Behåll lektionsnummer, quiz-ID:n, datauppsättningsnamn och länkar oförändrade. Om du måste byta namn på något uppdaterar du alla engelska hänvisningar.
- Tillgänglighet: meningsfull alternativtext, beskrivande länktext (aldrig ”här”)och rubriknivåer i rätt ordning.
- Se till att kodavsnitten i README är identiska med koden i anteckningsboken eller lösningen som de beskriver.

## Beroenden och säkerhet

- Python-paket finns i `requirements.txt` (elever), `requirements-dev.txt` (underhållare), och `requirements-onnx.txt` (det valfria beroendet för ONNX Runtime-smoketestet). Flask-lektionen har också `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node-paket finns i `package.json` (rotmappen för PDF-exporten: `marked`, `parse5`, som parsar lektionernas HTML så att aktivt innehåll kan tas bort, och `playwright-core`, som styr en installerad webbläsare och inte hämtar några filer) och `quiz-app/package.json`, vart och ett med en `package-lock.json`. Låsfilernas URL:er ska peka på offentliga paketregister.
- Kontrollera aktuella versioner på PyPI och npm samt i projektets versionsinformation när du arbetar. Förlita dig inte på versioner ur minnet, och ange källan när du ändrar en lägsta version eller en fastställd version.
- Uppgradera ett tema i taget, kör motsvarande kommandon ovan och se till att `npm audit` inte innehåller några allvarliga eller kritiska fynd.
- Checka aldrig in hemligheter, API-nycklar, token eller privata URL:er.
- Arbetsflöden använder `permissions: contents: read` om inte ett jobb behöver mer, och fäst åtgärder vid ett fullständigt commit-SHA med versionen i en kommentar.
- Dependabot öppnar grupperade veckovisa uppdateringar för pip, npm, devcontainers, Docker och GitHub Actions (`.github/dependabot.yml`). Slå endast ihop en Dependabot-pull request när kontrollerna har godkänts och ändringen är en mindre uppdatering eller korrigering. Flagga större uppdateringar för en underhållare.
- Pickle är inte säkert för opålitliga filer. Läs endast in modeller som du själv har tränat och behåll webbapparna som lokala inlärningsdemon.

## Instruktioner för pull requests

- Skapa en gren från `main` med ett kort namn, till exempel `fix/regression-lesson-3-typo`. Gör aldrig en force-push till `main` och kringgå inte grenskyddet.
- Titel format: `[Section] Brief description`, till exempel `[Regression] Fix typo in lesson 5`.
- Håll varje pull request liten och fokuserad på ett tema.
- Beskriv vad som ändrats och varför. Länka till ärenden med `Fixes #123`. Ge erkännande till bidragsgivare vars arbete du bygger vidare på.
- Innan du öppnar den: kör relevanta kommandon ovan, kontrollera att länkar och bilder fungerar och bekräfta att ingen översättningssökväg har ändrats.
- Skriv under Microsoft Contributor License Agreement och följ [uppförandekoden](CODE_OF_CONDUCT.md).
- Ändringar i `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` och `CONTRIBUTING.md` måste granskas av en mänsklig underhållare.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->