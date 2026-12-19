# AGENTS.md

Instruktioner til kodeagenter, der arbejder med **Machine Learning for Beginners**. Læs følgende for en introduktion til mennesker: [README.md](README.md). Regler for mennesker findes i [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) og [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Oversættelser er uden for scope

`translations/`, `translated_images/` og enhver indlejret mappe med navnet `translations` eller `translated_images` genereres automatisk af Co-op Translator.

- Redigér, lint, kør, validér, kontrollér links i, omdøb, flyt eller slet aldrig filer i disse stier.
- Oversæt aldrig indhold manuelt. Redigér kun den engelske kilde; oversættelsespipelinen tager den med.
- Udelad disse stier fra alle scripts, søgninger, workflow-stifiltre og rapporter, du tilføjer.
- Bed om, at en pull request, der redigerer oversatte filer manuelt, fjerner disse ændringer.
- Denne regel gælder også indlejrede mapper, der bruges af programmer, herunder `quiz-app/src/assets/translations/`. Undersøg ikke, og kør ikke kommandoer, der læser filer i disse mapper; betragt dem som utilgængelige, og oplys, hvis det forhindrer en ønsket kontrol.

## Projektoversigt

Et gratis kursus i klassisk maskinlæring for begyndere på 12 uger med 26 lektioner. Hver lektion bruger rigtige data fra kulturer over hele verden, så bevar temaet med at "rejse jorden rundt", lektionernes rækkefølge og den venlige tone.

| Mappe | Emne |
| --- | --- |
| `1-Introduction/` | Grundlæggende ML, historie, retfærdighed, teknikker |
| `2-Regression/` | Regression med Python og R |
| `3-Web-App/` | Flask-app, der leverer en picklet model |
| `4-Classification/` | Klassifikatorer samt ONNX-appen i `4-Applied/` |
| `5-Clustering/` | Klyngedannelse |
| `6-NLP/` | Behandling af naturligt sprog |
| `7-TimeSeries/` | Prognoser med ARIMA og SVR |
| `8-Reinforcement/` | Q-learning og Gymnasium |
| `9-Real-World/` | Anvendelser og ansvarlig AI |
| `quiz-app/` | Quizapp med Vue 3 og Vite (52 quizzer) |
| `index.html` | Docsify-websted (intet build-trin) |

En lektionsmappe indeholder normalt `README.md`, `notebook.ipynb`, `solution/` (Python-notesbog og `solution/R/*.rmd`), `assignment.md` og `images/`. Behold scikit-learn som det centrale bibliotek. Deep learning hører til i AI-for-Beginners, ikke her.

## Opsætningskommandoer

Hent kun den engelske kilde (sparse checkout; kør én gang efter kloning):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python-miljø (Python 3.11 eller nyere):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R-miljø (åbn `.rmd` filerne i RStudio eller VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Quizapp (Node.js 22.12 eller nyere). Start ikke appen, og kør ikke quiztests/build under udelukkelsen af oversættelser: de indlæser den indlejrede `quiz-app/src/assets/translations/` mappe. CI installerer afhængigheder og kører lint kun på kildefiler, der ikke er oversættelser.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify-websted:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF-eksport (Node.js 22 eller nyere samt Google Chrome eller Microsoft Edge). `export-pdf.mjs` konverterer lektionerne, der er angivet i `docs/_sidebar.md` til `pdf/readme.pdf`. Den læser, linker til eller anmoder aldrig om oversættelsesmapper, og browseren indlæser kun lokale engelske billeder. Lektionens HTML parses og renses for scripts og andet aktivt indhold, og siden vises med JavaScript deaktiveret. Angiv `PDF_BROWSER_PATH` for at bruge en anden Chromium-baseret browser. `pdf/readme.pdf` er den offentliggjorte kopi, så indsend ikke en regenereret PDF med uvedkommende ændringer.

```bash
npm ci
npm run convert
```

Codespaces og dev-containere: åbn repositoriet i et Codespace. `.devcontainer/` indeholder Python og Node. Kør Python-kommandoerne ovenfor, når det er startet.

## Kommandoer til build og test

Kør de kommandoer, der passer til dine ændringer, inden du afslutter. CI bruger de samme kommandoer.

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

- **R-lektioner:** installér pakker fra `r-packages.txt` med `pak`, og gengiv derefter én med `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Links:** `lychee` kontrollerer engelsk Markdown. Workflowet i `.github/workflows/validate-content.yml` viser de præcise argumenter og udelukkelser. Ret eller erstat døde links. Føj en præcis URL til `.lycheeignore` først efter at have bekræftet, at siden er aktiv, men blokerer automatiske kontrollører. Knyt hver undtagelse til et anker, så andre sider på samme vært stadig kontrolleres.
- **Udeladelser af notesbøger:** `.github/scripts/run_notebooks.py` viser eksempler, der ikke kan køres uden opsyn, fordi de er startskabeloner eller kræver eksterne datasæt eller pakker. Fejl i alle udførte notesbogsblokke medfører, at valideringen fejler; fjern en udeladelse, når dens forudsætning er opfyldt. Dens `LONG_RUNNING` tabel angiver Gymnasium-løsningen, som træner i cirka 5 til 7 minutter, en længere timeout pr. celle.

## Konventioner for kodestil og indhold

- Skriv Python efter PEP 8 med tydelige navne og korte kommentarer til komplicerede trin.
- Brug aktuelle API'er: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` i stedet for `append`, tildeling i stedet for `inplace=True`, `gymnasium` i stedet for `gym`, og ingen fjernede NumPy-aliaser såsom `np.float` eller `np.int`.
- Notesbøger: ryd output, eller kør dem igen, så ingen indeholder stacktraces eller advarsler om forældede funktioner. Angiv `random_state` for alt, der er tilfældigt, så resultaterne kan gentages. Gem aldrig hemmeligheder, tokens eller personlige stier.
- Skrivning: begyndervenlig, imødekommende og opmuntrende. Definér hvert begreb, første gang det optræder, og byg koden op fra det enkle til det komplekse.
- Behold lektionens struktur: README, notesbog, løsning, opgave og quizzer. Behold lektionsnumre, quiz-id'er, datasætnavne og links uændrede. Hvis du er nødt til at omdøbe noget, skal du opdatere alle engelske referencer.
- Tilgængelighed: meningsfuld alternativ tekst, beskrivende linktekst (aldrig "her"), og overskriftsniveauer i rækkefølge.
- Sørg for, at kodestykker i README er identiske med den notesbogs- eller løsningskode, de beskriver.

## Afhængigheder og sikkerhed

- Python-pakker findes i `requirements.txt` (elever), `requirements-dev.txt` (vedligeholdere), og `requirements-onnx.txt` (den valgfrie afhængighed til ONNX Runtime-smoketesten). Flask-lektionen har også `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node-pakker findes i `package.json` (roden, til PDF-eksporten: `marked`, `parse5`, som parser lektionens HTML, så aktivt indhold kan fjernes, og `playwright-core`, som styrer en installeret browser og ikke downloader noget) og `quiz-app/package.json`, som hver især har en `package-lock.json`. Låsefiler skal bruge URL'er til offentlige registre.
- Find aktuelle versioner på PyPI, npm og i projektets versionsnoter, når du arbejder. Stol ikke på versioner, du husker, og angiv kilden, når du ændrer en minimumsversion eller fastlåst version.
- Opdatér ét tema ad gangen, kør de relevante kommandoer ovenfor, og sørg for, at `npm audit` ikke har fund med høj eller kritisk alvorlighedsgrad.
- Indsend aldrig hemmeligheder, API-nøgler, tokens eller private URL'er.
- Workflows bruger `permissions: contents: read` medmindre et job har brug for mere, og fastlås actions til en fuld commit-SHA med versionen i en kommentar.
- Dependabot åbner grupperede ugentlige opdateringer for pip, npm, devcontainers, Docker og GitHub Actions (`.github/dependabot.yml`). Flet kun en Dependabot-pull request, når kontrollerne består, og ændringen er en mindre opdatering eller en rettelse. Gør en vedligeholder opmærksom på større opdateringer.
- Pickle er ikke sikkert for filer, du ikke har tillid til. Indlæs kun modeller, du selv har trænet, og behold webapps som lokale læringsdemoer.

## Instruktioner til pull requests

- Opret en gren fra `main` med et kort navn som `fix/regression-lesson-3-typo`. Foretag aldrig force-push til `main` eller omgå beskyttelsen af grene.
- Titelformat: `[Section] Brief description`, for eksempel `[Regression] Fix typo in lesson 5`.
- Hold hver pull request lille og fokuseret på ét tema.
- Beskriv, hvad der er ændret, og hvorfor. Link til issues med `Fixes #123`. Anerkend bidragydere, hvis arbejde du bygger videre på.
- Inden du åbner den: kør de relevante kommandoer ovenfor, kontrollér, at links og billeder virker, og bekræft, at ingen oversættelsessti er ændret.
- Underskriv Microsoft Contributor License Agreement, og følg [adfærdskodekset](CODE_OF_CONDUCT.md).
- Ændringer af `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` og `CONTRIBUTING.md` skal gennemgås af en menneskelig vedligeholder.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->