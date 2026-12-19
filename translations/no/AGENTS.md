# AGENTS.md

Instruksjoner for kodeagenter som arbeider i **Machine Learning for Beginners**. For introduksjonen for mennesker, les [README.md](README.md). Regler for bidragsytere finnes i [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) og [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Ikke rør oversettelsene

`translations/`, `translated_images/` og enhver undermappe som heter `translations` eller `translated_images` genereres automatisk av Co-op Translator.

- Rediger, lint, kjør, valider, sjekk lenker i, gi nytt navn til, flytt eller slett aldri filer i disse banene.
- Ikke oversett innhold manuelt. Rediger bare den engelske kilden; oversettelsesprosessen tar den derfra.
- Ikke ta med disse banene i skript, søk, filter for arbeidsflytbaner eller rapporter du legger til.
- Be om at en pull-forespørsel som redigerer oversatte filer manuelt, fjerner disse endringene.
- Denne regelen gjelder også for undermapper som brukes av applikasjoner, inkludert `quiz-app/src/assets/translations/`. Ikke undersøk eller kjør kommandoer som leser filer i disse mappene; behandle dem som utilgjengelige, og opplys om dette hindrer en forespurt kontroll.

## Prosjektoversikt

Et gratis 12-ukers kurs i klassisk maskinlæring for nybegynnere, med 26 leksjoner. Hver leksjon bruker ekte data fra kulturer over hele verden, så behold temaet «en reise rundt i verden», rekkefølgen på leksjonene og den vennlige tonen.

| Mappe | Tema |
| --- | --- |
| `1-Introduction/` | Grunnleggende ML, historie, rettferdighet, teknikker |
| `2-Regression/` | Regresjon med Python og R |
| `3-Web-App/` | Flask-app som serverer en picklet modell |
| `4-Classification/` | Klassifikatorer, samt ONNX-appen i `4-Applied/` |
| `5-Clustering/` | Klyngedannelse |
| `6-NLP/` | Naturlig språkbehandling |
| `7-TimeSeries/` | Prognoser med ARIMA og SVR |
| `8-Reinforcement/` | Q-læring og Gymnasium |
| `9-Real-World/` | Applikasjoner og ansvarlig KI |
| `quiz-app/` | Vue 3- og Vite-quizapp (52 quizer) |
| `index.html` | Docsify-nettsted (ingen byggetrinn) |

En leksjonsmappe inneholder vanligvis `README.md`, `notebook.ipynb`, `solution/` (Python-notatbok og `solution/R/*.rmd`), `assignment.md` og `images/`. Behold scikit-learn som hovedbibliotek. Dyp læring hører hjemme i AI-for-Beginners, ikke her.

## Kommandoer for oppsett

Hent bare den engelske kilden (sparse checkout, kjør én gang etter kloning):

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

R-miljø (åpne `.rmd` filene i RStudio eller VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Quizapp (Node.js 22.12 eller nyere). Ikke start appen eller kjør quiztester/bygg: de laster inn den nestede `quiz-app/src/assets/translations/` mappen. CI installerer avhengigheter og kjører lint bare på kildefiler som ikke er oversettelser.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify-nettsted:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF-eksport (Node.js 22 eller nyere, samt Google Chrome eller Microsoft Edge). `export-pdf.mjs` konverterer leksjonene som er oppført i `docs/_sidebar.md` til `pdf/readme.pdf`. Den leser, lenker til eller ber aldri om oversettelsesmapper, og nettleseren kan bare laste inn lokale engelske bilder. HTML for leksjonene analyseres og renses for skript og annet aktivt innhold, og siden vises med JavaScript deaktivert. Angi `PDF_BROWSER_PATH` for å bruke en annen Chromium-basert nettleser. `pdf/readme.pdf` er den publiserte kopien, så ikke sjekk inn en regenerert PDF med uvedkommende endringer.

```bash
npm ci
npm run convert
```

Codespaces og utviklingscontainere: Åpne repositoriet i et Codespace. `.devcontainer/` gir deg Python og Node. Kjør Python-kommandoene ovenfor når det har startet.

## Kommandoer for bygging og testing

Kjør det som passer til endringen din før du er ferdig. CI bruker de samme kommandoene.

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

- **R-leksjoner:** installer pakker fra `r-packages.txt` med `pak`, og gjengi deretter én med `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Lenker:** `lychee` kontrollerer engelsk Markdown. Arbeidsflyten i `.github/workflows/validate-content.yml` viser de nøyaktige argumentene og unntakene. Reparer eller erstatt døde lenker. Legg bare til en nøyaktig URL i `.lycheeignore` etter at du har bekreftet at siden er tilgjengelig, men blokkerer automatiske kontrollere. Avgrens hvert unntak med et anker, slik at andre sider på samme vert fortsatt kontrolleres.
- **Notatbøker som hoppes over:** `.github/scripts/run_notebooks.py` viser eksempler som ikke kan kjøres uten tilsyn fordi de er utgangspunkt eller krever eksterne datasett eller pakker. Feil i alle kjørte notatblokkceller gjør valideringen mislykket; fjern et unntak når forutsetningen er oppfylt. Tabellen `LONG_RUNNING` angir tidsavbruddet for hver celle for Gymnasium-løsningen, som trenes i omtrent 5 til 7 minutter, til en lengre varighet.

## Konvensjoner for kodestil og innhold

- Skriv Python i tråd med PEP 8, med tydelige navn og korte kommentarer for vanskelige trinn.
- Bruk oppdaterte API-er: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` i stedet for `append`, tilordning i stedet for `inplace=True`, `gymnasium` i stedet for `gym`, og unngå fjernede NumPy-aliaser som `np.float` eller `np.int`.
- Notatbøker: Tøm eller kjør utdataene på nytt, slik at ingen inneholder sporingslogger eller advarsler om foreldede funksjoner. Angi `random_state` for alt som er tilfeldig, slik at resultatene kan gjentas. Lagre aldri hemmeligheter, tokener eller private baner.
- Skriving: Vær nybegynnervennlig, imøtekommende og oppmuntrende. Forklar hvert begrep første gang det dukker opp, og bygg opp koden fra enkel til kompleks.
- Behold leksjonsstrukturen: README, notatbok, løsning, oppgave og quizer. Behold leksjonsnumre, quiz-ID-er, datasett-navn og lenker uendret. Hvis du må endre navn på noe, oppdater alle referanser på engelsk.
- Tilgjengelighet: meningsfull alternativ tekst, beskrivende lenketekst (aldri «her»), og overskriftsnivåer i riktig rekkefølge.
- Hold kodeeksempler i README identiske med koden i notatboken eller løsningen de beskriver.

## Avhengigheter og sikkerhet

- Python-pakker ligger i `requirements.txt` (deltakere), `requirements-dev.txt` (vedlikeholdere), og `requirements-onnx.txt` (den valgfrie avhengigheten ONNX Runtime for røyktester). Flask-leksjonen har også `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node-pakker ligger i `package.json` (rotmappen for PDF-eksporten: `marked`, `parse5`, som analyserer HTML for leksjonene slik at aktivt innhold kan fjernes, og `playwright-core`, som styrer en installert nettleser og ikke laster ned noe) og `quiz-app/package.json`, begge med en `package-lock.json`. Låsefiler må bruke URL-er til offentlige pakkeregistre.
- Slå opp gjeldende versjoner på PyPI og npm, og i prosjektets versjonsnotater, når du arbeider med endringen. Ikke stol på versjoner du husker; oppgi kilden når du endrer en minimumsversjon eller en låst versjon.
- Oppgrader én pakkegruppe om gangen, kjør de relevante kommandoene ovenfor, og hold `npm audit` fri for alvorlige og kritiske funn.
- Sjekk aldri inn hemmeligheter, API-nøkler, tokener eller private URL-er.
- Arbeidsflyter bruker `permissions: contents: read` med mindre en jobb trenger mer, og lås handlinger til en fullstendig commit-SHA med versjonen i en kommentar.
- Dependabot åpner ukentlige grupperte oppdateringer for pip, npm, devcontainers, Docker og GitHub Actions (`.github/dependabot.yml`). Slå sammen en Dependabot-pull-forespørsel bare når kontrollene består og endringen er en mindre versjonsoppdatering eller en feilretting. Merk større oppdateringer for en vedlikeholder.
- Pickle er ikke trygt for filer du ikke stoler på. Last bare inn modeller du har trent selv, og behold nettappene som lokale læringsdemoer.

## Instruksjoner for pull-forespørsler

- Opprett en gren fra `main` med et kort navn, for eksempel `fix/regression-lesson-3-typo`. Ikke bruk force-push på `main` eller omgå grenbeskyttelsen.
- Tittelformat: `[Section] Brief description`, for eksempel `[Regression] Fix typo in lesson 5`.
- Hold hver pull-forespørsel liten og knyttet til ett tema.
- Beskriv hva som er endret og hvorfor. Koble til saker med `Fixes #123`. Gi anerkjennelse til bidragsytere som du bygger videre på arbeidet til.
- Før du åpner den: Kjør de relevante kommandoene ovenfor, kontroller at lenker og bilder fungerer, og bekreft at ingen oversettelsesbaner er endret.
- Signer Microsoft Contributor License Agreement og følg [Code of Conduct](CODE_OF_CONDUCT.md).
- Endringer i `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` og `CONTRIBUTING.md` må gjennomgås av en menneskelig vedlikeholder.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->