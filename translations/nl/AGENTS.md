# AGENTS.md

Instructies voor codeeragenten die werken aan **Machine Learning for Beginners**. Lees voor de introductie voor mensen [README.md](README.md). Regels voor mensen staan in [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) en [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Vertalingen zijn niet toegestaan

`translations/`, `translated_images/` en elke geneste map met de naam `translations` of `translated_images` worden automatisch gegenereerd door Co-op Translator.

- Bewerk, lint, voer uit, valideer, controleer links in, hernoem, verplaats of verwijder nooit bestanden in deze paden.
- Vertaal inhoud nooit handmatig. Bewerk alleen de Engelse bron; de vertaalpijplijn verwerkt deze automatisch.
- Sluit deze paden uit van elk script, elke zoekopdracht, elk filter voor workflowpaden en elk rapport dat je toevoegt.
- Vraag bij een pull request waarin vertaalde bestanden handmatig zijn bewerkt om die wijzigingen ongedaan te maken.
- Deze regel geldt ook voor geneste mappen die door toepassingen worden gebruikt, waaronder `quiz-app/src/assets/translations/`. Bekijk geen bestanden in deze mappen en voer geen opdrachten uit die ze lezen; beschouw ze als niet beschikbaar en meld wanneer dit een gevraagde controle verhindert.

## Projectoverzicht

Een gratis cursus klassieke machine learning van 12 weken en 26 lessen voor beginners. Elke les gebruikt echte gegevens uit culturen over de hele wereld. Behoud daarom het thema van de „reis rond de wereld”, de volgorde van de lessen en de vriendelijke toon.

| Map | Onderwerp |
| --- | --- |
| `1-Introduction/` | Basisbeginselen van ML, geschiedenis, eerlijkheid, technieken |
| `2-Regression/` | Regressie met Python en R |
| `3-Web-App/` | Flask-app die een gepickeld model serveert |
| `4-Classification/` | Classificatiemodellen, plus de ONNX-app in `4-Applied/` |
| `5-Clustering/` | Clustering |
| `6-NLP/` | Natuurlijke taalverwerking |
| `7-TimeSeries/` | Voorspellen met ARIMA en SVR |
| `8-Reinforcement/` | Q-learning en Gymnasium |
| `9-Real-World/` | Toepassingen en verantwoorde AI |
| `quiz-app/` | Quiz-app met Vue 3 en Vite (52 quizzen) |
| `index.html` | Docsify-site (geen buildstap) |

Een lesmap bevat doorgaans `README.md`, `notebook.ipynb`, `solution/` (Python-notebook en `solution/R/*.rmd`), `assignment.md` en `images/`. Gebruik scikit-learn als kernbibliotheek. Deep learning hoort thuis in AI-for-Beginners, niet hier.

## Installatieopdrachten

Haal alleen de Engelse bron op (sparse checkout; voer dit eenmaal uit na het klonen):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python-omgeving (Python 3.11 of hoger):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R-omgeving (open de `.rmd` bestanden in RStudio of VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Quiz-app (Node.js 22.12 of hoger). Start de app niet en voer geen quiztests uit vanwege de uitsluiting van vertalingen/build: deze laden de geneste `quiz-app/src/assets/translations/` map. CI installeert afhankelijkheden en lint alleen bronbestanden die geen vertalingen zijn.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify-site:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF-export (Node.js 22 of hoger, plus Google Chrome of Microsoft Edge). `export-pdf.mjs` zet de lessen die zijn vermeld in `docs/_sidebar.md` om in `pdf/readme.pdf`. Deze leest, koppelt of verzoekt nooit vertaalmappen, en de browser mag alleen lokale Engelse afbeeldingen laden. De HTML van lessen wordt geparseerd en ontdaan van scripts en andere actieve inhoud; de pagina wordt weergegeven met JavaScript uitgeschakeld. Stel `PDF_BROWSER_PATH` in om een andere op Chromium gebaseerde browser te gebruiken. `pdf/readme.pdf` is de gepubliceerde versie; commit daarom geen opnieuw gegenereerde PDF met niet-gerelateerde wijzigingen.

```bash
npm ci
npm run convert
```

Codespaces en devcontainers: open de repository in een Codespace. `.devcontainer/` biedt Python en Node. Voer na het opstarten de Python-opdrachten hierboven eenmaal uit.

## Build- en testopdrachten

Voer vóór afronding de opdrachten uit die van toepassing zijn op je wijziging. CI gebruikt dezelfde opdrachten.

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

- **R-lessen:** installeer pakketten uit `r-packages.txt` met `pak`, en render vervolgens één ervan met `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Links:** `lychee` controleert Engelse Markdown. De workflow in `.github/workflows/validate-content.yml` toont de exacte argumenten en uitsluitingen. Herstel of vervang ongeldige links. Voeg pas een exacte URL toe aan `.lycheeignore` nadat je hebt bevestigd dat de pagina beschikbaar is, maar geautomatiseerde controleprogramma's blokkeert. Voeg aan elke uitzondering een anker toe, zodat andere pagina's op dezelfde host nog steeds worden gecontroleerd.
- **Overgeslagen notebooks:** `.github/scripts/run_notebooks.py` geeft voorbeelden weer die niet zonder toezicht kunnen worden uitgevoerd, omdat het startbestanden zijn of externe datasets of pakketten vereisen. Mislukkingen in elk uitgevoerd notebook blokkeren de validatie; verwijder een uitzondering zodra aan de vereiste is voldaan. De `LONG_RUNNING` tabel geeft de oplossing voor Gymnasium, die ongeveer 5 tot 7 minuten traint, een langere time-out per cel.

## Conventies voor codestijl en inhoud

- Schrijf Python volgens PEP 8, met duidelijke namen en korte opmerkingen bij lastige stappen.
- Gebruik actuele API's: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` in plaats van `append`toewijzing in plaats van `inplace=True`, `gymnasium` in plaats van `gym`en geen verwijderde NumPy-aliassen zoals `np.float` of `np.int`.
- Notebooks: wis of voer uitvoer opnieuw uit, zodat er geen tracebacks of waarschuwingen over verouderde functies in staan. Stel `random_state` in voor alles wat willekeurig is, zodat resultaten reproduceerbaar zijn. Sla nooit geheimen, tokens of persoonlijke paden op.
- Schrijf op een beginnersvriendelijke, gastvrije en aanmoedigende manier. Definieer elke term wanneer die voor het eerst voorkomt en bouw code op van eenvoudig naar complex.
- Behoud de lesstructuur: README, notebook, oplossing, opdracht en quizzen. Houd lesnummers, quiz-ID's, datasetnamen en links stabiel. Als je iets moet hernoemen, werk dan elke Engelse verwijzing bij.
- Toegankelijkheid: betekenisvolle alternatieve tekst, beschrijvende linktekst (nooit „hier”)en kopniveaus in de juiste volgorde.
- Houd codefragmenten in README's identiek aan de notebook- of oplossingscode die ze beschrijven.

## Afhankelijkheden en beveiliging

- Python-pakketten staan in `requirements.txt` (cursisten), `requirements-dev.txt` (beheerders), en `requirements-onnx.txt` (de optionele afhankelijkheid ONNX Runtime voor rooktests). De Flask-les heeft ook `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node-pakketten staan in `package.json` (de hoofdmap, voor de PDF-export: `marked`, `parse5`, die HTML van lessen parseert zodat actieve inhoud kan worden verwijderd, en `playwright-core`, die een geïnstalleerde browser aanstuurt en niets downloadt) en `quiz-app/package.json`, elk met een `package-lock.json`. Lockfiles moeten URL's van openbare pakketregisters gebruiken.
- Zoek op het moment zelf de actuele versies op PyPI, npm en in de releaseopmerkingen van het project. Vertrouw niet op versies die je je herinnert en vermeld de bron wanneer je een minimumversie of vastgepinde versie wijzigt.
- Werk één thema tegelijk bij, voer de bijbehorende opdrachten hierboven uit en zorg dat `npm audit` geen ernstige of kritieke bevindingen bevat.
- Commit nooit geheimen, API-sleutels, tokens of privé-URL's.
- Workflows gebruiken `permissions: contents: read` tenzij een taak meer nodig heeft, en pin acties vast op een volledige commit-SHA met de versie in een opmerking.
- Dependabot opent wekelijks gegroepeerde updates voor pip, npm, devcontainers, Docker en GitHub Actions (`.github/dependabot.yml`). Voeg een pull request van Dependabot alleen samen wanneer de controles slagen en de wijziging een minor- of patchupdate is. Wijs major-updates aan een beheerder toe.
- Pickle is niet veilig voor niet-vertrouwde bestanden. Laad alleen modellen die je zelf hebt getraind en houd de webapps als lokale leerdemo's.

## Instructies voor pull requests

- Maak een branch vanaf `main` met een korte naam zoals `fix/regression-lesson-3-typo`. Force-push nooit naar `main` en omzeil de branchbeveiliging niet.
- Titelindeling: `[Section] Brief description`, bijvoorbeeld `[Regression] Fix typo in lesson 5`.
- Houd elke pull request klein en gericht op één thema.
- Vermeld in de beschrijving wat er is gewijzigd en waarom. Verwijs naar issues met `Fixes #123`. Geef erkenning aan bijdragers op wier werk je voortbouwt.
- Voordat je de pull request opent: voer de relevante opdrachten hierboven uit, controleer of links en afbeeldingen werken en bevestig dat er geen vertaalpad is gewijzigd.
- Onderteken de Microsoft Contributor License Agreement en volg de [Gedragscode](CODE_OF_CONDUCT.md).
- Voor wijzigingen in `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` en `CONTRIBUTING.md` is beoordeling door een menselijke beheerder vereist.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->