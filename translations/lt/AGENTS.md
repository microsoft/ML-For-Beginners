# AGENTS.md

Nurodymai kodavimo agentams, dirbantiems su **Machine Learning for Beginners**. Žmonėms skirtą įvadą rasite faile [README.md](README.md). Žmonėms skirtos taisyklės pateiktos faile [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) ir [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Vertimų keisti negalima

`translations/`, `translated_images/` ir bet kuris įdėtinis aplankas, pavadintas `translations` arba `translated_images` sugeneruojami automatiškai naudojant Co-op Translator.

- Niekada neredaguokite, nelintinkite, nevykdykite, netikrinkite, netikrinkite nuorodų, nepervadinkite, neperkelkite ir netrinkite failų šiuose keliuose.
- Niekada neverkite turinio rankiniu būdu. Redaguokite tik anglišką šaltinį; vertimų apdorojimo grandinė jį perims.
- Neįtraukite šių kelių į jokius savo kuriamus scenarijus, paieškas, darbo eigos kelių filtrus ar ataskaitas.
- Reikėtų paprašyti, kad iš pull request būtų pašalinti rankiniu būdu redaguoti vertimų failai.
- Ši taisyklė taip pat taikoma programų naudojamiems įdėtiniams aplankams, įskaitant `quiz-app/src/assets/translations/`. Netikrinkite ir nevykdykite komandų, kurios skaito šių aplankų failus; laikykite juos nepasiekiamais ir praneškite, jei dėl to negalite atlikti prašomos patikros.

## Projekto apžvalga

Nemokamas 12 savaičių, 26 pamokų klasikinio mašininio mokymosi kursas pradedantiesiems. Kiekvienoje pamokoje naudojami tikri duomenys iš viso pasaulio kultūrų, todėl išlaikykite „kelionės aplink pasaulį“ temą, pamokų tvarką ir draugišką toną.

| Aplankas | Tema |
| --- | --- |
| `1-Introduction/` | ML pagrindai, istorija, sąžiningumas, metodai |
| `2-Regression/` | Regresija su Python ir R |
| `3-Web-App/` | Flask programa, teikianti piklinto modelio paslaugą |
| `4-Classification/` | Klasifikatoriai ir ONNX programa aplanke `4-Applied/` |
| `5-Clustering/` | Klasterizavimas |
| `6-NLP/` | Natūralios kalbos apdorojimas |
| `7-TimeSeries/` | Prognozavimas naudojant ARIMA ir SVR |
| `8-Reinforcement/` | Q-mokymasis ir Gymnasium |
| `9-Real-World/` | Taikymas ir atsakingas DI |
| `quiz-app/` | Vue 3 ir Vite viktorinų programa (52 viktorinos) |
| `index.html` | Docsify svetainė (nereikia kūrimo etapo) |

Pamokos aplanke paprastai yra `README.md`, `notebook.ipynb`, `solution/` (Python bloknotas ir `solution/R/*.rmd`), `assignment.md` ir `images/`. Pagrindine biblioteka palikite scikit-learn. Gilusis mokymasis priklauso AI-for-Beginners, o ne šiam projektui.

## Sąrankos komandos

Atsisiųskite tik anglišką šaltinį (dalinis išsiregistravimas, vykdykite vieną kartą po klonavimo):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python aplinka (Python 3.11 arba naujesnė versija):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R aplinka (atidarykite `.rmd` failus naudodami RStudio arba VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Viktorinų programa (Node.js 22.12 arba naujesnė versija). Pagal vertimų išimtį nepaleiskite programos ir nevykdykite viktorinų testų/kūrimo: jie įkelia įdėtinį `quiz-app/src/assets/translations/` aplanką. CI įdiegia priklausomybes ir lintina tik vertimams nepriskiriamus šaltinio failus.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify svetainė:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF eksportavimas (Node.js 22 arba naujesnė versija ir Google Chrome arba Microsoft Edge). `export-pdf.mjs` pamokas, nurodytas faile `docs/_sidebar.md` į `pdf/readme.pdf`. Ji niekada neskaito vertimų aplankų, nekuria į juos nuorodų ir jų neprašo, o naršyklė gali įkelti tik vietinius angliškus vaizdus. Pamokų HTML išanalizuojamas ir išvalomas nuo scenarijų bei kito aktyvaus turinio, o puslapis atvaizduojamas išjungus JavaScript. Nustatykite `PDF_BROWSER_PATH` jei norite naudoti kitą Chromium pagrindu veikiančią naršyklę. `pdf/readme.pdf` yra paskelbta kopija, todėl neįtraukite iš naujo sugeneruoto PDF su nesusijusiais pakeitimais.

```bash
npm ci
npm run convert
```

Codespaces ir kūrimo konteineriai: atidarykite saugyklą Codespace aplinkoje. `.devcontainer/` pateikia Python ir Node. Paleidę aplinką, vieną kartą įvykdykite aukščiau nurodytas Python komandas.

## Kūrimo ir testavimo komandos

Prieš baigdami atlikite jūsų pakeitimams tinkamas patikras. CI naudoja tas pačias komandas.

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

- **R pamokos:** įdiekite paketus iš `r-packages.txt` naudodami `pak`, tada atvaizduokite vieną iš jų su `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Nuorodos:** `lychee` tikrina anglišką Markdown. Darbo eiga faile `.github/workflows/validate-content.yml` parodo tikslius argumentus ir išimtis. Pataisykite arba pakeiskite neveikiančias nuorodas. Tik patvirtinę, kad puslapis pasiekiamas, bet blokuoja automatines tikrinimo priemones, įtraukite tikslų URL į `.lycheeignore` Tiksliai nurodykite kiekvieną išimtį, kad būtų tikrinami kiti to paties kompiuterio puslapiai.
- **Bloknotų praleidimai:** `.github/scripts/run_notebooks.py` išvardyti pavyzdžiai, kurių negalima vykdyti be priežiūros, nes jie yra pradiniai šablonai arba jiems reikia išorinių duomenų rinkinių ar paketų. Bet kurio vykdyto bloknoto bloko klaida neleidžia patvirtinti pakeitimų; pašalinkite praleidimą, kai reikiama sąlyga įvykdyta. Jo `LONG_RUNNING` lentelėje pateiktam Gymnasium sprendimui, kurio mokymas trunka apie 5–7 minutes, nustatytas ilgesnis vieno langelio laiko limitas.

## Kodo stilius ir turinio nuostatos

- Rašykite Python kodą pagal PEP 8, naudokite aiškius pavadinimus ir trumpus komentarus sudėtingiems veiksmams.
- Naudokite naujausias API: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` vietoj `append`, priskyrimą vietoj `inplace=True`, `gymnasium` vietoj `gym`, taip pat nenaudokite pašalintų NumPy pseudonimų, pvz., `np.float` arba `np.int`.
- Bloknotai: išvalykite arba iš naujo įvykdykite išvestis, kad jose nebūtų atsekamųjų išrašų ar įspėjimų apie pasenusias funkcijas. Nustatykite `random_state` viskam, kas atsitiktina, kad rezultatai būtų pakartojami. Niekada nesaugokite slaptų duomenų, prieigos žetonų ar asmeninių kelių.
- Rašymas: aiškus pradedantiesiems, svetingas ir padrąsinantis. Pirmą kartą pavartoję terminą jį apibrėžkite, o kodą plėtokite nuo paprasto iki sudėtingo.
- Išlaikykite pamokų struktūrą: README, bloknotas, sprendimas, užduotis ir viktorinos. Nepakeiskite pamokų numerių, viktorinų ID, duomenų rinkinių pavadinimų ir nuorodų. Jei ką nors būtina pervadinti, atnaujinkite visas nuorodas anglų kalba.
- Prieinamumas: prasmingas alternatyvusis tekstas, aiškūs nuorodų tekstai (niekada nenaudokite „čia“)ir nuoseklūs antraščių lygiai.
- README kodo fragmentai turi sutapti su atitinkamu kodu bloknote arba sprendime.

## Priklausomybės ir sauga

- Python paketai pateikti faile `requirements.txt` (besimokantiesiems), `requirements-dev.txt` (prižiūrėtojams), taip pat `requirements-onnx.txt` (pasirenkama ONNX Runtime dūmų testavimo priklausomybė). Flask pamoka taip pat turi `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node paketai pateikti faile `package.json` (šakniniame aplanke, skirti PDF eksportavimui: `marked`, `parse5`, kuris išanalizuoja pamokų HTML, kad būtų galima pašalinti aktyvų turinį, ir `playwright-core`, kuri paleidžia įdiegtą naršyklę ir nieko neatsisiunčia) ir `quiz-app/package.json`, kiekvienas su `package-lock.json`. Užrakinimo failuose turi būti naudojami viešų registrų URL.
- Vykdymo metu patikrinkite naujausias versijas PyPI, npm ir projekto leidimo pastabose. Nepasikliaukite atmintyje išlikusiomis versijomis; keisdami minimalią arba fiksuotą versiją, nurodykite šaltinį.
- Atnaujinkite po vieną temą, vykdykite aukščiau nurodytas atitinkamas komandas ir pasirūpinkite, kad `npm audit` nebūtų didelio ir kritinio pavojingumo radinių.
- Niekada neįkelkite į saugyklą slaptų duomenų, API raktų, prieigos žetonų ar privačių URL.
- Darbo eigos naudoja `permissions: contents: read` jei užduočiai nereikia daugiau, o veiksmus fiksuoja pagal visą įvykdymo SHA, komentare nurodydamos versiją.
- Dependabot kas savaitę pateikia sugrupuotus pip, npm, devcontainers, Docker ir GitHub Actions naujinimus (`.github/dependabot.yml`). Sujunkite Dependabot pull request tik tada, kai patikros sėkmingos, o pakeitimas yra smulkusis arba pataisos naujinimas. Apie pagrindinius naujinimus praneškite prižiūrėtojui.
- Pickle nėra saugus nepatikimiems failams. Įkelkite tik savo pačių apmokytus modelius, o žiniatinklio programas naudokite tik kaip vietines mokomąsias demonstracijas.

## Pull request instrukcijos

- Sukurkite šaką iš `main` ir suteikite jai trumpą pavadinimą, pvz., `fix/regression-lesson-3-typo`. Niekada nepriverstinai siųskite pakeitimų į `main` ir neapeikite šakų apsaugos.
- Pavadinimo formatas: `[Section] Brief description`, pavyzdžiui, `[Regression] Fix typo in lesson 5`.
- Kiekvienas pull request turi būti nedidelis ir skirtas vienai temai.
- Aprašyme nurodykite, kas ir kodėl pakeista. Susiekite problemas naudodami `Fixes #123`. Nurodykite autorius, kurių darbu remiatės.
- Prieš pateikdami: vykdykite aukščiau nurodytas atitinkamas komandas, patikrinkite, ar veikia nuorodos ir vaizdai, ir įsitikinkite, kad nepakeistas joks vertimų kelias.
- Pasirašykite Microsoft Contributor License Agreement ir laikykitės [Elgesio kodekso](CODE_OF_CONDUCT.md).
- Pakeitimus faile `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` ir `CONTRIBUTING.md` turi peržiūrėti prižiūrėtojas.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->