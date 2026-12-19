# AGENTS.md

Juhised projektis töötavatele kodeerimisagentidele **Machine Learning for Beginners**. Inimlugejatele mõeldud sissejuhatuse leiate failist [README.md](README.md). Inimestele mõeldud reeglid leiate failist [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) ja [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Tõlkeid ei tohi muuta

`translations/`, `translated_images/` ja ühtegi pesastatud kausta nimega `translations` või `translated_images` genereerib automaatselt Co-op Translator.

- Ärge kunagi muutke, lintige, käivitage, valideerige, kontrollige linke, nimetage ümber, teisaldage ega kustutage nendes asukohtades olevaid faile.
- Ärge tõlkige sisu käsitsi. Muutke ainult ingliskeelset lähteteksti; tõlketorustik töötleb selle.
- Ärge lisage neid asukohti ühegi lisatava skripti, otsingu, töövoo teefiltri ega aruande hulka.
- Paluge tõlgitud faile käsitsi muutval tõmbetaotlusel need muudatused eemaldada.
- See reegel kehtib ka rakenduste kasutatavate pesastatud kaustade kohta, sealhulgas `quiz-app/src/assets/translations/`. Ärge uurige ega käivitage käske, mis loevad nendes kaustades olevaid faile; käsitlege neid kättesaamatutena ja andke teada, kui see takistab soovitud kontrolli tegemist.

## Projekti ülevaade

Tasuta 12-nädalane klassikalise masinõppe kursus algajatele, mis koosneb 26 õppetunnist. Igas õppetunnis kasutatakse pärisandmeid maailma eri kultuuridest, seega hoidke alles „ümber maailma reisimise” teema, õppetundide järjekord ja sõbralik toon.

| Kaust | Teema |
| --- | --- |
| `1-Introduction/` | Masinõppe põhialused, ajalugu, õiglus, tehnikad |
| `2-Regression/` | Regressioon Pythonis ja R-is |
| `3-Web-App/` | Flaski rakendus, mis serveerib pickle'iga serialiseeritud mudelit |
| `4-Classification/` | Klassifikaatorid ja ONNX-i rakendus kaustas `4-Applied/` |
| `5-Clustering/` | Klasterdamine |
| `6-NLP/` | Loomuliku keele töötlemine |
| `7-TimeSeries/` | Prognoosimine ARIMA ja SVR-iga |
| `8-Reinforcement/` | Q-õpe ja Gymnasium |
| `9-Real-World/` | Rakendused ja vastutustundlik tehisintellekt |
| `quiz-app/` | Vue 3 ja Vite'i viktoriinirakendus (52 viktoriini) |
| `index.html` | Docsify sait (ilma ehitamisetapita) |

Õppetunni kaustas on tavaliselt `README.md`, `notebook.ipynb`, `solution/` (Pythoni märkmik ja `solution/R/*.rmd`), `assignment.md` ning `images/`. Hoidke scikit-learn põhiteegina. Süvaõpe kuulub projekti AI-for-Beginners, mitte siia.

## Seadistuskäsud

Hankige ainult ingliskeelne lähtetekst (hõre väljavõte; käivitage üks kord pärast kloonimist):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Pythoni keskkond (Python 3.11 või uuem):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R-i keskkond (avage `.rmd` failid RStudios või VS Code'is):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Viktoriinirakendus (Node.js 22.12 või uuem). Tõlgete välistamise tõttu ärge käivitage rakendust ega viktoriiniteste/ehitamine: need laadivad pesastatud `quiz-app/src/assets/translations/` kausta. CI paigaldab sõltuvused ja lintib ainult tõlgetega mitteseotud lähtetekstifaile.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify sait:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF-i eksportimine (Node.js 22 või uuem ning Google Chrome või Microsoft Edge). `export-pdf.mjs` teisendab failis loetletud õppetunnid `docs/_sidebar.md` -ks `pdf/readme.pdf`. See ei loe, lingi ega päri kunagi tõlkekaustu ning brauser võib laadida ainult kohalikke ingliskeelseid pilte. Õppetunni HTML parsitakse ja puhastatakse skriptidest ning muust aktiivsest sisust ning leht renderdatakse JavaScripti keelatuna. Määrake `PDF_BROWSER_PATH` teise Chromiumi-põhise brauseri kasutamiseks. `pdf/readme.pdf` on avaldatud koopia, seega ärge lisage sissekandesse uuesti loodud PDF-i, kui sellega kaasnevad muudatused pole seotud.

```bash
npm ci
npm run convert
```

Codespaces ja arenduskonteinerid: avage hoidla Codespacesis. `.devcontainer/` pakub Pythoni ja Node'i. Kui keskkond on käivitunud, käivitage eespool toodud Pythoni käsud.

## Ehitamis- ja testimiskäsud

Tehke enne lõpetamist oma muudatusega sobivad kontrollid. CI kasutab samu käske.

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

- **R-i õppetunnid:** paigaldage paketid failist `r-packages.txt` käsuga `pak`ja renderdage seejärel üks märkmik käsuga `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Lingid:** `lychee` kontrollib ingliskeelset Markdowni. Töövoos failis `.github/workflows/validate-content.yml` on toodud täpsed argumendid ja välistused. Parandage või asendage katkised lingid. Lisage täpne URL faili `.lycheeignore` alles pärast seda, kui olete kinnitanud, et leht on aktiivne, kuid blokeerib automaatsed kontrollijad. Lisage erandile ankur, et teisi sama hosti lehti endiselt kontrollitaks.
- **Märkmike vahelejätmised:** `.github/scripts/run_notebooks.py` loetleb näidised, mida ei saa automaatselt käivitada, sest need on alustuseks mõeldud või vajavad väliseid andmestikke või pakette. Iga käivitatud märkmikuploki tõrge nurjab valideerimise; eemaldage vahelejätmine, kui selle eeltingimus on täidetud. Selle `LONG_RUNNING` tabelis on toodud Gymnasiumi lahendus, mille treenimine võtab umbes 5–7 minutit, ning raku pikem ajalõpp.

## Koodistiil ja sisukokkulepped

- Kirjutage Pythonis PEP 8 järgi, kasutage selgeid nimesid ja lisage keerukamate sammude kohta lühikesi kommentaare.
- Kasutage ajakohaseid API-sid: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` asemel `append`, omistamist asemel `inplace=True`, `gymnasium` asemel `gym`ning ärge kasutage eemaldatud NumPy aliaseid, näiteks `np.float` või `np.int`.
- Märkmikud: kustutage väljundid või käivitage märkmik uuesti, et üheski väljundis poleks tagasijälgi ega aegumise hoiatusi. Määrake `random_state` kõigi juhuslike väärtuste jaoks, et tulemused oleksid korratavad. Ärge kunagi salvestage saladusi, tokeneid ega isiklikke failiteid.
- Kirjutamine: olge algajasõbralik, lahke ja innustav. Selgitage iga terminit selle esmakordsel kasutamisel ning arendage koodi lihtsast keerukamani.
- Hoidke õppetunni struktuur: README, märkmik, lahendus, ülesanne ja viktoriinid. Hoidke õppetundide numbrid, viktoriinide ID-d, andmestike nimed ja lingid muutumatuna. Kui peate midagi ümber nimetama, uuendage kõiki ingliskeelseid viiteid.
- Ligipääsetavus: tähenduslik asendustekst, kirjeldavad lingitekstid (mitte kunagi „siin”)ning pealkirjatasemed õiges järjekorras.
- Hoidke README koodinäited samasugustena kui kood märkmikus või lahenduses, mida need kirjeldavad.

## Sõltuvused ja turvalisus

- Pythoni paketid asuvad failis `requirements.txt` (õppijatele), `requirements-dev.txt` (hooldajatele), ning `requirements-onnx.txt` (valikuline ONNX Runtime'i suitsutesti sõltuvus). Flaski õppetunnil on ka `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node'i paketid asuvad failis `package.json` (juurkaustas PDF-i eksportimiseks: `marked`, `parse5`, mis parsib õppetunni HTML-i, et aktiivset sisu saaks eemaldada, ning `playwright-core`, mis juhib paigaldatud brauserit ega laadi alla midagi) ning `quiz-app/package.json`, millest igaühel on `package-lock.json`. Lukufailides tuleb kasutada avaliku registri URL-e.
- Otsige käitamise ajal ajakohaseid versioone PyPI-st, npm-ist ja projekti väljalaskemärkmetest. Ärge tuginege meelde jäetud versioonidele ning muudatuste korral märkige alampiiri või fikseeritud versiooni allikas.
- Uuendage korraga üht teemat, käivitage vastavad käsud eespool ning hoidke `npm audit` vabana kõrge ja kriitilise raskusastmega leidudest.
- Ärge kunagi lisage sissekandesse saladusi, API-võtmeid, tokeneid ega privaatseid URL-e.
- Töövood kasutavad `permissions: contents: read` kui töö ei vaja enamat, ning tegevused tuleb fikseerida täieliku sissekande SHA-ga ja märkuses versioon ära märkida.
- Dependabot avab igal nädalal rühmitatud uuendused pipi, npm-i, devcontainerite, Dockeri ja GitHub Actionsi jaoks (`.github/dependabot.yml`). Ühendage Dependaboti tõmbetaotlus ainult siis, kui kontrollid läbivad ja muudatus on väiksem või paikamisuuendus. Suuremad uuendused suunake hooldajale.
- Pickle pole ebausaldusväärsete failide puhul turvaline. Laadige ainult enda treenitud mudeleid ning hoidke veebirakendused kohalike õppedemodena.

## Tõmbetaotluse juhised

- Looge haru harust `main` lühikese nimega, näiteks `fix/regression-lesson-3-typo`. Ärge kunagi tehke harusse `main` sund-lükkamist ega eirake haru kaitset.
- Pealkirja vorming: `[Section] Brief description`, näiteks `[Regression] Fix typo in lesson 5`.
- Hoidke iga tõmbetaotlus väike ja keskenduge ühele teemale.
- Kirjelduses öelge, mida ja miks muudeti. Viidake probleemidele märgendiga `Fixes #123`. Tunnustage kaasautoreid, kelle tööd edasi arendate.
- Enne tõmbetaotluse avamist: käivitage eespool asjakohased käsud, kontrollige linkide ja piltide toimimist ning veenduge, et ühtegi tõlketeed pole muudetud.
- Allkirjastage Microsoft Contributor License Agreement ja järgige [käitumisjuhendit](CODE_OF_CONDUCT.md).
- Muudatuste jaoks `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` ja `CONTRIBUTING.md` on vaja inimhooldaja ülevaatust.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->