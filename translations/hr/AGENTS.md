# AGENTS.md

Upute za agente za kodiranje koji rade na **Machine Learning for Beginners**. Za ljudski uvod pročitajte [README.md](README.md)Pravila za ljude nalaze se u [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) i [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Prijevodi su zabranjeni

`translations/`, `translated_images/` i bilo koja ugniježđena mapa naziva `translations` ili `translated_images` automatski se generiraju pomoću Co-op Translatora.

- Nikad nemojte uređivati, lintati, izvršavati, provjeravati, provjeravati poveznice, preimenovati, premještati ni brisati datoteke na tim putanjama.
- Nikad nemojte ručno prevoditi sadržaj. Uređujte samo izvorni tekst na engleskom; cjevovod za prijevod preuzima ga.
- Izuzmite te putanje iz svake skripte, pretraživanja, filtra putanja tijeka rada i izvješća koje dodate.
- Od autora zahtjeva za povlačenje koji ručno uređuju prevedene datoteke treba zatražiti da ih uklone.
- Ovo se pravilo odnosi i na ugniježđene mape koje upotrebljavaju aplikacije, uključujući `quiz-app/src/assets/translations/`. Nemojte pregledavati ni pokretati naredbe koje čitaju datoteke u tim mapama; smatrajte ih nedostupnima i navedite kada to onemogućuje traženu provjeru.

## Pregled projekta

Besplatan klasični tečaj strojnog učenja za početnike u trajanju od 12 tjedana i s 26 lekcija. Svaka lekcija koristi stvarne podatke iz kultura diljem svijeta, stoga zadržite temu „putovanja oko svijeta”, redoslijed lekcija i prijateljski ton.

| Mapa | Tema |
| --- | --- |
| `1-Introduction/` | Osnove strojnog učenja, povijest, pravednost, tehnike |
| `2-Regression/` | Regresija u Pythonu i R-u |
| `3-Web-App/` | Aplikacija Flask koja poslužuje serijalizirani model |
| `4-Classification/` | Klasifikatori i aplikacija ONNX u `4-Applied/` |
| `5-Clustering/` | Klasteriranje |
| `6-NLP/` | Obrada prirodnog jezika |
| `7-TimeSeries/` | Predviđanje pomoću ARIMA-e i SVR-a |
| `8-Reinforcement/` | Učenje Q-funkcije i Gymnasium |
| `9-Real-World/` | Primjene i odgovorna umjetna inteligencija |
| `quiz-app/` | Aplikacija za kvizove s Vue 3 i Viteom (52 kviza) |
| `index.html` | Web-mjesto Docsify (bez koraka izgradnje) |

Mapa lekcije obično sadrži `README.md`, `notebook.ipynb`, `solution/` (Pythonovu bilježnicu i `solution/R/*.rmd`), `assignment.md` i `images/`. Zadržite scikit-learn kao temeljnu biblioteku. Duboko učenje pripada projektu AI-for-Beginners, a ne ovdje.

## Naredbe za postavljanje

Preuzmite samo izvorni kod na engleskom (sparse checkout, pokrenite jednom nakon kloniranja):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Pythonovo okruženje (Python 3.11 ili noviji):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Okruženje R-a (otvorite datoteke `.rmd` u RStudiu ili VS Codeu):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Aplikacija za kvizove (Node.js 22.12 ili noviji). Zbog izuzeća za prijevode nemojte pokretati aplikaciju ni testove kvizova/naredbu za izgradnju: oni učitavaju ugniježđenu mapu `quiz-app/src/assets/translations/` . CI instalira ovisnosti i lintanjem provjerava samo izvorne datoteke koje nisu prijevodi.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Web-mjesto Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Izvoz u PDF (Node.js 22 ili noviji te Google Chrome ili Microsoft Edge). `export-pdf.mjs` pretvara lekcije navedene u `docs/_sidebar.md` u `pdf/readme.pdf`. Nikad ne čita, povezuje ni zahtijeva mape s prijevodima, a preglednik može učitavati samo lokalne slike na engleskom. HTML lekcija raščlanjuje se i čisti od skripti i drugog aktivnog sadržaja, a stranica se prikazuje s onemogućenim JavaScriptom. Postavite `PDF_BROWSER_PATH` za upotrebu drugog preglednika temeljenog na Chromiumu. `pdf/readme.pdf` je objavljena kopija, stoga nemojte predavati ponovno generirani PDF s nepovezanim promjenama.

```bash
npm ci
npm run convert
```

Codespaces i razvojni spremnici: otvorite spremište u Codespaceu. `.devcontainer/` sadrži Python i Node. Kad se pokrene, izvršite gore navedene Pythonove naredbe.

## Naredbe za izgradnju i testiranje

Prije završetka pokrenite ono što odgovara vašoj promjeni. CI upotrebljava iste naredbe.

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

- **Lekcije u R-u:** instalirajte pakete iz `r-packages.txt` pomoću `pak`, a zatim prikažite jednu pomoću `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Poveznice:** `lychee` provjerava Markdown na engleskom. Tijek rada u `.github/workflows/validate-content.yml` prikazuje točne argumente i izuzeća. Popravite ili zamijenite neispravne poveznice. Dodajte točan URL u `.lycheeignore` tek nakon što potvrdite da je stranica aktivna, ali blokira automatizirane provjere. Dodajte sidro svakom izuzeću kako bi se i dalje provjeravale druge stranice na istom hostu.
- **Izuzete bilježnice:** `.github/scripts/run_notebooks.py` navodi primjere koji se ne mogu pokrenuti bez nadzora jer su početni predlošci ili zahtijevaju vanjske skupove podataka ili pakete. Neuspjeh u bilo kojem izvršenom bloku bilježnice ne prolazi provjeru; uklonite izuzeće kada se riješi preduvjet. Njegova `LONG_RUNNING` tablica navodi rješenje za Gymnasium, čije treniranje traje oko 5 do 7 minuta, s duljim vremenskim ograničenjem po ćeliji.

## Stil koda i konvencije sadržaja

- Pišite Python u skladu s PEP 8, uz jasne nazive i kratke komentare za složene korake.
- Upotrebljavajte aktualne API-je: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` umjesto `append`dodjelu umjesto `inplace=True`, `gymnasium` umjesto `gym`, i ne upotrebljavajte uklonjene NumPy pseudonime kao što su `np.float` ili `np.int`.
- Bilježnice: očistite ili ponovno izvršite izlaze tako da ne sadrže tragove stoga ni upozorenja o zastarjelosti. Postavite `random_state` za sve nasumične operacije kako bi se rezultati mogli ponoviti. Nikad nemojte pohranjivati tajne, tokene ni privatne putanje.
- Pisanje: neka bude prilagođeno početnicima, pristupačno i ohrabrujuće. Definirajte svaki pojam pri prvom pojavljivanju i postupno nadograđujte kod od jednostavnog prema složenom.
- Zadržite strukturu lekcije: README, bilježnica, rješenje, zadatak i kvizovi. Zadržite brojeve lekcija, ID-jeve kvizova, nazive skupova podataka i poveznice. Ako nešto morate preimenovati, ažurirajte sve reference na engleskom.
- Pristupačnost: smisleni zamjenski tekst, opisni tekst poveznice (nikad „ovdje”), a razine naslova moraju biti pravilnim redoslijedom.
- Odlomci koda u README-u moraju biti identični kodu u bilježnici ili rješenju koje opisuju.

## Ovisnosti i sigurnost

- Pythonovi paketi nalaze se u `requirements.txt` (za polaznike), `requirements-dev.txt` (za održavatelje), i `requirements-onnx.txt` (neobavezna ovisnost za testiranje ONNX Runtimea). Lekcija o Flasku ima i `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Nodeovi paketi nalaze se u `package.json` (u korijenu, za izvoz PDF-a: `marked`, `parse5`, koji raščlanjuje HTML lekcija kako bi se uklonio aktivni sadržaj, i `playwright-core`, koji upravlja instaliranim preglednikom i ne preuzima ništa) i `quiz-app/package.json`, svaki s datotekom `package-lock.json`. Datoteke zaključavanja moraju koristiti URL-ove javnih registara.
- U trenutku rada potražite aktualne verzije na PyPI-ju i npm-u te u napomenama o izdanju projekta. Nemojte se oslanjati na verzije kojih se sjećate; navedite izvor kada mijenjate minimalnu ili fiksnu verziju.
- Ažurirajte jednu temu odjednom, pokrenite odgovarajuće naredbe iznad i održavajte `npm audit` bez nalaza visoke i kritične razine.
- Nikad nemojte predavati tajne, API ključeve, tokene ni privatne URL-ove.
- Tijekovi rada upotrebljavaju `permissions: contents: read` osim ako posao zahtijeva više, a radnje prikvačite uz puni SHA predaje, uz verziju u komentaru.
- Dependabot otvara grupirana tjedna ažuriranja za pip, npm, devcontainers, Docker i GitHub Actions (`.github/dependabot.yml`). Zahtjev za povlačenje Dependabota spojite samo kada provjere prolaze i promjena je manjeg ili zakrpanog izdanja. Veća ažuriranja označite za održavatelja.
- Pickle nije siguran za nepouzdane datoteke. Učitavajte samo modele koje ste sami trenirali, a web-aplikacije koristite kao lokalne demonstracije za učenje.

## Upute za zahtjeve za povlačenje

- Izradite granu od `main` s kratkim nazivom kao što je `fix/regression-lesson-3-typo`niti zaobilazite zaštitu grane. `main` ili zaobilazite zaštitu grane.
- Format naslova: `[Section] Brief description`, na primjer `[Regression] Fix typo in lesson 5`.
- Zahtjev za povlačenje neka bude malen i usmjeren na jednu temu.
- U opisu navedite što se promijenilo i zašto. Povežite probleme pomoću `Fixes #123`. Navedite zasluge suradnika na čijem se radu temeljite.
- Prije otvaranja zahtjeva: pokrenite odgovarajuće naredbe iznad, provjerite rade li poveznice i slike te potvrdite da se nije promijenila nijedna putanja prijevoda.
- Potpišite Microsoftov ugovor o licenci za suradnike i pridržavajte se [Kodeksa ponašanja](CODE_OF_CONDUCT.md).
- Za promjene u `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` i `CONTRIBUTING.md` potreban je pregled ljudskog održavatelja.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->