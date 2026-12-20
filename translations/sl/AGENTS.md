# AGENTS.md

Navodila za kodirne agente, ki delajo pri **Machine Learning for Beginners**. Za uvod za ljudi preberite [README.md](README.md). Pravila za ljudi so v datotekah [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) in [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Prevodi so nedotakljivi

`translations/`, `translated_images/` in vseh ugnezdenih mapah z imenom `translations` ali `translated_images` samodejno ustvari Co-op Translator.

- Nikoli ne urejajte, preverjajte sloga, izvajajte, potrjujte, preverjajte povezav, preimenujte, premikajte ali brišite datotek na teh poteh.
- Vsebine nikoli ne prevajajte ročno. Urejajte samo angleško izvorno vsebino; prevajalski cevovod jo bo obdelal.
- Te poti izključite iz vseh skript, iskanj, filtrov poti v potekih dela in poročil, ki jih dodate.
- Avtorja zahteve za združitev, ki ročno ureja prevedene datoteke, prosite, naj jih odstrani.
- To pravilo velja tudi za ugnezdene mape, ki jih uporabljajo aplikacije, vključno z mapo `quiz-app/src/assets/translations/`. Ne pregledujte datotek v teh mapah in ne izvajajte ukazov, ki jih berejo; obravnavajte jih kot nedostopne in sporočite, če to preprečuje zahtevano preverjanje.

## Pregled projekta

Brezplačen 12-tedenski tečaj klasičnega strojnega učenja za začetnike z 26 lekcijami. Vsaka lekcija uporablja resnične podatke iz kultur po vsem svetu, zato ohranite temo »potovanja okoli sveta«, vrstni red lekcij in prijazen ton.

| Mapa | Tema |
| --- | --- |
| `1-Introduction/` | Osnove strojnega učenja, zgodovina, pravičnost, tehnike |
| `2-Regression/` | Regresija s Pythonom in R |
| `3-Web-App/` | Aplikacija Flask, ki streže serializiran model |
| `4-Classification/` | Klasifikatorji in aplikacija ONNX v mapi `4-Applied/` |
| `5-Clustering/` | Gručenje |
| `6-NLP/` | Obdelava naravnega jezika |
| `7-TimeSeries/` | Napovedovanje z ARIMA in SVR |
| `8-Reinforcement/` | Q-učenje in Gymnasium |
| `9-Real-World/` | Aplikacije in odgovorna umetna inteligenca |
| `quiz-app/` | Kvizna aplikacija Vue 3 in Vite (52 kvizov) |
| `index.html` | Spletno mesto Docsify (brez koraka gradnje) |

Mapa lekcije običajno vsebuje `README.md`, `notebook.ipynb`, `solution/` (beležnico Python in `solution/R/*.rmd`), `assignment.md` ter `images/`. Osrednja knjižnica naj ostane scikit-learn. Globoko učenje sodi v AI-for-Beginners, ne sem.

## Ukazi za nastavitev

Pridobite samo angleško izvorno kodo (delni prevzem, zaženite enkrat po kloniranju):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Okolje Python (Python 3.11 ali novejši):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Okolje R (odprite datoteke `.rmd` v RStudio ali VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Kvizna aplikacija (Node.js 22.12 ali novejši). Zaradi izključitve prevodov aplikacije ne zaženite in ne izvajajte preizkusov kvizov/gradnje: naložijo ugnezdeno mapo `quiz-app/src/assets/translations/` . CI namesti odvisnosti in preveri slog samo za izvorne datoteke, ki niso prevodi.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Spletno mesto Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Izvoz v PDF (Node.js 22 ali novejši ter Google Chrome ali Microsoft Edge). `export-pdf.mjs` pretvori lekcije, navedene v datoteki `docs/_sidebar.md` v `pdf/readme.pdf`. Nikoli ne bere, povezuje ali zahteva map s prevodi, brskalnik pa lahko naloži samo lokalne angleške slike. HTML lekcij se razčleni in očisti skript ter druge aktivne vsebine, stran pa se prikaže z onemogočenim JavaScriptom. Nastavite `PDF_BROWSER_PATH` za uporabo drugega brskalnika, ki temelji na Chromiumu. `pdf/readme.pdf` je objavljena kopija, zato ne vključite na novo ustvarjenega PDF-ja z nepovezanimi spremembami.

```bash
npm ci
npm run convert
```

Codespaces in razvojna vsebniška okolja: odprite repozitorij v okolju Codespace. `.devcontainer/` zagotavlja Python in Node. Ko se zažene, enkrat izvedite zgornje ukaze Python.

## Ukazi za gradnjo in preizkušanje

Pred zaključkom izvedite ukaze, ki ustrezajo vašim spremembam. CI uporablja iste ukaze.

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

- **Lekcije R:** namestite pakete iz `r-packages.txt` z uporabo `pak`, nato pa eno upodobite z ukazom `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Povezave:** `lychee` preveri angleške datoteke Markdown. Potek dela v datoteki `.github/workflows/validate-content.yml` prikazuje natančne argumente in izključitve. Popravite ali zamenjajte nedelujoče povezave. Točen URL dodajte v `.lycheeignore` šele po potrditvi, da je stran dosegljiva, vendar blokira samodejne preverjevalnike. Izjemo zasidrajte, da se druge strani na istem gostitelju še vedno preverjajo.
- **Izpuščene beležnice:** `.github/scripts/run_notebooks.py` navaja vzorce, ki jih ni mogoče izvesti brez nadzora, ker gre za začetne primere ali zahtevajo zunanje nabore podatkov oziroma pakete. Napake v katerem koli izvedenem bloku beležnice pomenijo neuspešno preverjanje; izpust odstranite, ko je predpogoj izpolnjen. Njegova `LONG_RUNNING` tabela Gymnasium rešitvi, ki se uči približno 5 do 7 minut, dodeli daljšo časovno omejitev za posamezno celico.

## Slog kode in vsebinska pravila

- Pišite kodo Python v skladu s PEP 8, uporabljajte jasna imena in dodajte kratke komentarje za zapletene korake.
- Uporabljajte aktualne API-je: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` namesto `append`prirejanje namesto `inplace=True`, `gymnasium` namesto `gym`, in ne uporabljajte odstranjenih vzdevkov NumPy, kot sta `np.float` ali `np.int`.
- Beležnice: počistite izhode ali jih znova izvedite, da ne vsebujejo sledov napak ali opozoril o zastarelosti. Nastavite `random_state` za vse naključne vrednosti, da bodo rezultati ponovljivi. Nikoli ne shranjujte skrivnosti, žetonov ali osebnih poti.
- Pisanje: naj bo prijazno začetnikom, dobrodošlo in spodbudno. Vsak izraz pojasnite ob prvi omembi, kodo pa razvijajte od preproste do zapletene.
- Ohranite strukturo lekcij: README, beležnica, rešitev, naloga in kvizi. Številke lekcij, ID-je kvizov, imena naborov podatkov in povezave ohranite nespremenjene. Če morate kaj preimenovati, posodobite vse angleške navedbe.
- Dostopnost: smiselno nadomestno besedilo, opisno besedilo povezav (nikoli »tukaj«)in ravni naslovov v pravilnem zaporedju.
- Izseki kode v README naj bodo enaki kodi v beležnici ali rešitvi, ki jo opisujejo.

## Odvisnosti in varnost

- Paketi Python so navedeni v `requirements.txt` (za udeležence tečaja), `requirements-dev.txt` (za vzdrževalce), in `requirements-onnx.txt` (neobvezna odvisnost za preizkus delovanja ONNX Runtime). Lekcija Flask uporablja tudi `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Paketi Node so navedeni v `package.json` (v korenski mapi za izvoz v PDF: `marked`, `parse5`, ki razčleni HTML lekcije, da je mogoče odstraniti aktivno vsebino, in `playwright-core`, ki upravlja nameščeni brskalnik in ne prenaša ničesar) ter `quiz-app/package.json`, vsak z različico `package-lock.json`. Datoteke zaklepanja morajo uporabljati URL-je javnih registrov.
- Ob izvajanju preverite najnovejše različice na PyPI, npm in v opombah ob izdajah projekta. Ne zanašajte se na različice, ki se jih spomnite; ob spremembi najnižje različice ali fiksne različice zabeležite vir.
- Posodabljajte po eno skupino odvisnosti naenkrat, izvedite ustrezne zgornje ukaze in poskrbite, da bo `npm audit` brez najdb z visoko ali kritično stopnjo resnosti.
- Nikoli ne objavite skrivnosti, ključev API, žetonov ali zasebnih URL-jev.
- Poteki dela uporabljajo `permissions: contents: read` razen če opravilo potrebuje več, dejanja pa pripnite na celoten SHA objave in v komentarju navedite različico.
- Dependabot vsak teden odpre združene posodobitve za pip, npm, devcontainers, Docker in GitHub Actions (`.github/dependabot.yml`). Zahtevo za združitev Dependabota združite samo, če so preverjanja uspešna in gre za manjšo posodobitev ali popravek. Večje posodobitve označite za vzdrževalca.
- Pickle ni varen za nezaupanja vredne datoteke. Naložite samo modele, ki ste jih sami naučili, spletne aplikacije pa naj ostanejo lokalni učni prikazi.

## Navodila za zahteve za združitev

- Ustvarite vejo iz `main` in jo poimenujte na kratko, na primer `fix/regression-lesson-3-typo`. Nikoli ne izvedite prisilnega potiska v `main` in ne zaobidite zaščite vej.
- Oblika naslova: `[Section] Brief description`, na primer `[Regression] Fix typo in lesson 5`.
- Vsaka zahteva za združitev naj bo majhna in osredotočena na eno temo.
- V opisu navedite, kaj se je spremenilo in zakaj. Težave povežite z uporabo `Fixes #123`. Zasluge pripišite sodelujočim, na katerih delu temelji vaše.
- Preden jo odprete: izvedite ustrezne zgornje ukaze, preverite delovanje povezav in slik ter potrdite, da se ni spremenila nobena pot do prevodov.
- Podpišite Microsoftovo pogodbo o licenci za sodelavce in upoštevajte [kodeks ravnanja](CODE_OF_CONDUCT.md).
- Za spremembe v datotekah `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` in `CONTRIBUTING.md` je potreben pregled človeškega vzdrževalca.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->