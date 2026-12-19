# AGENTS.md

Koodausagenttien ohjeet projektissa **Machine Learning for Beginners**. Lue ihmisille suunnattu esittely [README.md](README.md). Ihmisille tarkoitetut ohjeet ovat tiedostoissa [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) ja [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Käännöskansioihin ei saa koskea

`translations/`, `translated_images/` eikä mihinkään sisäkkäiseen kansioon, jonka nimi on `translations` tai `translated_images` Co-op Translator luo ne automaattisesti.

- Älä koskaan muokkaa, linttaa, suorita, validoi, tarkista linkkejä, nimeä uudelleen, siirrä tai poista tiedostoja näistä poluista.
- Älä käännä sisältöä käsin. Muokkaa vain englanninkielistä lähdettä; käännösputki käsittelee sen.
- Älä sisällytä näitä polkuja mihinkään lisäämääsi skriptiin, hakuun, työnkulkupolun suodattimeen tai raporttiin.
- Pyydä poistamaan käännöstiedostoihin käsin tehdyt muutokset pull-pyynnöstä.
- Tämä sääntö koskee myös sovellusten käyttämiä sisäkkäisiä kansioita, kuten `quiz-app/src/assets/translations/`. Älä tarkastele näissä kansioissa olevia tiedostoja lukevia komentoja tai suorita niitä; käsittele niitä saavuttamattomina ja ilmoita, jos se estää pyydetyn tarkistuksen.

## Projektin yleiskuvaus

Ilmainen 12 viikon ja 26 oppitunnin klassinen koneoppimiskurssi aloittelijoille. Jokaisella oppitunnilla käytetään todellista dataa eri puolilta maailmaa, joten säilytä ”matkusta ympäri maailmaa” -teema, oppituntien järjestys ja ystävällinen sävy.

| Kansio | Aihe |
| --- | --- |
| `1-Introduction/` | Koneoppimisen perusteet, historia, oikeudenmukaisuus ja tekniikat |
| `2-Regression/` | Regressio Pythonilla ja R:llä |
| `3-Web-App/` | Flask-sovellus, joka tarjoaa pickle-muotoon tallennetun mallin |
| `4-Classification/` | Luokittimet sekä ONNX-sovellus kansiossa `4-Applied/` |
| `5-Clustering/` | Klusterointi |
| `6-NLP/` | Luonnollisen kielen käsittely |
| `7-TimeSeries/` | Ennustaminen ARIMA:lla ja SVR:llä |
| `8-Reinforcement/` | Q-oppiminen ja Gymnasium |
| `9-Real-World/` | Sovellukset ja vastuullinen tekoäly |
| `quiz-app/` | Vue 3- ja Vite-tietovisäsovellus (52 tietovisaa) |
| `index.html` | Docsify-sivusto (ei koontivaihetta) |

Oppituntikansio sisältää yleensä tiedoston `README.md`, `notebook.ipynb`, `solution/` (Python-muistikirjan ja tiedoston `solution/R/*.rmd`), `assignment.md` ja `images/`. Pidä scikit-learn keskeisenä kirjastona. Syväoppiminen kuuluu AI-for-Beginners-projektiin, ei tänne.

## Asennuskomennot

Tarkista vain englanninkielinen lähde (sparse checkout; suorita kerran kloonauksen jälkeen):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python-ympäristö (Python 3.11 tai uudempi):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R-ympäristö (avaa `.rmd` tiedostot RStudiossa tai VS Codessa):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Tietovisäsovellus (Node.js 22.12 tai uudempi). Käännösten poissulkemissäännön vuoksi älä käynnistä sovellusta äläkä suorita tietovisan testejä/koonti: ne lataavat sisäkkäisen `quiz-app/src/assets/translations/` kansion. CI asentaa riippuvuudet ja linttaa vain muut kuin käännöslähdetiedostot.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify-sivusto:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF-vienti (Node.js 22 tai uudempi sekä Google Chrome tai Microsoft Edge). `export-pdf.mjs` muuntaa tiedostossa luetellut oppitunnit `docs/_sidebar.md` muotoon `pdf/readme.pdf`. Se ei koskaan lue käännöskansioita, luo niihin linkkejä eikä pyydä niistä sisältöä, ja selain voi ladata vain paikallisia englanninkielisiä kuvia. Oppituntien HTML jäsennetään ja siitä poistetaan skriptit sekä muu aktiivinen sisältö, ja sivu näytetään JavaScript pois käytöstä. Määritä `PDF_BROWSER_PATH` käyttämään toista Chromium-pohjaista selainta. `pdf/readme.pdf` on julkaistu kopio, joten älä tallenna uudelleen luotua PDF-tiedostoa, jos siihen liittyy asiaankuulumattomia muutoksia.

```bash
npm ci
npm run convert
```

Codespaces ja dev-säilöt: avaa repositorio Codespacessa. `.devcontainer/` tarjoaa Pythonin ja Noden. Suorita yllä olevat Python-komennot käynnistyksen jälkeen.

## Koonti- ja testikomennot

Suorita muutokseesi sopivat komennot ennen kuin lopetat. CI käyttää samoja komentoja.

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

- **R-oppitunnit:** asenna paketit tiedostosta `r-packages.txt` komennolla `pak`ja renderöi sitten yksi niistä komennolla `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Linkit:** `lychee` tarkistaa englanninkieliset Markdown-tiedostot. Työnkulussa `.github/workflows/validate-content.yml` näytetään tarkat argumentit ja poissulkemiset. Korjaa toimimattomat linkit tai korvaa ne. Lisää tarkka URL-osoite tiedostoon `.lycheeignore` vasta kun olet varmistanut, että sivu toimii mutta estää automaattiset tarkistimet. Lisää poikkeukseen ankkuri, jotta muut saman palvelimen sivut tarkistetaan edelleen.
- **Muistikirjojen ohitukset:** `.github/scripts/run_notebooks.py` luettelee esimerkit, joita ei voi suorittaa ilman valvontaa, koska ne ovat aloituspohjia tai vaativat ulkoisia aineistoja tai paketteja. Kaikkien suoritettujen muistikirjasolujen virheet estävät validoinnin; poista ohitus, kun sen edellytys on täytetty. Sen `LONG_RUNNING` taulukossa on Gymnasium-ratkaisu, jonka koulutus kestää noin 5–7 minuuttia; käytä solukohtaista pidempää aikakatkaisua.

## Koodityyli ja sisällön käytännöt

- Kirjoita Python-koodi PEP 8 -tyylin mukaisesti, käytä selkeitä nimiä ja lisää lyhyitä kommentteja hankalista kohdista.
- Käytä ajantasaisia rajapintoja: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` sen sijaan `append`, sijoitusoperaatiota `inplace=True`, `gymnasium` sijaan `gym`, äläkä käytä poistettuja NumPy-aliaksia, kuten `np.float` tai `np.int`.
- Muistikirjat: tyhjennä tulosteet tai suorita muistikirjat uudelleen niin, ettei niissä ole jäljityksiä tai vanhentumisvaroituksia. Aseta `random_state` kaikelle satunnaiselle, jotta tulokset ovat toistettavissa. Älä koskaan tallenna salaisuuksia, tunnisteita tai henkilökohtaisia polkuja.
- Kirjoitustyyli: aloittelijaystävällinen, tervetulleeksi toivottava ja kannustava. Määrittele kukin termi ensimmäisellä käyttökerralla ja kehitä koodia yksinkertaisesta monimutkaiseen.
- Säilytä oppituntien rakenne: README, muistikirja, ratkaisu, tehtävä ja tietovisat. Pidä oppituntien numerot, tietovisojen tunnisteet, aineistojen nimet ja linkit ennallaan. Jos joudut nimeämään jotakin uudelleen, päivitä kaikki englanninkieliset viittaukset.
- Esteettömyys: kuvaavat vaihtoehtoiset tekstit ja linkkitekstit (älä käytä koskaan ilmaisua ”täällä”), ja otsikkotasot oikeassa järjestyksessä.
- Pidä README-tiedostojen koodiesimerkit samoina kuin niiden kuvaama muistikirjan tai ratkaisun koodi.

## Riippuvuudet ja tietoturva

- Python-paketit ovat tiedostossa `requirements.txt` (oppijoille), `requirements-dev.txt` (ylläpitäjille), ja `requirements-onnx.txt` (valinnaiselle ONNX Runtime -savukokeen riippuvuudelle). Flask-oppitunnilla on myös `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node-paketit ovat tiedostossa `package.json` (juuressa PDF-vientiä varten: `marked`, `parse5`, joka jäsentää oppituntien HTML:n aktiivisen sisällön poistamiseksi, ja `playwright-core`, joka ohjaa asennettua selainta eikä lataa mitään) ja `quiz-app/package.json`, joista kummallakin on `package-lock.json`. Lukitustiedostojen on käytettävä julkisten pakettirekisterien URL-osoitteita.
- Tarkista ajantasaiset versiot PyPI:stä, npm:stä ja projektin julkaisutiedoista työn aikana. Älä luota muistamiisi versioihin, ja merkitse lähde, kun muutat vähimmäisversiota tai lukittua versiota.
- Päivitä yksi teema kerrallaan, suorita yllä olevat vastaavat komennot ja pidä `npm audit` vapaana vakavista ja kriittisistä havainnoista.
- Älä koskaan tallenna salaisuuksia, API-avaimia, tunnisteita tai yksityisiä URL-osoitteita.
- Työnkuluissa käytetään arvoa `permissions: contents: read` ellei työ vaadi suurempaa arvoa; kiinnitä toiminnot täyteen commit SHA -tunnisteeseen ja lisää versio kommenttiin.
- Dependabot avaa viikoittain ryhmiteltyjä päivityksiä pipille, npm:lle, devcontainerseille, Dockerille ja GitHub Actionsille (`.github/dependabot.yml`). Yhdistä Dependabotin pull-pyyntö vain, kun tarkistukset menevät läpi ja muutos on pieni tai korjaava päivitys. Merkitse suuret päivitykset ylläpitäjän tarkistettavaksi.
- Pickle ei ole turvallinen epäluotettaville tiedostoille. Lataa vain itse kouluttamiasi malleja ja pidä verkkosovellukset paikallisina oppimisesimerkkeinä.

## Pull-pyyntöjen ohjeet

- Luo haara haarasta `main` ja anna sille lyhyt nimi, kuten `fix/regression-lesson-3-typo`. Älä koskaan tee pakotettua lähetystä haaraan `main` äläkä ohita haarasuojausta.
- Otsikkomuoto: `[Section] Brief description`, esimerkiksi `[Regression] Fix typo in lesson 5`.
- Pidä kukin pull-pyyntö pienenä ja keskity yhteen teemaan.
- Kerro kuvauksessa, mitä muuttui ja miksi. Linkitä ongelmat tunnisteella `Fixes #123`. Mainitse tekijät, joiden työhön oma työsi perustuu.
- Ennen pull-pyynnön avaamista: suorita asiaankuuluvat yllä olevat komennot, tarkista linkkien ja kuvien toimivuus ja varmista, ettei käännöspolkuihin ole tehty muutoksia.
- Allekirjoita Microsoftin Contributor License Agreement ja noudata [Code of Conduct -käytössääntöjä](CODE_OF_CONDUCT.md).
- Muutokset tiedostoihin `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` ja `CONTRIBUTING.md` vaativat ihmisylläpitäjän tarkistuksen.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->