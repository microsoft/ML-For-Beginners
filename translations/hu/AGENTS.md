# AGENTS.md

Útmutató a **Machine Learning for Beginners**. Az embereknek szóló bevezetőért olvasd el a [README.md](README.md). Az emberekre vonatkozó szabályokat a(z) [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) és a [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## A fordításokhoz ne nyúlj

`translations/`, `translated_images/` és bármely beágyazott mappához, amelynek neve `translations` vagy `translated_images` automatikusan jön létre a Co-op Translator által.

- Soha ne szerkessz, lintelj, futtass, ellenőrizz, linkellenőrizz, nevezz át, helyezz át vagy törölj fájlokat ezeken az útvonalakon.
- Soha ne fordíts le kézzel tartalmat. Csak az angol forrást szerkeszd; a fordítási folyamat automatikusan feldolgozza.
- Az általad hozzáadott szkriptekből, keresésekből, munkafolyamatok útvonalszűrőiből és jelentésekből hagyd ki ezeket az útvonalakat.
- Kérd meg azokat a közreműködőket, akik kézzel módosítottak lefordított fájlokat, hogy vonják vissza ezeket a módosításokat.
- Ez a szabály az alkalmazások által használt beágyazott mappákra is vonatkozik, például erre: `quiz-app/src/assets/translations/`. Ne vizsgáld meg és ne futtass olyan parancsokat, amelyek fájlokat olvasnak ezekben a mappákban; tekintsd őket elérhetetlennek, és jelezd, ha ez megakadályozza a kért ellenőrzést.

## A projekt áttekintése

Ingyenes, 12 hetes, 26 leckéből álló klasszikus gépi tanulási kurzus kezdőknek. Minden lecke a világ különböző kultúráiból származó valós adatokat használ, ezért őrizd meg a „világ körüli utazás” témát, a leckék sorrendjét és a barátságos hangvételt.

| Mappa | Téma |
| --- | --- |
| `1-Introduction/` | A gépi tanulás alapjai, története, méltányosság, technikák |
| `2-Regression/` | Regresszió Pythonnal és R-rel |
| `3-Web-App/` | Flask-alkalmazás, amely egy pickle-be szerializált modellt szolgál ki |
| `4-Classification/` | Klasszifikátorok, valamint az ONNX-alkalmazás ebben: `4-Applied/` |
| `5-Clustering/` | Klaszterezés |
| `6-NLP/` | Természetesnyelv-feldolgozás |
| `7-TimeSeries/` | Előrejelzés ARIMA-val és SVR-rel |
| `8-Reinforcement/` | Q-learning és Gymnasium |
| `9-Real-World/` | Alkalmazások és felelős MI |
| `quiz-app/` | Vue 3- és Vite-alapú kvízalkalmazás (52 kvíz) |
| `index.html` | Docsify-webhely (nincs buildlépés) |

Egy leckemappa általában a következőket tartalmazza: `README.md`, `notebook.ipynb`, `solution/` (Python-jegyzetfüzet és `solution/R/*.rmd`), `assignment.md` és `images/`. A scikit-learn maradjon az alapkönyvtár. A mélytanulás az AI-for-Beginners projektbe tartozik, nem ide.

## Beállítási parancsok

Csak az angol forrást töltsd le (ritkított checkout, a klónozás után egyszer futtasd):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python-környezet (Python 3.11 vagy újabb):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R-környezet (nyisd meg az `.rmd` fájlokat RStudio-ban vagy VS Code-ban):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Kvízalkalmazás (Node.js 22.12 vagy újabb). A fordítások kizárására vonatkozó szabály miatt ne indítsd el az alkalmazást, és ne futtasd a kvízteszt/buildjét: ezek betöltik a beágyazott `quiz-app/src/assets/translations/` mappát. A CI telepíti a függőségeket, és csak a nem fordítási forrásfájlokon futtat lintelést.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify-webhely:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF-exportálás (Node.js 22 vagy újabb, valamint Google Chrome vagy Microsoft Edge). `export-pdf.mjs` a leckéket, amelyeket a `docs/_sidebar.md` alakítja át `pdf/readme.pdf`. Soha nem olvas be, linkel vagy kér le fordítási mappákat, és a böngésző csak helyi angol képeket tölthet be. A lecke HTML-kódját elemzi, és eltávolítja belőle a szkripteket és más aktív tartalmakat; az oldal JavaScript letiltásával jelenik meg. Állítsd be a(z) `PDF_BROWSER_PATH` értékét egy másik Chromium-alapú böngésző használatához. `pdf/readme.pdf` a közzétett példány, ezért ne véglegesíts újragenerált PDF-et nem kapcsolódó módosításokkal együtt.

```bash
npm ci
npm run convert
```

Codespaces és fejlesztői tárolók: nyisd meg a tárolót egy Codespace-ben. `.devcontainer/` Python- és Node.js-környezetet biztosít. Az indulása után futtasd a fenti Python-parancsokat.

## Build- és tesztparancsok

A módosításodnak megfelelő ellenőrzéseket futtasd le, mielőtt befejezed a munkát. A CI ugyanazokat a parancsokat használja.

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

- **R-leckék:** telepítsd a csomagokat innen: `r-packages.txt` ezzel: `pak`, majd jeleníts meg egyet ezzel: `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Hivatkozások:** `lychee` az angol Markdown-fájlokat ellenőrzi. A(z) `.github/workflows/validate-content.yml` munkafolyamat mutatja a pontos argumentumokat és kizárásokat. Javítsd ki vagy cseréld le a hibás hivatkozásokat. Pontos URL-t csak akkor adj hozzá a(z) `.lycheeignore` fájlhoz, ha megerősítetted, hogy az oldal elérhető, de blokkolja az automatizált ellenőrzőket. A kivételhez adj meg horgonylinket, hogy az ugyanazon a gazdagépen lévő többi oldal ellenőrzése továbbra is működjön.
- **Kihagyott jegyzetfüzetek:** `.github/scripts/run_notebooks.py` olyan példákat sorol fel, amelyek nem futtathatók felügyelet nélkül, mert kiindulási példák, vagy külső adatkészleteket, illetve csomagokat igényelnek. Minden végrehajtott jegyzetfüzetben előforduló hiba érvényteleníti az ellenőrzést; ha teljesül az előfeltétele, távolítsd el a kihagyást. A benne található `LONG_RUNNING` táblázat hosszabb, cellánkénti időkorlátot ad meg a Gymnasium-megoldáshoz, amelynek betanítása körülbelül 5–7 percet vesz igénybe.

## Kódstílus és tartalmi irányelvek

- A Python-kódot a PEP 8 szerint írd, egyértelmű nevekkel és a bonyolultabb lépésekhez rövid megjegyzésekkel.
- Használj korszerű API-kat: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` helyett `append`, a hozzárendelési operátort használd a `inplace=True`, `gymnasium` helyett `gym`, és ne használj eltávolított NumPy-álneveket, például `np.float` vagy `np.int`.
- Jegyzetfüzetek: töröld vagy futtasd újra a kimeneteket, hogy ne maradjanak bennük tracebackek vagy elavulásra figyelmeztető üzenetek. Állítsd be a(z) `random_state` értékét minden véletlenszerű műveletnél, hogy az eredmények megismételhetők legyenek. Soha ne tárolj titkokat, tokeneket vagy személyes útvonalakat.
- Írásmód: legyen kezdőbarát, befogadó és bátorító. Minden fogalmat az első előfordulásakor határozz meg, a kódot pedig az egyszerűtől a bonyolultabb felé építsd fel.
- Őrizd meg a leckék felépítését: README, jegyzetfüzet, megoldás, feladat és kvízek. A lecke sorszáma, a kvízazonosítók, az adatkészletek nevei és a hivatkozások maradjanak változatlanok. Ha valamit át kell nevezned, frissíts minden angol hivatkozást.
- Akadálymentesség: érdemi alternatív szöveg, leíró hivatkozásszöveg (soha ne az, hogy „itt”), a címsorszintek pedig kövessék egymást.
- A README kódrészletei egyezzenek meg az általuk leírt jegyzetfüzet vagy megoldás kódjával.

## Függőségek és biztonság

- A Python-csomagok itt találhatók: `requirements.txt` (tanulók), `requirements-dev.txt` (karbantartók), valamint itt található `requirements-onnx.txt` (az opcionális ONNX Runtime smoke teszt függősége). A Flask-leckéhez tartozik még `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- A Node-csomagok itt találhatók: `package.json` (gyökérkönyvtárban, a PDF-exportáláshoz: `marked`, `parse5`, amely elemzi a leckék HTML-kódját, hogy eltávolíthassa az aktív tartalmakat, valamint `playwright-core`, amely egy telepített böngészőt vezérel, és semmit sem tölt le) és `quiz-app/package.json`, mindegyiknek van egy `package-lock.json`. A lockfájlokban nyilvános csomagregiszterek URL-jeit használd.
- A verziók friss állapotát futásidőben ellenőrizd a PyPI-n, az npm-en és a projekt kiadási megjegyzéseiben. Ne hagyatkozz az emlékezetedre; ha módosítasz egy alsó verziókorlátot vagy rögzített verziót, jegyezd fel a forrást.
- Egyszerre csak egy témakört frissíts, futtasd a fenti megfelelő parancsokat, és tartsd `npm audit` mentesen a magas és kritikus súlyosságú hibáktól.
- Soha ne véglegesíts titkokat, API-kulcsokat, tokeneket vagy privát URL-eket.
- A munkafolyamatok ezt használják: `permissions: contents: read` hacsak egy feladatnak nincs szüksége többre, és a műveleteket teljes commit SHA-ra rögzítsd, a verziót pedig tüntesd fel egy megjegyzésben.
- A Dependabot hetente csoportosított frissítéseket nyit a piphez, az npmhez, a fejlesztői tárolókhoz, a Dockerhez és a GitHub Actionshez (`.github/dependabot.yml`). A Dependabot pull requestjét csak akkor vond össze, ha az ellenőrzések sikeresek, és a módosítás kisebb vagy javító kiadás. A főverzió-frissítéseket jelezd a karbantartónak.
- A pickle nem biztonságos, ha a fájlok nem megbízható forrásból származnak. Csak saját magad által betanított modelleket tölts be, és a webalkalmazásokat tartsd meg helyi oktatási demóknak.

## Pull requestekre vonatkozó útmutató

- Ágaztasd le innen: `main` rövid névvel, például `fix/regression-lesson-3-typo`. Soha ne végezz force push-t a(z) `main` ágra, és ne kerüld meg az ág védelmét.
- Címformátum: `[Section] Brief description`, például `[Regression] Fix typo in lesson 5`.
- Minden pull request legyen kicsi, és egyetlen témáról szóljon.
- A leírásban írd le, mi változott és miért. A hibajegyekre a(z) `Fixes #123`segítségével hivatkozz. Tüntesd fel azoknak a közreműködőknek a nevét, akiknek a munkájára építesz.
- A megnyitás előtt futtasd a fentiek közül a megfelelő parancsokat, ellenőrizd, hogy a hivatkozások és képek működnek-e, és győződj meg arról, hogy egyetlen fordítási útvonal sem változott.
- Írd alá a Microsoft Contributor License Agreement megállapodást, és tartsd be a(z) [Magatartási kódexet](CODE_OF_CONDUCT.md).
- A következő módosításokhoz: `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` és `CONTRIBUTING.md` emberi karbantartó felülvizsgálata szükséges.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->