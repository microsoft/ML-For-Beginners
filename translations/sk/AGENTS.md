# AGENTS.md

Pokyny pre agentov pracujúcich na kóde v **Machine Learning for Beginners**. Úvod pre ľudí nájdete v [README.md](README.md). Pravidlá pre ľudí sú v [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) a [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Preklady sú mimo rozsahu úprav

`translations/`, `translated_images/` a každý vnorený priečinok s názvom `translations` alebo `translated_images` generuje automaticky nástroj Co-op Translator.

- Nikdy neupravujte, nelintujte, nespúšťajte, nevalidujte, nekontrolujte odkazy, nepremenúvajte, nepresúvajte ani nemažte súbory v týchto cestách.
- Obsah nikdy neprekladajte ručne. Upravujte iba anglický zdroj; prekladový proces ho spracuje.
- Tieto cesty nezahŕňajte do žiadneho skriptu, vyhľadávania, filtra ciest vo workflowe ani reportu, ktorý pridáte.
- V prípade pull requestu, ktorý ručne upravuje preložené súbory, požiadajte o ich odstránenie.
- Toto pravidlo platí aj pre vnorené priečinky používané aplikáciami vrátane `quiz-app/src/assets/translations/`. Nekontrolujte ani nespúšťajte príkazy, ktoré čítajú súbory v týchto priečinkoch; považujte ich za nedostupné a oznámte, ak vám to bráni vykonať požadovanú kontrolu.

## Prehľad projektu

Bezplatný 12-týždňový kurz klasického strojového učenia pre začiatočníkov s 26 lekciami. Každá lekcia využíva skutočné údaje z kultúr z celého sveta, preto zachovajte tému „cesty okolo sveta“, poradie lekcií a priateľský tón.

| Priečinok | Téma |
| --- | --- |
| `1-Introduction/` | Základy strojového učenia, história, férovosť, techniky |
| `2-Regression/` | Regresia v jazykoch Python a R |
| `3-Web-App/` | Aplikácia Flask, ktorá poskytuje serializovaný model |
| `4-Classification/` | Klasifikátory a aplikácia ONNX v priečinku `4-Applied/` |
| `5-Clustering/` | Zhlukovanie |
| `6-NLP/` | Spracovanie prirodzeného jazyka |
| `7-TimeSeries/` | Predpovedanie pomocou ARIMA a SVR |
| `8-Reinforcement/` | Q-learning a Gymnasium |
| `9-Real-World/` | Aplikácie a zodpovedná AI |
| `quiz-app/` | Kvízová aplikácia Vue 3 a Vite (52 kvízov) |
| `index.html` | Stránka Docsify (bez kroku zostavenia) |

Priečinok lekcie zvyčajne obsahuje `README.md`, `notebook.ipynb`, `solution/` (Python notebook a `solution/R/*.rmd`), `assignment.md` a `images/`. Zachovajte scikit-learn ako hlavnú knižnicu. Hlboké učenie patrí do AI-for-Beginners, nie sem.

## Príkazy na nastavenie

Získajte iba anglický zdrojový kód (čiastočný checkout, spustite raz po klonovaní):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Prostredie Pythonu (Python 3.11 alebo novší):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Prostredie R (otvorte súbory `.rmd` v RStudio alebo VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Kvízová aplikácia (Node.js 22.12 alebo novší). Vzhľadom na vylúčenie prekladov aplikáciu nespúšťajte ani nespúšťajte testy kvízov/zostavenie: načítavajú vnorený priečinok `quiz-app/src/assets/translations/` . CI inštaluje závislosti a lintuje iba zdrojové súbory, ktoré nie sú prekladmi.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Stránka Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Export PDF (Node.js 22 alebo novší a Google Chrome či Microsoft Edge). `export-pdf.mjs` prevádza lekcie uvedené v `docs/_sidebar.md` na `pdf/readme.pdf`. Nikdy nečíta, neprepája ani nevyžaduje priečinky s prekladmi; prehliadač môže načítať iba miestne anglické obrázky. HTML lekcií sa analyzuje a zbavuje skriptov a iného aktívneho obsahu a stránka sa vykresľuje s vypnutým JavaScriptom. Nastavte `PDF_BROWSER_PATH` na použitie iného prehliadača založeného na Chromiu. `pdf/readme.pdf` je publikovaná kópia, preto neukladajte opätovne vygenerovaný PDF súbor s nesúvisiacimi zmenami.

```bash
npm ci
npm run convert
```

Codespaces a vývojové kontajnery: otvorte úložisko v Codespace. `.devcontainer/` poskytuje Python a Node. Po spustení vykonajte vyššie uvedené príkazy Pythonu.

## Príkazy na zostavenie a testovanie

Pred dokončením vykonajte príkazy zodpovedajúce vašim zmenám. CI používa tie isté príkazy.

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

- **Lekcie R:** nainštalujte balíky z `r-packages.txt` pomocou `pak`, potom vykreslite jeden z nich pomocou `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Odkazy:** `lychee` kontroluje anglický Markdown. Workflow v `.github/workflows/validate-content.yml` uvádza presné argumenty a výnimky. Opravte alebo nahraďte nefunkčné odkazy. Presnú URL adresu pridajte do `.lycheeignore` iba po overení, že stránka je dostupná, ale blokuje automatické kontroly. Ukotvite každú výnimku, aby sa ostatné stránky na tom istom hostiteľovi naďalej kontrolovali.
- **Vynechania notebookov:** `.github/scripts/run_notebooks.py` uvádza ukážky, ktoré nemožno spustiť bez obsluhy, pretože ide o úvodné príklady alebo vyžadujú externé súbory údajov či balíky. Zlyhania v každom vykonanom bloku notebooku znemožnia validáciu; vynechanie odstráňte po vyriešení jeho predpokladov. Jeho `LONG_RUNNING` tabuľka uvádza riešenie Gymnasium, ktorého tréning trvá približne 5 až 7 minút, s dlhším časovým limitom pre každú bunku.

## Konvencie pre štýl kódu a obsah

- Píšte kód v jazyku Python podľa PEP 8, používajte výstižné názvy a stručné komentáre pri zložitých krokoch.
- Používajte aktuálne API: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` namiesto `append`, priraďovacie operátory namiesto `inplace=True`, `gymnasium` namiesto `gym`, a nepoužívajte odstránené aliasy NumPy, ako napríklad `np.float` alebo `np.int`.
- Notebooky: vymažte výstupy alebo ich znova spustite, aby neobsahovali trasovania zásobníka ani upozornenia na zastarané funkcie. Nastavte `random_state` pre všetko náhodné, aby boli výsledky opakovateľné. Nikdy neukladajte tajomstvá, tokeny ani osobné cesty.
- Písanie: priateľské, ústretové a povzbudzujúce pre začiatočníkov. Každý pojem vysvetlite pri prvom použití a ukážky kódu rozvíjajte od jednoduchých po zložité.
- Zachovajte štruktúru lekcie: README, notebook, riešenie, zadanie a kvízy. Zachovajte čísla lekcií, ID kvízov, názvy súborov údajov a odkazy. Ak musíte niečo premenovať, aktualizujte všetky anglické odkazy.
- Prístupnosť: zmysluplný alternatívny text, výstižný text odkazov (nikdy „tu“)a úrovne nadpisov v správnom poradí.
- Úryvky kódu v README musia byť totožné s kódom notebooku alebo riešenia, ktorý opisujú.

## Závislosti a bezpečnosť

- Balíky Pythonu sú uvedené v `requirements.txt` (pre študentov), `requirements-dev.txt` (pre správcov), a `requirements-onnx.txt` (voliteľná závislosť ONNX Runtime na rýchlu kontrolu). Lekcia Flask má tiež `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Balíky Node sú uvedené v `package.json` (v koreňovom priečinku, pre export PDF: `marked`, `parse5`, ktorý analyzuje HTML lekcií, aby bolo možné odstrániť aktívny obsah, a `playwright-core`, ktorý ovláda nainštalovaný prehliadač a nič nesťahuje) a `quiz-app/package.json`, pričom každý má `package-lock.json`. Súbory zámkov musia používať URL adresy verejných registrov.
- Počas práce si na PyPI, npm a v poznámkach k vydaniu projektu overte aktuálne verzie. Nespoliehajte sa na verzie, ktoré si pamätáte, a pri zmene minimálnej požadovanej verzie alebo pevne určenej verzie uveďte zdroj.
- Aktualizujte vždy iba jednu oblasť, spustite zodpovedajúce vyššie uvedené príkazy a udržujte `npm audit` bez zistení vysokej a kritickej závažnosti.
- Nikdy neukladajte tajomstvá, kľúče API, tokeny ani súkromné URL adresy.
- Workflowy používajú `permissions: contents: read` pokiaľ úloha nepotrebuje viac; akcie pripnite na úplný commit SHA a verziu uveďte v komentári.
- Dependabot otvára každý týždeň zoskupené aktualizácie pre pip, npm, devcontainers, Docker a GitHub Actions (`.github/dependabot.yml`). Pull request od Dependabota zlúčte iba vtedy, keď kontroly prejdú a ide o menšiu aktualizáciu alebo opravu. Hlavné aktualizácie označte na posúdenie správcom.
- Pickle nie je bezpečný pre nedôveryhodné súbory. Načítavajte iba modely, ktoré ste sami natrénovali, a webové aplikácie používajte ako miestne ukážky na učenie.

## Pokyny pre pull requesty

- Vytvorte vetvu z `main` s krátkym názvom, napríklad `fix/regression-lesson-3-typo`. Nikdy nevykonávajte force push do `main` ani neobchádzajte ochranu vetiev.
- Formát názvu: `[Section] Brief description`, napríklad `[Regression] Fix typo in lesson 5`.
- Každý pull request udržujte malý a zameraný na jednu oblasť.
- V opise uveďte, čo sa zmenilo a prečo. Problémy prepojte pomocou `Fixes #123`. Uveďte zásluhy prispievateľov, na ktorých práci staviate.
- Pred otvorením pull requestu: spustite príslušné vyššie uvedené príkazy, skontrolujte funkčnosť odkazov a obrázkov a potvrďte, že sa nezmenila žiadna cesta k prekladom.
- Podpíšte zmluvu Microsoft Contributor License Agreement a dodržiavajte [Kódex správania](CODE_OF_CONDUCT.md).
- Zmeny v `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` a `CONTRIBUTING.md` musí skontrolovať správca.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->