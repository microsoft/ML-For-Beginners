# AGENTS.md

Pokyny pro kódovací agenty pracující na projektu **Machine Learning for Beginners**. Úvod pro lidi najdete v souboru [README.md](README.md). Pravidla pro přispěvatele jsou v souboru [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) a [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Překlady jsou mimo rozsah

`translations/`, `translated_images/` a všechny vnořené složky s názvem `translations` nebo `translated_images` jsou automaticky generovány nástrojem Co-op Translator.

- Nikdy neupravujte, nelintujte, nespouštějte, neověřujte, nekontrolujte odkazy, nepřejmenovávejte, nepřesouvejte ani nemažte soubory v těchto cestách.
- Obsah nepřekládejte ručně. Upravujte pouze anglický zdroj; zpracuje ho překladový proces.
- Tyto cesty vynechte ze všech skriptů, vyhledávání, filtrů cest pracovních postupů i přehledů, které přidáváte.
- U pull requestu, který ručně upravuje přeložené soubory, požádejte o jejich odstranění.
- Toto pravidlo se vztahuje také na vnořené složky používané aplikacemi, včetně `quiz-app/src/assets/translations/`. Nekontrolujte ani nespouštějte příkazy, které čtou soubory v těchto složkách; považujte je za nedostupné a oznamte, pokud to znemožňuje požadovanou kontrolu.

## Přehled projektu

Bezplatný kurz klasického strojového učení pro začátečníky na 12 týdnů a 26 lekcí. Každá lekce využívá skutečná data z kultur z celého světa, proto zachovejte téma „cestování kolem světa“, pořadí lekcí i přátelský tón.

| Složka | Téma |
| --- | --- |
| `1-Introduction/` | Základy ML, historie, férovost, techniky |
| `2-Regression/` | Regrese v Pythonu a R |
| `3-Web-App/` | Aplikace Flask, která poskytuje serializovaný model |
| `4-Classification/` | Klasifikátory a také aplikace ONNX v `4-Applied/` |
| `5-Clustering/` | Shlukování |
| `6-NLP/` | Zpracování přirozeného jazyka |
| `7-TimeSeries/` | Předpovídání pomocí ARIMA a SVR |
| `8-Reinforcement/` | Q-learning a Gymnasium |
| `9-Real-World/` | Aplikace a zodpovědná AI |
| `quiz-app/` | Kvízová aplikace Vue 3 a Vite (52 kvízů) |
| `index.html` | Web Docsify (bez kroku sestavení) |

Složka lekce obvykle obsahuje `README.md`, `notebook.ipynb`, `solution/` (notebook Pythonu a `solution/R/*.rmd`), `assignment.md` a `images/`. Jako základní knihovnu používejte scikit-learn. Hluboké učení patří do AI-for-Beginners, ne sem.

## Příkazy pro nastavení

Získejte pouze anglický zdroj (částečná pokladna, spusťte jednou po klonování):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Prostředí Pythonu (Python 3.11 nebo novější):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Prostředí R (otevřete soubory `.rmd` v RStudio nebo VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Kvízová aplikace (Node.js 22.12 nebo novější). Vzhledem k vyloučení překladů aplikaci nespouštějte ani nespouštějte testy kvízů/sestavení: načítají vnořenou složku `quiz-app/src/assets/translations/` . CI instaluje závislosti a lintuje pouze zdrojové soubory, které nejsou překlady.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Web Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Export do PDF (Node.js 22 nebo novější a Google Chrome či Microsoft Edge). `export-pdf.mjs` převede lekce uvedené v souboru `docs/_sidebar.md` na `pdf/readme.pdf`. Nikdy nečte, nepropojuje ani nevyžaduje složky s překlady a prohlížeč může načítat pouze místní anglické obrázky. HTML lekcí se parsuje a čistí od skriptů a dalšího aktivního obsahu; stránka se vykresluje s vypnutým JavaScriptem. Nastavte `PDF_BROWSER_PATH` pro použití jiného prohlížeče založeného na Chromiu. `pdf/readme.pdf` je publikovaná kopie, proto nepotvrzujte znovu vygenerovaný PDF s nesouvisejícími změnami.

```bash
npm ci
npm run convert
```

Codespaces a vývojové kontejnery: otevřete úložiště v Codespace. `.devcontainer/` poskytuje Python a Node. Po spuštění proveďte výše uvedené příkazy Pythonu.

## Příkazy pro sestavení a testování

Než skončíte, spusťte příkazy odpovídající vašim změnám. CI používá stejné příkazy.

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

- **Lekce R:** nainstalujte balíčky z `r-packages.txt` pomocí `pak`, pak jeden vykreslete pomocí `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Odkazy:** `lychee` kontroluje anglické soubory Markdown. Pracovní postup v `.github/workflows/validate-content.yml` uvádí přesné argumenty a výjimky. Opravte nebo nahraďte nefunkční odkazy. Přidejte přesnou URL do `.lycheeignore` pouze po ověření, že stránka funguje, ale blokuje automatické kontroly. Výjimku ukotvěte, aby se ostatní stránky na stejném hostiteli nadále kontrolovaly.
- **Vynechané notebooky:** `.github/scripts/run_notebooks.py` uvádí ukázky, které nelze spustit bez zásahu, protože jde o výchozí šablony nebo vyžadují externí datové sady či balíčky. Selhání v každém spuštěném bloku notebooku znamená neúspěšnou validaci; po vyřešení předpokladů výjimku odstraňte. Jeho `LONG_RUNNING` tabulka uvádí řešení pro Gymnasium, jehož trénování trvá přibližně 5 až 7 minut, a delší časový limit pro každou buňku.

## Konvence pro styl kódu a obsah

- Pište Python podle PEP 8, používejte výstižné názvy a u složitějších kroků krátké komentáře.
- Používejte aktuální API: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` namísto `append`, přiřazení namísto `inplace=True`, `gymnasium` namísto `gym`, a žádné odstraněné aliasy NumPy, například `np.float` nebo `np.int`.
- Notebooky: vymažte nebo znovu spusťte výstupy, aby neobsahovaly trasování chyb ani upozornění na zastaralé funkce. U všeho náhodného nastavte `random_state` , aby byly výsledky opakovatelné. Nikdy neukládejte tajné údaje, tokeny ani osobní cesty.
- Psaní: srozumitelné, vstřícné a povzbudivé pro začátečníky. Každý pojem vysvětlete při prvním výskytu a kód rozvíjejte od jednoduchého ke složitému.
- Zachovejte strukturu lekcí: README, notebook, řešení, zadání a kvízy. Zachovejte čísla lekcí, ID kvízů, názvy datových sad a odkazy. Pokud musíte něco přejmenovat, aktualizujte všechny anglické odkazy.
- Přístupnost: smysluplný alternativní text, výstižný text odkazů (nikdy „zde“)a správné pořadí úrovní nadpisů.
- Zajistěte, aby ukázky kódu v README přesně odpovídaly kódu v notebooku nebo řešení, které popisují.

## Závislosti a zabezpečení

- Balíčky Pythonu jsou v souboru `requirements.txt` (studenti), `requirements-dev.txt` (správci), a `requirements-onnx.txt` (volitelná závislost ONNX Runtime pro test kouřovou zkouškou). Lekce Flask obsahuje také `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Balíčky Node jsou v souboru `package.json` (v kořenovém adresáři, pro export do PDF: `marked`, `parse5`, který parsuje HTML lekcí, aby bylo možné odstranit aktivní obsah, a `playwright-core`, který ovládá nainstalovaný prohlížeč a nic nestahuje) a `quiz-app/package.json`, každá s `package-lock.json`. Soubor lock musí používat veřejné URL registrů.
- Aktuální verze ověřujte v PyPI, npm a poznámkách k vydáním projektu v době provádění změny. Nespoléhejte na zapamatované verze a při změně minimální verze nebo pevně stanovené verze zaznamenejte zdroj.
- Aktualizujte vždy jen jedno téma, spusťte odpovídající výše uvedené příkazy a zajistěte, aby `npm audit` neobsahoval žádná závažná ani kritická zjištění.
- Nikdy nepotvrzujte tajné údaje, klíče API, tokeny ani soukromé URL.
- Pracovní postupy používají `permissions: contents: read` pokud úloha nepotřebuje více, a akce připínejte na celé SHA revize; verzi uveďte v komentáři.
- Dependabot vytváří seskupené týdenní aktualizace pro pip, npm, vývojové kontejnery, Docker a GitHub Actions (`.github/dependabot.yml`). Pull request od Dependabota slučte pouze tehdy, když kontroly projdou a změna je menší nebo opravná aktualizace. Upozorněte správce na hlavní aktualizace.
- Pickle není bezpečný pro nedůvěryhodné soubory. Načítejte pouze modely, které jste sami natrénovali, a webové aplikace ponechte jako místní ukázky pro výuku.

## Pokyny pro pull requesty

- Vytvořte větev z `main` s krátkým názvem, například `fix/regression-lesson-3-typo`. Nikdy nevynucujte odeslání změn do `main` ani neobcházejte ochranu větví.
- Formát názvu: `[Section] Brief description`, například `[Regression] Fix typo in lesson 5`.
- Každý pull request udržujte malý a zaměřený na jedno téma.
- V popisu uveďte, co se změnilo a proč. Propojte související problémy pomocí `Fixes #123`. Uveďte zásluhy přispěvatelů, na jejichž práci navazujete.
- Před otevřením: spusťte příslušné výše uvedené příkazy, zkontrolujte funkčnost odkazů a obrázků a potvrďte, že se nezměnila žádná cesta k překladům.
- Podepište smlouvu Microsoft Contributor License Agreement a dodržujte [Kodex chování](CODE_OF_CONDUCT.md).
- Změny v `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` a `CONTRIBUTING.md` vyžadují kontrolu správce.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->