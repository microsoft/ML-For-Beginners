# AGENTS.md

Mga tagubilin para sa mga coding agent na nagtatrabaho sa **Machine Learning for Beginners**. Para sa panimulang gabay para sa mga tao, basahin ang [README.md](README.md). Nasa [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) at [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Huwag galawin ang mga salin

`translations/`, `translated_images/` at anumang nakapugad na folder na pinangalanang `translations` o `translated_images` ay awtomatikong ginagawa ng Co-op Translator.

- Huwag kailanman mag-edit, mag-lint, magpatakbo, mag-validate, magsuri ng mga link, magpalit ng pangalan, maglipat o mag-delete ng mga file sa mga path na ito.
- Huwag magsalin ng nilalaman nang mano-mano. English source lamang ang i-edit; kukunin ito ng pipeline ng pagsasalin.
- Huwag isama ang mga path na ito sa anumang script, paghahanap, path filter ng workflow o ulat na idaragdag mo.
- Hilinging alisin ng mga pull request na mano-manong nag-edit ng mga isinaling file ang mga pagbabagong iyon.
- Nalalapat din ang tuntuning ito sa mga nakapugad na folder na ginagamit ng mga application, kabilang ang `quiz-app/src/assets/translations/`. Huwag siyasatin o patakbuhin ang mga command na nagbabasa ng mga file sa mga folder na ito; ituring ang mga ito bilang hindi maa-access at iulat kung dahil dito ay hindi mo maisagawa ang hinihinging pagsusuri.

## Pangkalahatang-ideya ng proyekto

Isang libre at 12-linggong kurso sa klasikong machine learning na may 26 na aralin para sa mga baguhan. Gumagamit ang bawat aralin ng totoong datos mula sa mga kultura sa buong mundo, kaya panatilihin ang temang “paglalakbay sa buong mundo,” ang pagkakasunod-sunod ng mga aralin at ang palakaibigang tono.

| Folder | Paksa |
| --- | --- |
| `1-Introduction/` | Mga batayan ng ML, kasaysayan, pagiging patas, mga pamamaraan |
| `2-Regression/` | Regression gamit ang Python at R |
| `3-Web-App/` | Flask app na naghahatid ng naka-pickle na modelo |
| `4-Classification/` | Mga classifier, pati ang ONNX app sa `4-Applied/` |
| `5-Clustering/` | Clustering |
| `6-NLP/` | Pagproseso ng natural na wika |
| `7-TimeSeries/` | Pagtataya gamit ang ARIMA at SVR |
| `8-Reinforcement/` | Q-learning at Gymnasium |
| `9-Real-World/` | Mga aplikasyon at responsableng AI |
| `quiz-app/` | Quiz app gamit ang Vue 3 at Vite (52 quiz) |
| `index.html` | Docsify site (walang hakbang sa build) |

Karaniwang naglalaman ang folder ng aralin ng `README.md`, `notebook.ipynb`, `solution/` (notebook ng Python at `solution/R/*.rmd`), `assignment.md` at `images/`. Panatilihin ang scikit-learn bilang pangunahing library. Para sa deep learning, gamitin ang AI-for-Beginners, hindi ang kursong ito.

## Mga command sa pag-setup

Kunin lamang ang English source (sparse checkout; patakbuhin ito nang isang beses pagkatapos mag-clone):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Kapaligiran ng Python (Python 3.11 o mas bago):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Kapaligiran ng R (buksan ang `.rmd` mga file sa RStudio o VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Quiz app (Node.js 22.12 o mas bago). Ayon sa pagbubukod sa pagsasalin, huwag simulan ang app o patakbuhin ang mga pagsusuri sa quiz/o ang build nito: nilo-load ng mga ito ang nakapugad na `quiz-app/src/assets/translations/` folder. Nag-i-install ng mga dependency ang CI at nagli-lint lamang ito ng mga source file na hindi salin.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify site:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Pag-export ng PDF (Node.js 22 o mas bago, kasama ang Google Chrome o Microsoft Edge). `export-pdf.mjs` ginagawang `docs/_sidebar.md` mula sa mga araling nakalista sa `pdf/readme.pdf`. Hindi nito kailanman binabasa, nilalagyan ng link o hinihiling ang mga folder ng salin, at mga lokal na English image lamang ang maaaring i-load ng browser. Pinoproseso at nililinis ang HTML ng aralin upang alisin ang mga script at iba pang aktibong nilalaman, at nire-render ang pahina nang naka-disable ang JavaScript. Itakda ang `PDF_BROWSER_PATH` upang gumamit ng ibang browser na nakabatay sa Chromium. `pdf/readme.pdf` ang inilathalang kopya, kaya huwag mag-commit ng muling ginawang PDF na may mga walang kaugnayang pagbabago.

```bash
npm ci
npm run convert
```

Codespaces at mga dev container: buksan ang repository sa isang Codespace. `.devcontainer/` Nagbibigay ito ng Python at Node. Patakbuhin ang mga command ng Python sa itaas kapag nagsimula na ito.

## Mga command para sa build at pagsubok

Patakbuhin ang mga naaangkop sa iyong pagbabago bago ka matapos. Parehong mga command ang ginagamit ng CI.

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

- **Mga aralin sa R:** mag-install ng mga package mula sa `r-packages.txt` gamit ang `pak`, pagkatapos ay mag-render ng isa gamit ang `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Mga link:** `lychee` nagsusuri ng English Markdown. Ipinapakita ng workflow sa `.github/workflows/validate-content.yml` ang eksaktong mga argumento at pagbubukod. Ayusin o palitan ang mga sirang link. Magdagdag lamang ng eksaktong URL sa `.lycheeignore` pagkatapos makumpirmang aktibo ang pahina ngunit hinaharangan nito ang mga awtomatikong checker. Maglagay ng anchor sa bawat eksepsiyon upang patuloy na masuri ang ibang pahina sa parehong host.
- **Mga nilalaktawang notebook:** `.github/scripts/run_notebooks.py` naglilista ng mga sample na hindi mapapatakbo nang walang gabay dahil panimula pa lamang ang mga ito o nangangailangan ng mga panlabas na dataset o package. Pinapawalang-bisa ng mga pagkabigo sa bawat naipatupad na notebook ang validation; alisin ang paglaktaw kapag natugunan na ang kinakailangan nito. Nagbibigay ang talahanayan nitong `LONG_RUNNING` ng solusyon para sa Gymnasium, na tumatagal nang humigit-kumulang 5 hanggang 7 minuto sa pagsasanay, ng mas mahabang timeout para sa bawat cell.

## Estilo ng code at mga kumbensiyon sa nilalaman

- Isulat ang Python ayon sa PEP 8, gamit ang malinaw na mga pangalan at maiikling komento para sa mahihirap na hakbang.
- Gumamit ng mga kasalukuyang API: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` sa halip na `append`, assignment sa halip na `inplace=True`, `gymnasium` sa halip na `gym`, at huwag gumamit ng mga inalis nang NumPy alias gaya ng `np.float` o `np.int`.
- Sa mga notebook: burahin o muling patakbuhin ang mga output upang walang traceback o babala tungkol sa pag-deprecate. Itakda ang `random_state` para sa anumang random upang paulit-ulit na makuha ang parehong resulta. Huwag kailanman mag-imbak ng mga lihim, token o personal na path.
- Pagsulat: madaling maunawaan ng mga baguhan, magiliw at nakapagpapasigla. Ipaliwanag ang bawat termino sa unang paglitaw nito, at buuin ang code mula sa simple tungo sa mas komplikado.
- Panatilihin ang istruktura ng aralin: README, notebook, solusyon, takdang-aralin at mga quiz. Panatilihing hindi nagbabago ang mga numero ng aralin, ID ng quiz, pangalan ng dataset at mga link. Kung kailangan mong magpalit ng pangalan, i-update ang bawat pagtukoy rito sa English.
- Accessibility: makabuluhang alt text, mapaglarawang teksto ng link (huwag kailanman “dito”), at sunod-sunod na antas ng heading.
- Panatilihing kapareho ng code sa notebook o solusyon na inilalarawan ng mga ito ang mga snippet ng code sa README.

## Mga dependency at seguridad

- Nasa `requirements.txt` (mga mag-aaral), `requirements-dev.txt` (mga tagapangasiwa), at `requirements-onnx.txt` (ang opsyonal na dependency para sa smoke test ng ONNX Runtime). Mayroon ding `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Nasa `package.json` (ang mga Node package sa root para sa pag-export ng PDF: `marked`, `parse5`, na nagpoproseso ng HTML ng aralin upang maalis ang aktibong nilalaman, at `playwright-core`, na kumokontrol sa naka-install na browser at walang dina-download na) at `quiz-app/package.json`, na bawat isa ay may `package-lock.json`. Dapat gumamit ang mga lockfile ng mga pampublikong URL ng registry.
- Hanapin ang mga kasalukuyang bersyon sa PyPI, npm at mga release note ng proyekto kapag pinapatakbo ito. Huwag umasa sa mga bersyong natatandaan mo, at itala ang pinagmulan kapag binago mo ang pinakamababang bersyon o eksaktong bersyon.
- I-update ang isang tema sa bawat pagkakataon, patakbuhin ang mga naaangkop na command sa itaas, at panatilihing `npm audit` walang mga natuklasang may mataas o kritikal na antas.
- Huwag kailanman mag-commit ng mga lihim, API key, token o pribadong URL.
- Gumagamit ang mga workflow ng `permissions: contents: read` maliban kung nangangailangan ng higit pa ang isang job, at i-pin ang mga action sa buong commit SHA kasama ang bersyon sa isang komento.
- Nagbubukas ang Dependabot ng pinagsama-samang lingguhang update para sa pip, npm, devcontainers, Docker at GitHub Actions (`.github/dependabot.yml`). Pagsamahin lamang ang pull request ng Dependabot kapag pumasa ang mga pagsusuri at minor o patch update ang pagbabago. Ipaalam sa tagapangasiwa ang mga major update.
- Hindi ligtas ang pickle para sa mga hindi pinagkakatiwalaang file. I-load lamang ang mga modelong ikaw mismo ang nagsanay, at panatilihin ang mga web app bilang mga lokal na demo para sa pag-aaral.

## Mga tagubilin para sa pull request

- Gumawa ng branch mula sa `main` na may maikling pangalan gaya ng `fix/regression-lesson-3-typo`. Huwag kailanman mag-force-push sa `main` o umiwas sa proteksiyon ng branch.
- Format ng pamagat: `[Section] Brief description`, halimbawa `[Regression] Fix typo in lesson 5`.
- Panatilihing maliit at nakatuon sa iisang tema ang bawat pull request.
- Sa paglalarawan, sabihin kung ano ang binago at bakit. I-link ang mga isyu gamit ang `Fixes #123`. Kilalanin ang mga contributor na pinaghanguan mo ng trabaho.
- Bago ito buksan: patakbuhin ang mga naaangkop na command sa itaas, tiyaking gumagana ang mga link at larawan, at kumpirmahing walang binagong path ng pagsasalin.
- Lagdaan ang Microsoft Contributor License Agreement at sundin ang [Kodigo ng Asal](CODE_OF_CONDUCT.md).
- Kailangang suriin ng isang taong tagapangasiwa ang mga pagbabago sa `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` at `CONTRIBUTING.md` .

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->