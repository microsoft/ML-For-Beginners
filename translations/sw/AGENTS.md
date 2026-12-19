# AGENTS.md

Maelekezo kwa mawakala wa usimbaji wanaofanya kazi katika **Kujifunza kwa Mashine kwa Wanaoanza**. Kwa utangulizi wa watu, soma [README.md](README.md). Kanuni za watu ziko katika [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) na [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Tafsiri hazipaswi kuguswa

`translations/`, `translated_images/` na folda yoyote ya ndani inayoitwa `translations` au `translated_images` huzalishwa kiotomatiki na Co-op Translator.

- Usihariri, usikague ubora, usitekeleze, usithibitishe, usikague viungo, usibadilishe jina, usihamishe wala kufuta faili katika njia hizi.
- Usitafsiri maudhui mwenyewe. Hariri chanzo cha Kiingereza pekee; mchakato wa tafsiri utayachukua.
- Usijumuishe njia hizi katika hati yoyote ya amri, utafutaji, kichujio cha njia za mtiririko wa kazi au ripoti unayoongeza.
- Ombi la kuunganisha linalohariri faili zilizotafsiriwa mwenyewe linapaswa kuombwa ziondolewe.
- Kanuni hii pia inatumika kwa folda za ndani zinazotumiwa na programu, ikiwa ni pamoja na `quiz-app/src/assets/translations/`. Usikague wala kuendesha amri zinazosomeka faili katika folda hizi; zichukulie kuwa hazipatikani na uripoti ikiwa hali hiyo inazuia ukaguzi ulioombwa.

## Muhtasari wa mradi

Kozi ya bure ya wiki 12 yenye masomo 26 kuhusu ujifunzaji wa kawaida wa mashine kwa wanaoanza. Kila somo hutumia data halisi kutoka tamaduni kote ulimwenguni, kwa hivyo dumisha mada ya "kusafiri kote ulimwenguni", mpangilio wa masomo na mtindo wa kirafiki.

| Folda | Mada |
| --- | --- |
| `1-Introduction/` | Misingi ya ML, historia, usawa, mbinu |
| `2-Regression/` | Urejeshaji kwa kutumia Python na R |
| `3-Web-App/` | Programu ya Flask inayotoa modeli iliyohifadhiwa kwa pickle |
| `4-Classification/` | Vainishaji, pamoja na programu ya ONNX katika `4-Applied/` |
| `5-Clustering/` | Uchanganuzi wa makundi |
| `6-NLP/` | Usindikaji wa lugha asilia |
| `7-TimeSeries/` | Utabiri kwa kutumia ARIMA na SVR |
| `8-Reinforcement/` | Q-learning na Gymnasium |
| `9-Real-World/` | Matumizi na AI inayowajibika |
| `quiz-app/` | Programu ya maswali ya Vue 3 na Vite (maswali 52) |
| `index.html` | Tovuti ya Docsify (hakuna hatua ya ujenzi) |

Kwa kawaida, folda ya somo huwa na `README.md`, `notebook.ipynb`, `solution/` (daftari la Python na `solution/R/*.rmd`), `assignment.md` na `images/`. Dumisha scikit-learn kama maktaba kuu. Ujifunzaji wa kina ni wa AI-for-Beginners, si hapa.

## Amri za usanidi

Angalia chanzo cha Kiingereza pekee (ukaguzi teule wa sehemu ya hazina, tekeleza mara moja baada ya kuiga hazina):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Mazingira ya Python (Python 3.11 au toleo jipya zaidi):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

Mazingira ya R (fungua `.rmd` faili katika RStudio au VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Programu ya maswali (Node.js 22.12 au toleo jipya zaidi). Kwa sababu tafsiri haziruhusiwi kuguswa, usianzishe programu wala kutekeleza majaribio ya maswali/ujenzi: yanapakia faili ya ndani ya `quiz-app/src/assets/translations/` folda. CI husakinisha vitegemezi na hukagua ubora wa faili za chanzo zisizo za tafsiri pekee.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Tovuti ya Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

Uhamishaji wa PDF (Node.js 22 au toleo jipya zaidi, pamoja na Google Chrome au Microsoft Edge). `export-pdf.mjs` hubadilisha masomo yaliyoorodheshwa katika `docs/_sidebar.md` kuwa `pdf/readme.pdf`. Haisomi, haiunganishi wala kuomba folda za tafsiri, na kivinjari kinaweza kupakia picha za Kiingereza za ndani pekee. HTML ya somo huchanganuliwa na kusafishwa ili kuondoa hati za amri na maudhui mengine yanayotumika, na ukurasa huonyeshwa JavaScript ikiwa imezimwa. Weka `PDF_BROWSER_PATH` ili kutumia kivinjari kingine kinachotumia Chromium. `pdf/readme.pdf` ndilo nakala lililochapishwa, kwa hivyo usiwasilishe PDF iliyozalishwa upya pamoja na mabadiliko yasiyohusiana.

```bash
npm ci
npm run convert
```

Codespaces na kontena za usanidi: fungua hazina katika Codespace. `.devcontainer/` hutoa Python na Node. Endesha amri za Python zilizo hapo juu mara tu inapowashwa.

## Amri za ujenzi na majaribio

Kabla ya kumaliza, endesha amri zinazolingana na mabadiliko yako. CI hutumia amri zilezile.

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

- **Masomo ya R:** sakinisha vifurushi kutoka `r-packages.txt` kwa kutumia `pak`, kisha toa moja kwa kutumia `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **Viungo:** `lychee` hukagua Markdown ya Kiingereza. Mtiririko wa kazi katika `.github/workflows/validate-content.yml` unaonyesha hoja na vizuizi halisi. Rekebisha au badilisha viungo vilivyokufa. Ongeza URL kamili kwenye `.lycheeignore` tu baada ya kuthibitisha kuwa ukurasa unapatikana lakini unazuia vikaguzi otomatiki. Weka kiunga cha nanga kwa kila msamaha ili kurasa nyingine kwenye seva hiyohiyo ziendelee kukaguliwa.
- **Majaribio ya daftari yaliyorukwa:** `.github/scripts/run_notebooks.py` huorodhesha sampuli ambazo haziwezi kuendeshwa bila uangalizi kwa sababu ni violezo vya kuanzia au zinahitaji seti za data au vifurushi vya nje. Kushindwa katika kila kizuizi cha daftari kilichotekelezwa kutasababisha uthibitishaji kushindwa; ondoa kuruka jaribio sharti lake likitatuliwa. Jedwali lake la `LONG_RUNNING` linatoa suluhisho la Gymnasium, ambalo huchukua takriban dakika 5 hadi 7 kutoa mafunzo, muda mrefu zaidi wa kusubiri kwa kila kisanduku.

## Mtindo wa msimbo na kanuni za maudhui

- Andika Python kwa kufuata PEP 8, kwa majina yaliyo wazi na maoni mafupi kwa hatua ngumu.
- Tumia API za sasa: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` badala ya `append`, weka thamani badala ya `inplace=True`, `gymnasium` badala ya `gym`, na usitumie lakabu za NumPy zilizoondolewa kama vile `np.float` au `np.int`.
- Daftari: futa matokeo au yatekeleze tena ili yasiwe na alama za ufuatiliaji wa makosa wala maonyo ya kuacha kutumia vipengele. Weka `random_state` kwa kitu chochote cha nasibu ili matokeo yarudiwe. Usihifadhi kamwe siri, tokeni au njia binafsi.
- Uandishi: ufaao kwa wanaoanza, wenye ukaribisho na wa kutia moyo. Eleza kila istilahi inapoonekana mara ya kwanza, na panua msimbo kutoka rahisi hadi changamano.
- Dumisha muundo wa somo: README, daftari, suluhisho, zoezi na maswali. Dumisha nambari za masomo, vitambulisho vya maswali, majina ya seti za data na viungo. Ikiwa ni lazima ubadilishe jina la kitu, sasisha marejeleo yote ya Kiingereza.
- Ufikivu: maandishi mbadala yenye maana, maandishi ya viungo yanayoeleza vizuri (kamwe si "hapa"), na viwango vya vichwa kwa mpangilio.
- Hakikisha vijisehemu vya msimbo katika README vinafanana kabisa na msimbo wa daftari au suluhisho vinachoeleza.

## Vitegemezi na usalama

- Vifurushi vya Python viko katika `requirements.txt` (wanafunzi), `requirements-dev.txt` (wasimamizi), na `requirements-onnx.txt` (kitegemezi cha hiari cha jaribio la haraka la ONNX Runtime). Somo la Flask pia lina `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Vifurushi vya Node viko katika `package.json` (mzizi, kwa ajili ya uhamishaji wa PDF: `marked`, `parse5`, kinachochanganua HTML ya somo ili maudhui yanayotumika yaweze kuondolewa, na `playwright-core`, kinachoendesha kivinjari kilichosakinishwa na hakipakui chochote) na `quiz-app/package.json`, kila kimoja kikiwa na `package-lock.json`. Faili za kufunga vitegemezi lazima zitumie URL za sajili za umma.
- Tafuta matoleo ya sasa kwenye PyPI, npm na maelezo ya matoleo ya mradi wakati wa kufanya kazi. Usitegemee matoleo unayokumbuka, na rekodi chanzo unapobadilisha toleo la chini linalokubalika au toleo lililowekwa maalum.
- Sasisha mada moja kwa wakati, endesha amri zinazolingana zilizo hapo juu, na hakikisha `npm audit` haina matokeo ya kiwango cha juu au cha hatari kubwa.
- Usiwasilishe kamwe siri, funguo za API, tokeni au URL binafsi.
- Mtiririko wa kazi hutumia `permissions: contents: read` isipokuwa kazi inahitaji zaidi, na weka matoleo ya vitendo kwa kutumia SHA kamili ya commit pamoja na toleo kwenye maoni.
- Dependabot hufungua masasisho ya kila wiki yaliyopangwa kwa pip, npm, devcontainers, Docker na GitHub Actions (`.github/dependabot.yml`). Unganisha ombi la Dependabot tu iwapo ukaguzi umepita na mabadiliko ni sasisho dogo au la kiraka. Yatie alama masasisho makubwa ili msimamizi ayakague.
- Pickle si salama kwa faili zisizoaminika. Pakia tu modeli ulizofundisha mwenyewe, na zitumie programu za wavuti kama maonyesho ya kujifunzia ya ndani pekee.

## Maelekezo ya ombi la kuunganisha

- Anzisha tawi kutoka `main` kwa jina fupi kama `fix/regression-lesson-3-typo`. Usitumie force-push kwenye `main` wala kupita ulinzi wa tawi.
- Muundo wa kichwa: `[Section] Brief description`, kwa mfano `[Regression] Fix typo in lesson 5`.
- Fanya kila ombi la kuunganisha liwe dogo na lihusu mada moja.
- Katika maelezo, sema kilichobadilika na kwa nini. Unganisha masuala kwa kutumia `Fixes #123`. Wape sifa wachangiaji ambao kazi yao umeendeleza.
- Kabla ya kulifungua: endesha amri husika zilizo hapo juu, hakikisha viungo na picha vinafanya kazi, na uthibitishe kuwa hakuna njia ya tafsiri iliyobadilishwa.
- Saini Mkataba wa Leseni ya Mchangiaji wa Microsoft na ufuate [Kanuni za Maadili](CODE_OF_CONDUCT.md).
- Mabadiliko kwenye `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` na `CONTRIBUTING.md` yanahitaji kukaguliwa na msimamizi wa kibinadamu.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->