# AGENTS.md

အောက်ပါနေရာတွင် လုပ်ဆောင်နေသော ကုဒ်ရေးသားရေးအေးဂျင့်များအတွက် ညွှန်ကြားချက်များ **Machine Learning for Beginners**. လူဖတ်ရန် မိတ်ဆက်ကို ဖတ်ရန် [README.md](README.md)လူများအတွက် စည်းမျဉ်းများကို [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) နှင့် [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## ဘာသာပြန်ဖိုင်များကို မပြင်ဆင်ရ

`translations/`, `translated_images/` နှင့် အတွင်းရှိ မည်သည့်ဖိုင်တွဲအမည်မဆို `translations` သို့မဟုတ် `translated_images` ကို Co-op Translator က အလိုအလျောက် ထုတ်လုပ်သည်။

- ဤလမ်းကြောင်းများရှိ ဖိုင်များကို မည်သည့်အခါမျှ မပြင်ဆင်၊ lint မလုပ်၊ မလုပ်ဆောင်၊ အတည်မပြု၊ လင့်ခ်မစစ်၊ အမည်မပြောင်း၊ ရွှေ့မပြောင်း သို့မဟုတ် မဖျက်ပါနှင့်။
- အကြောင်းအရာကို ကိုယ်တိုင် ဘာသာမပြန်ပါနှင့်။ အင်္ဂလိပ်မူရင်းကိုသာ ပြင်ဆင်ပါ။ ဘာသာပြန်လုပ်ငန်းစဉ်က ၎င်းကို အလိုအလျောက် ရယူမည်။
- သင်ထည့်သွင်းသော မည်သည့် script၊ ရှာဖွေမှု၊ workflow လမ်းကြောင်းစစ်ထုတ်မှုနှင့် အစီရင်ခံစာတို့တွင်မဆို ဤလမ်းကြောင်းများကို မထည့်ပါနှင့်။
- ဘာသာပြန်ဖိုင်များကို ကိုယ်တိုင်ပြင်ဆင်ထားသော pull request ကို ထိုဖိုင်များကို ဖယ်ရှားရန် တောင်းဆိုသင့်သည်။
- ဤစည်းမျဉ်းသည် အပလီကေးရှင်းများ အသုံးပြုသည့် အတွင်းဖိုင်တွဲများအပါအဝင် `quiz-app/src/assets/translations/`နှင့်လည်း သက်ဆိုင်သည်။ ဤဖိုင်တွဲများရှိ ဖိုင်များကို ဖတ်ရှုသည့် command များကို မစစ်ဆေး၊ မလုပ်ဆောင်ပါနှင့်။ ၎င်းတို့ကို အသုံးမပြုနိုင်သကဲ့သို့ သဘောထားပြီး ထိုအချက်ကြောင့် တောင်းဆိုထားသော စစ်ဆေးမှုကို မလုပ်နိုင်ပါက အကြောင်းကြားပါ။

## ပရောဂျက်အကျဉ်းချုပ်

စတင်လေ့လာသူများအတွက် အခမဲ့ ၁၂ ပတ်ကြာ၊ သင်ခန်းစာ ၂၆ ခုပါသော ဂန္ထဝင် machine learning သင်တန်းဖြစ်သည်။ သင်ခန်းစာတိုင်းတွင် ကမ္ဘာတစ်ဝန်းရှိ ယဉ်ကျေးမှုများမှ အချက်အလက်အစစ်များကို အသုံးပြုထားသောကြောင့် “ကမ္ဘာပတ်ခရီးသွားခြင်း” အပြင်အဆင်၊ သင်ခန်းစာအစီအစဉ်နှင့် ဖော်ရွေသောလေသံတို့ကို ထိန်းသိမ်းပါ။

| ဖိုင်တွဲ | အကြောင်းအရာ |
| --- | --- |
| `1-Introduction/` | ML အခြေခံများ၊ သမိုင်း၊ တရားမျှတမှု၊ နည်းလမ်းများ |
| `2-Regression/` | Python နှင့် R ဖြင့် regression |
| `3-Web-App/` | pickle လုပ်ထားသော model ကို ပေးဆောင်သည့် Flask app |
| `4-Classification/` | Classifier များနှင့်၊ အပြင်ရှိ ONNX app `4-Applied/` |
| `5-Clustering/` | Clustering |
| `6-NLP/` | သဘာဝဘာသာစကား လုပ်ဆောင်ခြင်း |
| `7-TimeSeries/` | ARIMA နှင့် SVR ဖြင့် ခန့်မှန်းခြင်း |
| `8-Reinforcement/` | Q-learning နှင့် Gymnasium |
| `9-Real-World/` | အသုံးချမှုများနှင့် တာဝန်ယူမှုရှိသော AI |
| `quiz-app/` | Vue 3 နှင့် Vite quiz app (quiz ၅၂ ခု) |
| `index.html` | Docsify ဆိုက် (build အဆင့်မလို) |

ပုံမှန်အားဖြင့် သင်ခန်းစာဖိုင်တွဲတစ်ခုတွင် `README.md`, `notebook.ipynb`, `solution/` (Python notebook နှင့် `solution/R/*.rmd`), `assignment.md` နှင့် `images/`တို့ ပါဝင်သည်။ scikit-learn ကို အဓိက library အဖြစ် ဆက်လက်အသုံးပြုပါ။ Deep learning သည် ဤနေရာတွင်မဟုတ်ဘဲ AI-for-Beginners တွင် ပါဝင်သင့်သည်။

## ပြင်ဆင်သတ်မှတ်မှုဆိုင်ရာ command များ

အင်္ဂလိပ်မူရင်းကိုသာ checkout လုပ်ရန် (sparse checkout ကို clone လုပ်ပြီးနောက် တစ်ကြိမ် လုပ်ဆောင်ပါ):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python ပတ်ဝန်းကျင် (Python 3.11 သို့မဟုတ် ထို့ထက်အသစ်):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R ပတ်ဝန်းကျင် (ဖွင့်ပါ `.rmd` RStudio သို့မဟုတ် VS Code တွင်ရှိသော ဖိုင်များကို):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

Quiz app (Node.js 22.12 သို့မဟုတ် ထို့ထက်အသစ်). ဘာသာပြန်ဖိုင်များကို ဖယ်ထုတ်ထားသည့်အတွက် app ကို မစတင်ပါနှင့်၊ quiz စမ်းသပ်မှုများကိုလည်း မလုပ်ဆောင်ပါနှင့်/build များသည် အတွင်းရှိ `quiz-app/src/assets/translations/` ဖိုင်တွဲကို ဖတ်ရှုသည်။ CI သည် ဘာသာပြန်မဟုတ်သော မူရင်းဖိုင်များအတွက်သာ dependency များကို ထည့်သွင်းပြီး lint လုပ်သည်။

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify ဆိုက်-

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF ထုတ်ယူခြင်း (Node.js 22 သို့မဟုတ် ထို့ထက်အသစ်နှင့် Google Chrome သို့မဟုတ် Microsoft Edge). `export-pdf.mjs` တွင် စာရင်းပြုစုထားသော သင်ခန်းစာများကို `docs/_sidebar.md` အဖြစ် ပြောင်းပေးသည် `pdf/readme.pdf`။ ၎င်းသည် ဘာသာပြန်ဖိုင်တွဲများကို မဖတ်၊ လင့်ခ်မချိတ် သို့မဟုတ် တောင်းဆိုခြင်းမပြုဘဲ ဘရောက်ဇာသည် ဒေသတွင်းရှိ အင်္ဂလိပ်ပုံများကိုသာ ဖွင့်နိုင်သည်။ သင်ခန်းစာ HTML ကို parse လုပ်ကာ script များနှင့် အခြားတက်ကြွသော အကြောင်းအရာများကို ဖယ်ရှားပြီး စာမျက်နှာကို JavaScript ပိတ်ထားစဉ် ပြသသည်။ သတ်မှတ်ပါ `PDF_BROWSER_PATH` အခြား Chromium အခြေပြု ဘရောက်ဇာကို အသုံးပြုရန်။ `pdf/readme.pdf` သည် ထုတ်ဝေထားသော မိတ္တူဖြစ်သောကြောင့် မသက်ဆိုင်သော ပြောင်းလဲမှုများပါဝင်သည့် ပြန်လည်ထုတ်လုပ်ထားသော PDF ကို commit မလုပ်ပါနှင့်။

```bash
npm ci
npm run convert
```

Codespaces နှင့် dev container များ- repository ကို Codespace တွင် ဖွင့်ပါ။ `.devcontainer/` တွင် Python နှင့် Node ပါဝင်သည်။ စတင်ပြီးနောက် အထက်ပါ Python command များကို လုပ်ဆောင်ပါ။

## Build နှင့် စမ်းသပ်မှုဆိုင်ရာ command များ

မပြီးဆုံးမီ သင်၏ပြောင်းလဲမှုနှင့် သက်ဆိုင်သည့် command များကို လုပ်ဆောင်ပါ။ CI တွင်လည်း အလားတူ command များကို အသုံးပြုသည်။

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

- **R သင်ခန်းစာများ:** မှ package များကို ထည့်သွင်းပါ `r-packages.txt` နှင့်အတူ `pak`ပြီးနောက် တစ်ခုကို render လုပ်ပါ `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **လင့်ခ်များ:** `lychee` အင်္ဂလိပ် Markdown ကို စစ်ဆေးသည်။ `.github/workflows/validate-content.yml` ရှိ workflow တွင် အတိအကျ အသုံးပြုရမည့် argument များနှင့် ဖယ်ထုတ်မှုများကို ပြထားသည်။ အလုပ်မလုပ်သော လင့်ခ်များကို ပြင်ဆင်ပါ သို့မဟုတ် အစားထိုးပါ။ `.lycheeignore` စာမျက်နှာသည် အသက်ဝင်နေသော်လည်း အလိုအလျောက် စစ်ဆေးသူများကို ပိတ်ဆို့ထားကြောင်း အတည်ပြုပြီးမှသာ အတိအကျ URL တစ်ခု ထည့်ပါ။ တူညီသော host ရှိ အခြားစာမျက်နှာများကို ဆက်လက်စစ်ဆေးနိုင်ရန် ခြွင်းချက်တစ်ခုစီကို anchor လုပ်ပါ။
- **Notebook ကျော်လွှားမှုများ:** `.github/scripts/run_notebooks.py` စတင်အသုံးပြုရန် ရည်ရွယ်ထားခြင်း သို့မဟုတ် ပြင်ပ dataset၊ package များလိုအပ်ခြင်းတို့ကြောင့် အလိုအလျောက် မလုပ်ဆောင်နိုင်သော နမူနာများကို စာရင်းပြုစုထားသည်။ လုပ်ဆောင်ခဲ့သည့် notebook အပိုင်းတစ်ခုခုတွင် အမှားဖြစ်ပါက အတည်ပြုမှု မအောင်မြင်ပါ။ လိုအပ်ချက် ပြည့်မီသွားလျှင် ကျော်လွှားမှုကို ဖယ်ရှားပါ။ ၎င်း၏ `LONG_RUNNING` ဇယားတွင် Gymnasium ဖြေရှင်းချက်အတွက် cell တစ်ခုလျှင် ပိုကြာသော timeout ကို ဖော်ပြထားပြီး၊ ၎င်းကို လေ့ကျင့်ရန် ၅ မိနစ်မှ ၇ မိနစ်ခန့် ကြာသည်။

## ကုဒ်ပုံစံနှင့် အကြောင်းအရာဆိုင်ရာ သတ်မှတ်ချက်များ

- Python ကို PEP 8 အတိုင်း ရှင်းလင်းသော အမည်များဖြင့် ရေးသားပြီး ခက်ခဲသော အဆင့်များအတွက် တိုတောင်းသော မှတ်ချက်များ ထည့်ပါ။
- လက်ရှိ API များကို အသုံးပြုပါ- `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` အစား `append`၊ `inplace=True`, `gymnasium` အစား `gym`နှင့် `np.float` ကဲ့သို့ ဖယ်ရှားထားသော NumPy alias များကို မသုံးပါနှင့် `np.int`.
- Notebook များ- output များတွင် traceback သို့မဟုတ် deprecation warning မပါစေရန် ရှင်းလင်းပါ သို့မဟုတ် ပြန်လည်လုပ်ဆောင်ပါ။ သတ်မှတ်ပါ `random_state` ကျပန်းဖြစ်သည့် အရာများအတွက် ရလဒ်များ ထပ်မံရရှိနိုင်စေရန်။ လျှို့ဝှက်အချက်အလက်၊ token သို့မဟုတ် ကိုယ်ရေးကိုယ်တာလမ်းကြောင်းများကို မသိမ်းဆည်းပါနှင့်။
- ရေးသားပုံ- စတင်လေ့လာသူများအတွက် နားလည်လွယ်ကူပြီး နွေးထွေးအားပေးမှုရှိပါစေ။ ဝေါဟာရတစ်ခုစီကို ပထမဆုံးပေါ်လာသည့်အခါ အဓိပ္ပာယ်ဖွင့်ဆိုပြီး ကုဒ်ကို ရိုးရှင်းရာမှ ရှုပ်ထွေးရာသို့ တဖြည်းဖြည်း တိုးချဲ့ပါ။
- သင်ခန်းစာဖွဲ့စည်းပုံကို ထိန်းသိမ်းပါ- README၊ notebook၊ solution၊ assignment နှင့် quiz များ။ သင်ခန်းစာနံပါတ်များ၊ quiz ID များ၊ dataset အမည်များနှင့် လင့်ခ်များကို မပြောင်းလဲပါနှင့်။ တစ်ခုခုကို အမည်ပြောင်းရန် လိုအပ်ပါက အင်္ဂလိပ်ရည်ညွှန်းချက်အားလုံးကို ပြင်ဆင်ပါ။
- အသုံးပြုနိုင်စွမ်း- အဓိပ္ပာယ်ရှိသော alt text၊ ဖော်ပြချက်ရှင်းလင်းသည့် လင့်ခ်စာသား (“ဤနေရာ” ဟု ဘယ်တော့မျှ မရေးပါနှင့်)နှင့် ခေါင်းစဉ်အဆင့်များကို အစဉ်လိုက်ထားပါ။
- README ရှိ ကုဒ်နမူနာများသည် ၎င်းတို့ဖော်ပြသော notebook သို့မဟုတ် solution ကုဒ်နှင့် တစ်ထပ်တည်းဖြစ်ရမည်။

## Dependency များနှင့် လုံခြုံရေး

- Python package များကို `requirements.txt` (သင်ယူသူများအတွက်), `requirements-dev.txt` (ထိန်းသိမ်းသူများအတွက်)၊ နှင့် `requirements-onnx.txt` (ရွေးချယ်နိုင်သော ONNX Runtime စမ်းသပ်စစ်ဆေးမှု dependency)တို့တွင် ထည့်သွင်းထားသည်။ Flask သင်ခန်းစာတွင်လည်း `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node package များကို `package.json` (PDF ထုတ်ယူရန်အတွက် root တွင် ထည့်သွင်းထားသည်- `marked`, `parse5`၊ ၎င်းသည် တက်ကြွသောအကြောင်းအရာများကို ဖယ်ရှားနိုင်ရန် သင်ခန်းစာ HTML ကို parse လုပ်ပြီး `playwright-core`၊ ၎င်းသည် ထည့်သွင်းထားသော ဘရောက်ဇာကို ထိန်းချုပ်ကာ မည်သည့်အရာကိုမျှ ဒေါင်းလုဒ်မလုပ်) နှင့် `quiz-app/package.json`တို့တွင် တစ်ခုစီ၌ `package-lock.json`ပါရှိသည်။ Lockfile များတွင် အများပြည်သူသုံး registry URL များကိုသာ အသုံးပြုရမည်။
- လုပ်ဆောင်ချိန်တွင် PyPI၊ npm နှင့် ပရောဂျက်၏ release note များမှ လက်ရှိဗားရှင်းများကို ရှာဖွေပါ။ မှတ်မိထားသော ဗားရှင်းများကို အားမကိုးပါနှင့်။ အနိမ့်ဆုံးဗားရှင်း သို့မဟုတ် သတ်မှတ်ထားသော ဗားရှင်းကို ပြောင်းလဲသည့်အခါ အချက်အလက်ရင်းမြစ်ကို မှတ်တမ်းတင်ပါ။
- တစ်ကြိမ်လျှင် theme တစ်ခုကိုသာ အဆင့်မြှင့်ပါ၊ အထက်ပါ သက်ဆိုင်ရာ command များကို လုပ်ဆောင်ပါ၊ ထို့အပြင် `npm audit` တွင် အဆင့်မြင့်နှင့် အရေးကြီးအဆင့် တွေ့ရှိချက်များ မရှိစေရ။
- လျှို့ဝှက်အချက်အလက်၊ API key၊ token သို့မဟုတ် သီးသန့် URL များကို commit မလုပ်ပါနှင့်။
- Workflow များသည် `permissions: contents: read` ကို အသုံးပြုပြီး job တစ်ခုက ပိုလိုအပ်မှသာ တိုးမြှင့်ပါ။ ထို့အပြင် version ကို comment တွင် ဖော်ပြကာ action များကို commit SHA အပြည့်ဖြင့် သတ်မှတ်ပါ။
- Dependabot သည် pip၊ npm၊ devcontainers၊ Docker နှင့် GitHub Actions အတွက် အပတ်စဉ် အုပ်စုလိုက် update များ ဖွင့်ပေးသည် (`.github/dependabot.yml`). စစ်ဆေးမှုများ အောင်မြင်ပြီး ပြောင်းလဲမှုသည် minor သို့မဟုတ် patch update ဖြစ်မှသာ Dependabot pull request ကို merge လုပ်ပါ။ major update များကို ထိန်းသိမ်းသူထံ အကြောင်းကြားပါ။
- ယုံကြည်စိတ်ချရမှုမရှိသော ဖိုင်များအတွက် Pickle သည် ဘေးကင်းမှုမရှိပါ။ ကိုယ်တိုင်လေ့ကျင့်ထားသော model များကိုသာ ဖွင့်ပါ၊ web app များကို ဒေသတွင်းသင်ယူမှု သရုပ်ပြအဖြစ်သာ ထားပါ။

## Pull request တင်ရန် ညွှန်ကြားချက်များ

- မှ branch ခွဲထုတ်ပြီး `main` ကဲ့သို့ တိုတောင်းသော အမည်တစ်ခုပေးပါ `fix/regression-lesson-3-typo`သို့ force-push မလုပ်ပါနှင့် `main` သို့မဟုတ် branch ကာကွယ်မှုကို မကျော်လွှားပါနှင့်။
- ခေါင်းစဉ်ပုံစံ- `[Section] Brief description`ဥပမာ `[Regression] Fix typo in lesson 5`.
- Pull request တစ်ခုစီကို သေးငယ်ပြီး theme တစ်ခုတည်းနှင့် သက်ဆိုင်အောင် ထားပါ။
- ဖော်ပြချက်တွင် ဘာပြောင်းလဲခဲ့သည်နှင့် အကြောင်းရင်းကို ရေးပါ။ issue များကို `Fixes #123`ဖြင့် လင့်ခ်ချိတ်ပါ။ သင်အခြေခံအသုံးပြုထားသည့် အလုပ်များကို ပံ့ပိုးပေးသူများအား အသိအမှတ်ပြုပါ။
- တင်မဖွင့်မီ- အထက်ပါ သက်ဆိုင်ရာ command များကို လုပ်ဆောင်ပါ၊ လင့်ခ်များနှင့် ပုံများ အလုပ်လုပ်ကြောင်း စစ်ဆေးပါ၊ ဘာသာပြန်လမ်းကြောင်း မပြောင်းလဲကြောင်း အတည်ပြုပါ။
- Microsoft Contributor License Agreement ကို လက်မှတ်ရေးထိုးပြီး [ကျင့်ဝတ်စည်းမျဉ်း](CODE_OF_CONDUCT.md).
- ကို ပြောင်းလဲခြင်းများအတွက် `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` နှင့် `CONTRIBUTING.md` လူသားထိန်းသိမ်းသူတစ်ဦး၏ စစ်ဆေးသုံးသပ်မှု လိုအပ်သည်။

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ပြောကြားချက်**
ဤစာတမ်းကို AI ဘာသာပြန်ဝန်ဆောင်မှု [Co-op Translator](https://github.com/Azure/co-op-translator) အသုံးပြု၍ ဘာသာပြန်ထားပါသည်။ ကျွန်ုပ်တို့သည် တိကျမှန်ကန်မှုအတွက် ကြိုးပမ်းနေသော်လည်း၊ စက်ကိရိယာဘာသာပြန်ခြင်းများတွင် အမှားများ သို့မဟုတ် မှားယွင်းချက်များ ပါဝင်နိုင်ကြောင်း သတိပြုပါရန် လိုအပ်ပါသည်။ မူလစာတမ်းကို မူရင်းဘာသာဖြင့်သာ ယုံကြည်စိတ်ချရသော အချက်အလက်အဖြစ် သတ်မှတ်သင့်သည်။ အရေးကြီးသည့် သတင်းအချက်အလက်များအတွက် ပရော်ဖက်ရှင်နယ် လူသားဘာသာပြန်သူဝန်ဆောင်မှုကို အကြံပြုပါသည်။ ဤဘာသာပြန်ချက်ကို အသုံးပြုခြင်းမှ ဖြစ်ပေါ်လာသော နားလည်မှုကွာခြားမှုများ သို့မဟုတ် မမှန်ကန်သော အသုံးပြုမှုများအတွက် ကျွန်ုပ်တို့ တာဝန်မခံပါ။
<!-- CO-OP TRANSLATOR DISCLAIMER END -->