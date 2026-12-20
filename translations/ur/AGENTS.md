# AGENTS.md

میں کام کرنے والے کوڈنگ ایجنٹس کے لیے ہدایات **Machine Learning for Beginners**. انسانی تعارف کے لیے، پڑھیں [README.md](README.md)افراد کے لیے قواعد [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) اور [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## ترجمے والی فائلوں کو ہاتھ نہ لگائیں

`translations/`, `translated_images/` اور نام کا ہر ذیلی فولڈر `translations` یا `translated_images` Co-op Translator خودکار طور پر تیار کرتا ہے۔

- ان راستوں میں موجود فائلوں میں کبھی ترمیم، lint، اجرا، توثیق، لنک چیک، نام کی تبدیلی، منتقلی یا حذف نہ کریں۔
- مواد کا دستی ترجمہ کبھی نہ کریں۔ صرف انگریزی ماخذ میں ترمیم کریں؛ ترجمے کی پائپ لائن اسے اٹھا لے گی۔
- اپنے شامل کردہ ہر اسکرپٹ، تلاش، ورک فلو پاتھ فلٹر اور رپورٹ سے ان راستوں کو خارج رکھیں۔
- دستی طور پر ترجمہ شدہ فائلوں میں ترمیم کرنے والی پل ریکویسٹ میں ان فائلوں کو ہٹانے کا مطالبہ کریں۔
- یہ اصول ایپلیکیشنز کے زیر استعمال ذیلی فولڈرز پر بھی لاگو ہوتا ہے، بشمول `quiz-app/src/assets/translations/`۔ ان فولڈرز کی فائلیں پڑھنے والی کمانڈز کا معائنہ یا اجرا نہ کریں؛ انہیں ناقابلِ رسائی سمجھیں، اور اگر اس وجہ سے مطلوبہ جانچ ممکن نہ ہو تو اس کی اطلاع دیں۔

## پروجیکٹ کا جائزہ

ابتدائی سیکھنے والوں کے لیے 12 ہفتوں پر مشتمل، 26 اسباق کا ایک مفت کلاسیکی مشین لرننگ کورس۔ ہر سبق میں دنیا بھر کی ثقافتوں سے حقیقی ڈیٹا استعمال ہوتا ہے، اس لیے ”دنیا بھر کے سفر“ کا موضوع، اسباق کی ترتیب اور دوستانہ لہجہ برقرار رکھیں۔

| فولڈر | موضوع |
| --- | --- |
| `1-Introduction/` | ML کی بنیادی باتیں، تاریخ، منصفانہ طرزِ عمل، تکنیکیں |
| `2-Regression/` | Python اور R کے ساتھ ریگریشن |
| `3-Web-App/` | پِکل کیے گئے ماڈل کی سروس دینے والی Flask ایپ |
| `4-Classification/` | کلاسیفائرز، نیز میں موجود ONNX ایپ `4-Applied/` |
| `5-Clustering/` | کلسٹرنگ |
| `6-NLP/` | قدرتی زبان کی پراسیسنگ |
| `7-TimeSeries/` | ARIMA اور SVR کے ساتھ پیش گوئی |
| `8-Reinforcement/` | Q-learning اور Gymnasium |
| `9-Real-World/` | اطلاقات اور ذمہ دار AI |
| `quiz-app/` | Vue 3 اور Vite کوئز ایپ (52 کوئز) |
| `index.html` | Docsify سائٹ (بِلڈ کا کوئی مرحلہ نہیں) |

عام طور پر سبق کے فولڈر میں یہ چیزیں ہوتی ہیں `README.md`, `notebook.ipynb`, `solution/` (Python نوٹ بک اور `solution/R/*.rmd`), `assignment.md` اور `images/`۔ scikit-learn کو بنیادی لائبریری کے طور پر برقرار رکھیں۔ ڈیپ لرننگ کا تعلق AI-for-Beginners سے ہے، یہاں نہیں۔

## سیٹ اپ کمانڈز

صرف انگریزی ماخذ چیک آؤٹ کریں (sparse checkout، کلون کرنے کے بعد اسے ایک بار چلائیں):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python ماحول (Python 3.11 یا اس سے نیا ورژن):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R ماحول (کھولیں `.rmd` RStudio یا VS Code میں فائلیں):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

کوئز ایپ (Node.js 22.12 یا اس سے نیا ورژن)۔ ترجمے کے اخراج کے تحت، ایپ شروع نہ کریں اور کوئز ٹیسٹ نہ چلائیں/بِلڈ `quiz-app/src/assets/translations/` فولڈر لوڈ کرتے ہیں۔ CI انحصارات انسٹال کرتا ہے اور صرف غیر ترجمہ شدہ ماخذ فائلوں پر lint چلاتا ہے۔

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify سائٹ:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF ایکسپورٹ (Node.js 22 یا اس سے نیا ورژن، نیز Google Chrome یا Microsoft Edge). `export-pdf.mjs` میں درج اسباق کو `docs/_sidebar.md` میں بدلتا ہے `pdf/readme.pdf`کسی دوسرے Chromium پر مبنی براؤزر کو استعمال کرنے کے لیے۔ `PDF_BROWSER_PATH` شائع شدہ نقل ہے، اس لیے غیر متعلقہ تبدیلیوں کے ساتھ دوبارہ تیار کردہ PDF کو commit نہ کریں۔ `pdf/readme.pdf` Codespaces اور dev containers: ریپوزٹری کو Codespace میں کھولیں۔

```bash
npm ci
npm run convert
```

Python اور Node فراہم کرتا ہے۔ شروع ہونے کے بعد اوپر دی گئی Python کمانڈز چلائیں۔ `.devcontainer/` بِلڈ اور ٹیسٹ کمانڈز

## کام مکمل کرنے سے پہلے اپنی تبدیلی کے مطابق کمانڈز چلائیں۔ CI بھی یہی کمانڈز استعمال کرتا ہے۔

R کے اسباق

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

- **پیکیجز انسٹال کریں:** سے `r-packages.txt` کے ذریعے، پھر ایک کو اس کمانڈ سے رینڈر کریں `pak`لنکس `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **انگریزی Markdown کی جانچ کرتا ہے۔:** `lychee` میں موجود ورک فلو عین دلائل اور اخراجات دکھاتا ہے۔ ٹوٹے ہوئے لنکس درست کریں یا بدل دیں۔ `.github/workflows/validate-content.yml` میں کوئی درست URL صرف اس بات کی تصدیق کے بعد شامل کریں کہ صفحہ فعال ہے مگر خودکار چیکرز کو روک رہا ہے۔ `.lycheeignore` ہر استثنا کے لیے اینکر بنائیں تاکہ اسی ہوسٹ کے دوسرے صفحات کی جانچ جاری رہے۔
- **نوٹ بک اسکیپس:** `.github/scripts/run_notebooks.py` ان نمونوں کی فہرست دیتا ہے جنہیں خودکار طور پر نہیں چلایا جا سکتا، کیونکہ وہ ابتدائی خاکے ہیں یا بیرونی ڈیٹاسیٹس یا پیکیجز درکار ہیں۔ چلائے گئے کسی بھی نوٹ بک بلاک کی ناکامی توثیق میں شمار ہوتی ہے؛ شرط پوری ہونے پر اسکیپ ہٹا دیں۔ اس کی `LONG_RUNNING` ٹیبل میں Gymnasium کا حل دیا گیا ہے، جس کی تربیت میں تقریباً 5 سے 7 منٹ لگتے ہیں؛ اس کے لیے فی سیل زیادہ وقت مقرر کریں۔

## کوڈ کے انداز اور مواد کے اصول

- Python کو PEP 8 کے مطابق لکھیں، واضح نام رکھیں اور مشکل مراحل کے لیے مختصر تبصرے شامل کریں۔
- موجودہ APIs استعمال کریں: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` کے بجائے `append`، اور کے بجائے assignment استعمال کریں `inplace=True`, `gymnasium` کے بجائے `gym`، اور NumPy کے ہٹائے گئے aliases مثلاً `np.float` یا `np.int`.
- نوٹ بکس: آؤٹ پٹ صاف کریں یا دوبارہ چلائیں تاکہ ان میں traceback یا deprecation warning نہ ہو۔ `random_state` کوئی بھی بے ترتیب چیز ہو تو نتائج کو قابلِ تکرار بنانے کے لیے مقرر کریں۔ راز، ٹوکن یا ذاتی پاتھ کبھی محفوظ نہ کریں۔
- تحریر: ابتدائی سیکھنے والوں کے لیے آسان، خیرمقدم کرنے والی اور حوصلہ افزا ہو۔ ہر اصطلاح کو پہلی بار آنے پر واضح کریں، اور کوڈ کو سادہ سے پیچیدہ کی طرف بڑھائیں۔
- سبق کی ساخت برقرار رکھیں: README، نوٹ بک، حل، اسائنمنٹ اور کوئزز۔ سبق کے نمبر، کوئز IDs، ڈیٹاسیٹ کے نام اور لنکس مستحکم رکھیں۔ اگر کسی چیز کا نام بدلنا ضروری ہو تو انگریزی میں موجود ہر حوالہ اپ ڈیٹ کریں۔
- رسائی پذیری: بامعنی alt متن، وضاحتی لنک متن (کبھی بھی ”یہاں“ نہیں)، اور سرخیوں کی سطحیں ترتیب سے رکھیں۔
- یقینی بنائیں کہ README کے کوڈ کے اقتباسات اسی نوٹ بک یا حل کے کوڈ سے بالکل یکساں ہوں جس کی وہ وضاحت کرتے ہیں۔

## انحصارات اور سیکیورٹی

- Python پیکیجز یہاں موجود ہیں `requirements.txt` (سیکھنے والوں کے لیے), `requirements-dev.txt` (دیکھ بھال کرنے والوں کے لیے)، اور `requirements-onnx.txt` (اختیاری ONNX Runtime اسموک ٹیسٹ انحصار)۔ Flask کے سبق میں یہ بھی شامل ہے `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node پیکیجز یہاں موجود ہیں `package.json` (روٹ میں، PDF ایکسپورٹ کے لیے: `marked`, `parse5`، جو اسباق کے HTML کو پارس کرتا ہے تاکہ فعال مواد ہٹایا جا سکے، اور `playwright-core`، جو انسٹال شدہ براؤزر چلاتا ہے اور کچھ بھی ڈاؤن لوڈ نہیں کرتا) اور `quiz-app/package.json`، ہر ایک کے ساتھ `package-lock.json`۔ لاک فائلوں میں عوامی رجسٹری کے URLs استعمال ہونے چاہئیں۔
- چلاتے وقت PyPI، npm اور پروجیکٹ کے ریلیز نوٹس میں موجودہ ورژنز دیکھیں۔ یادداشت میں محفوظ ورژنز پر انحصار نہ کریں، اور کم از کم ورژن یا پن تبدیل کرتے وقت ماخذ درج کریں۔
- ایک وقت میں صرف ایک تھیم اپ ڈیٹ کریں، اوپر دی گئی متعلقہ کمانڈز چلائیں، اور `npm audit` کو ہائی اور کریٹیکل نتائج سے پاک رکھیں۔
- راز، API کیز، ٹوکن یا نجی URLs کبھی commit نہ کریں۔
- ورک فلوز استعمال کرتے ہیں `permissions: contents: read` جب تک کسی جاب کو زیادہ کی ضرورت نہ ہو، اور ایکشنز کو مکمل commit SHA پر پن کریں؛ تبصرے میں ورژن لکھیں۔
- Dependabot ہر ہفتے pip، npm، devcontainers، Docker اور GitHub Actions کے لیے گروپ شدہ اپ ڈیٹس کھولتا ہے (`.github/dependabot.yml`)۔ Dependabot کی پل ریکویسٹ صرف تب merge کریں جب چیکس پاس ہوں اور تبدیلی معمولی یا پیچ اپ ڈیٹ ہو۔ بڑی اپ ڈیٹس کے بارے میں مینٹینر کو آگاہ کریں۔
- غیر معتبر فائلوں کے لیے Pickle محفوظ نہیں۔ صرف اپنے تربیت یافتہ ماڈلز لوڈ کریں، اور ویب ایپس کو مقامی تعلیمی ڈیمو کے طور پر رکھیں۔

## پل ریکویسٹ کی ہدایات

- اس سے برانچ بنائیں `main` جیسے مختصر نام کے ساتھ `fix/regression-lesson-3-typo`پر کبھی force-push نہ کریں `main` اور نہ ہی برانچ کے تحفظ کو نظرانداز کریں۔
- عنوان کا فارمیٹ: `[Section] Brief description`، مثلاً `[Regression] Fix typo in lesson 5`.
- ہر پل ریکویسٹ کو چھوٹا اور ایک ہی تھیم تک محدود رکھیں۔
- تفصیل میں بتائیں کہ کیا بدلا اور کیوں۔ مسائل کے لنکس کے لیے استعمال کریں `Fixes #123`۔ جن معاونین کے کام پر آپ نے بنیاد رکھی ہو، انہیں کریڈٹ دیں۔
- پل ریکویسٹ کھولنے سے پہلے: اوپر دی گئی متعلقہ کمانڈز چلائیں، لنکس اور تصاویر کے کام کرنے کی جانچ کریں، اور تصدیق کریں کہ ترجمے کا کوئی راستہ تبدیل نہیں ہوا۔
- Microsoft Contributor License Agreement پر دستخط کریں اور اس کی پابندی کریں [ضابطۂ اخلاق](CODE_OF_CONDUCT.md).
- میں تبدیلیوں کے لیے `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` اور `CONTRIBUTING.md` کی انسانی مینٹینر سے نظرثانی ضروری ہے۔

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->