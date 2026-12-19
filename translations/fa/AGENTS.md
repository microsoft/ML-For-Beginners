# AGENTS.md

دستورالعمل‌هایی برای عامل‌های کدنویسی که روی **یادگیری ماشین برای مبتدیان**. برای آشنایی مقدماتیِ انسانی، [README.md](README.md)را بخوانید. قوانین مربوط به افراد در [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) و [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## ترجمه‌ها خارج از محدودهٔ تغییر هستند

`translations/`, `translated_images/` و هر پوشهٔ تودرتویی با نام `translations` یا `translated_images` به‌طور خودکار توسط Co-op Translator تولید می‌شوند.

- هرگز فایل‌های این مسیرها را ویرایش، lint، اجرا، اعتبارسنجی، بررسی پیوندها، تغییرنام، جابه‌جا یا حذف نکنید.
- هرگز محتوا را دستی ترجمه نکنید. فقط منبع انگلیسی را ویرایش کنید؛ خط لولهٔ ترجمه آن را دریافت می‌کند.
- این مسیرها را از هر اسکریپت، جست‌وجو، فیلتر مسیر گردش‌کار و گزارشی که اضافه می‌کنید، دور نگه دارید.
- از درخواست ادغام‌ای که فایل‌های ترجمه‌شده را دستی ویرایش کرده است، بخواهید آن‌ها را حذف کند.
- این قانون دربارهٔ پوشه‌های تودرتویی که برنامه‌ها استفاده می‌کنند نیز صدق می‌کند، از جمله `quiz-app/src/assets/translations/`. فایل‌های این پوشه‌ها را بررسی نکنید و فرمان‌هایی را که آن‌ها را می‌خوانند اجرا نکنید؛ با آن‌ها مانند مواردی رفتار کنید که در دسترس نیستند و اگر این امر مانع بررسی درخواستی شد، آن را گزارش دهید.

## مروری بر پروژه

یک دورهٔ رایگان ۱۲ هفته‌ای با ۲۶ درس دربارهٔ یادگیری ماشین کلاسیک برای مبتدیان. در هر درس از داده‌های واقعیِ فرهنگ‌های سراسر جهان استفاده می‌شود؛ بنابراین، حال‌وهوای «سفر به دور دنیا»، ترتیب درس‌ها و لحن دوستانه را حفظ کنید.

| پوشه | موضوع |
| --- | --- |
| `1-Introduction/` | مبانی یادگیری ماشین، تاریخچه، انصاف، روش‌ها |
| `2-Regression/` | رگرسیون با Python و R |
| `3-Web-App/` | برنامهٔ Flask که مدلی pickle‌شده را ارائه می‌کند |
| `4-Classification/` | دسته‌بندها، به‌علاوهٔ برنامهٔ ONNX در `4-Applied/` |
| `5-Clustering/` | خوشه‌بندی |
| `6-NLP/` | پردازش زبان طبیعی |
| `7-TimeSeries/` | پیش‌بینی با ARIMA و SVR |
| `8-Reinforcement/` | یادگیری Q و Gymnasium |
| `9-Real-World/` | کاربردها و هوش مصنوعی مسئولانه |
| `quiz-app/` | برنامهٔ آزمون Vue 3 و Vite (۵۲ آزمون) |
| `index.html` | وب‌سایت Docsify (بدون مرحلهٔ ساخت) |

یک پوشهٔ درس معمولاً شامل این موارد است: `README.md`, `notebook.ipynb`, `solution/` (یک نوت‌بوک Python و `solution/R/*.rmd`), `assignment.md` و `images/`. scikit-learn را به‌عنوان کتابخانهٔ اصلی نگه دارید. یادگیری عمیق مربوط به AI-for-Beginners است، نه اینجا.

## فرمان‌های راه‌اندازی

فقط منبع انگلیسی را دریافت کنید (بررسی جزئی (sparse checkout) را یک‌بار، پس از کلون‌کردن اجرا کنید):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

محیط Python (Python 3.11 یا جدیدتر):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

محیط R (فایل‌های `.rmd` را در RStudio یا VS Code باز کنید):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

برنامهٔ آزمون (Node.js 22.12 یا جدیدتر). طبق محدودیت‌های ترجمه، برنامه را اجرا نکنید و آزمون‌های آزمونک را اجرا نکنید/ساخت: آن‌ها پوشهٔ تودرتوی `quiz-app/src/assets/translations/` را بارگیری می‌کنند. CI وابستگی‌ها را نصب می‌کند و فقط فایل‌های منبعِ غیرترجمه را lint می‌کند.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

وب‌سایت Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

خروجی PDF (Node.js 22 یا جدیدتر، به‌علاوهٔ Google Chrome یا Microsoft Edge). `export-pdf.mjs` درس‌های فهرست‌شده در `docs/_sidebar.md` را به `pdf/readme.pdf`تبدیل می‌کند. این فرایند هرگز پوشه‌های ترجمه را نمی‌خواند، پیوندی به آن‌ها نمی‌دهد یا درخواستشان نمی‌کند و مرورگر ممکن است فقط تصاویر انگلیسیِ محلی را بارگیری کند. HTML درس تجزیه و از اسکریپت‌ها و دیگر محتوای فعال پاک‌سازی می‌شود و صفحه با JavaScript غیرفعال نمایش داده می‌شود. مقدار `PDF_BROWSER_PATH` را تنظیم کنید تا از مرورگر دیگری مبتنی بر Chromium استفاده کنید. `pdf/readme.pdf` نسخهٔ منتشرشده است؛ بنابراین، PDF بازتولیدشده را همراه با تغییرات نامرتبط ثبت نکنید.

```bash
npm ci
npm run convert
```

Codespaces و کانتینرهای توسعه: مخزن را در یک Codespace باز کنید. `.devcontainer/` Python و Node را فراهم می‌کند. پس از راه‌اندازی، فرمان‌های Python بالا را یک‌بار اجرا کنید.

## فرمان‌های ساخت و آزمون

پیش از پایان، فرمان‌های متناسب با تغییرتان را اجرا کنید. CI نیز از همین فرمان‌ها استفاده می‌کند.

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

- **درس‌های R:** بسته‌ها را از `r-packages.txt` نصب کنید، با `pak`و سپس یکی را با `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **پیوندها:** `lychee` Markdown انگلیسی را بررسی می‌کند. گردش‌کار در `.github/workflows/validate-content.yml` آرگومان‌ها و موارد استثنای دقیق را نشان می‌دهد. پیوندهای خراب را اصلاح یا جایگزین کنید. نشانی اینترنتی دقیقی را به `.lycheeignore` فقط پس از تأیید اینکه صفحه فعال است اما بررسی‌کننده‌های خودکار را مسدود می‌کند، اضافه کنید. هر استثنا را به یک لنگر پیوند دهید تا صفحات دیگر روی همان میزبان همچنان بررسی شوند.
- **نادیده‌گرفتن نوت‌بوک‌ها:** `.github/scripts/run_notebooks.py` نمونه‌هایی را فهرست می‌کند که نمی‌توان آن‌ها را بدون دخالت اجرا کرد، چون نقطهٔ شروع هستند یا به مجموعه‌داده‌ها یا بسته‌های خارجی نیاز دارند. خطا در هر بلوک نوت‌بوکی که اجرا شده باشد، اعتبارسنجی را ناموفق می‌کند؛ وقتی پیش‌نیاز آن برطرف شد، مورد نادیده‌گرفته‌شده را حذف کنید. جدول `LONG_RUNNING` برای راهکار Gymnasium که حدود ۵ تا ۷ دقیقه آموزش می‌بیند، مهلت‌زمانی طولانی‌تری برای هر سلول در نظر می‌گیرد.

## سبک کدنویسی و قراردادهای محتوا

- کد Python را مطابق PEP 8، با نام‌های روشن و توضیح‌های کوتاه برای مراحل پیچیده بنویسید.
- از APIهای کنونی استفاده کنید: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` به‌جای `append`، انتساب به‌جای `inplace=True`, `gymnasium` به‌جای `gym`، و از نام‌های مستعار حذف‌شدهٔ NumPy مانند `np.float` یا `np.int`.
- نوت‌بوک‌ها: خروجی‌ها را پاک کنید یا دوباره اجرا کنید تا هیچ‌کدام ردپشته یا هشدار منسوخ‌شدن نداشته باشند. برای هر مورد تصادفی، `random_state` را تنظیم کنید تا نتایج تکرارپذیر باشند. هرگز اسرار، توکن‌ها یا مسیرهای شخصی را ذخیره نکنید.
- نگارش: مناسب مبتدیان، صمیمی و دلگرم‌کننده باشد. هر اصطلاح را هنگام نخستین کاربرد تعریف کنید و کد را از ساده به پیچیده گسترش دهید.
- ساختار درس را حفظ کنید: README، نوت‌بوک، راه‌حل، تکلیف و آزمون‌ها. شمارهٔ درس‌ها، شناسه‌های آزمون، نام مجموعه‌داده‌ها و پیوندها را ثابت نگه دارید. اگر ناچار به تغییر نام چیزی شدید، همهٔ ارجاع‌های انگلیسی را به‌روزرسانی کنید.
- دسترس‌پذیری: متن جایگزین معنادار، متن پیوند توصیفی (هرگز «اینجا» نباشد)و سطوح عنوان به‌ترتیب رعایت شوند.
- قطعه‌کدهای README را با کد نوت‌بوک یا راه‌حلی که توصیف می‌کنند، یکسان نگه دارید.

## وابستگی‌ها و امنیت

- بسته‌های Python در `requirements.txt` (فراگیران), `requirements-dev.txt` (نگه‌دارندگان)، و `requirements-onnx.txt` (وابستگی اختیاریِ آزمون دودِ ONNX Runtime)قرار دارند. درس Flask همچنین `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- بسته‌های Node در `package.json` (ریشهٔ مخزن قرار دارند؛ برای خروجی PDF: `marked`, `parse5`که HTML درس را تجزیه می‌کند تا محتوای فعال حذف شود، و `playwright-core`که یک مرورگر نصب‌شده را راه‌اندازی می‌کند و چیزی بارگیری نمی‌کند) و `quiz-app/package.json`، که هرکدام یک `package-lock.json`دارند. فایل‌های قفل باید از نشانی‌های اینترنتیِ مخازن عمومی استفاده کنند.
- هنگام اجرا، نسخه‌های فعلی را در PyPI، npm و یادداشت‌های انتشار پروژه بررسی کنید. به نسخه‌هایی که از حافظه به یاد دارید تکیه نکنید و هنگام تغییر حداقل نسخه یا نسخهٔ ثابت‌شده، منبع را ثبت کنید.
- هر بار فقط یک دسته را ارتقا دهید، فرمان‌های مرتبط بالا را اجرا کنید و `npm audit` را عاری از یافته‌های شدید و بحرانی نگه دارید.
- هرگز اسرار، کلیدهای API، توکن‌ها یا نشانی‌های اینترنتی خصوصی را ثبت نکنید.
- گردش‌کارها از `permissions: contents: read` استفاده می‌کنند، مگر اینکه کاری به مقدار بیشتری نیاز داشته باشد؛ اکشن‌ها را با SHA کامل commit پین کنید و نسخه را در توضیح بیاورید.
- Dependabot به‌روزرسانی‌های هفتگیِ گروه‌بندی‌شده‌ای برای pip، npm، devcontainers، Docker و GitHub Actions باز می‌کند (`.github/dependabot.yml`). درخواست ادغام Dependabot را فقط وقتی ادغام کنید که بررسی‌ها قبول شده باشند و تغییر، به‌روزرسانی جزئی یا وصله‌ای باشد. به‌روزرسانی‌های عمده را به نگه‌دارنده ارجاع دهید.
- pickle برای فایل‌های غیرقابل‌اعتماد امن نیست. فقط مدل‌هایی را بارگیری کنید که خودتان آموزش داده‌اید و برنامه‌های وب را به‌عنوان نمونه‌های آموزشی محلی نگه دارید.

## دستورالعمل‌های درخواست ادغام

- از شاخهٔ `main` با نامی کوتاه مانند `fix/regression-lesson-3-typo`شاخه بگیرید. هرگز به‌زور روی `main` push نکنید و محافظت شاخه را دور نزنید.
- قالب عنوان: `[Section] Brief description`، برای مثال `[Regression] Fix typo in lesson 5`.
- هر درخواست ادغام را کوچک و متمرکز بر یک موضوع نگه دارید.
- در توضیحات، بگویید چه چیزی و چرا تغییر کرده است. با `Fixes #123`به issueها پیوند دهید. به مشارکت‌کنندگانی که از کارشان بهره می‌برید اعتبار بدهید.
- پیش از بازکردن درخواست: فرمان‌های مرتبط بالا را اجرا کنید، کارکرد پیوندها و تصاویر را بررسی کنید و مطمئن شوید هیچ مسیر ترجمه‌ای تغییر نکرده است.
- توافق‌نامهٔ مجوز مشارکت‌کنندگان Microsoft را امضا کنید و از [آیین‌نامهٔ رفتاری](CODE_OF_CONDUCT.md).
- پیروی کنید. تغییرات در `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` و `CONTRIBUTING.md` نیازمند بررسی یک نگه‌دارندهٔ انسانی هستند.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->