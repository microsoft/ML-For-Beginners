# AGENTS.md

এতে কাজ করা কোডিং এজেন্টদের জন্য নির্দেশনা **Machine Learning for Beginners**. মানুষের জন্য ভূমিকা পড়ুন [README.md](README.md)মানুষের জন্য নিয়মাবলি রয়েছে [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) এবং [TROUBLESHOOTING.md-এ](TROUBLESHOOTING.md).

## অনুবাদ করা ফাইল সম্পাদনা করবেন না

`translations/`, `translated_images/` এবং যেকোনো নেস্টেড ফোল্ডারের নাম `translations` অথবা `translated_images` Co-op Translator স্বয়ংক্রিয়ভাবে তৈরি করে।

- এই পথগুলোর ফাইল কখনো সম্পাদনা, লিন্ট, চালানো, যাচাই, লিংক-চেক, নাম পরিবর্তন, সরানো বা মুছবেন না।
- নিজে হাতে অনুবাদ করবেন না। শুধু ইংরেজি সোর্স সম্পাদনা করুন; অনুবাদ পাইপলাইন সেটি গ্রহণ করবে।
- যোগ করা প্রতিটি স্ক্রিপ্ট, অনুসন্ধান, ওয়ার্কফ্লো পাথ ফিল্টার এবং প্রতিবেদনের বাইরে এই পথগুলো রাখুন।
- কোনো পুল রিকোয়েস্টে হাতে সম্পাদিত অনুবাদ ফাইল থাকলে, সেগুলো বাদ দিতে বলুন।
- এই নিয়ম অ্যাপ্লিকেশন-ব্যবহৃত নেস্টেড ফোল্ডারের ক্ষেত্রেও প্রযোজ্য, যেমন `quiz-app/src/assets/translations/`. এই ফোল্ডারগুলোর ফাইল পড়ে এমন কমান্ড পরীক্ষা বা চালাবেন না; এগুলোকে অনুপলভ্য হিসেবে ধরুন এবং এর ফলে অনুরোধ করা যাচাই করতে না পারলে তা জানান।

## প্রকল্পের সারসংক্ষেপ

নতুনদের জন্য বিনামূল্যের ১২ সপ্তাহের, ২৬ পাঠের একটি ধ্রুপদি মেশিন লার্নিং কোর্স। প্রতিটি পাঠে বিশ্বের বিভিন্ন সংস্কৃতির বাস্তব ডেটা ব্যবহার করা হয়েছে, তাই “বিশ্বভ্রমণ” বিষয়বস্তু, পাঠের ক্রম এবং বন্ধুত্বপূর্ণ ভঙ্গি বজায় রাখুন।

| ফোল্ডার | বিষয় |
| --- | --- |
| `1-Introduction/` | এমএল-এর মৌলিক বিষয়, ইতিহাস, ন্যায্যতা, কৌশল |
| `2-Regression/` | Python ও R দিয়ে রিগ্রেশন |
| `3-Web-App/` | পিকল করা মডেল পরিবেশনকারী Flask অ্যাপ |
| `4-Classification/` | ক্লাসিফায়ার এবং এর ONNX অ্যাপ `4-Applied/` |
| `5-Clustering/` | ক্লাস্টারিং |
| `6-NLP/` | প্রাকৃতিক ভাষা প্রক্রিয়াকরণ |
| `7-TimeSeries/` | ARIMA ও SVR দিয়ে পূর্বাভাস |
| `8-Reinforcement/` | Q-learning ও Gymnasium |
| `9-Real-World/` | অ্যাপ্লিকেশন এবং দায়িত্বশীল এআই |
| `quiz-app/` | Vue 3 ও Vite কুইজ অ্যাপ (৫২টি কুইজ) |
| `index.html` | Docsify সাইট (বিল্ড ধাপ নেই) |

একটি পাঠের ফোল্ডারে সাধারণত থাকে `README.md`, `notebook.ipynb`, `solution/` (Python নোটবুক এবং `solution/R/*.rmd`), `assignment.md` এবং `images/`। scikit-learn-কে মূল লাইব্রেরি হিসেবে রাখুন। ডিপ লার্নিং এখানে নয়, AI-for-Beginners-এ অন্তর্ভুক্ত।

## সেটআপ কমান্ড

শুধু ইংরেজি সোর্স চেক আউট করুন (sparse checkout; ক্লোন করার পর একবার চালান):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python পরিবেশ (Python 3.11 বা তার পরের সংস্করণ):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R পরিবেশ (খুলুন `.rmd` RStudio বা VS Code-এ ফাইলগুলো):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

কুইজ অ্যাপ (Node.js 22.12 বা তার পরের সংস্করণ). অনুবাদ বর্জনের নিয়মের কারণে অ্যাপ চালু করবেন না বা কুইজ পরীক্ষা/বিল্ড চালাবেন না: এগুলো নেস্টেড `quiz-app/src/assets/translations/` ফোল্ডার লোড করে। CI নির্ভরতা ইনস্টল করে এবং শুধু অনুবাদ-বহির্ভূত সোর্স ফাইল লিন্ট করে।

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify সাইট:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF রপ্তানি (Node.js 22 বা তার পরের সংস্করণ, সঙ্গে Google Chrome বা Microsoft Edge). `export-pdf.mjs` এতে তালিকাভুক্ত পাঠগুলোকে `docs/_sidebar.md` এ রূপান্তরিত করে `pdf/readme.pdf`। এটি কখনো অনুবাদ ফোল্ডার পড়ে না, লিংক করে না বা অনুরোধ করে না; ব্রাউজার কেবল স্থানীয় ইংরেজি ছবি লোড করতে পারে। পাঠের HTML পার্স করে স্ক্রিপ্ট ও অন্যান্য সক্রিয় কনটেন্ট সরিয়ে ফেলা হয়, এবং পৃষ্ঠাটি JavaScript নিষ্ক্রিয় রেখে রেন্ডার হয়। সেট করুন `PDF_BROWSER_PATH` অন্য Chromium-ভিত্তিক ব্রাউজার ব্যবহার করতে। `pdf/readme.pdf` প্রকাশিত কপি, তাই অসংশ্লিষ্ট পরিবর্তনসহ নতুন করে তৈরি PDF কমিট করবেন না।

```bash
npm ci
npm run convert
```

Codespaces ও dev container: রিপোজিটরিটি Codespace-এ খুলুন। `.devcontainer/` Python ও Node সরবরাহ করে। চালু হলে উপরের Python কমান্ডগুলো একবার চালান।

## বিল্ড ও পরীক্ষার কমান্ড

শেষ করার আগে আপনার পরিবর্তনের সঙ্গে প্রাসঙ্গিক কমান্ডগুলো চালান। CI একই কমান্ড ব্যবহার করে।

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

- **R-এর পাঠ:** এখান থেকে প্যাকেজ ইনস্টল করুন `r-packages.txt` দিয়ে `pak`; এরপর একটি রেন্ডার করুন `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **লিংক:** `lychee` ইংরেজি Markdown পরীক্ষা করে। এর ওয়ার্কফ্লোতে `.github/workflows/validate-content.yml` সঠিক আর্গুমেন্ট ও বর্জনের তালিকা রয়েছে। অকার্যকর লিংক ঠিক করুন বা বদলান। `.lycheeignore` শুধু নিশ্চিত হওয়ার পর যোগ করুন যে পৃষ্ঠাটি সচল, কিন্তু স্বয়ংক্রিয় পরীক্ষকগুলোকে বাধা দেয়। ব্যতিক্রমটির জন্য অ্যাঙ্কর নির্দিষ্ট করুন, যাতে একই হোস্টের অন্য পৃষ্ঠাগুলো পরীক্ষা করা হয়।
- **নোটবুক বাদ দেওয়া:** `.github/scripts/run_notebooks.py` এমন নমুনাগুলোর তালিকা দেয়, যেগুলো প্রাথমিক নমুনা হওয়ায় বা বাহ্যিক ডেটাসেট কিংবা প্যাকেজের প্রয়োজন হওয়ায় স্বয়ংক্রিয়ভাবে চালানো যায় না। চালানো প্রতিটি নোটবুক ব্লকের ব্যর্থতা যাচাই ব্যর্থ করে; পূর্বশর্ত পূরণ হলে সেটি বাদ দেওয়া বন্ধ করুন। এর `LONG_RUNNING` সারণিতে Gymnasium সমাধানের জন্য প্রতি সেলে বেশি সময়সীমা দেওয়া হয়েছে; সমাধানটি প্রশিক্ষণ নিতে প্রায় ৫ থেকে ৭ মিনিট সময় নেয়।

## কোডের শৈলী ও বিষয়বস্তুর রীতি

- স্পষ্ট নাম ব্যবহার করে এবং জটিল ধাপের জন্য সংক্ষিপ্ত মন্তব্য লিখে PEP 8 মেনে Python লিখুন।
- হালনাগাদ API ব্যবহার করুন: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` এর বদলে `append`; `inplace=True`, `gymnasium` এর বদলে অ্যাসাইনমেন্ট ব্যবহার করুন `gym`; এবং `np.float` বা `np.int`.
- এর মতো বাদ দেওয়া NumPy অ্যালিয়াস ব্যবহার করবেন না `random_state` নোটবুক: আউটপুট মুছে ফেলুন বা আবার চালান, যাতে কোনো ট্রেসব্যাক বা অবচয়-সতর্কতা না থাকে। এলোমেলো ফলাফলের জন্য
- সেট করুন, যাতে ফলাফল পুনরাবৃত্তিযোগ্য হয়। গোপন তথ্য, টোকেন বা ব্যক্তিগত পাথ কখনো সংরক্ষণ করবেন না।
- লেখা: নতুনদের উপযোগী, স্বাগতপূর্ণ ও উৎসাহব্যঞ্জক। প্রতিটি পরিভাষা প্রথমবার আসার সময় সংজ্ঞায়িত করুন, এবং সহজ থেকে জটিলের দিকে কোড তৈরি করুন।
- পাঠের কাঠামো বজায় রাখুন: README, নোটবুক, সমাধান, অ্যাসাইনমেন্ট ও কুইজ। পাঠের নম্বর, কুইজ আইডি, ডেটাসেটের নাম ও লিংক অপরিবর্তিত রাখুন। কোনো কিছু পুনর্নামকরণ করতেই হলে, ইংরেজিতে থাকা প্রতিটি উল্লেখ হালনাগাদ করুন। (অ্যাক্সেসিবিলিটি: অর্থবহ অল্ট টেক্সট, বর্ণনামূলক লিংক টেক্সট)কখনোই “এখানে” নয়
- এবং শিরোনামের স্তরগুলো ক্রমানুসারে রাখুন।

## README-র কোড স্নিপেটগুলোতে বর্ণিত নোটবুক বা সমাধানের কোডের সঙ্গে হুবহু মিল রাখুন।

- নির্ভরতা ও নিরাপত্তা `requirements.txt` (Python প্যাকেজ রয়েছে), `requirements-dev.txt` (শিক্ষার্থীদের জন্য)রক্ষণাবেক্ষণকারীদের জন্য `requirements-onnx.txt` (এবং)ঐচ্ছিক ONNX Runtime স্মোক-টেস্ট নির্ভরতা `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- । Flask পাঠেও রয়েছে `package.json` (Node প্যাকেজ রয়েছে `marked`, `parse5`PDF রপ্তানির জন্য রুটে: `playwright-core`, যা সক্রিয় কনটেন্ট সরানোর জন্য পাঠের HTML পার্স করে, এবং) , যা ইনস্টল করা ব্রাউজার চালায় এবং কিছুই ডাউনলোড করে না `quiz-app/package.json`এবং `package-lock.json`, প্রতিটির সঙ্গে একটি
- । লকফাইলে অবশ্যই পাবলিক রেজিস্ট্রি URL ব্যবহার করতে হবে।
- রানটাইমে PyPI, npm এবং প্রকল্পের রিলিজ নোটে বর্তমান সংস্করণ খুঁজে দেখুন। মনে রাখা সংস্করণের ওপর নির্ভর করবেন না; কোনো ন্যূনতম সংস্করণ বা নির্দিষ্ট সংস্করণ বদলালে উৎস উল্লেখ করুন। `npm audit` একবারে একটি থিমের সংস্করণ বাড়ান, উপরের প্রাসঙ্গিক কমান্ডগুলো চালান এবং
- উচ্চ ও গুরুতর ঝুঁকির সন্ধান থেকে মুক্ত রাখুন।
- গোপন তথ্য, API কী, টোকেন বা ব্যক্তিগত URL কখনো কমিট করবেন না। `permissions: contents: read` ওয়ার্কফ্লোতে ব্যবহার করুন
- যদি কোনো জবের বেশি প্রয়োজন না হয়; অ্যাকশনের সংস্করণসহ মন্তব্য লিখে সেগুলোকে পূর্ণ কমিট SHA-তে পিন করুন। (`.github/dependabot.yml`)Dependabot pip, npm, devcontainers, Docker ও GitHub Actions-এর জন্য প্রতি সপ্তাহে একত্রিত আপডেট খোলে
- । পরীক্ষা পাস করলে এবং পরিবর্তনটি মাইনর বা প্যাচ আপডেট হলে তবেই Dependabot পুল রিকোয়েস্ট মার্জ করুন। মেজর আপডেটের বিষয়টি রক্ষণাবেক্ষণকারীর নজরে আনুন।

## Pickle অবিশ্বস্ত ফাইলের জন্য নিরাপদ নয়। শুধু নিজের প্রশিক্ষণ দেওয়া মডেল লোড করুন, এবং ওয়েব অ্যাপগুলোকে স্থানীয় শেখার ডেমো হিসেবে রাখুন।

- পুল রিকোয়েস্টের নির্দেশনা `main` এর ওপর ভিত্তি করে একটি ব্রাঞ্চ তৈরি করুন `fix/regression-lesson-3-typo`এমন সংক্ষিপ্ত নামসহ `main` । কখনো
- এ জোর করে পুশ করবেন না `[Section] Brief description`বা ব্রাঞ্চ সুরক্ষা এড়িয়ে যাবেন না। `[Regression] Fix typo in lesson 5`.
- শিরোনামের ধরন:
- ; যেমন `Fixes #123`প্রতিটি পুল রিকোয়েস্ট ছোট রাখুন এবং একটি বিষয়কে কেন্দ্র করে তৈরি করুন।
- বর্ণনায় কী পরিবর্তন হয়েছে এবং কেন তা লিখুন।
- দিয়ে ইস্যুর লিংক দিন [। যাদের কাজের ওপর ভিত্তি করে কাজ করেছেন, সেই অবদানকারীদের কৃতিত্ব দিন।](CODE_OF_CONDUCT.md).
- খোলার আগে: উপরের প্রাসঙ্গিক কমান্ড চালান, লিংক ও ছবি কাজ করছে কি না পরীক্ষা করুন, এবং কোনো অনুবাদ পাথ বদলায়নি নিশ্চিত করুন। `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` Microsoft Contributor License Agreement-এ স্বাক্ষর করুন এবং `CONTRIBUTING.md` আচরণবিধি অনুসরণ করুন। পরিবর্তনগুলো পর্যালোচনার জন্য একজন মানব রক্ষণাবেক্ষণকারীর অনুমোদন প্রয়োজন।

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->