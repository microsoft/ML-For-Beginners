# AGENTS.md

تعليمات لوكلاء البرمجة العاملين في **Machine Learning for Beginners**. للمقدمة الموجّهة للبشر، اقرأ [README.md](README.md). توجد قواعد للمساهمين في [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) و [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## يُحظر تعديل الترجمات

`translations/`, `translated_images/` وأي مجلد فرعي باسم `translations` أو `translated_images` ينشئها Co-op Translator تلقائيًا.

- لا تعدّل الملفات الموجودة في هذه المسارات، ولا تُجرِ عليها التدقيق أو التنفيذ أو التحقق أو فحص الروابط أو إعادة التسمية أو النقل أو الحذف.
- لا تترجم المحتوى يدويًا أبدًا. عدّل المصدر الإنجليزي فقط؛ وسيتولى مسار الترجمة معالجته.
- استبعد هذه المسارات من كل سكربت أو بحث أو مرشح لمسارات سير العمل أو تقرير تضيفه.
- ينبغي مطالبة مقدّم طلب السحب بحذف أي ملفات مترجمة عدّلها يدويًا.
- تنطبق هذه القاعدة أيضًا على المجلدات الفرعية التي تستخدمها التطبيقات، بما فيها `quiz-app/src/assets/translations/`. لا تفحص الملفات في هذه المجلدات ولا تنفّذ أوامر تقرؤها؛ تعامل معها على أنها غير متاحة، وأبلغ عن ذلك إذا حال دون إجراء الفحص المطلوب.

## نظرة عامة على المشروع

دورة مجانية للمبتدئين في تعلّم الآلة التقليدي، مدتها 12 أسبوعًا وتتألف من 26 درسًا. يستخدم كل درس بيانات حقيقية من ثقافات حول العالم، لذا حافظ على فكرة «السفر حول العالم» وترتيب الدروس والنبرة الودودة.

| المجلد | الموضوع |
| --- | --- |
| `1-Introduction/` | أساسيات تعلّم الآلة وتاريخه والإنصاف والتقنيات |
| `2-Regression/` | الانحدار باستخدام Python وR |
| `3-Web-App/` | تطبيق Flask يقدّم نموذجًا محفوظًا بتنسيق pickle |
| `4-Classification/` | المصنّفات، بالإضافة إلى تطبيق ONNX في `4-Applied/` |
| `5-Clustering/` | التجميع |
| `6-NLP/` | معالجة اللغة الطبيعية |
| `7-TimeSeries/` | التنبؤ باستخدام ARIMA وSVR |
| `8-Reinforcement/` | التعلّم باستخدام Q والتدريب عبر Gymnasium |
| `9-Real-World/` | التطبيقات والذكاء الاصطناعي المسؤول |
| `quiz-app/` | تطبيق اختبارات باستخدام Vue 3 وVite (52 اختبارًا) |
| `index.html` | موقع Docsify (دون الحاجة إلى خطوة بناء) |

يحتوي مجلد الدرس عادةً على `README.md`, `notebook.ipynb`, `solution/` (دفتر ملاحظات Python و `solution/R/*.rmd`), `assignment.md` و `images/`. أبقِ scikit-learn المكتبة الأساسية. مكان التعلّم العميق هو AI-for-Beginners، وليس هنا.

## أوامر الإعداد

تحقّق من المصدر الإنجليزي فقط (الدفع الجزئي (sparse checkout)، ونفّذه مرة واحدة بعد الاستنساخ):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

بيئة Python (Python 3.11 أو إصدار أحدث):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

بيئة R (افتح ملفات `.rmd` في RStudio أو VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

تطبيق الاختبارات (Node.js 22.12 أو إصدار أحدث). وبموجب استثناء الترجمات، لا تشغّل التطبيق أو اختبارات الاختبارات/أو عملية البناء: فهي تحمّل المجلد الفرعي `quiz-app/src/assets/translations/` . يثبّت التكامل المستمر التبعيات ويدقّق ملفات المصدر غير المترجمة فقط.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

موقع Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

تصدير PDF (Node.js 22 أو إصدار أحدث، بالإضافة إلى Google Chrome أو Microsoft Edge). `export-pdf.mjs` يحوّل الدروس المدرجة في `docs/_sidebar.md` إلى `pdf/readme.pdf`. لا يقرأ مجلدات الترجمة أو يربط بها أو يطلبها مطلقًا، وقد لا يحمّل المتصفح سوى الصور الإنجليزية المحلية. تُحلّل ملفات HTML للدروس وتُنظّف من السكربتات وغيرها من المحتوى النشط، وتُعرض الصفحة مع تعطيل JavaScript. اضبط `PDF_BROWSER_PATH` لاستخدام متصفح آخر مبني على Chromium. `pdf/readme.pdf` هو النسخة المنشورة، لذا لا تودِع ملف PDF مُعاد إنشاؤه مع تغييرات أخرى لا صلة لها به.

```bash
npm ci
npm run convert
```

Codespaces وحاويات التطوير: افتح المستودع في Codespace. `.devcontainer/` يوفّر Python وNode. شغّل أوامر Python أعلاه بعد بدء التشغيل.

## أوامر البناء والاختبار

نفّذ الأوامر المناسبة لتغييراتك قبل الانتهاء. يستخدم التكامل المستمر الأوامر نفسها.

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

- **دروس R:** ثبّت الحزم من `r-packages.txt` باستخدام `pak`، ثم أنشئ واحدًا باستخدام `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **الروابط:** `lychee` يفحص ملفات Markdown الإنجليزية. يوضّح سير العمل في `.github/workflows/validate-content.yml` الوسيطات والاستثناءات بدقة. أصلح الروابط المعطّلة أو استبدلها. أضف عنوان URL محددًا إلى `.lycheeignore` فقط بعد التأكد من أن الصفحة متاحة لكنها تمنع أدوات الفحص الآلية. حدّد موضع الاستثناء باستخدام رابط مرجعي، كي يستمر فحص الصفحات الأخرى على المضيف نفسه.
- **استثناءات دفاتر الملاحظات:** `.github/scripts/run_notebooks.py` يسرد عينات لا يمكن تشغيلها دون إشراف لأنها قوالب أولية أو تتطلب مجموعات بيانات أو حزمًا خارجية. تؤدي الإخفاقات في أي كتلة من دفتر الملاحظات المنفّذة إلى فشل التحقق؛ أزل الاستثناء عند استيفاء متطلبه المسبق. يحدّد جدوله `LONG_RUNNING` حل Gymnasium، الذي يستغرق تدريبه نحو 5 إلى 7 دقائق، مهلة أطول لكل خلية.

## أسلوب البرمجة واتفاقيات المحتوى

- اكتب Python وفق PEP 8، مع أسماء واضحة وتعليقات موجزة للخطوات المعقدة.
- استخدم واجهات برمجة التطبيقات الحالية: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` بدلًا من `append`، واستخدم الإسناد بدلًا من `inplace=True`, `gymnasium` بدلًا من `gym`، وتجنّب أسماء NumPy المستعارة المحذوفة مثل `np.float` أو `np.int`.
- دفاتر الملاحظات: امسح المخرجات أو أعد تنفيذها بحيث لا تتضمن أيٌّ منها تتبعات أخطاء أو تحذيرات إهمال. عيّن `random_state` لأي شيء عشوائي كي تكون النتائج قابلة للتكرار. لا تحفظ الأسرار أو الرموز المميزة أو المسارات الشخصية مطلقًا.
- الكتابة: اجعلها ملائمة للمبتدئين ومرحّبة ومشجّعة. عرّف كل مصطلح عند ظهوره أول مرة، وطوّر الشيفرة من البسيط إلى المعقد.
- حافظ على بنية الدرس: README ودفتر الملاحظات والحل والواجب والاختبارات. أبقِ أرقام الدروس ومعرّفات الاختبارات وأسماء مجموعات البيانات والروابط ثابتة. إذا اضطررت إلى إعادة تسمية شيء، فحدّث جميع الإشارات إليه باللغة الإنجليزية.
- إمكانية الوصول: نص بديل ذو معنى، ونصوص روابط وصفية (لا تكتب «هنا» مطلقًا)، ومستويات للعناوين بالترتيب.
- اجعل مقاطع الشيفرة في README مطابقة تمامًا للشيفرة التي تصفها في دفتر الملاحظات أو الحل.

## التبعيات والأمان

- توجد حزم Python في `requirements.txt` (للمتعلمين), `requirements-dev.txt` (للمشرفين)، و `requirements-onnx.txt` (اعتمادية اختبار الدخان الاختياري لـ ONNX Runtime). ويحتوي درس Flask أيضًا على `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- توجد حزم Node في `package.json` (الجذر، لتصدير PDF: `marked`, `parse5`، التي تحلّل HTML للدروس بحيث يمكن إزالة المحتوى النشط، و `playwright-core`، التي تتحكم في متصفح مثبّت ولا تنزّل أيًّا منهما) و `quiz-app/package.json`، ولكل منها `package-lock.json`. يجب أن تستخدم ملفات القفل عناوين URL لمستودعات عامة.
- تحقّق من الإصدارات الحالية على PyPI وnpm وملاحظات إصدار المشروع وقت التنفيذ. لا تعتمد على إصدارات تتذكرها، وسجّل المصدر عند تغيير حد أدنى أو تثبيت إصدار.
- حدّث مكوّنًا واحدًا في كل مرة، وشغّل الأوامر المناسبة أعلاه، واحرص على أن يخلو `npm audit` من الثغرات عالية الخطورة والحرجة.
- لا تودِع الأسرار أو مفاتيح API أو الرموز المميزة أو عناوين URL الخاصة مطلقًا.
- تستخدم مسارات سير العمل `permissions: contents: read` ما لم تتطلب المهمة عددًا أكبر، وتثبّت الإجراءات على SHA كامل للالتزام مع ذكر الإصدار في تعليق.
- يفتح Dependabot طلبات تحديث أسبوعية مجمّعة لـ pip وnpm وdevcontainers وDocker وGitHub Actions (`.github/dependabot.yml`). ادمج طلب سحب من Dependabot فقط عند اجتياز الفحوصات وعندما يكون التغيير تحديثًا ثانويًا أو تصحيحيًا. أحِل التحديثات الرئيسية إلى أحد المشرفين.
- ملفات pickle غير آمنة إذا كانت من مصادر غير موثوقة. حمّل النماذج التي درّبتها بنفسك فقط، وأبقِ تطبيقات الويب عروضًا تعليمية محلية.

## تعليمات طلبات السحب

- أنشئ فرعًا انطلاقًا من `main` باستخدام اسم قصير مثل `fix/regression-lesson-3-typo`ولا تتجاوز حماية الفروع. `main` تنسيق العنوان:
- ، على سبيل المثال `[Section] Brief description`اجعل كل طلب سحب صغيرًا ومحصورًا في موضوع واحد. `[Regression] Fix typo in lesson 5`.
- في الوصف، اذكر ما الذي تغيّر ولماذا. اربط المشكلات باستخدام
- . امنح الفضل للمساهمين الذين تبني على عملهم. `Fixes #123`قبل فتح الطلب: شغّل الأوامر ذات الصلة أعلاه، وتحقّق من عمل الروابط والصور، وأكّد عدم تغيير أي مسار ترجمة.
- وقّع اتفاقية ترخيص المساهمين من Microsoft واتبع
- مدونة السلوك [.](CODE_OF_CONDUCT.md).
- تتطلب التغييرات في `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` و `CONTRIBUTING.md` مراجعة من مشرف بشري.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->