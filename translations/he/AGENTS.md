# AGENTS.md

הנחיות לסוכני קידוד העובדים ב **Machine Learning for Beginners**. להקדמה המיועדת לבני אדם, קראו את [README.md](README.md). הכללים לאנשים מופיעים ב [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) וב [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## אין לערוך תרגומים

`translations/`, `translated_images/` וכל תיקייה מקוננת בשם `translations` או `translated_images` נוצרות אוטומטית על ידי Co-op Translator.

- לעולם אל תערכו, תבדקו סגנון, תפעילו, תאמתו, תבדקו קישורים, תשנו שם, תעבירו או תמחקו קבצים בנתיבים האלה.
- לעולם אל תתרגמו תוכן באופן ידני. ערכו רק את המקור באנגלית; צינור התרגום יטפל בו.
- אל תכללו את הנתיבים האלה באף סקריפט, חיפוש, מסנן נתיבים של תהליך עבודה או דוח שתוסיפו.
- יש לבקש ממגישי בקשת משיכה שערכו ידנית קבצים מתורגמים להסיר אותם.
- הכלל הזה חל גם על תיקיות מקוננות המשמשות יישומים, כולל `quiz-app/src/assets/translations/`. אל תבדקו או תריצו פקודות שקוראות קבצים בתיקיות האלה; התייחסו אליהן כלא זמינות ודווחו אם הדבר מונע בדיקה שהתבקשה.

## סקירת הפרויקט

קורס חינמי בן 12 שבועות ו-26 שיעורים בלמידת מכונה קלאסית למתחילים. בכל שיעור משתמשים בנתונים אמיתיים מתרבויות ברחבי העולם, לכן שמרו על הנושא של "מסע מסביב לעולם", על סדר השיעורים ועל הטון הידידותי.

| תיקייה | נושא |
| --- | --- |
| `1-Introduction/` | יסודות למידת מכונה, היסטוריה, הוגנות, טכניקות |
| `2-Regression/` | רגרסיה עם Python ו-R |
| `3-Web-App/` | יישום Flask שמגיש מודל שנשמר באמצעות pickle |
| `4-Classification/` | מסווגים, וכן יישום ONNX שב `4-Applied/` |
| `5-Clustering/` | אשכולות |
| `6-NLP/` | עיבוד שפה טבעית |
| `7-TimeSeries/` | חיזוי באמצעות ARIMA ו-SVR |
| `8-Reinforcement/` | Q-learning ו-Gymnasium |
| `9-Real-World/` | יישומים ובינה מלאכותית אחראית |
| `quiz-app/` | יישום חידונים עם Vue 3 ו-Vite (52 חידונים) |
| `index.html` | אתר Docsify (ללא שלב בנייה) |

תיקיית שיעור כוללת בדרך כלל `README.md`, `notebook.ipynb`, `solution/` (מחברת Python ו `solution/R/*.rmd`), `assignment.md` ו `images/`. השאירו את scikit-learn כספריית הליבה. למידה עמוקה שייכת ל-AI-for-Beginners, לא לכאן.

## פקודות התקנה

בדקו את המקור באנגלית בלבד (checkout דליל, והריצו פעם אחת לאחר השיבוט):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

סביבת Python (Python 3.11 ואילך):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

סביבת R (פתחו את הקבצים `.rmd` ב-RStudio או ב-VS Code):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

יישום החידונים (Node.js 22.12 ואילך). בהתאם לאיסור על תרגומים, אל תפעילו את היישום ואל תריצו בדיקות חידונים או את פקודת הבנייה/build: `quiz-app/src/assets/translations/` הן טוענות את התיקייה המקוננת. CI מתקין תלויות ובודק סגנון רק של קובצי מקור שאינם תרגומים.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

אתר Docsify:

```bash
npx docsify-cli serve              # http://localhost:3000
```

ייצוא ל-PDF (Node.js 22 ואילך, וכן Google Chrome או Microsoft Edge). `export-pdf.mjs` ממיר את השיעורים המפורטים ב `docs/_sidebar.md` ל `pdf/readme.pdf`. הוא לעולם אינו קורא, מקשר או מבקש תיקיות תרגום, והדפדפן עשוי לטעון תמונות מקומיות באנגלית בלבד. קובצי HTML של השיעורים מנותחים ומנוקים מסקריפטים ומתוכן פעיל אחר, והדף מוצג כאשר JavaScript מושבת. הגדירו את `PDF_BROWSER_PATH` כדי להשתמש בדפדפן אחר מבוסס Chromium. `pdf/readme.pdf` הוא העותק שפורסם, לכן אל תבצעו commit ל-PDF שנוצר מחדש עם שינויים לא קשורים.

```bash
npm ci
npm run convert
```

Codespaces ומכולות פיתוח: פתחו את המאגר ב-Codespace. `.devcontainer/` מספק Python ו-Node. לאחר ההפעלה, הריצו את פקודות Python שלמעלה.

## פקודות בנייה ובדיקה

לפני שתסיימו, הריצו את הפקודות המתאימות לשינוי שלכם. CI משתמש באותן פקודות.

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

- **שיעורי R:** התקינו חבילות מתוך `r-packages.txt` באמצעות `pak`, ואז רנדרו שיעור אחד באמצעות `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **קישורים:** `lychee` בודק Markdown באנגלית. תהליך העבודה ב `.github/workflows/validate-content.yml` מציג את הארגומנטים ואת החרגות הנתיבים המדויקים. תקנו קישורים שבורים או החליפו אותם. הוסיפו כתובת URL מדויקת ל `.lycheeignore` רק לאחר שאישרתם שהדף פעיל אך חוסם בודקים אוטומטיים. הוסיפו עוגן לכל חריגה, כדי שדפים אחרים באותו מארח ימשיכו להיבדק.
- **דילוג על מחברות:** `.github/scripts/run_notebooks.py` מפרט דוגמאות שאי אפשר להריץ ללא השגחה, משום שהן משמשות כנקודת התחלה או דורשות מערכי נתונים או חבילות חיצוניים. כישלון בכל בלוק של מחברת שהורצה גורם לכישלון האימות; הסירו דילוג לאחר שהתנאי המקדים מתקיים. הטבלה שלה `LONG_RUNNING` מציגה את הפתרון של Gymnasium, שאורך האימון שלו כ-5 עד 7 דקות, עם זמן קצוב ארוך יותר לכל תא.

## סגנון קוד ומוסכמות תוכן

- כתבו קוד Python לפי PEP 8, עם שמות ברורים והערות קצרות לשלבים מורכבים.
- השתמשו בממשקי API עדכניים: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` במקום `append`, השמה במקום `inplace=True`, `gymnasium` במקום `gym`, ואל תשתמשו בכינויים שהוסרו מ-NumPy, כגון `np.float` או `np.int`.
- מחברות: נקו את הפלטים או הריצו אותן מחדש, כך שלא יופיעו בהם עקבות מחסנית או אזהרות על הוצאה משימוש. הגדירו `random_state` לכל דבר אקראי, כדי שהתוצאות יהיו ניתנות לשחזור. לעולם אל תשמרו סודות, אסימונים או נתיבים אישיים.
- כתיבה: ידידותית למתחילים, מזמינה ומעודדת. הגדירו כל מונח כשהוא מופיע לראשונה, ופַּתחו את הקוד בהדרגה, מפשוט למורכב.
- שמרו על מבנה השיעור: README, מחברת, פתרון, משימה וחידונים. שמרו על יציבות של מספרי שיעורים, מזהי חידונים, שמות מערכי נתונים וקישורים. אם עליכם לשנות שם של פריט, עדכנו כל הפניה אליו באנגלית.
- נגישות: טקסט חלופי משמעותי, טקסט תיאורי לקישורים (לעולם לא "כאן"), ורמות כותרת לפי הסדר.
- שמרו על זהות בין קטעי הקוד שב-README לבין קטעי הקוד במחברת או בפתרון שהם מתארים.

## תלויות ואבטחה

- חבילות Python נמצאות ב `requirements.txt` (learners), `requirements-dev.txt` (maintainers), וגם `requirements-onnx.txt` (התלות האופציונלית לבדיקת עשן של ONNX Runtime). לשיעור Flask יש גם `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- חבילות Node נמצאות ב `package.json` (בשורש, עבור ייצוא PDF: `marked`, `parse5`, שמנתחת HTML של שיעורים כדי לאפשר הסרה של תוכן פעיל, וכן `playwright-core`, שמפעילה דפדפן מותקן ואינה מורידה דבר) וגם `quiz-app/package.json`, כל אחת עם `package-lock.json`. קובצי נעילה חייבים להשתמש בכתובות URL של מאגרים ציבוריים.
- בדקו את הגרסאות העדכניות ב-PyPI, ב-npm ובהערות הגרסה של הפרויקט בזמן העבודה. אל תסתמכו על גרסאות שאתם זוכרים, ותעדו את המקור כשאתם משנים גרסת מינימום או גרסה נעולה.
- עדכנו נושא אחד בכל פעם, הריצו את הפקודות המתאימות שלמעלה, והשאירו את `npm audit` נקי מממצאים בחומרה גבוהה וקריטית.
- לעולם אל תבצעו commit לסודות, למפתחות API, לאסימונים או לכתובות URL פרטיות.
- תהליכי עבודה משתמשים ב `permissions: contents: read` אלא אם משימה זקוקה ליותר, ויש להצמיד פעולות ל-SHA מלא של commit ולציין את הגרסה בהערה.
- Dependabot פותח עדכונים שבועיים מקובצים עבור pip, npm, devcontainers, Docker ו-GitHub Actions (`.github/dependabot.yml`). מזגו בקשת משיכה של Dependabot רק כאשר הבדיקות עוברות והשינוי הוא עדכון מינורי או תיקון. סמנו עדכונים משמעותיים לבדיקה של מתחזק.
- Pickle אינו בטוח עבור קבצים שאינם מהימנים. טענו רק מודלים שאימנתם בעצמכם, והשאירו את יישומי האינטרנט כהדגמות לימודיות מקומיות.

## הנחיות לבקשות משיכה

- צרו ענף מתוך `main` עם שם קצר כמו `fix/regression-lesson-3-typo`. לעולם אל תבצעו force-push אל `main` ואל תעקפו את הגנת הענפים.
- תבנית כותרת: `[Section] Brief description`, לדוגמה `[Regression] Fix typo in lesson 5`.
- שמרו על כל בקשת משיכה קטנה וממוקדת בנושא אחד.
- בתיאור, ציינו מה השתנה ומדוע. קשרו לסוגיות באמצעות `Fixes #123`. תנו קרדיט לתורמים שעל עבודתם התבססתם.
- לפני פתיחת בקשת משיכה: הריצו את הפקודות הרלוונטיות שלמעלה, בדקו שהקישורים והתמונות פועלים, ואשרו שלא השתנה נתיב תרגום.
- חתמו על הסכם הרישיון לתורמי Microsoft ופעלו לפי [קוד ההתנהגות](CODE_OF_CONDUCT.md).
- שינויים ב `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` וב `CONTRIBUTING.md` מחייבים בדיקה של מתחזק אנושי.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**כתב ויתור**:
מסמך זה תורגם באמצעות שירות תרגום אוטומטי [Co-op Translator](https://github.com/Azure/co-op-translator). למרות שאנו שואפים לדיוק, יש לקחת בחשבון שתרגומים אוטומטיים עלולים להכיל שגיאות או אי-דיוקים. יש להחשיב את המסמך המקורי בשפתו הטבעית כמקור הסמכות. למידע קריטי מומלץ להשתמש בתרגום מקצועי על ידי מתרגם אדם. אנו לא אחראים לכל אי-הבנה או פירוש שגוי הנובע מהשימוש בתרגום זה.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->