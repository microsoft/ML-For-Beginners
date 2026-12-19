# AGENTS.md

येथे काम करणाऱ्या कोडिंग एजंट्ससाठी सूचना **Machine Learning for Beginners**. मानवी वाचकांसाठी परिचयाकरिता वाचा [README.md](README.md)लोकांसाठीचे नियम येथे आहेत [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) आणि [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## भाषांतरित फाइल्सना हात लावू नका

`translations/`, `translated_images/` आणि त्यातील कोणत्याही उपफोल्डरचे नाव `translations` किंवा `translated_images` असल्यास, त्या Co-op Translator द्वारे आपोआप तयार केल्या जातात.

- या पथांमधील फाइल्स कधीही संपादित, लिंट, चालवू, वैधता तपासू, लिंक तपासू, नाव बदलू, हलवू किंवा हटवू नका.
- मजकुराचे स्वतःहून भाषांतर कधीही करू नका. फक्त इंग्रजी स्रोत संपादित करा; भाषांतर पाइपलाइन ते उचलते.
- तुम्ही जोडत असलेल्या प्रत्येक स्क्रिप्ट, शोध, वर्कफ्लो पथ फिल्टर आणि अहवालातून हे पथ वगळा.
- भाषांतरित फाइल्समध्ये हाताने बदल करणाऱ्या पुल रिक्वेस्टमध्ये ते बदल काढून टाकण्यास सांगा.
- हा नियम अनुप्रयोगांकडून वापरल्या जाणाऱ्या उपफोल्डर्सनाही लागू होतो, त्यात `quiz-app/src/assets/translations/`. या फोल्डर्समधील फाइल्स वाचणाऱ्या कमांड्स तपासू किंवा चालवू नका; त्या उपलब्ध नाहीत असे समजा आणि त्यामुळे विनंती केलेली तपासणी करता येत नसल्यास ते कळवा.

## प्रकल्पाचा आढावा

नवशिक्यांसाठीचा विनामूल्य १२ आठवड्यांचा, २६ धड्यांचा क्लासिक मशीन लर्निंग अभ्यासक्रम. प्रत्येक धड्यात जगभरातील संस्कृतींमधील वास्तविक डेटा वापरला आहे; त्यामुळे “जगभर प्रवास” ही संकल्पना, धड्यांचा क्रम आणि मैत्रीपूर्ण सूर कायम ठेवा.

| फोल्डर | विषय |
| --- | --- |
| `1-Introduction/` | ML ची मूलतत्त्वे, इतिहास, निष्पक्षता, तंत्रे |
| `2-Regression/` | Python आणि R वापरून रिग्रेशन |
| `3-Web-App/` | पिकल केलेले मॉडेल उपलब्ध करून देणारे Flask अॅप |
| `4-Classification/` | क्लासिफायर, तसेच येथील ONNX अॅप `4-Applied/` |
| `5-Clustering/` | क्लस्टरिंग |
| `6-NLP/` | नैसर्गिक भाषा प्रक्रिया |
| `7-TimeSeries/` | ARIMA आणि SVR वापरून अंदाज |
| `8-Reinforcement/` | Q-learning आणि Gymnasium |
| `9-Real-World/` | अनुप्रयोग आणि जबाबदार AI |
| `quiz-app/` | Vue 3 आणि Vite क्विझ अॅप (५२ क्विझ) |
| `index.html` | Docsify साइट (बिल्डची पायरी नाही) |

सामान्यतः धड्याच्या फोल्डरमध्ये असते `README.md`, `notebook.ipynb`, `solution/` (Python नोटबुक आणि `solution/R/*.rmd`), `assignment.md` आणि `images/`. scikit-learn हीच मुख्य लायब्ररी ठेवा. डीप लर्निंग हे AI-for-Beginners मध्ये येते, येथे नाही.

## सेटअप कमांड्स

फक्त इंग्रजी स्रोत चेकआउट करा (sparse checkout, क्लोन केल्यानंतर एकदाच चालवा):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python वातावरण (Python 3.11 किंवा त्यानंतरची आवृत्ती):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R वातावरण (उघडा `.rmd` RStudio किंवा VS Code मधील फाइल्स):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

क्विझ अॅप (Node.js 22.12 किंवा त्यानंतरची आवृत्ती). भाषांतर वगळण्याच्या नियमांमुळे अॅप सुरू करू नका किंवा क्विझ चाचण्या चालवू नका/बिल्ड: त्या नेस्टेड `quiz-app/src/assets/translations/` फोल्डरमधील फाइल्स लोड करतात. CI अवलंबित्वे स्थापित करते आणि फक्त भाषांतर नसलेल्या स्रोत फाइल्सची लिंट तपासणी करते.

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify साइट:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF निर्यात (Node.js 22 किंवा त्यानंतरची आवृत्ती, तसेच Google Chrome किंवा Microsoft Edge). `export-pdf.mjs` येथे सूचीबद्ध धड्यांचे रूपांतर करते `docs/_sidebar.md` मध्ये `pdf/readme.pdf`. ती भाषांतर फोल्डर्स कधीही वाचत, लिंक करत किंवा विनंती करत नाही; ब्राउझरमध्ये फक्त स्थानिक इंग्रजी प्रतिमा लोड होऊ शकतात. धड्यांचे HTML पार्स केले जाते आणि स्क्रिप्ट्स व इतर सक्रिय मजकूर काढून टाकला जातो; पृष्ठ JavaScript अक्षम करून रेंडर होते. सेट करा `PDF_BROWSER_PATH` दुसरा Chromium-आधारित ब्राउझर वापरण्यासाठी. `pdf/readme.pdf` ही प्रकाशित प्रत आहे, त्यामुळे असंबंधित बदलांसह पुन्हा तयार केलेली PDF कमिट करू नका.

```bash
npm ci
npm run convert
```

Codespaces आणि dev containers: Codespace मध्ये रिपॉझिटरी उघडा. `.devcontainer/` यामध्ये Python आणि Node उपलब्ध आहेत. ते सुरू झाल्यावर वरील Python कमांड्स चालवा.

## बिल्ड आणि चाचणी कमांड्स

पूर्ण करण्यापूर्वी तुमच्या बदलाला लागू असलेल्या कमांड्स चालवा. CI मध्येही त्याच कमांड्स वापरल्या जातात.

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

- **R धडे:** येथून पॅकेजेस स्थापित करा `r-packages.txt` यासह `pak`, नंतर एक रेंडर करा `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **लिंक्स:** `lychee` इंग्रजी Markdown तपासते. येथील वर्कफ्लोमध्ये `.github/workflows/validate-content.yml` नेमके आर्ग्युमेंट्स आणि वगळलेले घटक दाखवले आहेत. निष्क्रिय लिंक्स दुरुस्त करा किंवा बदला. स्वयंचलित तपासकांना अडथळा येत असला तरी पृष्ठ सुरू आहे याची खात्री केल्यानंतरच `.lycheeignore` मध्ये नेमकी URL जोडा. अपवादाला अँकर जोडा, जेणेकरून त्याच होस्टवरील इतर पृष्ठांची तपासणी सुरू राहील.
- **नोटबुक वगळणे:** `.github/scripts/run_notebooks.py` अशी नमुना नोटबुक्स सूचीबद्ध करते जी सुरुवातीच्या नमुन्यांसाठी किंवा बाह्य डेटासेट्स अथवा पॅकेजेस आवश्यक असल्यामुळे विनामानवी देखरेखीखाली चालवता येत नाहीत. चालवलेल्या कोणत्याही नोटबुकमधील अपयशामुळे वैधता तपासणी अयशस्वी होते; पूर्वअट पूर्ण झाल्यावर ती वगळलेली नोंद काढा. त्यातील `LONG_RUNNING` तक्त्यात Gymnasium उपाय दिला आहे; त्याला प्रशिक्षणासाठी सुमारे ५ ते ७ मिनिटे लागतात, म्हणून प्रत्येक सेलसाठी अधिक वेळ द्या.

## कोड शैली आणि आशयविषयक परंपरा

- Python कोड PEP 8 नुसार लिहा; स्पष्ट नावे वापरा आणि गुंतागुंतीच्या टप्प्यांसाठी छोट्या टिप्पण्या द्या.
- अद्ययावत API वापरा: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` ऐवजी `append`, आणि `inplace=True`, `gymnasium` ऐवजी असाइनमेंट वापरा `gym`, तसेच यांसारखी काढून टाकलेली NumPy उपनावे वापरू नका `np.float` किंवा `np.int`.
- नोटबुक्स: आउटपुटमध्ये ट्रेसबॅक किंवा अवमूल्यनाच्या सूचना राहणार नाहीत यासाठी ते साफ करा किंवा पुन्हा कार्यान्वित करा. सेट करा `random_state` यादृच्छिक असलेल्या प्रत्येक गोष्टीसाठी, जेणेकरून परिणाम पुन्हा मिळवता येतील. गुपिते, टोकन्स किंवा वैयक्तिक पथ कधीही साठवू नका.
- लेखन: नवशिक्यांसाठी सोपे, स्वागतशील आणि प्रोत्साहन देणारे असावे. प्रत्येक संज्ञा पहिल्यांदा आल्यावर तिची व्याख्या द्या आणि कोड सोप्यापासून गुंतागुंतीकडे न्या.
- धड्याची रचना कायम ठेवा: README, नोटबुक, उपाय, असाइनमेंट आणि क्विझ. धड्यांचे क्रमांक, क्विझ ID, डेटासेटची नावे आणि लिंक्स स्थिर ठेवा. एखाद्या गोष्टीचे नाव बदलणे आवश्यक असल्यास, इंग्रजीतील प्रत्येक संदर्भ अद्ययावत करा.
- प्रवेशयोग्यता: अर्थपूर्ण alt मजकूर, वर्णनात्मक लिंक मजकूर (कधीही “येथे” नाही), आणि शीर्षकांची पातळी क्रमाने ठेवा.
- README मधील कोडचे तुकडे ते ज्या नोटबुक किंवा उपायाचे वर्णन करतात त्यातील कोडशी तंतोतंत जुळले पाहिजेत.

## अवलंबित्वे आणि सुरक्षा

- Python पॅकेजेस येथे आहेत `requirements.txt` (शिकणारे), `requirements-dev.txt` (देखभालकर्ते), आणि `requirements-onnx.txt` (पर्यायी ONNX Runtime स्मोक-टेस्ट अवलंबित्व). Flask धड्यात हे देखील आहे `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node पॅकेजेस येथे आहेत `package.json` (मूळ फोल्डरमध्ये, PDF निर्यातीसाठी: `marked`, `parse5`, जे धड्याचे HTML पार्स करते, जेणेकरून सक्रिय मजकूर काढता येईल, आणि `playwright-core`, जे स्थापित ब्राउझर नियंत्रित करते आणि काहीही डाउनलोड करत नाही) आणि `quiz-app/package.json`, या प्रत्येकासाठी `package-lock.json`आहे. लॉकफाइल्समध्ये सार्वजनिक रजिस्ट्री URLs वापरणे आवश्यक आहे.
- चालू आवृत्त्या रनटाइमवर PyPI, npm आणि प्रकल्पाच्या रिलीझ नोट्समध्ये तपासा. आठवणीतल्या आवृत्त्यांवर अवलंबून राहू नका; किमान आवृत्ती किंवा निश्चित आवृत्ती बदलताना स्रोत नोंदवा.
- एका वेळी एकच थीम अद्ययावत करा, वरील लागू कमांड्स चालवा आणि `npm audit` मध्ये उच्च आणि गंभीर निष्कर्ष नसल्याची खात्री करा.
- गुपिते, API की, टोकन्स किंवा खाजगी URLs कधीही कमिट करू नका.
- वर्कफ्लोजमध्ये `permissions: contents: read` वापरा, जोपर्यंत एखाद्या जॉबला अधिक संसाधने आवश्यक नसतात; आणि आवृत्तीची नोंद टिप्पणीत करून अॅक्शन्सना पूर्ण कमिट SHA ने निश्चित करा.
- Dependabot pip, npm, devcontainers, Docker आणि GitHub Actions साठी दर आठवड्याला गटबद्ध अद्यतने उघडते (`.github/dependabot.yml`). तपासण्या उत्तीर्ण झाल्या असतील आणि बदल किरकोळ किंवा पॅच अद्यतन असेल तेव्हाच Dependabot पुल रिक्वेस्ट मर्ज करा. मोठ्या अद्यतनांची नोंद देखभालकर्त्यासाठी करा.
- अविश्वसनीय फाइल्ससाठी Pickle सुरक्षित नाही. तुम्ही स्वतः प्रशिक्षित केलेली मॉडेल्सच लोड करा आणि वेब अॅप्स स्थानिक शिक्षण डेमो म्हणूनच ठेवा.

## पुल रिक्वेस्ट सूचना

- येथून ब्रँच तयार करा `main` उदाहरणार्थ, लहान नावासह `fix/regression-lesson-3-typo`. वर कधीही force-push करू नका `main` किंवा ब्रँच संरक्षण टाळू नका.
- शीर्षकाचे स्वरूप: `[Section] Brief description`, उदाहरणार्थ `[Regression] Fix typo in lesson 5`.
- प्रत्येक पुल रिक्वेस्ट लहान आणि एका थीमशी संबंधित ठेवा.
- वर्णनात काय आणि का बदलले ते सांगा. समस्यांना याचा वापर करून लिंक करा `Fixes #123`. ज्या योगदानकर्त्यांच्या कामावर तुम्ही आधार घेतला त्यांना श्रेय द्या.
- उघडण्यापूर्वी: वरील लागू कमांड्स चालवा, लिंक्स आणि प्रतिमा काम करतात याची तपासणी करा आणि कोणताही भाषांतर पथ बदललेला नाही याची खात्री करा.
- Microsoft Contributor License Agreement वर स्वाक्षरी करा आणि याचे पालन करा [आचारसंहिता](CODE_OF_CONDUCT.md).
- यातील बदलांसाठी `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` आणि `CONTRIBUTING.md` मानवी देखभालकर्त्याचा आढावा आवश्यक आहे.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
हा दस्तऐवज AI भाषांतर सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) चा वापर करून अनुवादित केला आहे. जरी आम्ही अचूकतेसाठी प्रयत्न करतो, तरी कृपया लक्षात घ्या की स्वयंचलित भाषांतरांमध्ये त्रुटी किंवा अचूकतेची कमतरता असू शकते. मूळ दस्तऐवज त्याच्या मूळ भाषेत अधिकृत स्रोत मानला पाहिजे. महत्त्वाची माहिती असल्यास, व्यावसायिक मानवी भाषांतराची शिफारस केली जाते. या भाषांतराच्या वापरामुळे उद्भवणाऱ्या कोणत्याही गैरसमज किंवा चुकीच्या अर्थलावणीसाठी आम्ही जबाबदार नाही.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->