# AGENTS.md

में काम करने वाले कोडिंग एजेंटों के लिए निर्देश **Machine Learning for Beginners**. मानवीय परिचय के लिए पढ़ें [README.md](README.md). लोगों के लिए नियम यहाँ हैं [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) और [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## अनुवादित फ़ाइलों को न छुएँ

`translations/`, `translated_images/` और किसी भी नेस्टेड फ़ोल्डर जिसका नाम `translations` या `translated_images` Co-op Translator द्वारा अपने-आप जनरेट किए जाते हैं।

- इन पथों की फ़ाइलों को कभी संपादित, लिंट, निष्पादित, सत्यापित, लिंक-जाँच, नाम-परिवर्तित, स्थानांतरित या हटाएँ नहीं।
- सामग्री का हाथ से अनुवाद कभी न करें। केवल अंग्रेज़ी स्रोत संपादित करें; अनुवाद पाइपलाइन उसे संसाधित करेगी।
- अपने द्वारा जोड़ी गई हर स्क्रिप्ट, खोज, वर्कफ़्लो पथ फ़िल्टर और रिपोर्ट से इन पथों को बाहर रखें।
- हाथ से अनुवादित फ़ाइलों में बदलाव करने वाले पुल अनुरोध से उन बदलावों को हटाने के लिए कहें।
- यह नियम ऐप्लिकेशन द्वारा इस्तेमाल किए जाने वाले नेस्टेड फ़ोल्डरों पर भी लागू होता है, जिनमें `quiz-app/src/assets/translations/`भी शामिल हैं। इन फ़ोल्डरों की फ़ाइलें पढ़ने वाली कमांड की जाँच या निष्पादन न करें; इन्हें अनुपलब्ध मानें और बताएँ कि इससे अनुरोधित जाँच क्यों नहीं हो सकी।

## प्रोजेक्ट का परिचय

शुरुआती लोगों के लिए 12 सप्ताह का मुफ़्त, 26-पाठों वाला क्लासिक मशीन लर्निंग कोर्स। हर पाठ में दुनिया भर की संस्कृतियों का वास्तविक डेटा इस्तेमाल होता है, इसलिए "दुनिया भर की यात्रा" वाली थीम, पाठों का क्रम और दोस्ताना लहजा बनाए रखें।

| फ़ोल्डर | विषय |
| --- | --- |
| `1-Introduction/` | ML की बुनियादी बातें, इतिहास, निष्पक्षता, तकनीकें |
| `2-Regression/` | Python और R के साथ रिग्रेशन |
| `3-Web-App/` | पिकल किए गए मॉडल को सर्व करने वाला Flask ऐप |
| `4-Classification/` | क्लासिफ़ायर, साथ ही `4-Applied/` |
| `5-Clustering/` | क्लस्टरिंग |
| `6-NLP/` | प्राकृतिक भाषा संसाधन |
| `7-TimeSeries/` | ARIMA और SVR के साथ पूर्वानुमान |
| `8-Reinforcement/` | Q-learning और Gymnasium |
| `9-Real-World/` | अनुप्रयोग और ज़िम्मेदार AI |
| `quiz-app/` | Vue 3 और Vite क्विज़ ऐप (52 क्विज़) |
| `index.html` | Docsify साइट (बिल्ड चरण नहीं) |

एक पाठ फ़ोल्डर में आम तौर पर `README.md`, `notebook.ipynb`, `solution/` (Python नोटबुक और `solution/R/*.rmd`), `assignment.md` और `images/`. scikit-learn को मुख्य लाइब्रेरी बनाए रखें। डीप लर्निंग यहाँ नहीं, बल्कि AI-for-Beginners में शामिल है।

## सेटअप कमांड

केवल अंग्रेज़ी स्रोत चेक आउट करें (sparse checkout, क्लोन करने के बाद एक बार चलाएँ):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python परिवेश (Python 3.11 या नया):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R परिवेश (खोलें `.rmd` फ़ाइलें RStudio या VS Code में):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

क्विज़ ऐप (Node.js 22.12 या नया). अनुवाद अपवर्जन के अंतर्गत, ऐप शुरू न करें और क्विज़ टेस्ट न चलाएँ/बिल्ड: ये नेस्टेड `quiz-app/src/assets/translations/` फ़ोल्डर लोड करते हैं। CI निर्भरताएँ इंस्टॉल करता है और केवल गैर-अनुवाद स्रोत फ़ाइलों पर लिंट चलाता है।

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify साइट:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF निर्यात (Node.js 22 या नया, साथ में Google Chrome या Microsoft Edge). `export-pdf.mjs` में सूचीबद्ध पाठों को `docs/_sidebar.md` में बदलता है `pdf/readme.pdf`. यह कभी भी अनुवाद फ़ोल्डरों को पढ़ता, लिंक करता या अनुरोध नहीं करता, और ब्राउज़र केवल स्थानीय अंग्रेज़ी छवियाँ लोड कर सकता है। पाठ का HTML पार्स करके स्क्रिप्ट और अन्य सक्रिय सामग्री हटाई जाती है, और पृष्ठ JavaScript अक्षम होने पर रेंडर होता है। सेट करें `PDF_BROWSER_PATH` किसी अन्य Chromium-आधारित ब्राउज़र का इस्तेमाल करने के लिए। `pdf/readme.pdf` प्रकाशित प्रति है, इसलिए असंबंधित बदलावों के साथ फिर से जनरेट किया गया PDF कमिट न करें।

```bash
npm ci
npm run convert
```

Codespaces और dev कंटेनर: रिपॉज़िटरी को Codespace में खोलें। `.devcontainer/` Python और Node उपलब्ध कराता है। शुरू होने पर ऊपर दिए गए Python कमांड एक बार चलाएँ।

## बिल्ड और टेस्ट कमांड

समाप्त करने से पहले अपने बदलाव के अनुसार कमांड चलाएँ। CI भी वही कमांड इस्तेमाल करता है।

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

- **R पाठ:** से पैकेज इंस्टॉल करें `r-packages.txt` के साथ `pak`, फिर इनमें से एक को रेंडर करें `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **लिंक:** `lychee` अंग्रेज़ी Markdown की जाँच करता है। `.github/workflows/validate-content.yml` में मौजूद वर्कफ़्लो सटीक आर्ग्युमेंट और अपवर्जन दिखाता है। टूटे हुए लिंक ठीक करें या बदलें। `.lycheeignore` में सटीक URL तभी जोड़ें, जब पुष्टि कर लें कि पृष्ठ सक्रिय है, लेकिन स्वचालित जाँचकर्ताओं को रोकता है। अपवाद को किसी एंकर से जोड़ें, ताकि उसी होस्ट के अन्य पृष्ठों की जाँच होती रहे।
- **नोटबुक स्किप:** `.github/scripts/run_notebooks.py` ऐसे नमूने सूचीबद्ध करता है जिन्हें शुरुआती उदाहरण होने या बाहरी डेटासेट अथवा पैकेजों की आवश्यकता के कारण बिना निगरानी नहीं चलाया जा सकता। निष्पादित नोटबुक के हर ब्लॉक में विफलता सत्यापन रोक देती है; पूर्वापेक्षा पूरी होने पर स्किप हटा दें। इसकी `LONG_RUNNING` तालिका में Gymnasium समाधान के लिए प्रति सेल अधिक समय-सीमा दी गई है; इसे ट्रेन होने में लगभग 5 से 7 मिनट लगते हैं।

## कोड शैली और सामग्री संबंधी परंपराएँ

- Python को PEP 8 के अनुसार लिखें, स्पष्ट नाम रखें और पेचीदा चरणों के लिए छोटी टिप्पणियाँ जोड़ें।
- नए API इस्तेमाल करें: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` के बजाय `append`, असाइनमेंट के बजाय `inplace=True`, `gymnasium` के बजाय `gym`, और हटाए गए NumPy उपनाम जैसे `np.float` या `np.int`.
- नोटबुक: आउटपुट साफ़ करें या फिर से निष्पादित करें, ताकि उनमें कोई ट्रेसबैक या डेप्रिकेशन चेतावनी न हो। सेट करें `random_state` यादृच्छिक चीज़ों के लिए, ताकि परिणाम दोहराए जा सकें। सीक्रेट, टोकन या निजी पथ कभी संग्रहीत न करें।
- लेखन: शुरुआती लोगों के अनुकूल, स्वागतपूर्ण और प्रोत्साहित करने वाला हो। हर शब्द पहली बार आने पर उसकी परिभाषा दें और कोड को सरल से जटिल की ओर बढ़ाएँ।
- पाठ की संरचना बनाए रखें: README, नोटबुक, समाधान, असाइनमेंट और क्विज़। पाठ संख्या, क्विज़ ID, डेटासेट नाम और लिंक स्थिर रखें। किसी चीज़ का नाम बदलना ज़रूरी हो, तो अंग्रेज़ी में उसके हर संदर्भ को अपडेट करें।
- सुगम्यता: अर्थपूर्ण alt टेक्स्ट, वर्णनात्मक लिंक टेक्स्ट (कभी भी "यहाँ" नहीं), और शीर्षक स्तर क्रम में रखें।
- README के कोड स्निपेट उन नोटबुक या समाधान कोड जैसे ही रखें जिनका वे वर्णन करते हैं।

## निर्भरताएँ और सुरक्षा

- Python पैकेज यहाँ हैं `requirements.txt` (शिक्षार्थियों), `requirements-dev.txt` (रखरखावकर्ताओं)के लिए, और `requirements-onnx.txt` (वैकल्पिक ONNX Runtime स्मोक-टेस्ट निर्भरता)की। Flask पाठ में यह भी है `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node पैकेज यहाँ हैं `package.json` (रूट में, PDF निर्यात के लिए: `marked`, `parse5`, जो पाठ के HTML को पार्स करता है ताकि सक्रिय सामग्री हटाई जा सके, और `playwright-core`, जो इंस्टॉल किए गए ब्राउज़र को नियंत्रित करता है और कुछ भी डाउनलोड नहीं करता) और `quiz-app/package.json`, जिनमें से हर एक के लिए `package-lock.json`होना चाहिए। लॉकफ़ाइलों में सार्वजनिक रजिस्ट्री URL इस्तेमाल होने चाहिए।
- रन टाइम पर PyPI, npm और प्रोजेक्ट के रिलीज़ नोट्स में मौजूदा संस्करण देखें। याद किए हुए संस्करणों पर भरोसा न करें, और किसी न्यूनतम संस्करण या पिन को बदलते समय स्रोत दर्ज करें।
- एक बार में एक थीम अपडेट करें, ऊपर दिए गए संबंधित कमांड चलाएँ, और `npm audit` को उच्च और गंभीर निष्कर्षों से मुक्त रखें।
- सीक्रेट, API कुंजियाँ, टोकन या निजी URL कभी कमिट न करें।
- वर्कफ़्लो इस्तेमाल करते हैं `permissions: contents: read` जब तक किसी जॉब को अधिक की ज़रूरत न हो, और एक टिप्पणी में संस्करण लिखकर कार्रवाइयों को पूरे कमिट SHA पर पिन करें।
- Dependabot, pip, npm, devcontainers, Docker और GitHub Actions के लिए हर हफ़्ते समूहित अपडेट खोलता है (`.github/dependabot.yml`). Dependabot पुल अनुरोध केवल तभी मर्ज करें जब जाँचें पास हों और बदलाव माइनर या पैच अपडेट हो। मेजर अपडेट की सूचना रखरखावकर्ता को दें।
- अविश्वसनीय फ़ाइलों के लिए Pickle सुरक्षित नहीं है। केवल अपने प्रशिक्षित मॉडल लोड करें, और वेब ऐप को स्थानीय शिक्षण डेमो के रूप में ही रखें।

## पुल अनुरोध के निर्देश

- से ब्रांच बनाएँ `main` जैसे छोटे नाम के साथ `fix/regression-lesson-3-typo`पर कभी फ़ोर्स-पुश न करें `main` या ब्रांच सुरक्षा को दरकिनार न करें।
- शीर्षक का प्रारूप: `[Section] Brief description`, उदाहरण के लिए `[Regression] Fix typo in lesson 5`.
- हर पुल अनुरोध छोटा और एक ही थीम पर केंद्रित रखें।
- विवरण में बताएँ कि क्या और क्यों बदला। इश्यू को इससे लिंक करें `Fixes #123`. जिन योगदानकर्ताओं के काम पर आपका काम आधारित है, उन्हें श्रेय दें।
- खोलने से पहले: ऊपर दिए गए प्रासंगिक कमांड चलाएँ, जाँचें कि लिंक और छवियाँ काम करती हैं, और पुष्टि करें कि कोई अनुवाद पथ नहीं बदला।
- Microsoft Contributor License Agreement पर हस्ताक्षर करें और [आचार संहिता](CODE_OF_CONDUCT.md).
- में बदलावों के लिए `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` और `CONTRIBUTING.md` की समीक्षा मानव रखरखावकर्ता द्वारा की जानी आवश्यक है।

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->