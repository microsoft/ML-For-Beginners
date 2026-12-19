# AGENTS.md

मा काम गर्ने कोडिङ एजेन्टहरूका लागि निर्देशनहरू **Machine Learning for Beginners**. मानवका लागि परिचय पढ्न [README.md](README.md)मानिसहरूका लागि नियमहरू [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) र [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## अनुवाद गरिएका फाइलहरू नछुनुहोस्

`translations/`, `translated_images/` र नाम भएका कुनै पनि भित्री फोल्डरहरू `translations` वा `translated_images` Co-op Translator ले स्वचालित रूपमा तयार गर्छ।

- यी मार्गहरूमा रहेका फाइलहरू कहिल्यै सम्पादन, लिन्ट, कार्यान्वयन, प्रमाणीकरण, लिङ्क-जाँच, नाम परिवर्तन, स्थानान्तरण वा मेटाउनु हुँदैन।
- सामग्रीको आफैँ अनुवाद नगर्नुहोस्। अंग्रेजी स्रोत मात्र सम्पादन गर्नुहोस्; अनुवाद प्रक्रियाले त्यसलाई समेट्छ।
- तपाईंले थप्ने हरेक स्क्रिप्ट, खोज, कार्यप्रवाह मार्ग फिल्टर र रिपोर्टबाट यी मार्गहरू बाहिर राख्नुहोस्।
- अनुवाद गरिएका फाइलहरू आफैँ सम्पादन गरिएको पुल अनुरोधमा ती फाइलहरू हटाउन अनुरोध गर्नुपर्छ।
- यो नियम अनुप्रयोगहरूले प्रयोग गर्ने भित्री फोल्डरहरूमा पनि लागू हुन्छ, जसमा `quiz-app/src/assets/translations/`समेत पर्छन्। यी फोल्डरका फाइलहरू पढ्ने आदेशहरू नहेर्नुहोस् वा नचलाउनुहोस्; तिनलाई उपलब्ध नभएको ठान्नुहोस् र यसले अनुरोध गरिएको जाँच गर्न रोक लगाएमा त्यसबारे जानकारी दिनुहोस्।

## परियोजनाको परिचय

सुरुआतीहरूका लागि १२ हप्ताको, २६ पाठ भएको निःशुल्क परम्परागत मेसिन लर्निङ पाठ्यक्रम। प्रत्येक पाठमा संसारभरका संस्कृतिहरूका वास्तविक डेटा प्रयोग गरिन्छ, त्यसैले “संसार घुम्ने” विषयवस्तु, पाठहरूको क्रम र मैत्रीपूर्ण शैली कायम राख्नुहोस्।

| फोल्डर | विषय |
| --- | --- |
| `1-Introduction/` | मेसिन लर्निङका आधारभूत कुरा, इतिहास, निष्पक्षता, प्रविधिहरू |
| `2-Regression/` | Python र R प्रयोग गरी रिग्रेसन |
| `3-Web-App/` | पिकल गरिएको मोडेल सेवा गर्ने Flask एप |
| `4-Classification/` | वर्गीकरणकर्ताहरू, साथै `4-Applied/` |
| `5-Clustering/` | क्लस्टरिङ |
| `6-NLP/` | प्राकृतिक भाषा प्रशोधन |
| `7-TimeSeries/` | ARIMA र SVR प्रयोग गरी पूर्वानुमान |
| `8-Reinforcement/` | Q-learning र Gymnasium |
| `9-Real-World/` | अनुप्रयोगहरू र जिम्मेवार AI |
| `quiz-app/` | Vue 3 र Vite क्विज एप (५२ वटा क्विज) |
| `index.html` | Docsify साइट (बिल्ड चरण आवश्यक छैन) |

पाठको फोल्डरमा सामान्यतया यी हुन्छन् `README.md`, `notebook.ipynb`, `solution/` (Python नोटबुक र `solution/R/*.rmd`), `assignment.md` र `images/`. scikit-learn लाई मुख्य लाइब्रेरीका रूपमा कायम राख्नुहोस्। Deep learning यहाँ होइन, AI-for-Beginners मा पर्छ।

## सेटअप आदेशहरू

अंग्रेजी स्रोत मात्र चेकआउट गर्नुहोस् (sparse checkout, क्लोन गरेपछि एकपटक चलाउनुहोस्):

```bash
git sparse-checkout set --no-cone '/*' '!translations/' '!translated_images/'
```

Python वातावरण (Python 3.11 वा नयाँ):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m ipykernel install --user --name python3
jupyter lab
```

R वातावरण (खोल्नुहोस् `.rmd` RStudio वा VS Code मा रहेका फाइलहरू):

```r
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

क्विज एप (Node.js 22.12 वा नयाँ). अनुवादसम्बन्धी निषेधका कारण एप सुरु नगर्नुहोस् वा क्विज परीक्षणहरू/बिल्ड चलाउनुहोस्: तिनले भित्री `quiz-app/src/assets/translations/` फोल्डर लोड गर्छन्। CI ले निर्भरता स्थापना गर्छ र अनुवादबाहेकका स्रोत फाइल मात्र लिन्ट गर्छ।

```bash
cd quiz-app
npm ci
npm run lint -- --ignore-pattern '**/translations/**' --ignore-pattern '**/translated_images/**'
```

Docsify साइट:

```bash
npx docsify-cli serve              # http://localhost:3000
```

PDF निर्यात (Node.js 22 वा नयाँ, साथै Google Chrome वा Microsoft Edge). `export-pdf.mjs` मा सूचीबद्ध पाठहरूलाई `docs/_sidebar.md` मा रूपान्तरण गर्छ `pdf/readme.pdf`. यसले कहिल्यै अनुवाद फोल्डरहरू पढ्दैन, लिङ्क गर्दैन वा अनुरोध गर्दैन, र ब्राउजरले स्थानीय अंग्रेजी तस्बिरहरू मात्र लोड गर्न सक्छ। पाठको HTML पार्स गरी स्क्रिप्ट तथा अन्य सक्रिय सामग्री हटाइन्छ, अनि JavaScript निष्क्रिय राखेर पृष्ठ देखाइन्छ। सेट गर्नुहोस् `PDF_BROWSER_PATH` अर्को Chromium-आधारित ब्राउजर प्रयोग गर्न। `pdf/readme.pdf` प्रकाशित प्रति हो, त्यसैले असम्बन्धित परिवर्तनसहित पुनःनिर्मित PDF कमिट नगर्नुहोस्।

```bash
npm ci
npm run convert
```

Codespaces र dev containers: भण्डारलाई Codespace मा खोल्नुहोस्। `.devcontainer/` ले Python र Node उपलब्ध गराउँछ। सुरु भएपछि माथिका Python आदेशहरू चलाउनुहोस्।

## बिल्ड तथा परीक्षण आदेशहरू

काम सक्नुअघि आफ्नो परिवर्तनसँग मिल्ने आदेशहरू चलाउनुहोस्। CI ले पनि उही आदेशहरू प्रयोग गर्छ।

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

- **R पाठहरू:** बाट प्याकेजहरू स्थापना गर्नुहोस् `r-packages.txt` प्रयोग गरेर `pak`, त्यसपछि एउटा रेन्डर गर्नुहोस् `Rscript -e 'rmarkdown::render("path/to/file.Rmd")'`.
- **लिङ्कहरू:** `lychee` ले अंग्रेजी Markdown जाँच गर्छ। `.github/workflows/validate-content.yml` मा रहेको कार्यप्रवाहले ठ्याक्कै प्रयोग गरिने आर्गुमेन्ट र बहिष्करणहरू देखाउँछ। काम नगर्ने लिङ्कहरू ठीक गर्नुहोस् वा बदल्नुहोस्। `.lycheeignore` पृष्ठ उपलब्ध छ तर स्वचालित जाँचकर्ताहरूलाई रोक्छ भन्ने पुष्टि गरेपछि मात्र त्यसमा ठ्याक्कै URL थप्नुहोस्। प्रत्येक अपवादलाई एङ्कर गर्नुहोस्, ताकि उही होस्टका अन्य पृष्ठहरू अझै जाँचिऊन्।
- **नोटबुक छुटहरू:** `.github/scripts/run_notebooks.py` नमुना सूचीबद्ध गर्छ, जुन प्रारम्भिक उदाहरण भएकाले वा बाह्य डेटासेट अथवा प्याकेज आवश्यक पर्ने भएकाले स्वतः चलाउन सकिँदैन। चलाइएका नोटबुकका सबै ब्लकमा भएका असफलताले प्रमाणीकरण असफल बनाउँछन्; पूर्वसर्त पूरा भएपछि छुट हटाउनुहोस्। यसको `LONG_RUNNING` तालिकामा Gymnasium को समाधान दिइएको छ, जसलाई तालिम दिन करिब ५ देखि ७ मिनेट लाग्छ; प्रत्येक सेलका लागि लामो टाइमआउट राख्नुहोस्।

## कोड शैली र सामग्रीका परम्पराहरू

- Python कोड PEP 8 अनुरूप लेख्नुहोस्, स्पष्ट नाम राख्नुहोस् र जटिल चरणहरूका लागि छोटा टिप्पणी थप्नुहोस्।
- हालका API प्रयोग गर्नुहोस्: `OneHotEncoder(sparse_output=...)`, `get_feature_names_out`, `ConfusionMatrixDisplay`, `pd.concat` को सट्टा `append`, `inplace=True`, `gymnasium` को सट्टा असाइनमेन्ट, `gym`को सट्टा, र `np.float` वा जस्ता हटाइएका NumPy उपनामहरू प्रयोग नगर्नुहोस् `np.int`.
- नोटबुक: आउटपुट खाली गर्नुहोस् वा पुनःकार्यान्वयन गर्नुहोस्, ताकि कुनै पनि आउटपुटमा traceback वा पदावनति चेतावनी नहोस्। सेट गर्नुहोस् `random_state` अनियमित हुने कुनै पनि कुराका लागि, ताकि नतिजा दोहोर्याउन सकियोस्। गोप्य जानकारी, टोकन वा व्यक्तिगत मार्गहरू कहिल्यै नराख्नुहोस्।
- लेखन: सुरुआतीका लागि बुझ्न सजिलो, स्वागतपूर्ण र उत्साहवर्धक। प्रत्येक शब्द पहिलोपटक आउँदा त्यसको अर्थ खुलाउनुहोस्, र कोडलाई सरलबाट जटिलतर्फ विस्तार गर्नुहोस्।
- पाठको संरचना कायम राख्नुहोस्: README, नोटबुक, समाधान, असाइनमेन्ट र क्विजहरू। पाठ नम्बर, क्विज ID, डेटासेटका नाम र लिङ्क स्थिर राख्नुहोस्। कुनै कुरा नाम परिवर्तन गर्नैपरे, अंग्रेजीका सबै सन्दर्भ अद्यावधिक गर्नुहोस्।
- पहुँचयोग्यता: अर्थपूर्ण वैकल्पिक पाठ, वर्णनात्मक लिङ्क पाठ (“यहाँ” कहिल्यै होइन)र शीर्षक तहहरू क्रमअनुसार।
- README का कोडका अंशहरू तिनले वर्णन गर्ने नोटबुक वा समाधानको कोडसँग ठ्याक्कै उस्तै राख्नुहोस्।

## निर्भरता र सुरक्षा

- Python प्याकेजहरू यहाँ राखिएका छन् `requirements.txt` (सिक्नेहरू), `requirements-dev.txt` (संरक्षकहरू), र `requirements-onnx.txt` (वैकल्पिक ONNX Runtime धुवाँ-परीक्षण निर्भरता)। Flask पाठमा यो पनि छ `3-Web-App/1-Web-App/solution/web-app/requirements.txt`.
- Node प्याकेजहरू यहाँ राखिएका छन् `package.json` (मूल फोल्डरमा, PDF निर्यातका लागि: `marked`, `parse5`, जसले सक्रिय सामग्री हटाउन पाठको HTML पार्स गर्छ, र `playwright-core`, जसले स्थापित ब्राउजर चलाउँछ र कुनै पनि कुरा डाउनलोड गर्दैन) र `quiz-app/package.json`, प्रत्येकमा `package-lock.json`हुन्छ। लकफाइलहरूले सार्वजनिक रजिस्ट्रीका URL प्रयोग गर्नुपर्छ।
- चलाउने समयमा PyPI, npm र परियोजनाका प्रकाशन नोटबाट हालका संस्करणहरू हेर्नुहोस्। सम्झनामा भर परेर संस्करण नछान्नुहोस्, र न्यूनतम संस्करण वा निश्चित संस्करण परिवर्तन गर्दा स्रोत उल्लेख गर्नुहोस्।
- एकपटकमा एउटा मात्र विषयगत निर्भरता अद्यावधिक गर्नुहोस्, माथिका मिल्दो आदेश चलाउनुहोस्, र `npm audit` मा उच्च र गम्भीर स्तरका समस्याहरू नहोस्।
- गोप्य जानकारी, API कुञ्जी, टोकन वा निजी URL कहिल्यै कमिट नगर्नुहोस्।
- कार्यप्रवाहहरूले `permissions: contents: read` प्रयोग गर्छन्, तर कुनै कामलाई थप आवश्यक नभएसम्म; कार्यहरूलाई पूर्ण कमिट SHA मा पिन गर्नुहोस् र टिप्पणीमा संस्करण लेख्नुहोस्।
- Dependabot ले pip, npm, devcontainers, Docker र GitHub Actions का लागि समूहगत साप्ताहिक अद्यावधिकहरू खोल्छ (`.github/dependabot.yml`). जाँचहरू पास भएको र परिवर्तन सानो वा प्याच अद्यावधिक भएको अवस्थामा मात्र Dependabot पुल अनुरोध मर्ज गर्नुहोस्। ठूलो अद्यावधिक भए संरक्षकलाई जानकारी दिनुहोस्।
- अविश्वसनीय फाइलका लागि Pickle सुरक्षित हुँदैन। आफूले तालिम दिएका मोडेल मात्र लोड गर्नुहोस्, र वेब एपहरूलाई स्थानीय सिकाइ प्रदर्शनका रूपमा मात्र राख्नुहोस्।

## पुल अनुरोधसम्बन्धी निर्देशनहरू

- बाट शाखा बनाउनुहोस् `main` जस्तो छोटो नाम राख्नुहोस् `fix/regression-lesson-3-typo`मा कहिल्यै force-push नगर्नुहोस् `main` वा शाखा सुरक्षा छल्न खोज्नुहोस्।
- शीर्षकको ढाँचा: `[Section] Brief description`, उदाहरणका लागि `[Regression] Fix typo in lesson 5`.
- प्रत्येक पुल अनुरोध सानो र एउटै विषयमा केन्द्रित राख्नुहोस्।
- विवरणमा के परिवर्तन भयो र किन भयो भन्नुहोस्। मुद्दाहरूलाई यसरी लिङ्क गर्नुहोस् `Fixes #123`. तपाईंले आधार लिएको कामका योगदानकर्तालाई श्रेय दिनुहोस्।
- खोल्नुअघि: माथिका सम्बन्धित आदेश चलाउनुहोस्, लिङ्क र तस्बिरले काम गर्छन् कि जाँच्नुहोस्, र कुनै अनुवाद मार्ग परिवर्तन भएको छैन भनी पुष्टि गर्नुहोस्।
- Microsoft Contributor License Agreement मा हस्ताक्षर गर्नुहोस् र [आचारसंहिता](CODE_OF_CONDUCT.md).
- मा भएका परिवर्तनहरू `.github/`, `AGENTS.md`, `LICENSE`, `SECURITY.md` र `CONTRIBUTING.md` का लागि मानव संरक्षकको समीक्षा आवश्यक छ।

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
यो दस्तावेज़ AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) प्रयोग गरेर अनुवाद गरिएको हो। हामी सही हुन प्रयास गर्छौं, तर कृपया जानकार हुनुस् कि स्वचालित अनुवादमा त्रुटिहरू वा अशुद्धताहरू हुन सक्छन्। मूल दस्तावेज़ यसको मूल भाषामा आधिकारिक स्रोत मानिनुपर्छ। महत्वपूर्ण जानकारीका लागि व्यावसायिक मानव अनुवाद सिफारिस गरिन्छ। यस अनुवादको प्रयोगबाट उत्पन्न कुनै पनि गलत बुझाइ वा त्रुटिको लागि हामी जिम्मेवार छैनौं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->