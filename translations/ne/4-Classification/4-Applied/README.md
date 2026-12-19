# खाना सिफारिस गर्ने वेब एप बनाउनुहोस्

यस पाठमा, तपाईंले अघिल्ला पाठहरूमा सिकेका केही प्रविधिहरू र यस श्रृंखलाभरि प्रयोग गरिएको स्वादिष्ट परिकारहरूको डेटासेट प्रयोग गरेर वर्गीकरण मोडेल बनाउनुहुनेछ। साथै, Onnx को वेब रनटाइम प्रयोग गरेर सुरक्षित गरिएको मोडेल चलाउने एउटा सानो वेब एप बनाउनुहुनेछ।

मेसिन लर्निङका सबैभन्दा उपयोगी व्यावहारिक प्रयोगमध्ये एउटा सिफारिस प्रणाली बनाउनु हो, र तपाईं आज त्यस दिशामा पहिलो कदम चाल्न सक्नुहुन्छ!

[![यो वेब एप प्रस्तुत गर्दै](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 भिडियो हेर्न माथिको तस्बिरमा क्लिक गर्नुहोस्: Jen Looper वर्गीकृत खाना डेटाको प्रयोग गरेर वेब एप बनाउँदै

## [पाठअघिको प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/25)

यस पाठमा तपाईंले सिक्नुहुनेछ:

- मोडेल कसरी बनाउने र त्यसलाई Onnx मोडेलका रूपमा कसरी सुरक्षित गर्ने
- मोडेल निरीक्षण गर्न Netron कसरी प्रयोग गर्ने
- अनुमानका लागि वेब एपमा आफ्नो मोडेल कसरी प्रयोग गर्ने

## आफ्नो मोडेल बनाउनुहोस्

व्यवसायिक प्रणालीहरूका लागि यी प्रविधिहरूको उपयोग गर्न अनुप्रयुक्त ML प्रणालीहरू बनाउनु महत्त्वपूर्ण पक्ष हो। तपाईं आफ्ना वेब एप्लिकेसनहरूभित्र मोडेलहरू प्रयोग गर्न सक्नुहुन्छ (र आवश्यक परे अफलाइन सन्दर्भमा पनि तिनलाई प्रयोग गर्न सक्नुहुन्छ) Onnx प्रयोग गरेर।

एउटा [अघिल्लो पाठमा](../../3-Web-App/1-Web-App/README.md)तपाईंले UFO देखिएका घटनाहरूबारे Regression मोडेल बनाउनुभयो, त्यसलाई "pickle" गर्नुभयो र Flask एपमा प्रयोग गर्नुभयो। यो संरचना जान्नु निकै उपयोगी भए पनि, यो पूर्ण-स्ट्याक Python एप हो, र तपाईंको आवश्यकतामा JavaScript एप्लिकेसनको प्रयोग पनि पर्न सक्छ। 

यस पाठमा, तपाईं अनुमानका लागि JavaScript मा आधारित आधारभूत प्रणाली बनाउन सक्नुहुन्छ। तर, त्यसअघि तपाईंले मोडेललाई तालिम दिनु र Onnx सँग प्रयोग गर्न मिल्ने गरी रूपान्तरण गर्नु आवश्यक छ।

## अभ्यास - वर्गीकरण मोडेललाई तालिम दिनुहोस्

पहिले, हामीले प्रयोग गरेको सफा गरिएको परिकारहरूको डेटासेट प्रयोग गरेर वर्गीकरण मोडेललाई तालिम दिनुहोस्। 

1. उपयोगी लाइब्रेरीहरू आयात गरेर सुरु गर्नुहोस्:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    तपाईंलाई '[skl2onnx](https://onnx.ai/sklearn-onnx/)' चाहिन्छ, जसले तपाईंको Scikit-learn मोडेललाई Onnx ढाँचामा रूपान्तरण गर्न मद्दत गर्छ।

1. त्यसपछि, अघिल्ला पाठहरूमा गरेजस्तै CSV फाइल पढेर आफ्नो डेटासँग काम गर्नुहोस् `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. पहिला दुईवटा अनावश्यक स्तम्भ हटाउनुहोस् र बाँकी डेटालाई 'X' का रूपमा सुरक्षित गर्नुहोस्:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. लेबलहरूलाई 'y' का रूपमा सुरक्षित गर्नुहोस्:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### तालिम प्रक्रिया सुरु गर्नुहोस्

हामी राम्रो शुद्धता भएको 'SVC' लाइब्रेरी प्रयोग गर्नेछौँ।

1. Scikit-learn बाट उपयुक्त लाइब्रेरीहरू आयात गर्नुहोस्:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. वर्ग अनुपात कायम राख्दै तालिम र परीक्षण सेट छुट्याउनुहोस्, त्यसपछि तालिम सेटलाई मात्र सन्तुलित बनाउनुहोस्:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    विभाजन गर्नुअघि SMOTE लागू गर्दा जानकारी चुहिन सक्छ र मूल्याङ्कनका अङ्क कृत्रिम रूपमा बढ्न सक्छन्। परीक्षण सेटलाई अपरिवर्तित राख्नुहोस्: त्यसमा प्राकृतिक वर्ग वितरण भएका मूल रेसिपीहरू मात्र हुनुपर्छ।

1. अघिल्लो पाठमा गरेजस्तै SVC वर्गीकरण मोडेल बनाउनुहोस्:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. अब, आफ्नो मोडेललाई परीक्षण गर्नुहोस्, र यसलाई कल गर्नुहोस् `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. मोडेलको गुणस्तर जाँच्न वर्गीकरण रिपोर्ट छाप्नुहोस्:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    मूल परीक्षण रेसिपीहरूमा आएको एउटा नमुना रिपोर्ट यहाँ छ (लाइब्रेरीका संस्करणअनुसार नतिजा फरक हुन सक्छ):

    ```output
                    precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

### आफ्नो मोडेललाई Onnx मा रूपान्तरण गर्नुहोस्

सही Tensor सङ्ख्या प्रयोग गरेर रूपान्तरण गर्न नबिर्सनुहोस्। यो डेटासेटमा 380 वटा सामग्री सूचीबद्ध छन्, त्यसैले तपाईंले त्यो सङ्ख्या यहाँ उल्लेख गर्नुपर्छ `FloatTensorType`:

1. 380 को Tensor सङ्ख्या प्रयोग गरेर रूपान्तरण गर्नुहोस्।

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onx बनाउनुहोस् र फाइलका रूपमा सुरक्षित गर्नुहोस् **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > ध्यान दिनुहोस्, तपाईं [विकल्पहरू](https://onnx.ai/sklearn-onnx/parameterized.html) आफ्नो रूपान्तरण स्क्रिप्टमा पास गर्न सक्नुहुन्छ। यस अवस्थामा, हामीले 'nocl' लाई True र 'zipmap' लाई False राखेका छौँ। यो वर्गीकरण मोडेल भएकाले, शब्दकोशहरूको सूची बनाउने ZipMap हटाउने विकल्प तपाईंसँग छ (आवश्यक छैन). `nocl` यसले मोडेलमा वर्गसम्बन्धी जानकारी समावेश भएको जनाउँछ। यसलाई 'True' मा राखेर आफ्नो मोडेलको आकार घटाउनुहोस् `nocl` मा 'True' राखेर। 

अब पूरा नोटबुक चलाउँदा Onnx मोडेल बनेर यो फोल्डरमा सुरक्षित हुनेछ।

## आफ्नो मोडेल हेर्नुहोस्

Visual Studio Code मा Onnx मोडेलहरू सजिलै देखिँदैनन्, तर धेरै अनुसन्धानकर्ताहरूले मोडेल ठीकसँग बनेको छ कि छैन भनी दृश्य रूपमा जाँच्न प्रयोग गर्ने एउटा निकै राम्रो नि:शुल्क सफ्टवेयर छ। डाउनलोड गर्नुहोस् [Netron](https://github.com/lutzroeder/Netron) र आफ्नो model.onnx फाइल खोल्नुहोस्। तपाईंले आफ्नो साधारण मोडेललाई 380 इनपुट र सूचीबद्ध वर्गीकरणकर्तासहित दृश्य रूपमा हेर्न सक्नुहुन्छ:

![Netron को दृश्य](../../../../translated_images/ne/netron.a05f39410211915e.webp)

आफ्ना मोडेलहरू हेर्न Netron एउटा उपयोगी उपकरण हो।

अब तपाईं यो सुन्दर मोडेललाई वेब एपमा प्रयोग गर्न तयार हुनुहुन्छ। एउटा यस्तो एप बनाऔँ, जुन फ्रिजभित्र हेरेर बाँकी रहेका सामग्रीहरूको कुन संयोजन प्रयोग गरी कुनै परिकार बनाउन सकिन्छ भनेर पत्ता लगाउन उपयोगी हुनेछ; यसको निर्णय तपाईंको मोडेलले गर्नेछ।

## सिफारिस गर्ने वेब एप्लिकेसन बनाउनुहोस्

तपाईं आफ्नो मोडेललाई वेब एपमा सिधै प्रयोग गर्न सक्नुहुन्छ। यो संरचनाले आवश्यक परे स्थानीय रूपमा, इन्टरनेटबिनासमेत चलाउन दिन्छ। एउटा `index.html` फाइल बनाउनुहोस्, जुन तपाईंले आफ्नो `model.onnx` फाइल सुरक्षित गरेको फोल्डरमै होस्।

1. यो फाइलमा _index.html_, निम्न मार्कअप थप्नुहोस्:

    ```html
    <!DOCTYPE html>
    <html>
        <header>
            <title>Cuisine Matcher</title>
        </header>
        <body>
            ...
        </body>
    </html>
    ```

1. अब `body` ट्यागहरूभित्र रहेर, केही सामग्रीका चेकबक्सहरूको सूची देखाउने सानो मार्कअप थप्नुहोस्:

    ```html
    <h1>Check your refrigerator. What can you create?</h1>
            <div id="wrapper">
                <div class="boxCont">
                    <input type="checkbox" value="4" class="checkbox">
                    <label>apple</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="247" class="checkbox">
                    <label>pear</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="77" class="checkbox">
                    <label>cherry</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="126" class="checkbox">
                    <label>fenugreek</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="302" class="checkbox">
                    <label>sake</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="327" class="checkbox">
                    <label>soy sauce</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="112" class="checkbox">
                    <label>cumin</label>
                </div>
            </div>
            <div style="padding-top:10px">
                <button onClick="startInference()">What kind of cuisine can you make?</button>
            </div> 
    ```

    प्रत्येक चेकबक्सलाई एउटा मान दिइएको छ भन्ने कुरा ध्यान दिनुहोस्। यसले डेटासेटअनुसार सामग्री भेटिने अनुक्रमणिका जनाउँछ। उदाहरणका लागि, यस वर्णानुक्रमिक सूचीमा Apple पाँचौँ स्तम्भमा पर्छ, त्यसैले यसको मान '4' हुन्छ, किनकि हामी गणना 0 बाट सुरु गर्छौँ। कुनै सामग्रीको अनुक्रमणिका पत्ता लगाउन तपाईं [सामग्रीहरूको स्प्रेडसिट](../../../../4-Classification/data/ingredient_indexes.csv) हेर्न सक्नुहुन्छ।

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. पहिले, आयात गर्नुहोस् [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime ले अनुकूलन सुविधाहरू र प्रयोग गर्न मिल्ने API सहित विभिन्न हार्डवेयर प्लेटफर्महरूमा आफ्ना Onnx मोडेलहरू चलाउन सक्षम बनाउँछ।

1. Runtime तयार भएपछि, तपाईं यसलाई कल गर्न सक्नुहुन्छ:

    ```html
    <script>
        const ingredients = Array(380).fill(0);
        
        const checks = [...document.querySelectorAll('.checkbox')];
        
        checks.forEach(check => {
            check.addEventListener('change', function() {
                // toggle the state of the ingredient
                // based on the checkbox's value (1 or 0)
                ingredients[check.value] = check.checked ? 1 : 0;
            });
        });

        function testCheckboxes() {
            // validate if at least one checkbox is checked
            return checks.some(check => check.checked);
        }

        async function startInference() {

            let atLeastOneChecked = testCheckboxes()

            if (!atLeastOneChecked) {
                alert('Please select at least one ingredient.');
                return;
            }
            try {
                // create a new session and load the model.
                
                const session = await ort.InferenceSession.create('./model.onnx');

                const input = new ort.Tensor(new Float32Array(ingredients), [1, 380]);
                const feeds = { float_input: input };

                // feed inputs and run
                const results = await session.run(feeds);

                // read from results
                alert('You can enjoy ' + results.label.data[0] + ' cuisine today!')

            } catch (e) {
                console.log(`failed to inference ONNX model`);
                console.error(e);
            }
        }
               
    </script>
    ```

यस कोडमा धेरै कुराहरू भइरहेका छन्:

1. तपाईंले सम्भावित 380 मानहरूको एउटा एरे बनाउनुभयो (1 वा 0) जुन सामग्रीको चेकबक्समा चिनो लगाइएको छ कि छैन भन्ने आधारमा अनुमानका लागि सेट गरी मोडेलमा पठाइन्छ।
2. तपाईंले चेकबक्सहरूको एउटा एरे र तिनमा चिनो लगाइएको छ कि छैन भनेर पत्ता लगाउने तरिका बनाउनुभयो, जुन `init` एप्लिकेसन सुरु हुँदा कल हुने फङ्सन हो। कुनै चेकबक्समा चिनो लगाउँदा `ingredients` एरेलाई छानिएको सामग्रीअनुसार परिवर्तन गरिन्छ।
3. तपाईंले एउटा `testCheckboxes` फङ्सन बनाउनुभयो, जसले कुनै चेकबक्समा चिनो लगाइएको छ कि छैन भनेर जाँच गर्छ।
4. तपाईं `startInference` फङ्सन प्रयोग गर्नुहुन्छ। बटन थिचेपछि कुनै चेकबक्समा चिनो लगाइएको छ भने तपाईं अनुमान प्रक्रिया सुरु गर्नुहुन्छ।
5. अनुमान प्रक्रियामा यी कुराहरू समावेश छन्:
   1. मोडेललाई एसिन्क्रोनस रूपमा लोड गर्ने व्यवस्था
   2. मोडेलमा पठाउन Tensor संरचना बनाउने
   3. 'feeds' बनाउने, जसले तपाईंले मोडेललाई तालिम दिँदा बनाएको `float_input` इनपुटलाई जनाउँछ (त्यो नाम पुष्टि गर्न तपाईं Netron प्रयोग गर्न सक्नुहुन्छ)
   4. यी 'feeds' मोडेलमा पठाउने र प्रतिक्रियाको प्रतीक्षा गर्ने

## आफ्नो एप्लिकेसन परीक्षण गर्नुहोस्

आफ्नो index.html फाइल रहेको फोल्डरमा Visual Studio Code को टर्मिनल खोल्नुहोस्। तपाईंसँग [http-server](https://www.npmjs.com/package/http-server) विश्वव्यापी रूपमा स्थापना भएको सुनिश्चित गर्नुहोस् र कमाण्ड लाइनमा `http-server` टाइप गर्नुहोस्। localhost खुल्नेछ र तपाईं आफ्नो वेब एप हेर्न सक्नुहुन्छ। विभिन्न सामग्रीका आधारमा कुन परिकार सिफारिस हुन्छ, जाँच गर्नुहोस्:

![सामग्रीसम्बन्धी वेब एप](../../../../translated_images/ne/web-app.4c76450cabe20036.webp)

बधाई छ, तपाईंले केही फिल्ड भएको एउटा 'सिफारिस' वेब एप बनाउनुभएको छ। यो प्रणालीलाई अझ विस्तार गर्न केही समय दिनुहोस्!
## 🚀 चुनौती

तपाईंको वेब एप एकदमै सामान्य छ, त्यसैले [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) डेटामा रहेका सामग्री र तिनका अनुक्रमणिका प्रयोग गरेर यसलाई अझ विस्तार गर्नुहोस्। कुनै खास देशको परिकार बनाउन कुन स्वादको संयोजन मिल्छ?

## [पाठपछिको प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## पुनरावलोकन र स्व-अध्ययन

यो पाठमा खानाका सामग्रीका लागि सिफारिस प्रणाली बनाउनुको उपयोगितालाई छोटकरीमा मात्र छोइएको छ, तर ML एप्लिकेसनहरूको यो क्षेत्र उदाहरणहरूले भरिपूर्ण छ। यी प्रणालीहरू कसरी बनाइन्छन् भन्नेबारे थप पढ्नुहोस्:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## कार्य 

[नयाँ सिफारिस प्रणाली बनाउनुहोस्](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
यो दस्तावेज़ AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) प्रयोग गरेर अनुवाद गरिएको हो। हामी सही हुन प्रयास गर्छौं, तर कृपया जानकार हुनुस् कि स्वचालित अनुवादमा त्रुटिहरू वा अशुद्धताहरू हुन सक्छन्। मूल दस्तावेज़ यसको मूल भाषामा आधिकारिक स्रोत मानिनुपर्छ। महत्वपूर्ण जानकारीका लागि व्यावसायिक मानव अनुवाद सिफारिस गरिन्छ। यस अनुवादको प्रयोगबाट उत्पन्न कुनै पनि गलत बुझाइ वा त्रुटिको लागि हामी जिम्मेवार छैनौं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->