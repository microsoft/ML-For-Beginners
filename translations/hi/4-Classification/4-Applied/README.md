# व्यंजन अनुशंसा वेब ऐप बनाएँ

इस पाठ में, आप पिछले पाठों में सीखी गई कुछ तकनीकों और इस शृंखला में इस्तेमाल किए गए स्वादिष्ट व्यंजनों के डेटासेट का उपयोग करके एक वर्गीकरण मॉडल बनाएँगे। इसके अतिरिक्त, आप सहेजे गए मॉडल का उपयोग करने के लिए Onnx के वेब रनटाइम का लाभ उठाते हुए एक छोटा वेब ऐप बनाएँगे।

मशीन लर्निंग के सबसे उपयोगी व्यावहारिक प्रयोगों में से एक अनुशंसा प्रणालियाँ बनाना है, और आज आप उस दिशा में पहला कदम उठा सकते हैं!

[![इस वेब ऐप को प्रस्तुत करते हुए](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 वीडियो देखने के लिए ऊपर दी गई छवि पर क्लिक करें: Jen Looper वर्गीकृत व्यंजन डेटा का उपयोग करके एक वेब ऐप बनाती हैं

## [पाठ-पूर्व प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/25)

इस पाठ में आप सीखेंगे:

- मॉडल बनाना और उसे Onnx मॉडल के रूप में सहेजना
- मॉडल का निरीक्षण करने के लिए Netron का उपयोग करना
- अनुमान के लिए वेब ऐप में अपने मॉडल का उपयोग करना

## अपना मॉडल बनाएँ

इन तकनीकों का अपने व्यावसायिक सिस्टम में लाभ उठाने के लिए अनुप्रयुक्त ML सिस्टम बनाना एक महत्वपूर्ण हिस्सा है। आप अपने वेब ऐप्लिकेशन में मॉडल का उपयोग कर सकते हैं (और इस तरह आवश्यकता पड़ने पर उनका ऑफ़लाइन संदर्भ में उपयोग कर सकते हैं) Onnx का उपयोग करके।

एक [पिछले पाठ](../../3-Web-App/1-Web-App/README.md)में, आपने UFO देखे जाने के बारे में एक Regression मॉडल बनाया, उसे "पिकल" किया और Flask ऐप में इस्तेमाल किया। इस आर्किटेक्चर को जानना बहुत उपयोगी है, लेकिन यह एक पूर्ण-स्टैक Python ऐप है, और आपकी आवश्यकताओं में JavaScript ऐप्लिकेशन का उपयोग भी शामिल हो सकता है। 

इस पाठ में, आप अनुमान के लिए एक बुनियादी JavaScript-आधारित सिस्टम बना सकते हैं। हालांकि, पहले आपको एक मॉडल प्रशिक्षित करना होगा और उसे Onnx के साथ उपयोग के लिए रूपांतरित करना होगा।

## अभ्यास - वर्गीकरण मॉडल प्रशिक्षित करें

पहले, हमारे द्वारा इस्तेमाल किए गए साफ़ किए गए व्यंजन डेटासेट का उपयोग करके एक वर्गीकरण मॉडल प्रशिक्षित करें। 

1. काम के पुस्तकालयों को आयात करके शुरू करें:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    आपको '[skl2onnx](https://onnx.ai/sklearn-onnx/)' की ज़रूरत होगी, ताकि आपके Scikit-learn मॉडल को Onnx प्रारूप में रूपांतरित करने में मदद मिले।

1. इसके बाद, अपने डेटा के साथ उसी तरह काम करें जैसे आपने पिछले पाठों में किया था: `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. पहले दो अनावश्यक कॉलम हटाएँ और बचे हुए डेटा को 'X' के रूप में सहेजें:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. लेबल को 'y' के रूप में सहेजें:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### प्रशिक्षण प्रक्रिया शुरू करें

हम 'SVC' लाइब्रेरी का उपयोग करेंगे, जिसकी सटीकता अच्छी है।

1. Scikit-learn से उपयुक्त लाइब्रेरी आयात करें:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. वर्गों के अनुपात को बनाए रखते हुए प्रशिक्षण और परीक्षण सेट अलग करें, फिर केवल प्रशिक्षण सेट को संतुलित करें:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    विभाजन से पहले SMOTE लागू करने पर जानकारी लीक हो सकती है और मूल्यांकन स्कोर बढ़ सकता है। परीक्षण सेट को अपरिवर्तित रखें: इसमें केवल मूल रेसिपियाँ और उनका स्वाभाविक वर्ग-वितरण होना चाहिए।

1. पिछले पाठ की तरह SVC वर्गीकरण मॉडल बनाएँ:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. अब, अपने मॉडल का परीक्षण करें और कॉल करें `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. मॉडल की गुणवत्ता जाँचने के लिए वर्गीकरण रिपोर्ट प्रिंट करें:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    यह मूल परीक्षण रेसिपियों पर एक उदाहरण रिपोर्ट है (पुस्तकालयों के अलग-अलग संस्करणों में परिणाम भिन्न हो सकते हैं):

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

### अपने मॉडल को Onnx में रूपांतरित करें

सुनिश्चित करें कि रूपांतरण में Tensor की सही संख्या का उपयोग हो। इस डेटासेट में 380 सामग्री सूचीबद्ध हैं, इसलिए आपको यह संख्या यहाँ दर्ज करनी होगी `FloatTensorType`:

1. 380 की Tensor संख्या का उपयोग करके रूपांतरित करें।

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onx बनाएँ और उसे एक फ़ाइल के रूप में सहेजें **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > ध्यान दें, आप [विकल्प](https://onnx.ai/sklearn-onnx/parameterized.html) को अपनी रूपांतरण स्क्रिप्ट में दे सकते हैं। इस मामले में, हमने 'nocl' को True और 'zipmap' को False रखा। चूँकि यह एक वर्गीकरण मॉडल है, आपके पास ZipMap हटाने का विकल्प है, जो डिक्शनरी की एक सूची बनाता है (ज़रूरी नहीं). `nocl` का अर्थ है कि मॉडल में वर्ग की जानकारी शामिल है। सेट करके अपने मॉडल का आकार घटाएँ `nocl` 'True' पर। 

अब पूरी नोटबुक चलाने से Onnx मॉडल बनेगा और यह इस फ़ोल्डर में सहेजा जाएगा।

## अपना मॉडल देखें

Onnx मॉडल Visual Studio Code में आसानी से दिखाई नहीं देते, लेकिन एक बहुत अच्छा मुफ़्त सॉफ़्टवेयर है जिसका उपयोग कई शोधकर्ता मॉडल को देखने और यह सुनिश्चित करने के लिए करते हैं कि वह ठीक से बना है। इसे डाउनलोड करें [Netron](https://github.com/lutzroeder/Netron) और अपनी model.onnx फ़ाइल खोलें। आप अपने सरल मॉडल को दृश्य रूप में देख सकते हैं, जिसमें इसके 380 इनपुट और वर्गीकारक सूचीबद्ध हैं:

![Netron का दृश्य](../../../../translated_images/hi/netron.a05f39410211915e.webp)

Netron आपके मॉडल देखने के लिए एक उपयोगी टूल है।

अब आप इस शानदार मॉडल को वेब ऐप में इस्तेमाल करने के लिए तैयार हैं। आइए ऐसा ऐप बनाएँ, जो फ्रिज में देखते समय और यह तय करते समय काम आए कि बची हुई सामग्रियों के किन संयोजनों से कोई खास व्यंजन पकाया जा सकता है—जैसा कि आपका मॉडल निर्धारित करता है।

## अनुशंसा वेब ऐप्लिकेशन बनाएँ

आप अपने मॉडल का उपयोग सीधे वेब ऐप में कर सकते हैं। इस आर्किटेक्चर से आप इसे स्थानीय रूप से और ज़रूरत पड़ने पर ऑफ़लाइन भी चला सकते हैं। उसी फ़ोल्डर में एक `index.html` फ़ाइल बनाकर शुरू करें, जहाँ आपने अपनी `model.onnx` फ़ाइल संग्रहीत की है।

1. इस फ़ाइल में _index.html_, नीचे दिया गया मार्कअप जोड़ें:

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

1. अब, `body` टैग के भीतर काम करते हुए, कुछ सामग्री दिखाने वाले चेकबॉक्स की सूची प्रदर्शित करने के लिए थोड़ा-सा मार्कअप जोड़ें:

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

    ध्यान दें कि हर चेकबॉक्स को एक मान दिया गया है। यह उस इंडेक्स को दर्शाता है जहाँ डेटासेट के अनुसार सामग्री मौजूद है। उदाहरण के लिए, इस वर्णक्रमानुसार सूची में Apple पाँचवें कॉलम में है, इसलिए इसका मान '4' है, क्योंकि गिनती 0 से शुरू होती है। आप [सामग्री की स्प्रेडशीट](../../../../4-Classification/data/ingredient_indexes.csv) देखकर किसी सामग्री का इंडेक्स पता कर सकते हैं।

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. सबसे पहले, [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime का उपयोग आपके Onnx मॉडल को कई हार्डवेयर प्लेटफ़ॉर्म पर चलाने में सक्षम बनाने के लिए किया जाता है। इसमें अनुकूलन और उपयोग के लिए एक API भी शामिल है।

1. Runtime तैयार होने के बाद, आप इसे कॉल कर सकते हैं:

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

इस कोड में कई चीज़ें हो रही हैं:

1. आपने 380 संभावित मानों की एक ऐरे बनाई (1 या 0) जिन्हें इस आधार पर सेट करके मॉडल को अनुमान के लिए भेजा जाता है कि सामग्री का चेकबॉक्स चुना गया है या नहीं।
2. आपने चेकबॉक्स की एक ऐरे बनाई और यह पता लगाने का तरीका बनाया कि वे चुने गए हैं या नहीं। इसे एक `init` फ़ंक्शन में रखा गया है, जिसे ऐप्लिकेशन शुरू होने पर कॉल किया जाता है। जब कोई चेकबॉक्स चुना जाता है, तो `ingredients` ऐरे को चुनी गई सामग्री के अनुसार बदल दिया जाता है।
3. आपने एक `testCheckboxes` फ़ंक्शन बनाया, जो जाँचता है कि कोई चेकबॉक्स चुना गया है या नहीं।
4. आप `startInference` फ़ंक्शन का उपयोग करते हैं, जिसे बटन दबाने पर चलाया जाता है और यदि कोई चेकबॉक्स चुना गया हो, तो यह अनुमान शुरू करता है।
5. अनुमान प्रक्रिया में शामिल हैं:
   1. मॉडल को एसिंक्रोनस रूप से लोड करने की व्यवस्था करना
   2. मॉडल को भेजने के लिए Tensor संरचना बनाना
   3. 'feeds' बनाना, जो उस `float_input` इनपुट को दर्शाते हैं जिसे आपने अपना मॉडल प्रशिक्षित करते समय बनाया था (उस नाम की पुष्टि करने के लिए आप Netron का उपयोग कर सकते हैं)
   4. 'feeds' को मॉडल को भेजना और प्रतिक्रिया की प्रतीक्षा करना

## अपने ऐप्लिकेशन का परीक्षण करें

Visual Studio Code में उस फ़ोल्डर में टर्मिनल सत्र खोलें जहाँ आपकी index.html फ़ाइल मौजूद है। सुनिश्चित करें कि आपने [http-server](https://www.npmjs.com/package/http-server) को विश्व स्तर पर इंस्टॉल किया है, और प्रॉम्प्ट पर `http-server` टाइप करें। localhost खुल जाना चाहिए और आप अपना वेब ऐप देख सकते हैं। अलग-अलग सामग्रियों के आधार पर जाँचें कि किस व्यंजन की अनुशंसा की जाती है:

![सामग्री वाला वेब ऐप](../../../../translated_images/hi/web-app.4c76450cabe20036.webp)

बधाई हो, आपने कुछ फ़ील्ड वाला एक 'अनुशंसा' वेब ऐप बनाया है। इस सिस्टम को और विकसित करने के लिए कुछ समय निकालें!
## 🚀चुनौती

आपका वेब ऐप बहुत साधारण है, इसलिए [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) डेटा से सामग्रियों और उनके इंडेक्स का उपयोग करके इसे और विकसित करें। किसी खास राष्ट्रीय व्यंजन को बनाने के लिए स्वादों के कौन-से संयोजन काम करते हैं?

## [पाठ-पश्चात प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## समीक्षा और स्व-अध्ययन

इस पाठ में भोजन की सामग्रियों के लिए अनुशंसा प्रणाली बनाने की उपयोगिता का केवल संक्षिप्त उल्लेख किया गया है; ML अनुप्रयोगों का यह क्षेत्र अनेक उदाहरणों से समृद्ध है। इन प्रणालियों के निर्माण के बारे में और पढ़ें:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## असाइनमेंट 

[एक नया अनुशंसा सिस्टम बनाएँ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->