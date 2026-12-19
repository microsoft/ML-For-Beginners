# पाककृती शिफारस करणारे वेब अॅप तयार करा

या धड्यात, तुम्ही मागील धड्यांमध्ये शिकलेल्या काही तंत्रांचा आणि या मालिकेत वापरलेल्या स्वादिष्ट पाककृतींच्या डेटासेटचा वापर करून वर्गीकरण मॉडेल तयार कराल. याशिवाय, जतन केलेले मॉडेल वापरण्यासाठी Onnx च्या वेब रनटाइमचा लाभ घेऊन एक छोटे वेब अॅप तयार कराल.

मशीन लर्निंगचा सर्वात उपयुक्त व्यावहारिक उपयोग म्हणजे शिफारस प्रणाली तयार करणे; आणि त्या दिशेने पहिले पाऊल तुम्ही आजच उचलू शकता!

[![या वेब अॅपची ओळख](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 व्हिडिओ पाहण्यासाठी वरील प्रतिमेवर क्लिक करा: Jen Looper वर्गीकृत पाककृती डेटाचा वापर करून वेब अॅप तयार करतात

## [धड्यापूर्वीची प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/25)

या धड्यात तुम्ही शिकाल:

- मॉडेल तयार करून ते Onnx मॉडेल म्हणून कसे जतन करायचे
- मॉडेलची तपासणी करण्यासाठी Netron चा वापर कसा करायचा
- अनुमानासाठी वेब अॅपमध्ये तुमचे मॉडेल कसे वापरायचे

## तुमचे मॉडेल तयार करा

तुमच्या व्यवसाय प्रणालींसाठी या तंत्रज्ञानांचा लाभ घेण्याच्या दृष्टीने, उपयोजित ML प्रणाली तयार करणे महत्त्वाचे आहे. तुम्ही तुमच्या वेब अॅप्लिकेशन्समध्ये मॉडेल्स वापरू शकता (आणि गरज पडल्यास त्यांचा ऑफलाइन संदर्भातही वापर करू शकता) Onnx वापरून.

एका [मागील धड्यात](../../3-Web-App/1-Web-App/README.md), तुम्ही UFO दिसण्याबद्दलचे Regression मॉडेल तयार केले, त्याचे "पिकलिंग" केले आणि Flask अॅपमध्ये वापरले. हे आर्किटेक्चर जाणून घेणे खूप उपयुक्त असले, तरी ते पूर्णपणे Python वापरून तयार केलेले अॅप आहे; आणि तुमच्या गरजांमध्ये JavaScript अॅप्लिकेशनचा वापर समाविष्ट असू शकतो. 

या धड्यात, अनुमानासाठी तुम्ही JavaScript-आधारित एक मूलभूत प्रणाली तयार करू शकता. मात्र, आधी तुम्हाला मॉडेल प्रशिक्षित करून Onnx सोबत वापरण्यासाठी रूपांतरित करावे लागेल.

## सराव - वर्गीकरण मॉडेल प्रशिक्षित करा

प्रथम, आपण वापरलेल्या स्वच्छ केलेल्या पाककृतींच्या डेटासेटचा वापर करून वर्गीकरण मॉडेल प्रशिक्षित करा. 

1. उपयुक्त लायब्ररी आयात करण्यापासून सुरुवात करा:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    तुम्हाला तुमचे Scikit-learn मॉडेल Onnx फॉरमॅटमध्ये रूपांतरित करण्यासाठी '[skl2onnx](https://onnx.ai/sklearn-onnx/)' ची मदत लागेल.

1. त्यानंतर, मागील धड्यांमध्ये केल्याप्रमाणे, CSV फाइल वाचण्यासाठी `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. पहिले दोन अनावश्यक कॉलम काढून टाका आणि उरलेला डेटा 'X' म्हणून जतन करा:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. लेबल्स 'y' म्हणून जतन करा:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### प्रशिक्षण प्रक्रिया सुरू करा

आपण चांगली अचूकता असलेली 'SVC' लायब्ररी वापरू.

1. Scikit-learn मधून योग्य लायब्ररी आयात करा:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. वर्गांचे प्रमाण जसेच्या तसे राखून प्रशिक्षण आणि चाचणी संच वेगळे करा; त्यानंतर फक्त प्रशिक्षण संच संतुलित करा:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    विभाजन करण्यापूर्वी SMOTE लागू केल्यास माहितीची गळती होऊ शकते आणि मूल्यमापनाचे गुण कृत्रिमरीत्या वाढू शकतात. चाचणी संचात बदल करू नका: त्यात फक्त मूळ पाककृती आणि त्यांचे नैसर्गिक वर्ग-वितरण असावे.

1. मागील धड्यात केल्याप्रमाणे SVC वर्गीकरण मॉडेल तयार करा:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. आता, तुमच्या मॉडेलची चाचणी करा; यासाठी `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. मॉडेलची गुणवत्ता तपासण्यासाठी वर्गीकरण अहवाल छापा:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    मूळ चाचणी पाककृतींवरील अहवालाचे हे एक उदाहरण आहे (लायब्ररीच्या आवृत्त्यांनुसार निकाल बदलू शकतात):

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

### तुमचे मॉडेल Onnx मध्ये रूपांतरित करा

रूपांतरणासाठी योग्य Tensor संख्या द्या. या डेटासेटमध्ये 380 घटक सूचीबद्ध आहेत, त्यामुळे ही संख्या तुम्हाला नमूद करावी लागेल `FloatTensorType`:

1. 380 Tensor संख्या वापरून रूपांतरित करा.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onx तयार करून फाइल म्हणून साठवा **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > लक्षात घ्या, तुम्ही [पर्याय](https://onnx.ai/sklearn-onnx/parameterized.html) तुमच्या रूपांतरण स्क्रिप्टमध्ये देऊ शकता. या उदाहरणात, आम्ही 'nocl' चे मूल्य True आणि 'zipmap' चे मूल्य False दिले आहे. हे वर्गीकरण मॉडेल असल्यामुळे, शब्दकोशांची यादी तयार करणारे ZipMap काढून टाकण्याचा पर्याय तुमच्याकडे आहे (आवश्यक नाही). `nocl` याचा संदर्भ मॉडेलमध्ये वर्गांची माहिती समाविष्ट असण्याशी आहे. हे मूल्य सेट करून तुमच्या मॉडेलचा आकार कमी करा `nocl` 'True' वर. 

संपूर्ण नोटबुक चालवल्यास आता Onnx मॉडेल तयार होईल आणि या फोल्डरमध्ये जतन केले जाईल.

## तुमचे मॉडेल पहा

Onnx मॉडेल्स Visual Studio Code मध्ये सहज दिसत नाहीत; पण अनेक संशोधक मॉडेलची कल्पनात्मक मांडणी पाहून ते योग्यरीत्या तयार झाले आहे याची खात्री करण्यासाठी एक अतिशय चांगले मोफत सॉफ्टवेअर वापरतात. डाउनलोड करा [Netron](https://github.com/lutzroeder/Netron) आणि तुमची model.onnx फाइल उघडा. तुम्हाला तुमचे साधे मॉडेल चित्ररूपात दिसेल; त्यात 380 इनपुट आणि वर्गीकारक सूचीबद्ध आहेत:

![Netron चे दृश्य](../../../../translated_images/mr/netron.a05f39410211915e.webp)

तुमची मॉडेल्स पाहण्यासाठी Netron हे उपयुक्त साधन आहे.

आता हे छान मॉडेल वेब अॅपमध्ये वापरण्यासाठी तुम्ही तयार आहात. असे अॅप तयार करूया, जे रेफ्रिजरेटरमध्ये पाहून उरलेल्या घटकांच्या कोणत्या संयोगाने एखादी विशिष्ट पाककृती बनवता येईल हे तुमच्या मॉडेलनुसार ठरवण्यास मदत करेल.

## शिफारस करणारे वेब अॅप्लिकेशन तयार करा

तुम्ही तुमचे मॉडेल थेट वेब अॅपमध्ये वापरू शकता. या आर्किटेक्चरमुळे ते स्थानिकरीत्याही चालवता येते आणि गरज पडल्यास ऑफलाइनही वापरता येते. सुरुवात करा: एक `index.html` फाइल त्याच फोल्डरमध्ये तयार करा, जिथे तुम्ही तुमची `model.onnx` फाइल साठवली आहे.

1. या फाइलमध्ये _index.html_, पुढील मार्कअप जोडा:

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

1. आता, `body` टॅगच्या आत काही घटकांचे चेकबॉक्स दाखवणारा थोडासा मार्कअप जोडा:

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

    लक्षात घ्या, प्रत्येक चेकबॉक्सला एक मूल्य दिले आहे. डेटासेटनुसार घटक ज्या अनुक्रमणिकेवर आहे, ते हे मूल्य दर्शवते. उदाहरणार्थ, या वर्णक्रमानुसार यादीत Apple पाचव्या कॉलममध्ये आहे; त्यामुळे त्याचे मूल्य '4' आहे, कारण आपण मोजणी 0 पासून सुरू करतो. तुम्ही [घटकांची स्प्रेडशीट](../../../../4-Classification/data/ingredient_indexes.csv) पाहून एखाद्या घटकाची अनुक्रमणिका शोधू शकता.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. प्रथम, आयात करा [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime मुळे ऑप्टिमायझेशन आणि वापरण्यासाठी API यांसह विविध हार्डवेअर प्लॅटफॉर्मवर तुमची Onnx मॉडेल्स चालवता येतात.

1. Runtime तयार झाल्यावर, तुम्ही ते कॉल करू शकता:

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

या कोडमध्ये अनेक गोष्टी घडत आहेत:

1. तुम्ही 380 संभाव्य मूल्यांचा एक अॅरे तयार केला (1 किंवा 0) घटकाचा चेकबॉक्स निवडला आहे की नाही यानुसार, अनुमानासाठी मॉडेलला पाठवले जाण्यासाठी.
2. तुम्ही चेकबॉक्सचा एक अॅरे आणि ते निवडले आहेत की नाही हे ठरवण्याची पद्धत तयार केली; ही पद्धत अॅप्लिकेशन सुरू होताना कॉल केल्या जाणाऱ्या एका `init` फंक्शनमध्ये आहे. चेकबॉक्स निवडल्यावर, `ingredients` निवडलेला घटक दर्शवण्यासाठी अॅरेमध्ये बदल केला जातो.
3. तुम्ही एक `testCheckboxes` फंक्शन तयार केले, जे कोणताही चेकबॉक्स निवडला आहे का हे तपासते.
4. तुम्ही `startInference` बटण दाबल्यावर फंक्शन वापरता; आणि कोणताही चेकबॉक्स निवडलेला असल्यास, अनुमान प्रक्रिया सुरू करता.
5. अनुमान प्रक्रियेत पुढील गोष्टींचा समावेश होतो:
   1. मॉडेल असिंक्रोनस पद्धतीने लोड करण्याची व्यवस्था करणे
   2. मॉडेलला पाठवण्यासाठी Tensor रचना तयार करणे
   3. तुम्ही मॉडेल प्रशिक्षित करताना तयार केलेल्या `float_input` इनपुटचे प्रतिबिंब दाखवणारे 'feeds' तयार करणे (त्या नावाची खात्री करण्यासाठी तुम्ही Netron वापरू शकता)
   4. हे 'feeds' मॉडेलला पाठवणे आणि प्रतिसादाची वाट पाहणे

## तुमच्या अॅप्लिकेशनची चाचणी करा

तुमची index.html फाइल ज्या फोल्डरमध्ये आहे, त्या फोल्डरमध्ये Visual Studio Code मध्ये टर्मिनल सत्र उघडा. तुमच्याकडे [http-server](https://www.npmjs.com/package/http-server) जागतिक स्तरावर इन्स्टॉल केले आहे याची खात्री करा आणि प्रॉम्प्टवर `http-server` टाइप करा. localhost उघडेल आणि तुम्ही तुमचे वेब अॅप पाहू शकाल. विविध घटकांनुसार कोणत्या पाककृतीची शिफारस केली जाते ते तपासा:

![घटकांचे वेब अॅप](../../../../translated_images/mr/web-app.4c76450cabe20036.webp)

अभिनंदन! तुम्ही काही फील्ड असलेले 'शिफारस' वेब अॅप तयार केले आहे. ही प्रणाली अधिक विकसित करण्यासाठी थोडा वेळ द्या!
## 🚀आव्हान

तुमचे वेब अॅप अगदी मूलभूत आहे; त्यामुळे [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) डेटामधील घटक आणि त्यांच्या अनुक्रमणिकांचा वापर करून ते अधिक विकसित करा. एखादी विशिष्ट राष्ट्रीय पाककृती तयार करण्यासाठी कोणते स्वाद-संयोग उपयोगी ठरतात?

## [धड्यानंतरची प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## पुनरावलोकन आणि स्व-अभ्यास

या धड्यात अन्नघटकांसाठी शिफारस प्रणाली तयार करण्याच्या उपयोगितेची केवळ ओळख करून दिली आहे; पण ML अॅप्लिकेशन्सच्या या क्षेत्रात अनेक समृद्ध उदाहरणे आहेत. या प्रणाली कशा तयार केल्या जातात याबद्दल अधिक वाचा:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## असाइनमेंट 

[नवीन शिफारस प्रणाली तयार करा](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
हा दस्तऐवज AI भाषांतर सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) चा वापर करून अनुवादित केला आहे. जरी आम्ही अचूकतेसाठी प्रयत्न करतो, तरी कृपया लक्षात घ्या की स्वयंचलित भाषांतरांमध्ये त्रुटी किंवा अचूकतेची कमतरता असू शकते. मूळ दस्तऐवज त्याच्या मूळ भाषेत अधिकृत स्रोत मानला पाहिजे. महत्त्वाची माहिती असल्यास, व्यावसायिक मानवी भाषांतराची शिफारस केली जाते. या भाषांतराच्या वापरामुळे उद्भवणाऱ्या कोणत्याही गैरसमज किंवा चुकीच्या अर्थलावणीसाठी आम्ही जबाबदार नाही.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->