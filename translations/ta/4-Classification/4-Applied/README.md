# உணவு வகை பரிந்துரைக்கும் வலைப் பயன்பாட்டை உருவாக்குங்கள்

இந்தப் பாடத்தில், முந்தைய பாடங்களில் நீங்கள் கற்றுக்கொண்ட சில நுட்பங்களையும் இந்தத் தொடரில் முழுவதும் பயன்படுத்தப்பட்ட சுவையான உணவு வகைகள் தரவுத்தொகுப்பையும் கொண்டு வகைப்பாட்டு மாதிரியை உருவாக்குவீர்கள். மேலும், சேமிக்கப்பட்ட மாதிரியைப் பயன்படுத்தவும் Onnx-இன் வலை இயக்கநேரத்தைப் பயன்படுத்திக்கொள்ளவும் ஒரு சிறிய வலைப் பயன்பாட்டை உருவாக்குவீர்கள்.

இயந்திரக் கற்றலின் மிகவும் பயனுள்ள நடைமுறைப் பயன்பாடுகளில் ஒன்று பரிந்துரை அமைப்புகளை உருவாக்குவதாகும்; அந்தத் திசையில் இன்று நீங்கள் முதல் படியை எடுத்து வைக்கலாம்!

[![இந்த வலைப் பயன்பாட்டை அறிமுகப்படுத்துகிறோம்](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 வீடியோவைக் காண மேலே உள்ள படத்தைக் கிளிக் செய்யுங்கள்: வகைப்படுத்தப்பட்ட உணவு வகைகள் தரவைப் பயன்படுத்தி ஜென் லூப்பர் ஒரு வலைப் பயன்பாட்டை உருவாக்குகிறார்

## [பாடத்திற்கு முந்தைய வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/25)

இந்தப் பாடத்தில் நீங்கள் கற்றுக்கொள்வது:

- ஒரு மாதிரியை உருவாக்கி அதை Onnx மாதிரியாகச் சேமிப்பது எப்படி
- மாதிரியை ஆய்வு செய்ய Netron-ஐ எப்படிப் பயன்படுத்துவது
- அனுமானம் செய்வதற்கு வலைப் பயன்பாட்டில் உங்கள் மாதிரியை எப்படிப் பயன்படுத்துவது

## உங்கள் மாதிரியை உருவாக்குங்கள்

இந்தத் தொழில்நுட்பங்களை உங்கள் வணிக அமைப்புகளுக்குப் பயன்படுத்துவதில், பயன்பாட்டு இயந்திரக் கற்றல் அமைப்புகளை உருவாக்குவது ஒரு முக்கியப் பகுதியாகும். உங்கள் வலைப் பயன்பாடுகளுக்குள் மாதிரிகளைப் பயன்படுத்தலாம் (இதனால் தேவைப்பட்டால் அவற்றை ஆஃப்லைன் சூழலிலும் பயன்படுத்தலாம்) Onnx-ஐப் பயன்படுத்தி.

ஒரு [முந்தைய பாடத்தில்](../../3-Web-App/1-Web-App/README.md)நீங்கள் UFO பார்வைகள் பற்றிய பின்னடைவு மாதிரியை உருவாக்கி, அதை "ஊறுகாயாக்கி", Flask பயன்பாட்டில் பயன்படுத்தினீர்கள். இந்தக் கட்டமைப்பை அறிந்திருப்பது மிகவும் பயனுள்ளதாக இருந்தாலும், அது முழு அடுக்கைக் கொண்ட Python பயன்பாடாகும்; உங்கள் தேவைகளில் JavaScript பயன்பாட்டைப் பயன்படுத்துவதும் அடங்கியிருக்கலாம். 

இந்தப் பாடத்தில், அனுமானம் செய்வதற்கான அடிப்படை JavaScript-அடிப்படையிலான அமைப்பை உருவாக்கலாம். ஆனால் முதலில், ஒரு மாதிரியைப் பயிற்றுவித்து Onnx உடன் பயன்படுத்தும் வகையில் மாற்ற வேண்டும்.

## பயிற்சி - வகைப்பாட்டு மாதிரியைப் பயிற்றுவித்தல்

முதலில், நாம் பயன்படுத்திய சுத்திகரிக்கப்பட்ட உணவு வகைகள் தரவுத்தொகுப்பைப் பயன்படுத்தி வகைப்பாட்டு மாதிரியைப் பயிற்றுவிக்கவும். 

1. பயனுள்ள நூலகங்களை இறக்குமதி செய்வதன் மூலம் தொடங்குங்கள்:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    உங்களுக்கு '[skl2onnx](https://onnx.ai/sklearn-onnx/)' உங்கள் Scikit-learn மாதிரியை Onnx வடிவத்திற்கு மாற்ற உதவும்.

1. அடுத்து, முந்தைய பாடங்களில் செய்ததைப் போலவே, CSV கோப்பைப் படித்து உங்கள் தரவுடன் பணியாற்றுங்கள்; இதற்கு `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. தேவையற்ற முதல் இரண்டு நெடுவரிசைகளை நீக்கி, மீதமுள்ள தரவை 'X' எனச் சேமிக்கவும்:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. லேபிள்களை 'y' எனச் சேமிக்கவும்:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### பயிற்சியைத் தொடங்குங்கள்

நல்ல துல்லியத்தைக் கொண்ட 'SVC' நூலகத்தைப் பயன்படுத்துவோம்.

1. Scikit-learn இலிருந்து பொருத்தமான நூலகங்களை இறக்குமதி செய்யுங்கள்:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. வகுப்பு விகிதங்களைப் பாதுகாத்தபடி பயிற்சி மற்றும் சோதனைத் தொகுப்புகளைப் பிரித்து, பயிற்சித் தொகுப்பை மட்டும் சமநிலைப்படுத்துங்கள்:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    பிரிப்பதற்கு முன் SMOTE-ஐப் பயன்படுத்துவது தகவல் கசிவை ஏற்படுத்தி மதிப்பீட்டு மதிப்பெண்களை மிகைப்படுத்தலாம். சோதனைத் தொகுப்பை மாற்றமின்றி விடுங்கள்: அதில் இயல்பான வகுப்பு விநியோகத்தைக் கொண்ட அசல் சமையல் குறிப்புகள் மட்டுமே இருக்க வேண்டும்.

1. முந்தைய பாடத்தில் செய்ததைப் போல SVC வகைப்பாட்டு மாதிரியை உருவாக்குங்கள்:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. இப்போது, உங்கள் மாதிரியை அழைத்து சோதித்துப் பாருங்கள் `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. மாதிரியின் தரத்தைச் சரிபார்க்க வகைப்பாட்டு அறிக்கையை அச்சிடுங்கள்:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    அசல் சோதனைச் சமையல் குறிப்புகளுக்கான மாதிரி அறிக்கை இதோ (நூலகப் பதிப்புகளைப் பொறுத்து முடிவுகள் மாறலாம்):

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

### உங்கள் மாதிரியை Onnx ஆக மாற்றுங்கள்

சரியான Tensor எண்ணைப் பயன்படுத்தி மாற்றுவதை உறுதிசெய்யுங்கள். இந்தத் தரவுத்தொகுப்பில் 380 பொருட்கள் பட்டியலிடப்பட்டுள்ளன; எனவே அந்த எண்ணை இதில் குறிப்பிட வேண்டும் `FloatTensorType`:

1. 380 என்ற Tensor எண்ணைப் பயன்படுத்தி மாற்றுங்கள்.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onx-ஐ உருவாக்கி ஒரு கோப்பாகச் சேமிக்கவும் **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > குறிப்பு: நீங்கள் [விருப்பங்களை](https://onnx.ai/sklearn-onnx/parameterized.html) உங்கள் மாற்றுச் செயல்முறையில் வழங்கலாம். இந்தச் சூழலில், 'nocl' என்பதை True ஆகவும் 'zipmap' என்பதை False ஆகவும் வழங்கினோம். இது ஒரு வகைப்பாட்டு மாதிரி என்பதால், அகராதிகளின் பட்டியலை உருவாக்கும் ZipMap-ஐ நீக்கலாம் (தேவையில்லை). `nocl` என்பது மாதிரியில் வகுப்புத் தகவல் சேர்க்கப்பட்டிருப்பதைக் குறிக்கிறது. இதை அமைப்பதன் மூலம் உங்கள் மாதிரியின் அளவைக் குறைக்கவும் `nocl` 'True' ஆக. 

முழு நோட்புக்கையும் இயக்கினால், இப்போது Onnx மாதிரி உருவாக்கப்பட்டு இந்தக் கோப்புறையில் சேமிக்கப்படும்.

## உங்கள் மாதிரியைப் பாருங்கள்

Visual Studio Code-இல் Onnx மாதிரிகளைப் பார்ப்பது எளிதல்ல; ஆனால் பல ஆராய்ச்சியாளர்கள் மாதிரியைச் சரியாக உருவாக்கியுள்ளார்களா என்பதை உறுதிப்படுத்த அதைக் காட்சிப்படுத்தப் பயன்படுத்தும் மிகச் சிறந்த இலவச மென்பொருள் ஒன்று உள்ளது. பதிவிறக்குங்கள் [Netron](https://github.com/lutzroeder/Netron) உங்கள் model.onnx கோப்பையும் திறக்கவும். 380 உள்ளீடுகளும் வகைப்படுத்தியும் கொண்ட உங்கள் எளிய மாதிரியை காட்சிப்படுத்திப் பார்க்கலாம்:

![Netron காட்சி](../../../../translated_images/ta/netron.a05f39410211915e.webp)

உங்கள் மாதிரிகளைக் காண Netron ஒரு பயனுள்ள கருவியாகும்.

இப்போது, இந்த அருமையான மாதிரியை வலைப் பயன்பாட்டில் பயன்படுத்தத் தயாராக உள்ளீர்கள். உங்கள் குளிர்சாதனப் பெட்டியைப் பார்த்து, மீதமுள்ள பொருட்களின் எந்தக் கலவையைப் பயன்படுத்தி ஒரு குறிப்பிட்ட உணவு வகையைச் சமைக்கலாம் என உங்கள் மாதிரி தீர்மானிப்பதற்கான பயன்பாட்டை உருவாக்குவோம்.

## பரிந்துரை வலைப் பயன்பாட்டை உருவாக்குங்கள்

உங்கள் மாதிரியை நேரடியாக வலைப் பயன்பாட்டில் பயன்படுத்தலாம். இந்தக் கட்டமைப்பு அதை உள்ளூரிலும், தேவைப்பட்டால் ஆஃப்லைனிலும் இயக்க அனுமதிக்கிறது. முதலில், நீங்கள் `index.html` சேமித்த அதே கோப்புறையில் ஒரு கோப்பை உருவாக்குங்கள் `model.onnx` கோப்பு.

1. இந்தக் கோப்பில் _index.html_, பின்வரும் குறியீட்டைச் சேர்க்கவும்:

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

1. இப்போது, `body` குறிச்சொற்களுக்குள், சில பொருட்களைக் காட்டும் சரிபார்ப்புப் பெட்டிகளின் பட்டியலைக் காட்டுவதற்கான சிறிய குறியீட்டைச் சேர்க்கவும்:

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

    ஒவ்வொரு சரிபார்ப்புப் பெட்டிக்கும் ஒரு மதிப்பு கொடுக்கப்பட்டிருப்பதைக் கவனியுங்கள். தரவுத்தொகுப்பின்படி அந்தப் பொருள் இருக்கும் குறியீட்டு இடத்தை இது குறிக்கிறது. எடுத்துக்காட்டாக, இந்த அகரவரிசைப் பட்டியலில் Apple ஐந்தாவது நெடுவரிசையில் உள்ளது; நாம் 0-இலிருந்து எண்ணத் தொடங்குவதால் அதன் மதிப்பு '4'. ஒரு பொருளின் குறியீட்டு இடத்தைக் கண்டறிய [பொருட்களின் விரிதாளைப்](../../../../4-Classification/data/ingredient_indexes.csv) பார்க்கலாம்.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. முதலில், [Onnx Runtime-ஐ](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime, மேம்படுத்தல்களும் பயன்படுத்துவதற்கான API-யும் உட்பட, பலவகையான வன்பொருள் தளங்களில் உங்கள் Onnx மாதிரிகளை இயக்க உதவுகிறது.

1. Runtime அமைக்கப்பட்டதும், அதை அழைக்கலாம்:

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

இந்தக் குறியீட்டில் பல செயல்கள் நடைபெறுகின்றன:

1. 380 சாத்தியமான மதிப்புகளைக் கொண்ட ஒரு வரிசையை உருவாக்கினீர்கள் (1 அல்லது 0) ஒரு பொருளின் சரிபார்ப்புப் பெட்டி தேர்ந்தெடுக்கப்பட்டுள்ளதா என்பதைப் பொறுத்து, அனுமானத்திற்காக மாதிரிக்கு அமைத்து அனுப்பப்படும்.
2. சரிபார்ப்புப் பெட்டிகளின் வரிசையையும், அவை தேர்ந்தெடுக்கப்பட்டுள்ளனவா என்பதைத் தீர்மானிக்கும் வழியையும் உருவாக்கினீர்கள்; இது பயன்பாடு தொடங்கும்போது அழைக்கப்படும் `init` செயல்பாட்டில் நடைபெறும். ஒரு சரிபார்ப்புப் பெட்டி தேர்ந்தெடுக்கப்படும்போது, `ingredients` தேர்ந்தெடுக்கப்பட்ட பொருளைப் பிரதிபலிக்கும் வகையில் வரிசை மாற்றப்படும்.
3. நீங்கள் ஒரு `testCheckboxes` செயல்பாட்டை உருவாக்கினீர்கள்; அது ஏதேனும் சரிபார்ப்புப் பெட்டி தேர்ந்தெடுக்கப்பட்டுள்ளதா எனச் சரிபார்க்கும்.
4. நீங்கள் `startInference` பொத்தானை அழுத்தும்போது செயல்பாட்டைப் பயன்படுத்துகிறீர்கள்; ஏதேனும் சரிபார்ப்புப் பெட்டி தேர்ந்தெடுக்கப்பட்டிருந்தால், அனுமானத்தைத் தொடங்குகிறீர்கள்.
5. அனுமானச் செயல்முறையில் இவை அடங்கும்:
   1. மாதிரியை ஒத்திசைவற்ற முறையில் ஏற்றுதல்
   2. மாதிரிக்கு அனுப்புவதற்கான Tensor கட்டமைப்பை உருவாக்குதல்
   3. உங்கள் மாதிரியைப் பயிற்றுவித்தபோது உருவாக்கிய `float_input` உள்ளீட்டைப் பிரதிபலிக்கும் 'feeds' உருவாக்குதல் (அந்தப் பெயரைச் சரிபார்க்க Netron-ஐப் பயன்படுத்தலாம்)
   4. இந்த 'feeds'-ஐ மாதிரிக்கு அனுப்பி, பதிலுக்காகக் காத்திருத்தல்

## உங்கள் பயன்பாட்டைச் சோதித்துப் பாருங்கள்

உங்கள் index.html கோப்பு இருக்கும் கோப்புறையில், Visual Studio Code-இல் முனைய அமர்வைத் திறக்கவும். உங்களிடம் [http-server](https://www.npmjs.com/package/http-server) உலகளாவிய அளவில் நிறுவப்பட்டிருப்பதை உறுதிசெய்து, கட்டளை வரியில் `http-server` எனத் தட்டச்சு செய்யுங்கள். localhost திறக்கும்; உங்கள் வலைப் பயன்பாட்டைப் பார்க்கலாம். பல்வேறு பொருட்களை அடிப்படையாகக் கொண்டு எந்த உணவு வகை பரிந்துரைக்கப்படுகிறது என்பதைச் சரிபார்க்கவும்:

![பொருட்கள் வலைப் பயன்பாடு](../../../../translated_images/ta/web-app.4c76450cabe20036.webp)

வாழ்த்துகள், சில புலங்களைக் கொண்ட 'பரிந்துரை' வலைப் பயன்பாட்டை உருவாக்கியுள்ளீர்கள். இந்த அமைப்பை விரிவுபடுத்த சிறிது நேரம் ஒதுக்குங்கள்!
## 🚀சவால்

உங்கள் வலைப் பயன்பாடு மிகவும் எளிமையானது; எனவே [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) தரவிலுள்ள பொருட்களையும் அவற்றின் குறியீட்டு இடங்களையும் பயன்படுத்தி இதை மேலும் விரிவாக்குங்கள். ஒரு குறிப்பிட்ட தேசிய உணவை உருவாக்க எந்தச் சுவைக் கலவைகள் பொருத்தமாக இருக்கும்?

## [பாடத்திற்குப் பிந்தைய வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## மீளாய்வு மற்றும் சுயபயிற்சி

இந்தப் பாடம் உணவுப் பொருட்களுக்கான பரிந்துரை அமைப்பை உருவாக்குவதன் பயனை மட்டும் தொட்டுச் சென்றாலும், இயந்திரக் கற்றல் பயன்பாடுகளின் இந்தத் துறையில் ஏராளமான எடுத்துக்காட்டுகள் உள்ளன. இந்த அமைப்புகள் எவ்வாறு உருவாக்கப்படுகின்றன என்பதைப் பற்றி மேலும் படியுங்கள்:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## பணி 

[புதிய பரிந்துரை அமைப்பை உருவாக்குங்கள்](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**மறுப்பு**:
இந்த ஆவணம் AI மொழிபெயர்ப்பு சேவை [Co-op Translator](https://github.com/Azure/co-op-translator) பயன்படுத்தி மொழிபெயர்க்கப்பட்டுள்ளது. நாங்கள் துல்லியத்திற்காக முயற்சி செய்துள்ளோம், ஆனால் தானாக செய்யப்படும் மொழிபெயர்ப்புகளில் பிழைகள் அல்லது தவறுகள் இருக்கலாம் என்பதை கவனத்தில் கொள்ளவும். அசல் ஆவணம் அதன் தாய்மொழியில் அதிகாரப்பூர்வ ஆதாரமாக கருதப்பட வேண்டும். முக்கியமான தகவல்களுக்கு, தொழில்நுட்பமான மனித மொழிபெயர்ப்பு பரிந்துரைக்கப்படுகிறது. இந்த மொழிபெயர்ப்பைப் பயன்படுத்துவதால் ஏற்படும் எந்த தவறான புரிதல்கள் அல்லது தவறான விளக்கத்திற்கும் நாங்கள் பொறுப்பில்வில்லை.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->